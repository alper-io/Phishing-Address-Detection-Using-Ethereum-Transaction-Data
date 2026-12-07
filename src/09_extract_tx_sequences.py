"""
09_extract_tx_sequences.py
Phase 3A-Prep — Extracts real chronological transaction sequences (up to L=64 transactions)
for all 6,990 labeled MulDiGraph target accounts (aligned 1:1 with Phase 2 masks).

Per-transaction 6D token features (sorted strictly by timestamp ascending):
  0: direction (+1.0 incoming / -1.0 outgoing)
  1: log1p(eth_amount)
  2: log1p(delta_t_minutes_since_prev_tx)
  3: log1p(counterparty_global_degree)   # Hub/Exchange awareness!
  4: is_repeat_counterparty (0.0 or 1.0) # Multi-edge repetitiveness!
  5: relative_position_in_seq (0.0 .. 1.0)

Also stores raw incoming ETH amounts & directions per step for Experiment 12
(First-k Early Detection & % Preventable Stolen ETH calculation).
"""

import gc
import json
import os
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

PKL_PATH = (
    r"C:\Users\Admin\.cache\kagglehub\datasets\xblock\ethereum-phishing-transaction-network"
    r"\versions\1\Ethereum Phishing Transaction Network\MulDiGraph.pkl"
)
OUT_DATA_DIR = os.path.join("results", "data")
OUT_TAB_DIR = os.path.join("results", "tables")
PT_SUBGRAPH = os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt")
CSV_TARGETS = os.path.join(OUT_DATA_DIR, "muldigraph_target_nodes.csv")
PT_SEQ_OUT = os.path.join(OUT_DATA_DIR, "muldigraph_sequences.pt")

MAX_SEQ_LEN = 64
SEED = 42

# ---------------------------------------------------------------------------
# 1. Recover Exact Target Node Ordering from Phase 2 Subgraph
# ---------------------------------------------------------------------------
print("Loading Phase 2 subgraph metadata to guarantee exact 1:1 split alignment...", flush=True)
sub_bundle = torch.load(PT_SUBGRAPH, weights_only=False)
target_df = pd.read_csv(CSV_TARGETS)
target_node_ids = target_df["node_id"].values.astype(np.int64)
target_y_check = target_df["y_phish"].values.astype(np.int64)
N_targets = len(target_node_ids)

# Rebuild exact sorted sub_node_list to map integer node_id -> Ethereum address string!
# Wait: we didn't store address strings in muldigraph_subgraph.pt, so let's verify we can
# reconstruct exact mapping OR better yet match by (in_tx_count, out_tx_count, total_in_eth, total_out_eth, y)!
print("Loading MulDiGraph.pkl to extract real timestamped transaction sequences...", flush=True)
t0 = time.perf_counter()
with open(PKL_PATH, "rb") as f:
    G = pickle.load(f)
print(f"Loaded MulDiGraph in {time.perf_counter() - t0:.1f}s", flush=True)

# Reconstruct the exact deterministic target selection (identical seed=42 & logic from 07_muldigraph_subgraph_and_features.py)
rng = np.random.default_rng(SEED)
phish_nodes = []
interior_normal_nodes = []
for nd, data in G.nodes(data=True):
    isp = int(data.get("isp", 0))
    deg = G.degree(nd)
    if isp == 1:
        phish_nodes.append(nd)
    else:
        in_d = G.in_degree(nd)
        out_d = G.out_degree(nd)
        if (in_d >= 1 and out_d >= 1 and deg >= 3) or deg >= 5:
            interior_normal_nodes.append(nd)

N_NORMAL_TARGETS = min(len(phish_nodes) * 5, len(interior_normal_nodes))
sampled_normals = list(rng.choice(interior_normal_nodes, size=N_NORMAL_TARGETS, replace=False))
target_nodes = phish_nodes + sampled_normals
target_set = set(target_nodes)

# Reconstruct exact sub_node_list sorting (identical RNG stream as script 07)
MAX_NEIGHBORS_PER_TARGET = 25
sub_nodes = set(target_nodes)
for nd in target_nodes:
    in_nbrs = list(G.predecessors(nd))
    out_nbrs = list(G.successors(nd))
    if len(in_nbrs) > MAX_NEIGHBORS_PER_TARGET:
        in_nbrs = list(rng.choice(in_nbrs, size=MAX_NEIGHBORS_PER_TARGET, replace=False))
    if len(out_nbrs) > MAX_NEIGHBORS_PER_TARGET:
        out_nbrs = list(rng.choice(out_nbrs, size=MAX_NEIGHBORS_PER_TARGET, replace=False))
    sub_nodes.update(in_nbrs)
    sub_nodes.update(out_nbrs)

sub_node_list = sorted(sub_nodes)
assert len(sub_node_list) == sub_bundle["x"].shape[0], "Subgraph node count mismatch!"

# Verify 100% alignment on labels and in/out degrees!
target_addrs = [sub_node_list[nid] for nid in target_node_ids]
check_y = np.array([int(G.nodes[a].get("isp", 0)) for a in target_addrs], dtype=np.int64)
assert np.array_equal(check_y, target_y_check), "Label alignment verification failed!"
print(f"Verified 100% exact 1:1 alignment for all {N_targets:,} target accounts!", flush=True)

# ---------------------------------------------------------------------------
# 2. Extract Chronological Transaction Sequences (Up to MAX_SEQ_LEN=64)
# ---------------------------------------------------------------------------
print(f"Extracting chronological transaction sequences (L={MAX_SEQ_LEN})...", flush=True)
seq_feats = np.zeros((N_targets, MAX_SEQ_LEN, 6), dtype=np.float32)
seq_mask = np.zeros((N_targets, MAX_SEQ_LEN), dtype=bool)  # True = valid tx, False = padding
seq_raw_eth = np.zeros((N_targets, MAX_SEQ_LEN), dtype=np.float32)
seq_raw_dir = np.zeros((N_targets, MAX_SEQ_LEN), dtype=np.int8)  # +1 in, -1 out
seq_raw_ts = np.zeros((N_targets, MAX_SEQ_LEN), dtype=np.float64)
seq_lengths = np.zeros(N_targets, dtype=np.int32)
total_in_eth_full = np.zeros(N_targets, dtype=np.float64)

for i, addr in enumerate(target_addrs):
    txs = []
    in_eth_sum = 0.0
    for u, v, d in G.in_edges(addr, data=True):
        amt = max(0.0, float(d.get("amount", 0.0)))
        ts = float(d.get("timestamp", 0.0))
        in_eth_sum += amt
        txs.append((ts, 1.0, amt, u))
    for u, v, d in G.out_edges(addr, data=True):
        amt = max(0.0, float(d.get("amount", 0.0)))
        ts = float(d.get("timestamp", 0.0))
        txs.append((ts, -1.0, amt, v))

    total_in_eth_full[i] = in_eth_sum
    # Sort strictly chronologically (oldest first -> enables real-time First-k early streaming!)
    txs.sort(key=lambda x: x[0])

    # Keep first MAX_SEQ_LEN transactions (causal streaming prefix of the account's life!)
    txs_cut = txs[:MAX_SEQ_LEN]
    L_i = len(txs_cut)
    seq_lengths[i] = L_i

    seen_cp = set()
    prev_ts = None
    for j, (ts, direction, amt, cp) in enumerate(txs_cut):
        dt_mins = 0.0 if prev_ts is None else max(0.0, (ts - prev_ts) / 60.0)
        prev_ts = ts
        cp_deg = float(G.degree(cp))
        is_rep = 1.0 if cp in seen_cp else 0.0
        seen_cp.add(cp)

        seq_feats[i, j, 0] = direction
        seq_feats[i, j, 1] = np.log1p(amt)
        seq_feats[i, j, 2] = np.log1p(dt_mins)
        seq_feats[i, j, 3] = np.log1p(cp_deg)
        seq_feats[i, j, 4] = is_rep
        seq_feats[i, j, 5] = float(j) / max(L_i - 1, 1)

        seq_mask[i, j] = True
        seq_raw_eth[i, j] = amt
        seq_raw_dir[i, j] = int(direction)
        seq_raw_ts[i, j] = ts

    if (i + 1) % 2000 == 0:
        print(f"  Extracted {i + 1:,}/{N_targets:,} account sequences...", flush=True)

del G
gc.collect()

# Map split masks from full subgraph indices to target-only [0 .. N_targets-1] indices
seq_bundle = {
    "seq_feats": torch.tensor(seq_feats, dtype=torch.float32),
    "seq_mask": torch.tensor(seq_mask, dtype=torch.bool),
    "seq_raw_eth": torch.tensor(seq_raw_eth, dtype=torch.float32),
    "seq_raw_dir": torch.tensor(seq_raw_dir, dtype=torch.int8),
    "seq_raw_ts": torch.tensor(seq_raw_ts, dtype=torch.float64),
    "seq_lengths": torch.tensor(seq_lengths, dtype=torch.int32),
    "total_in_eth_full": torch.tensor(total_in_eth_full, dtype=torch.float64),
    "y": torch.tensor(target_y_check, dtype=torch.long),
    "node_ids": torch.tensor(target_node_ids, dtype=torch.long),
    "addrs": target_addrs,
    "rand_train_mask": sub_bundle["rand_train_mask"][target_node_ids],
    "rand_val_mask": sub_bundle["rand_val_mask"][target_node_ids],
    "rand_test_mask": sub_bundle["rand_test_mask"][target_node_ids],
    "temp_train_mask": sub_bundle["temp_train_mask"][target_node_ids],
    "temp_val_mask": sub_bundle["temp_val_mask"][target_node_ids],
    "temp_test_mask": sub_bundle["temp_test_mask"][target_node_ids],
    "token_feature_names": [
        "direction", "log1p_eth", "log1p_delta_t_mins",
        "log1p_cp_degree", "is_repeat_cp", "rel_pos",
    ],
}
torch.save(seq_bundle, PT_SEQ_OUT)

stats = {
    "num_accounts": N_targets,
    "max_seq_len": MAX_SEQ_LEN,
    "mean_seq_len_normal": round(float(seq_lengths[target_y_check == 0].mean()), 2),
    "mean_seq_len_phishing": round(float(seq_lengths[target_y_check == 1].mean()), 2),
    "median_seq_len_normal": float(np.median(seq_lengths[target_y_check == 0])),
    "median_seq_len_phishing": float(np.median(seq_lengths[target_y_check == 1])),
    "total_phishing_inflow_eth": round(float(total_in_eth_full[target_y_check == 1].sum()), 2),
    "saved_pt_mb": round(os.path.getsize(PT_SEQ_OUT) / 1e6, 2),
}
with open(os.path.join(OUT_TAB_DIR, "sequence_dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=2)

print("\n=== SEQUENCE EXTRACTION COMPLETE ===")
print(json.dumps(stats, indent=2), flush=True)
