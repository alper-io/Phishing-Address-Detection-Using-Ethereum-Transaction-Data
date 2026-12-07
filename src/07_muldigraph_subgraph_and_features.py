"""
07_muldigraph_subgraph_and_features.py
Phase 2A — Real Ethereum Phishing Transaction Network (XBlock MulDiGraph, 2.97M nodes / 13.55M edges).
Runs locally (memory-safe single pass over MulDiGraph.pkl -> saves compact PyG subgraph & node feature table).

Key Scientific Safeguards:
  1. Interior-Node Sampling: Normal targets are sampled strictly from active interior nodes
     (total tx >= 3 and both in/out or active degree) to prevent 2-hop BFS boundary leakage.
  2. Hub-Aware Subgraph Extraction: Capping mega-hub (>500 deg) neighbor expansion prevents
     exchange/bridge oversmoothing & memory blowup.
  3. Full Multi-Edge + Temporal + NetworkX Topological Features (22 features + edge_attr).
  4. Both Stratified Random Split AND Temporal Split (by node median timestamp) saved for fair evaluation!
"""

import gc
import json
import os
import pickle
import time
import warnings
from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Styling
# ---------------------------------------------------------------------------
PKL_PATH = (
    r"C:\Users\Admin\.cache\kagglehub\datasets\xblock\ethereum-phishing-transaction-network"
    r"\versions\1\Ethereum Phishing Transaction Network\MulDiGraph.pkl"
)
OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")
for d in [OUT_DATA_DIR, OUT_FIG_DIR, OUT_TAB_DIR]:
    os.makedirs(d, exist_ok=True)

SEED = 42
rng = np.random.default_rng(SEED)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_NORMAL = "#2B6CB0"
COLOR_PHISH = "#D9383A"
COLOR_HUB = "#D97706"
COLOR_GREEN = "#2F855A"

# ---------------------------------------------------------------------------
# 1. Load MulDiGraph.pkl (Single Memory-Safe Pass)
# ---------------------------------------------------------------------------
t0 = time.perf_counter()
print(f"Loading MulDiGraph.pkl from:\n  {PKL_PATH}", flush=True)
with open(PKL_PATH, "rb") as f:
    G = pickle.load(f)

n_full_nodes = G.number_of_nodes()
n_full_edges = G.number_of_edges()
print(f"Loaded full MulDiGraph in {time.perf_counter() - t0:.1f}s | Nodes={n_full_nodes:,} | Edges={n_full_edges:,}", flush=True)

# Identify all phishing nodes and active interior normal nodes (preventing 2-hop BFS leaf bias!)
phish_nodes = []
interior_normal_nodes = []
all_degrees_sample = []

print("Scanning nodes for phishing labels & interior normal candidates...", flush=True)
for nd, data in G.nodes(data=True):
    isp = int(data.get("isp", 0))
    deg = G.degree(nd)
    if isp == 1:
        phish_nodes.append(nd)
    else:
        # Interior eligibility: at least 3 total transactions & at least 1 in and 1 out (or >=4 tx)
        in_d = G.in_degree(nd)
        out_d = G.out_degree(nd)
        if (in_d >= 1 and out_d >= 1 and deg >= 3) or deg >= 5:
            interior_normal_nodes.append(nd)

print(f"Total Phishing nodes: {len(phish_nodes):,} | Active Interior Normal candidates: {len(interior_normal_nodes):,}", flush=True)

# Sample 5:1 Normal-to-Phishing labeled targets (1,165 Phishing + 5,825 Normal = 6,990 labeled targets)
N_NORMAL_TARGETS = min(len(phish_nodes) * 5, len(interior_normal_nodes))
sampled_normals = list(rng.choice(interior_normal_nodes, size=N_NORMAL_TARGETS, replace=False))
target_nodes = phish_nodes + sampled_normals
target_set = set(target_nodes)
phish_set = set(phish_nodes)

# ---------------------------------------------------------------------------
# 2. Build Hub-Capped 1-Hop Context Subgraph Around Targets (for GNN Message Passing)
# ---------------------------------------------------------------------------
print("Extracting hub-capped 1-hop neighborhood subgraph for GNN message passing...", flush=True)
MAX_NEIGHBORS_PER_TARGET = 25  # prevents mega-exchange hubs from exploding subgraph size
sub_nodes = set(target_nodes)

for nd in target_nodes:
    # Collect unique in & out neighbors
    in_nbrs = list(G.predecessors(nd))
    out_nbrs = list(G.successors(nd))
    if len(in_nbrs) > MAX_NEIGHBORS_PER_TARGET:
        in_nbrs = list(rng.choice(in_nbrs, size=MAX_NEIGHBORS_PER_TARGET, replace=False))
    if len(out_nbrs) > MAX_NEIGHBORS_PER_TARGET:
        out_nbrs = list(rng.choice(out_nbrs, size=MAX_NEIGHBORS_PER_TARGET, replace=False))
    sub_nodes.update(in_nbrs)
    sub_nodes.update(out_nbrs)

print(f"Selected subgraph node universe: {len(sub_nodes):,} nodes ({len(target_nodes):,} labeled targets)", flush=True)

# ---------------------------------------------------------------------------
# 3. Extract Real Global Degree Stats & Subgraph Multi-Edges Before Releasing Full Graph
# ---------------------------------------------------------------------------
# Record global degrees from full MulDiGraph for power-law & hub analysis (before deleting G!)
full_deg_phish = np.array([G.degree(nd) for nd in phish_nodes], dtype=np.int64)
full_deg_normal_sample = np.array([G.degree(nd) for nd in sampled_normals], dtype=np.int64)
rand_all_idx = rng.choice(n_full_nodes, size=100_000, replace=False)
all_nodes_list = list(G.nodes())
full_deg_universe = np.array([G.degree(all_nodes_list[i]) for i in rand_all_idx], dtype=np.int64)
del all_nodes_list

# Pick one real, clean phishing ego-network (with ~15-35 neighbors) for Figure 19 visualization!
ego_center = None
for nd in phish_nodes:
    in_u = len(list(G.predecessors(nd)))
    out_u = len(list(G.successors(nd)))
    if 8 <= in_u <= 22 and 2 <= out_u <= 8:
        ego_center = nd
        break
if ego_center is None:
    ego_center = phish_nodes[0]

ego_edges = []
ego_node_meta = {}
ego_nbrs = set(list(G.predecessors(ego_center))[:22] + list(G.successors(ego_center))[:10] + [ego_center])
for u in ego_nbrs:
    ego_node_meta[u] = {"isp": int(G.nodes[u].get("isp", 0)), "global_deg": int(G.degree(u))}
for u, v, d in G.edges(ego_nbrs, data=True):
    if u in ego_nbrs and v in ego_nbrs:
        ego_edges.append((u, v, float(d.get("amount", 0.0)), float(d.get("timestamp", 0.0))))

# Map subgraph nodes to integer IDs [0 .. N_sub-1]
sub_node_list = sorted(sub_nodes)
node2id = {nd: i for i, nd in enumerate(sub_node_list)}
N_sub = len(sub_node_list)

# Compute FULL-GRAPH transaction & temporal statistics for EVERY node in sub_node_list!
# (Using full-graph incident edges avoids artificially truncating node behavior at subgraph boundary!)
print("Computing exact transactional & temporal statistics per node from full MulDiGraph...", flush=True)
feat_in_tx = np.zeros(N_sub, dtype=np.float64)
feat_out_tx = np.zeros(N_sub, dtype=np.float64)
feat_uniq_in = np.zeros(N_sub, dtype=np.float64)
feat_uniq_out = np.zeros(N_sub, dtype=np.float64)
feat_in_eth_sum = np.zeros(N_sub, dtype=np.float64)
feat_out_eth_sum = np.zeros(N_sub, dtype=np.float64)
feat_in_eth_max = np.zeros(N_sub, dtype=np.float64)
feat_out_eth_max = np.zeros(N_sub, dtype=np.float64)
feat_in_eth_std = np.zeros(N_sub, dtype=np.float64)
feat_out_eth_std = np.zeros(N_sub, dtype=np.float64)
feat_first_ts = np.zeros(N_sub, dtype=np.float64)
feat_last_ts = np.zeros(N_sub, dtype=np.float64)
feat_med_ts = np.zeros(N_sub, dtype=np.float64)
feat_mean_gap_hrs = np.zeros(N_sub, dtype=np.float64)
feat_global_deg = np.zeros(N_sub, dtype=np.float64)
y_sub = np.zeros(N_sub, dtype=np.int64)
is_target_mask = np.zeros(N_sub, dtype=bool)

# Also collect induced directed aggregated edges inside the subgraph for GNN & NetworkX topology
agg_edges = defaultdict(lambda: [0, 0.0, 0.0, float("inf"), 0.0])  # [count, sum_eth, max_eth, min_ts, max_ts]

for idx, nd in enumerate(sub_node_list):
    y_sub[idx] = int(G.nodes[nd].get("isp", 0))
    is_target_mask[idx] = (nd in target_set)
    feat_global_deg[idx] = G.degree(nd)

    in_amts, out_amts, all_ts = [], [], []
    in_set, out_set = set(), set()

    for u, v, d in G.in_edges(nd, data=True):
        amt = float(d.get("amount", 0.0))
        ts = float(d.get("timestamp", 0.0))
        in_amts.append(amt)
        all_ts.append(ts)
        in_set.add(u)

    for u, v, d in G.out_edges(nd, data=True):
        amt = float(d.get("amount", 0.0))
        ts = float(d.get("timestamp", 0.0))
        out_amts.append(amt)
        all_ts.append(ts)
        out_set.add(v)
        # Collect induced edge (u -> v) once when iterating out_edges
        if v in node2id:
            vid = node2id[v]
            st = agg_edges[(idx, vid)]
            st[0] += 1
            st[1] += amt
            if amt > st[2]:
                st[2] = amt
            if ts < st[3]:
                st[3] = ts
            if ts > st[4]:
                st[4] = ts

    feat_in_tx[idx] = len(in_amts)
    feat_out_tx[idx] = len(out_amts)
    feat_uniq_in[idx] = len(in_set)
    feat_uniq_out[idx] = len(out_set)

    if in_amts:
        arr = np.asarray(in_amts, dtype=np.float64)
        feat_in_eth_sum[idx] = arr.sum()
        feat_in_eth_max[idx] = arr.max()
        feat_in_eth_std[idx] = arr.std()
    if out_amts:
        arr = np.asarray(out_amts, dtype=np.float64)
        feat_out_eth_sum[idx] = arr.sum()
        feat_out_eth_max[idx] = arr.max()
        feat_out_eth_std[idx] = arr.std()
    if all_ts:
        ts_arr = np.sort(np.asarray(all_ts, dtype=np.float64))
        feat_first_ts[idx] = ts_arr[0]
        feat_last_ts[idx] = ts_arr[-1]
        feat_med_ts[idx] = np.median(ts_arr)
        if len(ts_arr) > 1:
            feat_mean_gap_hrs[idx] = float(np.mean(np.diff(ts_arr)) / 3600.0)

    if (idx + 1) % 25000 == 0:
        print(f"  Processed {idx + 1:,}/{N_sub:,} subgraph nodes...", flush=True)

# Immediately free the massive 1.26 GB MultiDiGraph from RAM!
print("Releasing full MulDiGraph from RAM...", flush=True)
del G
gc.collect()

print(f"Extracted {len(agg_edges):,} aggregated directed edges across {N_sub:,} subgraph nodes.", flush=True)

# ---------------------------------------------------------------------------
# 4. Compute NetworkX Topological Features on Compact Subgraph (PageRank, Clustering, Neighbor Stats)
# ---------------------------------------------------------------------------
print("Computing NetworkX topological features (PageRank, Clustering, Hub-Neighbor Stats)...", flush=True)
G_sub = nx.DiGraph()
G_sub.add_nodes_from(range(N_sub))
edge_src, edge_dst, edge_attr_list = [], [], []

for (u, v), (cnt, sum_eth, max_eth, min_ts, max_ts) in agg_edges.items():
    G_sub.add_edge(u, v, weight=np.log1p(max(sum_eth, 0.0)) + 1.0, count=cnt)
    edge_src.append(u)
    edge_dst.append(v)
    span_hrs = max(0.0, (max_ts - min_ts) / 3600.0) if max_ts >= min_ts else 0.0
    edge_attr_list.append([
        np.log1p(cnt),
        np.log1p(max(sum_eth, 0.0)),
        np.log1p(max(max_eth, 0.0)),
        np.log1p(span_hrs),
    ])

pagerank_dict = nx.pagerank(G_sub, alpha=0.85, max_iter=50, weight="weight")
feat_pagerank = np.array([pagerank_dict[i] for i in range(N_sub)], dtype=np.float64)

G_undir = G_sub.to_undirected()
clustering_dict = nx.clustering(G_undir)
feat_clustering = np.array([clustering_dict[i] for i in range(N_sub)], dtype=np.float64)

# Neighbor degree context (Hub-Node Proximity features!)
feat_nbr_mean_logdeg = np.zeros(N_sub, dtype=np.float64)
feat_nbr_max_logdeg = np.zeros(N_sub, dtype=np.float64)
log_gdeg = np.log1p(feat_global_deg)
for i in range(N_sub):
    nbrs = list(G_undir.neighbors(i))
    if nbrs:
        vals = log_gdeg[nbrs]
        feat_nbr_mean_logdeg[i] = vals.mean()
        feat_nbr_max_logdeg[i] = vals.max()

del G_undir
gc.collect()

# ---------------------------------------------------------------------------
# 5. Assemble Final 22-Feature Matrix (Zero-Leakage)
# ---------------------------------------------------------------------------
eps = 1e-6
tot_tx = feat_in_tx + feat_out_tx
tot_uniq = feat_uniq_in + feat_uniq_out
lifespan_hrs = np.maximum(0.0, (feat_last_ts - feat_first_ts) / 3600.0)

feature_dict = {
    # Transactional & Multi-edge (13)
    "in_tx_count": feat_in_tx,
    "out_tx_count": feat_out_tx,
    "unique_in_neighbors": feat_uniq_in,
    "unique_out_neighbors": feat_uniq_out,
    "total_in_eth": feat_in_eth_sum,
    "total_out_eth": feat_out_eth_sum,
    "net_eth_flow": feat_in_eth_sum - feat_out_eth_sum,
    "mean_in_eth": feat_in_eth_sum / (feat_in_tx + eps),
    "max_in_eth": feat_in_eth_max,
    "std_in_eth": feat_in_eth_std,
    "mean_out_eth": feat_out_eth_sum / (feat_out_tx + eps),
    "max_out_eth": feat_out_eth_max,
    "multi_edge_repeat_ratio": tot_tx / (tot_uniq + 1.0),
    # Ratios & Temporal (5)
    "fan_in_out_ratio": feat_uniq_in / (feat_uniq_out + 1.0),
    "in_to_out_tx_ratio": feat_in_tx / (feat_out_tx + 1.0),
    "lifespan_hours": lifespan_hrs,
    "tx_per_day": tot_tx / (lifespan_hrs / 24.0 + 1.0),
    "mean_inter_tx_gap_hours": feat_mean_gap_hrs,
    # NetworkX Topological & Hub Context (4)
    "nx_pagerank": feat_pagerank,
    "nx_clustering": feat_clustering,
    "nx_nbr_mean_log_degree": feat_nbr_mean_logdeg,
    "nx_nbr_max_log_degree": feat_nbr_max_logdeg,
}

feature_names = list(feature_dict.keys())
X_raw = np.column_stack([feature_dict[k] for k in feature_names]).astype(np.float32)
X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)

# Build Train / Val / Test splits on target nodes:
#   (A) Stratified Random Split (60% Train / 20% Val / 20% Test)
#   (B) Temporal Split (Oldest 70% Train / Next 10% Val / Most Recent 20% Test by median tx timestamp!)
target_ids = np.where(is_target_mask)[0]
target_y = y_sub[target_ids]
target_med_ts = feat_med_ts[target_ids]

from sklearn.model_selection import train_test_split
tr_ids, temp_ids = train_test_split(target_ids, test_size=0.40, stratify=target_y, random_state=SEED)
va_ids, te_ids = train_test_split(temp_ids, test_size=0.50, stratify=y_sub[temp_ids], random_state=SEED)

rand_train_mask = np.zeros(N_sub, dtype=bool); rand_train_mask[tr_ids] = True
rand_val_mask = np.zeros(N_sub, dtype=bool); rand_val_mask[va_ids] = True
rand_test_mask = np.zeros(N_sub, dtype=bool); rand_test_mask[te_ids] = True

# Temporal split (chronological order of target accounts)
order_ts = np.argsort(target_med_ts)
n_t = len(target_ids)
t_tr_ids = target_ids[order_ts[: int(0.70 * n_t)]]
t_va_ids = target_ids[order_ts[int(0.70 * n_t) : int(0.80 * n_t)]]
t_te_ids = target_ids[order_ts[int(0.80 * n_t) :]]

temp_train_mask = np.zeros(N_sub, dtype=bool); temp_train_mask[t_tr_ids] = True
temp_val_mask = np.zeros(N_sub, dtype=bool); temp_val_mask[t_va_ids] = True
temp_test_mask = np.zeros(N_sub, dtype=bool); temp_test_mask[t_te_ids] = True

# Save compact PyG-ready bundle (.pt) + Target node DataFrame (.csv)
edge_index_dir = torch.tensor([edge_src, edge_dst], dtype=torch.long)
edge_attr_dir = torch.tensor(edge_attr_list, dtype=torch.float32)

# Create bidirectional edge_index for GNN message passing (preserving direction via extra flag)
rev_flag_fwd = torch.ones((edge_attr_dir.size(0), 1), dtype=torch.float32)
rev_flag_bwd = -torch.ones((edge_attr_dir.size(0), 1), dtype=torch.float32)
edge_index_bi = torch.cat([edge_index_dir, edge_index_dir.flip(0)], dim=1)
edge_attr_bi = torch.cat(
    [torch.cat([edge_attr_dir, rev_flag_fwd], dim=1), torch.cat([edge_attr_dir, rev_flag_bwd], dim=1)],
    dim=0,
)

pyg_bundle = {
    "x": torch.tensor(X_raw, dtype=torch.float32),
    "y": torch.tensor(y_sub, dtype=torch.long),
    "edge_index_dir": edge_index_dir,
    "edge_attr_dir": edge_attr_dir,
    "edge_index_bi": edge_index_bi,
    "edge_attr_bi": edge_attr_bi,
    "feature_names": feature_names,
    "target_mask": torch.tensor(is_target_mask, dtype=torch.bool),
    "rand_train_mask": torch.tensor(rand_train_mask, dtype=torch.bool),
    "rand_val_mask": torch.tensor(rand_val_mask, dtype=torch.bool),
    "rand_test_mask": torch.tensor(rand_test_mask, dtype=torch.bool),
    "temp_train_mask": torch.tensor(temp_train_mask, dtype=torch.bool),
    "temp_val_mask": torch.tensor(temp_val_mask, dtype=torch.bool),
    "temp_test_mask": torch.tensor(temp_test_mask, dtype=torch.bool),
    "node_med_ts": torch.tensor(feat_med_ts, dtype=torch.float64),
    "node_global_deg": torch.tensor(feat_global_deg, dtype=torch.float32),
}
pt_path = os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt")
torch.save(pyg_bundle, pt_path)

target_df = pd.DataFrame(X_raw[target_ids], columns=feature_names)
target_df["node_id"] = target_ids
target_df["y_phish"] = target_y
target_df["med_timestamp"] = target_med_ts
target_df.to_csv(os.path.join(OUT_DATA_DIR, "muldigraph_target_nodes.csv"), index=False)

summary = {
    "full_muldigraph_nodes": n_full_nodes,
    "full_muldigraph_edges": n_full_edges,
    "subgraph_nodes": N_sub,
    "subgraph_directed_edges": len(edge_src),
    "labeled_target_nodes": int(len(target_ids)),
    "phishing_targets": int(target_y.sum()),
    "normal_targets": int((target_y == 0).sum()),
    "phishing_ratio_pct": round(100.0 * float(target_y.mean()), 2),
    "num_node_features": len(feature_names),
    "temporal_train_phish_pct": round(100.0 * float(y_sub[t_tr_ids].mean()), 2),
    "temporal_test_phish_pct": round(100.0 * float(y_sub[t_te_ids].mean()), 2),
    "saved_pt_mb": round(os.path.getsize(pt_path) / 1e6, 2),
}
with open(os.path.join(OUT_TAB_DIR, "muldigraph_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n=== MULDIGRAPH SUBGRAPH SUMMARY ===")
print(json.dumps(summary, indent=2))

# ---------------------------------------------------------------------------
# Figure 19: Power-Law Degree / Hub-Node Analysis + Real Ethereum Phishing Ego-Network
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Left: Log-Log Degree CCDF comparing Universe, Normal Interior, and Phishing
for lbl, arr, col, ls in [
    ("Full Network Sample (100k nodes)", full_deg_universe, "#718096", ":"),
    ("Interior Normal Targets (5,825)", full_deg_normal_sample, COLOR_NORMAL, "--"),
    ("Phishing Accounts (1,165)", full_deg_phish, COLOR_PHISH, "-"),
]:
    vals = np.sort(arr[arr > 0])
    ccdf = 1.0 - np.arange(len(vals)) / len(vals)
    # Subsample points for crisp log-log plotting
    step = max(1, len(vals) // 600)
    axes[0].loglog(vals[::step], ccdf[::step], label=lbl, color=col, linestyle=ls, lw=2.2)

axes[0].axvline(500, color=COLOR_HUB, linestyle="-.", lw=1.6, label="Mega-Hub Threshold (deg > 500)")
axes[0].axvspan(500, max(full_deg_universe.max(), 10000), color=COLOR_HUB, alpha=0.09)
axes[0].text(700, 0.25, "Exchange / Bridge\nHub Noise Zone\n(Oversmoothing Risk)", fontsize=8.8, fontweight="bold", color="#9C4221")
axes[0].set_xlabel("Node Degree (Log Scale)")
axes[0].set_ylabel("CCDF  P(Degree ≥ k)")
axes[0].set_title("Power-Law Degree Distribution & Hub-Node Noise")
axes[0].legend(loc="lower left", frameon=True, fontsize=8.5)

# Right: Real Ethereum Phishing Ego-Network Visualization
G_ego = nx.DiGraph()
edge_w_map = defaultdict(float)
for u, v, amt, _ in ego_edges:
    edge_w_map[(u, v)] += max(amt, 0.0)
for (u, v), w_eth in edge_w_map.items():
    G_ego.add_edge(u, v, weight=w_eth)

pos = nx.spring_layout(G_ego, k=0.95, seed=SEED)
node_cols, node_sizes = [], []
for u in G_ego.nodes():
    gdeg = ego_node_meta[u]["global_deg"]
    isp = ego_node_meta[u]["isp"]
    if u == ego_center:
        node_cols.append(COLOR_PHISH)
        node_sizes.append(520)
    elif isp == 1:
        node_cols.append("#E53E3E")
        node_sizes.append(240)
    elif gdeg >= 500:
        node_cols.append(COLOR_HUB)
        node_sizes.append(340)
    else:
        node_cols.append(COLOR_NORMAL)
        node_sizes.append(120)

edge_widths = [0.6 + 1.8 * min(3.0, np.log1p(G_ego[u][v]["weight"]) / 2.5) for u, v in G_ego.edges()]
nx.draw_networkx_edges(
    G_ego, pos, ax=axes[1], alpha=0.52, width=edge_widths,
    edge_color="#4A5568", arrows=True, arrowsize=10, connectionstyle="arc3,rad=0.08",
)
nx.draw_networkx_nodes(G_ego, pos, ax=axes[1], node_color=node_cols, node_size=node_sizes, edgecolors="white", linewidths=1.2)
axes[1].set_title(f"Real Ethereum Phishing Ego-Network (1-Hop from MulDiGraph)\nCenter: {str(ego_center)[:14]}… ({G_ego.number_of_nodes()} accounts, {G_ego.number_of_edges()} edges)", fontsize=11)
axes[1].axis("off")

from matplotlib.lines import Line2D
ego_legend = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_PHISH, markersize=11, label="Target Phishing Account"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_HUB, markersize=9.5, label="Mega-Hub / Exchange (deg ≥ 500)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COLOR_NORMAL, markersize=7.5, label="Victim / Counterparty Account"),
]
axes[1].legend(handles=ego_legend, loc="lower right", frameon=True, fontsize=8.5)

fig.suptitle(
    "XBlock Ethereum Phishing Transaction Network (MulDiGraph): Scale-Free Topology & Real Phishing Subgraph",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "19_muldigraph_topology_and_hub_analysis.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 20: Temporal Distribution (Chronological Split) & Topological Signatures
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Left: Monthly activity timeline of Normal vs Phishing target accounts + Temporal Split boundary
ts_dt = pd.to_datetime(target_med_ts, unit="s", errors="coerce")
valid_t = ts_dt.notna() & (ts_dt >= "2016-01-01") & (ts_dt <= "2020-01-01")
tmp_t = pd.DataFrame({"date": ts_dt[valid_t], "y": target_y[valid_t]})
tmp_t["month"] = tmp_t["date"].dt.to_period("M").dt.to_timestamp()
monthly = tmp_t.groupby(["month", "y"]).size().unstack(fill_value=0)

axes[0].fill_between(monthly.index, 0, monthly.get(0, 0), color=COLOR_NORMAL, alpha=0.45, label="Normal Accounts")
axes[0].plot(monthly.index, monthly.get(0, 0), color=COLOR_NORMAL, lw=1.8)
axes[0].fill_between(monthly.index, 0, monthly.get(1, 0), color=COLOR_PHISH, alpha=0.65, label="Phishing Accounts")
axes[0].plot(monthly.index, monthly.get(1, 0), color=COLOR_PHISH, lw=2.0)

split_date = pd.to_datetime(np.sort(target_med_ts)[int(0.80 * n_t)], unit="s")
axes[0].axvline(split_date, color="#1A202C", linestyle="--", lw=2.0, label=f"Temporal Test Split ({split_date.strftime('%Y-%m-%d')})")
axes[0].set_xlabel("Account Median Activity Date (Ethereum Mainnet)")
axes[0].set_ylabel("Number of Labeled Accounts")
axes[0].set_title("Chronological Phishing Waves & Temporal Evaluation Split")
axes[0].legend(loc="upper left", frameon=True, fontsize=8.6)
axes[0].tick_params(axis="x", rotation=25)

# Right: Key Graph/Multi-edge Features (Normalized Median Comparison: Phishing vs Normal)
cmp_feats = [
    ("nx_pagerank", "NetworkX\nPageRank"),
    ("nx_clustering", "Clustering\nCoeff."),
    ("multi_edge_repeat_ratio", "Multi-Edge\nRepeat Ratio"),
    ("fan_in_out_ratio", "Fan-In / Out\nAsymmetry"),
    ("nx_nbr_max_log_degree", "Max Neighbor\nLog-Degree"),
    ("lifespan_hours", "Lifespan\n(Hours)"),
]
norm_ratios = []
for f_col, lbl in cmp_feats:
    m0 = float(np.median(target_df.loc[target_df["y_phish"] == 0, f_col]))
    m1 = float(np.median(target_df.loc[target_df["y_phish"] == 1, f_col]))
    # Compute log2 fold-change of median (or mean if median==0)
    if m0 == 0 or m1 == 0:
        m0 = float(np.mean(target_df.loc[target_df["y_phish"] == 0, f_col])) + 1e-9
        m1 = float(np.mean(target_df.loc[target_df["y_phish"] == 1, f_col])) + 1e-9
    fc = np.log2((m1 + 1e-9) / (m0 + 1e-9))
    norm_ratios.append((lbl, fc))

labels_r = [r[0] for r in norm_ratios]
vals_r = [r[1] for r in norm_ratios]
cols_r = [COLOR_PHISH if v > 0 else COLOR_NORMAL for v in vals_r]
axes[1].barh(labels_r, vals_r, color=cols_r, alpha=0.88, edgecolor="white")
axes[1].axvline(0, color="#1A202C", lw=1.2)
vmax = max(abs(min(vals_r)), abs(max(vals_r))) * 1.3
axes[1].set_xlim(-vmax, vmax)
for i, v in enumerate(vals_r):
    off = 0.04 * vmax if v >= 0 else -0.04 * vmax
    ha = "left" if v >= 0 else "right"
    axes[1].text(v + off, i, f"{v:+.2f}× (log2)", va="center", ha=ha, fontsize=8.5, fontweight="bold")
axes[1].set_xlabel("log2(Phishing / Normal) Ratio  [>0 Higher in Phishing]")
axes[1].set_title("Topological & Multi-Edge Signature Shift")
axes[1].grid(axis="y", visible=False)

fig.suptitle(
    "MulDiGraph Temporal Dynamics & Graph-Structural Phishing Signatures",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "20_muldigraph_temporal_and_multiedge_eda.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 2A figures (19, 20) and compact subgraph successfully!", flush=True)
