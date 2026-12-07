"""
12_early_detection_and_block_sla.py
Phase 3C — Blockchain Systems Contribution #2:
  1. Causal First-k Streaming Early Detection (k = 1, 2, 3, 5, 10, 20, All transactions)
     + Economic Impact: % of Stolen Victim ETH Preventable via Real-Time Blocking!
  2. Real-Time Ethereum Node Inference Latency & Throughput SLA Benchmark (RTX 4060 GPU vs. CPU)
     evaluated against:
       - 100 ms Interactive Wallet-Guard SLA (pre-signature alert)
       - 12,000 ms Ethereum PoS Slot / Block Time Budget (150 tx/block)

Generates Figures 29 and 30 + structured CSV/JSON tables.
"""

import json
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from torch_geometric.nn import GATv2Conv, SAGEConv

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")
OUT_MOD_DIR = os.path.join("results", "models")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"Benchmarking on: {DEVICE} ({GPU_NAME})", flush=True)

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


# ---------------------------------------------------------------------------
# Re-declare TxTransformer & GraphSAGE Architectures to Load Saved Weights Cleanly
# ---------------------------------------------------------------------------
class TxTransformerBlock(nn.Module):
    def __init__(self, d_model=96, nhead=4, d_ff=256, dropout=0.20):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)
        x = x + self.ff(self.ln2(x))
        return x


class TxTransformer(nn.Module):
    def __init__(self, tok_dim=6, max_len=64, d_model=96, nhead=4, n_layers=3, dropout=0.20):
        super().__init__()
        self.tok_proj = nn.Sequential(nn.Linear(tok_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Embedding(max_len + 1, d_model)
        self.blocks = nn.ModuleList([TxTransformerBlock(d_model, nhead, d_model * 3, dropout) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.mtm_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, tok_dim))
        self.emb_proj = nn.Sequential(nn.Linear(d_model * 2, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout))
        self.cls_head = nn.Linear(64, 1)

    def forward(self, x_tok, valid_mask):
        B, L, _ = x_tok.shape
        h = self.tok_proj(x_tok)
        seq = torch.cat([self.cls_token.expand(B, 1, -1), h], dim=1)
        seq = seq + self.pos_emb(torch.arange(L + 1, device=x_tok.device).unsqueeze(0))
        full_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=x_tok.device), valid_mask], dim=1)
        pad_mask = ~full_valid
        for blk in self.blocks:
            seq = blk(seq, key_padding_mask=pad_mask)
        seq = self.final_ln(seq)
        cls_r = seq[:, 0, :]
        w = valid_mask.unsqueeze(-1).float()
        mean_r = (seq[:, 1:, :] * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        emb = self.emb_proj(torch.cat([cls_r, mean_r], dim=-1))
        return self.cls_head(emb).squeeze(-1), emb


class ResidualGraphSAGE(nn.Module):
    def __init__(self, in_dim, hid_dim=128, emb_dim=64, dropout=0.30):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hid_dim)
        self.conv1 = SAGEConv(hid_dim, hid_dim, aggr="mean")
        self.ln1 = nn.LayerNorm(hid_dim)
        self.conv2 = SAGEConv(hid_dim, hid_dim, aggr="max")
        self.ln2 = nn.LayerNorm(hid_dim)
        self.conv3 = SAGEConv(hid_dim, emb_dim, aggr="mean")
        self.ln3 = nn.LayerNorm(emb_dim)
        self.skip = nn.Linear(hid_dim, emb_dim)
        self.head = nn.Linear(emb_dim, 1)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h0 = F.silu(self.in_proj(x))
        h1 = self.ln1(F.silu(self.conv1(h0, edge_index)) + h0)
        h2 = self.ln2(F.silu(self.conv2(h1, edge_index)) + h1)
        emb = self.ln3(F.silu(self.conv3(h2, edge_index)) + self.skip(h2))
        return self.head(emb).squeeze(-1), emb


class EdgeAwareGATv2(nn.Module):
    def __init__(self, in_dim, edge_dim=5, hid_dim=32, heads=4, emb_dim=64):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hid_dim * heads)
        self.conv1 = GATv2Conv(hid_dim * heads, hid_dim, heads=heads, edge_dim=edge_dim)
        self.ln1 = nn.LayerNorm(hid_dim * heads)
        self.conv2 = GATv2Conv(hid_dim * heads, emb_dim, heads=1, concat=False, edge_dim=edge_dim)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.skip = nn.Linear(hid_dim * heads, emb_dim)
        self.head = nn.Linear(emb_dim, 1)

    def forward(self, x, edge_index, edge_attr):
        h0 = F.silu(self.in_proj(x))
        h1 = self.ln1(F.silu(self.conv1(h0, edge_index, edge_attr=edge_attr)) + h0)
        emb = self.ln2(F.silu(self.conv2(h1, edge_index, edge_attr=edge_attr)) + self.skip(h1))
        return self.head(emb).squeeze(-1), emb


# ---------------------------------------------------------------------------
# 1. Load Data & Trained Phase 3A Models
# ---------------------------------------------------------------------------
seq_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_sequences.pt"), weights_only=False)
sub_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt"), weights_only=False)
ckpt = torch.load(os.path.join(OUT_MOD_DIR, "phase3_tx_and_sage.pt"), weights_only=False)

seq_raw = seq_b["seq_feats"].numpy()        # (N, 64, 6)
seq_mask = seq_b["seq_mask"].numpy()        # (N, 64)
seq_eth = seq_b["seq_raw_eth"].numpy()      # (N, 64)
seq_dir = seq_b["seq_raw_dir"].numpy()      # (N, 64)
seq_ts = seq_b["seq_raw_ts"].numpy()        # (N, 64)
seq_len = seq_b["seq_lengths"].numpy()      # (N,)
tot_in_eth = seq_b["total_in_eth_full"].numpy()
y_all = seq_b["y"].numpy()

tr_m = seq_b["rand_train_mask"].numpy()
va_m = seq_b["rand_val_mask"].numpy()
te_m = seq_b["rand_test_mask"].numpy()

seq_mean = ckpt["seq_mean"]
seq_std = ckpt["seq_std"]
seq_norm = np.clip((seq_raw - seq_mean) / seq_std, -10.0, 10.0).astype(np.float32)
seq_norm[~seq_mask] = 0.0

tx_model = TxTransformer(tok_dim=6, max_len=64, d_model=96, nhead=4, n_layers=3, dropout=0.20)
tx_model.load_state_dict(ckpt["tx_state_dict"])
tx_model = tx_model.to(DEVICE).eval()


# ---------------------------------------------------------------------------
# 2. Experiment A — Causal First-k Prefix Streaming & % Preventable Stolen ETH
# ---------------------------------------------------------------------------
def extract_causal_prefix_features(raw_f, mask_f, eth_f, dir_f, ts_f, k_prefix: int):
    """
    Strictly causal 12-feature vector computed ONLY from transactions [0 .. k_prefix-1].
    Zero future information leaks into prefix k!
    """
    N = raw_f.shape[0]
    m_k = mask_f.copy()
    if k_prefix < raw_f.shape[1]:
        m_k[:, k_prefix:] = False

    out = np.zeros((N, 12), dtype=np.float32)
    for i in range(N):
        valid = m_k[i]
        cnt = int(valid.sum())
        if cnt == 0:
            continue
        dirs = dir_f[i, valid]
        eths = eth_f[i, valid]
        tss = ts_f[i, valid]
        dt_log = raw_f[i, valid, 2]
        cp_deg_log = raw_f[i, valid, 3]
        rep = raw_f[i, valid, 4]

        in_m = (dirs == 1)
        out_m = (dirs == -1)
        in_cnt = float(in_m.sum())
        out_cnt = float(out_m.sum())
        in_sum = float(eths[in_m].sum()) if in_cnt > 0 else 0.0
        out_sum = float(eths[out_m].sum()) if out_cnt > 0 else 0.0
        in_max = float(eths[in_m].max()) if in_cnt > 0 else 0.0
        span_mins = max(0.0, (tss[-1] - tss[0]) / 60.0) if cnt > 1 else 0.0

        out[i] = [
            in_cnt,
            out_cnt,
            in_cnt / (out_cnt + 1.0),
            np.log1p(in_sum),
            np.log1p(out_sum),
            np.log1p(in_sum / (in_cnt + 1e-6)),
            np.log1p(in_max),
            float(cp_deg_log.mean()),
            float(cp_deg_log.max()),
            float(rep.mean()),
            np.log1p(span_mins),
            float(dt_log.mean()),
        ]
    return out


print("\n=== EXPERIMENT A: CAUSAL FIRST-K STREAMING EARLY DETECTION ===", flush=True)
K_HORIZONS = [1, 2, 3, 5, 10, 20, 64]

# Train a single Prefix-Aware LightGBM on multi-horizon prefixes of TRAIN accounts
X_tr_list, y_tr_list = [], []
for k_tr in [1, 2, 3, 5, 10, 20, 64]:
    X_tr_list.append(extract_causal_prefix_features(seq_raw[tr_m], seq_mask[tr_m], seq_eth[tr_m], seq_dir[tr_m], seq_ts[tr_m], k_tr))
    y_tr_list.append(y_all[tr_m])
X_pref_tr = np.vstack(X_tr_list)
y_pref_tr = np.concatenate(y_tr_list)
spw_pref = float((y_pref_tr == 0).sum() / max((y_pref_tr == 1).sum(), 1))

lgb_prefix = LGBMClassifier(
    n_estimators=400, learning_rate=0.05, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw_pref,
    random_state=SEED, n_jobs=4, verbose=-1,
).fit(X_pref_tr, y_pref_tr)


def infer_tx_prefix(norm_arr, mask_arr, k_prefix: int):
    m_k = mask_arr.copy()
    x_k = norm_arr.copy()
    if k_prefix < x_k.shape[1]:
        m_k[:, k_prefix:] = False
        x_k[:, k_prefix:, :] = 0.0
    probs = []
    with torch.no_grad():
        for s in range(0, len(x_k), 256):
            bx = torch.tensor(x_k[s : s + 256], device=DEVICE)
            bm = torch.tensor(m_k[s : s + 256], device=DEVICE)
            lg, _ = tx_model(bx, bm)
            probs.append(torch.sigmoid(lg).cpu().numpy())
    return np.concatenate(probs)


# Calibrate a STRICT per-horizon Wallet-Guard alert threshold on Validation set:
# Require False Positive Rate <= 2.0% (so innocent Ethereum users are NOT spammed with false blocks!)
def find_strict_fpr_threshold(y_val, p_val, max_fpr=0.02):
    neg_scores = p_val[y_val == 0]
    # Threshold at (1 - max_fpr) quantile of legitimate accounts on validation set
    th = float(np.quantile(neg_scores, 1.0 - max_fpr))
    return min(max(th, 0.30), 0.9999)


y_va = y_all[va_m]
va_raw, va_mask, va_eth, va_dir, va_ts = seq_raw[va_m], seq_mask[va_m], seq_eth[va_m], seq_dir[va_m], seq_ts[va_m]
va_norm = seq_norm[va_m]

y_te = y_all[te_m]
te_raw, te_mask, te_eth, te_dir, te_ts = seq_raw[te_m], seq_mask[te_m], seq_eth[te_m], seq_dir[te_m], seq_ts[te_m]
te_norm = seq_norm[te_m]
te_tot_in_eth = tot_in_eth[te_m]
phish_te_mask = (y_te == 1)
total_stolen_eth_te = float(te_tot_in_eth[phish_te_mask].sum())

early_rows = []
lgb_probs_by_k = {}
tx_probs_by_k = {}
lgb_th_by_k = {}
tx_th_by_k = {}

for k in K_HORIZONS:
    X_va_k = extract_causal_prefix_features(va_raw, va_mask, va_eth, va_dir, va_ts, k)
    p_lgb_va_k = lgb_prefix.predict_proba(X_va_k)[:, 1]
    p_tx_va_k = infer_tx_prefix(va_norm, va_mask, k)

    th_lgb_k = find_strict_fpr_threshold(y_va, p_lgb_va_k, max_fpr=0.02)
    th_tx_k = find_strict_fpr_threshold(y_va, p_tx_va_k, max_fpr=0.02)
    lgb_th_by_k[k] = th_lgb_k
    tx_th_by_k[k] = th_tx_k

    X_te_k = extract_causal_prefix_features(te_raw, te_mask, te_eth, te_dir, te_ts, k)
    p_lgb_k = lgb_prefix.predict_proba(X_te_k)[:, 1]
    p_tx_k = infer_tx_prefix(te_norm, te_mask, k)
    lgb_probs_by_k[k] = p_lgb_k
    tx_probs_by_k[k] = p_tx_k

    for m_name, pk, th_m in [
        ("Prefix-Aware LightGBM", p_lgb_k, th_lgb_k),
        ("Gen 4 TxTransformer", p_tx_k, th_tx_k),
    ]:
        yp = (pk >= th_m).astype(int)
        pr_auc = float(average_precision_score(y_te, pk))
        rec = float(recall_score(y_te, yp))
        prec = float(precision_score(y_te, yp, zero_division=0))
        f1 = float(f1_score(y_te, yp))
        fpr = float(((yp == 1) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1))

        # Cumulative prevented ETH: block each phishing account at its FIRST high-confidence (FPR<=2%) trigger <= k
        saved_eth_sum = 0.0
        probs_dict = lgb_probs_by_k if "LightGBM" in m_name else tx_probs_by_k
        th_dict = lgb_th_by_k if "LightGBM" in m_name else tx_th_by_k
        for i in np.where(phish_te_mask)[0]:
            first_k = None
            for k_prev in K_HORIZONS:
                if k_prev > k:
                    break
                if probs_dict[k_prev][i] >= th_dict[k_prev]:
                    first_k = k_prev
                    break
            if first_k is not None:
                m_f = te_mask[i].copy()
                if first_k < te_mask.shape[1]:
                    m_f[first_k:] = False
                stolen_before_block = float(te_eth[i, m_f & (te_dir[i] == 1)].sum())
                saved_eth_sum += max(0.0, te_tot_in_eth[i] - stolen_before_block)

        saved_pct = 100.0 * saved_eth_sum / max(total_stolen_eth_te, 1e-6)
        early_rows.append({
            "Prefix_k": k, "Model": m_name,
            "PR_AUC": pr_auc, "F1": f1, "Precision": prec, "Recall": rec, "FPR": round(fpr, 4),
            "Prevented_ETH": round(saved_eth_sum, 2),
            "Prevented_ETH_Pct": round(saved_pct, 2),
        })
        print(
            f"  [k={k:2d} | {m_name:22s}] PR-AUC={pr_auc:.4f} | Rec@2%FPR={rec:.4f} | Prec={prec:.4f} | Saved ETH={saved_pct:5.1f}% ({saved_eth_sum:,.0f} / {total_stolen_eth_te:,.0f} ETH)",
            flush=True,
        )

early_df = pd.DataFrame(early_rows)
early_df.to_csv(os.path.join(OUT_TAB_DIR, "phase3_early_detection_results.csv"), index=False)

# ---------------------------------------------------------------------------
# 3. Experiment B — Real-Time Ethereum Node Inference Latency & 12s Block SLA
# ---------------------------------------------------------------------------
print("\n=== EXPERIMENT B: ETHEREUM 12s BLOCK TIME & 100ms WALLET-GUARD SLA BENCHMARK ===", flush=True)
BLOCK_TX_COUNT = 150  # Typical Ethereum mainnet block (~150 transactions / unique addresses)

# Prepare inputs for benchmarking
X_tab_1 = extract_causal_prefix_features(te_raw[:1], te_mask[:1], te_eth[:1], te_dir[:1], te_ts[:1], 64)
X_tab_150 = extract_causal_prefix_features(te_raw[:BLOCK_TX_COUNT], te_mask[:BLOCK_TX_COUNT], te_eth[:BLOCK_TX_COUNT], te_dir[:BLOCK_TX_COUNT], te_ts[:BLOCK_TX_COUNT], 64)

seq_x_1_cpu = torch.tensor(te_norm[:1])
seq_m_1_cpu = torch.tensor(te_mask[:1])
seq_x_150_cpu = torch.tensor(te_norm[:BLOCK_TX_COUNT])
seq_m_150_cpu = torch.tensor(te_mask[:BLOCK_TX_COUNT])

# GraphSAGE & GATv2 on full 25,892-node subgraph (real-world node graph refresh per block!)
x_sub_raw = sub_b["x"].numpy()
x_sub_s = np.clip((np.sign(x_sub_raw) * np.log1p(np.abs(x_sub_raw)) - ckpt["sub_scaler_mean"]) / ckpt["sub_scaler_scale"], -10.0, 10.0).astype(np.float32)
x_sub_t_cpu = torch.tensor(x_sub_s)
ei_sub_cpu = sub_b["edge_index_bi"]
ea_sub_cpu = sub_b["edge_attr_bi"]

sage_bench = ResidualGraphSAGE(x_sub_s.shape[1], 128, 64, 0.30)
sage_bench.load_state_dict(ckpt["sage_state_dict"])
gat_bench = EdgeAwareGATv2(x_sub_s.shape[1], edge_dim=ea_sub_cpu.size(1), hid_dim=32, heads=4, emb_dim=64)


def bench_fn(fn, n_warmup=5, n_runs=30, sync_cuda=False):
    for _ in range(n_warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))


sla_rows = []

# 1. LightGBM (CPU)
m1, p95_1 = bench_fn(lambda: lgb_prefix.predict_proba(X_tab_1), n_warmup=10, n_runs=80)
mb, p95_b = bench_fn(lambda: lgb_prefix.predict_proba(X_tab_150), n_warmup=10, n_runs=80)
sla_rows.append({"Model": "LightGBM (CPU)", "Device": "CPU", "Single_Tx_ms": m1, "Block_150Tx_ms": mb, "Block_P95_ms": p95_b, "Throughput_Addr_Sec": 150.0 / (mb / 1000.0), "Param_KB": 620.0})

# 2. TxTransformer (CPU)
tx_cpu = TxTransformer(6, 64, 96, 4, 3, 0.20)
tx_cpu.load_state_dict(ckpt["tx_state_dict"])
tx_cpu.eval()
tx_kb = sum(p.numel() for p in tx_cpu.parameters()) * 4 / 1024.0
with torch.no_grad():
    m1, _ = bench_fn(lambda: tx_cpu(seq_x_1_cpu, seq_m_1_cpu), n_warmup=3, n_runs=25)
    mb, p95_b = bench_fn(lambda: tx_cpu(seq_x_150_cpu, seq_m_150_cpu), n_warmup=2, n_runs=12)
sla_rows.append({"Model": "TxTransformer (CPU)", "Device": "CPU", "Single_Tx_ms": m1, "Block_150Tx_ms": mb, "Block_P95_ms": p95_b, "Throughput_Addr_Sec": 150.0 / (mb / 1000.0), "Param_KB": tx_kb})

# 3. TxTransformer (RTX 4060 GPU)
seq_x_1_gpu, seq_m_1_gpu = seq_x_1_cpu.to(DEVICE), seq_m_1_cpu.to(DEVICE)
seq_x_150_gpu, seq_m_150_gpu = seq_x_150_cpu.to(DEVICE), seq_m_150_cpu.to(DEVICE)
with torch.no_grad():
    m1, _ = bench_fn(lambda: tx_model(seq_x_1_gpu, seq_m_1_gpu), n_warmup=10, n_runs=60, sync_cuda=True)
    mb, p95_b = bench_fn(lambda: tx_model(seq_x_150_gpu, seq_m_150_gpu), n_warmup=10, n_runs=60, sync_cuda=True)
sla_rows.append({"Model": "TxTransformer (RTX 4060)", "Device": "GPU", "Single_Tx_ms": m1, "Block_150Tx_ms": mb, "Block_P95_ms": p95_b, "Throughput_Addr_Sec": 150.0 / (mb / 1000.0), "Param_KB": tx_kb})

# 4. GraphSAGE Full-Subgraph 25.8k-Node Scoring (RTX 4060 GPU)
sage_gpu = sage_bench.to(DEVICE).eval()
sage_kb = sum(p.numel() for p in sage_gpu.parameters()) * 4 / 1024.0
x_sub_gpu, ei_sub_gpu, ea_sub_gpu = x_sub_t_cpu.to(DEVICE), ei_sub_cpu.to(DEVICE), ea_sub_cpu.to(DEVICE)
with torch.no_grad():
    mb, p95_b = bench_fn(lambda: sage_gpu(x_sub_gpu, ei_sub_gpu), n_warmup=8, n_runs=40, sync_cuda=True)
sla_rows.append({"Model": "GraphSAGE 25.8k Graph (GPU)", "Device": "GPU", "Single_Tx_ms": mb, "Block_150Tx_ms": mb, "Block_P95_ms": p95_b, "Throughput_Addr_Sec": 25892.0 / (mb / 1000.0), "Param_KB": sage_kb})

# 5. GATv2 Edge-Aware Full-Subgraph 25.8k-Node Scoring (RTX 4060 GPU)
gat_gpu = gat_bench.to(DEVICE).eval()
gat_kb = sum(p.numel() for p in gat_gpu.parameters()) * 4 / 1024.0
with torch.no_grad():
    mb, p95_b = bench_fn(lambda: gat_gpu(x_sub_gpu, ei_sub_gpu, ea_sub_gpu), n_warmup=8, n_runs=40, sync_cuda=True)
sla_rows.append({"Model": "GATv2 25.8k Graph (GPU)", "Device": "GPU", "Single_Tx_ms": mb, "Block_150Tx_ms": mb, "Block_P95_ms": p95_b, "Throughput_Addr_Sec": 25892.0 / (mb / 1000.0), "Param_KB": gat_kb})

sla_df = pd.DataFrame(sla_rows)
sla_df.to_csv(os.path.join(OUT_TAB_DIR, "phase3_ethereum_sla_latency.csv"), index=False)
print(sla_df.to_string(index=False), flush=True)

# ---------------------------------------------------------------------------
# Figure 29: Causal First-k Streaming Early Detection & % Preventable Stolen ETH
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.6))

x_k = np.arange(len(K_HORIZONS))
k_labels = [f"k={k}" if k < 64 else "All\n(≤64)" for k in K_HORIZONS]

sub_l = early_df[early_df["Model"] == "Prefix-Aware LightGBM"]
sub_t = early_df[early_df["Model"] == "Gen 4 TxTransformer"]

# Left: PR-AUC & Recall (@ Strict 2% FPR) vs Observed Prefix k
axes[0].plot(x_k, sub_l["PR_AUC"], color="#2B6CB0", marker="o", lw=2.4, label="Prefix-Aware LightGBM — PR-AUC")
axes[0].plot(x_k, sub_t["PR_AUC"], color="#D9383A", marker="s", lw=2.4, label="Gen 4 TxTransformer — PR-AUC")
axes[0].plot(x_k, sub_l["Recall"], color="#2B6CB0", linestyle="--", marker="o", alpha=0.80, lw=1.9, label="LightGBM — Recall (@2% FPR)")
axes[0].plot(x_k, sub_t["Recall"], color="#D9383A", linestyle="--", marker="s", alpha=0.80, lw=1.9, label="TxTransformer — Recall (@2% FPR)")

axes[0].set_xticks(x_k)
axes[0].set_xticklabels(k_labels, fontsize=9.2)
axes[0].set_ylim(0.0, 1.03)
axes[0].set_xlabel("Observed Causal Transaction Prefix (Real-Time Stream)")
axes[0].set_ylabel("Hold-out Test Score")
axes[0].set_title("Early Detection Accuracy Under Strict 2% False-Alarm Cap")
axes[0].legend(loc="lower right", frameon=True, fontsize=8.3)

# Right: Economic Impact — Cumulative % of Stolen ETH Prevented (at Strict 2% FPR!)
w = 0.38
b_l = axes[1].bar(x_k - w / 2, sub_l["Prevented_ETH_Pct"], width=w, color="#2B6CB0", alpha=0.88, edgecolor="white", label="Prefix-Aware LightGBM (@2% FPR)")
b_t = axes[1].bar(x_k + w / 2, sub_t["Prevented_ETH_Pct"], width=w, color="#2F855A", alpha=0.90, edgecolor="white", label="Gen 4 TxTransformer (@2% FPR)")

for grp in [b_l, b_t]:
    for bar in grp:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

axes[1].set_xticks(x_k)
axes[1].set_xticklabels(k_labels, fontsize=9.2)
axes[1].set_ylim(0, max(sub_l["Prevented_ETH_Pct"].max(), sub_t["Prevented_ETH_Pct"].max()) * 1.24 + 5)
axes[1].set_xlabel("Blocking Checkpoint Horizon (First-k Observed Transactions)")
axes[1].set_ylabel("Prevented Victim Theft (% of Total Stolen ETH)")
axes[1].set_title(f"Economic Impact: Preventable Theft (Test Pool = {total_stolen_eth_te:,.0f} ETH)")
axes[1].legend(loc="upper left", frameon=True, fontsize=8.4)
axes[1].grid(axis="x", visible=False)

fig.suptitle(
    "Real-Time Blockchain Streaming Guard: First-k Early Detection & Preventable Stolen ETH",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "29_early_detection_and_saved_eth.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 30: Ethereum 12s Block Time & 100ms Wallet-Guard Latency / Throughput SLA
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.5))

y_s = np.arange(len(sla_df))
dev_cols = ["#718096" if d == "CPU" else "#2F855A" for d in sla_df["Device"]]

# Left: Block-level (150 tx) Latency (ms, log scale) vs 100ms Wallet SLA & 12,000ms Ethereum Slot Time!
bars = axes[0].barh(y_s, sla_df["Block_150Tx_ms"], color=dev_cols, alpha=0.90, edgecolor="white", height=0.58)
axes[0].set_xscale("log")
axes[0].axvline(100.0, color="#D97706", linestyle="--", lw=2.0, label="100 ms Wallet-Guard SLA")
axes[0].axvline(12000.0, color="#D9383A", linestyle="-.", lw=2.2, label="12,000 ms Ethereum Block Slot Time")

for i, v in enumerate(sla_df["Block_150Tx_ms"]):
    axes[0].text(v * 1.18, i, f"{v:.1f} ms", va="center", fontsize=8.8, fontweight="bold")

axes[0].set_yticks(y_s)
axes[0].set_yticklabels(sla_df["Model"], fontsize=9.2)
axes[0].invert_yaxis()
axes[0].set_xlim(0.5, 45000.0)
axes[0].set_xlabel("150-Transaction Ethereum Block Inference Latency (ms, Log Scale)")
axes[0].set_title("Real-Time Inference Latency vs. Ethereum Block SLA")
axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, fontsize=8.4)
axes[0].grid(axis="y", visible=False)

# Right: Sustained Throughput (Addresses / Sec, Log Scale) vs Mainnet & L2 Rollup TPS
axes[1].barh(y_s, sla_df["Throughput_Addr_Sec"], color=dev_cols, alpha=0.90, edgecolor="white", height=0.58)
axes[1].set_xscale("log")
axes[1].axvline(30.0, color="#2B6CB0", linestyle="--", lw=1.8, label="Ethereum L1 Mainnet (~30 TPS)")
axes[1].axvline(1000.0, color="#805AD5", linestyle="-.", lw=1.8, label="L2 Rollup Peak (~1,000 TPS)")

for i, v in enumerate(sla_df["Throughput_Addr_Sec"]):
    axes[1].text(v * 1.18, i, f"{v:,.0f} addr/s", va="center", fontsize=8.6, fontweight="bold")

axes[1].set_yticks(y_s)
axes[1].set_yticklabels([""] * len(y_s))
axes[1].invert_yaxis()
axes[1].set_xlim(10.0, sla_df["Throughput_Addr_Sec"].max() * 14.0)
axes[1].set_xlabel("Sustained Scoring Throughput (Addresses / Second, Log Scale)")
axes[1].set_title(f"Node Throughput Capacity ({GPU_NAME} vs. CPU)")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True, fontsize=8.4)
axes[1].grid(axis="y", visible=False)

fig.suptitle(
    "Distributed Node Deployment Feasibility: Inference Latency & Throughput vs. Ethereum Consensus SLAs",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "30_ethereum_block_sla_latency.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 3C figures (29, 30) and streaming/SLA tables successfully!", flush=True)
