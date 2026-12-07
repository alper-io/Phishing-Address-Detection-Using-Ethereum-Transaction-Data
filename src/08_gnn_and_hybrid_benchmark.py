"""
08_gnn_and_hybrid_benchmark.py
Phase 2B — Real Ethereum Phishing Graph Benchmark on Local RTX 4060 GPU (CUDA).
Compares 4 Generations on XBlock MulDiGraph under BOTH Stratified Random & Chronological Temporal Splits:
  - Gen 1A: Tabular-Only LightGBM (18 transactional + temporal features)
  - Gen 1B: Tabular + NetworkX Topology (LightGBM, XGBoost, CatBoost — 22 features)
  - Gen 2 : Multi-Hop Weighted Flow Diffusion Embeddings (Trans2Vec-inspired) + LightGBM
  - Gen 3A: PyG GCN (GPU)
  - Gen 3B: PyG GraphSAGE (Residual + LayerNorm + Focal Loss, GPU)
  - Gen 3C: PyG GATv2 (Multi-Head Edge-Aware Attention with 5D multi-edge features, GPU)
  - Hybrid: Learned GNN Embeddings (GraphSAGE + GATv2) + NetworkX/Tabular -> LightGBM

Generates 4 publication-ready 300 DPI figures (21–24) and benchmark tables.
"""

import json
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & GPU Setup
# ---------------------------------------------------------------------------
OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")
PT_PATH = os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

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
# 1. Load Compact Subgraph Bundle
# ---------------------------------------------------------------------------
bundle = torch.load(PT_PATH, weights_only=False)
X_raw = bundle["x"].numpy()
y_all = bundle["y"].numpy()
feature_names = bundle["feature_names"]
edge_index_dir = bundle["edge_index_dir"]
edge_attr_dir = bundle["edge_attr_dir"]
edge_index_bi = bundle["edge_index_bi"]
edge_attr_bi = bundle["edge_attr_bi"]
node_global_deg = bundle["node_global_deg"].numpy()

N_nodes, N_feats = X_raw.shape
tab_only_idx = [i for i, f in enumerate(feature_names) if not f.startswith("nx_")]
nx_only_idx = [i for i, f in enumerate(feature_names) if f.startswith("nx_")]

print(f"Loaded MulDiGraph Subgraph: {N_nodes:,} nodes | {edge_index_dir.size(1):,} directed edges | {N_feats} features ({len(tab_only_idx)} tabular + {len(nx_only_idx)} NetworkX)", flush=True)


def signed_log1p(arr: np.ndarray) -> np.ndarray:
    return np.sign(arr) * np.log1p(np.abs(arr))


def compute_metrics(y_true, y_prob, thr=0.5):
    yp = (y_prob >= thr).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "F1": float(f1_score(y_true, yp)),
        "Precision": float(precision_score(y_true, yp, zero_division=0)),
        "Recall": float(recall_score(y_true, yp, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, yp)),
    }


def tune_threshold_on_val(y_val, prob_val):
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.15, 0.85, 71):
        f1 = f1_score(y_val, (prob_val >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


# ---------------------------------------------------------------------------
# 2. Generation 2: Weighted ETH-Flow Structural Graph Embeddings (Trans2Vec-Inspired)
# ---------------------------------------------------------------------------
print("Computing Gen 2 Weighted Multi-Hop Structural Embeddings (SVD on ETH-weighted transition matrix)...", flush=True)
t_svd = time.perf_counter()
src_np = edge_index_dir[0].numpy()
dst_np = edge_index_dir[1].numpy()
# Edge weight combines log1p(sum_eth) + log1p(tx_count)
w_eth = (edge_attr_dir[:, 1].numpy() + 0.5 * edge_attr_dir[:, 0].numpy() + 0.5).astype(np.float32)

# Build normalized directed & reverse random-walk transition matrices (A_out and A_in)
A_out = sparse.csr_matrix((w_eth, (src_np, dst_np)), shape=(N_nodes, N_nodes))
A_in = sparse.csr_matrix((w_eth, (dst_np, src_np)), shape=(N_nodes, N_nodes))
deg_out = np.asarray(A_out.sum(axis=1)).ravel()
deg_in = np.asarray(A_in.sum(axis=1)).ravel()
P_out = sparse.diags(1.0 / np.maximum(deg_out, 1e-8)) @ A_out
P_in = sparse.diags(1.0 / np.maximum(deg_in, 1e-8)) @ A_in

# 1-hop + 2-hop weighted random-walk proximity representation via TruncatedSVD (16-dim out + 16-dim in)
svd_out = TruncatedSVD(n_components=16, random_state=SEED)
svd_in = TruncatedSVD(n_components=16, random_state=SEED)
emb_rw_out = svd_out.fit_transform(P_out + 0.5 * (P_out @ P_out))
emb_rw_in = svd_in.fit_transform(P_in + 0.5 * (P_in @ P_in))
X_gen2_emb = np.hstack([emb_rw_out, emb_rw_in]).astype(np.float32)
print(f"Computed 32-dim Weighted Random-Walk Structural Embeddings in {time.perf_counter() - t_svd:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# 3. Generation 3: PyTorch Geometric GNN Architectures (GCN, GraphSAGE, GATv2)
# ---------------------------------------------------------------------------
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        at = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        return (at * ((1.0 - pt) ** self.gamma) * bce).mean()


class ResidualGCN(nn.Module):
    def __init__(self, in_dim, hid_dim=128, emb_dim=64, dropout=0.30):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hid_dim)
        self.conv1 = GCNConv(hid_dim, hid_dim)
        self.ln1 = nn.LayerNorm(hid_dim)
        self.conv2 = GCNConv(hid_dim, emb_dim)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.skip = nn.Linear(hid_dim, emb_dim)
        self.head = nn.Linear(emb_dim, 1)
        self.dropout = dropout

    def encode(self, x, edge_index, edge_attr=None):
        h0 = F.silu(self.in_proj(x))
        h1 = self.ln1(F.silu(self.conv1(h0, edge_index)) + h0)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self.ln2(F.silu(self.conv2(h1, edge_index)) + self.skip(h1))
        return h2

    def forward(self, x, edge_index, edge_attr=None):
        emb = self.encode(x, edge_index, edge_attr)
        return self.head(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1), emb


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

    def encode(self, x, edge_index, edge_attr=None):
        h0 = F.silu(self.in_proj(x))
        h1 = self.ln1(F.silu(self.conv1(h0, edge_index)) + h0)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self.ln2(F.silu(self.conv2(h1, edge_index)) + h1)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h3 = self.ln3(F.silu(self.conv3(h2, edge_index)) + self.skip(h2))
        return h3

    def forward(self, x, edge_index, edge_attr=None):
        emb = self.encode(x, edge_index, edge_attr)
        return self.head(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1), emb


class EdgeAwareGATv2(nn.Module):
    def __init__(self, in_dim, edge_dim=5, hid_dim=32, heads=4, emb_dim=64, dropout=0.30):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hid_dim * heads)
        self.conv1 = GATv2Conv(hid_dim * heads, hid_dim, heads=heads, edge_dim=edge_dim, dropout=0.15)
        self.ln1 = nn.LayerNorm(hid_dim * heads)
        self.conv2 = GATv2Conv(hid_dim * heads, emb_dim, heads=1, concat=False, edge_dim=edge_dim, dropout=0.15)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.skip = nn.Linear(hid_dim * heads, emb_dim)
        self.head = nn.Linear(emb_dim, 1)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr, return_attn=False):
        h0 = F.silu(self.in_proj(x))
        h1 = self.ln1(F.silu(self.conv1(h0, edge_index, edge_attr=edge_attr)) + h0)
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        if return_attn:
            h2_raw, (att_ei, att_alpha) = self.conv2(
                h1, edge_index, edge_attr=edge_attr, return_attention_weights=True
            )
            emb = self.ln2(F.silu(h2_raw) + self.skip(h1))
            logits = self.head(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1)
            return logits, emb, att_ei, att_alpha
        h2_raw = self.conv2(h1, edge_index, edge_attr=edge_attr)
        emb = self.ln2(F.silu(h2_raw) + self.skip(h1))
        logits = self.head(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1)
        return logits, emb


def train_gnn_gpu(model, x_t, edge_index_t, edge_attr_t, y_t, tr_mask_t, va_mask_t, epochs=160, lr=2.5e-3):
    model = model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = BinaryFocalLoss(alpha=0.78, gamma=2.0)

    best_val_pr = -1.0
    best_state = None
    history = {"epoch": [], "loss": [], "val_pr_auc": []}

    y_va_np = y_t[va_mask_t].detach().cpu().numpy()

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits, _ = model(x_t, edge_index_t, edge_attr_t)
        loss = criterion(logits[tr_mask_t], y_t[tr_mask_t].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        scheduler.step()

        if ep % 5 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                val_logits, _ = model(x_t, edge_index_t, edge_attr_t)
                val_probs = torch.sigmoid(val_logits[va_mask_t]).cpu().numpy()
                val_pr = float(average_precision_score(y_va_np, val_probs))
            history["epoch"].append(ep)
            history["loss"].append(float(loss.item()))
            history["val_pr_auc"].append(val_pr)
            if val_pr > best_val_pr:
                best_val_pr = val_pr
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        logits, emb = model(x_t, edge_index_t, edge_attr_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        emb_np = emb.cpu().numpy()
    return model, probs, emb_np, history


# ---------------------------------------------------------------------------
# 4. Run Complete Benchmark Under BOTH Random & Temporal Splits
# ---------------------------------------------------------------------------
splits = [
    ("Stratified_Random", bundle["rand_train_mask"].numpy(), bundle["rand_val_mask"].numpy(), bundle["rand_test_mask"].numpy()),
    ("Temporal_Split", bundle["temp_train_mask"].numpy(), bundle["temp_val_mask"].numpy(), bundle["temp_test_mask"].numpy()),
]

all_rows = []
rand_artifacts = {}  # Keep curves, embeddings, attention, hybrid SHAP from Stratified_Random split

edge_index_gpu = edge_index_bi.to(DEVICE)
edge_attr_gpu = edge_attr_bi.to(DEVICE)
y_gpu = torch.tensor(y_all, dtype=torch.long, device=DEVICE)

for split_name, tr_m, va_m, te_m in splits:
    print(f"\n================ {split_name} ================", flush=True)
    y_tr, y_va, y_te = y_all[tr_m], y_all[va_m], y_all[te_m]
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    print(f"Train={tr_m.sum():,} (Phish {100*y_tr.mean():.1f}%) | Val={va_m.sum():,} | Test={te_m.sum():,} (Phish {100*y_te.mean():.1f}%)", flush=True)

    # Strictly fit scaler on TRAIN nodes only (zero transductive scaling leakage!)
    scaler = StandardScaler()
    X_log = signed_log1p(X_raw)
    scaler.fit(X_log[tr_m])
    X_scaled = np.clip(scaler.transform(X_log), -10.0, 10.0).astype(np.float32)

    x_gpu = torch.tensor(X_scaled, dtype=torch.float32, device=DEVICE)
    tr_t = torch.tensor(tr_m, dtype=torch.bool, device=DEVICE)
    va_t = torch.tensor(va_m, dtype=torch.bool, device=DEVICE)

    split_test_probs = {}

    def record(gen, m_name, val_p, test_p, elapsed):
        th = tune_threshold_on_val(y_va, val_p)
        m = compute_metrics(y_te, test_p, thr=th)
        row = {
            "Split": split_name,
            "Generation": gen,
            "Model": m_name,
            "Val_PR_AUC": float(average_precision_score(y_va, val_p)),
            "Val_Best_Thr": round(th, 3),
            "Test_PR_AUC": m["PR_AUC"],
            "Test_ROC_AUC": m["ROC_AUC"],
            "Test_F1": m["F1"],
            "Test_Precision": m["Precision"],
            "Test_Recall": m["Recall"],
            "Test_MCC": m["MCC"],
            "Train_Time_Sec": round(elapsed, 2),
        }
        all_rows.append(row)
        split_test_probs[m_name] = test_p
        print(
            f"  [{gen:7s} | {m_name:30s}] Test PR-AUC={m['PR_AUC']:.4f} | ROC-AUC={m['ROC_AUC']:.4f} | "
            f"F1={m['F1']:.4f} | Recall={m['Recall']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    # --- Gen 1A: Tabular-Only LightGBM (18 features, NO NetworkX) ---
    t0 = time.perf_counter()
    lgb_tab = LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        random_state=SEED, n_jobs=4, verbose=-1,
    )
    lgb_tab.fit(X_raw[tr_m][:, tab_only_idx], y_tr)
    record("Gen 1A", "LightGBM (Tabular Only, 18f)", lgb_tab.predict_proba(X_raw[va_m][:, tab_only_idx])[:, 1], lgb_tab.predict_proba(X_raw[te_m][:, tab_only_idx])[:, 1], time.perf_counter() - t0)

    # --- Gen 1B: Tabular + NetworkX Graph Features (22 features) ---
    for m_label, clf in [
        ("LightGBM (+NetworkX, 22f)", LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, random_state=SEED, n_jobs=4, verbose=-1)),
        ("XGBoost (+NetworkX, 22f)", XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=6, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=4)),
        ("CatBoost (+NetworkX, 22f)", CatBoostClassifier(iterations=500, learning_rate=0.05, depth=6, scale_pos_weight=spw, eval_metric="Logloss", random_seed=SEED, verbose=0, thread_count=4)),
    ]:
        t0 = time.perf_counter()
        clf.fit(X_raw[tr_m], y_tr)
        record("Gen 1B", m_label, clf.predict_proba(X_raw[va_m])[:, 1], clf.predict_proba(X_raw[te_m])[:, 1], time.perf_counter() - t0)

    # --- Gen 2: Weighted Random-Walk Structural Embeddings (Trans2Vec-inspired) + LightGBM ---
    t0 = time.perf_counter()
    X_g2_tr = np.hstack([X_raw[tr_m], X_gen2_emb[tr_m]])
    X_g2_va = np.hstack([X_raw[va_m], X_gen2_emb[va_m]])
    X_g2_te = np.hstack([X_raw[te_m], X_gen2_emb[te_m]])
    lgb_g2 = LGBMClassifier(
        n_estimators=450, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.75, scale_pos_weight=spw,
        random_state=SEED, n_jobs=4, verbose=-1,
    )
    lgb_g2.fit(X_g2_tr, y_tr)
    record("Gen 2", "Weighted-Walk Emb + LightGBM", lgb_g2.predict_proba(X_g2_va)[:, 1], lgb_g2.predict_proba(X_g2_te)[:, 1], time.perf_counter() - t0)

    # --- Gen 3A: PyG Residual GCN (RTX 4060 GPU) ---
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    gcn_model, gcn_probs, gcn_emb, gcn_hist = train_gnn_gpu(
        ResidualGCN(N_feats, hid_dim=128, emb_dim=64, dropout=0.30),
        x_gpu, edge_index_gpu, edge_attr_gpu, y_gpu, tr_t, va_t, epochs=160, lr=2.5e-3,
    )
    record("Gen 3", "PyG GCN (RTX 4060 GPU)", gcn_probs[va_m], gcn_probs[te_m], time.perf_counter() - t0)

    # --- Gen 3B: PyG Residual GraphSAGE (RTX 4060 GPU) ---
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    sage_model, sage_probs, sage_emb, sage_hist = train_gnn_gpu(
        ResidualGraphSAGE(N_feats, hid_dim=128, emb_dim=64, dropout=0.30),
        x_gpu, edge_index_gpu, edge_attr_gpu, y_gpu, tr_t, va_t, epochs=160, lr=2.5e-3,
    )
    record("Gen 3", "PyG GraphSAGE (RTX 4060 GPU)", sage_probs[va_m], sage_probs[te_m], time.perf_counter() - t0)

    # --- Gen 3C: PyG Edge-Aware GATv2 (RTX 4060 GPU) ---
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    gat_model, gat_probs, gat_emb, gat_hist = train_gnn_gpu(
        EdgeAwareGATv2(N_feats, edge_dim=edge_attr_bi.size(1), hid_dim=32, heads=4, emb_dim=64, dropout=0.30),
        x_gpu, edge_index_gpu, edge_attr_gpu, y_gpu, tr_t, va_t, epochs=160, lr=2.5e-3,
    )
    record("Gen 3", "PyG GATv2 Edge-Aware (GPU)", gat_probs[va_m], gat_probs[te_m], time.perf_counter() - t0)

    # --- Hybrid: GraphSAGE + GATv2 Learned Embeddings + Tabular/NetworkX -> LightGBM ---
    # Use compact 16-dim SVD of GNN embeddings fitted on TRAIN nodes to prevent overfitting in GBDT
    t0 = time.perf_counter()
    gnn_concat = np.hstack([sage_emb, gat_emb])
    svd_gnn = TruncatedSVD(n_components=16, random_state=SEED)
    svd_gnn.fit(gnn_concat[tr_m])
    gnn_16 = svd_gnn.transform(gnn_concat).astype(np.float32)

    X_hyb_tr = np.hstack([X_raw[tr_m], gnn_16[tr_m]])
    X_hyb_va = np.hstack([X_raw[va_m], gnn_16[va_m]])
    X_hyb_te = np.hstack([X_raw[te_m], gnn_16[te_m]])
    hyb_feat_names = feature_names + [f"GNN_Emb_{k+1:02d}" for k in range(16)]

    lgb_hyb = LGBMClassifier(
        n_estimators=450, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.75, scale_pos_weight=spw,
        random_state=SEED, n_jobs=4, verbose=-1,
    )
    lgb_hyb.fit(X_hyb_tr, y_tr)
    hyb_va_p = lgb_hyb.predict_proba(X_hyb_va)[:, 1]
    hyb_te_p = lgb_hyb.predict_proba(X_hyb_te)[:, 1]
    record("Hybrid", "Hybrid GNN(SAGE+GAT)+LightGBM", hyb_va_p, hyb_te_p, time.perf_counter() - t0)

    # Soft Probability Fusion: 0.50 LightGBM(+NX) + 0.25 GraphSAGE + 0.25 GATv2
    t0 = time.perf_counter()
    lgb_nx_va = LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw, random_state=SEED, n_jobs=4, verbose=-1).fit(X_raw[tr_m], y_tr)
    fus_va_p = 0.50 * lgb_nx_va.predict_proba(X_raw[va_m])[:, 1] + 0.25 * sage_probs[va_m] + 0.25 * gat_probs[va_m]
    fus_te_p = 0.50 * lgb_nx_va.predict_proba(X_raw[te_m])[:, 1] + 0.25 * sage_probs[te_m] + 0.25 * gat_probs[te_m]
    record("Hybrid", "Ensemble Fusion (LGB+SAGE+GAT)", fus_va_p, fus_te_p, time.perf_counter() - t0)

    if split_name == "Stratified_Random":
        # Extract GATv2 edge attention weights for Hub-Node Noise Analysis!
        gat_model.eval()
        with torch.no_grad():
            _, _, att_ei, att_alpha = gat_model(x_gpu, edge_index_gpu, edge_attr_gpu, return_attn=True)
        rand_artifacts = {
            "y_te": y_te,
            "te_mask": te_m,
            "test_probs": split_test_probs,
            "histories": {"GCN": gcn_hist, "GraphSAGE": sage_hist, "GATv2": gat_hist},
            "sage_emb": sage_emb,
            "att_ei": att_ei.cpu().numpy(),
            "att_alpha": att_alpha.squeeze(-1).cpu().numpy(),
            "lgb_hyb": lgb_hyb,
            "X_hyb_te": X_hyb_te,
            "hyb_feat_names": hyb_feat_names,
        }

res_df = pd.DataFrame(all_rows)
res_df.to_csv(os.path.join(OUT_TAB_DIR, "phase2_gnn_benchmark_results.csv"), index=False)

# ---------------------------------------------------------------------------
# Figure 21: Generation 1 -> 2 -> 3 -> Hybrid Benchmark (Random vs Temporal Split)
# ---------------------------------------------------------------------------
gen_colors = {
    "Gen 1A": "#718096",
    "Gen 1B": "#2B6CB0",
    "Gen 2": "#805AD5",
    "Gen 3": "#D9383A",
    "Hybrid": "#2F855A",
}

fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), sharey=True)
rand_sub = res_df[res_df["Split"] == "Stratified_Random"].reset_index(drop=True)
temp_sub = res_df[res_df["Split"] == "Temporal_Split"].reset_index(drop=True)

y_pos = np.arange(len(rand_sub))
colors = [gen_colors[g] for g in rand_sub["Generation"]]

for ax, sub_df, title in [
    (axes[0], rand_sub, "Stratified Random Split (60/20/20)"),
    (axes[1], temp_sub, "Chronological Temporal Split (Future Phishing Test)"),
]:
    pr_vals = sub_df["Test_PR_AUC"].values
    f1_vals = sub_df["Test_F1"].values

    bars_pr = ax.barh(y_pos - 0.18, pr_vals, height=0.35, color=colors, alpha=0.92, edgecolor="white", label="Test PR-AUC")
    bars_f1 = ax.barh(y_pos + 0.18, f1_vals, height=0.35, color=colors, alpha=0.45, edgecolor="#2D3748", hatch="//", label="Test F1-Score")

    best_pr_i = int(np.argmax(pr_vals))
    bars_pr[best_pr_i].set_edgecolor("#1A202C")
    bars_pr[best_pr_i].set_linewidth(2.0)

    lo = max(0.45, min(pr_vals.min(), f1_vals.min()) - 0.08)
    ax.set_xlim(lo, min(1.04, max(pr_vals.max(), f1_vals.max()) + 0.09))
    for i, (p, f1) in enumerate(zip(pr_vals, f1_vals)):
        fw = "bold" if i == best_pr_i else "normal"
        ax.text(p + 0.005, i - 0.18, f"PR={p:.4f}", va="center", fontsize=8.0, fontweight=fw)
        ax.text(f1 + 0.005, i + 0.18, f"F1={f1:.4f}", va="center", fontsize=7.8, color="#2D3748")

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Hold-out Test Score")
    ax.grid(axis="y", visible=False)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([f"[{g}] {m}" for g, m in zip(rand_sub["Generation"], rand_sub["Model"])], fontsize=9.0)
axes[0].invert_yaxis()

from matplotlib.patches import Patch
leg_h = [
    Patch(facecolor=gen_colors["Gen 1A"], label="Gen 1A: Tabular Only"),
    Patch(facecolor=gen_colors["Gen 1B"], label="Gen 1B: +NetworkX Topology"),
    Patch(facecolor=gen_colors["Gen 2"], label="Gen 2: Weighted Walk Emb"),
    Patch(facecolor=gen_colors["Gen 3"], label="Gen 3: PyG GNN (GPU)"),
    Patch(facecolor=gen_colors["Hybrid"], label="Hybrid: GNN + GBDT"),
    Patch(facecolor="white", edgecolor="#2D3748", hatch="//", label="Hatched Bar = Test F1"),
]
fig.legend(handles=leg_h, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=3, frameon=True, fontsize=8.8)

fig.suptitle(
    "Phase 2 Multi-Generation Benchmark on XBlock MulDiGraph (RTX 4060 GPU): Gen 1 → Gen 2 → Gen 3 GNN → Hybrid",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "21_gnn_generation_benchmark.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 22: GPU Training Curves (GCN, GraphSAGE, GATv2) & Test Precision-Recall Curves
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))

gnn_palette = {"GCN": "#718096", "GraphSAGE": "#2B6CB0", "GATv2": "#D9383A"}
for name, hist in rand_artifacts["histories"].items():
    axes[0].plot(hist["epoch"], hist["val_pr_auc"], lw=2.3, marker="o", markersize=3.5, color=gnn_palette[name], label=f"PyG {name} (Peak Val PR-AUC={max(hist['val_pr_auc']):.4f})")
axes[0].set_xlabel("Training Epoch (RTX 4060 GPU)")
axes[0].set_ylabel("Validation PR-AUC")
axes[0].set_title("PyTorch Geometric Validation Convergence Curves")
axes[0].legend(loc="lower right", frameon=True, fontsize=8.8)

# Right: Test Precision-Recall Curves across key generations
pr_plot_models = [
    ("LightGBM (Tabular Only, 18f)", "#718096", ":"),
    ("LightGBM (+NetworkX, 22f)", "#2B6CB0", "--"),
    ("PyG GCN (RTX 4060 GPU)", "#805AD5", "-."),
    ("PyG GraphSAGE (RTX 4060 GPU)", "#D97706", "-"),
    ("PyG GATv2 Edge-Aware (GPU)", "#D9383A", "-"),
    ("Ensemble Fusion (LGB+SAGE+GAT)", "#2F855A", "-"),
]
y_te_r = rand_artifacts["y_te"]
for m_name, col, ls in pr_plot_models:
    p = rand_artifacts["test_probs"][m_name]
    prec, rec, _ = precision_recall_curve(y_te_r, p)
    ap = average_precision_score(y_te_r, p)
    lw = 2.6 if "Fusion" in m_name else 1.8
    axes[1].plot(rec, prec, color=col, linestyle=ls, lw=lw, label=f"{m_name} (AP={ap:.4f})")

axes[1].axhline(y_te_r.mean(), color="k", linestyle="--", lw=1.0, alpha=0.5, label=f"No-Skill ({y_te_r.mean():.3f})")
axes[1].set_xlabel("Recall (Phishing Detection Rate)")
axes[1].set_ylabel("Precision")
axes[1].set_title("Hold-out Test Precision–Recall Curves (MulDiGraph)")
axes[1].legend(loc="lower left", frameon=True, fontsize=8.1)

fig.suptitle(
    "PyTorch Geometric Learning Dynamics & Multi-Generation Discrimination Performance",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "22_gnn_training_and_curves.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 23: GraphSAGE 2D Latent Embeddings (t-SNE) & GATv2 Hub-Noise Attention Analysis
# ---------------------------------------------------------------------------
print("Computing 2D t-SNE on GraphSAGE test node embeddings & GATv2 attention audit...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8))

te_mask_r = rand_artifacts["te_mask"]
emb_te = rand_artifacts["sage_emb"][te_mask_r]
tsne = TSNE(n_components=2, perplexity=35, random_state=SEED, init="pca", learning_rate="auto")
emb_2d = tsne.fit_transform(emb_te)

mask0 = (y_te_r == 0)
mask1 = (y_te_r == 1)
axes[0].scatter(emb_2d[mask0, 0], emb_2d[mask0, 1], c="#2B6CB0", s=14, alpha=0.45, edgecolors="none", label=f"Normal Accounts (n={mask0.sum()})")
axes[0].scatter(emb_2d[mask1, 0], emb_2d[mask1, 1], c="#D9383A", s=22, alpha=0.82, edgecolors="white", linewidths=0.3, label=f"Phishing Accounts (n={mask1.sum()})")
axes[0].set_xlabel("t-SNE Dimension 1")
axes[0].set_ylabel("t-SNE Dimension 2")
axes[0].set_title("GraphSAGE 64-D Node Embeddings (Hold-out Test Set)")
axes[0].legend(loc="best", frameon=True, fontsize=9.0)

# Right: GATv2 Learned Attention Weight Analysis (Regular Counterparties vs Mega-Hub Exchanges!)
att_ei = rand_artifacts["att_ei"]
att_alpha = rand_artifacts["att_alpha"]
src_e, dst_e = att_ei[0], att_ei[1]

# Filter edges pointing into labeled test target nodes (excluding self-loops)
non_self = (src_e != dst_e) & te_mask_r[dst_e]
src_deg_e = node_global_deg[src_e[non_self]]
dst_is_phish = y_all[dst_e[non_self]]
alpha_sub = att_alpha[non_self]

deg_buckets = pd.cut(
    src_deg_e,
    bins=[0, 10, 100, 500, 1e9],
    labels=["Low-Deg\n(1–10)", "Mid-Deg\n(11–100)", "High-Deg\n(101–500)", "Mega-Hub\n(>500)"],
)
att_df = pd.DataFrame({
    "Neighbor_Type": deg_buckets,
    "Attention": alpha_sub,
    "Target_Class": np.where(dst_is_phish == 1, "Phishing Target", "Normal Target"),
})

sns.barplot(
    data=att_df, x="Neighbor_Type", y="Attention", hue="Target_Class",
    palette={"Normal Target": "#2B6CB0", "Phishing Target": "#D9383A"},
    errorbar=("ci", 95), alpha=0.88, ax=axes[1],
)
axes[1].set_xlabel("Source Neighbor Degree Regime (Global MulDiGraph)")
axes[1].set_ylabel("Mean GATv2 Learned Edge Attention Weight (α)")
axes[1].set_title("GATv2 Attention Audit: Filtering Mega-Hub / Exchange Noise")
axes[1].legend(title="Target Account", frameon=True, fontsize=8.8)
axes[1].grid(axis="x", visible=False)

fig.suptitle(
    "GNN Explainability: Learned Latent Representation & Attention Mechanism on Hub Nodes",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "23_gnn_embeddings_and_gat_attention.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 24: Hybrid GNN + LightGBM TreeSHAP Explainability
# ---------------------------------------------------------------------------
print("Computing TreeSHAP for Hybrid GNN(GraphSAGE+GATv2)+LightGBM model...", flush=True)
hyb_mod = rand_artifacts["lgb_hyb"]
X_hyb_te = rand_artifacts["X_hyb_te"]
hyb_names = rand_artifacts["hyb_feat_names"]

exp_h = shap.TreeExplainer(hyb_mod)
sv_h = exp_h.shap_values(X_hyb_te)
if isinstance(sv_h, list):
    sv_h = np.asarray(sv_h[1], dtype=float)
elif np.asarray(sv_h).ndim == 3:
    sv_h = np.asarray(sv_h, dtype=float)[:, :, 1]
else:
    sv_h = np.asarray(sv_h, dtype=float)

mean_abs_h = np.mean(np.abs(sv_h), axis=0)
cats = []
for f in hyb_names:
    if f.startswith("GNN_Emb_"):
        cats.append("Deep GNN Embedding")
    elif f.startswith("nx_"):
        cats.append("NetworkX Topology")
    else:
        cats.append("Transactional / Temporal")

hyb_shap_df = pd.DataFrame({
    "Feature": hyb_names,
    "MeanAbsSHAP": mean_abs_h,
    "Source": cats,
}).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
hyb_shap_df.to_csv(os.path.join(OUT_TAB_DIR, "phase2_hybrid_shap_importance.csv"), index=False)

src_share = hyb_shap_df.groupby("Source")["MeanAbsSHAP"].sum()
src_share_pct = (src_share / src_share.sum() * 100.0).to_dict()
with open(os.path.join(OUT_TAB_DIR, "phase2_hybrid_shap_shares.json"), "w", encoding="utf-8") as f:
    json.dump({k: round(float(v), 2) for k, v in src_share_pct.items()}, f, indent=2)

print("Hybrid Model SHAP Attribution Shares (%):", {k: round(float(v), 2) for k, v in src_share_pct.items()}, flush=True)

fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.35, 0.9]})
src_colors = {
    "Transactional / Temporal": "#2B6CB0",
    "NetworkX Topology": "#D97706",
    "Deep GNN Embedding": "#2F855A",
}

top15_h = hyb_shap_df.head(15).iloc[::-1]
bcols = [src_colors[s] for s in top15_h["Source"]]
axes[0].barh(top15_h["Feature"], top15_h["MeanAbsSHAP"], color=bcols, alpha=0.90, edgecolor="white")
for i, v in enumerate(top15_h["MeanAbsSHAP"]):
    axes[0].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
axes[0].set_xlim(0, top15_h["MeanAbsSHAP"].max() * 1.18)
axes[0].set_xlabel("Mean |SHAP Value| (Hybrid GNN + LightGBM)")
axes[0].set_title("Top 15 Features in Hybrid GNN + LightGBM Model")
axes[0].grid(axis="y", visible=False)
axes[0].legend(
    handles=[Patch(facecolor=c, label=lbl) for lbl, c in src_colors.items()],
    loc="lower right", frameon=True, fontsize=8.6,
)

# Right: Donut chart of modality attribution share
ordered_lbls = ["Deep GNN Embedding", "Transactional / Temporal", "NetworkX Topology"]
ordered_vals = [src_share_pct.get(k, 0.0) for k in ordered_lbls]
ordered_cols = [src_colors[k] for k in ordered_lbls]
wedges, texts, autotexts = axes[1].pie(
    ordered_vals,
    labels=ordered_lbls,
    autopct="%1.1f%%",
    startangle=130,
    colors=ordered_cols,
    pctdistance=0.76,
    wedgeprops={"width": 0.44, "edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 9.8, "fontweight": "bold"},
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(10.5)
axes[1].text(0, 0, "Total\n|SHAP|\nShare", ha="center", va="center", fontsize=11, fontweight="bold", color="#2D3748")
axes[1].set_title("Modality Contribution Breakdown")

fig.suptitle(
    "Hybrid Explainability: How GNN Embeddings, NetworkX Topology & Transaction Stats Combine",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "24_hybrid_gnn_shap_explainability.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 2B figures (21–24) and tables successfully!", flush=True)
