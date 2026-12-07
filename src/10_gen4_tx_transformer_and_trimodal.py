"""
10_gen4_tx_transformer_and_trimodal.py
Phase 3A — Generation 4 (BERT4ETH-Inspired Transaction Sequence Transformer with Self-Supervised
Masked Transaction Modeling Pretraining) + Tri-Modal Hybrid (LMAE4Eth-Inspired:
Gen 4 TxTransformer + Gen 3 GraphSAGE + Gen 1 NetworkX/Tabular LightGBM).

Runs on local NVIDIA RTX 4060 GPU (CUDA) under BOTH Stratified Random & Chronological Temporal Splits.
Generates Figures 25 and 26 + saves trained TxTransformer weights for Phase 3C streaming & latency SLA.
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
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.nn import SAGEConv

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")
OUT_MOD_DIR = os.path.join("results", "models")
os.makedirs(OUT_MOD_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)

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


def tune_threshold(y_val, p_val):
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.15, 0.85, 71):
        f1 = f1_score(y_val, (p_val >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th


# ---------------------------------------------------------------------------
# 1. Load Sequence & Subgraph Bundles (Exact 1:1 Target Alignment)
# ---------------------------------------------------------------------------
seq_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_sequences.pt"), weights_only=False)
sub_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt"), weights_only=False)

seq_feats_raw = seq_b["seq_feats"].numpy()  # (N_t, 64, 6)
seq_mask_all = seq_b["seq_mask"].numpy()    # (N_t, 64) True = valid tx
seq_raw_eth = seq_b["seq_raw_eth"].numpy()
seq_raw_dir = seq_b["seq_raw_dir"].numpy()
seq_lengths = seq_b["seq_lengths"].numpy()
y_targets = seq_b["y"].numpy()
target_node_ids = seq_b["node_ids"].numpy()

X_sub_raw = sub_b["x"].numpy()
y_sub_all = sub_b["y"].numpy()
edge_index_bi = sub_b["edge_index_bi"].to(DEVICE)

N_targets, MAX_L, TOK_DIM = seq_feats_raw.shape
print(f"Loaded Sequences: {N_targets:,} accounts x L={MAX_L} x {TOK_DIM}D tokens", flush=True)


# ---------------------------------------------------------------------------
# 2. Gen 4 Model: BERT4ETH-Inspired Transaction Sequence Transformer (MTM + Fine-Tune)
# ---------------------------------------------------------------------------
class TxTransformerBlock(nn.Module):
    """Explicit Pre-Norm Transformer block returning optional multi-head attention weights."""
    def __init__(self, d_model=96, nhead=4, d_ff=256, dropout=0.20):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None, need_weights=False):
        h = self.ln1(x)
        attn_out, attn_w = self.attn(
            h, h, h, key_padding_mask=key_padding_mask, need_weights=need_weights, average_attn_weights=True
        )
        x = x + self.drop1(attn_out)
        x = x + self.ff(self.ln2(x))
        return x, attn_w


class TxTransformer(nn.Module):
    """
    4th-Generation Transaction Sequence Transformer (BERT4ETH-style):
      - Supports Self-Supervised Masked Transaction Modeling (MTM) pretraining
      - Supports Supervised Phishing Classification via [CLS] + Masked-Mean Pooling
    """
    def __init__(self, tok_dim=6, max_len=64, d_model=96, nhead=4, n_layers=3, dropout=0.20):
        super().__init__()
        self.tok_dim = tok_dim
        self.max_len = max_len
        self.d_model = d_model

        self.tok_proj = nn.Sequential(
            nn.Linear(tok_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Embedding(max_len + 1, d_model)

        self.blocks = nn.ModuleList([
            TxTransformerBlock(d_model=d_model, nhead=nhead, d_ff=d_model * 3, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)

        # Self-supervised MTM reconstruction head (predicts masked token attributes)
        self.mtm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, tok_dim),
        )

        # Supervised phishing classification head ([CLS] + masked mean -> 64D emb -> logit)
        self.emb_proj = nn.Sequential(
            nn.Linear(d_model * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(64, 1)

    def encode_sequence(self, x_tok, valid_mask, mlm_mask=None, return_attn=False):
        """
        x_tok: (B, L, tok_dim)
        valid_mask: (B, L) bool (True = valid tx, False = padding)
        mlm_mask: optional (B, L) bool (True = replace with [MASK] token)
        """
        B, L, _ = x_tok.shape
        h = self.tok_proj(x_tok)
        if mlm_mask is not None:
            mask_tok = self.mask_token.expand(B, L, -1)
            h = torch.where(mlm_mask.unsqueeze(-1), mask_tok, h)

        cls_t = self.cls_token.expand(B, 1, -1)
        seq = torch.cat([cls_t, h], dim=1)  # (B, L+1, D)
        pos_ids = torch.arange(L + 1, device=x_tok.device).unsqueeze(0)
        seq = seq + self.pos_emb(pos_ids)

        # key_padding_mask: True means IGNORE position
        cls_valid = torch.ones((B, 1), dtype=torch.bool, device=x_tok.device)
        full_valid = torch.cat([cls_valid, valid_mask], dim=1)
        pad_mask = ~full_valid

        last_attn = None
        for idx, blk in enumerate(self.blocks):
            need_w = return_attn and (idx == len(self.blocks) - 1)
            seq, attn_w = blk(seq, key_padding_mask=pad_mask, need_weights=need_w)
            if need_w:
                last_attn = attn_w

        seq = self.final_ln(seq)
        return seq, last_attn

    def forward_mtm(self, x_tok, valid_mask, mlm_mask):
        seq, _ = self.encode_sequence(x_tok, valid_mask, mlm_mask=mlm_mask, return_attn=False)
        tx_out = seq[:, 1:, :]  # exclude [CLS]
        return self.mtm_head(tx_out)

    def forward(self, x_tok, valid_mask, return_attn=False):
        seq, last_attn = self.encode_sequence(x_tok, valid_mask, mlm_mask=None, return_attn=return_attn)
        cls_repr = seq[:, 0, :]
        tx_repr = seq[:, 1:, :]
        w = valid_mask.unsqueeze(-1).float()
        mean_repr = (tx_repr * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)
        emb = self.emb_proj(torch.cat([cls_repr, mean_repr], dim=-1))
        logits = self.cls_head(emb).squeeze(-1)
        if return_attn:
            return logits, emb, last_attn
        return logits, emb


class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.78, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        at = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        return (at * ((1.0 - pt) ** self.gamma) * bce).mean()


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
        h1 = F.dropout(h1, p=self.dropout, training=self.training)
        h2 = self.ln2(F.silu(self.conv2(h1, edge_index)) + h1)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        emb = self.ln3(F.silu(self.conv3(h2, edge_index)) + self.skip(h2))
        logits = self.head(F.dropout(emb, p=self.dropout, training=self.training)).squeeze(-1)
        return logits, emb


def normalize_sequences(seq_raw, valid_mask, tr_mask):
    """Standardize sequence token features strictly on valid tokens in TRAIN accounts."""
    tr_valid_tokens = seq_raw[tr_mask][valid_mask[tr_mask]]
    mean = tr_valid_tokens.mean(axis=0)
    std = np.maximum(tr_valid_tokens.std(axis=0), 1e-6)
    out = (seq_raw - mean) / std
    out = np.clip(out, -10.0, 10.0).astype(np.float32)
    out[~valid_mask] = 0.0
    return out, mean.astype(np.float32), std.astype(np.float32)


def pretrain_mtm(model, X_seq_tr, M_tr, epochs=35, batch_size=128, lr=2e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ds = TensorDataset(torch.tensor(X_seq_tr), torch.tensor(M_tr))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    mtm_losses = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss, n_batches = 0.0, 0
        for bx, bm in loader:
            bx, bm = bx.to(DEVICE), bm.to(DEVICE)
            # Mask 25% of valid transaction tokens
            rand_m = (torch.rand_like(bm.float()) < 0.25) & bm
            if not rand_m.any():
                continue
            opt.zero_grad()
            pred = model.forward_mtm(bx, bm, rand_m)
            loss = F.smooth_l1_loss(pred[rand_m], bx[rand_m])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()
        mtm_losses.append(tot_loss / max(n_batches, 1))
    return model, mtm_losses


def finetune_transformer(model, X_seq, M_all, y_all, tr_m, va_m, epochs=45, batch_size=128, lr=1.2e-3):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = BinaryFocalLoss(alpha=0.78, gamma=2.0)

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_seq[tr_m]), torch.tensor(M_all[tr_m]), torch.tensor(y_all[tr_m], dtype=torch.float32)),
        batch_size=batch_size, shuffle=True,
    )
    X_va_t = torch.tensor(X_seq[va_m], device=DEVICE)
    M_va_t = torch.tensor(M_all[va_m], device=DEVICE)
    y_va_np = y_all[va_m]

    best_val_pr = -1.0
    best_state = None
    val_hist = []

    for ep in range(1, epochs + 1):
        model.train()
        for bx, bm, by in tr_loader:
            bx, bm, by = bx.to(DEVICE), bm.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            logits, _ = model(bx, bm)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_logits, _ = model(X_va_t, M_va_t)
            va_p = torch.sigmoid(va_logits).cpu().numpy()
            va_pr = float(average_precision_score(y_va_np, va_p))
        val_hist.append(va_pr)
        if va_pr > best_val_pr:
            best_val_pr = va_pr
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()

    # Infer probabilities & 64D embeddings for all target accounts in batches
    all_probs, all_embs = [], []
    eval_loader = DataLoader(TensorDataset(torch.tensor(X_seq), torch.tensor(M_all)), batch_size=256, shuffle=False)
    with torch.no_grad():
        for bx, bm in eval_loader:
            bx, bm = bx.to(DEVICE), bm.to(DEVICE)
            lg, eb = model(bx, bm)
            all_probs.append(torch.sigmoid(lg).cpu().numpy())
            all_embs.append(eb.cpu().numpy())
    return model, np.concatenate(all_probs), np.vstack(all_embs), val_hist


def train_sage_quick(X_sub_s, tr_sub_m, va_sub_m, epochs=150):
    torch.manual_seed(SEED)
    model = ResidualGraphSAGE(X_sub_s.shape[1], hid_dim=128, emb_dim=64, dropout=0.30).to(DEVICE)
    x_g = torch.tensor(X_sub_s, dtype=torch.float32, device=DEVICE)
    y_g = torch.tensor(y_sub_all, dtype=torch.long, device=DEVICE)
    tr_t = torch.tensor(tr_sub_m, dtype=torch.bool, device=DEVICE)
    va_t = torch.tensor(va_sub_m, dtype=torch.bool, device=DEVICE)
    y_va_np = y_sub_all[va_sub_m]

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = BinaryFocalLoss(alpha=0.78, gamma=2.0)

    best_pr, best_st = -1.0, None
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        lg, _ = model(x_g, edge_index_bi)
        loss = crit(lg[tr_t], y_g[tr_t].float())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if ep % 5 == 0:
            model.eval()
            with torch.no_grad():
                vp = torch.sigmoid(model(x_g, edge_index_bi)[0][va_t]).cpu().numpy()
                pr = float(average_precision_score(y_va_np, vp))
            if pr > best_pr:
                best_pr = pr
                best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
    model.eval()
    with torch.no_grad():
        lg, emb = model(x_g, edge_index_bi)
        return model, torch.sigmoid(lg).cpu().numpy(), emb.cpu().numpy()


# ---------------------------------------------------------------------------
# 3. Run Gen 4 (Scratch vs MTM Pretrained) + Tri-Modal Hybrid on Both Splits
# ---------------------------------------------------------------------------
splits = [
    (
        "Stratified_Random",
        seq_b["rand_train_mask"].numpy(), seq_b["rand_val_mask"].numpy(), seq_b["rand_test_mask"].numpy(),
        sub_b["rand_train_mask"].numpy(), sub_b["rand_val_mask"].numpy(), sub_b["rand_test_mask"].numpy(),
    ),
    (
        "Temporal_Split",
        seq_b["temp_train_mask"].numpy(), seq_b["temp_val_mask"].numpy(), seq_b["temp_test_mask"].numpy(),
        sub_b["temp_train_mask"].numpy(), sub_b["temp_val_mask"].numpy(), sub_b["temp_test_mask"].numpy(),
    ),
]

gen4_rows = []
rand_viz_data = {}

for split_name, tr_m, va_m, te_m, tr_sub_m, va_sub_m, te_sub_m in splits:
    print(f"\n================ {split_name} (Gen 4 & Tri-Modal) ================", flush=True)
    y_tr, y_va, y_te = y_targets[tr_m], y_targets[va_m], y_targets[te_m]
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

    X_seq_norm, seq_mean, seq_std = normalize_sequences(seq_feats_raw, seq_mask_all, tr_m)

    # Fit GraphSAGE & Tabular+NX LightGBM on the exact same split for Tri-Modal Fusion
    sc_sub = StandardScaler()
    X_sub_log = signed_log1p(X_sub_raw)
    sc_sub.fit(X_sub_log[tr_sub_m])
    X_sub_scaled = np.clip(sc_sub.transform(X_sub_log), -10.0, 10.0).astype(np.float32)

    sage_mod, sage_probs_full, sage_emb_full = train_sage_quick(X_sub_scaled, tr_sub_m, va_sub_m)
    sage_probs_t = sage_probs_full[target_node_ids]
    sage_emb_t = sage_emb_full[target_node_ids]

    X_tab_t = X_sub_raw[target_node_ids]
    lgb_nx = LGBMClassifier(
        n_estimators=400, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        random_state=SEED, n_jobs=4, verbose=-1,
    ).fit(X_tab_t[tr_m], y_tr)
    lgb_va_p = lgb_nx.predict_proba(X_tab_t[va_m])[:, 1]
    lgb_te_p = lgb_nx.predict_proba(X_tab_t[te_m])[:, 1]

    def log_row(gen, m_name, vp, tp, sec):
        th = tune_threshold(y_va, vp)
        m = compute_metrics(y_te, tp, thr=th)
        row = {
            "Split": split_name, "Generation": gen, "Model": m_name,
            "Val_PR_AUC": float(average_precision_score(y_va, vp)),
            "Val_Best_Thr": round(th, 3),
            "Test_PR_AUC": m["PR_AUC"], "Test_ROC_AUC": m["ROC_AUC"],
            "Test_F1": m["F1"], "Test_Precision": m["Precision"],
            "Test_Recall": m["Recall"], "Test_MCC": m["MCC"],
            "Train_Time_Sec": round(sec, 2),
        }
        gen4_rows.append(row)
        print(
            f"  [{gen:9s} | {m_name:34s}] Test PR-AUC={m['PR_AUC']:.4f} | ROC-AUC={m['ROC_AUC']:.4f} | "
            f"F1={m['F1']:.4f} | Recall={m['Recall']:.4f} ({sec:.1f}s)",
            flush=True,
        )

    # --- Gen 4A: TxTransformer From Scratch (No Pretraining) ---
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    tx_scratch = TxTransformer(tok_dim=TOK_DIM, max_len=MAX_L, d_model=96, nhead=4, n_layers=3, dropout=0.20)
    tx_scratch, scr_probs, scr_emb, scr_val_hist = finetune_transformer(
        tx_scratch, X_seq_norm, seq_mask_all, y_targets, tr_m, va_m, epochs=45, lr=1.5e-3,
    )
    log_row("Gen 4", "TxTransformer (From Scratch, GPU)", scr_probs[va_m], scr_probs[te_m], time.perf_counter() - t0)

    # --- Gen 4B: TxTransformer Self-Supervised MTM Pretrained (BERT4ETH-style) ---
    t0 = time.perf_counter()
    torch.manual_seed(SEED)
    tx_pre = TxTransformer(tok_dim=TOK_DIM, max_len=MAX_L, d_model=96, nhead=4, n_layers=3, dropout=0.20)
    tx_pre, mtm_losses = pretrain_mtm(tx_pre, X_seq_norm[tr_m], seq_mask_all[tr_m], epochs=35, lr=2e-3)
    tx_pre, pre_probs, pre_emb, pre_val_hist = finetune_transformer(
        tx_pre, X_seq_norm, seq_mask_all, y_targets, tr_m, va_m, epochs=45, lr=1.0e-3,
    )
    log_row("Gen 4", "TxTransformer (MTM Pretrained)", pre_probs[va_m], pre_probs[te_m], time.perf_counter() - t0)

    # --- Tri-Modal Hybrid A: Feature-Level Stacking (TxTransformer Emb + GraphSAGE Emb + NetworkX/Tab -> LightGBM) ---
    t0 = time.perf_counter()
    svd_tx = TruncatedSVD(n_components=12, random_state=SEED).fit(pre_emb[tr_m])
    svd_gr = TruncatedSVD(n_components=12, random_state=SEED).fit(sage_emb_t[tr_m])
    X_tri_all = np.hstack([X_tab_t, svd_gr.transform(sage_emb_t), svd_tx.transform(pre_emb)])
    lgb_tri = LGBMClassifier(
        n_estimators=450, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.75, scale_pos_weight=spw,
        random_state=SEED, n_jobs=4, verbose=-1,
    ).fit(X_tri_all[tr_m], y_tr)
    log_row("Tri-Modal", "Tri-Modal Hybrid (Tx+SAGE+LGB)", lgb_tri.predict_proba(X_tri_all[va_m])[:, 1], lgb_tri.predict_proba(X_tri_all[te_m])[:, 1], time.perf_counter() - t0)

    # --- Tri-Modal Hybrid B: Tri-Modal Soft Fusion (LMAE4Eth-inspired: 0.40 LGB + 0.35 SAGE + 0.25 TxTransformer) ---
    t0 = time.perf_counter()
    tri_fus_va = 0.40 * lgb_va_p + 0.35 * sage_probs_t[va_m] + 0.25 * pre_probs[va_m]
    tri_fus_te = 0.40 * lgb_te_p + 0.35 * sage_probs_t[te_m] + 0.25 * pre_probs[te_m]
    log_row("Tri-Modal", "Tri-Modal Fusion (LGB+SAGE+Tx)", tri_fus_va, tri_fus_te, time.perf_counter() - t0)

    if split_name == "Stratified_Random":
        # Persist trained TxTransformer + normalizer + GraphSAGE for Phase 3C streaming & latency SLA!
        torch.save(
            {
                "tx_state_dict": {k: v.cpu() for k, v in tx_pre.state_dict().items()},
                "seq_mean": seq_mean,
                "seq_std": seq_std,
                "sage_state_dict": {k: v.cpu() for k, v in sage_mod.state_dict().items()},
                "sub_scaler_mean": sc_sub.mean_,
                "sub_scaler_scale": sc_sub.scale_,
            },
            os.path.join(OUT_MOD_DIR, "phase3_tx_and_sage.pt"),
        )

        # Pick an interpretable, high-confidence test phishing account with 12–28 transactions for attention plot
        te_indices = np.where(te_m)[0]
        best_case_i = None
        for idx_i in te_indices:
            if y_targets[idx_i] == 1 and pre_probs[idx_i] > 0.90 and 12 <= seq_lengths[idx_i] <= 28:
                # Prefer one that has BOTH incoming victim txs and at least 1 outgoing cash-out tx
                dirs_i = seq_raw_dir[idx_i, : seq_lengths[idx_i]]
                if (dirs_i == 1).sum() >= 6 and (dirs_i == -1).sum() >= 1:
                    best_case_i = int(idx_i)
                    break
        if best_case_i is None:
            cand = [i for i in te_indices if y_targets[i] == 1 and pre_probs[i] > 0.85]
            best_case_i = int(cand[0])

        tx_pre.eval()
        with torch.no_grad():
            bx = torch.tensor(X_seq_norm[best_case_i : best_case_i + 1], device=DEVICE)
            bm = torch.tensor(seq_mask_all[best_case_i : best_case_i + 1], device=DEVICE)
            _, _, attn_mat = tx_pre(bx, bm, return_attn=True)
            # [CLS] token attention over transaction positions [1 .. L_i]
            L_case = int(seq_lengths[best_case_i])
            cls_attn = attn_mat[0, 0, 1 : 1 + L_case].cpu().numpy()

        rand_viz_data = {
            "mtm_losses": mtm_losses,
            "scr_val_hist": scr_val_hist,
            "pre_val_hist": pre_val_hist,
            "case_idx": best_case_i,
            "case_prob": float(pre_probs[best_case_i]),
            "case_len": L_case,
            "case_eth": seq_raw_eth[best_case_i, :L_case],
            "case_dir": seq_raw_dir[best_case_i, :L_case],
            "case_attn": cls_attn,
        }

gen4_df = pd.DataFrame(gen4_rows)
gen4_df.to_csv(os.path.join(OUT_TAB_DIR, "phase3_gen4_trimodal_results.csv"), index=False)

# Merge with Phase 2 results for a unified 4-Generation comparison chart!
p2_df = pd.read_csv(os.path.join(OUT_TAB_DIR, "phase2_gnn_benchmark_results.csv"))
keep_p2 = [
    "LightGBM (Tabular Only, 18f)",
    "LightGBM (+NetworkX, 22f)",
    "Weighted-Walk Emb + LightGBM",
    "PyG GCN (RTX 4060 GPU)",
    "PyG GraphSAGE (RTX 4060 GPU)",
    "PyG GATv2 Edge-Aware (GPU)",
]
unified_df = pd.concat([p2_df[p2_df["Model"].isin(keep_p2)], gen4_df], ignore_index=True)
unified_df.to_csv(os.path.join(OUT_TAB_DIR, "unified_4gen_benchmark.csv"), index=False)

# ---------------------------------------------------------------------------
# Figure 25: Unified 4-Generation + Tri-Modal Evolution Benchmark
# ---------------------------------------------------------------------------
gen_palette = {
    "Gen 1A": "#718096",
    "Gen 1B": "#2B6CB0",
    "Gen 2": "#805AD5",
    "Gen 3": "#D97706",
    "Gen 4": "#D9383A",
    "Tri-Modal": "#2F855A",
}

fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.6), sharey=True)
r_u = unified_df[unified_df["Split"] == "Stratified_Random"].reset_index(drop=True)
t_u = unified_df[unified_df["Split"] == "Temporal_Split"].reset_index(drop=True)

y_pos = np.arange(len(r_u))
cols_u = [gen_palette[g] for g in r_u["Generation"]]

for ax, sub_u, title in [
    (axes[0], r_u, "Stratified Random Split (60/20/20)"),
    (axes[1], t_u, "Chronological Temporal Split (Future Phishing Waves)"),
]:
    pr_v = sub_u["Test_PR_AUC"].values
    f1_v = sub_u["Test_F1"].values
    b_pr = ax.barh(y_pos - 0.18, pr_v, height=0.35, color=cols_u, alpha=0.92, edgecolor="white")
    ax.barh(y_pos + 0.18, f1_v, height=0.35, color=cols_u, alpha=0.42, edgecolor="#2D3748", hatch="//")

    best_i = int(np.argmax(pr_v))
    b_pr[best_i].set_edgecolor("#1A202C")
    b_pr[best_i].set_linewidth(2.0)

    lo = max(0.50, min(pr_v.min(), f1_v.min()) - 0.07)
    ax.set_xlim(lo, min(1.05, max(pr_v.max(), f1_v.max()) + 0.10))
    for i, (pv, fv) in enumerate(zip(pr_v, f1_v)):
        ax.text(pv + 0.004, i - 0.18, f"PR={pv:.4f}", va="center", fontsize=8.0, fontweight="bold" if i == best_i else "normal")
        ax.text(fv + 0.004, i + 0.18, f"F1={fv:.4f}", va="center", fontsize=7.8, color="#2D3748")

    ax.set_title(title)
    ax.set_xlabel("Hold-out Test Score")
    ax.grid(axis="y", visible=False)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels([f"[{g}] {m}" for g, m in zip(r_u["Generation"], r_u["Model"])], fontsize=8.9)
axes[0].invert_yaxis()

from matplotlib.patches import Patch
handles_u = [Patch(facecolor=c, label=lbl) for lbl, c in gen_palette.items()] + [
    Patch(facecolor="white", edgecolor="#2D3748", hatch="//", label="Hatched = Test F1")
]
fig.legend(handles=handles_u, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=True, fontsize=8.8)
fig.suptitle(
    "Complete 4-Generation Evolution on XBlock MulDiGraph: Tabular → Walk → GNN → TxTransformer → Tri-Modal Hybrid",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "25_gen4_transformer_and_trimodal_benchmark.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 26: MTM Self-Supervised Pretraining & Sequence Self-Attention Inspection
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.6, 5.6), gridspec_kw={"width_ratios": [1.0, 1.25]})

# Left: Fine-tuning Validation PR-AUC (MTM Pretrained vs Scratch) + inset MTM loss
ep_ft = np.arange(1, len(rand_viz_data["pre_val_hist"]) + 1)
axes[0].plot(ep_ft, rand_viz_data["scr_val_hist"], color="#718096", linestyle="--", lw=2.0, label=f"From Scratch (Peak={max(rand_viz_data['scr_val_hist']):.4f})")
axes[0].plot(ep_ft, rand_viz_data["pre_val_hist"], color="#D9383A", lw=2.5, label=f"MTM Self-Supervised Pretrained (Peak={max(rand_viz_data['pre_val_hist']):.4f})")
axes[0].set_xlabel("Fine-Tuning Epoch (RTX 4060 GPU)")
axes[0].set_ylabel("Validation PR-AUC")
axes[0].set_title("Effect of Self-Supervised MTM Pretraining (BERT4ETH-Style)")
axes[0].legend(loc="lower right", frameon=True, fontsize=8.6)

# Inset showing MTM Pretraining Loss convergence
ax_in = axes[0].inset_axes([0.48, 0.24, 0.48, 0.36])
ax_in.plot(np.arange(1, len(rand_viz_data["mtm_losses"]) + 1), rand_viz_data["mtm_losses"], color="#2B6CB0", lw=1.8)
ax_in.set_title("MTM Pretraining Loss", fontsize=8.5)
ax_in.set_xlabel("Pretrain Ep", fontsize=7.5)
ax_in.set_ylabel("SmoothL1", fontsize=7.5)
ax_in.tick_params(labelsize=7)

# Right: Real Phishing Account Chronological Sequence + TxTransformer [CLS] Attention Weights
L_c = rand_viz_data["case_len"]
t_steps = np.arange(1, L_c + 1)
eth_c = np.log1p(rand_viz_data["case_eth"])
dir_c = rand_viz_data["case_dir"]
att_c = rand_viz_data["case_attn"]

bar_cols = ["#D9383A" if d == 1 else "#2B6CB0" for d in dir_c]
axes[1].bar(t_steps, eth_c, color=bar_cols, alpha=0.72, edgecolor="white", label="log1p(ETH)  [Red=Inflow, Blue=Outflow]")
axes[1].set_xlabel("Chronological Transaction Step (Oldest → Newest)")
axes[1].set_ylabel("log1p(Transaction ETH Amount)", color="#2D3748")
axes[1].set_xticks(t_steps)

ax_r = axes[1].twinx()
ax_r.spines["right"].set_visible(True)
ax_r.plot(t_steps, att_c, color="#1A202C", marker="o", lw=2.3, markersize=5.5, label="TxTransformer [CLS] Attention (α)")
ax_r.set_ylabel("Transformer [CLS] Attention Weight", color="#1A202C")

axes[1].set_title(
    f"Chronological Phishing Sequence & Transformer Attention (Pred Prob={rand_viz_data['case_prob']:.3f}, L={L_c})",
    fontsize=11.2,
)
# Combined legend
h_leg = [
    Patch(facecolor="#D9383A", alpha=0.75, label="Incoming Victim Transfer (ETH)"),
    Patch(facecolor="#2B6CB0", alpha=0.75, label="Outgoing Cash-Out Transfer (ETH)"),
    plt.Line2D([0], [0], color="#1A202C", marker="o", lw=2.2, label="TxTransformer Attention Weight"),
]
axes[1].legend(handles=h_leg, loc="upper left", frameon=True, fontsize=8.2)

fig.suptitle(
    "Generation 4 TxTransformer: Self-Supervised Pretraining & Sequence-Level Attention Explainability",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "26_transformer_pretraining_and_seq_attention.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 3A figures (25, 26) and trained models successfully!", flush=True)
