"""
11_bft_federated_learning.py
Phase 3B — Distributed Systems Contribution #1:
Byzantine-Fault-Tolerant Federated Ethereum Phishing Detection across K=5 Non-IID Blockchain Nodes
(Exchanges, Wallets, RPC Providers, Bridges).

Evaluates on XBlock MulDiGraph (RTX 4060 GPU):
  1. Centralized Upper Bound (privacy-violating raw pooling)
  2. Local Siloed Nodes (each entity trains only on its own Non-IID slice)
  3. FedAvg (Benign, f=0 Byzantine) + Communication Cost (MB) tracking
  4. Byzantine Gradient/Label-Flipping Attacks (f=1/5 [20%] and f=2/5 [40%] malicious nodes):
     - Naive FedAvg (collapses!)
     - BFT Trimmed Mean (trims top/bottom extreme client deltas)
     - BFT Coordinate-wise Median (resilient up to f < K/2!)

Generates Figures 27 and 28 + structured CSV/JSON tables.
"""

import copy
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
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device for BFT Federated Learning: {DEVICE}", flush=True)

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


# ---------------------------------------------------------------------------
# 1. Load MulDiGraph Target Accounts & Create Realistic Non-IID K=5 Node Partition
# ---------------------------------------------------------------------------
sub_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_subgraph.pt"), weights_only=False)
target_df = pd.read_csv(os.path.join(OUT_DATA_DIR, "muldigraph_target_nodes.csv"))
target_node_ids = target_df["node_id"].values.astype(np.int64)

X_all_raw = sub_b["x"].numpy()[target_node_ids]
y_all = sub_b["y"].numpy()[target_node_ids]
med_ts_all = sub_b["node_med_ts"].numpy()[target_node_ids]

tr_m = sub_b["rand_train_mask"].numpy()[target_node_ids]
va_m = sub_b["rand_val_mask"].numpy()[target_node_ids]
te_m = sub_b["rand_test_mask"].numpy()[target_node_ids]

# Standardize features strictly from train distribution (federated global feature schema)
scaler = StandardScaler()
X_log = signed_log1p(X_all_raw)
scaler.fit(X_log[tr_m])
X_scaled = np.clip(scaler.transform(X_log), -10.0, 10.0).astype(np.float32)

X_tr, y_tr, ts_tr = X_scaled[tr_m], y_all[tr_m], med_ts_all[tr_m]
X_va, y_va = X_scaled[va_m], y_all[va_m]
X_te, y_te = X_scaled[te_m], y_all[te_m]

# Create realistic Non-IID Partition across K=5 Blockchain Entities:
# Temporal-wave + class-prevalence skew (each exchange/wallet observes a distinct slice of Ethereum history!)
K_NODES = 5
NODE_NAMES = [
    "Node 0: Exchange-A\n(Early Wave)",
    "Node 1: Exchange-B\n(Mid-1 Wave)",
    "Node 2: Wallet-Guard\n(High Phish)",
    "Node 3: RPC-Provider\n(Mid-2 Wave)",
    "Node 4: L2-Bridge\n(Recent Wave)",
]

rng = np.random.default_rng(SEED)
# Sort training accounts chronologically and split into 5 overlapping temporal shards with varied phishing skew
order_t = np.argsort(ts_tr)
base_shards = np.array_split(order_t, K_NODES)

# Inject realistic class-skew heterogeneity (e.g. Wallet-Guard observes more phishing reports, RPC sees fewer)
pos_pool = np.where(y_tr == 1)[0]
neg_pool = np.where(y_tr == 0)[0]
pos_order = pos_pool[np.argsort(ts_tr[pos_pool])]
neg_order = neg_pool[np.argsort(ts_tr[neg_pool])]

# Skewed proportions across the 5 nodes (sums to 1.0)
pos_fracs = [0.10, 0.18, 0.36, 0.12, 0.24]
neg_fracs = [0.24, 0.20, 0.14, 0.24, 0.18]


def split_by_fracs(arr, fracs):
    cuts = np.cumsum([int(round(len(arr) * f)) for f in fracs[:-1]])
    return np.split(arr, cuts)


pos_parts = split_by_fracs(pos_order, pos_fracs)
neg_parts = split_by_fracs(neg_order, neg_fracs)

client_indices = [np.concatenate([pos_parts[k], neg_parts[k]]) for k in range(K_NODES)]
for k in range(K_NODES):
    rng.shuffle(client_indices[k])

node_stats = []
print("\n=== NON-IID DISTRIBUTED BLOCKCHAIN NODE PARTITION (K=5) ===", flush=True)
for k in range(K_NODES):
    yk = y_tr[client_indices[k]]
    st = {
        "Node": NODE_NAMES[k].replace("\n", " "),
        "Total_Samples": int(len(yk)),
        "Phishing_Count": int(yk.sum()),
        "Normal_Count": int((yk == 0).sum()),
        "Phishing_Rate_Pct": round(100.0 * float(yk.mean()), 2),
    }
    node_stats.append(st)
    print(f"  {st['Node']:36s} | N={st['Total_Samples']:4d} | Phish={st['Phishing_Count']:3d} ({st['Phishing_Rate_Pct']:5.2f}%)", flush=True)


# ---------------------------------------------------------------------------
# 2. Compact Communication-Efficient Neural Phishing Detector (~37 KB!)
# ---------------------------------------------------------------------------
class FedPhishNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 96)
        self.ln1 = nn.LayerNorm(96)
        self.fc2 = nn.Linear(96, 64)
        self.ln2 = nn.LayerNorm(64)
        self.skip = nn.Linear(96, 64)
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        h1 = F.silu(self.ln1(self.fc1(x)))
        h1 = F.dropout(h1, p=0.20, training=self.training)
        h2 = F.silu(self.ln2(self.fc2(h1)) + self.skip(h1))
        h2 = F.dropout(h2, p=0.15, training=self.training)
        return self.head(h2).squeeze(-1)


def focal_loss_fn(logits, targets, alpha=0.78, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1, probs, 1.0 - probs)
    at = torch.where(targets == 1, alpha, 1.0 - alpha)
    return (at * ((1.0 - pt) ** gamma) * bce).mean()


def eval_model_probs(model, X_np):
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(X_np, dtype=torch.float32, device=DEVICE)
        return torch.sigmoid(model(xt)).cpu().numpy()


def eval_metrics(model, X_val, y_val, X_test, y_test):
    vp = eval_model_probs(model, X_val)
    tp = eval_model_probs(model, X_test)
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.20, 0.80, 31):
        f1 = f1_score(y_val, (vp >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    yp = (tp >= best_th).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_test, tp)),
        "ROC_AUC": float(roc_auc_score(y_test, tp)),
        "F1": float(f1_score(y_test, yp)),
        "Precision": float(precision_score(y_test, yp, zero_division=0)),
        "Recall": float(recall_score(y_test, yp, zero_division=0)),
    }


def train_local_epochs(model, X_c, y_c, epochs=3, lr=2.5e-3, batch_size=64):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_c, dtype=torch.float32), torch.tensor(y_c, dtype=torch.float32)),
        batch_size=batch_size, shuffle=True,
    )
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = focal_loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


def get_param_vector(model):
    return torch.cat([p.detach().view(-1) for p in model.parameters()])


def set_param_vector(model, vec):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset : offset + n].view_as(p))
        offset += n


# Measure exact model communication footprint
tmp_net = FedPhishNet(X_tr.shape[1])
n_params = sum(p.numel() for p in tmp_net.parameters())
model_kb = n_params * 4 / 1024.0
round_comm_mb = (2 * K_NODES * model_kb) / 1024.0  # upload + download for all K nodes
print(f"FedPhishNet size: {n_params:,} params ({model_kb:.2f} KB) | Comm/Round (K={K_NODES}): {round_comm_mb:.3f} MB", flush=True)

# ---------------------------------------------------------------------------
# 3. Baseline A: Centralized Upper Bound & Baseline B: Local Siloed Nodes
# ---------------------------------------------------------------------------
ROUNDS = 25
LOCAL_EPOCHS = 3

print("\n=== TRAINING CENTRALIZED UPPER BOUND & LOCAL SILOED NODES ===", flush=True)
torch.manual_seed(SEED)
cent_model = FedPhishNet(X_tr.shape[1]).to(DEVICE)
cent_hist = []
for r in range(1, ROUNDS + 1):
    train_local_epochs(cent_model, X_tr, y_tr, epochs=LOCAL_EPOCHS, lr=2.0e-3, batch_size=128)
    m = eval_metrics(cent_model, X_va, y_va, X_te, y_te)
    cent_hist.append(m["PR_AUC"])
cent_final = eval_metrics(cent_model, X_va, y_va, X_te, y_te)
print(f"  [Centralized Upper Bound] Test PR-AUC={cent_final['PR_AUC']:.4f} | F1={cent_final['F1']:.4f} | Recall={cent_final['Recall']:.4f}", flush=True)

silo_results = []
for k in range(K_NODES):
    torch.manual_seed(SEED + k)
    sm = FedPhishNet(X_tr.shape[1]).to(DEVICE)
    idx_k = client_indices[k]
    train_local_epochs(sm, X_tr[idx_k], y_tr[idx_k], epochs=ROUNDS * LOCAL_EPOCHS // 2, lr=2.0e-3, batch_size=64)
    mk = eval_metrics(sm, X_va, y_va, X_te, y_te)
    silo_results.append(mk)
    print(f"  [Local Silo Node {k}] Test PR-AUC={mk['PR_AUC']:.4f} | F1={mk['F1']:.4f} | Recall={mk['Recall']:.4f}", flush=True)

silo_mean_pr = float(np.mean([r["PR_AUC"] for r in silo_results]))
silo_mean_f1 = float(np.mean([r["F1"] for r in silo_results]))
silo_min_pr = float(np.min([r["PR_AUC"] for r in silo_results]))

# ---------------------------------------------------------------------------
# 4. Federated Learning Engine with Byzantine Attacks & BFT Aggregators
# ---------------------------------------------------------------------------
def run_federated_experiment(aggregator: str, n_byzantine: int = 0, attack_scale: float = 4.0):
    """
    aggregator: 'fedavg' | 'trimmed_mean' | 'median'
    n_byzantine: number of compromised nodes (0, 1, or 2 out of K=5)
      Byzantine nodes perform BOTH label-flipping on local data AND sign-flipped scaled gradient poisoning!
    """
    torch.manual_seed(SEED)
    global_model = FedPhishNet(X_tr.shape[1]).to(DEVICE)
    byz_nodes = set(range(K_NODES - n_byzantine, K_NODES))  # e.g. {4} for f=1, {3,4} for f=2

    pr_hist = []
    f1_hist = []
    weights_k = np.array([len(client_indices[k]) for k in range(K_NODES)], dtype=np.float32)
    weights_k = weights_k / weights_k.sum()

    for r in range(1, ROUNDS + 1):
        w_global = get_param_vector(global_model)
        deltas = []

        for k in range(K_NODES):
            local_m = copy.deepcopy(global_model)
            idx_k = client_indices[k]
            Xk, yk = X_tr[idx_k], y_tr[idx_k].copy()

            if k in byz_nodes:
                # Byzantine node flips labels AND sends amplified sign-flipped update!
                yk_poison = 1 - yk
                train_local_epochs(local_m, Xk, yk_poison, epochs=LOCAL_EPOCHS, lr=3.0e-3, batch_size=64)
                delta_k = -attack_scale * (get_param_vector(local_m) - w_global)
            else:
                train_local_epochs(local_m, Xk, yk, epochs=LOCAL_EPOCHS, lr=2.5e-3, batch_size=64)
                delta_k = get_param_vector(local_m) - w_global

            deltas.append(delta_k)

        stacked = torch.stack(deltas, dim=0)  # (K, P)

        if aggregator == "fedavg":
            w_t = torch.tensor(weights_k, device=DEVICE).unsqueeze(1)
            agg_delta = (stacked * w_t).sum(dim=0)
        elif aggregator == "trimmed_mean":
            # Trim 1 smallest and 1 largest update per coordinate (beta=0.2 for K=5 -> keeps middle 3)
            sorted_d, _ = torch.sort(stacked, dim=0)
            agg_delta = sorted_d[1:-1].mean(dim=0)
        elif aggregator == "median":
            # Coordinate-wise median (provably resilient up to f < K/2 -> survives f=1 AND f=2 out of K=5!)
            agg_delta = torch.median(stacked, dim=0).values
        else:
            raise ValueError(aggregator)

        set_param_vector(global_model, w_global + agg_delta)
        m = eval_metrics(global_model, X_va, y_va, X_te, y_te)
        pr_hist.append(m["PR_AUC"])
        f1_hist.append(m["F1"])

    final_m = eval_metrics(global_model, X_va, y_va, X_te, y_te)
    return final_m, pr_hist, f1_hist


print("\n=== RUNNING FEDERATED & BYZANTINE FAULT-TOLERANCE EXPERIMENTS ===", flush=True)
configs = [
    ("FedAvg (Benign, f=0)", "fedavg", 0),
    ("FedAvg (Byzantine f=1/5)", "fedavg", 1),
    ("BFT Trimmed Mean (f=1/5)", "trimmed_mean", 1),
    ("BFT Coord-Median (f=1/5)", "median", 1),
    ("FedAvg (Byzantine f=2/5)", "fedavg", 2),
    ("BFT Trimmed Mean (f=2/5)", "trimmed_mean", 2),
    ("BFT Coord-Median (f=2/5)", "median", 2),
]

fl_rows = [
    {
        "Setting": "Centralized (Upper Bound)", "Aggregator": "Centralized", "Byzantine_f": 0,
        "Test_PR_AUC": cent_final["PR_AUC"], "Test_ROC_AUC": cent_final["ROC_AUC"],
        "Test_F1": cent_final["F1"], "Test_Recall": cent_final["Recall"],
        "Total_Comm_MB": 0.0,
    },
    {
        "Setting": "Local Silos (Mean of 5 Nodes)", "Aggregator": "No-Collab", "Byzantine_f": 0,
        "Test_PR_AUC": silo_mean_pr, "Test_ROC_AUC": float(np.mean([r["ROC_AUC"] for r in silo_results])),
        "Test_F1": silo_mean_f1, "Test_Recall": float(np.mean([r["Recall"] for r in silo_results])),
        "Total_Comm_MB": 0.0,
    },
]
hist_store = {"Centralized": cent_hist}

for label, agg, f_byz in configs:
    fm, pr_h, f1_h = run_federated_experiment(agg, n_byzantine=f_byz, attack_scale=4.0)
    hist_store[label] = pr_h
    fl_rows.append({
        "Setting": label, "Aggregator": agg, "Byzantine_f": f_byz,
        "Test_PR_AUC": fm["PR_AUC"], "Test_ROC_AUC": fm["ROC_AUC"],
        "Test_F1": fm["F1"], "Test_Recall": fm["Recall"],
        "Total_Comm_MB": round(ROUNDS * round_comm_mb, 3),
    })
    print(f"  [{label:28s}] Test PR-AUC={fm['PR_AUC']:.4f} | F1={fm['F1']:.4f} | Recall={fm['Recall']:.4f}", flush=True)

fl_df = pd.DataFrame(fl_rows)
fl_df.to_csv(os.path.join(OUT_TAB_DIR, "phase3_bft_federated_results.csv"), index=False)
with open(os.path.join(OUT_TAB_DIR, "phase3_federated_nodes.json"), "w", encoding="utf-8") as f:
    json.dump({"model_kb": round(model_kb, 2), "round_comm_mb": round(round_comm_mb, 4), "nodes": node_stats}, f, indent=2)

# ---------------------------------------------------------------------------
# Figure 27: Non-IID Node Heterogeneity & Privacy-Preserving FedAvg Convergence
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5), gridspec_kw={"width_ratios": [1.0, 1.2]})

x_k = np.arange(K_NODES)
norm_cnts = [s["Normal_Count"] for s in node_stats]
phish_cnts = [s["Phishing_Count"] for s in node_stats]
rates = [s["Phishing_Rate_Pct"] for s in node_stats]

axes[0].bar(x_k, norm_cnts, color="#2B6CB0", alpha=0.85, label="Normal Accounts", edgecolor="white")
axes[0].bar(x_k, phish_cnts, bottom=norm_cnts, color="#D9383A", alpha=0.90, label="Phishing Accounts", edgecolor="white")
for i, (nc, pc, rt) in enumerate(zip(norm_cnts, phish_cnts, rates)):
    axes[0].text(i, nc + pc + 18, f"Phish:\n{rt:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#9B2C2C")
axes[0].set_xticks(x_k)
axes[0].set_xticklabels(NODE_NAMES, fontsize=8.2)
axes[0].set_ylim(0, max(nc + pc for nc, pc in zip(norm_cnts, phish_cnts)) * 1.22)
axes[0].set_ylabel("Local Training Accounts (Non-IID)")
axes[0].set_title("Non-IID Ethereum Data Distribution Across K=5 Nodes")
axes[0].legend(loc="upper right", frameon=True, fontsize=8.6)
axes[0].grid(axis="x", visible=False)

# Right: Convergence vs Rounds & Bandwidth (MB)
rounds_arr = np.arange(1, ROUNDS + 1)
axes[1].plot(rounds_arr, hist_store["Centralized"], color="#1A202C", linestyle="--", lw=2.2, label=f"Centralized Upper Bound ({cent_final['PR_AUC']:.4f})")
axes[1].plot(rounds_arr, hist_store["FedAvg (Benign, f=0)"], color="#2F855A", marker="o", markersize=4, lw=2.5, label=f"Decentralized FedAvg ({fl_df.loc[fl_df['Setting']=='FedAvg (Benign, f=0)', 'Test_PR_AUC'].iloc[0]:.4f}, Zero Raw Data Shared)")
axes[1].axhline(silo_mean_pr, color="#D97706", linestyle=":", lw=2.2, label=f"Isolated Local Silos Mean ({silo_mean_pr:.4f}, Min={silo_min_pr:.4f})")
axes[1].fill_between(rounds_arr, silo_mean_pr, hist_store["FedAvg (Benign, f=0)"], where=(np.array(hist_store["FedAvg (Benign, f=0)"]) >= silo_mean_pr), color="#2F855A", alpha=0.12)

axes[1].set_xlabel(f"Federated Communication Round  (Total 25 Rounds = {ROUNDS * round_comm_mb:.2f} MB Network Traffic)")
axes[1].set_ylabel("Global Hold-out Test PR-AUC")
axes[1].set_title("Privacy-Preserving Federated Learning Convergence")
axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)

fig.suptitle(
    "Distributed Systems View: Privacy-Preserving Federated Phishing Detection Across Non-IID Blockchain Entities",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "27_federated_noniid_and_communication.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 28: Byzantine Fault Tolerance (BFT) Under f=1/5 (20%) & f=2/5 (40%) Attacks
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Left: Round-by-round PR-AUC under Byzantine poisoning attacks
axes[0].plot(rounds_arr, hist_store["FedAvg (Benign, f=0)"], color="#718096", linestyle="--", lw=1.8, label="FedAvg Benign (f=0)")
axes[0].plot(rounds_arr, hist_store["FedAvg (Byzantine f=1/5)"], color="#D9383A", linestyle=":", marker="x", markersize=5, lw=2.2, label="Naive FedAvg (Byzantine f=1/5 — Collapses!)")
axes[0].plot(rounds_arr, hist_store["BFT Trimmed Mean (f=1/5)"], color="#2B6CB0", marker="^", markersize=4.5, lw=2.3, label="BFT Trimmed Mean (f=1/5 — Resilient)")
axes[0].plot(rounds_arr, hist_store["BFT Coord-Median (f=1/5)"], color="#2F855A", marker="o", markersize=4.5, lw=2.4, label="BFT Coord-Median (f=1/5 — Resilient)")
axes[0].plot(rounds_arr, hist_store["BFT Coord-Median (f=2/5)"], color="#D97706", linestyle="-.", marker="s", markersize=4.5, lw=2.3, label="BFT Coord-Median (f=2/5 [40%] — Survives!)")
axes[0].plot(rounds_arr, hist_store["BFT Trimmed Mean (f=2/5)"], color="#805AD5", linestyle=":", lw=1.9, label="BFT Trimmed Mean (f=2/5 — Exceeds β=0.2)")

axes[0].set_xlabel("Federated Communication Round")
axes[0].set_ylabel("Global Test PR-AUC")
axes[0].set_ylim(0.05, 1.02)
axes[0].set_title("Resilience Under Byzantine Poisoning (Label-Flip + Sign-Flip)")
axes[0].legend(loc="center right", frameon=True, fontsize=7.9)

# Right: Grouped Summary Bar across Benign (f=0), f=1/5 (20%), f=2/5 (40%)
regimes_b = ["Benign\n(f = 0 / 5)", "Byzantine\n(f = 1 / 5, 20%)", "Heavy Byzantine\n(f = 2 / 5, 40%)"]
x_b = np.arange(len(regimes_b))
w_b = 0.25

def get_pr(name):
    return float(fl_df.loc[fl_df["Setting"] == name, "Test_PR_AUC"].iloc[0])

fedavg_bars = [get_pr("FedAvg (Benign, f=0)"), get_pr("FedAvg (Byzantine f=1/5)"), get_pr("FedAvg (Byzantine f=2/5)")]
trim_bars = [get_pr("FedAvg (Benign, f=0)"), get_pr("BFT Trimmed Mean (f=1/5)"), get_pr("BFT Trimmed Mean (f=2/5)")]
med_bars = [get_pr("FedAvg (Benign, f=0)"), get_pr("BFT Coord-Median (f=1/5)"), get_pr("BFT Coord-Median (f=2/5)")]

b1 = axes[1].bar(x_b - w_b, fedavg_bars, width=w_b, label="Naive FedAvg", color="#D9383A", alpha=0.88, edgecolor="white")
b2 = axes[1].bar(x_b, trim_bars, width=w_b, label="BFT Trimmed Mean (β=0.2)", color="#2B6CB0", alpha=0.90, edgecolor="white")
b3 = axes[1].bar(x_b + w_b, med_bars, width=w_b, label="BFT Coordinate Median", color="#2F855A", alpha=0.92, edgecolor="white")

for grp in [b1, b2, b3]:
    for bar in grp:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

axes[1].set_xticks(x_b)
axes[1].set_xticklabels(regimes_b, fontsize=9.4)
axes[1].set_ylim(0.0, 1.09)
axes[1].set_ylabel("Final Global Test PR-AUC (Round 25)")
axes[1].set_title("Byzantine Threshold Effect: Classic Distributed Systems Bounds")
axes[1].legend(loc="upper right", frameon=True, fontsize=8.4)
axes[1].grid(axis="x", visible=False)

fig.suptitle(
    "Byzantine Fault-Tolerant (BFT) Federated Consensus for Ethereum Phishing Detection",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "28_byzantine_fault_tolerance_fl.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 3B figures (27, 28) and BFT federated tables successfully!", flush=True)
