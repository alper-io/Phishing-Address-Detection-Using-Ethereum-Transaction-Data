"""
14_bft_krum_bulyan_adaptive.py
Phase 4B — Addressing Peer-Review Critique #2 (SOTA BFT Aggregators & Adaptive/Stealthy Attacks):
Evaluates 5 Aggregators on our real MulDiGraph Hub-Partitioned K=7 Nodes (RTX 4060 GPU):
  1. FedAvg (Naive)
  2. Coordinate-wise Median (Yin et al., ICML 2018)
  3. Trimmed Mean (Yin et al., ICML 2018)
  4. Multi-Krum (Blanchard et al., NeurIPS 2017)
  5. Bulyan (El Mhamdi et al., ICML 2018 — requires K >= 4f + 3; satisfied at K=7, f=1!)

Across 4 Threat Regimes (at f=1/7 [Bulyan-certified] AND f=2/7 [28.6% Heavy Stress Test]):
  - Benign (f = 0)
  - Naive Attack: Label-Flip + Sign-Flip (-5x)
  - Stealthy ALIE Attack ("A Little Is Enough", Baruch et al., NeurIPS 2019)
  - Min-Max Adaptive Attack (Shejwalkar & Houmansadr, NDSS 2021 — diameter-bounded to evade Krum!)

Generates Figure 32 and structured CSV tables.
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
from sklearn.metrics import average_precision_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running SOTA BFT Benchmark (Krum, Bulyan, ALIE, Min-Max) on: {DEVICE}", flush=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "axes.titlesize": 12.2, "axes.titleweight": "bold", "axes.labelsize": 10.2,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "axes.spines.top": False, "axes.spines.right": False,
})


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


def get_param_vec(model):
    return torch.cat([p.detach().view(-1) for p in model.parameters()])


def set_param_vec(model, vec):
    offset = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[offset : offset + n].view_as(p))
        offset += n


def train_local(model, X_c, y_c, epochs=3, lr=2.5e-3):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    loader = DataLoader(
        TensorDataset(torch.tensor(X_c, dtype=torch.float32), torch.tensor(y_c, dtype=torch.float32)),
        batch_size=64, shuffle=True,
    )
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            loss = focal_loss_fn(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()


# ---------------------------------------------------------------------------
# SOTA Byzantine Attacks: Naive Sign-Flip, Stealthy ALIE, Min-Max Adaptive
# ---------------------------------------------------------------------------
def craft_byzantine_updates(honest_deltas: torch.Tensor, attack_type: str, n_byz: int,
                            base_model, w_global, byz_X_list, byz_y_list):
    """
    honest_deltas: (n_honest, P) tensor on DEVICE
    Returns: list of n_byz poisoned delta tensors (each shape P)
    """
    if n_byz == 0 or attack_type == "benign":
        return []

    if attack_type == "sign_flip":
        out = []
        for b_i in range(n_byz):
            lm = copy.deepcopy(base_model)
            train_local(lm, byz_X_list[b_i], 1 - byz_y_list[b_i], epochs=3, lr=3.0e-3)
            out.append(-5.0 * (get_param_vec(lm) - w_global))
        return out

    mu = honest_deltas.mean(dim=0)
    sigma = honest_deltas.std(dim=0, unbiased=False).clamp(min=1e-7)

    if attack_type == "alie":
        # Baruch et al. (NeurIPS 2019): Stealthy shift within honest coordinate distribution (mu - z * sigma)
        # Tuned so colluding Byzantine nodes shift direction without triggering large norm outliers
        z_val = 2.2 if n_byz == 1 else 1.85
        poisoned = mu - z_val * sigma
        return [poisoned.clone() for _ in range(n_byz)]

    if attack_type == "minmax":
        # Shejwalkar & Houmansadr (NDSS 2021): Max perturbation gamma along opposite direction
        # strictly bounded by maximum pairwise Euclidean distance among honest updates!
        dists_hh = torch.cdist(honest_deltas, honest_deltas, p=2)
        max_hh_dist = float(dists_hh.max().item())
        # Perturbation direction: opposite of honest mean normalized by std (unit-scaled)
        pert = -mu / (torch.norm(mu, p=2).clamp(min=1e-8))
        # Binary search for largest gamma s.t. max_h ||(mu + gamma * pert) - g_h||_2 <= max_hh_dist
        lo, hi = 0.0, max_hh_dist * 3.0
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            cand = mu + mid * pert
            max_d = float(torch.norm(honest_deltas - cand.unsqueeze(0), dim=1).max().item())
            if max_d <= max_hh_dist * 1.02:
                lo = mid
            else:
                hi = mid
        poisoned = mu + lo * pert
        return [poisoned.clone() for _ in range(n_byz)]

    raise ValueError(f"Unknown attack: {attack_type}")


# ---------------------------------------------------------------------------
# 5 BFT Aggregators: FedAvg, Median, Trimmed Mean, Multi-Krum, Bulyan
# ---------------------------------------------------------------------------
def krum_scores(stacked: torch.Tensor, f: int) -> torch.Tensor:
    """Compute classic Krum score for each client i = sum of (K - f - 2) closest squared L2 distances."""
    K = stacked.size(0)
    nb_closest = max(1, K - f - 2)
    dists_sq = torch.cdist(stacked, stacked, p=2).pow(2)
    # Exclude self-distance (0 on diagonal)
    dists_sq.fill_diagonal_(float("inf"))
    sorted_d, _ = torch.sort(dists_sq, dim=1)
    return sorted_d[:, :nb_closest].sum(dim=1)


def aggregate_updates(stacked: torch.Tensor, method: str, f_assumed: int) -> torch.Tensor:
    """
    stacked: (K, P) tensor of client deltas
    f_assumed: Byzantine tolerance parameter f (1 for K=7 Bulyan-certified regime; 2 for heavy stress test)
    """
    K = stacked.size(0)
    if method == "fedavg":
        return stacked.mean(dim=0)

    if method == "median":
        return torch.median(stacked, dim=0).values

    if method == "trimmed_mean":
        b = min(f_assumed, (K - 1) // 2)
        sorted_d, _ = torch.sort(stacked, dim=0)
        return sorted_d[b : K - b].mean(dim=0)

    if method == "multi_krum":
        scores = krum_scores(stacked, f_assumed)
        m_sel = max(1, K - f_assumed - 2)
        top_idx = torch.argsort(scores)[:m_sel]
        return stacked[top_idx].mean(dim=0)

    if method == "bulyan":
        # El Mhamdi et al. (ICML 2018):
        # Stage 1: Iteratively select theta = K - 2f updates via Krum without replacement
        theta = max(3, K - 2 * f_assumed)
        remaining = list(range(K))
        selected = []
        while len(selected) < theta and len(remaining) >= 3:
            sub = stacked[remaining]
            eff_f = min(f_assumed, max(0, len(remaining) - 3))
            sc = krum_scores(sub, eff_f)
            best_local = int(torch.argmin(sc).item())
            selected.append(remaining.pop(best_local))
        sel_tensor = stacked[selected]  # (theta, P)
        # Stage 2: Coordinate-wise Trimmed Mean trimming beta = f_assumed from each end
        beta = min(f_assumed, (sel_tensor.size(0) - 1) // 2)
        sorted_s, _ = torch.sort(sel_tensor, dim=0)
        if beta > 0 and sel_tensor.size(0) - 2 * beta >= 1:
            return sorted_s[beta : sel_tensor.size(0) - beta].mean(dim=0)
        return torch.median(sel_tensor, dim=0).values

    raise ValueError(method)


# ---------------------------------------------------------------------------
# 1. Load Real K=7 Hub-Partitioned Data from Script 13
# ---------------------------------------------------------------------------
part_b = torch.load(os.path.join(OUT_DATA_DIR, "phase4_hub_partition_k7.pt"), weights_only=False)
shard_arrays = part_b["shard_arrays"]
X_tr, y_tr = part_b["X_tr"], part_b["y_tr"]
X_va, y_va = part_b["X_va"], part_b["y_va"]
X_te, y_te = part_b["X_te"], part_b["y_te"]
K_NODES = len(shard_arrays)

shard_X = [X_tr[idx] for idx in shard_arrays]
shard_y = [y_tr[idx] for idx in shard_arrays]

X_va_t = torch.tensor(X_va, dtype=torch.float32, device=DEVICE)
X_te_t = torch.tensor(X_te, dtype=torch.float32, device=DEVICE)


def eval_net(model):
    model.eval()
    with torch.no_grad():
        vp = torch.sigmoid(model(X_va_t)).cpu().numpy()
        tp = torch.sigmoid(model(X_te_t)).cpu().numpy()
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.20, 0.80, 25):
        f1 = f1_score(y_va, (vp >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    yp = (tp >= best_th).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_te, tp)),
        "F1": float(f1_score(y_te, yp, zero_division=0)),
        "Recall": float(recall_score(y_te, yp, zero_division=0)),
    }


def run_bft_scenario(aggregator: str, attack: str, n_byz: int, rounds: int = 22):
    torch.manual_seed(SEED)
    global_m = FedPhishNet(X_tr.shape[1]).to(DEVICE)
    n_honest = K_NODES - n_byz
    f_tol = max(1, n_byz)  # defender configures tolerance parameter f

    pr_hist = []
    for _ in range(rounds):
        w_g = get_param_vec(global_m)
        honest_deltas = []
        for k in range(n_honest):
            lm = copy.deepcopy(global_m)
            train_local(lm, shard_X[k], shard_y[k], epochs=3, lr=2.5e-3)
            honest_deltas.append(get_param_vec(lm) - w_g)

        honest_stack = torch.stack(honest_deltas, dim=0)
        byz_deltas = craft_byzantine_updates(
            honest_stack, attack, n_byz, global_m, w_g,
            shard_X[n_honest:], shard_y[n_honest:],
        )
        all_stack = torch.cat([honest_stack, torch.stack(byz_deltas, dim=0)], dim=0) if byz_deltas else honest_stack
        agg_d = aggregate_updates(all_stack, aggregator, f_assumed=f_tol)
        set_param_vec(global_m, w_g + agg_d)
        pr_hist.append(eval_net(global_m)["PR_AUC"])

    final_m = eval_net(global_m)
    return final_m, pr_hist


# ---------------------------------------------------------------------------
# 2. Run Full 5 Aggregators x 5 Threat Scenarios Matrix (K=7 Hub-Partitioned)
# ---------------------------------------------------------------------------
aggregators = [
    ("fedavg", "FedAvg"),
    ("median", "Coord-Median"),
    ("trimmed_mean", "Trimmed Mean"),
    ("multi_krum", "Multi-Krum"),
    ("bulyan", "Bulyan"),
]

threat_scenarios = [
    ("Benign\n(f=0)", "benign", 0),
    ("Sign-Flip\n(f=1/7)", "sign_flip", 1),
    ("ALIE Stealth\n(f=1/7)", "alie", 1),
    ("Min-Max\n(f=1/7)", "minmax", 1),
    ("ALIE Heavy\n(f=2/7)", "alie", 2),
    ("Min-Max Heavy\n(f=2/7)", "minmax", 2),
]

rows = []
histories = {}

print("\n=== RUNNING 5 BFT AGGREGATORS x 6 THREAT REGIMES ON K=7 HUB NODES ===", flush=True)
for sc_lbl, atk, f_byz in threat_scenarios:
    sc_clean = sc_lbl.replace("\n", " ")
    for agg_key, agg_name in aggregators:
        t0 = time.perf_counter()
        fm, pr_h = run_bft_scenario(agg_key, atk, f_byz, rounds=22)
        rows.append({
            "Scenario": sc_clean,
            "Short_Scenario": sc_lbl,
            "Attack": atk,
            "Byzantine_f": f_byz,
            "Aggregator": agg_name,
            "Test_PR_AUC": fm["PR_AUC"],
            "Test_F1": fm["F1"],
            "Test_Recall": fm["Recall"],
        })
        histories[(sc_clean, agg_name)] = pr_h
        print(
            f"  [{sc_clean:22s} | {agg_name:13s}] PR-AUC={fm['PR_AUC']:.4f} | F1={fm['F1']:.4f} | Rec={fm['Recall']:.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

res_df = pd.DataFrame(rows)
res_df.to_csv(os.path.join(OUT_TAB_DIR, "phase4_bft_krum_bulyan_results.csv"), index=False)

# ---------------------------------------------------------------------------
# Figure 32: 5 Aggregators x 6 Threat Regimes Heatmap + Adaptive Attack Convergence
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.3, 1.0]})

agg_order = [a[1] for a in aggregators]
sc_order = [s[0].replace("\n", " ") for s in threat_scenarios]
sc_short = [s[0] for s in threat_scenarios]

piv = res_df.pivot(index="Aggregator", columns="Scenario", values="Test_PR_AUC").loc[agg_order, sc_order]
piv.columns = sc_short

sns.heatmap(
    piv, annot=True, fmt=".3f", cmap="RdYlGn", vmin=0.35, vmax=0.96,
    linewidths=1.2, linecolor="white",
    annot_kws={"size": 10.0, "fontweight": "bold"},
    cbar_kws={"label": "Global Hold-out Test PR-AUC", "shrink": 0.85},
    ax=axes[0],
)
axes[0].set_title("BFT Defense Matrix (K=7 Hub Nodes): 5 Aggregators × Adaptive Attacks")
axes[0].set_xlabel("Byzantine Threat Regime (f=1/7 Certified Bulyan Bound; f=2/7 Stress)")
axes[0].set_ylabel("Federated Aggregator")
axes[0].tick_params(axis="x", rotation=0, labelsize=8.4)

# Right: Convergence curves under the hardest f=2/7 Heavy Min-Max & ALIE Adaptive attacks!
rounds_x = np.arange(1, 23)
agg_colors = {
    "FedAvg": ("#D9383A", ":"),
    "Coord-Median": ("#2B6CB0", "--"),
    "Trimmed Mean": ("#805AD5", "-."),
    "Multi-Krum": ("#D97706", "--"),
    "Bulyan": ("#2F855A", "-"),
}
target_sc = "Min-Max Heavy (f=2/7)"
for agg_name, (col, ls) in agg_colors.items():
    lw = 2.6 if agg_name in ("Bulyan", "Coord-Median") else 1.9
    h = histories[(target_sc, agg_name)]
    axes[1].plot(rounds_x, h, color=col, linestyle=ls, lw=lw, label=f"{agg_name} (Final={h[-1]:.3f})")

axes[1].set_xlabel("Federated Communication Round (K=7 Hub Nodes)")
axes[1].set_ylabel("Global Hold-out Test PR-AUC")
axes[1].set_ylim(0.15, 1.00)
axes[1].set_title(f"Convergence Under {target_sc} Adaptive Attack")
axes[1].legend(loc="lower left", frameon=True, fontsize=8.4)

fig.suptitle(
    "Advanced BFT Security Audit: Multi-Krum & Bulyan vs. Stealthy ALIE (NeurIPS'19) & Min-Max (NDSS'21) Attacks",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "32_bft_krum_bulyan_adaptive_attacks.png"), bbox_inches="tight")
plt.close()

print("Saved Figure 32 and BFT Krum/Bulyan tables successfully!", flush=True)
