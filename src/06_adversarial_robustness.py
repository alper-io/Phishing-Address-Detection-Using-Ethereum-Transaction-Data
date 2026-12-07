"""
06_adversarial_robustness.py
Phase 1C: Adversarial Evasion Stress Test & Hardening (Inspired by Wen et al.)
Simulates realistic Ethereum phishing attackers camouflaging their accounts by:
  - Injecting k dummy low-value transactions (0.001 ETH dust)
  - Extending account active lifespan by delta_days (mimicking long-lived legitimate accounts)
  - Recomputing all coupled temporal, volume, and 12 engineered behavioral features consistently.

Evaluates:
  1. Recall degradation across model families under escalating camouflage budgets.
  2. Adversarial Training defense: augmenting training phishing samples to restore robustness
     while preserving clean Precision / PR-AUC.

Runs on Google Colab via `colab exec -s edc9cc -f src/06_adversarial_robustness.py`.
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_ROOT = "/content/eth_phishing_project"
CLEAN_DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_clean.csv")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
MOD_DIR = os.path.join(OUT_ROOT, "models")

SEED = 42
np.random.seed(SEED)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def add_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Identical 12 zero-leakage domain features from 04_feature_eng_and_ablation.py."""
    df = df_in.copy()
    eps = 1e-6

    rec_eth = df["total ether received"].clip(lower=0.0)
    sent_eth = df["total Ether sent"].clip(lower=0.0)
    bal_eth = df["total ether balance"]
    rec_tnx = df["Received Tnx"].clip(lower=0.0)
    sent_tnx = df["Sent tnx"].clip(lower=0.0)
    tot_tnx = df["total transactions (including tnx to create contract"].clip(lower=0.0)
    uniq_from = df["Unique Received From Addresses"].clip(lower=0.0)
    uniq_to = df["Unique Sent To Addresses"].clip(lower=0.0)
    time_diff_mins = df["Time Diff between first and last (Mins)"].clip(lower=0.0)
    avg_min_rec = df["Avg min between received tnx"].clip(lower=0.0)
    avg_min_sent = df["Avg min between sent tnx"].clip(lower=0.0)
    avg_val_rec = df["avg val received"].clip(lower=0.0)
    max_val_rec = df["max value received"].clip(lower=0.0)
    avg_val_sent = df["avg val sent"].clip(lower=0.0)
    max_val_sent = df["max val sent"].clip(lower=0.0)
    tot_erc20 = df["Total ERC20 tnxs"].clip(lower=0.0)

    df["FE_drain_balance_ratio"] = np.clip(bal_eth / (rec_eth + eps), -10.0, 10.0)
    df["FE_outflow_to_inflow_ratio"] = np.clip(sent_eth / (rec_eth + eps), 0.0, 100.0)
    df["FE_net_eth_flow"] = rec_eth - sent_eth
    df["FE_fan_in_out_asymmetry"] = uniq_from / (uniq_to + 1.0)
    df["FE_victim_diversity_ratio"] = uniq_from / (rec_tnx + 1.0)
    df["FE_sink_concentration_ratio"] = uniq_to / (sent_tnx + 1.0)
    df["FE_tx_per_active_day"] = tot_tnx / (time_diff_mins / 1440.0 + 1.0)
    df["FE_rec_to_sent_tx_ratio"] = rec_tnx / (sent_tnx + 1.0)
    df["FE_interval_sent_to_rec_ratio"] = np.log1p(avg_min_sent) - np.log1p(avg_min_rec)
    df["FE_rec_val_spike_ratio"] = np.clip(max_val_rec / (avg_val_rec + eps), 0.0, 1000.0)
    df["FE_sent_val_spike_ratio"] = np.clip(max_val_sent / (avg_val_sent + eps), 0.0, 1000.0)
    df["FE_erc20_tx_share"] = tot_erc20 / (tot_tnx + tot_erc20 + 1.0)
    return df


def apply_evasion_camouflage(
    df_base: pd.DataFrame,
    mask: np.ndarray,
    k_fake_tx: int,
    delta_days: float,
    dust_range: tuple = (0.01, 0.25),
    rng: np.random.Generator = None,
) -> pd.DataFrame:
    """
    Physically consistent, stochastic Ethereum transaction camouflage applied ONLY where mask == True.
    Uses randomized per-account transfer sizes and timing jitter (preventing synthetic constant shortcuts).
    """
    df = df_base.copy()
    if k_fake_tx == 0 and delta_days == 0:
        return add_domain_features(df)

    if rng is None:
        rng = np.random.default_rng(SEED)

    idx = df.index[mask]
    n = len(idx)

    # Per-account stochastic jitter on fake tx count, extra lifespan, and transfer amount
    k_arr = np.maximum(1, np.round(k_fake_tx * rng.uniform(0.8, 1.2, size=n))).astype(float)
    added_mins = float(delta_days) * 1440.0 * rng.uniform(0.75, 1.25, size=n)
    dust_arr = np.exp(rng.uniform(np.log(dust_range[0]), np.log(dust_range[1]), size=n))

    old_sent = df.loc[idx, "Sent tnx"].values.astype(float)
    old_rec = df.loc[idx, "Received Tnx"].values.astype(float)
    new_sent = old_sent + k_arr
    new_rec = old_rec + k_arr

    df.loc[idx, "Sent tnx"] = new_sent
    df.loc[idx, "Received Tnx"] = new_rec
    df.loc[idx, "total transactions (including tnx to create contract"] = (
        df.loc[idx, "total transactions (including tnx to create contract"].values + 2.0 * k_arr
    )

    old_td = df.loc[idx, "Time Diff between first and last (Mins)"].values.astype(float)
    new_td = old_td + added_mins
    df.loc[idx, "Time Diff between first and last (Mins)"] = new_td

    # Realistic weighted update of average inter-tx intervals (with stochastic spacing, no exact formula identity)
    old_avg_sent = df.loc[idx, "Avg min between sent tnx"].values.astype(float)
    old_avg_rec = df.loc[idx, "Avg min between received tnx"].values.astype(float)
    sent_span_factor = rng.uniform(0.55, 0.95, size=n)
    rec_span_factor = rng.uniform(0.55, 0.95, size=n)
    df.loc[idx, "Avg min between sent tnx"] = (old_avg_sent * old_sent + added_mins * sent_span_factor) / np.maximum(new_sent, 1.0)
    df.loc[idx, "Avg min between received tnx"] = (old_avg_rec * old_rec + added_mins * rec_span_factor) / np.maximum(new_rec, 1.0)

    # Update volumes & averages consistently
    new_tot_sent = df.loc[idx, "total Ether sent"].values.astype(float) + k_arr * dust_arr
    new_tot_rec = df.loc[idx, "total ether received"].values.astype(float) + k_arr * dust_arr
    df.loc[idx, "total Ether sent"] = new_tot_sent
    df.loc[idx, "total ether received"] = new_tot_rec
    df.loc[idx, "avg val sent"] = new_tot_sent / np.maximum(new_sent, 1.0)
    df.loc[idx, "avg val received"] = new_tot_rec / np.maximum(new_rec, 1.0)
    df.loc[idx, "min val sent"] = np.minimum(df.loc[idx, "min val sent"].values, dust_arr)
    df.loc[idx, "min value received"] = np.minimum(df.loc[idx, "min value received"].values, dust_arr)

    return add_domain_features(df)


def signed_log1p(X):
    arr = np.asarray(X, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


class LoadedFocalMLP:
    def __init__(self, state_bundle):
        import torch
        import torch.nn as nn
        torch.set_num_threads(2)
        in_dim = state_bundle["in_dim"]
        self.scaler_ = state_bundle["scaler"]
        self.model_ = nn.Sequential(
            nn.Linear(in_dim, 128), nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.SiLU(),
            nn.Linear(32, 1),
        )
        sd = {k: torch.tensor(v) for k, v in state_bundle["state_dict"].items()}
        self.model_.load_state_dict(sd)
        self.model_.eval()

    def predict_proba(self, X):
        import torch
        X_s = self.scaler_.transform(signed_log1p(X))
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(torch.tensor(X_s, dtype=torch.float32)).squeeze(-1)).numpy()
        return np.column_stack([1.0 - probs, probs])


# ---------------------------------------------------------------------------
# 1. Load Data & Fitted Models from Phase 1B
# ---------------------------------------------------------------------------
clean_df = pd.read_csv(CLEAN_DATA_PATH)
split_meta = joblib.load(os.path.join(MOD_DIR, "split_meta.joblib"))
bundle = joblib.load(os.path.join(MOD_DIR, "phase1_ladder_models.joblib"))

train_idx = split_meta["train_index"]
test_idx = split_meta["test_index"]
feature_cols = bundle["feature_cols"]
fitted_models = bundle["models"]
focal_mlp_state = bundle["focal_mlp_state"]
best_lgbm_params = bundle["best_lgbm_params"]

base_train_df = clean_df.iloc[train_idx].reset_index(drop=True)
base_test_df = clean_df.iloc[test_idx].reset_index(drop=True)
y_train = base_train_df["FLAG"].astype(int).values
y_test = base_test_df["FLAG"].astype(int).values
phish_test_mask = (y_test == 1)

# ---------------------------------------------------------------------------
# 2. Train Adversarially Hardened LightGBM (Augmented ONLY on Training Phishing Samples)
# ---------------------------------------------------------------------------
print("=== TRAINING ADVERSARIALLY HARDENED LIGHTGBM ===")
train_eng_clean = add_domain_features(base_train_df)
phish_tr_mask = (y_train == 1)

# Generate realistic camouflage augmentations for BOTH phishing AND a subset of normal accounts
# so the defender learns invariant signals rather than memorizing perturbation artifacts!
rng_train = np.random.default_rng(101)
aug_dfs = [train_eng_clean]
aug_budgets = [(3, 21), (8, 60)]
for k_a, d_a in aug_budgets:
    # Perturb phishing samples (train dust range: 0.0005 - 0.05 ETH)
    sub_phish = base_train_df.loc[phish_tr_mask].reset_index(drop=True)
    aug_p = apply_evasion_camouflage(
        sub_phish, np.ones(len(sub_phish), dtype=bool),
        k_fake_tx=k_a, delta_days=d_a, dust_range=(0.0005, 0.05), rng=rng_train,
    )
    # Also perturb an equal-sized random subset of legitimate samples with identical noise
    # so perturbation style itself carries ZERO label signal!
    legit_indices = np.where(~phish_tr_mask)[0]
    sampled_legit = rng_train.choice(legit_indices, size=len(sub_phish), replace=False)
    sub_legit = base_train_df.iloc[sampled_legit].reset_index(drop=True)
    aug_l = apply_evasion_camouflage(
        sub_legit, np.ones(len(sub_legit), dtype=bool),
        k_fake_tx=k_a, delta_days=d_a, dust_range=(0.0005, 0.05), rng=rng_train,
    )
    aug_dfs.extend([aug_p, aug_l])

hard_train_df = pd.concat(aug_dfs, ignore_index=True)
X_hard_tr = hard_train_df[feature_cols]
y_hard_tr = hard_train_df["FLAG"].astype(int).values

# Rebalance scale_pos_weight cleanly because training set now has extra positive copies
hard_params = dict(best_lgbm_params)
hard_params["scale_pos_weight"] = float((y_hard_tr == 0).sum() / (y_hard_tr == 1).sum())
hardened_lgbm = LGBMClassifier(**hard_params)
hardened_lgbm.fit(X_hard_tr, y_hard_tr)

# ---------------------------------------------------------------------------
# 3. Stress-Test All Models Across Escalating Camouflage Levels
# ---------------------------------------------------------------------------
scenarios = [
    ("L0: Clean\n(0 tx, 0d)", 0, 0),
    ("L1: Light\n(+2 tx, +7d)", 2, 7),
    ("L2: Mild\n(+5 tx, +30d)", 5, 30),
    ("L3: Moderate\n(+10 tx, +90d)", 10, 90),
    ("L4: Strong\n(+20 tx, +180d)", 20, 180),
    ("L5: Heavy\n(+40 tx, +365d)", 40, 365),
]

eval_models = {
    "Logistic Regression": fitted_models["Logistic Regression (Balanced)"],
    "Random Forest": fitted_models["Random Forest (Balanced)"],
    "CatBoost (SPW)": fitted_models["CatBoost (SPW)"],
    "XGBoost (SPW)": fitted_models["XGBoost (SPW)"],
    "LightGBM (Optuna)": fitted_models["LightGBM (Optuna Tuned)"],
    "LightGBM (Adv. Hardened)": hardened_lgbm,
    "PyTorch Focal MLP": LoadedFocalMLP(focal_mlp_state),
}

adv_rows = []
print("\n=== RUNNING ADVERSARIAL EVASION STRESS TEST ===")
rng_test = np.random.default_rng(2026)
for s_label, k_tx, d_days in scenarios:
    # Test attack uses a SHIFTED, unseen transfer range (0.02 - 0.50 ETH) so no dust memorization is possible!
    adv_test_df = apply_evasion_camouflage(
        base_test_df, phish_test_mask, k_fake_tx=k_tx, delta_days=d_days,
        dust_range=(0.02, 0.50), rng=rng_test,
    )
    X_adv = adv_test_df[feature_cols]

    for m_name, mod in eval_models.items():
        probs = mod.predict_proba(X_adv)[:, 1]
        preds = (probs >= 0.50).astype(int)
        rec = float(recall_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds))
        pr_auc = float(average_precision_score(y_test, probs))
        adv_rows.append({
            "Scenario": s_label.replace("\n", " "),
            "Short_Label": s_label,
            "k_fake_tx": k_tx,
            "delta_days": d_days,
            "Model": m_name,
            "Recall": rec,
            "Precision": prec,
            "F1": f1,
            "PR_AUC": pr_auc,
        })

adv_df = pd.DataFrame(adv_rows)
adv_df.to_csv(os.path.join(TAB_DIR, "adversarial_robustness_results.csv"), index=False)

# Print summary pivot
piv_rec = adv_df.pivot(index="Model", columns="Scenario", values="Recall")
print("\n=== PHISHING RECALL UNDER ADVERSARIAL CAMOUFLAGE ===")
print(piv_rec.round(4).to_string())

# Print clean, L4 strong, and L5 heavy comparison (Standard vs Hardened)
clean_std = adv_df[(adv_df["k_fake_tx"] == 0) & (adv_df["Model"] == "LightGBM (Optuna)")].iloc[0]
clean_hrd = adv_df[(adv_df["k_fake_tx"] == 0) & (adv_df["Model"] == "LightGBM (Adv. Hardened)")].iloc[0]
strong_std = adv_df[(adv_df["k_fake_tx"] == 20) & (adv_df["Model"] == "LightGBM (Optuna)")].iloc[0]
strong_hrd = adv_df[(adv_df["k_fake_tx"] == 20) & (adv_df["Model"] == "LightGBM (Adv. Hardened)")].iloc[0]
heavy_std = adv_df[(adv_df["k_fake_tx"] == 40) & (adv_df["Model"] == "LightGBM (Optuna)")].iloc[0]
heavy_hrd = adv_df[(adv_df["k_fake_tx"] == 40) & (adv_df["Model"] == "LightGBM (Adv. Hardened)")].iloc[0]

def _pack(row):
    return {
        "PR_AUC": round(float(row["PR_AUC"]), 4),
        "F1": round(float(row["F1"]), 4),
        "Precision": round(float(row["Precision"]), 4),
        "Recall": round(float(row["Recall"]), 4),
    }

adv_summary = {
    "source_table": "results/tables/adversarial_robustness_results.csv",
    "L0_clean_0tx_0d": {
        "standard_lgbm": _pack(clean_std),
        "hardened_lgbm": _pack(clean_hrd),
    },
    "L4_strong_evasion_20tx_180d": {
        "standard_lgbm": _pack(strong_std),
        "hardened_lgbm": _pack(strong_hrd),
    },
    "L5_heavy_evasion_40tx_365d": {
        "standard_lgbm": _pack(heavy_std),
        "hardened_lgbm": _pack(heavy_hrd),
    },
}
with open(os.path.join(TAB_DIR, "adversarial_summary.json"), "w", encoding="utf-8") as f:
    json.dump(adv_summary, f, indent=2)

# ---------------------------------------------------------------------------
# Figure 18: Adversarial Evasion Degradation & Adversarial Training Defense
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.6))

x_vals = np.arange(len(scenarios))
x_labels = [s[0] for s in scenarios]

style_map = {
    "LightGBM (Optuna)": ("#2B6CB0", "-", "o", 2.4),
    "XGBoost (SPW)": ("#D97706", "--", "s", 2.0),
    "CatBoost (SPW)": ("#2F855A", "-.", "^", 2.0),
    "PyTorch Focal MLP": ("#D9383A", ":", "D", 2.0),
    "Random Forest": ("#805AD5", "--", "v", 1.8),
    "Logistic Regression": ("#718096", ":", "x", 1.8),
}

# Left: Degradation across standard models
for m_name, (col, ls, mk, lw) in style_map.items():
    sub = adv_df[adv_df["Model"] == m_name]
    axes[0].plot(x_vals, sub["Recall"].values, color=col, linestyle=ls, marker=mk, lw=lw, markersize=6, label=m_name)

axes[0].set_xticks(x_vals)
axes[0].set_xticklabels(x_labels, fontsize=8.8)
axes[0].set_ylim(0.0, 1.03)
axes[0].set_ylabel("Phishing Detection Rate (Recall)")
axes[0].set_title("Model Vulnerability to Camouflage Evasion Attack")
axes[0].legend(loc="lower left", frameon=True, fontsize=8.4)

# Right: Defense — Standard LightGBM vs Adversarially Hardened LightGBM
sub_std = adv_df[adv_df["Model"] == "LightGBM (Optuna)"]
sub_hrd = adv_df[adv_df["Model"] == "LightGBM (Adv. Hardened)"]

axes[1].plot(
    x_vals, sub_std["Recall"].values, color="#D9383A", marker="o", lw=2.5, markersize=7,
    label=f"Standard LightGBM (Clean F1={clean_std['F1']:.3f}, Prec={clean_std['Precision']:.3f})",
)
axes[1].plot(
    x_vals, sub_hrd["Recall"].values, color="#2F855A", marker="s", lw=2.8, markersize=7,
    label=f"Adversarially Hardened LightGBM (Clean F1={clean_hrd['F1']:.3f}, Prec={clean_hrd['Precision']:.3f})",
)
axes[1].fill_between(
    x_vals, sub_std["Recall"].values, sub_hrd["Recall"].values,
    where=(sub_hrd["Recall"].values >= sub_std["Recall"].values),
    color="#2F855A", alpha=0.14, label="Robustness Recovery Gain",
)

for xi, r_s, r_h in zip(x_vals, sub_std["Recall"].values, sub_hrd["Recall"].values):
    if r_s < 0.08:
        axes[1].text(xi, r_s + 0.03, f"{r_s:.2f}", ha="center", va="bottom", fontsize=8.4, color="#C53030", fontweight="bold")
    else:
        axes[1].text(xi, r_s - 0.045, f"{r_s:.2f}", ha="center", va="top", fontsize=8.4, color="#C53030", fontweight="bold")
    axes[1].text(xi, r_h + 0.025, f"{r_h:.2f}", ha="center", va="bottom", fontsize=8.4, color="#22543D", fontweight="bold")

axes[1].set_xticks(x_vals)
axes[1].set_xticklabels(x_labels, fontsize=8.8)
axes[1].set_ylim(0.0, 1.06)
axes[1].set_ylabel("Phishing Detection Rate (Recall)")
axes[1].set_title("Defense Effect: Standard vs. Adversarially Hardened LightGBM")
axes[1].legend(loc="lower left", frameon=True, fontsize=8.3)

fig.suptitle(
    "Adversarial Evasion Stress Test (Wen et al. Inspired): Fake Dust Transactions + Lifespan Camouflage",
    fontsize=13.8, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "18_adversarial_robustness_test.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 1C figure (18) and adversarial robustness tables successfully!")
