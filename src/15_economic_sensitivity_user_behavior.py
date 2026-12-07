"""
15_economic_sensitivity_user_behavior.py
Phase 4C — Addressing Peer-Review Critique #3 (Realistic User Behavior & Economic Assumptions):
Reframes the 79.5% Saved ETH figure strictly as a Theoretical Hard-Block Upper Bound
(100% compliance, 0 propagation delay), and conducts a 100-seed Monte Carlo Behavioral Sensitivity Study:
  1. 2D Behavioral Sensitivity Matrix:
       - User Warning Compliance Rate c in {20%, 40%, 60%, 80%, 100%}
         (Soft Banner ~40%, Active Interstitial Friction ~60-80%, RPC/Wallet Hard-Block = 100%)
       - Distributed Alert Propagation Delay delta in {0, 1, 2, 5, 10} transactions
         (models gossip latency between detection node and distributed user wallets)
  2. Alert-Fatigue & False-Positive Friction Pareto Curve:
       - Evaluates Prevented Victim ETH (%) vs. False Warnings per 1,000 Legitimate Accounts
         across FPR in {0.5%, 1.0%, 2.0%, 3.5%, 5.0%}.

Generates Figure 33 and structured CSV/JSON sensitivity tables.
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from lightgbm import LGBMClassifier

warnings.filterwarnings("ignore")

OUT_DATA_DIR = os.path.join("results", "data")
OUT_FIG_DIR = os.path.join("results", "figures")
OUT_TAB_DIR = os.path.join("results", "tables")

SEED = 42
np.random.seed(SEED)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    "axes.titlesize": 12.2, "axes.titleweight": "bold", "axes.labelsize": 10.2,
    "xtick.labelsize": 8.8, "ytick.labelsize": 8.8,
    "axes.spines.top": False, "axes.spines.right": False,
})


def extract_causal_prefix_features(raw_f, mask_f, eth_f, dir_f, ts_f, k_prefix: int):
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
            in_cnt, out_cnt, in_cnt / (out_cnt + 1.0),
            np.log1p(in_sum), np.log1p(out_sum), np.log1p(in_sum / (in_cnt + 1e-6)),
            np.log1p(in_max), float(cp_deg_log.mean()), float(cp_deg_log.max()),
            float(rep.mean()), np.log1p(span_mins), float(dt_log.mean()),
        ]
    return out


# ---------------------------------------------------------------------------
# 1. Load Sequences & Train Causal Prefix-Aware LightGBM (Identical to Script 12)
# ---------------------------------------------------------------------------
seq_b = torch.load(os.path.join(OUT_DATA_DIR, "muldigraph_sequences.pt"), weights_only=False)
seq_raw = seq_b["seq_feats"].numpy()
seq_mask = seq_b["seq_mask"].numpy()
seq_eth = seq_b["seq_raw_eth"].numpy()
seq_dir = seq_b["seq_raw_dir"].numpy()
seq_ts = seq_b["seq_raw_ts"].numpy()
tot_in_eth = seq_b["total_in_eth_full"].numpy()
y_all = seq_b["y"].numpy()

tr_m = seq_b["rand_train_mask"].numpy()
va_m = seq_b["rand_val_mask"].numpy()
te_m = seq_b["rand_test_mask"].numpy()

K_STEPS = [1, 2, 3, 5, 10, 20, 64]

print("Training Prefix-Aware LightGBM for Behavioral Economic Sensitivity Analysis...", flush=True)
X_tr_list, y_tr_list = [], []
for k in K_STEPS:
    X_tr_list.append(extract_causal_prefix_features(seq_raw[tr_m], seq_mask[tr_m], seq_eth[tr_m], seq_dir[tr_m], seq_ts[tr_m], k))
    y_tr_list.append(y_all[tr_m])
X_pref_tr = np.vstack(X_tr_list)
y_pref_tr = np.concatenate(y_tr_list)
spw = float((y_pref_tr == 0).sum() / max((y_pref_tr == 1).sum(), 1))

lgb_pref = LGBMClassifier(
    n_estimators=400, learning_rate=0.05, num_leaves=31,
    subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
    random_state=SEED, n_jobs=4, verbose=-1,
).fit(X_pref_tr, y_pref_tr)

# Precompute validation and test probabilities at every prefix checkpoint k
va_probs_k, te_probs_k = {}, {}
for k in K_STEPS:
    va_probs_k[k] = lgb_pref.predict_proba(
        extract_causal_prefix_features(seq_raw[va_m], seq_mask[va_m], seq_eth[va_m], seq_dir[va_m], seq_ts[va_m], k)
    )[:, 1]
    te_probs_k[k] = lgb_pref.predict_proba(
        extract_causal_prefix_features(seq_raw[te_m], seq_mask[te_m], seq_eth[te_m], seq_dir[te_m], seq_ts[te_m], k)
    )[:, 1]

y_va = y_all[va_m]
y_te = y_all[te_m]
te_mask = seq_mask[te_m]
te_eth = seq_eth[te_m]
te_dir = seq_dir[te_m]
te_tot_in = tot_in_eth[te_m]
phish_te_idx = np.where(y_te == 1)[0]
total_stolen_eth = float(te_tot_in[phish_te_idx].sum())


def get_first_detection_step(max_fpr: float):
    """For each test account, find earliest checkpoint k* where score >= val quantile(1 - max_fpr)."""
    ths = {k: float(np.quantile(va_probs_k[k][y_va == 0], 1.0 - max_fpr)) for k in K_STEPS}
    first_k = {}
    legit_flagged = np.zeros(len(y_te), dtype=bool)
    for k in K_STEPS:
        flagged = te_probs_k[k] >= ths[k]
        legit_flagged |= (flagged & (y_te == 0))
        for i in phish_te_idx:
            if i not in first_k and flagged[i]:
                first_k[i] = k
    emp_any_fpr = float(legit_flagged.sum() / max((y_te == 0).sum(), 1))
    # Per-checkpoint average FPR
    emp_step_fpr = float(np.mean([((te_probs_k[k] >= ths[k]) & (y_te == 0)).sum() / max((y_te == 0).sum(), 1) for k in K_STEPS]))
    return first_k, emp_step_fpr, emp_any_fpr


def simulate_behavioral_saved_eth(first_k_map: dict, compliance_rate: float, prop_delay_tx: int, n_mc: int = 100):
    """
    Monte Carlo behavioral simulation:
      - If phishing account i is first flagged at tx step k*, alert takes effect at step k_eff = k* + prop_delay_tx.
      - For every subsequent incoming victim transaction t > k_eff, the victim heeds the warning
        with probability `compliance_rate` (Bernoulli(c)) and cancels the transfer; with prob (1 - c)
        the user ignores the warning and loses the ETH anyway!
      - Any remaining inflow beyond L=64 is scaled proportionally by Bernoulli(c) expectations.
    Returns (mean_saved_pct, std_saved_pct, mean_saved_eth).
    """
    rng = np.random.default_rng(SEED)
    mc_saved = np.zeros(n_mc, dtype=np.float64)

    for i in phish_te_idx:
        if i not in first_k_map:
            continue
        k_eff = first_k_map[i] + prop_delay_tx
        valid_i = te_mask[i]
        L_i = int(valid_i.sum())
        eth_seq = te_eth[i, :L_i]
        dir_seq = te_dir[i, :L_i]

        # Incoming victim transactions strictly AFTER k_eff within observed 64-tx window
        post_eths = [float(eth_seq[t]) for t in range(k_eff, L_i) if dir_seq[t] == 1]
        in_within_64 = float(eth_seq[dir_seq == 1].sum())
        tail_eth = max(0.0, float(te_tot_in[i]) - in_within_64)  # victim inflows after tx #64

        if post_eths:
            post_arr = np.asarray(post_eths, dtype=np.float64)
            # Bernoulli compliance draw per victim transaction across n_mc trials
            heeded = rng.random((n_mc, len(post_arr))) < compliance_rate
            mc_saved += (heeded * post_arr[None, :]).sum(axis=1)

        if tail_eth > 0.0:
            # Tail transactions beyond #64 (typically dozens of victims): Binomial/Normal compliance fraction
            tail_frac = np.clip(rng.normal(compliance_rate, 0.03 * np.sqrt(compliance_rate * (1 - compliance_rate)), size=n_mc), 0.0, 1.0)
            mc_saved += tail_eth * tail_frac

    pcts = 100.0 * mc_saved / max(total_stolen_eth, 1e-6)
    return float(pcts.mean()), float(pcts.std()), float(mc_saved.mean())


# ---------------------------------------------------------------------------
# 2. Experiment A: 2D Behavioral Sensitivity Heatmap (Compliance c x Propagation Delay delta)
# ---------------------------------------------------------------------------
print("\n=== EXPERIMENT A: 2D BEHAVIORAL SENSITIVITY (COMPLIANCE c x PROPAGATION DELAY delta) ===", flush=True)
first_k_2pct, emp_step_fpr_2, _ = get_first_detection_step(max_fpr=0.02)

COMPLIANCE_GRID = [0.20, 0.40, 0.60, 0.80, 1.00]
DELAY_GRID = [0, 1, 2, 5, 10]

sens_rows = []
for c in COMPLIANCE_GRID:
    for d in DELAY_GRID:
        m_pct, s_pct, m_eth = simulate_behavioral_saved_eth(first_k_2pct, compliance_rate=c, prop_delay_tx=d, n_mc=100)
        sens_rows.append({
            "Compliance_Pct": int(round(c * 100)),
            "Propagation_Delay_Tx": d,
            "Mean_Saved_ETH_Pct": round(m_pct, 2),
            "Std_Saved_ETH_Pct": round(s_pct, 2),
            "Mean_Saved_ETH": round(m_eth, 1),
        })

sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(os.path.join(OUT_TAB_DIR, "phase4_economic_sensitivity_matrix.csv"), index=False)
piv_sens = sens_df.pivot(index="Compliance_Pct", columns="Propagation_Delay_Tx", values="Mean_Saved_ETH_Pct").sort_index(ascending=False)
print("Prevented Stolen ETH (%) — Rows: User Compliance (%), Cols: Propagation Delay (tx):")
print(piv_sens.to_string(), flush=True)

# ---------------------------------------------------------------------------
# 3. Experiment B: Alert-Fatigue & False-Positive Friction Pareto Across FPR Levels
# ---------------------------------------------------------------------------
print("\n=== EXPERIMENT B: ALERT-FATIGUE PARETO (SAVED ETH vs FALSE WARNINGS / 1,000 LEGIT) ===", flush=True)
FPR_GRID = [0.005, 0.01, 0.02, 0.035, 0.05]
UI_MODES = [
    ("Soft Banner Warning (c=40%, Δ=1)", 0.40, 1, "#D97706", "--", "s"),
    ("Active Interstitial UI (c=70%, Δ=1)", 0.70, 1, "#2B6CB0", "-", "o"),
    ("Theoretical Hard-Block (c=100%, Δ=0)", 1.00, 0, "#2F855A", "-.", "^"),
]

pareto_rows = []
for fpr_target in FPR_GRID:
    fk_map, step_fpr, any_fpr = get_first_detection_step(max_fpr=fpr_target)
    false_warn_per_1000 = step_fpr * 1000.0
    for ui_lbl, c_val, d_val, _, _, _ in UI_MODES:
        m_pct, s_pct, m_eth = simulate_behavioral_saved_eth(fk_map, compliance_rate=c_val, prop_delay_tx=d_val, n_mc=100)
        pareto_rows.append({
            "Target_FPR_Pct": round(fpr_target * 100, 1),
            "Empirical_Step_FPR_Pct": round(step_fpr * 100, 2),
            "False_Warnings_Per_1000_Legit": round(false_warn_per_1000, 1),
            "UI_Mode": ui_lbl,
            "Mean_Saved_ETH_Pct": round(m_pct, 2),
            "Std_Saved_ETH_Pct": round(s_pct, 2),
            "Mean_Saved_ETH": round(m_eth, 1),
        })

pareto_df = pd.DataFrame(pareto_rows)
pareto_df.to_csv(os.path.join(OUT_TAB_DIR, "phase4_alert_fatigue_pareto.csv"), index=False)
print(pareto_df[["Target_FPR_Pct", "False_Warnings_Per_1000_Legit", "UI_Mode", "Mean_Saved_ETH_Pct"]].to_string(index=False), flush=True)

# ---------------------------------------------------------------------------
# Figure 33: 2D Behavioral Economic Sensitivity & Alert-Fatigue Pareto Curve
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(16.0, 5.7), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Left: 2D Sensitivity Heatmap
sns.heatmap(
    piv_sens, annot=True, fmt=".1f", cmap="YlGnBu", vmin=0, vmax=85,
    linewidths=1.2, linecolor="white",
    annot_kws={"size": 10.5, "fontweight": "bold"},
    cbar_kws={"label": "Expected Prevented Stolen ETH (%)", "shrink": 0.86},
    ax=axes[0],
)
axes[0].set_yticklabels([f"{v}%" for v in piv_sens.index], rotation=0)
axes[0].set_xticklabels([f"Δ = {d} tx" for d in piv_sens.columns], rotation=0)
axes[0].set_xlabel("Alert Gossip / Propagation Delay (Δ Transactions After Detection)")
axes[0].set_ylabel("User Warning Compliance Rate (c)")
axes[0].set_title("2D Behavioral Sensitivity (100-Seed Monte Carlo, FPR ≤ 2%)")

# Highlight Theoretical Ceiling (top-left cell: c=100%, Δ=0) vs Realistic Interstitial band
axes[0].add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="#D9383A", lw=2.8))
axes[0].text(0.5, 0.84, "Ceiling", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#FFF5F5")

# Right: Alert-Fatigue Pareto Curve (Saved ETH % vs False Warnings per 1,000 Legitimate Tx)
for ui_lbl, _, _, col, ls, mk in UI_MODES:
    sub = pareto_df[pareto_df["UI_Mode"] == ui_lbl].sort_values("False_Warnings_Per_1000_Legit")
    x_fw = sub["False_Warnings_Per_1000_Legit"].values
    y_sv = sub["Mean_Saved_ETH_Pct"].values
    y_sd = sub["Std_Saved_ETH_Pct"].values
    axes[1].plot(x_fw, y_sv, color=col, linestyle=ls, marker=mk, lw=2.4, markersize=6.5, label=ui_lbl)
    axes[1].fill_between(x_fw, y_sv - y_sd, y_sv + y_sd, color=col, alpha=0.14)
    for xi, yi, f_t in zip(x_fw, y_sv, sub["Target_FPR_Pct"].values):
        if "Interstitial" in ui_lbl:
            axes[1].annotate(f"FPR={f_t:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.8, color="#2B6CB0", fontweight="bold")

axes[1].set_xlabel("Alert Fatigue: False Warnings per 1,000 Legitimate Accounts")
axes[1].set_ylabel("Expected Prevented Victim Theft (% of 12,131 ETH)")
axes[1].set_ylim(0, 92)
axes[1].set_title("Economic vs. UX Trade-off: Saved ETH vs. False-Positive Friction")
axes[1].legend(loc="lower right", frameon=True, fontsize=8.4)

fig.suptitle(
    "Realistic Deployment Economics: User Warning Compliance, Propagation Delay & Alert-Fatigue Trade-offs",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIG_DIR, "33_economic_sensitivity_user_behavior.png"), bbox_inches="tight")
plt.close()

print("Saved Figure 33 and behavioral sensitivity tables successfully!", flush=True)
