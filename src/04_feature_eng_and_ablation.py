"""
04_feature_eng_and_ablation.py
Phase 1A:
  1. Data Leakage Ablation Study:
     - Regime 1: Raw CSV with Index/Order Leakage (kept Index/Unnamed: 0)
     - Regime 2: IDs Dropped, Raw ERC-20 NaNs Preserved (Scraper Artifact Leakage)
     - Regime 3: Leak-Free Harmonized (Deduplicated, IDs & 0-var dropped, ERC-20 NaN -> 0)
  2. Domain-Driven Feature Engineering (12 Ethereum Phishing Behavioral Ratios)
     - Before (38 features) vs. After (50 features) across LightGBM, XGBoost, CatBoost (5-Fold CV & Hold-out Test)
     - TreeSHAP verification of newly engineered features

Runs on Google Colab via `colab exec -s edc9cc -f src/04_feature_eng_and_ablation.py`.
"""

import json
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
RAW_DATA_PATH = "/kaggle/input/ethereum-frauddetection-dataset/transaction_dataset.csv"
OUT_ROOT = "/content/eth_phishing_project"
CLEAN_DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_clean.csv")
ENG_DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_engineered.csv")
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

COLOR_RED = "#D9383A"
COLOR_AMBER = "#D97706"
COLOR_BLUE = "#2B6CB0"
COLOR_GREEN = "#2F855A"


# ---------------------------------------------------------------------------
# Domain-Driven Ethereum Phishing Feature Engineering Helper
# ---------------------------------------------------------------------------
def add_domain_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """Add 12 zero-leakage, row-local Ethereum phishing behavioral features."""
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

    # 1. Drain / cash-out behavior ("topla ve bosalt")
    df["FE_drain_balance_ratio"] = np.clip(bal_eth / (rec_eth + eps), -10.0, 10.0)
    df["FE_outflow_to_inflow_ratio"] = np.clip(sent_eth / (rec_eth + eps), 0.0, 100.0)
    df["FE_net_eth_flow"] = rec_eth - sent_eth

    # 2. Fan-in / Fan-out victim-to-sink asymmetry
    df["FE_fan_in_out_asymmetry"] = uniq_from / (uniq_to + 1.0)
    df["FE_victim_diversity_ratio"] = uniq_from / (rec_tnx + 1.0)
    df["FE_sink_concentration_ratio"] = uniq_to / (sent_tnx + 1.0)

    # 3. Temporal burstiness & cadence asymmetry
    df["FE_tx_per_active_day"] = tot_tnx / (time_diff_mins / 1440.0 + 1.0)
    df["FE_rec_to_sent_tx_ratio"] = rec_tnx / (sent_tnx + 1.0)
    df["FE_interval_sent_to_rec_ratio"] = np.log1p(avg_min_sent) - np.log1p(avg_min_rec)

    # 4. Transfer value spike / skewness
    df["FE_rec_val_spike_ratio"] = np.clip(max_val_rec / (avg_val_rec + eps), 0.0, 1000.0)
    df["FE_sent_val_spike_ratio"] = np.clip(max_val_sent / (avg_val_sent + eps), 0.0, 1000.0)

    # 5. ERC-20 activity share
    df["FE_erc20_tx_share"] = tot_erc20 / (tot_tnx + tot_erc20 + 1.0)

    return df


# ---------------------------------------------------------------------------
# PART 1: DATA LEAKAGE ABLATION STUDY
# ---------------------------------------------------------------------------
print("=== PART 1: DATA LEAKAGE ABLATION STUDY ===")
raw_df = pd.read_csv(RAW_DATA_PATH)
raw_df.columns = [c.strip() for c in raw_df.columns]

# Deduplicate by Address first to keep identical sample universe across regimes (9,816 rows)
dedup_raw = raw_df.drop_duplicates(subset=["Address"], keep="first").reset_index(drop=True)
split_meta = joblib.load(os.path.join(MOD_DIR, "split_meta.joblib"))
train_idx = split_meta["train_index"]
test_idx = split_meta["test_index"]

text_cols = [c for c in dedup_raw.columns if c not in ["Address"] and dedup_raw[c].dtype == "object"]
zero_var_cols = [
    c for c in dedup_raw.columns
    if c not in ["Unnamed: 0", "Index", "Address", "FLAG"]
    and dedup_raw[c].nunique(dropna=True) <= 1
]

# Regime 1: Keep Index (subtle sub-index leakage) + Raw NaNs
r1_cols = [c for c in dedup_raw.columns if c not in ["Unnamed: 0", "Address", "FLAG"] + text_cols]
# Regime 2: Drop IDs & 0-var, but KEEP raw ERC-20 NaNs (scraper artifact)
r2_cols = [c for c in dedup_raw.columns if c not in ["Unnamed: 0", "Index", "Address", "FLAG"] + text_cols + zero_var_cols]
# Regime 3: Clean Harmonized (NaN -> 0.0)
clean_df = pd.read_csv(CLEAN_DATA_PATH)
r3_cols = [c for c in clean_df.columns if c != "FLAG"]

regimes = [
    ("1. Naive\n(Index + Raw NaN)", dedup_raw[r1_cols], dedup_raw["FLAG"]),
    ("2. Scraper Artifact\n(No ID, Raw ERC-20 NaN)", dedup_raw[r2_cols], dedup_raw["FLAG"]),
    ("3. Leak-Free Clean\n(Harmonized NaN → 0)", clean_df[r3_cols], clean_df["FLAG"]),
]

leak_rows = []
erc20_shap_shares = []

for r_name, X_all, y_all in regimes:
    X_tr, y_tr = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_te, y_te = X_all.iloc[test_idx], y_all.iloc[test_idx]
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

    clf = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.50).astype(int)

    # Compute TreeSHAP share on Test set to show what the model actually relies on
    exp = shap.TreeExplainer(clf)
    sv = exp.shap_values(X_te)
    if isinstance(sv, list):
        sv = np.asarray(sv[1], dtype=float)
    elif np.asarray(sv).ndim == 3:
        sv = np.asarray(sv, dtype=float)[:, :, 1]
    else:
        sv = np.asarray(sv, dtype=float)
    mean_abs = np.mean(np.abs(sv), axis=0)
    tot_abs = mean_abs.sum()

    id_share = sum(mean_abs[i] for i, c in enumerate(X_all.columns) if c == "Index") / tot_abs * 100.0
    erc_share = sum(mean_abs[i] for i, c in enumerate(X_all.columns) if "ERC20" in c) / tot_abs * 100.0
    beh_share = 100.0 - id_share - erc_share

    row = {
        "Regime": r_name.replace("\n", " "),
        "Short_Label": r_name,
        "Test_PR_AUC": float(average_precision_score(y_te, probs)),
        "Test_ROC_AUC": float(roc_auc_score(y_te, probs)),
        "Test_F1": float(f1_score(y_te, preds)),
        "Test_Recall": float(recall_score(y_te, preds)),
        "Test_Precision": float(precision_score(y_te, preds)),
        "SHAP_Index_Pct": round(id_share, 2),
        "SHAP_ERC20_Pct": round(erc_share, 2),
        "SHAP_ETH_Behavior_Pct": round(beh_share, 2),
    }
    leak_rows.append(row)
    print(
        f"[{row['Regime']:42s}] Test PR-AUC={row['Test_PR_AUC']:.4f} | F1={row['Test_F1']:.4f} | "
        f"SHAP: Index={row['SHAP_Index_Pct']:.1f}%, ERC20={row['SHAP_ERC20_Pct']:.1f}%, ETH-Behav={row['SHAP_ETH_Behavior_Pct']:.1f}%"
    )

leak_df = pd.DataFrame(leak_rows)
leak_df.to_csv(os.path.join(TAB_DIR, "leakage_ablation_results.csv"), index=False)

# Figure 14: Data Leakage Ablation Study
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.0]})

x = np.arange(len(leak_df))
w = 0.26
b1 = axes[0].bar(x - w, leak_df["Test_PR_AUC"], width=w, label="Test PR-AUC", color=COLOR_BLUE, edgecolor="white")
b2 = axes[0].bar(x, leak_df["Test_F1"], width=w, label="Test F1-Score", color=COLOR_GREEN, edgecolor="white")
b3 = axes[0].bar(x + w, leak_df["Test_Recall"], width=w, label="Test Recall", color=COLOR_RED, edgecolor="white")

for grp in [b1, b2, b3]:
    for bar in grp:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

axes[0].set_xticks(x)
axes[0].set_xticklabels(leak_df["Short_Label"], fontsize=9.2)
axes[0].set_ylim(0.85, 1.03)
axes[0].set_ylabel("Hold-out Test Score (LightGBM SPW)")
axes[0].set_title("How Data Leakage Inflates Reported Performance")
axes[0].legend(loc="lower left", frameon=True)
axes[0].grid(axis="x", visible=False)

# Right: Stacked SHAP Attribution Share (%)
s_beh = leak_df["SHAP_ETH_Behavior_Pct"].values
s_erc = leak_df["SHAP_ERC20_Pct"].values
s_idx = leak_df["SHAP_Index_Pct"].values

axes[1].bar(x, s_beh, width=0.52, label="Genuine ETH Behavioral Features", color=COLOR_BLUE, edgecolor="white")
axes[1].bar(x, s_erc, width=0.52, bottom=s_beh, label="ERC-20 Features (NaN Artifact in #1/#2)", color=COLOR_AMBER, edgecolor="white")
axes[1].bar(x, s_idx, width=0.52, bottom=s_beh + s_erc, label="Index Leakage Column", color=COLOR_RED, edgecolor="white")

for i in range(len(x)):
    if s_beh[i] >= 6:
        axes[1].text(x[i], s_beh[i] / 2, f"{s_beh[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    if s_erc[i] >= 6:
        axes[1].text(x[i], s_beh[i] + s_erc[i] / 2, f"{s_erc[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    if s_idx[i] >= 6:
        axes[1].text(x[i], s_beh[i] + s_erc[i] + s_idx[i] / 2, f"{s_idx[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)

axes[1].set_xticks(x)
axes[1].set_xticklabels(leak_df["Short_Label"], fontsize=9.2)
axes[1].set_ylim(0, 108)
axes[1].set_ylabel("Share of Total Mean |SHAP| Importance (%)")
axes[1].set_title("SHAP Attribution Audit: Artifact vs. Real Behavior")
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=True, fontsize=8.8)
axes[1].grid(axis="x", visible=False)

fig.suptitle(
    "Leakage Ablation Study: Exposing Artificial Inflation from Index & ERC-20 Missingness",
    fontsize=14, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "14_leakage_ablation_study.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# PART 2: DOMAIN FEATURE ENGINEERING ABLATION (38 vs. 50 FEATURES)
# ---------------------------------------------------------------------------
print("\n=== PART 2: DOMAIN FEATURE ENGINEERING ABLATION (38 vs. 50 FEATURES) ===")
eng_df = add_domain_features(clean_df)
eng_df.to_csv(ENG_DATA_PATH, index=False)

base_feats = [c for c in clean_df.columns if c != "FLAG"]
eng_feats = [c for c in eng_df.columns if c != "FLAG"]
new_fe_cols = [c for c in eng_feats if c.startswith("FE_")]
print(f"Engineered {len(new_fe_cols)} new domain features. Total features: {len(eng_feats)}")


def eval_gbdt(algo: str, X_all: pd.DataFrame, y_all: pd.Series):
    X_tr, y_tr = X_all.iloc[train_idx], y_all.iloc[train_idx]
    X_te, y_te = X_all.iloc[test_idx], y_all.iloc[test_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    cv_pr, cv_f1 = [], []
    for ti, vi in skf.split(X_tr, y_tr):
        xtr, ytr = X_tr.iloc[ti], y_tr.iloc[ti]
        xva, yva = X_tr.iloc[vi], y_tr.iloc[vi]
        spw = float((ytr == 0).sum() / (ytr == 1).sum())
        m = _make_gbdt(algo, spw)
        m.fit(xtr, ytr)
        p = m.predict_proba(xva)[:, 1]
        cv_pr.append(average_precision_score(yva, p))
        cv_f1.append(f1_score(yva, (p >= 0.5).astype(int)))

    spw_full = float((y_tr == 0).sum() / (y_tr == 1).sum())
    final_m = _make_gbdt(algo, spw_full)
    final_m.fit(X_tr, y_tr)
    te_p = final_m.predict_proba(X_te)[:, 1]
    te_pred = (te_p >= 0.5).astype(int)

    return {
        "CV_PR_AUC": float(np.mean(cv_pr)),
        "CV_PR_AUC_Std": float(np.std(cv_pr)),
        "CV_F1": float(np.mean(cv_f1)),
        "Test_PR_AUC": float(average_precision_score(y_te, te_p)),
        "Test_ROC_AUC": float(roc_auc_score(y_te, te_p)),
        "Test_F1": float(f1_score(y_te, te_pred)),
        "Test_Precision": float(precision_score(y_te, te_pred)),
        "Test_Recall": float(recall_score(y_te, te_pred)),
        "Test_MCC": float(matthews_corrcoef(y_te, te_pred)),
    }, final_m


def _make_gbdt(algo: str, spw: float):
    if algo == "LightGBM":
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
    if algo == "XGBoost":
        return XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=-1,
        )
    if algo == "CatBoost":
        return CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6,
            scale_pos_weight=spw, eval_metric="Logloss",
            random_seed=SEED, verbose=0, thread_count=-1,
        )
    raise ValueError(algo)


fe_rows = []
fe_lgb_model = None
for algo in ["LightGBM", "XGBoost", "CatBoost"]:
    for feat_set_name, cols_use, df_use in [
        ("Raw Clean (38 feats)", base_feats, clean_df),
        ("+ Domain FE (50 feats)", eng_feats, eng_df),
    ]:
        metrics, fitted = eval_gbdt(algo, df_use[cols_use], df_use["FLAG"])
        metrics["Algorithm"] = algo
        metrics["Feature_Set"] = feat_set_name
        fe_rows.append(metrics)
        if algo == "LightGBM" and feat_set_name.startswith("+"):
            fe_lgb_model = fitted
        print(
            f"[{algo:8s} | {feat_set_name:22s}] CV PR-AUC={metrics['CV_PR_AUC']:.4f} | "
            f"Test PR-AUC={metrics['Test_PR_AUC']:.4f} | Test F1={metrics['Test_F1']:.4f} | Test Recall={metrics['Test_Recall']:.4f}"
        )

fe_res_df = pd.DataFrame(fe_rows)
fe_res_df.to_csv(os.path.join(TAB_DIR, "feature_engineering_ablation.csv"), index=False)

# Compute TreeSHAP on LightGBM + Domain FE to rank engineered features
X_te_eng = eng_df.loc[test_idx, eng_feats]
exp_fe = shap.TreeExplainer(fe_lgb_model)
sv_fe = exp_fe.shap_values(X_te_eng)
if isinstance(sv_fe, list):
    sv_fe = np.asarray(sv_fe[1], dtype=float)
elif np.asarray(sv_fe).ndim == 3:
    sv_fe = np.asarray(sv_fe, dtype=float)[:, :, 1]
else:
    sv_fe = np.asarray(sv_fe, dtype=float)

shap_fe_df = pd.DataFrame({
    "Feature": eng_feats,
    "MeanAbsSHAP": np.mean(np.abs(sv_fe), axis=0),
    "Is_Engineered": [c.startswith("FE_") for c in eng_feats],
}).sort_values("MeanAbsSHAP", ascending=False).reset_index(drop=True)
shap_fe_df.to_csv(os.path.join(TAB_DIR, "shap_engineered_importance.csv"), index=False)

# Figure 15: Domain Feature Engineering Ablation & Top SHAP Ranking
fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.05, 1.15]})

algos = ["LightGBM", "XGBoost", "CatBoost"]
x = np.arange(len(algos))
w = 0.34

raw_f1 = [fe_res_df[(fe_res_df["Algorithm"] == a) & (fe_res_df["Feature_Set"].str.startswith("Raw"))]["Test_F1"].iloc[0] for a in algos]
eng_f1 = [fe_res_df[(fe_res_df["Algorithm"] == a) & (fe_res_df["Feature_Set"].str.startswith("+"))]["Test_F1"].iloc[0] for a in algos]
raw_pr = [fe_res_df[(fe_res_df["Algorithm"] == a) & (fe_res_df["Feature_Set"].str.startswith("Raw"))]["CV_PR_AUC"].iloc[0] for a in algos]
eng_pr = [fe_res_df[(fe_res_df["Algorithm"] == a) & (fe_res_df["Feature_Set"].str.startswith("+"))]["CV_PR_AUC"].iloc[0] for a in algos]

b_raw = axes[0].bar(x - w / 2, raw_f1, width=w, label="Raw Clean (38 Features)", color="#718096", alpha=0.88, edgecolor="white")
b_eng = axes[0].bar(x + w / 2, eng_f1, width=w, label="+ Domain FE (50 Features)", color=COLOR_GREEN, alpha=0.92, edgecolor="white")

for i, (r_val, e_val, r_pr, e_pr) in enumerate(zip(raw_f1, eng_f1, raw_pr, eng_pr)):
    axes[0].text(x[i] - w / 2, r_val + 0.002, f"{r_val:.4f}", ha="center", va="bottom", fontsize=8.8)
    delta = (e_val - r_val) * 100
    sign = "+" if delta >= 0 else ""
    axes[0].text(
        x[i] + w / 2, e_val + 0.002,
        f"{e_val:.4f}\n({sign}{delta:.2f} pp)",
        ha="center", va="bottom", fontsize=8.6, fontweight="bold",
        color=COLOR_GREEN if delta >= 0 else COLOR_RED,
    )
    axes[0].text(
        x[i], 0.876,
        f"CV PR-AUC:\n{r_pr:.4f} → {e_pr:.4f}",
        ha="center", va="bottom", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7FAFC", edgecolor="#CBD5E0"),
    )

axes[0].set_xticks(x)
axes[0].set_xticklabels(algos, fontsize=10.5, fontweight="bold")
axes[0].set_ylim(0.87, 0.965)
axes[0].set_ylabel("Hold-out Test F1-Score (scale_pos_weight)")
axes[0].set_title("Feature Engineering Ablation (38 vs. 50 Features)")
axes[0].legend(loc="upper right", frameon=True)
axes[0].grid(axis="x", visible=False)

# Right: Top 15 features in 50-feature LightGBM model highlighting Engineered Features
top15_fe = shap_fe_df.head(15).iloc[::-1]
bar_cols = [COLOR_GREEN if is_fe else COLOR_BLUE for is_fe in top15_fe["Is_Engineered"]]
axes[1].barh(top15_fe["Feature"], top15_fe["MeanAbsSHAP"], color=bar_cols, alpha=0.90, edgecolor="white")
for i, v in enumerate(top15_fe["MeanAbsSHAP"]):
    axes[1].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=8.5, fontweight="bold")
axes[1].set_xlim(0, top15_fe["MeanAbsSHAP"].max() * 1.2)
axes[1].set_xlabel("Mean |SHAP Value| (LightGBM + Domain FE)")
axes[1].set_title("Top 15 Global Features (Green = New Domain FE)")
axes[1].grid(axis="y", visible=False)

from matplotlib.patches import Patch
axes[1].legend(
    handles=[
        Patch(facecolor=COLOR_GREEN, label="New Engineered Feature (FE_*)"),
        Patch(facecolor=COLOR_BLUE, label="Original Behavioral Feature"),
    ],
    loc="lower right", frameon=True, fontsize=8.8,
)

fig.suptitle(
    "Domain-Driven Ethereum Feature Engineering: Ablation & SHAP Validation",
    fontsize=14, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "15_feature_engineering_ablation.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 1A figures (14, 15) and engineered dataset successfully!")
