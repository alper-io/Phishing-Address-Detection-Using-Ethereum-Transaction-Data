"""
03_shap_explainability.py
Ethereum Phishing / Fraud Address Detection - SHAP Global, Dependence & Local Explainability.
Computes TreeSHAP explanations for the Champion model and compares SHAP feature rankings
across LightGBM, XGBoost, and CatBoost.

Runs on Google Colab via `colab exec -s edc9cc -f src/03_shap_explainability.py`.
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
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_ROOT = "/content/eth_phishing_project"
DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_clean.csv")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
MOD_DIR = os.path.join(OUT_ROOT, "models")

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

COLOR_POS = "#D9383A"   # Pushes toward Phishing (+)
COLOR_NEG = "#2B6CB0"   # Pushes toward Legitimate (-)

# ---------------------------------------------------------------------------
# 1. Load Data, Split & Fitted Models
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
split_meta = joblib.load(os.path.join(MOD_DIR, "split_meta.joblib"))
with open(os.path.join(TAB_DIR, "champion_summary.json"), "r", encoding="utf-8") as f:
    champ_meta = json.load(f)

feature_cols = split_meta["feature_cols"]
test_idx = split_meta["test_index"]

X_test = df.loc[test_idx, feature_cols].reset_index(drop=True)
y_test = df.loc[test_idx, "FLAG"].astype(int).reset_index(drop=True)

champion_model = joblib.load(os.path.join(MOD_DIR, "champion_model.joblib"))
champion_name = champ_meta["champion_model"]

spw_models = {
    "LightGBM": joblib.load(os.path.join(MOD_DIR, "spw_lightgbm.joblib")),
    "XGBoost": joblib.load(os.path.join(MOD_DIR, "spw_xgboost.joblib")),
    "CatBoost": joblib.load(os.path.join(MOD_DIR, "spw_catboost.joblib")),
}

print(f"Loaded Champion Model: {champion_name}")
print(f"Test set for SHAP: {X_test.shape}")


# ---------------------------------------------------------------------------
# 2. Robust TreeSHAP Extractor (Supports Pipelines & All 3 GBDT Libraries)
# ---------------------------------------------------------------------------
def extract_tree_shap(est, X_df: pd.DataFrame):
    """Return (shap_values_2d, base_value_float, pred_probs_1d)."""
    pred_probs = est.predict_proba(X_df)[:, 1]

    if isinstance(est, ImbPipeline):
        scaler = est.named_steps["scaler"]
        clf = est.named_steps["clf"]
        X_in = pd.DataFrame(scaler.transform(X_df), columns=X_df.columns)
    else:
        clf = est
        X_in = X_df

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_in)

    # Normalize output across SHAP / library versions to 2D (n_samples, n_features) for class 1
    if isinstance(sv, list):
        sv_pos = np.asarray(sv[1], dtype=float)
    else:
        sv_arr = np.asarray(sv, dtype=float)
        if sv_arr.ndim == 3:
            sv_pos = sv_arr[:, :, 1]
        else:
            sv_pos = sv_arr

    ev = explainer.expected_value
    if isinstance(ev, (list, tuple, np.ndarray)):
        ev_arr = np.asarray(ev).ravel()
        base_val = float(ev_arr[1] if len(ev_arr) > 1 else ev_arr[0])
    else:
        base_val = float(ev)

    return sv_pos, base_val, pred_probs


print("Computing TreeSHAP values for Champion and all 3 GBDT families...")
champ_sv, champ_base, champ_probs = extract_tree_shap(champion_model, X_test)

model_shap_means = {}
for algo_name, mod in spw_models.items():
    sv_m, _, _ = extract_tree_shap(mod, X_test)
    model_shap_means[algo_name] = np.mean(np.abs(sv_m), axis=0)

champ_mean_abs = np.mean(np.abs(champ_sv), axis=0)
champ_mean_signed_pos = np.mean(champ_sv[y_test == 1], axis=0)

imp_df = pd.DataFrame({
    "Feature": feature_cols,
    "Champion_MeanAbsSHAP": champ_mean_abs,
    "Champion_MeanSHAP_Phishing": champ_mean_signed_pos,
    "LightGBM_MeanAbsSHAP": model_shap_means["LightGBM"],
    "XGBoost_MeanAbsSHAP": model_shap_means["XGBoost"],
    "CatBoost_MeanAbsSHAP": model_shap_means["CatBoost"],
}).sort_values("Champion_MeanAbsSHAP", ascending=False).reset_index(drop=True)

imp_df["Champion_Rank"] = np.arange(1, len(imp_df) + 1)
imp_df["LightGBM_Rank"] = imp_df["LightGBM_MeanAbsSHAP"].rank(ascending=False).astype(int)
imp_df["XGBoost_Rank"] = imp_df["XGBoost_MeanAbsSHAP"].rank(ascending=False).astype(int)
imp_df["CatBoost_Rank"] = imp_df["CatBoost_MeanAbsSHAP"].rank(ascending=False).astype(int)

imp_df.to_csv(os.path.join(TAB_DIR, "shap_feature_importance.csv"), index=False)

print("\n=== TOP 12 FEATURES BY MEAN |SHAP| (CHAMPION) ===")
print(imp_df[["Champion_Rank", "Feature", "Champion_MeanAbsSHAP", "LightGBM_Rank", "XGBoost_Rank", "CatBoost_Rank"]].head(12).to_string(index=False))

# ---------------------------------------------------------------------------
# Figure 10: SHAP Beeswarm Summary Plot (Top 15 Features)
# ---------------------------------------------------------------------------
shap_exp = shap.Explanation(
    values=champ_sv,
    base_values=np.full(len(X_test), champ_base),
    data=X_test.values,
    feature_names=feature_cols,
)

plt.figure(figsize=(11.5, 7.6))
shap.plots.beeswarm(shap_exp, max_display=16, show=False)
plt.title(
    f"SHAP Summary Beeswarm Plot — Top 15 Phishing Indicators ({champion_name})",
    fontsize=13.5, fontweight="bold", pad=14,
)
plt.xlabel("SHAP Value (Impact on Log-Odds of Phishing / Fraud)", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "10_shap_summary_beeswarm.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 11: Global Mean |SHAP| Bar + Cross-Model SHAP Consistency Heatmap
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

top15_imp = imp_df.head(15).iloc[::-1]
axes[0].barh(
    top15_imp["Feature"], top15_imp["Champion_MeanAbsSHAP"],
    color="#2B6CB0", alpha=0.88, edgecolor="white",
)
for i, v in enumerate(top15_imp["Champion_MeanAbsSHAP"]):
    axes[0].text(v + 0.015, i, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")
axes[0].set_xlim(0, top15_imp["Champion_MeanAbsSHAP"].max() * 1.18)
axes[0].set_xlabel("Mean |SHAP Value| (Log-Odds Magnitude)")
axes[0].set_title(f"Top 15 Global Features — {champion_name}")
axes[0].grid(axis="y", visible=False)

# Right: Cross-Model Normalized SHAP Share (%) across LightGBM, XGBoost, CatBoost
top12_feats = imp_df.head(12)["Feature"].tolist()
cross_mat = pd.DataFrame(index=top12_feats)
for algo_name in ["LightGBM", "XGBoost", "CatBoost"]:
    col = f"{algo_name}_MeanAbsSHAP"
    total = imp_df[col].sum()
    shares = imp_df.set_index("Feature").loc[top12_feats, col] / total * 100.0
    cross_mat[algo_name] = shares

short_idx = [f[:32] + "…" if len(f) > 33 else f for f in cross_mat.index]
cross_mat.index = short_idx

sns.heatmap(
    cross_mat, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.8, linecolor="white",
    annot_kws={"size": 9.5, "fontweight": "bold"},
    cbar_kws={"label": "Share of Total |SHAP| (%)", "shrink": 0.85},
    ax=axes[1],
)
axes[1].set_title("Cross-Model SHAP Importance Consistency (scale_pos_weight)")
axes[1].set_xlabel("GBDT Algorithm")
axes[1].set_ylabel("")

fig.suptitle(
    "Global Feature Importance & Cross-Model Explainability Consensus",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "11_shap_global_bar_and_cross_model.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 12: 2x2 SHAP Dependence Plots (Explicitly Including Requested Temporal Features)
# ---------------------------------------------------------------------------
priority_feats = [
    "Time Diff between first and last (Mins)",
    "Avg min between received tnx",
]
# Add next top 2 features from SHAP ranking that are not already in priority_feats
dep_feats = list(priority_feats)
for f in imp_df["Feature"].tolist():
    if f not in dep_feats:
        dep_feats.append(f)
    if len(dep_feats) == 4:
        break

fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
axes = axes.flatten()

for ax, feat in zip(axes, dep_feats):
    f_idx = feature_cols.index(feat)
    x_raw = X_test[feat].values
    sv_col = champ_sv[:, f_idx]

    # Pick strongest interacting feature (highest absolute correlation with residuals or top other feature)
    best_int_feat = None
    best_corr = -1.0
    for cand in imp_df["Feature"].head(10).tolist():
        if cand == feat:
            continue
        c_val = abs(pd.Series(X_test[cand].values).corr(pd.Series(sv_col), method="spearman"))
        if np.isfinite(c_val) and c_val > best_corr:
            best_corr = c_val
            best_int_feat = cand

    color_raw = X_test[best_int_feat].values
    color_log = np.log1p(np.clip(color_raw, a_min=0, a_max=None))

    # Plot on log1p(x) for non-negative heavy-tailed Ethereum metrics (or symlog if negatives exist)
    if np.min(x_raw) >= 0:
        x_plot = np.log1p(x_raw)
        xlabel = f"log1p({feat})"
    else:
        x_plot = np.sign(x_raw) * np.log1p(np.abs(x_raw))
        xlabel = f"signed_log1p({feat})"

    sc = ax.scatter(
        x_plot, sv_col, c=color_log, cmap="coolwarm",
        s=14, alpha=0.68, edgecolors="none",
    )
    ax.axhline(0, color="#2D3748", linestyle="--", lw=1.0, alpha=0.7)

    # Smooth binned trend line for instant visual clarity in slides
    df_trend = pd.DataFrame({"x": x_plot, "y": sv_col}).sort_values("x")
    try:
        bins = pd.qcut(df_trend["x"], q=12, duplicates="drop")
        trend = df_trend.groupby(bins, observed=False).mean()
        ax.plot(trend["x"], trend["y"], color="#1A202C", lw=2.2, marker="o", markersize=4, label="Binned Mean Trend")
        ax.legend(loc="best", fontsize=8.5, frameon=True)
    except Exception:
        pass

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    short_c = best_int_feat[:22] + "…" if len(best_int_feat) > 23 else best_int_feat
    cbar.set_label(f"log1p({short_c})", fontsize=8.5)

    rank_num = int(imp_df.loc[imp_df["Feature"] == feat, "Champion_Rank"].iloc[0])
    ax.set_title(f"#{rank_num}: {feat}", fontsize=11.5)
    ax.set_xlabel(xlabel, fontsize=9.8)
    ax.set_ylabel("SHAP Value (Log-Odds Impact)", fontsize=9.8)

fig.suptitle(
    f"SHAP Dependence Plots — Non-Linear Behavioral Signatures ({champion_name})",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "12_shap_dependence_plots.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 13: Local Explainability Case Studies (TP, TN, Error Case)
# ---------------------------------------------------------------------------
preds = (champ_probs >= 0.50).astype(int)
tp_idx_candidates = np.where((y_test == 1) & (preds == 1))[0]
tn_idx_candidates = np.where((y_test == 0) & (preds == 0))[0]
fn_idx_candidates = np.where((y_test == 1) & (preds == 0))[0]
fp_idx_candidates = np.where((y_test == 0) & (preds == 1))[0]

# Pick representative high-confidence TP, TN, and most confident FN (or FP if no FN)
tp_i = int(tp_idx_candidates[np.argmax(champ_probs[tp_idx_candidates])])
tn_i = int(tn_idx_candidates[np.argmin(champ_probs[tn_idx_candidates])])
if len(fn_idx_candidates) > 0:
    err_i = int(fn_idx_candidates[np.argmin(champ_probs[fn_idx_candidates])])
    err_label = "False Negative (Missed Phishing)"
else:
    err_i = int(fp_idx_candidates[np.argmax(champ_probs[fp_idx_candidates])])
    err_label = "False Positive (False Alarm)"

cases = [
    ("True Positive (Detected Phishing)", tp_i),
    ("True Negative (Legitimate Account)", tn_i),
    (err_label, err_i),
]

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8))
case_records = []

for ax, (case_title, idx_i) in zip(axes, cases):
    sv_row = champ_sv[idx_i]
    x_row = X_test.iloc[idx_i]
    prob_i = float(champ_probs[idx_i])
    true_i = int(y_test.iloc[idx_i])

    # Top 9 local contributors by |SHAP|
    top_k_idx = np.argsort(np.abs(sv_row))[::-1][:9][::-1]
    top_names = []
    top_vals = []
    for fi in top_k_idx:
        fn = feature_cols[fi]
        short_fn = fn[:25] + "…" if len(fn) > 26 else fn
        fv = x_row.iloc[fi]
        fv_str = f"{fv:.1f}" if abs(fv) >= 10 else f"{fv:.3f}"
        top_names.append(f"{short_fn}\n(val={fv_str})")
        top_vals.append(float(sv_row[fi]))

    bar_cols = [COLOR_POS if v > 0 else COLOR_NEG for v in top_vals]
    ax.barh(range(len(top_vals)), top_vals, color=bar_cols, alpha=0.88, edgecolor="white")
    ax.axvline(0, color="#1A202C", lw=1.0)
    ax.set_yticks(range(len(top_vals)))
    ax.set_yticklabels(top_names, fontsize=8.3)

    vmax = max(abs(min(top_vals)), abs(max(top_vals))) * 1.28
    ax.set_xlim(-vmax, vmax)
    for j, v in enumerate(top_vals):
        off = 0.03 * vmax if v >= 0 else -0.03 * vmax
        ha = "left" if v >= 0 else "right"
        ax.text(v + off, j, f"{v:+.2f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")

    ax.set_xlabel("SHAP Contribution (Log-Odds)")
    ax.set_title(
        f"{case_title}\nTrue={true_i} | Pred Prob={prob_i:.3f} (Test #{idx_i})",
        fontsize=10.5,
    )
    ax.grid(axis="y", visible=False)

    case_records.append({
        "case": case_title,
        "test_row_idx": idx_i,
        "true_flag": true_i,
        "pred_prob": round(prob_i, 4),
        "base_log_odds": round(champ_base, 4),
        "top_drivers": [
            {
                "feature": feature_cols[int(fi)],
                "value": float(x_row.iloc[int(fi)]),
                "shap": round(float(sv_row[int(fi)]), 4),
            }
            for fi in top_k_idx[::-1][:6]
        ],
    })

with open(os.path.join(TAB_DIR, "shap_case_studies.json"), "w", encoding="utf-8") as f:
    json.dump(case_records, f, indent=2)

fig.suptitle(
    f"Local SHAP Explanations: Why Individual Ethereum Accounts Were Flagged or Cleared ({champion_name})",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "13_shap_waterfall_cases.png"), bbox_inches="tight")
plt.close()

print("Saved SHAP figures and tables successfully!")
for f in sorted(os.listdir(FIG_DIR)):
    if f.startswith(("10_", "11_", "12_", "13_")):
        print("  -", os.path.join(FIG_DIR, f))
