"""
02_model_benchmark.py
Ethereum Phishing / Fraud Address Detection - Imbalance Strategy & GBDT Benchmark.
Compares LightGBM, XGBoost, and CatBoost across 3 imbalance handling strategies:
  1. Baseline (unweighted)
  2. SMOTE (StandardScaler + SMOTE strictly inside CV folds via imblearn Pipeline)
  3. scale_pos_weight (cost-sensitive class weighting = n_neg / n_pos)

Runs on Google Colab via `colab exec -s edc9cc -f src/02_model_benchmark.py`.
"""

import json
import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_ROOT = "/content/eth_phishing_project"
DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_clean.csv")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
MOD_DIR = os.path.join(OUT_ROOT, "models")

for d in [FIG_DIR, TAB_DIR, MOD_DIR]:
    os.makedirs(d, exist_ok=True)

SEED = 42
np.random.seed(SEED)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ALGO_COLORS = {
    "LightGBM": "#2B6CB0",   # Blue
    "XGBoost": "#D97706",    # Amber / Orange
    "CatBoost": "#2F855A",   # Emerald Green
}
STRAT_STYLES = {
    "Baseline": ":",
    "SMOTE": "--",
    "scale_pos_weight": "-",
}

# ---------------------------------------------------------------------------
# 1. Load Clean Dataset & Stratified 80/20 Train/Test Split
# ---------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c != "FLAG"]
X = df[feature_cols].copy()
y = df["FLAG"].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED
)

# Persist exact split for SHAP script
joblib.dump(
    {
        "feature_cols": feature_cols,
        "train_index": X_train.index.to_numpy(),
        "test_index": X_test.index.to_numpy(),
    },
    os.path.join(MOD_DIR, "split_meta.joblib"),
)

spw_train = float((y_train == 0).sum() / (y_train == 1).sum())
print(f"Train shape: {X_train.shape} (Phishing: {y_train.sum()}, {100*y_train.mean():.2f}%)")
print(f"Test  shape: {X_test.shape}  (Phishing: {y_test.sum()}, {100*y_test.mean():.2f}%)")
print(f"Computed scale_pos_weight (train): {spw_train:.4f}")


# ---------------------------------------------------------------------------
# 2. Model Factory
# ---------------------------------------------------------------------------
def build_estimator(algo: str, strategy: str, spw: float):
    """Build an unfitted estimator/pipeline for (algo, strategy)."""
    use_spw = spw if strategy == "scale_pos_weight" else 1.0

    if algo == "LightGBM":
        clf = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=use_spw,
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        )
    elif algo == "XGBoost":
        clf = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=use_spw,
            eval_metric="logloss",
            tree_method="hist",
            random_state=SEED,
            n_jobs=-1,
        )
    elif algo == "CatBoost":
        clf = CatBoostClassifier(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            scale_pos_weight=use_spw,
            eval_metric="Logloss",
            random_seed=SEED,
            verbose=0,
            thread_count=-1,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    if strategy == "SMOTE":
        # Scaling before SMOTE prevents huge-magnitude features from dominating k-NN distances
        return ImbPipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=SEED, k_neighbors=5)),
            ("clf", clf),
        ])
    return clf


def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "F1": float(f1_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "Balanced_Acc": float(balanced_accuracy_score(y_true, y_pred)),
    }


# ---------------------------------------------------------------------------
# 3. Stratified 5-Fold Cross-Validation + Hold-out Test Evaluation
# ---------------------------------------------------------------------------
algos = ["LightGBM", "XGBoost", "CatBoost"]
strategies = ["Baseline", "SMOTE", "scale_pos_weight"]
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

results = []
oof_probs = {}
test_probs = {}
fitted_models = {}

print("\n=== RUNNING 5-FOLD CV & HOLD-OUT BENCHMARK (9 CONFIGURATIONS) ===")
for algo in algos:
    for strat in strategies:
        key = f"{algo} | {strat}"
        t0 = time.perf_counter()

        fold_metrics = []
        oof_pred = np.zeros(len(X_train), dtype=float)

        for tr_idx, va_idx in skf.split(X_train, y_train):
            X_tr, y_tr = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
            X_va, y_va = X_train.iloc[va_idx], y_train.iloc[va_idx]
            fold_spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

            est = build_estimator(algo, strat, fold_spw)
            est.fit(X_tr, y_tr)
            va_prob = est.predict_proba(X_va)[:, 1]
            oof_pred[va_idx] = va_prob
            fold_metrics.append(compute_metrics(y_va, va_prob))

        cv_df = pd.DataFrame(fold_metrics)

        # Fit final model on full 80% train set and evaluate on 20% hold-out test set
        t_fit_start = time.perf_counter()
        final_est = build_estimator(algo, strat, spw_train)
        final_est.fit(X_train, y_train)
        fit_sec = time.perf_counter() - t_fit_start

        te_prob = final_est.predict_proba(X_test)[:, 1]
        te_metrics = compute_metrics(y_test, te_prob)

        oof_probs[key] = oof_pred
        test_probs[key] = te_prob
        fitted_models[key] = final_est

        row = {
            "Model": key,
            "Algorithm": algo,
            "Strategy": strat,
            "CV_PR_AUC_Mean": cv_df["PR_AUC"].mean(),
            "CV_PR_AUC_Std": cv_df["PR_AUC"].std(),
            "CV_ROC_AUC_Mean": cv_df["ROC_AUC"].mean(),
            "CV_ROC_AUC_Std": cv_df["ROC_AUC"].std(),
            "CV_F1_Mean": cv_df["F1"].mean(),
            "CV_F1_Std": cv_df["F1"].std(),
            "CV_Precision_Mean": cv_df["Precision"].mean(),
            "CV_Recall_Mean": cv_df["Recall"].mean(),
            "CV_MCC_Mean": cv_df["MCC"].mean(),
            "Test_PR_AUC": te_metrics["PR_AUC"],
            "Test_ROC_AUC": te_metrics["ROC_AUC"],
            "Test_F1": te_metrics["F1"],
            "Test_Precision": te_metrics["Precision"],
            "Test_Recall": te_metrics["Recall"],
            "Test_MCC": te_metrics["MCC"],
            "Test_Balanced_Acc": te_metrics["Balanced_Acc"],
            "Fit_Time_Sec": round(fit_sec, 2),
        }
        results.append(row)
        elapsed = time.perf_counter() - t0
        print(
            f"[{key:28s}] CV PR-AUC={row['CV_PR_AUC_Mean']:.4f}±{row['CV_PR_AUC_Std']:.4f} | "
            f"CV F1={row['CV_F1_Mean']:.4f} | Test PR-AUC={row['Test_PR_AUC']:.4f} | "
            f"Test F1={row['Test_F1']:.4f} | Test Recall={row['Test_Recall']:.4f} ({elapsed:.1f}s)"
        )

res_df = pd.DataFrame(results).sort_values("CV_PR_AUC_Mean", ascending=False).reset_index(drop=True)
res_df.to_csv(os.path.join(TAB_DIR, "model_benchmark_results.csv"), index=False)

# Save best model per algorithm (by CV_PR_AUC_Mean) and overall champion
best_per_algo = {}
for algo in algos:
    sub = res_df[res_df["Algorithm"] == algo].sort_values("CV_PR_AUC_Mean", ascending=False)
    best_key = sub.iloc[0]["Model"]
    best_per_algo[algo] = best_key
    joblib.dump(fitted_models[best_key], os.path.join(MOD_DIR, f"best_{algo.lower()}.joblib"))

# Also save unweighted/weighted tree-native models for clean TreeSHAP across all 3 algos
for algo in algos:
    spw_key = f"{algo} | scale_pos_weight"
    joblib.dump(fitted_models[spw_key], os.path.join(MOD_DIR, f"spw_{algo.lower()}.joblib"))

champion_key = res_df.iloc[0]["Model"]
champion_algo = res_df.iloc[0]["Algorithm"]
champion_strat = res_df.iloc[0]["Strategy"]
joblib.dump(fitted_models[champion_key], os.path.join(MOD_DIR, "champion_model.joblib"))

# ---------------------------------------------------------------------------
# 4. Out-of-Fold Threshold Optimization for Champion Model (Zero Test Leakage)
# ---------------------------------------------------------------------------
thresholds = np.linspace(0.05, 0.95, 181)
oof_p = oof_probs[champion_key]
f1_curve, prec_curve, rec_curve = [], [], []
for th in thresholds:
    yp = (oof_p >= th).astype(int)
    f1_curve.append(f1_score(y_train, yp))
    prec_curve.append(precision_score(y_train, yp, zero_division=0))
    rec_curve.append(recall_score(y_train, yp, zero_division=0))

best_th_idx = int(np.argmax(f1_curve))
best_th = float(thresholds[best_th_idx])

test_default_metrics = compute_metrics(y_test, test_probs[champion_key], threshold=0.50)
test_tuned_metrics = compute_metrics(y_test, test_probs[champion_key], threshold=best_th)

champion_summary = {
    "champion_model": champion_key,
    "champion_algorithm": champion_algo,
    "champion_strategy": champion_strat,
    "best_per_algorithm": best_per_algo,
    "optimal_oof_f1_threshold": round(best_th, 4),
    "test_metrics_at_0.50": test_default_metrics,
    "test_metrics_at_optimal_threshold": test_tuned_metrics,
}
with open(os.path.join(TAB_DIR, "champion_summary.json"), "w", encoding="utf-8") as f:
    json.dump(champion_summary, f, indent=2)

print("\n=== CHAMPION SUMMARY ===")
print(json.dumps(champion_summary, indent=2))

# ---------------------------------------------------------------------------
# Figure 05: Comprehensive Model Comparison Grouped Bar Chart (CV Mean ± Std)
# ---------------------------------------------------------------------------
plot_order = [f"{a} | {s}" for a in algos for s in strategies]
df_ord = res_df.set_index("Model").loc[plot_order].reset_index()

metrics_to_plot = [
    ("CV_PR_AUC_Mean", "CV_PR_AUC_Std", "PR-AUC (Avg Precision)"),
    ("CV_ROC_AUC_Mean", "CV_ROC_AUC_Std", "ROC-AUC"),
    ("CV_F1_Mean", "CV_F1_Std", "F1-Score (Phishing)"),
]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.6), sharey=True)
y_pos = np.arange(len(df_ord))
bar_colors = [ALGO_COLORS[a] for a in df_ord["Algorithm"]]

for ax, (m_col, s_col, title) in zip(axes, metrics_to_plot):
    vals = df_ord[m_col].values
    errs = df_ord[s_col].values
    bars = ax.barh(y_pos, vals, xerr=errs, color=bar_colors, alpha=0.88, capsize=3, edgecolor="white")
    best_idx = int(np.argmax(vals))
    bars[best_idx].set_edgecolor("#1A202C")
    bars[best_idx].set_linewidth(2.0)

    lo = max(0.75, vals.min() - 0.05)
    ax.set_xlim(lo, min(1.015, vals.max() + 0.032))
    for i, (v, e) in enumerate(zip(vals, errs)):
        weight = "bold" if i == best_idx else "normal"
        ax.text(v + e + 0.003, i, f"{v:.4f}", va="center", fontsize=8.5, fontweight=weight)
    ax.set_title(title)
    ax.set_xlabel("5-Fold Stratified CV Score")
    ax.grid(axis="y", visible=False)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(df_ord["Model"], fontsize=9.5)
axes[0].invert_yaxis()

fig.suptitle(
    "5-Fold Cross-Validation Performance: LightGBM vs. XGBoost vs. CatBoost × Imbalance Strategies",
    fontsize=14, fontweight="bold", y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_model_comparison_grouped_bar.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 06: 3x3 Strategy × Algorithm Heatmap Matrix (Hold-out Test Metrics)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
heatmap_specs = [
    ("Test_PR_AUC", "Hold-out Test PR-AUC", "YlGnBu"),
    ("Test_F1", "Hold-out Test F1-Score", "YlGn"),
    ("Test_Recall", "Hold-out Test Recall (Phishing)", "OrRd"),
]

for ax, (col, title, cmap) in zip(axes, heatmap_specs):
    piv = res_df.pivot(index="Algorithm", columns="Strategy", values=col).loc[algos, strategies]
    sns.heatmap(
        piv, annot=True, fmt=".4f", cmap=cmap, linewidths=1.2, linecolor="white",
        annot_kws={"size": 11, "fontweight": "bold"}, cbar_kws={"shrink": 0.85}, ax=ax,
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Imbalance Handling Strategy")
    ax.set_ylabel("" if ax != axes[0] else "Algorithm")

fig.suptitle(
    "Algorithm × Imbalance Strategy Performance Matrix (Hold-out Test Set, N = 1,964)",
    fontsize=14, fontweight="bold", y=1.03,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "06_strategy_heatmap_matrix.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 07: ROC Curves & Precision-Recall Curves (All 9 Configurations)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0))

for algo in algos:
    for strat in strategies:
        key = f"{algo} | {strat}"
        probs = test_probs[key]
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_val = roc_auc_score(y_test, probs)
        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_val = average_precision_score(y_test, probs)

        lw = 2.5 if key == champion_key else 1.5
        alpha = 0.98 if key == champion_key else 0.72
        axes[0].plot(
            fpr, tpr,
            color=ALGO_COLORS[algo], linestyle=STRAT_STYLES[strat], lw=lw, alpha=alpha,
            label=f"{key} (AUC={roc_val:.4f})",
        )
        axes[1].plot(
            rec, prec,
            color=ALGO_COLORS[algo], linestyle=STRAT_STYLES[strat], lw=lw, alpha=alpha,
            label=f"{key} (AP={pr_val:.4f})",
        )

axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random (AUC=0.5000)")
axes[0].set_xlim(-0.01, 0.35)
axes[0].set_ylim(0.65, 1.01)
axes[0].set_xlabel("False Positive Rate (Zoomed 0.00–0.35)")
axes[0].set_ylabel("True Positive Rate (Recall)")
axes[0].set_title("ROC Curves (Zoomed Top-Left Region)")
axes[0].legend(loc="lower right", fontsize=8.0, frameon=True)

baseline_pr = y_test.mean()
axes[1].axhline(baseline_pr, color="k", linestyle="--", lw=1.0, alpha=0.5, label=f"No-Skill ({baseline_pr:.3f})")
axes[1].set_xlim(0.0, 1.01)
axes[1].set_ylim(0.45, 1.02)
axes[1].set_xlabel("Recall (Phishing Detection Rate)")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision–Recall Curves (Hold-out Test Set)")
axes[1].legend(loc="lower left", fontsize=8.0, frameon=True)

fig.suptitle(
    "Discrimination Performance Across All 9 Model Configurations (Hold-out Test Set)",
    fontsize=14, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_roc_and_pr_curves.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 08: Confusion Matrices for Best Strategy of Each Algorithm
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))

for ax, algo in zip(axes, algos):
    best_key = best_per_algo[algo]
    probs = test_probs[best_key]
    preds = (probs >= 0.50).astype(int)
    cm = confusion_matrix(y_test, preds)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0

    annot = np.empty_like(cm, dtype=object)
    for r in range(2):
        for c in range(2):
            annot[r, c] = f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)"

    sns.heatmap(
        cm_pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100,
        cbar=False, linewidths=1.5, linecolor="white",
        annot_kws={"size": 11.5, "fontweight": "bold"},
        xticklabels=["Pred: Legit", "Pred: Phish"],
        yticklabels=["True: Legit", "True: Phish"],
        ax=ax,
    )
    f1_val = f1_score(y_test, preds)
    rec_val = recall_score(y_test, preds)
    prec_val = precision_score(y_test, preds)
    ax.set_title(f"{best_key}\nF1={f1_val:.4f} | P={prec_val:.3f} | R={rec_val:.3f}", fontsize=11)

fig.suptitle(
    "Confusion Matrices — Best Configuration per GBDT Algorithm (Hold-out Test Set)",
    fontsize=14, fontweight="bold", y=1.03,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_confusion_matrices_best_per_algo.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 09: Threshold Trade-off Curve for Champion Model
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 5.2))
ax.plot(thresholds, prec_curve, label="Precision (OOF CV)", color="#2B6CB0", lw=2.2)
ax.plot(thresholds, rec_curve, label="Recall (OOF CV)", color="#D9383A", lw=2.2)
ax.plot(thresholds, f1_curve, label="F1-Score (OOF CV)", color="#2F855A", lw=2.6)

ax.axvline(0.50, color="#718096", linestyle=":", lw=1.6, label="Default Threshold = 0.50")
ax.axvline(best_th, color="#1A202C", linestyle="--", lw=1.8, label=f"Optimal OOF F1 Threshold = {best_th:.2f}")
ax.scatter([best_th], [f1_curve[best_th_idx]], color="#2F855A", s=70, zorder=5)

ax.annotate(
    f"Peak OOF F1 = {f1_curve[best_th_idx]:.4f}\n"
    f"Test F1 @ {best_th:.2f} = {test_tuned_metrics['F1']:.4f}\n"
    f"(Recall={test_tuned_metrics['Recall']:.3f}, Prec={test_tuned_metrics['Precision']:.3f})",
    xy=(best_th, f1_curve[best_th_idx]),
    xytext=(min(0.62, best_th + 0.12), max(0.55, f1_curve[best_th_idx] - 0.18)),
    fontsize=9.5,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FFF4", edgecolor="#2F855A", lw=1.2),
    arrowprops=dict(arrowstyle="->", color="#2F855A", lw=1.4),
)

ax.set_xlim(0.05, 0.95)
ax.set_ylim(0.40, 1.02)
ax.set_xlabel("Classification Decision Threshold")
ax.set_ylabel("Score")
ax.set_title(f"Decision Threshold Trade-off Analysis — Champion Model ({champion_key})")
ax.legend(loc="lower left", frameon=True)

plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_threshold_tradeoff_curve.png"), bbox_inches="tight")
plt.close()

print("Saved benchmark figures and tables successfully!")
