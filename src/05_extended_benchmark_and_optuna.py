"""
05_extended_benchmark_and_optuna.py
Phase 1B:
  1. Full Model Progression Ladder on Engineered Features (50 features):
     - Logistic Regression (Balanced, signed-log1p scaled)
     - Random Forest (Balanced)
     - Balanced Bagging (Undersampling + Bagging)
     - PyTorch MLP with Binary Focal Loss (alpha=0.75, gamma=2.0)
     - CatBoost (scale_pos_weight)
     - XGBoost (scale_pos_weight)
     - LightGBM (Default scale_pos_weight)
     - LightGBM (Optuna Tuned, 30 trials maximizing 5-Fold CV PR-AUC)
     - Soft Voting Ensemble (Optuna LightGBM + XGBoost + CatBoost)
  2. Probability Calibration Analysis (Raw vs. Platt Sigmoid vs. Isotonic) + Brier Score & ECE

Runs on Google Colab via `colab exec -s edc9cc -f src/05_extended_benchmark_and_optuna.py`.
"""

import json
import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedBaggingClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
OUT_ROOT = "/content/eth_phishing_project"
ENG_DATA_PATH = os.path.join(OUT_ROOT, "data", "ethereum_engineered.csv")
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
MOD_DIR = os.path.join(OUT_ROOT, "models")

SEED = 42
np.random.seed(SEED)
N_THREADS = 2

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
# Signed-log1p Preprocessor for Linear & Neural Models
# ---------------------------------------------------------------------------
def signed_log1p(X):
    arr = np.asarray(X, dtype=np.float64)
    return np.sign(arr) * np.log1p(np.abs(arr))


# ---------------------------------------------------------------------------
# PyTorch Tabular MLP with Binary Focal Loss (Lazy torch import to avoid OpenMP clash with LightGBM)
# ---------------------------------------------------------------------------
class FocalMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, epochs: int = 30, batch_size: int = 128, lr: float = 2e-3,
                 alpha: float = 0.75, gamma: float = 2.0, seed: int = 42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.alpha = alpha
        self.gamma = gamma
        self.seed = seed

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.set_num_threads(N_THREADS)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.scaler_ = StandardScaler()
        X_s = self.scaler_.fit_transform(signed_log1p(X))
        X_t = torch.tensor(X_s, dtype=torch.float32)
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))

        model = nn.Sequential(
            nn.Linear(X_s.shape[1], 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        bce = nn.BCEWithLogitsLoss(reduction="none")
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs)

        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
        model.train()
        for _ in range(self.epochs):
            for bx, by in loader:
                if len(bx) < 2:
                    continue
                optimizer.zero_grad()
                logits = model(bx).squeeze(-1)
                bce_loss = bce(logits, by)
                probs = torch.sigmoid(logits)
                pt = torch.where(by == 1, probs, 1.0 - probs)
                alpha_t = torch.where(by == 1, self.alpha, 1.0 - self.alpha)
                loss = (alpha_t * ((1.0 - pt) ** self.gamma) * bce_loss).mean()
                loss.backward()
                optimizer.step()
            scheduler.step()

        model.eval()
        self.state_dict_ = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        self.in_dim_ = X_s.shape[1]
        self.model_ = model
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        import torch
        self.model_.eval()
        X_s = self.scaler_.transform(signed_log1p(X))
        X_t = torch.tensor(X_s, dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(self.model_(X_t).squeeze(-1)).numpy()
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def compute_ece(y_true, y_prob, n_bins=10):
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b0) & (y_prob < b1 if b1 < 1.0 else y_prob <= b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def calc_metrics(y_true, y_prob, thr=0.5):
    yp = (y_prob >= thr).astype(int)
    return {
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "ROC_AUC": float(roc_auc_score(y_true, y_prob)),
        "F1": float(f1_score(y_true, yp)),
        "Precision": float(precision_score(y_true, yp, zero_division=0)),
        "Recall": float(recall_score(y_true, yp, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, yp)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
    }


# ---------------------------------------------------------------------------
# 1. Load Engineered Dataset & Split
# ---------------------------------------------------------------------------
df = pd.read_csv(ENG_DATA_PATH)
split_meta = joblib.load(os.path.join(MOD_DIR, "split_meta.joblib"))
train_idx = split_meta["train_index"]
test_idx = split_meta["test_index"]

feature_cols = [c for c in df.columns if c != "FLAG"]
X_train = df.loc[train_idx, feature_cols].reset_index(drop=True)
y_train = df.loc[train_idx, "FLAG"].astype(int).reset_index(drop=True)
X_test = df.loc[test_idx, feature_cols].reset_index(drop=True)
y_test = df.loc[test_idx, "FLAG"].astype(int).reset_index(drop=True)

spw_train = float((y_train == 0).sum() / (y_train == 1).sum())
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

print(f"Loaded Engineered Dataset: {len(feature_cols)} features | Train={len(X_train)}, Test={len(X_test)}")

# ---------------------------------------------------------------------------
# 2. Optuna Hyperparameter Optimization for LightGBM (30 Trials, 3-Fold CV PR-AUC)
# ---------------------------------------------------------------------------
print("\n=== RUNNING OPTUNA HYPERPARAMETER SEARCH FOR LIGHTGBM (30 TRIALS) ===", flush=True)
t_opt = time.perf_counter()
skf_opt = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)


def optuna_objective(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 250, 650),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 95),
        "max_depth": trial.suggest_int("max_depth", 4, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
        "subsample": trial.suggest_float("subsample", 0.65, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 5.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 4.0),
        "random_state": SEED,
        "n_jobs": N_THREADS,
        "verbose": -1,
    }
    scores = []
    for ti, vi in skf_opt.split(X_train, y_train):
        clf = LGBMClassifier(**params)
        clf.fit(X_train.iloc[ti], y_train.iloc[ti])
        p = clf.predict_proba(X_train.iloc[vi])[:, 1]
        scores.append(average_precision_score(y_train.iloc[vi], p))
    mean_s = float(np.mean(scores))
    if (trial.number + 1) % 5 == 0 or trial.number == 0:
        print(f"  Optuna trial {trial.number + 1:2d}/30 | 3-Fold PR-AUC={mean_s:.5f}", flush=True)
    return mean_s


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(optuna_objective, n_trials=30, show_progress_bar=False)
opt_elapsed = time.perf_counter() - t_opt

best_lgbm_params = dict(study.best_params)
best_lgbm_params.update({"subsample_freq": 1, "random_state": SEED, "n_jobs": N_THREADS, "verbose": -1})
print(f"Optuna finished in {opt_elapsed:.1f}s | Best 5-Fold CV PR-AUC: {study.best_value:.5f}")
print("Best Params:", json.dumps(study.best_params, indent=2))

# ---------------------------------------------------------------------------
# 3. Full Model Progression Ladder (5-Fold CV + Hold-out Test)
# ---------------------------------------------------------------------------
print("\n=== EVALUATING FULL MODEL PROGRESSION LADDER (9 PARADIGMS) ===")


def build_ladder_model(name: str, spw: float):
    if name == "Logistic Regression (Balanced)":
        return Pipeline([
            ("log", FunctionTransformer(signed_log1p, validate=False)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=SEED)),
        ])
    if name == "Random Forest (Balanced)":
        return RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            class_weight="balanced", random_state=SEED, n_jobs=N_THREADS,
        )
    if name == "Balanced Bagging (Undersample)":
        return BalancedBaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=14, random_state=SEED),
            n_estimators=60, random_state=SEED, n_jobs=N_THREADS,
        )
    if name == "PyTorch MLP (Focal Loss)":
        return FocalMLPClassifier(epochs=30, batch_size=128, lr=2e-3, alpha=0.75, gamma=2.0, seed=SEED)
    if name == "CatBoost (SPW)":
        return CatBoostClassifier(
            iterations=500, learning_rate=0.05, depth=6,
            scale_pos_weight=spw, eval_metric="Logloss",
            random_seed=SEED, verbose=0, thread_count=N_THREADS,
        )
    if name == "XGBoost (SPW)":
        return XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", tree_method="hist", random_state=SEED, n_jobs=N_THREADS,
        )
    if name == "LightGBM (Default SPW)":
        return LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            random_state=SEED, n_jobs=N_THREADS, verbose=-1,
        )
    if name == "LightGBM (Optuna Tuned)":
        return LGBMClassifier(**best_lgbm_params)
    raise ValueError(name)


model_order = [
    ("Logistic Regression (Balanced)", "Linear Baseline"),
    ("Random Forest (Balanced)", "Bagging Baseline"),
    ("Balanced Bagging (Undersample)", "Imbalance Bagging"),
    ("CatBoost (SPW)", "GBDT"),
    ("XGBoost (SPW)", "GBDT"),
    ("LightGBM (Default SPW)", "GBDT"),
    ("LightGBM (Optuna Tuned)", "Tuned GBDT"),
    ("PyTorch MLP (Focal Loss)", "Deep Neural Net"),
]

ladder_rows = []
oof_store = {}
test_store = {}
fitted_ladder = {}

for m_name, family in model_order:
    t0 = time.perf_counter()
    oof_p = np.zeros(len(X_train))
    fold_pr, fold_f1 = [], []

    for ti, vi in skf.split(X_train, y_train):
        xtr, ytr = X_train.iloc[ti], y_train.iloc[ti]
        xva, yva = X_train.iloc[vi], y_train.iloc[vi]
        f_spw = float((ytr == 0).sum() / (ytr == 1).sum())
        est = build_ladder_model(m_name, f_spw)
        est.fit(xtr, ytr)
        p = est.predict_proba(xva)[:, 1]
        oof_p[vi] = p
        fold_pr.append(average_precision_score(yva, p))
        fold_f1.append(f1_score(yva, (p >= 0.5).astype(int)))

    t_fit = time.perf_counter()
    final_est = build_ladder_model(m_name, spw_train)
    final_est.fit(X_train, y_train)
    fit_sec = time.perf_counter() - t_fit

    te_p = final_est.predict_proba(X_test)[:, 1]
    te_m = calc_metrics(y_test.values, te_p)

    oof_store[m_name] = oof_p
    test_store[m_name] = te_p
    fitted_ladder[m_name] = final_est

    row = {
        "Model": m_name,
        "Family": family,
        "CV_PR_AUC_Mean": float(np.mean(fold_pr)),
        "CV_PR_AUC_Std": float(np.std(fold_pr)),
        "CV_F1_Mean": float(np.mean(fold_f1)),
        "Test_PR_AUC": te_m["PR_AUC"],
        "Test_ROC_AUC": te_m["ROC_AUC"],
        "Test_F1": te_m["F1"],
        "Test_Precision": te_m["Precision"],
        "Test_Recall": te_m["Recall"],
        "Test_MCC": te_m["MCC"],
        "Test_Brier": te_m["Brier"],
        "Fit_Time_Sec": round(fit_sec, 2),
    }
    ladder_rows.append(row)
    print(
        f"[{m_name:32s}] CV PR-AUC={row['CV_PR_AUC_Mean']:.4f}±{row['CV_PR_AUC_Std']:.4f} | "
        f"Test PR-AUC={row['Test_PR_AUC']:.4f} | Test F1={row['Test_F1']:.4f} | Test Recall={row['Test_Recall']:.4f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

# Soft Voting Ensemble (Optuna-LGBM + XGBoost + CatBoost)
ens_oof = 0.50 * oof_store["LightGBM (Optuna Tuned)"] + 0.25 * oof_store["XGBoost (SPW)"] + 0.25 * oof_store["CatBoost (SPW)"]
ens_test = 0.50 * test_store["LightGBM (Optuna Tuned)"] + 0.25 * test_store["XGBoost (SPW)"] + 0.25 * test_store["CatBoost (SPW)"]

# Compute fold-level CV std for ensemble
ens_fold_pr, ens_fold_f1 = [], []
for _, vi in skf.split(X_train, y_train):
    ens_fold_pr.append(average_precision_score(y_train.iloc[vi], ens_oof[vi]))
    ens_fold_f1.append(f1_score(y_train.iloc[vi], (ens_oof[vi] >= 0.5).astype(int)))

fit_map = {r["Model"]: r["Fit_Time_Sec"] for r in ladder_rows}
ens_te_m = calc_metrics(y_test.values, ens_test)
ens_row = {
    "Model": "GBDT Soft Ensemble (LGB+XGB+CAT)",
    "Family": "Ensemble",
    "CV_PR_AUC_Mean": float(np.mean(ens_fold_pr)),
    "CV_PR_AUC_Std": float(np.std(ens_fold_pr)),
    "CV_F1_Mean": float(np.mean(ens_fold_f1)),
    "Test_PR_AUC": ens_te_m["PR_AUC"],
    "Test_ROC_AUC": ens_te_m["ROC_AUC"],
    "Test_F1": ens_te_m["F1"],
    "Test_Precision": ens_te_m["Precision"],
    "Test_Recall": ens_te_m["Recall"],
    "Test_MCC": ens_te_m["MCC"],
    "Test_Brier": ens_te_m["Brier"],
    "Fit_Time_Sec": round(
        fit_map["LightGBM (Optuna Tuned)"] + fit_map["XGBoost (SPW)"] + fit_map["CatBoost (SPW)"], 2
    ),
}
ladder_rows.append(ens_row)
print(
    f"[{ens_row['Model']:32s}] CV PR-AUC={ens_row['CV_PR_AUC_Mean']:.4f}±{ens_row['CV_PR_AUC_Std']:.4f} | "
    f"Test PR-AUC={ens_row['Test_PR_AUC']:.4f} | Test F1={ens_row['Test_F1']:.4f} | Test Recall={ens_row['Test_Recall']:.4f}",
    flush=True,
)

display_order = [
    "Logistic Regression (Balanced)",
    "Random Forest (Balanced)",
    "Balanced Bagging (Undersample)",
    "PyTorch MLP (Focal Loss)",
    "CatBoost (SPW)",
    "XGBoost (SPW)",
    "LightGBM (Default SPW)",
    "LightGBM (Optuna Tuned)",
    "GBDT Soft Ensemble (LGB+XGB+CAT)",
]
ladder_df = pd.DataFrame(ladder_rows).set_index("Model").loc[display_order].reset_index()
ladder_df.to_csv(os.path.join(TAB_DIR, "full_model_ladder.csv"), index=False)

# Persist fitted models cleanly (store FocalMLP weights as pure numpy dict for portable loading)
mlp_est = fitted_ladder.pop("PyTorch MLP (Focal Loss)")
joblib.dump(
    {
        "models": fitted_ladder,
        "focal_mlp_state": {"state_dict": mlp_est.state_dict_, "scaler": mlp_est.scaler_, "in_dim": mlp_est.in_dim_},
        "best_lgbm_params": best_lgbm_params,
        "feature_cols": feature_cols,
    },
    os.path.join(MOD_DIR, "phase1_ladder_models.joblib"),
)

# ---------------------------------------------------------------------------
# 4. Probability Calibration Analysis on Optuna-Tuned LightGBM
# ---------------------------------------------------------------------------
print("\n=== PROBABILITY CALIBRATION ANALYSIS ===")
raw_lgb_probs = test_store["LightGBM (Optuna Tuned)"]

cal_sigmoid = CalibratedClassifierCV(LGBMClassifier(**best_lgbm_params), method="sigmoid", cv=5)
cal_sigmoid.fit(X_train, y_train)
sig_probs = cal_sigmoid.predict_proba(X_test)[:, 1]

cal_iso = CalibratedClassifierCV(LGBMClassifier(**best_lgbm_params), method="isotonic", cv=5)
cal_iso.fit(X_train, y_train)
iso_probs = cal_iso.predict_proba(X_test)[:, 1]

cal_summary = {
    "optuna_best_cv_pr_auc": round(float(study.best_value), 5),
    "optuna_best_params": study.best_params,
    "calibration": {
        "Raw_Optuna_LGBM": {
            "Brier": round(float(brier_score_loss(y_test, raw_lgb_probs)), 5),
            "ECE": round(compute_ece(y_test.values, raw_lgb_probs), 5),
            "PR_AUC": round(float(average_precision_score(y_test, raw_lgb_probs)), 5),
            "F1_at_0.5": round(float(f1_score(y_test, (raw_lgb_probs >= 0.5).astype(int))), 5),
        },
        "Platt_Sigmoid_Calibrated": {
            "Brier": round(float(brier_score_loss(y_test, sig_probs)), 5),
            "ECE": round(compute_ece(y_test.values, sig_probs), 5),
            "PR_AUC": round(float(average_precision_score(y_test, sig_probs)), 5),
            "F1_at_0.5": round(float(f1_score(y_test, (sig_probs >= 0.5).astype(int))), 5),
        },
        "Isotonic_Calibrated": {
            "Brier": round(float(brier_score_loss(y_test, iso_probs)), 5),
            "ECE": round(compute_ece(y_test.values, iso_probs), 5),
            "PR_AUC": round(float(average_precision_score(y_test, iso_probs)), 5),
            "F1_at_0.5": round(float(f1_score(y_test, (iso_probs >= 0.5).astype(int))), 5),
        },
    },
}
with open(os.path.join(TAB_DIR, "optuna_and_calibration_summary.json"), "w", encoding="utf-8") as f:
    json.dump(cal_summary, f, indent=2)
print(json.dumps(cal_summary["calibration"], indent=2))

# ---------------------------------------------------------------------------
# Figure 16: Full Model Progression Ladder (Linear -> RF -> Bagging -> Focal MLP -> GBDT -> Optuna -> Ensemble)
# ---------------------------------------------------------------------------
fam_colors = {
    "Linear Baseline": "#718096",
    "Bagging Baseline": "#4A5568",
    "Imbalance Bagging": "#805AD5",
    "Deep Neural Net": "#D9383A",
    "GBDT": "#2B6CB0",
    "Tuned GBDT": "#D97706",
    "Ensemble": "#2F855A",
}

fig, axes = plt.subplots(1, 3, figsize=(17.2, 6.0), sharey=True)
y_pos = np.arange(len(ladder_df))
colors = [fam_colors[f] for f in ladder_df["Family"]]

specs = [
    ("Test_PR_AUC", "Hold-out Test PR-AUC", 0.72),
    ("Test_F1", "Hold-out Test F1-Score", 0.62),
    ("Test_Recall", "Hold-out Test Recall (Phishing)", 0.72),
]

for ax, (col, title, xlo) in zip(axes, specs):
    vals = ladder_df[col].values
    bars = ax.barh(y_pos, vals, color=colors, alpha=0.90, edgecolor="white", height=0.66)
    best_i = int(np.argmax(vals))
    bars[best_i].set_edgecolor("#1A202C")
    bars[best_i].set_linewidth(2.0)

    ax.set_xlim(min(xlo, vals.min() - 0.05), min(1.03, vals.max() + 0.065))
    for i, v in enumerate(vals):
        fw = "bold" if i == best_i else "normal"
        ax.text(v + 0.005, i, f"{v:.4f}", va="center", fontsize=8.8, fontweight=fw)
    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.grid(axis="y", visible=False)

axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(ladder_df["Model"], fontsize=9.4)
axes[0].invert_yaxis()

from matplotlib.patches import Patch
legend_handles = [Patch(facecolor=c, label=lbl) for lbl, c in fam_colors.items()]
fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.05), ncol=4, frameon=True, fontsize=9.0)

fig.suptitle(
    "Complete Model Progression Ladder — Linear → Bagging → Focal Loss MLP → GBDTs → Optuna → Soft Ensemble (50 Features)",
    fontsize=13.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "16_full_model_ladder_comparison.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 17: Optuna Convergence History & Reliability Diagram (Probability Calibration)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4))

# Left: Optuna convergence
trial_nums = [t.number + 1 for t in study.trials]
trial_vals = [t.value for t in study.trials]
best_so_far = np.maximum.accumulate(trial_vals)

axes[0].scatter(trial_nums, trial_vals, color="#2B6CB0", alpha=0.65, s=36, label="Trial 3-Fold CV PR-AUC")
axes[0].plot(trial_nums, best_so_far, color="#D97706", lw=2.5, marker="o", markersize=4, label="Best So Far")
axes[0].axhline(
    ladder_df.loc[ladder_df["Model"] == "LightGBM (Default SPW)", "CV_PR_AUC_Mean"].iloc[0],
    color="#718096", linestyle="--", lw=1.4, label="Default LightGBM 5-Fold CV PR-AUC",
)
axes[0].set_xlabel("Optuna Trial #")
axes[0].set_ylabel("CV PR-AUC")
axes[0].set_title(f"Optuna TPE Hyperparameter Optimization (Best = {study.best_value:.5f})")
axes[0].legend(loc="lower right", frameon=True, fontsize=8.8)

# Right: Reliability Diagram (Calibration Curve)
axes[1].plot([0, 1], [0, 1], "k--", lw=1.3, label="Perfectly Calibrated")
for lbl, probs, col, mk in [
    (f"Raw Optuna LGBM (Brier={cal_summary['calibration']['Raw_Optuna_LGBM']['Brier']:.4f}, ECE={cal_summary['calibration']['Raw_Optuna_LGBM']['ECE']:.4f})", raw_lgb_probs, "#D9383A", "s"),
    (f"Platt Sigmoid (Brier={cal_summary['calibration']['Platt_Sigmoid_Calibrated']['Brier']:.4f}, ECE={cal_summary['calibration']['Platt_Sigmoid_Calibrated']['ECE']:.4f})", sig_probs, "#2B6CB0", "^"),
    (f"Isotonic (Brier={cal_summary['calibration']['Isotonic_Calibrated']['Brier']:.4f}, ECE={cal_summary['calibration']['Isotonic_Calibrated']['ECE']:.4f})", iso_probs, "#2F855A", "o"),
]:
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=10, strategy="quantile")
    axes[1].plot(mean_pred, frac_pos, marker=mk, lw=2.1, color=col, label=lbl)

axes[1].set_xlabel("Mean Predicted Phishing Probability")
axes[1].set_ylabel("Observed Fraction of Phishing Accounts")
axes[1].set_title("Reliability Diagram (Probability Calibration on Test Set)")
axes[1].legend(loc="lower right", frameon=True, fontsize=8.0)

fig.suptitle(
    "Hyperparameter Tuning & Risk-Score Calibration Analysis",
    fontsize=14, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "17_optuna_and_calibration.png"), bbox_inches="tight")
plt.close()

print("Saved Phase 1B figures (16, 17) and tables successfully!")
