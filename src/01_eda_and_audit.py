"""
01_eda_and_audit.py
Ethereum Phishing / Fraud Address Detection - Exploratory Data Analysis & Data Quality Audit.
Runs on Google Colab via `colab exec -s edc9cc -f src/01_eda_and_audit.py`.
Generates publication-ready (300 DPI) figures and clean dataset/audit artifacts.
"""

import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration & Styling
# ---------------------------------------------------------------------------
DATA_PATH = "/kaggle/input/ethereum-frauddetection-dataset/transaction_dataset.csv"
OUT_ROOT = "/content/eth_phishing_project"
FIG_DIR = os.path.join(OUT_ROOT, "figures")
TAB_DIR = os.path.join(OUT_ROOT, "tables")
DATA_OUT_DIR = os.path.join(OUT_ROOT, "data")

for d in [FIG_DIR, TAB_DIR, DATA_OUT_DIR]:
    os.makedirs(d, exist_ok=True)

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
    "legend.fontsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLOR_NORMAL = "#2B6CB0"   # Deep steel blue
COLOR_PHISH = "#D9383A"    # Crimson red
COLOR_ACCENT = "#2F855A"   # Emerald green
COLOR_NEUTRAL = "#718096"  # Slate gray

# ---------------------------------------------------------------------------
# 1. Load & Audit Raw Dataset
# ---------------------------------------------------------------------------
raw_df = pd.read_csv(DATA_PATH)
raw_df.columns = [c.strip() for c in raw_df.columns]

n_raw_rows, n_raw_cols = raw_df.shape
n_unique_addr = raw_df["Address"].nunique()
n_dup_addr_rows = int(raw_df.duplicated(subset=["Address"], keep=False).sum())
n_dup_addr_unique = int(raw_df.loc[raw_df.duplicated(subset=["Address"], keep=False), "Address"].nunique())
n_conflicting_labels = int(
    (raw_df.groupby("Address")["FLAG"].nunique() > 1).sum()
)

# Check ERC20 missingness mechanism BEFORE cleaning
erc20_null_flag = raw_df["Total ERC20 tnxs"].isna()
erc20_state = pd.Series("Positive (> 0)", index=raw_df.index)
erc20_state[raw_df["Total ERC20 tnxs"] == 0] = "Zero (== 0)"
erc20_state[erc20_null_flag] = "Missing (NaN)"
erc20_crosstab = pd.crosstab(erc20_state, raw_df["FLAG"])

# Check zero-variance columns (excluding NaN)
zero_var_cols = [
    c for c in raw_df.columns
    if c not in ["Unnamed: 0", "Index", "Address", "FLAG"]
    and raw_df[c].nunique(dropna=True) <= 1
]
text_cols = [
    c for c in raw_df.columns
    if c not in ["Address"] and raw_df[c].dtype == "object"
]
id_leak_cols = ["Unnamed: 0", "Index", "Address"]

# ---------------------------------------------------------------------------
# 2. Clean & Deduplicate Dataset (Leak-Free Preparation)
# ---------------------------------------------------------------------------
clean_df = raw_df.drop_duplicates(subset=["Address"], keep="first").copy()
drop_cols = id_leak_cols + zero_var_cols + text_cols
clean_df = clean_df.drop(columns=drop_cols)

# Harmonize ERC20 NaN -> 0.0 to eliminate scraping artifact leakage
erc20_num_cols = [c for c in clean_df.columns if clean_df[c].isna().any()]
clean_df[erc20_num_cols] = clean_df[erc20_num_cols].fillna(0.0)

# Save clean dataset for downstream modeling & SHAP
clean_csv_path = os.path.join(DATA_OUT_DIR, "ethereum_clean.csv")
clean_df.to_csv(clean_csv_path, index=False)

# Save audit metadata
n_clean_rows, n_clean_cols = clean_df.shape
n_features = n_clean_cols - 1
n_normal = int((clean_df["FLAG"] == 0).sum())
n_phish = int((clean_df["FLAG"] == 1).sum())
imbalance_ratio = n_normal / n_phish

audit_summary = {
    "raw_rows": n_raw_rows,
    "raw_cols": n_raw_cols,
    "unique_addresses": n_unique_addr,
    "duplicate_address_rows": n_dup_addr_rows,
    "duplicate_unique_addresses": n_dup_addr_unique,
    "conflicting_flag_addresses": n_conflicting_labels,
    "dropped_id_leakage_cols": id_leak_cols,
    "dropped_zero_variance_cols": zero_var_cols,
    "dropped_high_cardinality_text_cols": text_cols,
    "imputed_zero_erc20_cols_count": len(erc20_num_cols),
    "clean_rows": n_clean_rows,
    "clean_features": n_features,
    "normal_count": n_normal,
    "phishing_count": n_phish,
    "phishing_ratio_pct": round(100.0 * n_phish / n_clean_rows, 2),
    "imbalance_ratio_neg_to_pos": round(imbalance_ratio, 4),
    "erc20_missingness_crosstab": {
        str(idx): {str(col): int(erc20_crosstab.loc[idx, col]) for col in erc20_crosstab.columns}
        for idx in erc20_crosstab.index
    },
}

with open(os.path.join(TAB_DIR, "dataset_audit.json"), "w", encoding="utf-8") as f:
    json.dump(audit_summary, f, indent=2)

# Save descriptive statistics table comparing Normal vs Phishing (median & IQR)
feature_cols = [c for c in clean_df.columns if c != "FLAG"]
stats_rows = []
for col in feature_cols:
    s0 = clean_df.loc[clean_df["FLAG"] == 0, col]
    s1 = clean_df.loc[clean_df["FLAG"] == 1, col]
    corr = clean_df[col].corr(clean_df["FLAG"], method="spearman")
    stats_rows.append({
        "Feature": col,
        "Normal_Median": s0.median(),
        "Normal_Mean": s0.mean(),
        "Phishing_Median": s1.median(),
        "Phishing_Mean": s1.mean(),
        "Spearman_Corr_with_FLAG": corr,
        "Abs_Spearman_Corr": abs(corr),
    })
stats_df = pd.DataFrame(stats_rows).sort_values("Abs_Spearman_Corr", ascending=False)
stats_df.to_csv(os.path.join(TAB_DIR, "feature_summary_stats.csv"), index=False)

print("=== DATASET AUDIT SUMMARY ===")
print(json.dumps(audit_summary, indent=2))

# ---------------------------------------------------------------------------
# Figure 01: Class Imbalance Distribution (Bar + Donut)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1.0]})

counts = [n_normal, n_phish]
labels = ["Legitimate\n(FLAG = 0)", "Phishing / Fraud\n(FLAG = 1)"]
colors = [COLOR_NORMAL, COLOR_PHISH]

bars = axes[0].bar(labels, counts, color=colors, width=0.52, edgecolor="white", linewidth=1.5)
for bar, cnt in zip(bars, counts):
    pct = 100.0 * cnt / n_clean_rows
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        cnt + 180,
        f"{cnt:,}\n({pct:.2f}%)",
        ha="center", va="bottom", fontsize=11, fontweight="bold", color="#1A202C",
    )
axes[0].set_ylim(0, max(counts) * 1.18)
axes[0].set_ylabel("Number of Unique Ethereum Addresses")
axes[0].set_title("Class Distribution (Deduplicated Dataset)")
axes[0].grid(axis="x", visible=False)

wedges, texts, autotexts = axes[1].pie(
    counts,
    labels=["Legitimate (0)", "Phishing / Fraud (1)"],
    autopct="%1.1f%%",
    startangle=140,
    colors=colors,
    pctdistance=0.76,
    wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 10.5, "fontweight": "bold"},
)
for at in autotexts:
    at.set_color("white")
    at.set_fontsize(11)
axes[1].text(
    0, 0,
    f"N = {n_clean_rows:,}\nRatio\n{imbalance_ratio:.2f} : 1",
    ha="center", va="center", fontsize=11, fontweight="bold", color="#2D3748",
)
axes[1].set_title("Class Imbalance Proportion")

fig.suptitle(
    "Ethereum Fraud Detection Dataset — Target Class Imbalance Overview",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_class_distribution.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 02: Data Quality & Leakage Audit (ERC-20 Missingness Mechanism)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Left: Missingness across raw columns (top missing cols)
null_counts = raw_df.isna().sum()
null_counts = null_counts[null_counts > 0].sort_values(ascending=True)
top_nulls = null_counts.tail(12)
bar_colors = [COLOR_NEUTRAL if "token type" in c else COLOR_PHISH for c in top_nulls.index]
axes[0].barh(top_nulls.index, top_nulls.values, color=bar_colors, alpha=0.88, edgecolor="white")
for i, v in enumerate(top_nulls.values):
    axes[0].text(v + 40, i, f"{v:,} ({100*v/n_raw_rows:.1f}%)", va="center", fontsize=9)
axes[0].set_xlim(0, top_nulls.max() * 1.28)
axes[0].set_xlabel("Missing Values Count (Raw Dataset)")
axes[0].set_title("Top Columns with Missing Values (Raw CSV)")
axes[0].grid(axis="y", visible=False)

# Right: ERC-20 State vs FLAG (The critical leakage audit!)
order = ["Zero (== 0)", "Missing (NaN)", "Positive (> 0)"]
ct_plot = erc20_crosstab.reindex(order)
x = np.arange(len(order))
w = 0.36
b0 = axes[1].bar(x - w / 2, ct_plot[0], width=w, label="Legitimate (FLAG = 0)", color=COLOR_NORMAL, edgecolor="white")
b1 = axes[1].bar(x + w / 2, ct_plot[1], width=w, label="Phishing / Fraud (FLAG = 1)", color=COLOR_PHISH, edgecolor="white")

for bars_grp in [b0, b1]:
    for bar in bars_grp:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 90,
            f"{int(h):,}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
        )

axes[1].set_xticks(x)
axes[1].set_xticklabels(order, fontsize=10)
axes[1].set_ylim(0, ct_plot.values.max() * 1.36)
axes[1].set_ylabel("Number of Accounts")
axes[1].set_title("Critical Audit: Total ERC-20 Tnxs Encoding by Class")
axes[1].legend(loc="upper right", frameon=True)
axes[1].grid(axis="x", visible=False)
axes[1].annotate(
    "100% of NaN rows are Fraud (829/829),\n100% of Zero rows are Normal (4,399/4,399).\nHarmonizing NaN → 0 prevents scraper leakage!",
    xy=(1 + w / 2, 1080),
    xytext=(0.45, 4550),
    fontsize=8.6,
    bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF5F5", edgecolor=COLOR_PHISH, lw=1.2),
    arrowprops=dict(arrowstyle="->", color=COLOR_PHISH, lw=1.4),
)

fig.suptitle(
    "Data Quality & Leakage Prevention Audit (Before Preprocessing)",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "02_data_quality_missingness_audit.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 03: Key Behavioral Feature Distributions (Log-Scaled)
# ---------------------------------------------------------------------------
key_features = [
    ("Time Diff between first and last (Mins)", "First–Last Tx Time Diff (Mins)"),
    ("Avg min between received tnx", "Avg Min Between Received Tnx"),
    ("Avg min between sent tnx", "Avg Min Between Sent Tnx"),
    ("Received Tnx", "Received Transactions Count"),
    ("Unique Received From Addresses", "Unique Received From Addresses"),
    ("total ether received", "Total Ether Received (ETH)"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))
axes = axes.flatten()

plot_df = clean_df.copy()
plot_df["Class"] = plot_df["FLAG"].map({0: "Legitimate (0)", 1: "Phishing (1)"})

for ax, (col, nice_title) in zip(axes, key_features):
    vals = np.log1p(np.clip(plot_df[col].values, a_min=0, a_max=None))
    tmp = pd.DataFrame({"log1p_val": vals, "Class": plot_df["Class"]})
    sns.violinplot(
        data=tmp, x="Class", y="log1p_val", hue="Class",
        palette={"Legitimate (0)": COLOR_NORMAL, "Phishing (1)": COLOR_PHISH},
        inner="quartile", cut=0, alpha=0.82, legend=False, ax=ax,
    )
    med0 = clean_df.loc[clean_df["FLAG"] == 0, col].median()
    med1 = clean_df.loc[clean_df["FLAG"] == 1, col].median()
    ax.set_title(nice_title, fontsize=11.5)
    ax.set_xlabel("")
    ax.set_ylabel("log1p(Value)")
    ax.text(
        0.5, 0.96,
        f"Median | Legit: {med0:,.1f}  vs.  Phish: {med1:,.1f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E0", alpha=0.92),
    )

fig.suptitle(
    "Behavioral Feature Distributions: Legitimate vs. Phishing Ethereum Accounts (log1p Scale)",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "03_key_feature_distributions.png"), bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------------------
# Figure 04: Spearman Correlation with Target & Feature Correlation Heatmap
# ---------------------------------------------------------------------------
top15 = stats_df.head(15).copy()
top15_cols = top15["Feature"].tolist()

fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

# Left: Ranked Spearman correlation with FLAG
top15_plot = top15.sort_values("Spearman_Corr_with_FLAG")
bar_cols = [COLOR_PHISH if v > 0 else COLOR_NORMAL for v in top15_plot["Spearman_Corr_with_FLAG"]]
axes[0].barh(top15_plot["Feature"], top15_plot["Spearman_Corr_with_FLAG"], color=bar_cols, alpha=0.88)
axes[0].axvline(0, color="#2D3748", lw=1.0)
for i, v in enumerate(top15_plot["Spearman_Corr_with_FLAG"]):
    offset = 0.012 if v >= 0 else -0.012
    ha = "left" if v >= 0 else "right"
    axes[0].text(v + offset, i, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
axes[0].set_xlim(top15_plot["Spearman_Corr_with_FLAG"].min() - 0.12, top15_plot["Spearman_Corr_with_FLAG"].max() + 0.12)
axes[0].set_xlabel("Spearman Rank Correlation with FLAG (Phishing)")
axes[0].set_title("Top 15 Features Correlated with Phishing")
axes[0].grid(axis="y", visible=False)

# Right: Pairwise Spearman correlation matrix of top 12 features + FLAG
hm_cols = top15_cols[:12] + ["FLAG"]
corr_mat = clean_df[hm_cols].corr(method="spearman")
short_names = [c[:26] + "…" if len(c) > 27 else c for c in hm_cols]
corr_mat.index = short_names
corr_mat.columns = short_names

mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
sns.heatmap(
    corr_mat, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
    annot=True, fmt=".2f", annot_kws={"size": 7.5},
    linewidths=0.5, cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
    ax=axes[1],
)
axes[1].set_title("Spearman Correlation Matrix (Top 12 Features + FLAG)")
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=40, ha="right", fontsize=8.5)
axes[1].tick_params(axis="y", rotation=0, labelsize=8.5)

fig.suptitle(
    "Feature–Target & Inter-Feature Correlation Analysis (Spearman Rank)",
    fontsize=14.5, fontweight="bold", y=1.01,
)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "04_correlation_heatmap.png"), bbox_inches="tight")
plt.close()

print("Saved EDA figures successfully:")
for f in sorted(os.listdir(FIG_DIR)):
    print("  -", os.path.join(FIG_DIR, f))
