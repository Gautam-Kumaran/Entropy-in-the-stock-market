import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

BASE_OUT = "./final_thesis_pack/04_Relaxation"
FILE_PATH = os.path.join(BASE_OUT, "Episode_Level_Data_W45_Z1.75.csv")

df = pd.read_csv(FILE_PATH, parse_dates=["entry_date"])

print("=" * 80)
print("EPISODE DATA LOADED")
print(f"Rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print("=" * 80)

# ------------------------------------------------------------
# 1) BASIC CHECKS
# ------------------------------------------------------------

print("\nBASIC INFO")
print(df.info())

print("\nMISSING VALUES")
print(df.isna().sum())

# ------------------------------------------------------------
# 2) DESCRIPTIVE CHECKS
# ------------------------------------------------------------

vars_to_check = [
    "min_depth_from_mean",
    "entry_return_abs",
    "cum_return_to_min_entropy",
    "joint_count_at_entry",
    "significant_event_at_entry",
    "index_entropy_at_entry",
    "index_low_entropy_at_entry",
    "relax_to_threshold",
    "relax_to_mean",
]

print("\n" + "=" * 80)
print("DESCRIPTIVE STATISTICS")
print("=" * 80)

for col in vars_to_check:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(df[col].describe())
        print(f"Unique values: {df[col].nunique(dropna=True)}")

# ------------------------------------------------------------
# 3) PER-STOCK CORRELATIONS
# ------------------------------------------------------------

stocks = sorted(df["ticker"].dropna().unique())
results = []

for stock in stocks:
    sub = df[df["ticker"] == stock].copy()
    if len(sub) < 5:
        continue

    results.append({
        "ticker": stock,
        "n": len(sub),
        "corr_min_depth_vs_relax_mean": sub["min_depth_from_mean"].corr(sub["relax_to_mean"]),
        "corr_price_depth_vs_relax_mean": sub["cum_return_to_min_entropy"].corr(sub["relax_to_mean"]),
        "corr_joint_vs_relax_mean": sub["joint_count_at_entry"].corr(sub["relax_to_mean"]),
        "corr_significant_vs_relax_mean": sub["significant_event_at_entry"].corr(sub["relax_to_mean"]),
        "corr_index_entropy_vs_relax_mean": sub["index_entropy_at_entry"].corr(sub["relax_to_mean"]),
        "corr_index_low_vs_relax_mean": sub["index_low_entropy_at_entry"].corr(sub["relax_to_mean"]),
    })

corr_by_stock = pd.DataFrame(results)
corr_by_stock.to_csv(os.path.join(BASE_OUT, "Appendix_Per_Stock_Correlations.csv"), index=False)

print("\nPER-STOCK CORRELATIONS")
print(corr_by_stock.to_string(index=False))

# ------------------------------------------------------------
# 4) OVERALL CORRELATION MATRIX
# ------------------------------------------------------------

corr_cols = [
    "min_depth_from_mean",
    "entry_return_abs",
    "cum_return_to_min_entropy",
    "joint_count_at_entry",
    "significant_event_at_entry",
    "index_entropy_at_entry",
    "index_low_entropy_at_entry",
    "relax_to_threshold",
    "relax_to_mean",
]

corr_cols = [c for c in corr_cols if c in df.columns]
overall_corr = df[corr_cols].corr(numeric_only=True)
overall_corr.to_csv(os.path.join(BASE_OUT, "Appendix_Overall_Correlation_Matrix.csv"))

print("\nOVERALL CORRELATION MATRIX")
print(overall_corr)

# ------------------------------------------------------------
# 5) CONDITIONING TEST
# ------------------------------------------------------------

if "index_low_entropy_at_entry" in df.columns:
    use = df.dropna(subset=["index_low_entropy_at_entry", "relax_to_mean"]).copy()

    group0 = use.loc[use["index_low_entropy_at_entry"] == 0, "relax_to_mean"].dropna()
    group1 = use.loc[use["index_low_entropy_at_entry"] == 1, "relax_to_mean"].dropna()

    print("\nCONDITIONING COMPARISON: RECOVERY BY NIFTY IT STATE")
    print("Mean recovery:")
    print(use.groupby("index_low_entropy_at_entry")["relax_to_mean"].mean())

    print("\nMedian recovery:")
    print(use.groupby("index_low_entropy_at_entry")["relax_to_mean"].median())

    print("\nCount:")
    print(use.groupby("index_low_entropy_at_entry")["relax_to_mean"].count())

    if len(group0) > 1 and len(group1) > 1:
        t_stat, p_val = ttest_ind(group0, group1, equal_var=False)
        print("\nT-TEST")
        print(f"T-statistic : {t_stat:.4f}")
        print(f"P-value     : {p_val:.6f}")

# ------------------------------------------------------------
# 6) OPTIONAL APPENDIX FIGURES
# ------------------------------------------------------------

if "min_depth_from_mean" in df.columns:
    plt.figure(figsize=(7, 5))
    plt.scatter(df["min_depth_from_mean"], df["relax_to_mean"], alpha=0.5)
    plt.xlabel("Minimum entropy depth during event")
    plt.ylabel("Recovery time to mean")
    plt.title("Appendix: Minimum depth vs recovery to mean")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_OUT, "Appendix_Scatter_MinDepth_vs_RecoveryMean.png"), dpi=200)
    plt.close()

if "cum_return_to_min_entropy" in df.columns:
    plt.figure(figsize=(7, 5))
    plt.scatter(df["cum_return_to_min_entropy"], df["relax_to_mean"], alpha=0.5)
    plt.xlabel("Cumulative return to minimum-entropy point")
    plt.ylabel("Recovery time to mean")
    plt.title("Appendix: Price depth vs recovery to mean")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_OUT, "Appendix_Scatter_PriceDepth_vs_RecoveryMean.png"), dpi=200)
    plt.close()

if "joint_count_at_entry" in df.columns:
    plt.figure(figsize=(7, 5))
    plt.scatter(df["joint_count_at_entry"], df["relax_to_mean"], alpha=0.5)
    plt.xlabel("Joint count at entry")
    plt.ylabel("Recovery time to mean")
    plt.title("Appendix: Joint count vs recovery to mean")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_OUT, "Appendix_Scatter_JointCount_vs_RecoveryMean.png"), dpi=200)
    plt.close()

print("\nSANITY CHECK COMPLETE")