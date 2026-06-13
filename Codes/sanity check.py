import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

FILE_PATH = "./final_thesis_pack/04_Relaxation/Episode_Level_Data_W45_Z1.75.csv"

df = pd.read_csv(FILE_PATH, parse_dates=["entry_date"])

print("=" * 80)
print("EPISODE DATA LOADED")
print(f"Rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print("=" * 80)

# Keep a copy of full dataset
df_full = df.copy()

# Use only rows where NIFTY IT context exists for any index-conditioning analysis
df = df.dropna(subset=[
    "index_entropy_at_entry",
    "index_z_at_entry",
    "index_low_entropy_at_entry"
]).copy()

print(f"\nRows in full dataset: {len(df_full)}")
print(f"Rows with NIFTY IT context available: {len(df)}")

print("\nBASIC INFO")
print(df.info())

print("\nMISSING VALUES")
print(df.isna().sum())

vars_to_check = [
    "depth_from_mean",
    "depth_from_threshold",
    "z_entry",
    "joint_count_at_entry",
    "joint_fraction_at_entry",
    "significant_event_at_entry",
    "index_entropy_at_entry",
    "index_z_at_entry",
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

stocks = sorted(df["ticker"].dropna().unique())
results = []

for stock in stocks:
    sub = df[df["ticker"] == stock].copy()

    if len(sub) < 5:
        continue

    results.append({
        "ticker": stock,
        "n": len(sub),
        "corr_joint_vs_relax_mean": sub["joint_count_at_entry"].corr(sub["relax_to_mean"]),
        "corr_significant_vs_relax_mean": sub["significant_event_at_entry"].corr(sub["relax_to_mean"]),
        "corr_index_entropy_vs_relax_mean": sub["index_entropy_at_entry"].corr(sub["relax_to_mean"]) if "index_entropy_at_entry" in sub else np.nan,
        "corr_index_z_vs_relax_mean": sub["index_z_at_entry"].corr(sub["relax_to_mean"]) if "index_z_at_entry" in sub else np.nan,
        "corr_index_low_vs_relax_mean": sub["index_low_entropy_at_entry"].corr(sub["relax_to_mean"]) if "index_low_entropy_at_entry" in sub else np.nan,
    })

corr_by_stock = pd.DataFrame(results)

print("\n" + "=" * 80)
print("PER-STOCK CORRELATIONS")
print("=" * 80)
print(corr_by_stock.to_string(index=False))

corr_by_stock.to_csv("./final_thesis_pack/04_Relaxation/Phase1_Per_Stock_Correlations.csv", index=False)

corr_cols = [
    "depth_from_mean",
    "depth_from_threshold",
    "z_entry",
    "joint_count_at_entry",
    "joint_fraction_at_entry",
    "significant_event_at_entry",
    "index_entropy_at_entry",
    "index_z_at_entry",
    "index_low_entropy_at_entry",
    "relax_to_threshold",
    "relax_to_mean",
]

corr_cols = [c for c in corr_cols if c in df.columns]
overall_corr = df[corr_cols].corr(numeric_only=True)

print("\n" + "=" * 80)
print("OVERALL CORRELATION MATRIX")
print("=" * 80)
print(overall_corr)

overall_corr.to_csv("./final_thesis_pack/04_Relaxation/Phase1_Overall_Correlation_Matrix.csv")

for col in ["joint_count_at_entry", "significant_event_at_entry", "index_low_entropy_at_entry"]:
    if col in df.columns:
        print("\n" + "=" * 80)
        print(f"VALUE COUNTS: {col}")
        print("=" * 80)
        print(df[col].value_counts(dropna=False).sort_index())

# Scatter 1
plt.figure(figsize=(7, 5))
plt.scatter(df["joint_count_at_entry"], df["relax_to_mean"], alpha=0.5)
plt.xlabel("Joint Count at Entry")
plt.ylabel("Recovery Time to Mean")
plt.title("Joint Count at Entry vs Recovery to Mean")
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("./final_thesis_pack/04_Relaxation/Phase1_Scatter_JointCount_vs_RecoveryMean.png", dpi=200)
plt.show()

# Scatter 2
if "index_z_at_entry" in df.columns:
    plt.figure(figsize=(7, 5))
    plt.scatter(df["index_z_at_entry"], df["relax_to_mean"], alpha=0.5)
    plt.xlabel("NIFTY IT Z at Entry")
    plt.ylabel("Recovery Time to Mean")
    plt.title("NIFTY IT Z at Entry vs Recovery to Mean")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig("./final_thesis_pack/04_Relaxation/Phase1_Scatter_IndexZ_vs_RecoveryMean.png", dpi=200)
    plt.show()

# Box plot: conditioning on sector state
if "index_low_entropy_at_entry" in df.columns:
    plt.figure(figsize=(7, 5))
    df.boxplot(column="relax_to_mean", by="index_low_entropy_at_entry")
    plt.xlabel("NIFTY IT Low Entropy at Entry (0 = No, 1 = Yes)")
    plt.ylabel("Recovery Time to Mean")
    plt.title("Recovery conditioned on NIFTY IT state")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig("./final_thesis_pack/04_Relaxation/Phase1_Boxplot_Recovery_by_IndexState.png", dpi=200)
    plt.show()

# Group comparison output
if "index_low_entropy_at_entry" in df.columns:
    print("\n" + "=" * 80)
    print("CONDITIONING COMPARISON: RECOVERY BY NIFTY IT STATE")
    print("=" * 80)
    grouped = df.groupby("index_low_entropy_at_entry")["relax_to_mean"]
    print("\nMean recovery:")
    print(grouped.mean())
    print("\nMedian recovery:")
    print(grouped.median())
    print("\nCount:")
    print(grouped.count())

# Two-sample significance test
if "index_low_entropy_at_entry" in df.columns:
    group0 = df.loc[df["index_low_entropy_at_entry"] == 0, "relax_to_mean"].dropna()
    group1 = df.loc[df["index_low_entropy_at_entry"] == 1, "relax_to_mean"].dropna()

    print("\n" + "=" * 80)
    print("T-TEST: RECOVERY BY NIFTY IT STATE")
    print("=" * 80)

    if len(group0) > 1 and len(group1) > 1:
        t_stat, p_val = ttest_ind(group0, group1, equal_var=False)
        print(f"T-statistic : {t_stat:.4f}")
        print(f"P-value     : {p_val:.6f}")
    else:
        print("Not enough data in one or both groups for t-test.")

# Variance comparison
if "index_low_entropy_at_entry" in df.columns:
    group0 = df.loc[df["index_low_entropy_at_entry"] == 0, "relax_to_mean"].dropna()
    group1 = df.loc[df["index_low_entropy_at_entry"] == 1, "relax_to_mean"].dropna()

    print("\n" + "=" * 80)
    print("VARIANCE COMPARISON: RECOVERY BY NIFTY IT STATE")
    print("=" * 80)

    if len(group0) > 1 and len(group1) > 1:
        print(f"Variance when NIFTY IT normal      : {group0.var():.4f}")
        print(f"Variance when NIFTY IT low entropy : {group1.var():.4f}")
        print(f"Std dev when NIFTY IT normal       : {group0.std():.4f}")
        print(f"Std dev when NIFTY IT low entropy  : {group1.std():.4f}")
    else:
        print("Not enough data in one or both groups for variance comparison.")

print("\n" + "=" * 80)
print("SANITY CHECK COMPLETE")
print("=" * 80)