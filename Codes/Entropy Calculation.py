import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from functools import reduce

# ============================================================
# 0) CONFIGURATION & PATHS
# ============================================================

DATA_DIR = "./Datasets/IT_25Y/"
COMMON_START = "2006-08-28"
COMMON_END = None

# Stock universe for coordination analysis only
stock_files_clean = {
    "INFY":      os.path.join(DATA_DIR, "INFY_clean.csv"),
    "WIPRO":     os.path.join(DATA_DIR, "WIPRO_clean.csv"),
    "HCLTECH":   os.path.join(DATA_DIR, "HCLTECH_clean.csv"),
    "TCS":       os.path.join(DATA_DIR, "TCS_clean.csv"),
    "TECHM":     os.path.join(DATA_DIR, "TECHM_clean.csv"),
    "MPHASIS":   os.path.join(DATA_DIR, "MPHASIS_clean.csv"),
    "COFORGE":   os.path.join(DATA_DIR, "COFORGE_clean.csv"),
    "ZENSAR":    os.path.join(DATA_DIR, "ZENSAR_clean.csv"),
    "CYIENT":    os.path.join(DATA_DIR, "CYIENT_clean.csv"),
    "SONATA":    os.path.join(DATA_DIR, "SONATA_clean.csv"),
    "BIRLASOFT": os.path.join(DATA_DIR, "BIRLASOFT_clean.csv"),
    "OFSS":      os.path.join(DATA_DIR, "OFSS_clean.csv"),
    "TATAELXSI": os.path.join(DATA_DIR, "TATAELXSI_clean.csv"),
    "RAMCOSYS":  os.path.join(DATA_DIR, "RAMCOSYS_clean.csv"),
}

# Sector index entropy gets computed, but is excluded from coordination counts
INDEX_FILE_CLEAN = os.path.join(DATA_DIR, "NIFTY_IT_clean.csv")
INDEX_LABEL = "NIFTY_IT"

Z_LIST = [1.0, 1.25, 1.5, 1.75, 2.0]
W_LIST = [20, 30, 45, 60]
ALPHA = 0.01
BASE_W = 45
BASE_Z = 1.75

BASE_OUT = "./final_thesis_pack"
for s in ["01_Coordination_Plots", "02_Sensitivity_Results", "03_Raw_Entropy"]:
    os.makedirs(os.path.join(BASE_OUT, s), exist_ok=True)

tickers = list(stock_files_clean.keys())
clean_paths = list(stock_files_clean.values())


# ============================================================
# 1) POISSON-BINOMIAL
# ============================================================

def poisson_binomial_pmf(q_arr):
    q_arr = np.asarray(q_arr, dtype=float)
    pmf = np.array([1.0])
    for q in q_arr:
        pmf = np.convolve(pmf, [1 - q, q])
    return pmf

def poisson_binomial_cdf(q_arr):
    return np.cumsum(poisson_binomial_pmf(q_arr))


# ============================================================
# 2) DATA LOADING / TIME ALIGNMENT
# ============================================================

def load_aligned_clean_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing clean file: {path}")

    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").copy()

    if COMMON_START is not None:
        df = df[df["Date"] >= pd.Timestamp(COMMON_START)].copy()

    if COMMON_END is not None:
        df = df[df["Date"] <= pd.Timestamp(COMMON_END)].copy()

    df = df.dropna(subset=["Date", "Symbol"]).copy()
    df.reset_index(drop=True, inplace=True)

    if df.empty:
        raise ValueError(f"No usable rows remain after date alignment for {path}")

    return df


# ============================================================
# 3) CORE ANALYSIS ENGINE
# ============================================================

def compute_entropy_vectorized(path, window):
    df = load_aligned_clean_csv(path)

    p = df["Symbol"].rolling(window=window, min_periods=window).mean()

    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    df["Entropy"] = ent
    df_out = df.dropna(subset=["Entropy"]).copy()

    filename = f"{os.path.basename(path).replace('.csv', '')}_W{window}.csv"
    out_path = os.path.join(BASE_OUT, "03_Raw_Entropy", filename)
    df_out.to_csv(out_path, index=False)
    return out_path


def get_sector_results(entropy_paths, labels, z_sigma, alpha):
    dfs = []
    q_values = []
    empirical_pct_list = []
    stock_thresholds = {}
    per_stock_rows = []

    for path, label in zip(entropy_paths, labels):
        df = pd.read_csv(path, parse_dates=["Date"])

        mu = df["Entropy"].mean()
        sigma = df["Entropy"].std()
        thr = mu - (z_sigma * sigma)
        stock_thresholds[label] = thr

        col_flag = f"Drop_{label}"
        df[col_flag] = (df["Entropy"] < thr).astype(int)

        q_i = df[col_flag].mean()
        empirical_pct = round(q_i * 100, 2)

        q_values.append(q_i)
        empirical_pct_list.append(empirical_pct)

        per_stock_rows.append({
            "Ticker": label,
            "Mean_Entropy": round(mu, 6),
            "Std_Entropy": round(sigma, 6),
            "Threshold": round(thr, 6),
            "q_i": round(q_i, 6),
            "Empirical_Pct": empirical_pct,
        })

        dfs.append(
            df[["Date", col_flag, "Entropy"]].rename(
                columns={"Entropy": f"H_{label}"}
            )
        )

    q_arr = np.array(q_values, dtype=float)
    N = len(q_arr)
    cdf = poisson_binomial_cdf(q_arr)

    k_stat = N
    for k in range(1, N + 1):
        if (1.0 - cdf[k - 1]) <= alpha:
            k_stat = k
            break

    merged = reduce(lambda L, R: pd.merge(L, R, on="Date", how="inner"), dfs)
    merged["Total_Drops"] = merged[[f"Drop_{l}" for l in labels]].sum(axis=1)

    joint_dates = merged.loc[merged["Total_Drops"] >= k_stat, "Date"].tolist()
    per_stock_df = pd.DataFrame(per_stock_rows).sort_values("Ticker").reset_index(drop=True)

    summary_metrics = {
        "Avg_q": round(q_arr.mean(), 4),
        "Min_q": round(q_arr.min(), 4),
        "Max_q": round(q_arr.max(), 4),
        "Avg_Empirical_Pct": round(np.mean(empirical_pct_list), 2),
        "Min_Empirical_Pct": round(np.min(empirical_pct_list), 2),
        "Max_Empirical_Pct": round(np.max(empirical_pct_list), 2),
    }

    return merged, joint_dates, k_stat, q_arr, stock_thresholds, per_stock_df, summary_metrics


# ============================================================
# 4) PLOTTING
# ============================================================

def plot_coordination(merged, labels, joint_dates, thresholds, k_val, window, z_val):
    year = 2022
    yr_data = merged[merged["Date"].dt.year == year].copy()

    if yr_data.empty:
        print(f"  [INFO] No data available for year {year}; skipping coordination plot.")
        return

    n = len(labels)
    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 2.8), sharex=True)
    axes = np.array(axes).flatten()

    yr_joint = [d for d in joint_dates if d.year == year]

    for i, lab in enumerate(labels):
        ax = axes[i]
        h_col = f"H_{lab}"

        ax.plot(yr_data["Date"], yr_data[h_col], color="navy", lw=1.2)
        ax.axhline(
            thresholds[lab],
            color="orange",
            ls="--",
            alpha=0.8,
            label=r"$\theta_i = \mu_i - Z\sigma_i$"
        )

        for d in yr_joint:
            ax.axvline(d, color="red", alpha=0.3, lw=1)

        ax.set_title(f"{lab}  (thr: {thresholds[lab]:.3f})", fontsize=10)
        local_min = yr_data[h_col].min()
        ax.set_ylim(min(0.5, local_min * 0.95), 1.05)
        ax.grid(alpha=0.2)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle(
        rf"Sectoral Coordination {year}  (W={window}, Z={z_val} | $S(t)\geq{k_val}$)",
        fontsize=16
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(
        f"{BASE_OUT}/01_Coordination_Plots/Coordination_W{window}_Z{z_val}.png",
        dpi=200
    )
    plt.close()


def plot_empirical_vs_poissonbinom(merged, q_arr, k_val, labels, window, z_val):
    N = len(labels)
    k_range = np.arange(0, N + 1)

    emp_counts = merged["Total_Drops"].value_counts(normalize=True).sort_index()
    emp_pmf = emp_counts.reindex(k_range, fill_value=0).values
    theo_pmf = poisson_binomial_pmf(q_arr)
    avg_q = q_arr.mean()

    plt.figure(figsize=(11, 6))
    bar_width = 0.35

    plt.bar(
        k_range - bar_width / 2,
        theo_pmf,
        width=bar_width,
        color="gray",
        alpha=0.6,
        label=f"Poisson-Binomial Null Model  (avg q={avg_q:.4f})"
    )
    plt.bar(
        k_range + bar_width / 2,
        emp_pmf,
        width=bar_width,
        color="tab:red",
        alpha=0.9,
        label="Empirical Sector Data: $S(t)$"
    )

    plt.axvline(
        k_val - 0.5,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label=rf"Significance Threshold ($K={k_val}$)"
    )

    plt.yscale("log")
    plt.title(
        f"Deviation from Independence Baseline — Poisson-Binomial  (W={window}, Z={z_val})",
        fontsize=13
    )
    plt.xlabel("Simultaneous Low-Entropy Stocks  $S(t)$", fontsize=12)
    plt.ylabel("Probability  (log scale)", fontsize=12)
    plt.xticks(k_range)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        f"{BASE_OUT}/01_Coordination_Plots/Distribution_W{window}_Z{z_val}.png",
        dpi=300
    )
    plt.close()


def plot_events_heatmap(df_results):
    pivot_df = df_results.pivot(index="Z_Threshold", columns="Window", values="Total_Events")
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(pivot_df, cmap="GnBu")
    fig.colorbar(cax, label=r"Total Joint-Drop Events ($S \geq K$)")

    ax.set_xticks(np.arange(len(pivot_df.columns)))
    ax.set_yticks(np.arange(len(pivot_df.index)))
    ax.set_xticklabels(pivot_df.columns)
    ax.set_yticklabels(pivot_df.index)
    ax.xaxis.set_ticks_position("bottom")

    for i in range(len(pivot_df.index)):
        for j in range(len(pivot_df.columns)):
            val = int(pivot_df.iloc[i, j])
            color = "white" if val > pivot_df.values.max() / 1.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12)

    plt.title("Parameter Sensitivity: Total Coordination Events", pad=20, fontsize=14)
    plt.xlabel("Rolling Window ($W$)", fontsize=12)
    plt.ylabel("Z-Score Threshold ($Z$)", fontsize=12)
    plt.tight_layout()
    plt.savefig(
        f"{BASE_OUT}/02_Sensitivity_Results/Sensitivity_Heatmap_Events.png",
        dpi=300
    )
    plt.close()


def plot_k_heatmap(df_results):
    pivot_df = df_results.pivot(index="Z_Threshold", columns="Window", values="Significant_K")
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.matshow(pivot_df, cmap="GnBu", vmin=1, vmax=len(tickers))
    fig.colorbar(cax, label=r"Significance Threshold ($K$)")

    ax.set_xticks(np.arange(len(pivot_df.columns)))
    ax.set_yticks(np.arange(len(pivot_df.index)))
    ax.set_xticklabels(pivot_df.columns)
    ax.set_yticklabels(pivot_df.index)
    ax.xaxis.set_ticks_position("bottom")

    for i in range(len(pivot_df.index)):
        for j in range(len(pivot_df.columns)):
            val = int(pivot_df.iloc[i, j])
            color = "white" if val > (len(tickers) * 0.6) else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12)

    plt.title("Parameter Sensitivity: Significance Threshold ($K$)", pad=20, fontsize=14)
    plt.xlabel("Rolling Window ($W$)", fontsize=12)
    plt.ylabel("Z-Score Threshold ($Z$)", fontsize=12)
    plt.tight_layout()
    plt.savefig(
        f"{BASE_OUT}/02_Sensitivity_Results/Sensitivity_Heatmap_K.png",
        dpi=300
    )
    plt.close()


# ============================================================
# 5) SWEEP
# ============================================================

def main():
    print("Running entropy coordination analysis on aligned long-horizon IT dataset.")
    print(f"Common analysis start date: {COMMON_START}")
    print(f"Number of stocks: {len(tickers)}")
    print(f"Stocks: {', '.join(tickers)}")
    print(f"Sector index entropy will also be computed for: {INDEX_LABEL}")

    sweep_data = []
    baseline_per_stock_saved = False

    for W in W_LIST:
        print(f"\n[ANALYSIS] Window W={W}...")

        # Compute stock entropies for coordination analysis
        entropy_paths = [compute_entropy_vectorized(p, W) for p in clean_paths]

        # Compute NIFTY IT entropy too, but do not include it in stock coordination counts
        if os.path.exists(INDEX_FILE_CLEAN):
            compute_entropy_vectorized(INDEX_FILE_CLEAN, W)
        else:
            print(f"  [WARN] Missing clean index file: {INDEX_FILE_CLEAN}")

        for Z in Z_LIST:
            print(f"  > Z={Z}...")
            merged, joint_dates, k_val, q_arr, thresholds, per_stock_df, summary_metrics = get_sector_results(
                entropy_paths, tickers, Z, ALPHA
            )

            if W == BASE_W and Z == BASE_Z:
                print("    -> Generating baseline plots...")
                plot_coordination(merged, tickers, joint_dates, thresholds, k_val, W, Z)
                plot_empirical_vs_poissonbinom(merged, q_arr, k_val, tickers, W, Z)

                if not baseline_per_stock_saved:
                    per_stock_df.to_csv(
                        f"{BASE_OUT}/02_Sensitivity_Results/baseline_per_stock_metrics_W{W}_Z{Z}.csv",
                        index=False
                    )
                    baseline_per_stock_saved = True

            sweep_data.append({
                "Window": W,
                "Z_Threshold": Z,
                "Avg_q": summary_metrics["Avg_q"],
                "Min_q": summary_metrics["Min_q"],
                "Max_q": summary_metrics["Max_q"],
                "Avg_Empirical_Pct": summary_metrics["Avg_Empirical_Pct"],
                "Min_Empirical_Pct": summary_metrics["Min_Empirical_Pct"],
                "Max_Empirical_Pct": summary_metrics["Max_Empirical_Pct"],
                "Significant_K": k_val,
                "Total_Events": len(joint_dates),
            })

    df_results = pd.DataFrame(sweep_data)
    df_results.to_csv(
        f"{BASE_OUT}/02_Sensitivity_Results/z_sensitivity_summary.csv",
        index=False
    )

    print("\n[ANALYSIS] Generating heatmaps...")
    plot_events_heatmap(df_results)
    plot_k_heatmap(df_results)

    print("\n" + "=" * 80)
    print("COMPLETE")
    print(df_results.to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    main()