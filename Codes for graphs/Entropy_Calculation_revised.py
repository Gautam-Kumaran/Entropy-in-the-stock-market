import os
import math
from functools import reduce

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom

# ============================================================
# 0) CONFIGURATION & PATHS
# ============================================================

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.titleweight": "normal",
    "axes.labelsize": 12,
    "axes.labelweight": "normal",
    "axes.linewidth": 1.2,
    "axes.edgecolor": "#222222",
    "axes.facecolor": "#ffffff",
    "figure.facecolor": "#ffffff",
    "legend.fontsize": 11,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.7,
    "lines.linewidth": 2.0,
    "figure.dpi": 150,
})

COLOR_MAIN      = "#1f4e79"
COLOR_SECOND    = "#ff7f0e"
COLOR_HIGHLIGHT = "#d62728"
COLOR_NULL      = "#7f7f7f"


def _style_axes(ax):
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
        spine.set_edgecolor("#222222")
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)


DATA_DIR = "./Datasets/IT_25Y/"
COMMON_START = "2006-08-28"
COMMON_END = None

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

INDEX_FILE_CLEAN = os.path.join(DATA_DIR, "NIFTY_IT_clean.csv")
INDEX_LABEL = "NIFTY_IT"

Z_LIST = [1.0, 1.25, 1.5, 1.75, 2.0]
W_LIST = [20, 30, 45, 60]
ALPHA = 0.01
BASE_W = 45
BASE_Z = 1.75
PLOT_YEAR = 2020

BASE_OUT = "./final_thesis_pack"
COORD_DIR = os.path.join(BASE_OUT, "01_Coordination_Plots")
TABLE_DIR = os.path.join(BASE_OUT, "02_Sensitivity_Results")
RAW_DIR = os.path.join(BASE_OUT, "03_Raw_Entropy")

for folder in [COORD_DIR, TABLE_DIR, RAW_DIR]:
    os.makedirs(folder, exist_ok=True)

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
    out_path = os.path.join(RAW_DIR, filename)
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
    n_stocks = len(q_arr)
    cdf = poisson_binomial_cdf(q_arr)

    k_stat = n_stocks
    for k in range(1, n_stocks + 1):
        if (1.0 - cdf[k - 1]) <= alpha:
            k_stat = k
            break

    merged = reduce(lambda left, right: pd.merge(left, right, on="Date", how="inner"), dfs)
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
    yr_data = merged[merged["Date"].dt.year == PLOT_YEAR].copy()
    if yr_data.empty:
        print(f"  [INFO] No data available for year {PLOT_YEAR}; skipping coordination plot.")
        return

    n = len(labels)
    cols = 2
    rows = math.ceil(n / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(18, rows * 3.0), sharex=True)
    axes = np.array(axes).flatten()

    yr_joint = [d for d in joint_dates if d.year == PLOT_YEAR]
    first_event_drawn = False

    for i, lab in enumerate(labels):
        ax = axes[i]
        h_col = f"H_{lab}"

        ax.plot(yr_data["Date"], yr_data[h_col], color=COLOR_MAIN, lw=1.6, zorder=3)
        ax.axhline(thresholds[lab], color=COLOR_SECOND, ls="--", lw=1.4, alpha=1.0,
                   zorder=4, label=f"Threshold ({thresholds[lab]:.3f})")

        for k, d in enumerate(yr_joint):
            ax.axvline(d, color=COLOR_HIGHLIGHT, lw=1.6, alpha=0.75, zorder=2,
                       label="Coordinated event" if (k == 0 and not first_event_drawn) else "")
        if yr_joint:
            first_event_drawn = True

        ax.fill_between(yr_data["Date"], yr_data[h_col], thresholds[lab],
                        where=(yr_data[h_col] < thresholds[lab]),
                        color=COLOR_HIGHLIGHT, alpha=0.12, zorder=1)

        ax.set_title(lab, fontsize=11, pad=5)
        local_min = yr_data[h_col].min()
        ax.set_ylim(min(0.5, local_min * 0.94), 1.06)
        ax.legend(fontsize=8, loc="lower right", framealpha=0.85)
        _style_axes(ax)

        if i < (rows - 1) * cols:
            ax.tick_params(labelbottom=False)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    fig.text(0.5, 0.02, "Date", ha="center", fontsize=12)
    fig.text(0.01, 0.5, "Rolling Shannon Entropy", va="center",
             rotation="vertical", fontsize=12)

    plt.tight_layout(rect=[0.03, 0.04, 1, 0.99])
    out_path = os.path.join(COORD_DIR, "Fig_2_Entropy_TimeSeries_CoordinatedEvents.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_single_entropy_series(merged, thresholds, stock="INFY"):
    df = merged.copy()
    h_col = f"H_{stock}"
    thr = thresholds[stock]

    plt.figure(figsize=(10, 5))
    plt.plot(df["Date"], df[h_col], color=COLOR_MAIN, lw=2)
    plt.axhline(thr, color=COLOR_HIGHLIGHT, linestyle="--", lw=2)

    mask = df[h_col] < thr
    plt.fill_between(df["Date"], df[h_col], thr,
                     where=mask, color=COLOR_HIGHLIGHT, alpha=0.2)

    plt.xlabel("Date")
    plt.ylabel("Entropy")
    plt.title(f"Rolling Entropy for {stock}")

    plt.tight_layout()
    out_path = os.path.join(COORD_DIR, f"Fig_Presentation_Entropy_{stock}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def plot_empirical_vs_poissonbinom(merged, q_arr, k_val, labels, window, z_val):
    n_stocks = len(labels)
    k_range = np.arange(0, n_stocks + 1)

    emp_counts = merged["Total_Drops"].value_counts(normalize=True).sort_index()
    emp_pmf = emp_counts.reindex(k_range, fill_value=0).values
    theo_pmf = poisson_binomial_pmf(q_arr)
    avg_q = q_arr.mean()

    fig, ax = plt.subplots(figsize=(12, 6))
    bar_width = 0.38

    ax.bar(k_range - bar_width / 2, theo_pmf, width=bar_width,
           color=COLOR_NULL, alpha=0.80, label=f"Poisson-binomial null  (avg $q_i$ = {avg_q:.4f})",
           edgecolor="white", linewidth=0.5)
    ax.bar(k_range + bar_width / 2, emp_pmf, width=bar_width,
           color=COLOR_HIGHLIGHT, alpha=0.90, label="Empirical distribution of $S(t)$",
           edgecolor="white", linewidth=0.5)

    ax.axvline(k_val - 0.5, color="#222222", linestyle="--", linewidth=1.8,
               label=rf"Significance threshold ($K = {k_val}$)", zorder=5)

    ymax = max(theo_pmf.max(), emp_pmf.max()) * 1.25
    ax.fill_betweenx([0, ymax], k_val - 0.5, n_stocks + 0.5,
                     color=COLOR_HIGHLIGHT, alpha=0.07, zorder=0)

    ax.set_yscale("log")
    ax.set_xlim(-0.7, n_stocks + 0.5)
    ax.set_xticks(k_range)
    ax.set_xlabel("Number of simultaneous low-entropy stocks, $S(t)$")
    ax.set_ylabel("Probability (log scale)")
    ax.legend(frameon=True, framealpha=0.92)
    _style_axes(ax)

    plt.tight_layout()
    out_path = os.path.join(COORD_DIR, "Fig_1_Coordination_vs_Null.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def _draw_heatmap(ax, fig, pivot_df, cmap, cbar_label, vmin=None, vmax=None, text_threshold=None):
    cax = ax.matshow(pivot_df, cmap=cmap,
                     vmin=vmin if vmin is not None else pivot_df.values.min(),
                     vmax=vmax if vmax is not None else pivot_df.values.max())
    fig.colorbar(cax, label=cbar_label)

    ax.set_xticks(np.arange(len(pivot_df.columns)))
    ax.set_yticks(np.arange(len(pivot_df.index)))
    ax.set_xticklabels(pivot_df.columns, fontsize=11)
    ax.set_yticklabels(pivot_df.index, fontsize=11)
    ax.xaxis.set_ticks_position("bottom")

    thr = text_threshold if text_threshold is not None else pivot_df.values.max() / 1.5
    for i in range(len(pivot_df.index)):
        for j in range(len(pivot_df.columns)):
            val = pivot_df.iloc[i, j]
            text_color = "white" if val > thr else "black"
            ax.text(j, i, str(int(val)), ha="center", va="center",
                    color=text_color, fontsize=13)

    ax.set_xlabel("Rolling Window ($W$)", fontsize=12)
    ax.set_ylabel("Z-Score Threshold ($Z$)", fontsize=12)


def plot_events_heatmap(df_results):
    pivot_df = df_results.pivot(index="Z_Threshold", columns="Window", values="Total_Events")
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_heatmap(ax, fig, pivot_df, cmap="GnBu",
                  cbar_label=r"Total Joint-Drop Events ($S \geq K$)")
    plt.tight_layout()
    out_path = os.path.join(TABLE_DIR, "Fig_3_Parameter_Sensitivity_TotalEvents.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_k_heatmap(df_results):
    pivot_df = df_results.pivot(index="Z_Threshold", columns="Window", values="Significant_K")
    fig, ax = plt.subplots(figsize=(8, 6))
    _draw_heatmap(ax, fig, pivot_df, cmap="GnBu",
                  cbar_label=r"Significance Threshold ($K$)",
                  vmin=1, vmax=len(tickers),
                  text_threshold=len(tickers) * 0.6)
    plt.tight_layout()
    out_path = os.path.join(TABLE_DIR, "Appendix_Fig_A1_K_Threshold_Heatmap.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


# ============================================================
# 5) TABLES
# ============================================================

def save_baseline_tables(df_results, baseline_stock_df):
    sensitivity_table = (
        df_results[["Window", "Z_Threshold", "Avg_q", "Significant_K", "Total_Events"]]
        .sort_values(["Window", "Z_Threshold"])
        .reset_index(drop=True)
    )
    out1 = os.path.join(TABLE_DIR, "Table_01_Sensitivity_Summary.csv")
    sensitivity_table.to_csv(out1, index=False)

    out2 = os.path.join(TABLE_DIR, f"Table_02_Baseline_PerStock_Metrics_W{BASE_W}_Z{BASE_Z}.csv")
    baseline_stock_df.to_csv(out2, index=False)

    print(f"  Saved: {out1}")
    print(f"  Saved: {out2}")


# ============================================================
# 6) SWEEP
# ============================================================

def main():
    print("Running entropy coordination analysis on aligned IT dataset.")
    print(f"Common analysis start date: {COMMON_START}")
    print(f"Number of stocks: {len(tickers)}")
    print(f"Sector index entropy will also be computed for: {INDEX_LABEL}")

    sweep_data = []
    baseline_per_stock_df = None

    for W in W_LIST:
        print(f"\n[ANALYSIS] Window W={W}")

        entropy_paths = [compute_entropy_vectorized(p, W) for p in clean_paths]

        if os.path.exists(INDEX_FILE_CLEAN):
            compute_entropy_vectorized(INDEX_FILE_CLEAN, W)
        else:
            print(f"  [WARN] Missing clean index file: {INDEX_FILE_CLEAN}")

        for Z in Z_LIST:
            print(f"  > Z={Z}")
            merged, joint_dates, k_val, q_arr, thresholds, per_stock_df, summary_metrics = get_sector_results(
                entropy_paths, tickers, Z, ALPHA
            )

            if W == BASE_W and Z == BASE_Z:
                baseline_per_stock_df = per_stock_df.copy()

                plot_empirical_vs_poissonbinom(merged, q_arr, k_val, tickers, W, Z)
                plot_coordination(merged, tickers, joint_dates, thresholds, k_val, W, Z)
                plot_single_entropy_series(merged, thresholds, stock="INFY")

                cdf = poisson_binomial_cdf(q_arr)
                p_event = 1 - cdf[k_val - 1]
                T = len(merged)
                observed = len(joint_dates)
                expected = T * p_event
                p_value = binom.sf(observed - 1, T, p_event)

                print("\nBASELINE COORDINATION SIGNIFICANCE")
                print(f"K threshold: {k_val}")
                print(f"Time points: {T}")
                print(f"Per-day null probability P(S >= K): {p_event:.6e}")
                print(f"Expected coordinated events under null: {expected:.2f}")
                print(f"Observed coordinated events: {observed}")
                print(f"P(N >= {observed}) under null: {p_value:.3e}")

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
    out_summary = os.path.join(TABLE_DIR, "z_sensitivity_summary_full.csv")
    df_results.to_csv(out_summary, index=False)
    print(f"\nSaved: {out_summary}")

    plot_events_heatmap(df_results)
    plot_k_heatmap(df_results)

    if baseline_per_stock_df is not None:
        save_baseline_tables(df_results, baseline_per_stock_df)

    print("\nComplete.")
    print(df_results.to_string(index=False))


if __name__ == "__main__":
    main()