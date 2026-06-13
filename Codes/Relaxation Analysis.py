import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 0) CONFIGURATION
# ============================================================

BASE_OUT = "./final_thesis_pack"
ENTROPY_DIR = os.path.join(BASE_OUT, "03_Raw_Entropy")
RELAX_DIR = os.path.join(BASE_OUT, "04_Relaxation")
os.makedirs(RELAX_DIR, exist_ok=True)

BASE_W = 45
BASE_Z = 1.75
COMMON_START = "2006-08-28"
COMMON_END = None
BASE_K = 4

INDEX_LABEL = "NIFTY_IT"
INDEX_ENTROPY_PREFIX = "NIFTY_IT_clean"

stock_files_clean = {
    "INFY":      "./Datasets/IT_25Y/INFY_clean.csv",
    "WIPRO":     "./Datasets/IT_25Y/WIPRO_clean.csv",
    "HCLTECH":   "./Datasets/IT_25Y/HCLTECH_clean.csv",
    "TCS":       "./Datasets/IT_25Y/TCS_clean.csv",
    "TECHM":     "./Datasets/IT_25Y/TECHM_clean.csv",
    "MPHASIS":   "./Datasets/IT_25Y/MPHASIS_clean.csv",
    "COFORGE":   "./Datasets/IT_25Y/COFORGE_clean.csv",
    "ZENSAR":    "./Datasets/IT_25Y/ZENSAR_clean.csv",
    "CYIENT":    "./Datasets/IT_25Y/CYIENT_clean.csv",
    "SONATA":    "./Datasets/IT_25Y/SONATA_clean.csv",
    "BIRLASOFT": "./Datasets/IT_25Y/BIRLASOFT_clean.csv",
    "OFSS":      "./Datasets/IT_25Y/OFSS_clean.csv",
    "TATAELXSI": "./Datasets/IT_25Y/TATAELXSI_clean.csv",
    "RAMCOSYS":  "./Datasets/IT_25Y/RAMCOSYS_clean.csv",
}

TICKER_ENTROPY_PREFIX = {
    "INFY":      "INFY_clean",
    "WIPRO":     "WIPRO_clean",
    "HCLTECH":   "HCLTECH_clean",
    "TCS":       "TCS_clean",
    "TECHM":     "TECHM_clean",
    "MPHASIS":   "MPHASIS_clean",
    "COFORGE":   "COFORGE_clean",
    "ZENSAR":    "ZENSAR_clean",
    "CYIENT":    "CYIENT_clean",
    "SONATA":    "SONATA_clean",
    "BIRLASOFT": "BIRLASOFT_clean",
    "OFSS":      "OFSS_clean",
    "TATAELXSI": "TATAELXSI_clean",
    "RAMCOSYS":  "RAMCOSYS_clean",
}

tickers = list(TICKER_ENTROPY_PREFIX.keys())


# ============================================================
# 1) HELPERS
# ============================================================

def load_entropy_file(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").copy()

    if COMMON_START is not None:
        df = df[df["Date"] >= pd.Timestamp(COMMON_START)].copy()

    if COMMON_END is not None:
        df = df[df["Date"] <= pd.Timestamp(COMMON_END)].copy()

    df.reset_index(drop=True, inplace=True)
    return df


def load_index_context(w=BASE_W, z=BASE_Z):
    """
    Loads NIFTY IT entropy file and computes:
    - index threshold
    - index z-score
    - low-entropy flag
    """
    path = os.path.join(ENTROPY_DIR, f"{INDEX_ENTROPY_PREFIX}_W{w}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing NIFTY IT entropy file: {path}")

    df = load_entropy_file(path)
    mu = df["Entropy"].mean()
    sigma = df["Entropy"].std()
    thr = mu - z * sigma

    out = df[["Date", "Entropy"]].copy()
    out.rename(columns={"Entropy": "index_entropy"}, inplace=True)
    out["index_z"] = (out["index_entropy"] - mu) / sigma
    out["index_low_entropy"] = (out["index_entropy"] < thr).astype(int)

    meta = {"mu": mu, "sigma": sigma, "thr": thr}
    return out, meta


def build_sector_context_dataframe(w=BASE_W, z=BASE_Z, k=BASE_K):
    per_stock_context = {}
    merged_frames = []

    for ticker in tickers:
        expected = f"{TICKER_ENTROPY_PREFIX[ticker]}_W{w}.csv"
        full_path = os.path.join(ENTROPY_DIR, expected)

        if not os.path.exists(full_path):
            print(f"  [WARN] No entropy file found for {ticker} W={w}")
            continue

        df = load_entropy_file(full_path)

        if df.empty:
            print(f"  [WARN] No aligned entropy rows for {ticker}")
            continue

        mu = df["Entropy"].mean()
        sigma = df["Entropy"].std()
        thr = mu - z * sigma

        entropy_col = f"H_{ticker}"
        z_col = f"Z_{ticker}"
        drop_col = f"Drop_{ticker}"

        df_local = df[["Date", "Entropy"]].copy()
        df_local.rename(columns={"Entropy": entropy_col}, inplace=True)
        df_local[z_col] = (df_local[entropy_col] - mu) / sigma
        df_local[drop_col] = (df_local[entropy_col] < thr).astype(int)

        per_stock_context[ticker] = {
            "mu": mu,
            "sigma": sigma,
            "thr": thr,
            "entropy_col": entropy_col,
            "z_col": z_col,
            "drop_col": drop_col,
        }

        merged_frames.append(df_local)

    if not merged_frames:
        raise ValueError("No entropy files could be loaded for context construction.")

    df_sector = merged_frames[0]
    for d in merged_frames[1:]:
        df_sector = pd.merge(df_sector, d, on="Date", how="inner")

    valid_tickers = list(per_stock_context.keys())
    drop_cols = [per_stock_context[t]["drop_col"] for t in valid_tickers]

    df_sector["Joint_Count"] = df_sector[drop_cols].sum(axis=1)
    df_sector["Joint_Fraction"] = df_sector["Joint_Count"] / len(valid_tickers)
    df_sector["Significant_Event"] = (df_sector["Joint_Count"] >= k).astype(int)

    # Merge NIFTY IT context
    try:
        df_index, _ = load_index_context(w=w, z=z)
        df_sector = pd.merge(df_sector, df_index, on="Date", how="left")
    except Exception as e:
        print(f"  [WARN] Could not load NIFTY IT context: {e}")
        df_sector["index_entropy"] = np.nan
        df_sector["index_z"] = np.nan
        df_sector["index_low_entropy"] = np.nan

    return df_sector, per_stock_context, valid_tickers


# ============================================================
# 2) EPISODE DETECTION
# ============================================================

def detect_episodes(df, thr, mu):
    entropy = df["Entropy"].values
    dates = df["Date"].values
    n = len(entropy)

    episodes = []
    i = 1

    while i < n:
        if (entropy[i] < thr) and (entropy[i - 1] >= thr):
            entry_idx = i
            entry_date = dates[i]
            entry_entropy = entropy[i]
            min_entropy = entropy[i]

            relax_thr = None
            j = i + 1
            while j < n:
                min_entropy = min(min_entropy, entropy[j])
                if entropy[j] >= thr:
                    relax_thr = j - entry_idx
                    break
                j += 1

            relax_mu = None
            j = i + 1
            while j < n:
                if entropy[j] >= mu:
                    relax_mu = j - entry_idx
                    break
                j += 1

            episodes.append({
                "entry_date": pd.Timestamp(entry_date),
                "entry_idx": entry_idx,
                "entry_entropy": entry_entropy,
                "min_entropy": min_entropy,
                "depth_from_mean": mu - entry_entropy,
                "depth_from_threshold": thr - entry_entropy,
                "relax_to_threshold": relax_thr,
                "relax_to_mean": relax_mu,
            })

            if relax_thr is not None:
                i = entry_idx + relax_thr + 1
            else:
                i = n
        else:
            i += 1

    return pd.DataFrame(episodes)


def add_contextual_variables_to_episodes(eps, ticker, df_sector, stock_meta, k=BASE_K):
    if eps.empty:
        return eps

    z_col = stock_meta["z_col"]

    joint_counts = []
    joint_fractions = []
    significant_flags = []
    z_entries = []

    index_entropy_entries = []
    index_z_entries = []
    index_low_entropy_entries = []

    for _, row in eps.iterrows():
        entry_date = row["entry_date"]

        matches = df_sector.index[df_sector["Date"] == entry_date].tolist()
        if len(matches) == 0:
            joint_counts.append(np.nan)
            joint_fractions.append(np.nan)
            significant_flags.append(np.nan)
            z_entries.append(np.nan)
            index_entropy_entries.append(np.nan)
            index_z_entries.append(np.nan)
            index_low_entropy_entries.append(np.nan)
            continue

        idx = matches[0]

        joint_count = df_sector.loc[idx, "Joint_Count"]
        joint_fraction = df_sector.loc[idx, "Joint_Fraction"]
        significant_flag = df_sector.loc[idx, "Significant_Event"]
        z_entry = df_sector.loc[idx, z_col]

        index_entropy = df_sector.loc[idx, "index_entropy"] if "index_entropy" in df_sector.columns else np.nan
        index_z = df_sector.loc[idx, "index_z"] if "index_z" in df_sector.columns else np.nan
        index_low_entropy = df_sector.loc[idx, "index_low_entropy"] if "index_low_entropy" in df_sector.columns else np.nan

        joint_counts.append(joint_count)
        joint_fractions.append(joint_fraction)
        significant_flags.append(significant_flag)
        z_entries.append(z_entry)
        index_entropy_entries.append(index_entropy)
        index_z_entries.append(index_z)
        index_low_entropy_entries.append(index_low_entropy)

    eps = eps.copy()
    eps["joint_count_at_entry"] = joint_counts
    eps["joint_fraction_at_entry"] = joint_fractions
    eps["significant_event_at_entry"] = significant_flags
    eps["z_entry"] = z_entries

    eps["index_entropy_at_entry"] = index_entropy_entries
    eps["index_z_at_entry"] = index_z_entries
    eps["index_low_entropy_at_entry"] = index_low_entropy_entries

    eps["K_used"] = k
    return eps


def run_episode_detection(w=BASE_W, z=BASE_Z, k=BASE_K):
    all_episodes = {}
    summary_rows = []

    df_sector, per_stock_context, valid_tickers = build_sector_context_dataframe(w=w, z=z, k=k)

    for ticker in valid_tickers:
        expected = f"{TICKER_ENTROPY_PREFIX[ticker]}_W{w}.csv"
        full_path = os.path.join(ENTROPY_DIR, expected)

        if not os.path.exists(full_path):
            print(f"  [WARN] No entropy file found for {ticker} W={w}")
            continue

        df = load_entropy_file(full_path)

        if df.empty:
            print(f"  [WARN] No aligned entropy rows for {ticker}")
            continue

        mu = per_stock_context[ticker]["mu"]
        sigma = per_stock_context[ticker]["sigma"]
        thr = per_stock_context[ticker]["thr"]

        eps = detect_episodes(df, thr, mu)

        if eps.empty:
            print(f"  [INFO] No episodes detected for {ticker}")
            continue

        eps = add_contextual_variables_to_episodes(
            eps=eps,
            ticker=ticker,
            df_sector=df_sector,
            stock_meta=per_stock_context[ticker],
            k=k,
        )

        eps["ticker"] = ticker
        eps["thr"] = thr
        eps["mu"] = mu
        eps["sigma"] = sigma

        all_episodes[ticker] = eps

        rt_thr = eps["relax_to_threshold"].dropna()
        rt_mu = eps["relax_to_mean"].dropna()

        summary_rows.append({
            "Ticker": ticker,
            "N_Episodes": len(eps),
            "Mean_Relax_Thr": round(rt_thr.mean(), 2) if len(rt_thr) else np.nan,
            "Median_Relax_Thr": round(rt_thr.median(), 2) if len(rt_thr) else np.nan,
            "Mean_Relax_Mu": round(rt_mu.mean(), 2) if len(rt_mu) else np.nan,
            "Median_Relax_Mu": round(rt_mu.median(), 2) if len(rt_mu) else np.nan,
            "Mean_Depth_From_Mean": round(eps["depth_from_mean"].mean(), 4),
            "Mean_Depth_From_Threshold": round(eps["depth_from_threshold"].mean(), 4),
            "Mean_Joint_Count_At_Entry": round(eps["joint_count_at_entry"].mean(), 3),
            "Mean_Index_Z_At_Entry": round(eps["index_z_at_entry"].mean(), 4),
            "Pct_Index_Low_Entropy_At_Entry": round(100 * eps["index_low_entropy_at_entry"].mean(), 1),
            "Pct_Significant_At_Entry": round(100 * eps["significant_event_at_entry"].mean(), 1),
            "Pct_Recovered_Thr": round(100 * len(rt_thr) / len(eps), 1),
            "Pct_Recovered_Mu": round(100 * len(rt_mu) / len(eps), 1),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("Ticker").reset_index(drop=True)
    return all_episodes, summary_df, df_sector


# ============================================================
# 3) EXPONENTIAL FIT
# ============================================================

def fit_exponential(durations):
    durations = durations.dropna().astype(float)
    if len(durations) < 5:
        return None

    loc, scale = stats.expon.fit(durations, floc=1)
    lam = 1.0 / scale
    ks_stat, ks_p = stats.kstest(durations, "expon", args=(loc, scale))

    return {
        "lambda": round(lam, 4),
        "mean": round(scale, 2),
        "ks_stat": round(ks_stat, 4),
        "ks_p": round(ks_p, 4),
        "n": len(durations),
    }


# ============================================================
# 4) PLOTS
# ============================================================

def plot_relaxation_distributions(all_episodes, w, z):
    n_stocks = len(all_episodes)
    if n_stocks == 0:
        return

    fig, axes = plt.subplots(n_stocks, 2, figsize=(14, 2.8 * n_stocks))

    if n_stocks == 1:
        axes = np.array([axes])

    for row, (ticker, eps) in enumerate(all_episodes.items()):
        for col, (col_name, label, color) in enumerate([
            ("relax_to_threshold", "Recovery to Threshold θᵢ", "steelblue"),
            ("relax_to_mean", "Recovery to Mean μᵢ", "darkorange"),
        ]):
            ax = axes[row, col]
            data = eps[col_name].dropna()

            if len(data) == 0:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                ax.set_title(f"{ticker} — {label}", fontsize=10)
                ax.grid(alpha=0.2)
                continue

            ax.hist(data, bins=20, color=color, alpha=0.75, edgecolor="white")

            fit = fit_exponential(data)
            if fit:
                x = np.linspace(1, data.max(), 200)
                bin_width = max(data.max() / 20, 1)
                y = fit["n"] * bin_width * stats.expon.pdf(x, loc=1, scale=fit["mean"])
                ax.plot(
                    x, y, "k--", lw=1.5,
                    label=f"Exp fit λ={fit['lambda']:.3f} (p={fit['ks_p']:.2f})"
                )
                ax.legend(fontsize=8)

            ax.set_title(f"{ticker} — {label}", fontsize=10)
            ax.set_xlabel("Days to Recovery", fontsize=9)
            ax.set_ylabel("Count", fontsize=9)
            ax.grid(alpha=0.2)

    plt.suptitle(f"Relaxation Time Distributions  (W={w}, Z={z})", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RELAX_DIR, f"Relaxation_Distributions_W{w}_Z{z}.png"),
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print("  Saved: Relaxation_Distributions")


def plot_threshold_vs_mean_recovery(all_episodes, w, z):
    all_thr, all_mu, all_tickers = [], [], []

    for ticker, eps in all_episodes.items():
        both = eps[["relax_to_threshold", "relax_to_mean"]].dropna()
        all_thr.extend(both["relax_to_threshold"].tolist())
        all_mu.extend(both["relax_to_mean"].tolist())
        all_tickers.extend([ticker] * len(both))

    all_thr = np.array(all_thr)
    all_mu = np.array(all_mu)

    if len(all_thr) == 0:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab20(np.linspace(0, 1, len(all_episodes)))
    ticker_list = list(all_episodes.keys())

    for i, ticker in enumerate(ticker_list):
        mask = np.array(all_tickers) == ticker
        ax.scatter(all_thr[mask], all_mu[mask], color=colors[i], alpha=0.7, label=ticker, s=40)

    max_val = max(all_thr.max(), all_mu.max())
    ax.plot([0, max_val], [0, max_val], "k--", alpha=0.4, lw=1, label="Equal recovery line")

    if len(all_thr) > 2:
        r, p = stats.pearsonr(all_thr, all_mu)
        ax.set_title(
            f"Threshold vs Mean Recovery Time  (W={w}, Z={z})\n"
            f"Pearson r={r:.3f}, p={p:.4f}",
            fontsize=12
        )

    ax.set_xlabel("Days to recover to threshold θᵢ", fontsize=11)
    ax.set_ylabel("Days to recover to mean μᵢ", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RELAX_DIR, f"Threshold_vs_Mean_Recovery_W{w}_Z{z}.png"),
        dpi=200
    )
    plt.close()
    print("  Saved: Threshold_vs_Mean_Recovery")


def plot_summary_comparison(summary_df, w, z):
    if summary_df.empty:
        return

    fig, ax = plt.subplots(figsize=(max(12, len(summary_df) * 0.8), 5))
    x = np.arange(len(summary_df))
    width = 0.35

    ax.bar(
        x - width / 2,
        summary_df["Mean_Relax_Thr"],
        width,
        color="steelblue",
        alpha=0.8,
        label="Recovery to Threshold θᵢ"
    )
    ax.bar(
        x + width / 2,
        summary_df["Mean_Relax_Mu"],
        width,
        color="darkorange",
        alpha=0.8,
        label="Recovery to Mean μᵢ"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["Ticker"], fontsize=10, rotation=45, ha="right")
    ax.set_ylabel("Mean Relaxation Time (days)", fontsize=11)
    ax.set_title(f"Mean Relaxation Time by Stock  (W={w}, Z={z})", fontsize=13)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RELAX_DIR, f"Summary_Comparison_W{w}_Z{z}.png"),
        dpi=200
    )
    plt.close()
    print("  Saved: Summary_Comparison")


def plot_depth_vs_duration(all_episodes, w, z):
    depths_mean, depths_thr, durations_thr, durations_mu = [], [], [], []

    for _, eps in all_episodes.items():
        for _, row in eps.iterrows():
            if pd.notna(row["relax_to_threshold"]) and pd.notna(row["relax_to_mean"]):
                depths_mean.append(row["depth_from_mean"])
                depths_thr.append(row["depth_from_threshold"])
                durations_thr.append(row["relax_to_threshold"])
                durations_mu.append(row["relax_to_mean"])

    depths_mean = np.array(depths_mean)
    depths_thr = np.array(depths_thr)
    durations_thr = np.array(durations_thr)
    durations_mu = np.array(durations_mu)

    if len(depths_mean) == 0:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, depth, dur, label, color, xlabel in zip(
        axes,
        [depths_mean, depths_thr],
        [durations_thr, durations_mu],
        ["Recovery to Threshold θᵢ", "Recovery to Mean μᵢ"],
        ["steelblue", "darkorange"],
        [
            "Entropy Depth at Entry  (μᵢ − H_entry)",
            "Entropy Depth at Entry  (θᵢ − H_entry)",
        ]
    ):
        ax.scatter(depth, dur, color=color, alpha=0.5, s=30)

        if len(depth) > 2:
            r, p = stats.pearsonr(depth, dur)
            m, b = np.polyfit(depth, dur, 1)
            x_fit = np.linspace(depth.min(), depth.max(), 100)
            ax.plot(x_fit, m * x_fit + b, "k--", lw=1.5, label=f"r={r:.3f}, p={p:.4f}")
            ax.legend(fontsize=9)

        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel("Relaxation Time (days)", fontsize=10)
        ax.set_title(f"Depth vs Duration — {label}", fontsize=11)
        ax.grid(alpha=0.2)

    plt.suptitle(f"Does Deeper Drop Mean Longer Recovery?  (W={w}, Z={z})", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        os.path.join(RELAX_DIR, f"Depth_vs_Duration_W{w}_Z{z}.png"),
        dpi=200
    )
    plt.close()
    print("  Saved: Depth_vs_Duration")


# ============================================================
# 5) SAVE EPISODE-LEVEL DATA
# ============================================================

def save_episode_dataset(all_episodes, w, z):
    frames = []
    for ticker, eps in all_episodes.items():
        frames.append(eps.copy())

    if not frames:
        return None

    episode_df = pd.concat(frames, ignore_index=True)
    episode_df = episode_df.sort_values(["ticker", "entry_date"]).reset_index(drop=True)
    out_path = os.path.join(RELAX_DIR, f"Episode_Level_Data_W{w}_Z{z}.csv")
    episode_df.to_csv(out_path, index=False)
    print("  Saved: Episode_Level_Data")
    return episode_df


def save_context_correlation_matrix(episode_df, w, z):
    if episode_df is None or episode_df.empty:
        return

    cols = [
        "depth_from_mean",
        "depth_from_threshold",
        "relax_to_threshold",
        "relax_to_mean",
        "joint_count_at_entry",
        "joint_fraction_at_entry",
        "significant_event_at_entry",
        "z_entry",
        "index_entropy_at_entry",
        "index_z_at_entry",
        "index_low_entropy_at_entry",
    ]

    use_cols = [c for c in cols if c in episode_df.columns]
    corr_df = episode_df[use_cols].corr(numeric_only=True)

    out_path = os.path.join(RELAX_DIR, f"Context_Correlation_Matrix_W{w}_Z{z}.csv")
    corr_df.to_csv(out_path)
    print("  Saved: Context_Correlation_Matrix")

    print("\n[RELAXATION] Key episode-level correlations:")
    if "relax_to_mean" in corr_df.columns:
        print("  Correlation with relax_to_mean:")
        for c in [
            "depth_from_mean",
            "joint_count_at_entry",
            "significant_event_at_entry",
            "z_entry",
            "index_entropy_at_entry",
            "index_z_at_entry",
            "index_low_entropy_at_entry",
        ]:
            if c in corr_df.index:
                print(f"    {c:28s}: {corr_df.loc[c, 'relax_to_mean']:.4f}")

    if "relax_to_threshold" in corr_df.columns:
        print("  Correlation with relax_to_threshold:")
        for c in [
            "depth_from_threshold",
            "joint_count_at_entry",
            "significant_event_at_entry",
            "z_entry",
            "index_entropy_at_entry",
            "index_z_at_entry",
            "index_low_entropy_at_entry",
        ]:
            if c in corr_df.index:
                print(f"    {c:28s}: {corr_df.loc[c, 'relax_to_threshold']:.4f}")


# ============================================================
# 6) MAIN
# ============================================================

def main():
    print(f"\n[RELAXATION] Running episode detection W={BASE_W}, Z={BASE_Z}...")
    print(f"[RELAXATION] Common analysis start date: {COMMON_START}")
    print(f"[RELAXATION] Number of stocks: {len(tickers)}")
    print(f"[RELAXATION] Baseline significance threshold K: {BASE_K}")
    print(f"[RELAXATION] Using sector index context: {INDEX_LABEL}")

    all_episodes, summary_df, df_sector = run_episode_detection(BASE_W, BASE_Z, BASE_K)

    print("\n[RELAXATION] Per-stock summary:")
    if summary_df.empty:
        print("No episodes detected for any stock.")
        return

    print(summary_df.to_string(index=False))
    summary_df.to_csv(
        os.path.join(RELAX_DIR, f"Relaxation_Summary_W{BASE_W}_Z{BASE_Z}.csv"),
        index=False
    )

    episode_df = save_episode_dataset(all_episodes, BASE_W, BASE_Z)
    save_context_correlation_matrix(episode_df, BASE_W, BASE_Z)

    print("\n[RELAXATION] Exponential fit results:")
    for ticker, eps in all_episodes.items():
        fit_thr = fit_exponential(eps["relax_to_threshold"])
        fit_mu = fit_exponential(eps["relax_to_mean"])
        print(f"  {ticker}")
        if fit_thr:
            print(
                f"    To threshold : λ={fit_thr['lambda']:.4f}  "
                f"mean={fit_thr['mean']:.1f} days  "
                f"KS p={fit_thr['ks_p']:.3f}  n={fit_thr['n']}"
            )
        if fit_mu:
            print(
                f"    To mean      : λ={fit_mu['lambda']:.4f}  "
                f"mean={fit_mu['mean']:.1f} days  "
                f"KS p={fit_mu['ks_p']:.3f}  n={fit_mu['n']}"
            )

    print("\n[RELAXATION] Generating plots...")
    plot_relaxation_distributions(all_episodes, BASE_W, BASE_Z)
    plot_threshold_vs_mean_recovery(all_episodes, BASE_W, BASE_Z)
    plot_summary_comparison(summary_df, BASE_W, BASE_Z)
    plot_depth_vs_duration(all_episodes, BASE_W, BASE_Z)

    print(f"\n[RELAXATION] All outputs saved to {RELAX_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()