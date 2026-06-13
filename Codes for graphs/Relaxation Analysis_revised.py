import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# ============================================================
# 0) CONFIGURATION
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
COLOR_GREEN     = "#2ca02c"
COLOR_PURPLE    = "#9467bd"
COLOR_GRAY      = "#7f7f7f"


def _style_axes(ax):
    for spine in ax.spines.values():
        spine.set_linewidth(1.4)
        spine.set_edgecolor("#222222")
    ax.grid(True, alpha=0.25, linewidth=0.8)
    ax.set_axisbelow(True)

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

STOCK_FILES_CLEAN = {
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


def load_clean_stock_file(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").copy()

    if COMMON_START is not None:
        df = df[df["Date"] >= pd.Timestamp(COMMON_START)].copy()

    if COMMON_END is not None:
        df = df[df["Date"] <= pd.Timestamp(COMMON_END)].copy()

    df.reset_index(drop=True, inplace=True)
    return df


def load_index_context(w=BASE_W, z=BASE_Z):
    path = os.path.join(ENTROPY_DIR, f"{INDEX_ENTROPY_PREFIX}_W{w}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing NIFTY IT entropy file: {path}")

    df = load_entropy_file(path)
    mu = df["Entropy"].mean()
    sigma = df["Entropy"].std()
    thr = mu - z * sigma

    out = df[["Date", "Entropy"]].copy()
    out.rename(columns={"Entropy": "index_entropy"}, inplace=True)
    out["index_low_entropy"] = (out["index_entropy"] < thr).astype(int)
    return out


def build_sector_context_dataframe(w=BASE_W, z=BASE_Z, k=BASE_K):
    per_stock_context = {}
    merged_frames = []

    for ticker in tickers:
        full_path = os.path.join(ENTROPY_DIR, f"{TICKER_ENTROPY_PREFIX[ticker]}_W{w}.csv")
        if not os.path.exists(full_path):
            continue

        df = load_entropy_file(full_path)
        if df.empty:
            continue

        mu = df["Entropy"].mean()
        sigma = df["Entropy"].std()
        thr = mu - z * sigma

        entropy_col = f"H_{ticker}"
        drop_col = f"Drop_{ticker}"

        df_local = df[["Date", "Entropy"]].copy()
        df_local.rename(columns={"Entropy": entropy_col}, inplace=True)
        df_local[drop_col] = (df_local[entropy_col] < thr).astype(int)

        per_stock_context[ticker] = {
            "mu": mu,
            "sigma": sigma,
            "thr": thr,
            "entropy_col": entropy_col,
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
    df_sector["Significant_Event"] = (df_sector["Joint_Count"] >= k).astype(int)

    df_index = load_index_context(w=w, z=z)
    df_sector = pd.merge(df_sector, df_index, on="Date", how="left")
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
            min_entropy_idx = i

            relax_thr = None
            j = i + 1
            while j < n:
                if entropy[j] < min_entropy:
                    min_entropy = entropy[j]
                    min_entropy_idx = j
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
                "min_entropy_idx": min_entropy_idx,
                "min_depth_from_mean": mu - min_entropy,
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


def add_contextual_variables_to_episodes(eps, df_sector, stock_meta, k=BASE_K):
    if eps.empty:
        return eps

    rows = []
    for _, row in eps.iterrows():
        entry_date = row["entry_date"]
        match = df_sector[df_sector["Date"] == entry_date]

        if match.empty:
            row["joint_count_at_entry"] = np.nan
            row["significant_event_at_entry"] = np.nan
            row["index_entropy_at_entry"] = np.nan
            row["index_low_entropy_at_entry"] = np.nan
        else:
            m = match.iloc[0]
            row["joint_count_at_entry"] = m["Joint_Count"]
            row["significant_event_at_entry"] = m["Significant_Event"]
            row["index_entropy_at_entry"] = m["index_entropy"]
            row["index_low_entropy_at_entry"] = m["index_low_entropy"]

        row["K_used"] = k
        rows.append(row)

    return pd.DataFrame(rows)


def add_price_depth_to_episodes(eps, ticker):
    if eps.empty:
        return eps

    clean_path = STOCK_FILES_CLEAN[ticker]
    df_price = load_clean_stock_file(clean_path)

    if "Return" not in df_price.columns:
        raise ValueError(f"Return column missing in clean file for {ticker}: {clean_path}")

    entry_return_abs_list = []
    cum_return_to_min_entropy_list = []

    for _, row in eps.iterrows():
        entry_date = row["entry_date"]

        entry_matches = df_price.index[df_price["Date"] == entry_date].tolist()
        if len(entry_matches) == 0:
            entry_return_abs_list.append(np.nan)
            cum_return_to_min_entropy_list.append(np.nan)
            continue

        entry_price_idx = entry_matches[0]
        entry_ret = df_price.loc[entry_price_idx, "Return"]
        entry_return_abs_list.append(abs(entry_ret) if pd.notna(entry_ret) else np.nan)

        min_entropy_idx = int(row["min_entropy_idx"])
        entropy_path = os.path.join(ENTROPY_DIR, f"{TICKER_ENTROPY_PREFIX[ticker]}_W{BASE_W}.csv")
        df_entropy = load_entropy_file(entropy_path)

        if min_entropy_idx >= len(df_entropy):
            cum_return_to_min_entropy_list.append(np.nan)
            continue

        min_ent_date = df_entropy.loc[min_entropy_idx, "Date"]
        min_matches = df_price.index[df_price["Date"] == min_ent_date].tolist()
        if len(min_matches) == 0:
            cum_return_to_min_entropy_list.append(np.nan)
            continue

        min_price_idx = min_matches[0]
        ret_window = df_price.loc[entry_price_idx:min_price_idx, "Return"].dropna()

        if len(ret_window) == 0:
            cum_return_to_min_entropy_list.append(np.nan)
            continue

        cum_ret = ret_window.sum()
        cum_return_to_min_entropy_list.append(cum_ret)

    eps = eps.copy()
    eps["entry_return_abs"] = entry_return_abs_list
    eps["cum_return_to_min_entropy"] = cum_return_to_min_entropy_list
    return eps


def run_episode_detection(w=BASE_W, z=BASE_Z, k=BASE_K):
    all_episodes = {}
    summary_rows = []

    df_sector, per_stock_context, valid_tickers = build_sector_context_dataframe(w=w, z=z, k=k)

    for ticker in valid_tickers:
        full_path = os.path.join(ENTROPY_DIR, f"{TICKER_ENTROPY_PREFIX[ticker]}_W{w}.csv")
        df = load_entropy_file(full_path)

        mu = per_stock_context[ticker]["mu"]
        sigma = per_stock_context[ticker]["sigma"]
        thr = per_stock_context[ticker]["thr"]

        eps = detect_episodes(df, thr, mu)
        if eps.empty:
            continue

        eps = add_contextual_variables_to_episodes(eps, df_sector, per_stock_context[ticker], k=k)
        eps = add_price_depth_to_episodes(eps, ticker)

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
            "Mean_Min_Depth_From_Mean": round(eps["min_depth_from_mean"].mean(), 4),
            "Mean_Abs_Entry_Return": round(eps["entry_return_abs"].mean(), 6),
            "Mean_CumReturn_To_MinEntropy": round(eps["cum_return_to_min_entropy"].mean(), 6),
            "Mean_Joint_Count_At_Entry": round(eps["joint_count_at_entry"].mean(), 3),
            "Mean_Index_Entropy_At_Entry": round(eps["index_entropy_at_entry"].mean(), 4),
            "Pct_Index_Low_Entropy_At_Entry": round(100 * eps["index_low_entropy_at_entry"].mean(), 1),
            "Pct_Significant_At_Entry": round(100 * eps["significant_event_at_entry"].mean(), 1),
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("Ticker").reset_index(drop=True)
    return all_episodes, summary_df


# ============================================================
# 3) PLOTS FOR RESULTS SECTION
# ============================================================

def concatenate_episodes(all_episodes):
    frames = [eps.copy() for eps in all_episodes.values()]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(["ticker", "entry_date"]).reset_index(drop=True)


def plot_relaxation_histograms(episode_df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, col, color, xlabel in [
        (axes[0], "relax_to_threshold", COLOR_MAIN,  "Days to threshold recovery"),
        (axes[1], "relax_to_mean",      COLOR_SECOND, "Days to mean recovery"),
    ]:
        data = episode_df[col].dropna()
        ax.hist(data, bins=30, color=color, alpha=0.85, edgecolor="white", linewidth=0.6)
        ax.axvline(data.mean(),   color="#222222",    lw=1.6, ls="--",
                   label=f"Mean = {data.mean():.1f} days")
        ax.axvline(data.median(), color=COLOR_HIGHLIGHT, lw=1.6, ls=":",
                   label=f"Median = {data.median():.1f} days")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")
        ax.legend(frameon=True, framealpha=0.9)
        _style_axes(ax)

    plt.tight_layout()
    out_path = os.path.join(RELAX_DIR, "Fig_4_Recovery_Time_Distribution.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_relaxation_cdf(episode_df):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    for col, color, ls, label in [
        ("relax_to_threshold", COLOR_MAIN,   "-",  "Recovery to threshold $\\theta_i$"),
        ("relax_to_mean",      COLOR_SECOND,  "--", "Recovery to mean $\\mu_i$"),
    ]:
        data = np.sort(episode_df[col].dropna().values)
        if len(data) == 0:
            continue
        y = np.arange(1, len(data) + 1) / len(data)
        ax.plot(data, y, lw=2.5, color=color, linestyle=ls, label=label)

    ax.set_xlabel("Days to recovery")
    ax.set_ylabel("Cumulative probability")
    ax.legend(frameon=True, framealpha=0.92, fontsize=11)
    ax.set_ylim(0, 1.04)
    _style_axes(ax)
    plt.tight_layout()
    out_path = os.path.join(RELAX_DIR, "Fig_5_Recovery_CDF.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def plot_conditioning_boxplot(episode_df):
    if "index_low_entropy_at_entry" not in episode_df.columns:
        return

    use = episode_df.dropna(subset=["index_low_entropy_at_entry", "relax_to_mean"]).copy()
    if use.empty:
        return

    group0 = use.loc[use["index_low_entropy_at_entry"] == 0, "relax_to_mean"].dropna()
    group1 = use.loc[use["index_low_entropy_at_entry"] == 1, "relax_to_mean"].dropna()

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bp = ax.boxplot(
        [group0, group1],
        patch_artist=True,
        widths=0.45,
        medianprops=dict(color="#222222", linewidth=2.2),
        whiskerprops=dict(linewidth=1.4),
        capprops=dict(linewidth=1.4),
        flierprops=dict(marker="o", markersize=4, alpha=0.4, linestyle="none"),
    )
    bp["boxes"][0].set(facecolor=COLOR_MAIN,   alpha=0.75)
    bp["boxes"][1].set(facecolor=COLOR_SECOND, alpha=0.75)

    ax.set_xticklabels([
        f"Normal sector\n(n={len(group0)})",
        f"Low-entropy sector\n(n={len(group1)})"
    ], fontsize=11)
    ax.set_ylabel("Recovery time to mean (days)")
    _style_axes(ax)
    plt.tight_layout()
    out_path = os.path.join(RELAX_DIR, "Fig_6_Recovery_by_Sector_State.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def scatter_with_fit(x, y, xlabel, ylabel, title, out_path, color=COLOR_MAIN):
    use = pd.DataFrame({"x": x, "y": y}).dropna()
    if use.empty:
        return None

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(use["x"], use["y"], alpha=0.45, color=color, s=45, edgecolors="none")

    result = {"r": np.nan, "p": np.nan}
    if len(use) > 2 and use["x"].nunique() > 1:
        r, p = stats.pearsonr(use["x"], use["y"])
        m, b = np.polyfit(use["x"], use["y"], 1)
        x_fit = np.linspace(use["x"].min(), use["x"].max(), 200)
        ax.plot(x_fit, m * x_fit + b, color=COLOR_HIGHLIGHT, lw=2.2, zorder=5,
                label=f"$r = {r:.3f}$,  $p = {p:.4f}$")
        ax.legend(frameon=True, framealpha=0.92, fontsize=11)
        result = {"r": round(r, 4), "p": round(p, 6)}

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _style_axes(ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")
    return result


def save_summary_tables(summary_df, episode_df):
    out1 = os.path.join(RELAX_DIR, f"Table_03_Relaxation_Summary_W{BASE_W}_Z{BASE_Z}.csv")
    summary_df.to_csv(out1, index=False)
    print(f"  Saved: {out1}")

    conditioning_rows = []
    if "index_low_entropy_at_entry" in episode_df.columns:
        use = episode_df.dropna(subset=["index_low_entropy_at_entry", "relax_to_mean"]).copy()
        grouped = use.groupby("index_low_entropy_at_entry")["relax_to_mean"]
        for state, series in grouped:
            conditioning_rows.append({
                "Index_Low_Entropy_At_Entry": int(state),
                "Count": len(series),
                "Mean_Recovery_To_Mean": round(series.mean(), 2),
                "Median_Recovery_To_Mean": round(series.median(), 2),
                "Std_Recovery_To_Mean": round(series.std(), 2),
            })
        out2 = os.path.join(RELAX_DIR, "Table_04_Conditioning_Summary.csv")
        pd.DataFrame(conditioning_rows).to_csv(out2, index=False)
        print(f"  Saved: {out2}")

    correlation_rows = []
    pairs = [
        ("min_depth_from_mean", "relax_to_threshold", "Minimum entropy depth vs recovery to threshold"),
        ("min_depth_from_mean", "relax_to_mean", "Minimum entropy depth vs recovery to mean"),

        ("cum_return_to_min_entropy", "relax_to_threshold", "Price depth vs recovery to threshold"),
        ("cum_return_to_min_entropy", "relax_to_mean", "Price depth vs recovery to mean"),

        ("joint_count_at_entry", "relax_to_threshold", "Joint count vs recovery to threshold"),
        ("joint_count_at_entry", "relax_to_mean", "Joint count vs recovery to mean"),

        ("index_entropy_at_entry", "relax_to_threshold", "Index entropy vs recovery to threshold"),
        ("index_entropy_at_entry", "relax_to_mean", "Index entropy vs recovery to mean"),
    ]

    for xcol, ycol, label in pairs:
        use = episode_df[[xcol, ycol]].dropna()
        if len(use) > 2 and use[xcol].nunique() > 1:
            r, p = stats.pearsonr(use[xcol], use[ycol])
            correlation_rows.append({
                "Variable_Pair": label,
                "Pearson_r": round(r, 4),
                "p_value": round(p, 6),
                "N": len(use),
            })
        else:
            correlation_rows.append({
                "Variable_Pair": label,
                "Pearson_r": np.nan,
                "p_value": np.nan,
                "N": len(use),
            })

    out3 = os.path.join(RELAX_DIR, "Table_05_Correlation_Summary.csv")
    pd.DataFrame(correlation_rows).to_csv(out3, index=False)
    print(f"  Saved: {out3}")
# ============================================================
# 4) MAIN
# ============================================================
def plot_single_recovery_curve(all_episodes, ticker="INFY"):
    eps = all_episodes[ticker]
    if eps.empty:
        return

    # pick one good episode
    event = eps.iloc[0]

    entropy_path = os.path.join(ENTROPY_DIR, f"{TICKER_ENTROPY_PREFIX[ticker]}_W{BASE_W}.csv")
    df = load_entropy_file(entropy_path)

    start = int(event["entry_idx"])
    end = start + int(event["relax_to_threshold"])

    sub = df.iloc[start:end+1].copy()
    sub = sub.reset_index(drop=True)

    time = np.arange(len(sub))

    plt.figure(figsize=(6,5))

    plt.plot(time, sub["Entropy"], color=COLOR_MAIN, lw=2)

    # threshold
    plt.axhline(event["thr"], color=COLOR_HIGHLIGHT, linestyle="--", lw=2)

    # entry point
    plt.scatter(0, sub["Entropy"].iloc[0], color="black", zorder=3)

    plt.xlabel("Time (days since entry)")
    plt.ylabel("Entropy")
    plt.title(f"Recovery from Low-Entropy State ({ticker})")

    plt.tight_layout()

    out_path = os.path.join(RELAX_DIR, f"Fig_Presentation_Recovery_{ticker}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")

def main():
    print(f"[RELAXATION] Running episode detection W={BASE_W}, Z={BASE_Z}, K={BASE_K}")
    all_episodes, summary_df = run_episode_detection(BASE_W, BASE_Z, BASE_K)

    if summary_df.empty:
        print("No episodes detected.")
        return

    episode_df = concatenate_episodes(all_episodes)
    plot_single_recovery_curve(all_episodes, ticker="INFY")
    episode_path = os.path.join(RELAX_DIR, f"Episode_Level_Data_W{BASE_W}_Z{BASE_Z}.csv")
    episode_df.to_csv(episode_path, index=False)
    print(f"  Saved: {episode_path}")

    save_summary_tables(summary_df, episode_df)

    plot_relaxation_histograms(episode_df)
    plot_relaxation_cdf(episode_df)
    plot_conditioning_boxplot(episode_df)

    # -------------------------------
    # NEW: Threshold recovery plot
    # -------------------------------
    scatter_with_fit(
        episode_df["min_depth_from_mean"],
        episode_df["relax_to_threshold"],
        "Minimum entropy depth during event, $\\mu_i - H_{min}$",
        "Recovery time to threshold (days)",
        "Recovery Time vs Minimum Entropy Depth",
        os.path.join(RELAX_DIR, "Fig_7A_MinEntropyDepth_vs_ThresholdRecovery.png"),
        color=COLOR_MAIN,
    )

    # Existing: Mean recovery plot
    scatter_with_fit(
        episode_df["min_depth_from_mean"],
        episode_df["relax_to_mean"],
        "Minimum entropy depth during event, $\\mu_i - H_{min}$",
        "Recovery time to mean (days)",
        "Recovery Time vs Minimum Entropy Depth",
        os.path.join(RELAX_DIR, "Fig_7_MinEntropyDepth_vs_Recovery.png"),
        color=COLOR_MAIN,
    )

    scatter_with_fit(
        episode_df["joint_count_at_entry"],
        episode_df["relax_to_mean"],
        "Joint count at entry",
        "Recovery time to mean (days)",
        "Joint Count vs Recovery Time",
        os.path.join(RELAX_DIR, "Appendix_Fig_A2_JointCount_vs_Recovery.png"),
        color=COLOR_GRAY,
    )

    scatter_with_fit(
        episode_df["index_entropy_at_entry"],
        episode_df["relax_to_mean"],
        "Index entropy at entry",
        "Recovery time to mean (days)",
        "Index Entropy vs Recovery Time",
        os.path.join(RELAX_DIR, "Appendix_Fig_A3_IndexEntropy_vs_Recovery.png"),
        color=COLOR_GREEN,
    )

    scatter_with_fit(
        episode_df["cum_return_to_min_entropy"],
        episode_df["relax_to_mean"],
        "Cumulative return to minimum-entropy point",
        "Recovery time to mean (days)",
        "Price-Based Depth vs Recovery Time",
        os.path.join(RELAX_DIR, "Appendix_Fig_A4_PriceDepth_vs_Recovery.png"),
        color=COLOR_PURPLE,
    )

    print(f"\nAll relaxation outputs saved to {RELAX_DIR}")
if __name__ == "__main__":
    main()