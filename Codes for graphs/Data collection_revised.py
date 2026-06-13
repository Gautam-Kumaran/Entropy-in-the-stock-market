import os
import time
import pandas as pd
import yfinance as yf

OUT_DIR = "./Datasets/IT_25Y"
os.makedirs(OUT_DIR, exist_ok=True)

TICKERS = {
    "INFY": "INFY.NS",
    "WIPRO": "WIPRO.NS",
    "HCLTECH": "HCLTECH.NS",
    "TCS": "TCS.NS",
    "TECHM": "TECHM.NS",
    "MPHASIS": "MPHASIS.NS",
    "COFORGE": "COFORGE.NS",
    "ZENSAR": "ZENSARTECH.NS",
    "CYIENT": "CYIENT.NS",
    "SONATA": "SONATSOFTW.NS",
    "BIRLASOFT": "BSOFT.NS",
    "OFSS": "OFSS.NS",
    "TATAELXSI": "TATAELXSI.NS",
    "RAMCOSYS": "RAMCOSYS.NS",
    "NIFTY_IT": "^CNXIT",
}

SUMMARY_FILE = os.path.join(OUT_DIR, "coverage_summary.csv")


def normalize_download(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize yfinance output to a simple Date / Price dataframe.
    Handles both normal and MultiIndex columns.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["Date", "Price"])

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()

    price_col = None
    for candidate in ["Adj Close", "Close"]:
        if candidate in df.columns:
            price_col = candidate
            break

    if price_col is None:
        return pd.DataFrame(columns=["Date", "Price"])

    out = df[["Date", price_col]].copy()
    out.rename(columns={price_col: "Price"}, inplace=True)

    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    out["Price"] = pd.to_numeric(out["Price"], errors="coerce")
    out = out.dropna(subset=["Date", "Price"]).sort_values("Date").reset_index(drop=True)
    return out


def download_one(name: str, ticker: str, pause_sec: float = 1.0) -> dict:
    """
    Download one ticker and save it as OUT_DIR/<NAME>.csv
    Returns metadata for coverage summary.
    """
    print(f"Downloading {name} ({ticker})...")

    try:
        raw = yf.download(
            ticker,
            period="max",
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    except Exception as exc:
        print(f"  Failed: {exc}")
        return {
            "Stock": name,
            "Yahoo_Ticker": ticker,
            "Rows": 0,
            "Start_Date": None,
            "End_Date": None,
            "Status": f"FAILED: {exc}",
        }

    df = normalize_download(raw)

    if df.empty:
        print("  No data returned.")
        return {
            "Stock": name,
            "Yahoo_Ticker": ticker,
            "Rows": 0,
            "Start_Date": None,
            "End_Date": None,
            "Status": "FAILED: empty download",
        }

    out_path = os.path.join(OUT_DIR, f"{name}.csv")
    df.to_csv(out_path, index=False)

    start_date = df["Date"].min().date().isoformat()
    end_date = df["Date"].max().date().isoformat()

    print(f"  Saved: {out_path}")
    print(f"  Coverage: {start_date} -> {end_date} | Rows: {len(df)}")

    time.sleep(pause_sec)

    return {
        "Stock": name,
        "Yahoo_Ticker": ticker,
        "Rows": len(df),
        "Start_Date": start_date,
        "End_Date": end_date,
        "Status": "OK",
    }


def save_summary(summary: pd.DataFrame) -> None:
    """
    Save the download coverage summary used later in the thesis appendix.
    """
    summary = summary.sort_values(["Status", "Stock"]).reset_index(drop=True)
    summary.to_csv(SUMMARY_FILE, index=False)
    print(f"\nCoverage summary saved to: {SUMMARY_FILE}")

    ok = summary[summary["Status"] == "OK"].copy()
    if not ok.empty:
        print("\nCoverage summary (successful downloads):")
        print(ok.to_string(index=False))


def main():
    results = []

    for name, ticker in TICKERS.items():
        meta = download_one(name, ticker)
        results.append(meta)

    summary = pd.DataFrame(results)
    save_summary(summary)

    failed = summary[summary["Status"] != "OK"]
    if not failed.empty:
        print("\nThese tickers failed and may need symbol correction:")
        print(failed[["Stock", "Yahoo_Ticker", "Status"]].to_string(index=False))


if __name__ == "__main__":
    main()
