import os
import pandas as pd
import numpy as np

OUT_DIR = "./Datasets/IT_25Y"


def preprocess_price_csv(path: str, out_suffix: str = "_clean.csv") -> str:
    """
    Preprocess price CSVs for entropy and relaxation analysis.

    Expected input columns:
    - Date
    - Price

    Steps:
    - Validates file and required columns
    - Standardizes Date and Price
    - Sorts chronologically
    - Computes log returns
    - Removes extreme outliers using a 10-sigma filter
    - Creates binary Symbol column:
        1 = Return > 0
        0 = Return <= 0
    - Saves cleaned file as *_clean.csv
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    required = {"Date", "Price"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}. Found: {list(df.columns)}")

    df = df[["Date", "Price"]].copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Price"] = (
        df["Price"]
        .astype(str)
        .str.strip()
        .str.replace('"', "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    df.dropna(subset=["Date", "Price"], inplace=True)
    df.sort_values("Date", inplace=True)
    df.drop_duplicates(subset=["Date"], keep="last", inplace=True)
    df.reset_index(drop=True, inplace=True)

    df["Return"] = np.log(df["Price"] / df["Price"].shift(1))
    df.dropna(subset=["Return"], inplace=True)

    ret_mu = df["Return"].mean()
    ret_std = df["Return"].std()

    if pd.notna(ret_std) and ret_std > 0:
        outlier_mask = np.abs(df["Return"] - ret_mu) <= (10 * ret_std)
        initial_len = len(df)
        df = df[outlier_mask].copy()

        removed = initial_len - len(df)
        if removed > 0:
            print(f"   [Cleaned] Removed {removed} outlier rows from {os.path.basename(path)}")

    df["Symbol"] = (df["Return"] > 0).astype(int)

    out = path.replace(".csv", out_suffix)
    df.to_csv(out, index=False)

    print(
        f"Saved clean: {out} | "
        f"Rows: {len(df)} | "
        f"Start: {df['Date'].min().date()} | "
        f"End: {df['Date'].max().date()}"
    )
    return out


def preprocess_many(file_paths):
    outputs = []
    for p in file_paths:
        try:
            outputs.append(preprocess_price_csv(p))
        except Exception as exc:
            print(f"[ERROR] Processing {p} failed: {exc}")
    return outputs


def main():
    files = [
        "INFY.csv",
        "WIPRO.csv",
        "HCLTECH.csv",
        "TCS.csv",
        "TECHM.csv",
        "MPHASIS.csv",
        "COFORGE.csv",
        "ZENSAR.csv",
        "CYIENT.csv",
        "SONATA.csv",
        "BIRLASOFT.csv",
        "OFSS.csv",
        "TATAELXSI.csv",
        "RAMCOSYS.csv",
        "NIFTY_IT.csv",
    ]
    full_paths = [os.path.join(OUT_DIR, f) for f in files]

    print("Starting preprocessing pipeline for long-horizon IT dataset...")
    clean_files = preprocess_many(full_paths)

    print("\nAll files cleaned and symbolic sequences generated.")
    print(f"Total successfully processed: {len(clean_files)}")


if __name__ == "__main__":
    main()
