from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE / "data" / "processed" / "prices_daily.parquet"
OUTPUT_PARQUET = BASE / "data" / "processed" / "prices_with_returns.parquet"
OUTPUT_CSV = BASE / "data" / "processed" / "prices_with_returns.csv"


def main():
    print("=== CALCOLO RENDIMENTI ===")
    print(f"Leggo: {INPUT_FILE}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File non trovato: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    price_col = "adj_close" if "adj_close" in df.columns else "close"
    print(f"Uso la colonna prezzo: {price_col}")

    df["return"] = df.groupby("ticker")[price_col].pct_change()

    print("Prime righe con return prima della pulizia:")
    print(df.head(10))

    df = df.dropna(subset=["return"]).reset_index(drop=True)

    df.to_parquet(OUTPUT_PARQUET, index=False)
    df.to_csv(OUTPUT_CSV, index=False)

    print("Dataset con rendimenti pronto.")
    print(df.head(10))
    print(f"Righe finali: {len(df)}")
    print(f"Ticker unici: {df['ticker'].nunique()}")
    print(f"Salvato in: {OUTPUT_PARQUET}")
    print(f"Salvato in: {OUTPUT_CSV}")
    print("=== FINE ===")


if __name__ == "__main__":
    main()