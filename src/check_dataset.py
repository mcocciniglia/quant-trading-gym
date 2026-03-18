from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE / "data" / "processed" / "prices_with_returns.parquet"

def main():
    print("=== CONTROLLO DATASET ===")

    df = pd.read_parquet(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    print(f"Righe totali: {len(df)}")
    print(f"Ticker unici: {df['ticker'].nunique()}")
    print("Colonne:", list(df.columns))

    print("\nValori nulli per colonna:")
    print(df.isna().sum())

    print("\nRange date:")
    print(df["date"].min(), "->", df["date"].max())

    print("\nPrime 5 righe:")
    print(df.head())

    print("\nRendimenti più estremi:")
    print(df[["date", "ticker", "return"]].sort_values("return").head(10))
    print(df[["date", "ticker", "return"]].sort_values("return", ascending=False).head(10))

    extreme = df[df["return"].abs() > 0.30]
    print(f"\nRighe con |return| > 30%: {len(extreme)}")
    if not extreme.empty:
        print(extreme[["date", "ticker", "return"]].head(20))

    print("=== FINE CONTROLLO ===")

if __name__ == "__main__":
    main()