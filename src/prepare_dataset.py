from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW_FILE = BASE / "data" / "raw" / "prices_raw.parquet"
PROCESSED_DIR = BASE / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def flatten_yfinance_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.columns, pd.MultiIndex):
        raise ValueError("Formato inatteso: attese colonne MultiIndex.")

    level0 = list(df.columns.get_level_values(0).unique())
    level1 = list(df.columns.get_level_values(1).unique())

    print("Livello 0 colonne:", level0)
    print("Livello 1 colonne:", level1)

    price_fields = {"Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"}

    frames = []

    # Caso A: livello 0 = Price, livello 1 = Ticker
    if any(x in price_fields for x in level0):
        tickers = df.columns.get_level_values(1).unique()

        for ticker in tickers:
            tmp = df.xs(ticker, axis=1, level=1).copy()
            tmp = tmp.reset_index()
            tmp["ticker"] = ticker
            tmp.columns = [str(c).strip().lower().replace(" ", "_") for c in tmp.columns]
            frames.append(tmp)

    # Caso B: livello 0 = Ticker, livello 1 = Price
    elif any(x in price_fields for x in level1):
        tickers = df.columns.get_level_values(0).unique()

        for ticker in tickers:
            tmp = df[ticker].copy()
            tmp = tmp.reset_index()
            tmp["ticker"] = ticker
            tmp.columns = [str(c).strip().lower().replace(" ", "_") for c in tmp.columns]
            frames.append(tmp)

    else:
        raise ValueError("Non riesco a riconoscere la struttura MultiIndex delle colonne.")

    out = pd.concat(frames, ignore_index=True)
    return out


def main():
    print("=== PREPARAZIONE DATASET ===")
    print(f"Leggo: {RAW_FILE}")

    if not RAW_FILE.exists():
        raise FileNotFoundError(f"File raw non trovato: {RAW_FILE}")

    df = pd.read_parquet(RAW_FILE)
    prices = flatten_yfinance_dataframe(df)

    print("Prime righe dopo flatten:")
    print(prices.head())

    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["ticker", "date"])
    prices = prices.drop_duplicates(["ticker", "date"])

    wanted_cols = [
        "date", "ticker",
        "open", "high", "low", "close", "adj_close", "volume"
    ]
    existing_cols = [c for c in wanted_cols if c in prices.columns]
    prices = prices[existing_cols]

    prices = prices.dropna(subset=["date", "ticker"])
    prices = prices.reset_index(drop=True)

    out_parquet = PROCESSED_DIR / "prices_daily.parquet"
    out_csv = PROCESSED_DIR / "prices_daily.csv"

    prices.to_parquet(out_parquet, index=False)
    prices.to_csv(out_csv, index=False)

    print("Dataset pronto.")
    print(prices.head(10))
    print(f"Righe: {len(prices)}")
    print(f"Ticker unici: {prices['ticker'].nunique()}")
    print(f"Salvato in: {out_parquet}")
    print(f"Salvato in: {out_csv}")
    print("=== FINE ===")


if __name__ == "__main__":
    main()