from pathlib import Path
import pandas as pd
import yfinance as yf

BASE = Path(__file__).resolve().parent.parent
UNIVERSE_FILE = BASE / "data" / "universe" / "largecap.csv"
RAW_DIR = BASE / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

START_DATE = "2018-01-01"
END_DATE = "2026-01-01"


def main():
    tickers = pd.read_csv(UNIVERSE_FILE)["ticker"].dropna().astype(str).tolist()

    print(f"Scarico dati per {len(tickers)} ticker...")
    print("Ticker:", ", ".join(tickers))

    data = yf.download(
        tickers=tickers,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False,
        actions=True,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    if data.empty:
        raise ValueError("Nessun dato scaricato. Controlla connessione o ticker.")

    out_file = RAW_DIR / "prices_raw.parquet"
    data.to_parquet(out_file)

    print(f"Dati salvati in: {out_file}")
    print("Prime righe:")
    print(data.head())


if __name__ == "__main__":
    main()