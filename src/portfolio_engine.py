from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE / "data" / "processed" / "prices_with_returns.parquet"
REPORTS_DIR = BASE / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_DAILY = REPORTS_DIR / "random_backtest_daily.csv"
OUTPUT_TRADES = REPORTS_DIR / "random_backtest_trades.csv"

INITIAL_CAPITAL = 100000.0
POSITION_SIZE_PCT = 0.02
TRADE_COST_PCT = 0.0015      # 0.15%
ENTRY_PROBABILITY = 0.05     # 5%
RANDOM_SEED = 42


def main():
    print("=== PORTFOLIO ENGINE: RANDOM BASELINE ===")
    print(f"Leggo: {INPUT_FILE}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File non trovato: {INPUT_FILE}")

    df = pd.read_parquet(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    rng = np.random.default_rng(RANDOM_SEED)

    # Segnale casuale: baseline senza edge
    df["signal"] = (rng.random(len(df)) < ENTRY_PROBABILITY).astype(int)

    # Capitale allocato fisso per trade
    allocated_capital = INITIAL_CAPITAL * POSITION_SIZE_PCT
    df["allocated_capital"] = np.where(df["signal"] == 1, allocated_capital, 0.0)

    # Rendimento lordo e costi
    df["gross_pnl"] = df["allocated_capital"] * df["return"]
    df["trade_cost"] = np.where(df["signal"] == 1, df["allocated_capital"] * TRADE_COST_PCT, 0.0)
    df["net_pnl"] = df["gross_pnl"] - df["trade_cost"]

    # Salva trade-level
    trades = df[df["signal"] == 1].copy()
    trades.to_csv(OUTPUT_TRADES, index=False)

    # Aggregazione giornaliera
    daily = df.groupby("date", as_index=False).agg(
        trades=("signal", "sum"),
        gross_pnl=("gross_pnl", "sum"),
        trade_cost=("trade_cost", "sum"),
        net_pnl=("net_pnl", "sum"),
    )

    daily["capital_start"] = INITIAL_CAPITAL + daily["net_pnl"].cumsum().shift(1).fillna(0.0)
    daily["capital_end"] = INITIAL_CAPITAL + daily["net_pnl"].cumsum()
    daily["daily_return_on_equity"] = daily["net_pnl"] / daily["capital_start"]

    # Metriche cumulative
    daily["equity_curve"] = daily["capital_end"]
    daily["cum_max"] = daily["equity_curve"].cummax()
    daily["drawdown"] = (daily["equity_curve"] / daily["cum_max"]) - 1.0

    daily.to_csv(OUTPUT_DAILY, index=False)

    print("\nPrime righe giornaliere:")
    print(daily.head(10))

    print("\n=== RISULTATI ===")
    print(f"Capitale iniziale: {INITIAL_CAPITAL:,.2f}")
    print(f"Capitale finale:   {daily['capital_end'].iloc[-1]:,.2f}")
    print(f"PnL totale:        {daily['net_pnl'].sum():,.2f}")
    print(f"Trade complessivi: {int(daily['trades'].sum())}")
    print(f"Giorni con trade:  {int((daily['trades'] > 0).sum())}")
    print(f"Max drawdown:      {daily['drawdown'].min():.2%}")
    print(f"\nSalvato trade-level in: {OUTPUT_TRADES}")
    print(f"Salvato daily-level in: {OUTPUT_DAILY}")
    print("=== FINE ===")


if __name__ == "__main__":
    main()