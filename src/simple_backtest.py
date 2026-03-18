from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE / "data" / "processed" / "prices_with_returns.parquet"
OUTPUT_FILE = BASE / "reports" / "simple_backtest_results.csv"

INITIAL_CAPITAL = 100000.0
POSITION_SIZE_PCT = 0.02
TRADE_COST_PCT = 0.0015  # 0.15%

def main():
    df = pd.read_parquet(INPUT_FILE)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    price_col = "adj_close" if "adj_close" in df.columns else "close"

    # Segnale costruito usando solo info note a fine giornata t-1
    # Se return di ieri < 0, allora entro oggi e tengo per oggi
    df["signal"] = (df.groupby("ticker")["return"].shift(1) < 0).astype(int)

    # Rendimento lordo della giornata se sono dentro oggi
    df["gross_pnl_pct"] = df["signal"] * df["return"]

    # Costo applicato solo nei giorni in cui entro
    # qui il modello è volutamente semplice: un costo per trade/giornata di ingresso
    df["trade_cost_pct"] = df["signal"] * TRADE_COST_PCT

    # capitale allocato per singola operazione
    df["allocated_capital"] = INITIAL_CAPITAL * POSITION_SIZE_PCT

    # pnl monetario
    df["gross_pnl"] = df["allocated_capital"] * df["gross_pnl_pct"]
    df["trade_cost"] = df["allocated_capital"] * df["trade_cost_pct"]
    df["net_pnl"] = df["gross_pnl"] - df["trade_cost"]

    # aggregazione giornaliera di tutte le operazioni
    daily = df.groupby("date", as_index=False).agg(
        trades=("signal", "sum"),
        gross_pnl=("gross_pnl", "sum"),
        trade_cost=("trade_cost", "sum"),
        net_pnl=("net_pnl", "sum"),
    )

    daily["capital"] = INITIAL_CAPITAL + daily["net_pnl"].cumsum()
    daily["daily_return_on_equity"] = daily["net_pnl"] / INITIAL_CAPITAL

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT_FILE, index=False)

    print("=== BACKTEST MINIMO ===")
    print(daily.head(10))
    print(f"\nCapitale finale: {daily['capital'].iloc[-1]:.2f}")
    print(f"PnL totale: {daily['net_pnl'].sum():.2f}")
    print(f"Giorni con trade: {(daily['trades'] > 0).sum()}")
    print(f"Trade complessivi: {daily['trades'].sum()}")
    print(f"Risultato salvato in: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()