from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


# ============================================================
# Configuration
# ============================================================

@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    position_fraction: float = 0.02          # 2% of current equity per trade
    cost_rate_roundtrip: float = 0.0015      # 0.15% total round-trip cost
    threshold: float = -0.02                 # mean reversion threshold on yesterday return
    exclude_friday_signals: bool = True
    max_positions: int = 10
    max_drawdown: float = 0.10               # 10% kill switch


# ============================================================
# Data loading / preparation
# ============================================================

def load_data(path: str) -> pd.DataFrame:
    """
    Load a long-format dataset.

    Expected minimum columns:
    - date
    - ticker
    - close

    Optional but useful:
    - open

    Supported formats: .parquet, .csv
    """
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    elif path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        raise ValueError("Unsupported file format. Use .parquet or .csv")

    required = {"date", "ticker", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)
    return df

def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))

    return rsi


def prepare_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add close-to-close daily returns and previous-day returns.
    Signal for day t will be based on prev_ret_1d at day t.
    """
    out = df.sort_values(["ticker", "date"]).copy()

    if "ret_1d" not in out.columns:
        out["ret_1d"] = out.groupby("ticker")["close"].pct_change()

    out["prev_ret_1d"] = out.groupby("ticker")["ret_1d"].shift(1)
    out["weekday"] = out["date"].dt.weekday  # Monday=0 ... Friday=4

    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


# ============================================================
# Signal generation
# ============================================================

def build_mean_reversion_signal(
    df: pd.DataFrame,
    threshold: float = -0.02,
    exclude_friday_signals: bool = True,
) -> pd.DataFrame:
    """
    Simple long-only mean reversion rule:
    - if yesterday's return < threshold, go long today

    Notes:
    - signal[t] uses prev_ret_1d[t], which is known at the end of t-1
    - pnl is applied on ret_1d[t], i.e. next daily bar exposure
    """
    out = prepare_returns(df)

    out["signal"] = (out["prev_ret_1d"] < threshold).astype(int)
    out.loc[out["prev_ret_1d"].isna(), "signal"] = 0

    if exclude_friday_signals:
        out.loc[out["weekday"] == 4, "signal"] = 0

    return out

def build_rsi_signal(
    df: pd.DataFrame,
    window: int = 14,
    threshold: float = 30,
) -> pd.DataFrame:
    out = df.sort_values(["ticker", "date"]).copy()

    out["ret_1d"] = out.groupby("ticker")["close"].pct_change()

    out["rsi"] = out.groupby("ticker")["close"].transform(
        lambda x: compute_rsi(x, window)
    )

    out["prev_rsi"] = out.groupby("ticker")["rsi"].shift(1)
    out["signal"] = (out["prev_rsi"] < threshold).astype(int)
    out.loc[out["prev_rsi"].isna(), "signal"] = 0

    return out

def build_rsi_cross_sectional_signal(
    df: pd.DataFrame,
    window: int = 14,
    worst_frac: float = 0.10,
) -> pd.DataFrame:
    out = df.sort_values(["ticker", "date"]).copy()

    out["ret_1d"] = out.groupby("ticker")["close"].pct_change()

    out["rsi"] = out.groupby("ticker")["close"].transform(
        lambda x: compute_rsi(x, window)
    )

    out["prev_rsi"] = out.groupby("ticker")["rsi"].shift(1)
    out["rsi_rank"] = out.groupby("date")["prev_rsi"].rank(pct=True)

    out["signal"] = (out["rsi_rank"] <= worst_frac).astype(int)
    out.loc[out["prev_rsi"].isna(), "signal"] = 0

    return out

def build_combined_signal(
    df: pd.DataFrame,
    threshold: float = -0.02,
    rsi_window: int = 14,
    rsi_threshold: float = 30,
    exclude_friday_signals: bool = True,
) -> pd.DataFrame:
    out = df.sort_values(["ticker", "date"]).copy()

    out["ret_1d"] = out.groupby("ticker")["close"].pct_change()
    out["prev_ret_1d"] = out.groupby("ticker")["ret_1d"].shift(1)

    out["rsi"] = out.groupby("ticker")["close"].transform(
        lambda x: compute_rsi(x, rsi_window)
    )
    out["prev_rsi"] = out.groupby("ticker")["rsi"].shift(1)

    out["signal"] = (
        (out["prev_ret_1d"] < threshold) &
        (out["prev_rsi"] < rsi_threshold)
    ).astype(int)

    out.loc[out["prev_ret_1d"].isna() | out["prev_rsi"].isna(), "signal"] = 0

    if exclude_friday_signals:
        out["weekday"] = out["date"].dt.weekday
        out.loc[out["weekday"] == 4, "signal"] = 0

    return out

# ============================================================
# Risk management
# ============================================================

def apply_position_limit(
    df: pd.DataFrame,
    max_positions: int = 10,
    ranking_col: str = "prev_ret_1d",
) -> pd.DataFrame:
    out = df.copy()

    def _limit_day(group: pd.DataFrame) -> pd.DataFrame:
        group = group.copy()
        active = group[group["signal"] == 1].copy()

        if len(active) <= max_positions:
            return group

        keep_idx = active.nsmallest(max_positions, ranking_col).index
        group["signal"] = 0
        group.loc[keep_idx, "signal"] = 1
        return group

    pieces = []
    for date_value, group in out.groupby("date", sort=False):
        limited = _limit_day(group)
        limited["date"] = date_value
        pieces.append(limited)

    out = pd.concat(pieces, ignore_index=True)
    return out


def apply_drawdown_kill_switch(
    df: pd.DataFrame,
    daily_equity: pd.DataFrame,
    max_drawdown: float = 0.10,
) -> pd.DataFrame:
    """
    After the first date where drawdown breaches max_drawdown,
    disable all subsequent signals.
    """
    out = df.copy()
    eq = daily_equity.copy().sort_values("date")

    eq["equity_peak"] = eq["equity"].cummax()
    eq["drawdown"] = (eq["equity"] - eq["equity_peak"]) / eq["equity_peak"]

    breach = eq[eq["drawdown"] <= -max_drawdown]
    if breach.empty:
        return out

    stop_date = breach.iloc[0]["date"]
    out.loc[out["date"] >= stop_date, "signal"] = 0
    return out


def apply_risk_management(
    df: pd.DataFrame,
    daily_equity: Optional[pd.DataFrame] = None,
    max_positions: int = 10,
    max_drawdown: float = 0.10,
) -> pd.DataFrame:
    out = apply_position_limit(df, max_positions=max_positions)

    if daily_equity is not None:
        out = apply_drawdown_kill_switch(
            out,
            daily_equity=daily_equity,
            max_drawdown=max_drawdown,
        )

    return out


# ============================================================
# Backtest engine
# ============================================================

def run_backtest(
    df: pd.DataFrame,
    initial_capital: float = 100_000.0,
    position_fraction: float = 0.02,
    cost_rate_roundtrip: float = 0.0015,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Simple daily backtest on long-format data.

    Assumptions:
    - signal[t] is decided using information available at end of t-1
    - gross return realized on ret_1d[t]
    - one-day holding, round-trip cost applied on each active signal
    - notional per trade = position_fraction * current equity

    Returns:
    - trades_df: one row per active trade-day
    - daily_df: one row per date with equity curve and daily stats
    """
    data = df.sort_values(["date", "ticker"]).copy()

    required = {"date", "ticker", "signal", "ret_1d"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns for backtest: {sorted(missing)}")

    equity = float(initial_capital)
    trades_records = []
    daily_records = []

    for current_date, day in data.groupby("date", sort=True):
        day = day.copy()
        active = day[(day["signal"] == 1) & day["ret_1d"].notna()].copy()

        n_trades = len(active)
        if n_trades == 0:
            daily_records.append(
                {
                    "date": current_date,
                    "n_trades": 0,
                    "gross_pnl": 0.0,
                    "costs": 0.0,
                    "net_pnl": 0.0,
                    "daily_return": 0.0,
                    "equity": equity,
                }
            )
            continue

        position_notional = equity * position_fraction
        active["position_notional"] = position_notional
        active["gross_pnl"] = active["position_notional"] * active["ret_1d"]
        active["costs"] = active["position_notional"] * cost_rate_roundtrip
        active["net_pnl"] = active["gross_pnl"] - active["costs"]
        active["net_return_on_notional"] = active["net_pnl"] / active["position_notional"]

        gross_pnl = float(active["gross_pnl"].sum())
        costs = float(active["costs"].sum())
        net_pnl = float(active["net_pnl"].sum())
        equity_before = equity
        equity = equity + net_pnl
        daily_return = net_pnl / equity_before if equity_before != 0 else 0.0

        for _, row in active.iterrows():
            trades_records.append(
                {
                    "date": current_date,
                    "ticker": row["ticker"],
                    "prev_ret_1d": row.get("prev_ret_1d", np.nan),
                    "ret_1d": row["ret_1d"],
                    "position_notional": row["position_notional"],
                    "gross_pnl": row["gross_pnl"],
                    "costs": row["costs"],
                    "net_pnl": row["net_pnl"],
                    "net_return_on_notional": row["net_return_on_notional"],
                }
            )

        daily_records.append(
            {
                "date": current_date,
                "n_trades": n_trades,
                "gross_pnl": gross_pnl,
                "costs": costs,
                "net_pnl": net_pnl,
                "daily_return": daily_return,
                "equity": equity,
            }
        )

    trades_df = pd.DataFrame(trades_records)
    daily_df = pd.DataFrame(daily_records)

    if not daily_df.empty:
        daily_df["equity_peak"] = daily_df["equity"].cummax()
        daily_df["drawdown"] = (daily_df["equity"] - daily_df["equity_peak"]) / daily_df["equity_peak"]

    return trades_df, daily_df


# ============================================================
# Metrics
# ============================================================

def compute_metrics(
    trades_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    initial_capital: float,
) -> dict:
    if daily_df.empty:
        return {
            "n_trades": 0,
            "win_rate": np.nan,
            "avg_trade_net_pct": np.nan,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": np.nan,
            "avg_daily_return_pct": np.nan,
        }

    n_trades = int(len(trades_df))
    if n_trades > 0:
        win_rate = float((trades_df["net_pnl"] > 0).mean())
        avg_trade_net_pct = float(trades_df["net_return_on_notional"].mean() * 100)
        gross_profit = float(trades_df.loc[trades_df["net_pnl"] > 0, "net_pnl"].sum())
        gross_loss = float(-trades_df.loc[trades_df["net_pnl"] < 0, "net_pnl"].sum())
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else np.nan
    else:
        win_rate = np.nan
        avg_trade_net_pct = np.nan
        profit_factor = np.nan

    final_equity = float(daily_df["equity"].iloc[-1])
    total_return_pct = (final_equity / initial_capital - 1.0) * 100
    max_drawdown_pct = float(daily_df["drawdown"].min() * 100) if "drawdown" in daily_df else 0.0
    avg_daily_return_pct = float(daily_df["daily_return"].mean() * 100)

    return {
        "n_trades": n_trades,
        "win_rate": win_rate,
        "avg_trade_net_pct": avg_trade_net_pct,
        "total_return_pct": total_return_pct,
        "max_drawdown_pct": max_drawdown_pct,
        "profit_factor": profit_factor,
        "avg_daily_return_pct": avg_daily_return_pct,
    }


def print_metrics(title: str, metrics: dict) -> None:
    print(f"\n=== {title} ===")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:>22}: {value:>10.4f}")
        else:
            print(f"{key:>22}: {value}")


# ============================================================
# Main workflow
# ============================================================

def main(data_path: str) -> None:
    print(">>> MAIN STARTED <<<")
    cfg = BacktestConfig()

    # 1) Load data
    df = load_data(data_path)

    # 2) Select strategy
    strategy_name = "combined"
    # alternative:
    # "mean_reversion"
    # "rsi_simple"
    # "rsi_cross_sectional"
    # "combined"

    if strategy_name == "mean_reversion":
        df_signal = build_mean_reversion_signal(
            df,
            threshold=cfg.threshold,
            exclude_friday_signals=cfg.exclude_friday_signals,
        )
        base_label = "BASE MEAN REVERSION"
        risk_label = "MEAN REVERSION + RISK"
        file_tag = "mean_reversion"

    elif strategy_name == "rsi_simple":
        df_signal = build_rsi_signal(
            df,
            window=14,
            threshold=30,
        )
        base_label = "BASE RSI SIMPLE"
        risk_label = "RSI SIMPLE + RISK"
        file_tag = "rsi_simple"

    elif strategy_name == "rsi_cross_sectional":
        df_signal = build_rsi_cross_sectional_signal(
            df,
            window=14,
            worst_frac=0.10,
        )
        base_label = "BASE RSI CROSS-SECTIONAL"
        risk_label = "RSI CROSS-SECTIONAL + RISK"
        file_tag = "rsi_cross_sectional"
    elif strategy_name == "combined":
        df_signal = build_combined_signal(
            df,
            threshold=cfg.threshold,
            rsi_window=14,
            rsi_threshold=30,
            exclude_friday_signals=cfg.exclude_friday_signals,
        )
        base_label = "BASE COMBINED"
        risk_label = "COMBINED + RISK"
        file_tag = "combined"
    else:
        raise ValueError(f"Unknown strategy_name: {strategy_name}")

    active_signals = df_signal.loc[df_signal["signal"] == 1, ["date", "ticker", "signal"]]

    print("\n=== SIGNAL DEBUG ===")
    print("Signals:", len(active_signals))
    print("\nSignals by ticker:")
    print(active_signals["ticker"].value_counts().head(10))

    print("\nRandom sample of active signals:")
    print(active_signals.sample(min(10, len(active_signals)), random_state=42).sort_values(["date", "ticker"]))    

    # 3) Base backtest (no extra risk layer)
    trades_base, daily_base = run_backtest(
        df_signal,
        initial_capital=cfg.initial_capital,
        position_fraction=cfg.position_fraction,
        cost_rate_roundtrip=cfg.cost_rate_roundtrip,
    )
    metrics_base = compute_metrics(trades_base, daily_base, cfg.initial_capital)

    # 4) Apply risk management
    df_risk = apply_risk_management(
        df_signal,
        daily_equity=daily_base[["date", "equity"]],
        max_positions=cfg.max_positions,
        max_drawdown=cfg.max_drawdown,
    )

    # 5) Backtest again with risk layer
    trades_risk, daily_risk = run_backtest(
        df_risk,
        initial_capital=cfg.initial_capital,
        position_fraction=cfg.position_fraction,
        cost_rate_roundtrip=cfg.cost_rate_roundtrip,
    )
    metrics_risk = compute_metrics(trades_risk, daily_risk, cfg.initial_capital)

    # 6) Print summary
    print_metrics(base_label, metrics_base)
    print_metrics(risk_label, metrics_risk)

    # 7) Save outputs for inspection
    trades_base.to_csv(f"trades_{file_tag}_base.csv", index=False)
    daily_base.to_csv(f"daily_{file_tag}_base.csv", index=False)
    trades_risk.to_csv(f"trades_{file_tag}_risk.csv", index=False)
    daily_risk.to_csv(f"daily_{file_tag}_risk.csv", index=False)

    print(
        f"\nSaved: trades_{file_tag}_base.csv, daily_{file_tag}_base.csv, "
        f"trades_{file_tag}_risk.csv, daily_{file_tag}_risk.csv"
    )
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quant gym - simple mean reversion backtest")
    parser.add_argument("data_path", help="Path to long-format dataset (.parquet or .csv)")
    args = parser.parse_args()
    main(args.data_path)