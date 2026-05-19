"""Walk-forward candidate strategy tests for the 2026-05-19 study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_fetch import TICKERS
from features import build_feature_history

HOLDING_PERIODS = (5, 10, 20, 21)
COSTS = (0.001, 0.002, 0.003, 0.005)


def run_backtests(root: str | Path = ".") -> pd.DataFrame:
    root_path = Path(root)
    prices = pd.read_csv(root_path / "data" / "clean" / "clean_prices.csv", parse_dates=["date"])
    results_dir = root_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    if prices.empty:
        empty = pd.DataFrame()
        empty.to_csv(results_dir / "backtest_metrics.csv", index=False)
        return empty

    features = build_feature_history(prices)
    close = (
        prices[prices["ticker"].isin(TICKERS)]
        .pivot(index="date", columns="ticker", values="adj_close")
        .sort_index()
    )
    daily_returns = close.pct_change()
    rows = []
    trade_rows = []
    for strategy in (
        "relative_momentum",
        "mean_reversion",
        "breakout",
        "defensive_allocation",
        "cash_preserving",
    ):
        for holding_period in HOLDING_PERIODS:
            trades = _generate_trades(features, close, strategy, holding_period)
            for cost in COSTS:
                metrics, evaluated = _evaluate_trades(
                    trades,
                    daily_returns,
                    strategy=strategy,
                    holding_period=holding_period,
                    cost=cost,
                )
                rows.append(metrics)
                if cost == 0.002 and holding_period in (5, 10, 20, 21):
                    trade_rows.extend(evaluated)

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(results_dir / "backtest_metrics.csv", index=False)
    pd.DataFrame(trade_rows).to_csv(results_dir / "backtest_trades_base_cost.csv", index=False)
    return metrics_frame


def _generate_trades(
    features: pd.DataFrame,
    close: pd.DataFrame,
    strategy: str,
    holding_period: int,
) -> list[dict[str, object]]:
    trades: list[dict[str, object]] = []
    dates = sorted(features["date"].dropna().unique())
    for start_pos in range(60, len(dates), holding_period):
        date = dates[start_pos]
        if date not in close.index:
            continue
        date_features = features[features["date"] == date].set_index("ticker")
        available = [ticker for ticker in TICKERS if ticker in date_features.index]
        if not available:
            continue
        eligible = date_features.loc[available].copy()
        eligible = eligible[eligible["liquidity_filter"].fillna(False)]
        if eligible.empty:
            selected: list[str] = []
        else:
            selected = _select(strategy, eligible)
        exit_index = close.index.searchsorted(date) + holding_period
        if exit_index >= len(close.index):
            continue
        exit_date = close.index[exit_index]
        trades.append(
            {
                "date": date,
                "exit_date": exit_date,
                "strategy": strategy,
                "holding_period": holding_period,
                "selected": selected,
                "market_regime": str(date_features["market_regime"].dropna().iloc[0])
                if "market_regime" in date_features and date_features["market_regime"].notna().any()
                else "unknown",
                "vnindex_above_ma50": bool(date_features["vnindex_above_ma50"].dropna().iloc[0])
                if "vnindex_above_ma50" in date_features and date_features["vnindex_above_ma50"].notna().any()
                else False,
            }
        )
    return trades


def _select(strategy: str, eligible: pd.DataFrame) -> list[str]:
    market_bearish = (eligible["market_regime"] == "bearish").any()
    if strategy == "relative_momentum":
        candidates = eligible[
            (eligible["distance_ma_20d"] > 0)
            & (eligible["risk_adjusted_momentum_20d"] > 0)
            & (eligible["relative_strength_20d_vs_vnindex"] > 0)
        ]
        return candidates.sort_values("risk_adjusted_momentum_20d", ascending=False).head(2).index.tolist()
    if strategy == "mean_reversion":
        if market_bearish:
            return []
        candidates = eligible[(eligible["rsi_14"] < 35) | (eligible["bollinger_z_20d"] < -1.5)]
        return candidates.sort_values("bollinger_z_20d").head(2).index.tolist()
    if strategy == "breakout":
        candidates = eligible[
            eligible["volume_confirmed_breakout"].fillna(False)
            & (eligible["distance_ma_50d"] > 0)
        ]
        return candidates.sort_values("volume_vs_avg_20d", ascending=False).head(2).index.tolist()
    if strategy == "defensive_allocation":
        if market_bearish:
            return []
        candidates = eligible[(eligible["distance_ma_20d"] > -0.02) & (eligible["realized_vol_20d"] < 0.45)]
        return candidates.sort_values(["realized_vol_20d", "return_20d"], ascending=[True, False]).head(2).index.tolist()
    if strategy == "cash_preserving":
        candidates = eligible[
            (eligible["distance_ma_20d"] > 0)
            & (eligible["return_20d"] > 0)
            & (eligible["realized_vol_20d"] < 0.5)
            & (eligible["market_regime"] != "bearish")
        ]
        return candidates.sort_values("risk_adjusted_momentum_20d", ascending=False).head(1).index.tolist()
    raise ValueError(f"Unknown strategy: {strategy}")


def _evaluate_trades(
    trades: list[dict[str, object]],
    daily_returns: pd.DataFrame,
    *,
    strategy: str,
    holding_period: int,
    cost: float,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    evaluated: list[dict[str, object]] = []
    period_returns: list[float] = []
    daily_path: list[float] = []
    turnover = []
    previous = set()
    for trade in trades:
        selected = list(trade["selected"])
        current = set(selected)
        trade_turnover = 0.0 if not selected else 1.0 - len(previous & current) / max(len(current), 1)
        previous = current
        turnover.append(trade_turnover)
        if not selected:
            period_return = 0.0
            day_returns = pd.Series(0.0, index=daily_returns.loc[trade["date"] : trade["exit_date"]].index[1:])
        else:
            window = daily_returns.loc[trade["date"] : trade["exit_date"], selected].iloc[1:]
            day_returns = window.mean(axis=1).fillna(0.0)
            if not day_returns.empty:
                day_returns.iloc[0] -= cost * trade_turnover
                day_returns.iloc[-1] -= cost
            period_return = float((1.0 + day_returns).prod() - 1.0)
        daily_path.extend(day_returns.tolist())
        period_returns.append(period_return)
        evaluated.append(
            {
                **{k: v for k, v in trade.items() if k != "selected"},
                "selected": "|".join(selected),
                "cost_per_side": cost,
                "period_return": period_return,
                "turnover": trade_turnover,
            }
        )

    returns = pd.Series(period_returns, dtype="float64")
    daily = pd.Series(daily_path, dtype="float64")
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    total_return = float((1.0 + returns).prod() - 1.0) if not returns.empty else np.nan
    vol = float(daily.std() * np.sqrt(252)) if len(daily) > 1 else np.nan
    downside = daily[daily < 0].std() * np.sqrt(252) if (daily < 0).any() else np.nan
    sharpe = float((daily.mean() * 252) / vol) if vol and not np.isnan(vol) and vol > 0 else np.nan
    sortino = float((daily.mean() * 252) / downside) if downside and not np.isnan(downside) and downside > 0 else np.nan
    equity = (1.0 + daily).cumprod() if not daily.empty else pd.Series(dtype="float64")
    drawdown = equity / equity.cummax() - 1.0 if not equity.empty else pd.Series(dtype="float64")
    above = [row["period_return"] for row in evaluated if row["vnindex_above_ma50"]]
    below = [row["period_return"] for row in evaluated if not row["vnindex_above_ma50"]]
    return (
        {
            "strategy": strategy,
            "holding_period_trading_days": holding_period,
            "cost_per_side": cost,
            "n_trades": len(returns),
            "n_invested_trades": int(sum(bool(row["selected"]) for row in evaluated)),
            "total_return": total_return,
            "annualized_volatility": vol,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": float(drawdown.min()) if not drawdown.empty else np.nan,
            "hit_rate": float((returns > 0).mean()) if not returns.empty else np.nan,
            "average_win": float(wins.mean()) if not wins.empty else np.nan,
            "average_loss": float(losses.mean()) if not losses.empty else np.nan,
            "average_turnover": float(np.mean(turnover)) if turnover else np.nan,
            "worst_5d_loss": _worst_rolling_loss(daily, 5),
            "worst_10d_loss": _worst_rolling_loss(daily, 10),
            "mean_return_vnindex_above_ma50": float(np.mean(above)) if above else np.nan,
            "mean_return_vnindex_below_ma50": float(np.mean(below)) if below else np.nan,
        },
        evaluated,
    )


def _worst_rolling_loss(daily_returns: pd.Series, window: int) -> float:
    if len(daily_returns) < window:
        return np.nan
    compounded = daily_returns.rolling(window).apply(lambda x: np.prod(1 + x) - 1, raw=True)
    return float(compounded.min())


if __name__ == "__main__":
    run_backtests()
