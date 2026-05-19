"""Rank latest signals and convert them into ticker-level actions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from data_fetch import TICKERS


def run_rank_signals(root: str | Path = ".") -> pd.DataFrame:
    root_path = Path(root)
    results_dir = root_path / "results"
    latest_path = results_dir / "latest_features.csv"
    if not latest_path.exists():
        raise FileNotFoundError("Run features.py before rank_signals.py")
    try:
        latest = pd.read_csv(latest_path)
    except EmptyDataError:
        latest = pd.DataFrame()
    if latest.empty:
        empty = pd.DataFrame()
        empty.to_csv(results_dir / "latest_rankings.csv", index=False)
        return empty

    ranked = latest[latest["ticker"].isin(TICKERS)].copy()
    ranked["score"] = (
        _z(ranked["risk_adjusted_momentum_20d"]) * 0.35
        + _z(ranked["relative_strength_20d_vs_vnindex"]) * 0.25
        + _z(ranked["macd_hist"]) * 0.15
        - _z(ranked["realized_vol_20d"]) * 0.15
        - _z(ranked["max_drawdown_20d"].abs()) * 0.10
    )
    ranked["action"] = ranked.apply(_action, axis=1)
    ranked["max_position"] = ranked["realized_vol_20d"].apply(_max_position)
    ranked = ranked.sort_values("score", ascending=False)
    ranked.to_csv(results_dir / "latest_rankings.csv", index=False)
    return ranked


def _z(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    std = values.std(ddof=0)
    if not std or np.isnan(std):
        return values * 0.0
    return (values - values.mean()) / std


def _action(row: pd.Series) -> str:
    if not bool(row.get("liquidity_filter", False)):
        return "Avoid"
    market = str(row.get("market_regime", "unknown"))
    if market == "bearish" and row.get("distance_ma_20d", -1) < 0:
        return "Avoid"
    if row.get("score", 0) > 0.6 and row.get("distance_ma_20d", 0) > 0:
        return "Buy"
    if row.get("score", 0) > 0.0 and row.get("return_20d", 0) > -0.03:
        return "Hold"
    if row.get("rsi_14", 50) < 35 and market != "bearish":
        return "Watchlist only"
    if row.get("return_20d", 0) < -0.05 or row.get("distance_ma_50d", 0) < -0.05:
        return "Reduce"
    return "Watchlist only"


def _max_position(vol: float) -> float:
    if pd.isna(vol):
        return 0.0
    if vol <= 0.25:
        return 0.35
    if vol <= 0.40:
        return 0.25
    if vol <= 0.60:
        return 0.15
    return 0.10


if __name__ == "__main__":
    run_rank_signals()
