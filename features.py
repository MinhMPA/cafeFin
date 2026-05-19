"""Feature engineering for the 2026-05-19 Vietnam equity study."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_fetch import INDEX_TICKER, TICKERS


def run_features(root: str | Path = ".") -> pd.DataFrame:
    root_path = Path(root)
    prices = pd.read_csv(root_path / "data" / "clean" / "clean_prices.csv", parse_dates=["date"])
    results_dir = root_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    if prices.empty:
        empty = pd.DataFrame(
            columns=[
                "date",
                "ticker",
                "return_5d",
                "return_10d",
                "return_20d",
                "return_60d",
                "distance_ma_20d",
                "distance_ma_50d",
                "macd",
                "macd_signal",
                "macd_hist",
                "vol_adjusted_momentum_20d",
                "rsi_14",
                "bollinger_z_20d",
                "short_term_reversal",
                "realized_vol_10d",
                "realized_vol_20d",
                "atr_14",
                "max_drawdown_20d",
                "max_drawdown_60d",
                "avg_volume_20d",
                "avg_traded_value_20d",
                "volume_vs_avg_20d",
                "liquidity_filter",
                "market_regime",
                "relative_strength_20d_vs_vnindex",
            ]
        )
        empty.to_csv(results_dir / "latest_features.csv", index=False)
        return empty

    features = build_feature_history(prices)
    features.to_csv(results_dir / "feature_history.csv", index=False)
    latest = (
        features.sort_values(["ticker", "date"])
        .groupby("ticker", as_index=False)
        .tail(1)
        .sort_values("ticker")
    )
    latest.to_csv(results_dir / "latest_features.csv", index=False)
    return latest


def build_feature_history(prices: pd.DataFrame) -> pd.DataFrame:
    work = prices.copy()
    work["date"] = pd.to_datetime(work["date"])
    work = work.sort_values(["ticker", "date"])

    index_frame = _stock_features(work[work["ticker"] == INDEX_TICKER])
    index_market = _market_regime(index_frame)

    frames = []
    for ticker in TICKERS:
        ticker_frame = work[work["ticker"] == ticker]
        if ticker_frame.empty:
            continue
        features = _stock_features(ticker_frame)
        features = features.merge(index_market, on="date", how="left")
        features["relative_strength_20d_vs_vnindex"] = (
            features["return_20d"] - features["vnindex_return_20d"]
        )
        features["relative_strength_60d_vs_vnindex"] = (
            features["return_60d"] - features["vnindex_return_60d"]
        )
        features["risk_adjusted_momentum_20d"] = (
            features["return_20d"] / features["realized_vol_20d"].replace(0, np.nan)
        )
        frames.append(features)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _stock_features(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    data = frame.copy().sort_values("date")
    close = data["adj_close"].astype(float)
    raw_close = data["close"].astype(float)
    high = data["high"].astype(float)
    low = data["low"].astype(float)
    volume = data["volume"].astype(float)
    daily_return = close.pct_change()
    log_return = np.log(close).diff()

    for window in (5, 10, 20, 60):
        data[f"return_{window}d"] = close.pct_change(window)
    for window in (20, 50):
        ma = close.rolling(window).mean()
        data[f"distance_ma_{window}d"] = close / ma - 1.0
        data[f"high_{window}d"] = close.rolling(window).max()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    data["vol_adjusted_momentum_20d"] = (
        data["return_20d"] / log_return.rolling(20).std().replace(0, np.nan)
    )
    data["rsi_14"] = _rsi(close, 14)
    rolling_mean = close.rolling(20).mean()
    rolling_std = close.rolling(20).std()
    data["bollinger_z_20d"] = (close - rolling_mean) / rolling_std.replace(0, np.nan)
    data["short_term_reversal"] = -daily_return

    for window in (10, 20):
        data[f"realized_vol_{window}d"] = log_return.rolling(window).std() * np.sqrt(252)
    data["atr_14"] = _atr(high, low, raw_close, 14)
    for window in (20, 60):
        data[f"max_drawdown_{window}d"] = _rolling_max_drawdown(close, window)

    data["avg_volume_20d"] = volume.rolling(20).mean()
    traded_value = volume * raw_close * 1000.0
    data["avg_traded_value_20d"] = traded_value.rolling(20).mean()
    data["volume_vs_avg_20d"] = volume / data["avg_volume_20d"].replace(0, np.nan)
    data["liquidity_filter"] = (
        (data["avg_volume_20d"] > 50_000) & (data["avg_traded_value_20d"] > 1_000_000_000)
    )
    data["breakout_20d"] = close > data["high_20d"].shift(1)
    data["breakout_50d"] = close > data["high_50d"].shift(1)
    data["volume_confirmed_breakout"] = (
        (data["breakout_20d"] | data["breakout_50d"]) & (data["volume_vs_avg_20d"] >= 1.2)
    )
    return data


def _market_regime(index_features: pd.DataFrame) -> pd.DataFrame:
    if index_features.empty:
        return pd.DataFrame(
            columns=[
                "date",
                "vnindex_return_20d",
                "vnindex_return_60d",
                "vnindex_above_ma50",
                "vnindex_realized_vol_20d",
                "market_regime",
            ]
        )
    data = index_features.copy()
    data["vnindex_return_20d"] = data["return_20d"]
    data["vnindex_return_60d"] = data["return_60d"]
    data["vnindex_above_ma50"] = data["distance_ma_50d"] > 0
    data["vnindex_realized_vol_20d"] = data["realized_vol_20d"]
    data["market_regime"] = np.select(
        [
            data["vnindex_above_ma50"] & (data["vnindex_return_20d"] > 0),
            (~data["vnindex_above_ma50"]) & (data["vnindex_return_20d"] < 0),
        ],
        ["bullish", "bearish"],
        default="sideways",
    )
    return data.loc[
        :,
        [
            "date",
            "vnindex_return_20d",
            "vnindex_return_60d",
            "vnindex_above_ma50",
            "vnindex_realized_vol_20d",
            "market_regime",
        ],
    ]


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    true_range = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return true_range.rolling(window).mean()


def _rolling_max_drawdown(close: pd.Series, window: int) -> pd.Series:
    def drawdown(values: np.ndarray) -> float:
        peaks = np.maximum.accumulate(values)
        return float(np.min(values / peaks - 1.0))

    return close.rolling(window).apply(drawdown, raw=True)


if __name__ == "__main__":
    run_features()
