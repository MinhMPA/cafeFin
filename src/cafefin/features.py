"""Feature engineering for lead-lag analysis from adjusted close prices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cafefin._pair import (
    beta_col,
    build_log_price_columns,
    lag_col,
    log_col,
    return_col,
    serialize_dates,
    vol_col,
)

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")
LAG_RANGE: range = range(1, 11)
VOL_WINDOWS: tuple[int, int, int] = (5, 20, 60)
RELATION_WINDOWS: tuple[int, int, int] = (20, 60, 120)
SPREAD_BETA_WINDOW = 60
SPREAD_ZSCORE_WINDOW = 60


@dataclass(frozen=True)
class FeaturePipelineResult:
    """Summary of persisted feature-engineering outputs."""

    returns_path: Path
    features_path: Path
    row_count: int


def load_adj_close_prices(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Load wide adjusted close prices from the processed data directory."""
    path = Path(root) / "data" / "processed" / "adj_close.csv"
    prices = pd.read_csv(path, parse_dates=["date"])

    expected = {"date", *tickers}
    missing_columns = expected.difference(prices.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Adjusted close input is missing required columns: {missing}")

    normalized = prices.loc[:, ["date", *tickers]].copy()
    normalized = normalized.sort_values("date", ignore_index=True)
    if normalized["date"].duplicated().any():
        raise ValueError("Adjusted close input contains duplicate dates.")
    return normalized


def build_returns_frame(
    prices: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Compute daily log returns for a ticker pair."""
    validated = _validate_price_frame(prices, tickers)
    log_prices = build_log_price_columns(validated, tickers)

    t1, t2 = tickers
    returns = pd.DataFrame(
        {
            "date": validated["date"],
            return_col(t1): log_prices[log_col(t1)].diff(),
            return_col(t2): log_prices[log_col(t2)].diff(),
        }
    )
    return returns


def build_feature_frame(
    prices: pd.DataFrame,
    returns: pd.DataFrame | None = None,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Build rolling lead-lag features from wide adjusted close prices."""
    t1, t2 = tickers
    validated_prices = _validate_price_frame(prices, tickers)
    validated_returns = (
        returns
        if returns is not None
        else build_returns_frame(validated_prices, tickers)
    )
    ret_cols = ["date", return_col(t1), return_col(t2)]
    validated_returns = validated_returns.loc[:, ret_cols].copy()

    features = build_log_price_columns(validated_prices, tickers)
    features.insert(0, "date", validated_prices["date"])

    rc1 = return_col(t1)
    rc2 = return_col(t2)

    for lag in LAG_RANGE:
        features[lag_col(t1, lag)] = validated_returns[rc1].shift(lag)
        features[lag_col(t2, lag)] = validated_returns[rc2].shift(lag)

    for window in VOL_WINDOWS:
        features[vol_col(t1, window)] = validated_returns[rc1].rolling(window).std()
        features[vol_col(t2, window)] = validated_returns[rc2].rolling(window).std()

    for window in RELATION_WINDOWS:
        corr = validated_returns[rc1].rolling(window).corr(validated_returns[rc2])
        features[f"corr_{window}"] = corr

        cov_12 = validated_returns[rc1].rolling(window).cov(validated_returns[rc2])
        var_2 = validated_returns[rc2].rolling(window).var()
        var_1 = validated_returns[rc1].rolling(window).var()

        features[beta_col(t1, t2, window)] = cov_12 / var_2
        features[beta_col(t2, t1, window)] = cov_12 / var_1

    spread_column = f"spread_{SPREAD_BETA_WINDOW}"
    b_col = beta_col(t1, t2, SPREAD_BETA_WINDOW)
    zscore_column = f"spread_zscore_{SPREAD_ZSCORE_WINDOW}"

    features[spread_column] = (
        features[log_col(t1)] - features[b_col] * features[log_col(t2)]
    )

    rolling_mean = features[spread_column].rolling(SPREAD_ZSCORE_WINDOW).mean()
    rolling_std = features[spread_column].rolling(SPREAD_ZSCORE_WINDOW).std()
    features[zscore_column] = (features[spread_column] - rolling_mean) / rolling_std
    return features


def write_feature_outputs(
    returns: pd.DataFrame,
    features: pd.DataFrame,
    *,
    root: str | Path = ".",
) -> tuple[Path, Path]:
    """Write returns and engineered features to the processed data directory."""
    processed_dir = Path(root) / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    returns_path = processed_dir / "returns.csv"
    features_path = processed_dir / "features.csv"

    serialize_dates(returns).to_csv(returns_path, index=False)
    serialize_dates(features).to_csv(features_path, index=False)
    return returns_path, features_path


def run_feature_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> FeaturePipelineResult:
    """Load adjusted closes, engineer features, and persist the outputs."""
    prices = load_adj_close_prices(root=root, tickers=tickers)
    returns = build_returns_frame(prices, tickers)
    features = build_feature_frame(prices, returns, tickers)
    returns_path, features_path = write_feature_outputs(returns, features, root=root)
    return FeaturePipelineResult(
        returns_path=returns_path,
        features_path=features_path,
        row_count=len(prices),
    )


def prepare_lead_lag_features(
    prices: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Prepare the full feature frame from wide adjusted close prices."""
    returns = build_returns_frame(prices, tickers)
    return build_feature_frame(prices, returns, tickers)


def _validate_price_frame(
    prices: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Normalize and validate the wide adjusted close input frame."""
    expected = {"date", *tickers}
    missing_columns = expected.difference(prices.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Price frame is missing required columns: {missing}")

    validated = prices.loc[:, ["date", *tickers]].copy()
    validated["date"] = pd.to_datetime(validated["date"])
    validated = validated.sort_values("date", ignore_index=True)
    if validated["date"].duplicated().any():
        raise ValueError("Price frame contains duplicate dates.")
    return validated


__all__ = [
    "FeaturePipelineResult",
    "build_feature_frame",
    "build_returns_frame",
    "load_adj_close_prices",
    "prepare_lead_lag_features",
    "run_feature_pipeline",
    "write_feature_outputs",
]
