"""Tests for feature engineering from processed adjusted closes."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pandas.testing as pdt

from cafefin.features import (
    build_feature_frame,
    build_returns_frame,
    load_adj_close_prices,
    run_feature_pipeline,
)


def make_small_adj_close_frame() -> pd.DataFrame:
    """Create a compact price frame for exact formula checks."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-06"]
            ),
            "VHM": [100.0, 110.0, 121.0, 118.58, 124.6558],
            "VIC": [50.0, 52.5, 51.45, 54.0225, 56.723625],
        }
    )


def make_large_adj_close_frame(periods: int = 140) -> pd.DataFrame:
    """Create a long price frame with non-constant returns for rolling tests."""
    dates = pd.date_range("2024-01-02", periods=periods, freq="D")

    vhm_prices = [100.0]
    vic_prices = [80.0]
    for index in range(1, periods):
        vic_return = 0.0015 + 0.00025 * (index % 5) - 0.0001 * (index % 2)
        vhm_return = 0.0012 + 0.00018 * (index % 7) + 0.35 * vic_return
        vhm_prices.append(vhm_prices[-1] * math.exp(vhm_return))
        vic_prices.append(vic_prices[-1] * math.exp(vic_return))

    return pd.DataFrame({"date": dates, "VHM": vhm_prices, "VIC": vic_prices})


def test_log_return_formula_is_correct() -> None:
    """Daily log returns should equal log(price_t / price_t-1)."""
    prices = make_small_adj_close_frame()

    returns = build_returns_frame(prices)

    assert pd.isna(returns.loc[0, "ret_vhm"])
    assert returns.loc[1, "ret_vhm"] == pytest_approx(math.log(110.0 / 100.0))
    assert returns.loc[2, "ret_vhm"] == pytest_approx(math.log(121.0 / 110.0))
    assert returns.loc[1, "ret_vic"] == pytest_approx(math.log(52.5 / 50.0))


def test_lagged_returns_are_aligned_correctly() -> None:
    """Lagged return columns should reference strictly earlier return rows."""
    prices = make_small_adj_close_frame()
    returns = build_returns_frame(prices)

    features = build_feature_frame(prices, returns)

    assert features.loc[3, "vhm_ret_lag_1"] == pytest_approx(returns.loc[2, "ret_vhm"])
    assert features.loc[4, "vhm_ret_lag_2"] == pytest_approx(returns.loc[2, "ret_vhm"])
    assert features.loc[4, "vic_ret_lag_1"] == pytest_approx(returns.loc[3, "ret_vic"])


def test_rolling_features_do_not_use_future_data() -> None:
    """Changing the final observation must not alter earlier feature rows."""
    prices = make_large_adj_close_frame()
    returns = build_returns_frame(prices)
    features = build_feature_frame(prices, returns)

    updated = prices.copy()
    updated.loc[updated.index[-1], "VHM"] = updated.loc[updated.index[-1], "VHM"] * 1.5
    updated.loc[updated.index[-1], "VIC"] = updated.loc[updated.index[-1], "VIC"] * 0.7

    updated_returns = build_returns_frame(updated)
    updated_features = build_feature_frame(updated, updated_returns)

    pdt.assert_frame_equal(returns.iloc[:-1], updated_returns.iloc[:-1])
    pdt.assert_frame_equal(features.iloc[:-1], updated_features.iloc[:-1])


def test_spread_zscore_uses_trailing_window_not_full_sample() -> None:
    """Spread z-scores should be computed from a rolling 60-day window."""
    prices = make_large_adj_close_frame()
    returns = build_returns_frame(prices)
    features = build_feature_frame(prices, returns)

    valid_positions = features.index[features["spread_zscore_60"].notna()].tolist()
    target_position = valid_positions[-1]

    spread = features["spread_60"]
    window = spread.iloc[target_position - 59 : target_position + 1]
    expected = (spread.iloc[target_position] - window.mean()) / window.std()
    full_sample = (
        spread.iloc[target_position] - spread.dropna().mean()
    ) / spread.dropna().std()

    assert features.loc[target_position, "spread_zscore_60"] == pytest_approx(expected)
    assert abs(features.loc[target_position, "spread_zscore_60"] - full_sample) > 1e-6


def test_run_feature_pipeline_writes_returns_and_features(tmp_path: Path) -> None:
    """Pipeline should read adj_close.csv and persist both output files."""
    root = tmp_path
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True)
    make_large_adj_close_frame().to_csv(processed_dir / "adj_close.csv", index=False)

    result = run_feature_pipeline(root=root)
    loaded_prices = load_adj_close_prices(root=root)

    assert result.returns_path == processed_dir / "returns.csv"
    assert result.features_path == processed_dir / "features.csv"
    assert result.returns_path.exists()
    assert result.features_path.exists()
    assert result.row_count == len(loaded_prices)

    returns_frame = pd.read_csv(result.returns_path)
    features_frame = pd.read_csv(result.features_path)
    assert list(returns_frame.columns) == ["date", "ret_vhm", "ret_vic"]
    assert "log_vhm" in features_frame.columns
    assert "log_vic" in features_frame.columns
    assert "corr_120" in features_frame.columns
    assert "beta_vhm_on_vic_60" in features_frame.columns
    assert "spread_60" in features_frame.columns
    assert "spread_zscore_60" in features_frame.columns
    assert returns_frame["date"].tolist() == sorted(returns_frame["date"].tolist())
    assert features_frame["date"].tolist() == sorted(features_frame["date"].tolist())


def pytest_approx(value: float) -> object:
    """Small local helper to keep tests readable without importing pytest."""
    import pytest

    return pytest.approx(value)
