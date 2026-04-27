"""Tests for universe-level signal generation."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signals import (
    build_forward_return_matrices,
    build_signal_matrices,
    run_signal_generation_pipeline,
)


def test_reversal_and_momentum_formulas_are_correct() -> None:
    """Reversal and momentum signals should match the defined log-return formulas."""
    adj_close = _make_price_matrix([100.0, 110.0, 121.0, 133.1, 146.41, 161.051])

    signals = build_signal_matrices(adj_close=adj_close)

    date = pd.Timestamp("2024-01-06")
    ret_1d = math.log(161.051 / 146.41)
    ret_5d = math.log(161.051 / 100.0)
    assert signals["reversal_1d"].loc[date, "VHM"] == pytest_approx(-ret_1d)
    assert signals["momentum_5d"].loc[date, "VHM"] == pytest_approx(ret_5d)


def test_rolling_gap_and_volume_normalizers_are_shifted() -> None:
    """Gap and volume z-scores should use rolling statistics shifted by one day."""
    dates = pd.date_range("2024-01-01", periods=80, freq="D")
    close_values = np.linspace(100.0, 140.0, len(dates))
    open_values = close_values * np.exp(np.linspace(-0.02, 0.02, len(dates)))
    volume_values = np.exp(np.linspace(10.0, 11.0, len(dates)))

    adj_close = pd.DataFrame(
        {"date": dates, "VHM": close_values, "VIC": close_values * 1.1}
    )
    open_prices = pd.DataFrame(
        {"date": dates, "VHM": open_values, "VIC": open_values * 1.1}
    )
    close_prices = pd.DataFrame(
        {"date": dates, "VHM": close_values, "VIC": close_values * 1.1}
    )
    volume = pd.DataFrame(
        {"date": dates, "VHM": volume_values, "VIC": volume_values * 1.2}
    )

    signals = build_signal_matrices(
        adj_close=adj_close,
        open_prices=open_prices,
        close_prices=close_prices,
        volume=volume,
    )

    index = 70
    date = dates[index]
    gap_series = np.log(
        open_prices.set_index("date") / close_prices.set_index("date").shift(1)
    )
    expected_gap_std = gap_series["VHM"].iloc[index - 60 : index].std(ddof=1)
    expected_gap = gap_series.loc[date, "VHM"]
    assert signals["gap_z"].loc[date, "VHM"] == pytest_approx(
        expected_gap / expected_gap_std
    )

    log_volume = np.log(volume.set_index("date"))
    expected_volume_mean = log_volume["VHM"].iloc[index - 60 : index].mean()
    expected_volume_std = log_volume["VHM"].iloc[index - 60 : index].std(ddof=1)
    expected_volume_z = (
        log_volume.loc[date, "VHM"] - expected_volume_mean
    ) / expected_volume_std
    assert signals["volume_z"].loc[date, "VHM"] == pytest_approx(expected_volume_z)


def test_forward_returns_are_aligned_to_t_plus_h() -> None:
    """Forward returns should use P(t+h) / P(t), not any shifted alternative."""
    adj_close = _make_price_matrix([100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 112.0])

    forward = build_forward_return_matrices(adj_close=adj_close, horizons=(1, 5))

    date = pd.Timestamp("2024-01-02")
    assert forward[1].loc[date, "VHM"] == pytest_approx(math.log(104.0 / 102.0))
    assert forward[5].loc[date, "VHM"] == pytest_approx(math.log(112.0 / 102.0))
    assert forward[5].attrs["horizon"] == 5


def test_signal_generation_pipeline_writes_long_format_csv(tmp_path: Path) -> None:
    """The signal pipeline should persist a tidy long-format signal table."""
    processed_dir = tmp_path / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    adj_close = _make_price_matrix(np.linspace(100.0, 140.0, 90))
    open_prices = adj_close.copy()
    close_prices = adj_close.copy()
    volume = pd.DataFrame(
        {
            "date": adj_close["date"],
            "VHM": np.linspace(1_000_000, 1_200_000, len(adj_close)),
            "VIC": np.linspace(900_000, 1_100_000, len(adj_close)),
        }
    )
    adj_close.to_csv(processed_dir / "adj_close.csv", index=False)
    open_prices.to_csv(processed_dir / "open.csv", index=False)
    close_prices.to_csv(processed_dir / "close.csv", index=False)
    volume.to_csv(processed_dir / "volume.csv", index=False)

    result = run_signal_generation_pipeline(root=tmp_path)

    saved = pd.read_csv(result.signals_path)
    assert result.row_count == len(saved)
    assert result.signal_count == 6
    assert list(saved.columns) == ["date", "ticker", "signal", "value"]
    assert {"reversal_1d", "momentum_5d", "gap_z", "volume_z"}.issubset(
        set(saved["signal"])
    )


def _make_price_matrix(values: list[float] | np.ndarray) -> pd.DataFrame:
    """Build a simple two-ticker wide adjusted-close matrix."""
    dates = pd.date_range("2024-01-01", periods=len(values), freq="D")
    array = np.asarray(values, dtype="float64")
    return pd.DataFrame({"date": dates, "VHM": array, "VIC": array * 1.1})


def pytest_approx(value: float):
    """Local alias to keep assertions compact without importing pytest."""
    import pytest

    return pytest.approx(value)
