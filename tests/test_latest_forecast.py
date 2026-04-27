"""Tests for the latest daily forecast report."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from cafefin.cli import app
from cafefin.forecast import run_latest_forecast_pipeline

runner = CliRunner()


def make_forecast_prices(periods: int = 180) -> pd.DataFrame:
    """Create synthetic adjusted close prices with a mild lead-lag structure."""
    vic_returns = []
    for index in range(periods):
        vic_returns.append(
            0.0012 + 0.0007 * math.sin(index / 6.0) + 0.0003 * ((index % 5) - 2)
        )

    vhm_returns = [0.0]
    for index in range(1, periods):
        vhm_returns.append(
            0.0004 + 0.6 * vic_returns[index - 1] + 0.1 * vhm_returns[index - 1]
        )

    vic_prices = [80.0]
    vhm_prices = [100.0]
    for index in range(1, periods):
        vic_prices.append(vic_prices[-1] * math.exp(vic_returns[index]))
        vhm_prices.append(vhm_prices[-1] * math.exp(vhm_returns[index]))

    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=periods, freq="D"),
            "VHM": vhm_prices,
            "VIC": vic_prices,
        }
    )


def test_latest_forecast_price_reconstruction_is_correct(tmp_path: Path) -> None:
    """Predicted prices should equal latest_close * exp(predicted_log_return)."""
    root = tmp_path
    _write_adj_close(root)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    for _, row in result.forecast_frame.iterrows():
        expected = row["latest_close"] * math.exp(row["predicted_log_return"])
        assert row["predicted_price"] == pytest_approx(expected)


def test_prediction_intervals_are_ordered_correctly(tmp_path: Path) -> None:
    """Prediction intervals should be nested around the point forecast."""
    root = tmp_path
    _write_adj_close(root)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    for _, row in result.forecast_frame.iterrows():
        assert (
            row["lower_95"]
            <= row["lower_80"]
            <= row["predicted_price"]
            <= row["upper_80"]
            <= row["upper_95"]
        )


def test_both_ticker_intervals_are_non_degenerate_with_nonzero_volatility(
    tmp_path: Path,
) -> None:
    """Nonzero historical volatility should produce non-degenerate intervals."""
    root = tmp_path
    _write_adj_close(root)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    for _, row in result.forecast_frame.iterrows():
        assert row["upper_80"] > row["lower_80"]
        assert row["upper_95"] > row["lower_95"]


def test_forecast_command_runs_on_synthetic_small_dataset(tmp_path: Path) -> None:
    """The CLI should generate forecast outputs from local processed data only."""
    root = tmp_path
    _write_adj_close(root)

    result = runner.invoke(
        app, ["forecast", "--root", str(root), "--tickers", "VHM", "VIC"]
    )

    assert result.exit_code == 0
    assert "Latest forecast table" in result.stdout
    assert (root / "outputs" / "forecasts" / "latest_forecast.csv").exists()
    assert (root / "outputs" / "reports" / "latest_forecast.md").exists()


def test_forecast_pipeline_does_not_require_network_access(
    tmp_path: Path, monkeypatch
) -> None:
    """Forecast generation should never call the fetch/downloader path."""
    root = tmp_path
    _write_adj_close(root)

    def fail_download(*args: object, **kwargs: object) -> object:
        raise AssertionError("network access should not be used in forecast tests")

    monkeypatch.setattr("cafefin.data.download_yahoo_prices", fail_download)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    assert result.forecast_path.exists()
    assert result.report_path.exists()


def test_intervals_are_computed_in_return_space_not_price_delta_space(
    tmp_path: Path,
) -> None:
    """Interval endpoints should correspond to exp-transformed return offsets."""
    root = tmp_path
    _write_adj_close(root)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    for _, row in result.forecast_frame.iterrows():
        lower_80_return_offset = math.log(row["lower_80"] / row["latest_close"])
        upper_80_return_offset = math.log(row["upper_80"] / row["latest_close"])
        assert (
            lower_80_return_offset
            < row["predicted_log_return"]
            < upper_80_return_offset
        )
        assert (row["predicted_price"] - row["lower_80"]) != pytest_approx(
            row["upper_80"] - row["predicted_price"]
        )


def test_zero_volatility_dataset_emits_clear_uncertainty_warning(
    tmp_path: Path,
) -> None:
    """Zero-volatility inputs should report uncertainty limitations explicitly."""
    root = tmp_path
    _write_zero_vol_adj_close(root)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    report_text = result.report_path.read_text().lower()
    assert "uncertainty warning" in report_text
    assert "historical volatility was unavailable or zero" in report_text


def test_forecast_report_states_data_provenance_if_available(tmp_path: Path) -> None:
    """Report and CSV should surface provenance rather than assuming real data."""
    root = tmp_path
    _write_adj_close(root, provenance="synthetic_test")

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))
    report_text = result.report_path.read_text().lower()

    assert "data provenance: synthetic_test" in report_text
    assert set(result.forecast_frame["data_provenance"]) == {"synthetic_test"}


def test_naive_zero_fallback_works_if_var_fit_fails(
    tmp_path: Path, monkeypatch
) -> None:
    """If VAR cannot be fitted, the latest forecast should fall back to naive zero."""
    root = tmp_path
    _write_adj_close(root)

    def fail_fit(self, training_returns: pd.DataFrame) -> object:  # noqa: ANN001
        raise ValueError("VAR unavailable")

    monkeypatch.setattr("cafefin.forecast.VARReturnModel.fit", fail_fit)

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))

    assert result.model_used == "naive_zero"
    assert result.forecast_frame["predicted_log_return"].tolist() == [0.0, 0.0]
    assert "naive_zero" in result.report_path.read_text().lower()


def _write_adj_close(root: Path, provenance: str = "synthetic_test") -> None:
    """Write synthetic adjusted close data to the processed path."""
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    make_forecast_prices().to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        f'{{"data_provenance": "{provenance}"}}'
    )


def _write_zero_vol_adj_close(root: Path) -> None:
    """Write a constant-price dataset to test uncertainty fallbacks."""
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=90, freq="D"),
            "VHM": [100.0] * 90,
            "VIC": [80.0] * 90,
        }
    )
    frame.to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        '{"data_provenance": "synthetic_test"}'
    )


def pytest_approx(value: float) -> object:
    """Small local helper to keep tests readable without importing pytest."""
    import pytest

    return pytest.approx(value)
