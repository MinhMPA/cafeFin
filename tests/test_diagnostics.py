"""Tests for diagnostics and report generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from cafefin.diagnostics import (
    build_cointegration_table,
    build_granger_tests_table,
    build_lagged_correlation_table,
    build_rolling_lagged_correlation_table,
    run_diagnostics_pipeline,
)
from cafefin.features import build_returns_frame
from cafefin.forecast import run_latest_forecast_pipeline


def make_leading_prices(periods: int = 620) -> pd.DataFrame:
    """Create synthetic prices where VHM tends to lead VIC by one day."""
    dates = pd.date_range("2021-01-04", periods=periods, freq="B")
    vhm_returns = [
        0.0015 + 0.0022 * math.sin(index / 11.0) + 0.0008 * ((index % 7) - 3)
        for index in range(periods)
    ]
    vic_returns = [0.0008]
    for index in range(1, periods):
        vic_returns.append(
            0.0004
            + 0.58 * vhm_returns[index - 1]
            + 0.12 * vic_returns[index - 1]
            + 0.0002 * ((index % 4) - 1.5)
        )

    vhm_prices = [100.0]
    vic_prices = [85.0]
    for index in range(1, periods):
        vhm_prices.append(vhm_prices[-1] * math.exp(vhm_returns[index]))
        vic_prices.append(vic_prices[-1] * math.exp(vic_returns[index]))

    return pd.DataFrame({"date": dates, "VHM": vhm_prices, "VIC": vic_prices})


def make_no_lag_prices(periods: int = 620) -> pd.DataFrame:
    """Create synthetic prices with contemporaneous co-movement but no stable lag."""
    dates = pd.date_range("2021-01-04", periods=periods, freq="B")
    shared_returns = [
        0.001 + 0.0015 * math.sin(index / 9.0) + 0.0006 * ((index % 5) - 2)
        for index in range(periods)
    ]
    vhm_prices = [100.0]
    vic_prices = [90.0]
    for index in range(1, periods):
        vhm_prices.append(vhm_prices[-1] * math.exp(shared_returns[index] + 0.0002))
        vic_prices.append(vic_prices[-1] * math.exp(shared_returns[index] - 0.0001))
    return pd.DataFrame({"date": dates, "VHM": vhm_prices, "VIC": vic_prices})


def test_leading_synthetic_data_produces_positive_best_lag() -> None:
    """If VHM leads VIC, the strongest lag should be positive."""
    returns = build_returns_frame(make_leading_prices())

    lagged = build_lagged_correlation_table(returns)

    strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
    assert int(strongest["lag"]) > 0


def test_no_lag_synthetic_data_produces_best_lag_near_zero() -> None:
    """Contemporaneous co-movement should not imply a strong off-zero lag."""
    returns = build_returns_frame(make_no_lag_prices())

    lagged = build_lagged_correlation_table(returns)

    strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
    assert abs(int(strongest["lag"])) <= 1


def test_rolling_lagged_correlation_table_has_expected_windows() -> None:
    """Rolling lag diagnostics should emit rows for supported windows when possible."""
    returns = build_returns_frame(make_leading_prices())

    rolling = build_rolling_lagged_correlation_table(returns, windows=(252, 504))

    assert set(rolling["window"].unique()) == {252, 504}
    assert {"date", "window", "best_lag", "best_correlation", "n_obs"}.issubset(
        rolling.columns
    )


def test_granger_output_table_has_expected_columns() -> None:
    """Granger results should expose the expected columns for reporting."""
    returns = build_returns_frame(make_leading_prices())

    granger = build_granger_tests_table(returns)

    assert {
        "direction",
        "lag",
        "test",
        "test_statistic",
        "p_value",
        "n_obs",
        "status",
    }.issubset(granger.columns)


def test_cointegration_table_includes_static_beta() -> None:
    """Cointegration diagnostics should include the static hedge ratio estimate."""
    prices = make_leading_prices()
    log_prices = pd.DataFrame(
        {
            "date": prices["date"],
            "log_vhm": prices["VHM"].map(math.log),
            "log_vic": prices["VIC"].map(math.log),
        }
    )

    cointegration = build_cointegration_table(log_prices)

    assert "beta" in cointegration.columns
    assert "intercept" in cointegration.columns


def test_run_diagnostics_pipeline_writes_expected_outputs(tmp_path: Path) -> None:
    """Diagnostics pipeline should persist all requested artifacts."""
    root = tmp_path
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True)
    make_leading_prices().to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        json.dumps(
            {
                "source": "vnstock",
                "provenance": "vnstock",
                "warnings": [
                    "close was used as adj_close for VHM because vnstock did not provide adjusted close."
                ],
            }
        )
    )

    result = run_diagnostics_pipeline(root=root, tickers=("VHM", "VIC"))

    paths = (
        result.lagged_correlation_path,
        result.rolling_lagged_correlation_path,
        result.granger_tests_path,
        result.cointegration_path,
        result.spread_diagnostics_path,
        result.rolling_correlation_summary_path,
        result.lagged_correlation_figure_path,
        result.rolling_best_lag_figure_path,
        result.spread_zscore_figure_path,
        result.rolling_correlation_figure_path,
        result.report_path,
    )
    for path in paths:
        assert path.exists()

    report = result.report_path.read_text().lower()
    assert "lead-lag interpretation:" in report
    assert "no trading recommendation" in report
    assert "close was used as adj_close" in report


def test_forecast_uses_diagnostics_artifact_when_present(tmp_path: Path) -> None:
    """Forecast report should surface the diagnostics interpretation when available."""
    root = tmp_path
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True)
    make_leading_prices().to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        '{"data_provenance": "synthetic_test"}'
    )

    diagnostics_dir = root / "outputs" / "reports"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    (diagnostics_dir / "diagnostics.md").write_text(
        "# Diagnostics Report\n\n- Lead-lag interpretation: strongest full-sample lag is k=1, consistent with VHM leading VIC by one trading day, but rolling diagnostics show weak stability.\n"
    )

    result = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))
    report = result.report_path.read_text()

    assert "Lead-lag interpretation: strongest full-sample lag is k=1" in report
