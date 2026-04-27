"""Tests for the Typer command-line interface."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from cafefin.backtest import BacktestResult
from cafefin.cli import app
from cafefin.data import FetchResult
from cafefin.diagnostics import DiagnosticsResult
from cafefin.forecast import LatestForecastResult
from cafefin.gap_study import GapStudyResult
from cafefin.regime import RegimeAuditResult
from cafefin.signal_backtest import SignalBacktestResult
from cafefin.signal_monitor import SignalMonitorResult
from cafefin.signal_regime import SignalRegimeResult
from cafefin.signal_robustness import SignalRobustnessResult
from cafefin.signal_scan import SignalScanResult
from cafefin.spread_study import SpreadStudyResult
from cafefin.universe import UniverseFetchResult, UniverseTemplateResult

runner = CliRunner()


def test_cli_help_lists_all_commands() -> None:
    """The CLI should expose fetch and future workflow commands."""
    result = runner.invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "Let the market steep while you sip." in result.stdout
    assert "fetch" in result.stdout
    assert "diagnose" in result.stdout
    assert "backtest" in result.stdout
    assert "forecast" in result.stdout
    assert "gap-study" in result.stdout
    assert "spread-study" in result.stdout
    assert "universe-template" in result.stdout
    assert "fetch-universe" in result.stdout
    assert "signal-scan" in result.stdout
    assert "signal-backtest" in result.stdout
    assert "signal-robustness" in result.stdout
    assert "regime-audit" in result.stdout
    assert "signal-regime" in result.stdout
    assert "signal-monitor" in result.stdout


def test_universe_template_command_writes_summary(monkeypatch, tmp_path: Path) -> None:
    """Universe-template should print the output path and row count."""

    def fake_writer(**_: object) -> UniverseTemplateResult:
        return UniverseTemplateResult(
            output_path=tmp_path / "configs" / "vn30_universe.csv",
            row_count=10,
        )

    monkeypatch.setattr("cafefin.cli.write_universe_template", fake_writer)

    result = runner.invoke(
        app,
        [
            "universe-template",
            "--output",
            str(tmp_path / "configs" / "vn30_universe.csv"),
        ],
    )

    assert result.exit_code == 0
    assert "Universe template output" in result.stdout
    assert "Rows written: 10" in result.stdout


def test_fetch_universe_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Fetch-universe should print a concise summary from the pipeline result."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> UniverseFetchResult:
        return UniverseFetchResult(
            raw_path=tmp_path / "data" / "raw" / "universe_vnstock" / "prices.csv",
            raw_metadata_path=tmp_path
            / "data"
            / "raw"
            / "universe_vnstock"
            / "metadata.json",
            processed_dir=tmp_path / "data" / "processed" / "universe",
            processed_metadata_path=tmp_path
            / "data"
            / "processed"
            / "universe"
            / "metadata.json",
            raw_rows=200,
            processed_rows=100,
            valid_tickers=("VHM", "VIC"),
            failed_tickers=("HPG",),
            warnings=("close was used as adj_close for VHM.",),
            start_date=pd.Timestamp("2020-01-02"),
            end_date=pd.Timestamp("2020-06-30"),
            source="vnstock",
            provenance="vnstock",
        )

    monkeypatch.setattr("cafefin.cli.run_fetch_universe_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "fetch-universe",
            "--universe",
            str(universe_path),
            "--start",
            "2020-01-01",
            "--source",
            "vnstock",
            "--force",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Fetched 200 normalized universe rows" in result.stdout
    assert "Valid tickers: VHM, VIC" in result.stdout
    assert "Failed tickers: HPG" in result.stdout
    assert "Processed metadata output" in result.stdout


def test_signal_scan_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Signal-scan should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> SignalScanResult:
        return SignalScanResult(
            results_path=tmp_path / "outputs" / "tables" / "signal_scan_results.csv",
            daily_returns_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_scan_daily_returns.csv",
            ic_path=tmp_path / "outputs" / "tables" / "signal_scan_ic.csv",
            report_path=tmp_path / "outputs" / "reports" / "signal_scan.md",
            cumulative_returns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_scan_cumulative_returns.png",
            ic_figure_path=tmp_path / "outputs" / "figures" / "signal_scan_ic.png",
            excess_returns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_scan_excess_returns.png",
            drawdowns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_scan_drawdowns.png",
        )

    monkeypatch.setattr("cafefin.cli.run_signal_scan_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "signal-scan",
            "--universe",
            str(universe_path),
            "--signals",
            "reversal_1d",
            "momentum_5d",
            "--horizons",
            "1",
            "5",
            "--top-n",
            "2",
            "--cost-bps",
            "30",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Signal scan results table" in result.stdout
    assert "Signal scan IC table" in result.stdout
    assert "Signal scan report" in result.stdout


def test_signal_backtest_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Signal-backtest should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> SignalBacktestResult:
        return SignalBacktestResult(
            daily_returns_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_backtest_daily_returns.csv",
            rebalances_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_backtest_rebalances.csv",
            metrics_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_backtest_metrics.csv",
            report_path=tmp_path / "outputs" / "reports" / "signal_backtest.md",
            cumulative_returns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_backtest_cumulative_returns.png",
            drawdowns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_backtest_drawdowns.png",
            turnover_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_backtest_turnover.png",
        )

    monkeypatch.setattr("cafefin.cli.run_signal_backtest_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "signal-backtest",
            "--universe",
            str(universe_path),
            "--signals",
            "momentum_20d",
            "--rebalance",
            "20",
            "--top-n",
            "3",
            "--cost-bps",
            "30",
            "--guardrails",
            "trend_up_20d",
            "breadth_regime_positive",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Signal backtest daily returns table" in result.stdout
    assert "Signal backtest metrics table" in result.stdout
    assert "Signal backtest report" in result.stdout


def test_regime_audit_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Regime-audit should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> RegimeAuditResult:
        return RegimeAuditResult(
            regime_features_path=tmp_path
            / "data"
            / "processed"
            / "universe"
            / "regime_features.csv",
            summary_path=tmp_path / "outputs" / "tables" / "regime_summary.csv",
            report_path=tmp_path / "outputs" / "reports" / "regime_audit.md",
            volatility_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "regime_volatility.png",
            breadth_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "regime_breadth.png",
            liquidity_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "regime_liquidity.png",
        )

    monkeypatch.setattr("cafefin.cli.run_regime_audit_pipeline", fake_pipeline)

    result = runner.invoke(app, ["regime-audit", "--universe", str(universe_path)])

    assert result.exit_code == 0
    assert "Regime features table" in result.stdout
    assert "Regime summary table" in result.stdout
    assert "Regime audit report" in result.stdout


def test_signal_regime_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Signal-regime should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> SignalRegimeResult:
        return SignalRegimeResult(
            performance_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_regime_performance.csv",
            report_path=tmp_path / "outputs" / "reports" / "signal_regime.md",
            excess_returns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_regime_excess_returns.png",
        )

    monkeypatch.setattr("cafefin.cli.run_signal_regime_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "signal-regime",
            "--universe",
            str(universe_path),
            "--signal",
            "momentum_20d",
            "--rebalance",
            "20",
            "--top-n",
            "3",
            "--cost-bps",
            "30",
        ],
    )

    assert result.exit_code == 0
    assert "Signal regime performance table" in result.stdout
    assert "Signal regime excess returns figure" in result.stdout
    assert "Signal regime report" in result.stdout


def test_signal_monitor_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Signal-monitor should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> SignalMonitorResult:
        return SignalMonitorResult(
            table_path=tmp_path / "outputs" / "tables" / "signal_monitor_latest.csv",
            report_path=tmp_path / "outputs" / "reports" / "daily_snapshot.md",
            json_path=tmp_path / "outputs" / "reports" / "daily_snapshot.json",
            output_date=pd.Timestamp("2026-04-27"),
            row_count=2,
            flagged_count=1,
            signal_names=("momentum_20d",),
        )

    monkeypatch.setattr("cafefin.cli.run_signal_monitor_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "signal-monitor",
            "--universe",
            str(universe_path),
            "--signals",
            "momentum_20d",
            "--watchlist",
            "VHM",
            "VIC",
            "--config",
            str(tmp_path / "configs" / "monitoring.yaml"),
            "--top-n",
            "5",
            "--output-date",
            "2026-04-27",
            "--require-guardrails",
            "breadth_regime_positive",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Signal monitor latest table" in result.stdout
    assert "Daily snapshot report" in result.stdout
    assert "Daily snapshot json" in result.stdout
    assert "Flagged rows: 1" in result.stdout


def test_signal_robustness_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Signal-robustness should print the key output artifact paths."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "ticker,name,exchange,sector,active\nVHM,VHM,HOSE,Real Estate,1\nVIC,VIC,HOSE,Conglomerate,1\n"
    )

    def fake_pipeline(**_: object) -> SignalRobustnessResult:
        return SignalRobustnessResult(
            grid_path=tmp_path / "outputs" / "tables" / "signal_robustness_grid.csv",
            summary_path=tmp_path
            / "outputs"
            / "tables"
            / "signal_robustness_summary.csv",
            report_path=tmp_path / "outputs" / "reports" / "signal_robustness.md",
            heatmap_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_robustness_heatmap_momentum_20d.png",
            cost_sensitivity_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "signal_robustness_cost_sensitivity.png",
        )

    monkeypatch.setattr("cafefin.cli.run_signal_robustness_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "signal-robustness",
            "--universe",
            str(universe_path),
            "--signals",
            "momentum_20d",
            "momentum_5d",
            "--rebalances",
            "5",
            "10",
            "--top-ns",
            "2",
            "3",
            "--cost-bps-grid",
            "10",
            "30",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Signal robustness grid table" in result.stdout
    assert "Signal robustness summary table" in result.stdout
    assert "Signal robustness report" in result.stdout


def test_backtest_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Backtest should print a concise summary from the backtest pipeline."""

    def fake_pipeline(**_: object) -> BacktestResult:
        return BacktestResult(
            predictions_path=tmp_path
            / "outputs"
            / "tables"
            / "backtest_predictions.csv",
            metrics_path=tmp_path / "outputs" / "tables" / "backtest_metrics.csv",
            pair_metrics_path=tmp_path
            / "outputs"
            / "tables"
            / "backtest_pair_metrics.csv",
            gap_rule_metrics_path=tmp_path
            / "outputs"
            / "tables"
            / "backtest_gap_rule_metrics.csv",
            report_path=tmp_path / "outputs" / "reports" / "backtest.md",
            n_forecasts=42,
            horizon=5,
            warnings=("gap_rule skipped because raw OHLCV data was not available.",),
        )

    monkeypatch.setattr("cafefin.cli.run_backtest_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "backtest",
            "--root",
            str(tmp_path),
            "--train-window",
            "500",
            "--horizon",
            "5",
        ],
    )

    assert result.exit_code == 0
    assert "Backtest predictions" in result.stdout
    assert "Backtest pair metrics" in result.stdout
    assert "42 forecast dates at horizon 5" in result.stdout
    assert "gap_rule skipped because raw OHLCV data was not available." in result.stdout


def test_fetch_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Fetch should print a concise summary from the pipeline result."""

    def fake_pipeline(**_: object) -> FetchResult:
        return FetchResult(
            raw_path=tmp_path / "data" / "raw" / "yahoo_prices.csv",
            processed_path=tmp_path / "data" / "processed" / "adj_close.csv",
            metadata_path=tmp_path / "data" / "processed" / "metadata.json",
            raw_rows=6,
            processed_rows=3,
            warnings=[],
            start_date=pd.Timestamp("2024-01-02"),
            end_date=pd.Timestamp("2024-01-04"),
            source="yahoo",
            provenance="yfinance",
            tickers=("VHM", "VIC"),
            vendor_symbols={"VHM": "VHM.VN", "VIC": "VIC.VN"},
            missing_value_counts={
                "open": 0,
                "high": 0,
                "low": 0,
                "close": 0,
                "adj_close": 0,
                "volume": 0,
            },
        )

    monkeypatch.setattr("cafefin.cli.run_fetch_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "fetch",
            "--tickers",
            "VHM",
            "VIC",
            "--start",
            "2024-01-01",
            "--end",
            "2024-01-31",
            "--source",
            "yahoo",
            "--force",
            "--root",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0
    assert "Fetched 6 normalized rows" in result.stdout
    assert "Processed 3 overlapping dates" in result.stdout
    assert "2024-01-02" in result.stdout
    assert "2024-01-04" in result.stdout
    assert "Source: yahoo" in result.stdout
    assert "Provenance: yfinance" in result.stdout
    assert "Metadata output" in result.stdout


def test_diagnose_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Diagnose should print a concise summary from the diagnostics pipeline."""

    def fake_pipeline(**_: object) -> DiagnosticsResult:
        return DiagnosticsResult(
            lagged_correlation_path=tmp_path
            / "outputs"
            / "tables"
            / "lagged_correlation.csv",
            rolling_lagged_correlation_path=tmp_path
            / "outputs"
            / "tables"
            / "rolling_lagged_correlation.csv",
            granger_tests_path=tmp_path / "outputs" / "tables" / "granger_tests.csv",
            cointegration_path=tmp_path / "outputs" / "tables" / "cointegration.csv",
            spread_diagnostics_path=tmp_path
            / "outputs"
            / "tables"
            / "spread_diagnostics.csv",
            rolling_correlation_summary_path=tmp_path
            / "outputs"
            / "tables"
            / "rolling_correlation_summary.csv",
            lagged_correlation_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "lagged_correlation.png",
            rolling_best_lag_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "rolling_best_lag.png",
            spread_zscore_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "spread_zscore.png",
            rolling_correlation_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "rolling_correlation.png",
            report_path=tmp_path / "outputs" / "reports" / "diagnostics.md",
        )

    monkeypatch.setattr("cafefin.cli.run_diagnostics_pipeline", fake_pipeline)

    result = runner.invoke(
        app, ["diagnose", "--root", str(tmp_path), "--tickers", "VHM", "VIC"]
    )

    assert result.exit_code == 0
    assert "Lagged correlation table" in result.stdout
    assert "Rolling lagged correlation table" in result.stdout
    assert "Diagnostics report" in result.stdout


def test_forecast_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Forecast should print a concise summary from the forecast pipeline."""

    def fake_pipeline(**_: object) -> LatestForecastResult:
        return LatestForecastResult(
            forecast_path=tmp_path / "outputs" / "forecasts" / "latest_forecast.csv",
            report_path=tmp_path / "outputs" / "reports" / "latest_forecast.md",
            model_used="var",
            data_end_date=pd.Timestamp("2024-06-01"),
            generated_at="2026-04-26T15:30:00+00:00",
            data_provenance="synthetic_test",
            forecast_frame=pd.DataFrame(),
        )

    monkeypatch.setattr("cafefin.cli.run_latest_forecast_pipeline", fake_pipeline)

    result = runner.invoke(
        app, ["forecast", "--root", str(tmp_path), "--tickers", "VHM", "VIC"]
    )

    assert result.exit_code == 0
    assert "Latest forecast table" in result.stdout
    assert "Model used: var" in result.stdout
    assert "Data provenance: synthetic_test" in result.stdout


def test_gap_study_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Gap study should print a concise summary from the pipeline."""

    def fake_pipeline(**_: object) -> GapStudyResult:
        return GapStudyResult(
            summary_path=tmp_path / "outputs" / "tables" / "gap_study_summary.csv",
            events_path=tmp_path / "outputs" / "tables" / "gap_study_events.csv",
            report_path=tmp_path / "outputs" / "reports" / "gap_study.md",
            cc_returns_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "gap_study_cc_returns.png",
            gap_response_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "gap_study_gap_response.png",
            hit_rates_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "gap_study_hit_rates.png",
            sensitivity_path=tmp_path
            / "outputs"
            / "tables"
            / "gap_threshold_sensitivity.csv",
            event_sensitivity_path=tmp_path
            / "outputs"
            / "tables"
            / "event_threshold_sensitivity.csv",
        )

    monkeypatch.setattr("cafefin.cli.run_gap_study_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "gap-study",
            "--root",
            str(tmp_path),
            "--tickers",
            "VHM",
            "VIC",
            "--threshold",
            "2.0",
            "--gap-vol-window",
            "60",
            "--horizons",
            "1",
            "--horizons",
            "2",
        ],
    )

    assert result.exit_code == 0
    assert "Gap study summary table" in result.stdout
    assert "Gap threshold sensitivity table" in result.stdout


def test_spread_study_command_runs_pipeline_and_prints_summary(
    monkeypatch, tmp_path: Path
) -> None:
    """Spread study should print a concise summary from the pipeline."""

    def fake_pipeline(**_: object) -> SpreadStudyResult:
        return SpreadStudyResult(
            summary_path=tmp_path / "outputs" / "tables" / "spread_study_summary.csv",
            mode_summary_path=tmp_path
            / "outputs"
            / "tables"
            / "spread_study_summary_rolling.csv",
            events_path=tmp_path / "outputs" / "tables" / "spread_study_events.csv",
            episodes_path=tmp_path / "outputs" / "tables" / "spread_study_episodes.csv",
            report_path=tmp_path / "outputs" / "reports" / "spread_study.md",
            mode_report_path=tmp_path
            / "outputs"
            / "reports"
            / "spread_study_rolling.md",
            spread_zscore_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "spread_zscore.png",
            forward_reversion_figure_path=tmp_path
            / "outputs"
            / "figures"
            / "spread_study_forward_reversion.png",
        )

    monkeypatch.setattr("cafefin.cli.run_spread_study_pipeline", fake_pipeline)

    result = runner.invoke(
        app,
        [
            "spread-study",
            "--root",
            str(tmp_path),
            "--tickers",
            "VHM",
            "VIC",
            "--z-entry",
            "2.0",
            "--horizons",
            "1",
            "5",
        ],
    )

    assert result.exit_code == 0
    assert "Spread study summary table" in result.stdout
    assert "Spread study episodes table" in result.stdout
    assert "Spread study report" in result.stdout
