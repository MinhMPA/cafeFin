# cafeFin Power-User API Reference

This document covers the supported public surfaces of cafeFin. In code and on
the command line, those surfaces use the lowercase API name `cafefin`.

- CLI commands
- result dataclasses
- `run_*_pipeline(...)` entry points

It is intended for developers, researchers, and power-users who automate the
toolkit from Python or shell scripts.

## Public Surface Summary

The project follows a pipeline pattern:

- each workflow exposes a `run_*_pipeline(...)` function
- each pipeline writes files under `data/` and `outputs/`
- each pipeline returns a frozen `*Result` dataclass describing the artifacts

For stable automation, prefer:

- CLI commands in `cafefin.cli`
- `run_*_pipeline(...)` functions
- result dataclass fields

Do not rely on underscore-prefixed helpers for long-term compatibility.

## Workflow Layout

The current codebase is easiest to navigate as six workflow layers:

- Data
  - `cafefin universe-template`
  - `cafefin fetch-universe`
  - pair `cafefin fetch`
  - data-quality validation and metadata warnings inside the fetch/diagnostics pipelines
- Signals
  - `cafefin.signals`
  - built-in universe signals such as `momentum_5d`, `momentum_20d`,
    `reversal_1d`, `gap_z`, `volume_z`, and `vol_adjusted_momentum_5d`
- Research
  - `cafefin signal-scan`
  - `cafefin signal-regime`
- Validation
  - `cafefin signal-backtest`
  - `cafefin signal-robustness`
  - guardrail evaluation inside `signal-backtest`
- Regime / Risk
  - `cafefin regime-audit`
  - saved regime features and optional guardrails
- Monitoring
  - `cafefin signal-monitor`
  - alert labeling inside the monitoring pipeline
  - daily snapshot outputs such as `daily_snapshot.md` and `daily_snapshot.json`

Some labels in the project vocabulary are conceptual rather than standalone CLI
commands today:

- `guardrail-evaluate` currently means the guardrail checks embedded in
  `signal-backtest` and `signal-monitor`
- `signal-alert` currently means the alert-label logic inside
  `cafefin.signal_monitor`
- `daily-report` currently means the monitoring outputs
  `outputs/reports/daily_snapshot.md` and `outputs/reports/daily_snapshot.json`

## CLI Reference

### `cafefin universe-template`

Purpose: write an editable default universe CSV.

Key option:

- `--output`: destination CSV path

Main output:

- universe template CSV, usually `configs/vn30_universe.csv`

### `cafefin fetch-universe`

Purpose: fetch and normalize a multi-ticker universe panel.

Key options:

- `--universe`: universe CSV
- `--start`, `--end`: optional date bounds
- `--source`: `vnstock` or `yahoo`
- `--force`: overwrite existing outputs
- `--root`: project root

Main outputs:

- `data/raw/universe_<source>/prices.csv`
- `data/processed/universe/*.csv`
- processed universe metadata JSON

### `cafefin regime-audit`

Purpose: compute and audit universe-level regime features from local universe
price and volume data.

Key options:

- `--universe`
- `--root`

Main outputs:

- `data/processed/universe/regime_features.csv`
- `outputs/tables/regime_summary.csv`
- `outputs/reports/regime_audit.md`
- regime volatility, breadth, and liquidity figures

### `cafefin fetch`

Purpose: fetch and normalize pair OHLCV data.

Key options:

- `--tickers`: two ticker symbols
- `--start`, `--end`
- `--source`
- `--force`
- `--root`

Main outputs:

- `data/raw/*_prices.csv`
- `data/processed/adj_close.csv`
- `data/processed/metadata.json`

### `cafefin diagnose`

Purpose: run lead-lag diagnostics for a pair.

Key options:

- `--tickers`
- `--root`

Main outputs:

- lagged correlation tables
- Granger and cointegration outputs
- spread diagnostics tables and figures
- `outputs/reports/diagnostics.md`

### `cafefin backtest`

Purpose: run walk-forward backtesting for pair forecasting models.

Key options:

- `--tickers`
- `--train-window`
- `--horizon`
- `--models`
- `--threshold`
- `--min-abs-pct`
- `--gap-vol-window`
- `--min-events`
- `--root`

Main outputs:

- `outputs/tables/backtest_predictions.csv`
- `outputs/tables/backtest_metrics.csv`
- `outputs/tables/backtest_pair_metrics.csv`
- `outputs/tables/backtest_gap_rule_metrics.csv`
- `outputs/reports/backtest.md`

### `cafefin forecast`

Purpose: generate the latest one-step-ahead pair forecast.

Key options:

- `--tickers`
- `--root`

Main outputs:

- `outputs/forecasts/latest_forecast.csv`
- `outputs/reports/latest_forecast.md`

### `cafefin gap-study`

Purpose: study follower response to large gap events.

Key options:

- `--tickers`
- `--threshold`
- `--vol-window`
- `--gap-vol-window`
- `--min-abs-pct`
- `--horizons`
- `--min-events`
- `--non-overlap`
- `--threshold-grid`
- `--min-abs-pct-grid`
- `--root`

Main outputs:

- `outputs/tables/gap_study_summary.csv`
- `outputs/tables/gap_study_events.csv`
- optional threshold sensitivity tables
- `outputs/reports/gap_study.md`

### `cafefin spread-study`

Purpose: analyze spread mean reversion for a ticker pair.

Key options:

- `--tickers`
- `--beta-mode`
- `--beta-window`
- `--min-beta-obs`
- `--z-window`
- `--z-entry`
- `--z-exit`
- `--horizons`
- `--non-overlap`
- `--root`

Main outputs:

- `outputs/tables/spread_study_summary.csv`
- mode-specific spread summary table
- events and episode tables
- `outputs/reports/spread_study.md`

### `cafefin signal-scan`

Purpose: rank universe signals by IC and realized top-bucket returns.

Key options:

- `--universe`
- `--signals`
- `--horizons`
- `--top-n`
- `--cost-bps`
- `--root`

Main outputs:

- `outputs/tables/signal_scan_results.csv`
- `outputs/tables/signal_scan_daily_returns.csv`
- `outputs/tables/signal_scan_ic.csv`
- `outputs/reports/signal_scan.md`

### `cafefin signal-backtest`

Purpose: run a walk-forward long-only signal portfolio backtest.

Key options:

- `--universe`
- `--signals`
- `--rebalance`
- `--top-n`
- `--cost-bps`
- `--start-date`, `--end-date`
- `--min-names`
- `--benchmark`
- `--long-only`
- `--guardrails`
- `--root`

Main outputs:

- `outputs/tables/signal_backtest_daily_returns.csv`
- `outputs/tables/signal_backtest_rebalances.csv`
- `outputs/tables/signal_backtest_metrics.csv`
- `outputs/reports/signal_backtest.md`

### `cafefin signal-monitor`

Purpose: build a downstream monitoring snapshot from saved signals, saved or
computed regime features, and the latest local universe data.

Key options:

- `--universe`
- `--signals`
- `--watchlist`
- `--config`
- `--top-n`
- `--output-date`
- `--require-guardrails`
- `--root`

Main outputs:

- `outputs/tables/signal_monitor_latest.csv`
- `outputs/reports/daily_snapshot.md`
- `outputs/reports/daily_snapshot.json`

Monitoring notes:

- this workflow produces diagnostic labels such as candidate, warning, research
  flag, and requires review
- it does not issue buy, sell, or DCA instructions
- `--config` accepts a YAML file such as `configs/monitoring.yaml`

### `cafefin signal-regime`

Purpose: evaluate one signal backtest conditional on saved market regimes.

Key options:

- `--universe`
- `--signal`
- `--rebalance`
- `--top-n`
- `--cost-bps`
- `--start-date`, `--end-date`
- `--min-names`
- `--benchmark`
- `--long-only`
- `--root`

Main outputs:

- `outputs/tables/signal_regime_performance.csv`
- `outputs/reports/signal_regime.md`
- `outputs/figures/signal_regime_excess_returns.png`

### `cafefin signal-robustness`

Purpose: sweep signal-backtest settings across rebalancing, portfolio size, and
transaction cost.

Key options:

- `--universe`
- `--signals`
- `--rebalances`
- `--top-ns`
- `--cost-bps-grid`
- `--start-date`, `--end-date`
- `--min-names`
- `--benchmark`
- `--long-only`
- `--root`

Main outputs:

- `outputs/tables/signal_robustness_grid.csv`
- `outputs/tables/signal_robustness_summary.csv`
- `outputs/reports/signal_robustness.md`
- robustness figures

## Public Pipeline Functions

### `run_fetch_pipeline(...) -> FetchResult`

Module: `cafefin.data`

Purpose: fetch, normalize, validate, and persist pair OHLCV data.

Important inputs:

- `root`
- `tickers`
- `start`, `end`
- `source`
- `force`

Writes:

- raw pair CSV
- processed adjusted-close panel
- metadata JSON

Returns: `FetchResult`

### `run_fetch_universe_pipeline(...) -> UniverseFetchResult`

Module: `cafefin.universe`

Purpose: fetch and persist a universe-wide research panel.

Important inputs:

- `root`
- `universe`
- `start`, `end`
- `source`
- `force`

Writes:

- raw universe panel
- processed universe matrices and metadata

Returns: `UniverseFetchResult`

### `run_feature_pipeline(...) -> FeaturePipelineResult`

Module: `cafefin.features`

Purpose: derive pair returns and feature matrices from processed adjusted close
data.

Important inputs:

- `root`
- `tickers`

Writes:

- `data/processed/returns.csv`
- `data/processed/features.csv`

Returns: `FeaturePipelineResult`

### `run_diagnostics_pipeline(...) -> DiagnosticsResult`

Module: `cafefin.diagnostics`

Purpose: build diagnostics tables, figures, and report for a pair.

Important inputs:

- `root`
- `tickers`

Returns: `DiagnosticsResult`

### `run_latest_forecast_pipeline(...) -> LatestForecastResult`

Module: `cafefin.forecast`

Purpose: generate the latest one-step-ahead pair forecast from local processed
data.

Important inputs:

- `root`
- `tickers`

Returns: `LatestForecastResult`

### `run_backtest_pipeline(...) -> BacktestResult`

Module: `cafefin.backtest`

Purpose: run walk-forward pair backtesting across multiple simple models.

Important inputs:

- `root`
- `tickers`
- `train_window`
- `horizon`
- `models`
- `threshold`
- `min_abs_pct`
- `gap_vol_window`
- `min_events`

Returns: `BacktestResult`

### `run_gap_study_pipeline(...) -> GapStudyResult`

Module: `cafefin.gap_study`

Purpose: run a gap-event study using raw OHLCV data.

Important inputs:

- `root`
- `tickers`
- `threshold`
- `vol_window`
- `gap_vol_window`
- `min_abs_pct`
- `horizons`
- `min_events`
- `non_overlap`
- threshold sensitivity grids

Returns: `GapStudyResult`

### `run_spread_study_pipeline(...) -> SpreadStudyResult`

Module: `cafefin.spread_study`

Purpose: run a spread mean-reversion study with configurable hedge-ratio mode.

Important inputs:

- `root`
- `tickers`
- `beta_mode`
- `beta_window`
- `min_beta_obs`
- `z_window`
- `z_entry`
- `z_exit`
- `horizons`
- `non_overlap`

Returns: `SpreadStudyResult`

### `run_signal_generation_pipeline(...) -> SignalGenerationResult`

Module: `cafefin.signals`

Purpose: compute cross-sectional signal matrices from processed universe data
and persist them.

Important inputs:

- `root`

Returns: `SignalGenerationResult`

### `run_regime_audit_pipeline(...) -> RegimeAuditResult`

Module: `cafefin.regime`

Purpose: compute market regime features, persist them, and write a regime audit
report.

Important inputs:

- `root`
- `universe`

Returns: `RegimeAuditResult`

### `run_signal_scan_pipeline(...) -> SignalScanResult`

Module: `cafefin.signal_scan`

Purpose: score signal quality across horizons on a universe.

Important inputs:

- `root`
- `universe`
- `signals`
- `horizons`
- `top_n`
- `cost_bps`

Returns: `SignalScanResult`

### `run_signal_backtest_pipeline(...) -> SignalBacktestResult`

Module: `cafefin.signal_backtest`

Purpose: run a walk-forward long-only portfolio backtest on universe signals.

Important inputs:

- `root`
- `universe`
- `signals`
- `rebalance`
- `top_n`
- `cost_bps`
- `start_date`, `end_date`
- `min_names`
- `benchmark`
- `long_only`
- `guardrails`
- `output_dir`

Returns: `SignalBacktestResult`

### `run_signal_monitor_pipeline(...) -> SignalMonitorResult`

Module: `cafefin.signal_monitor`

Purpose: build a latest per-ticker monitoring snapshot over configured signals.

Important inputs:

- `root`
- `universe`
- `signals`
- `watchlist`
- `config`
- `top_n`
- `output_date`
- `require_guardrails`

Returns: `SignalMonitorResult`

### `run_signal_regime_pipeline(...) -> SignalRegimeResult`

Module: `cafefin.signal_regime`

Purpose: compare one signal's backtest behavior across saved market regimes.

Important inputs:

- `root`
- `universe`
- `signal`
- `rebalance`
- `top_n`
- `cost_bps`
- `start_date`, `end_date`
- `min_names`
- `benchmark`
- `long_only`

Returns: `SignalRegimeResult`

### `run_signal_robustness_pipeline(...) -> SignalRobustnessResult`

Module: `cafefin.signal_robustness`

Purpose: sweep `signal-backtest` across parameter combinations and aggregate
the results.

Important inputs:

- `root`
- `universe`
- `signals`
- `rebalances`
- `top_ns`
- `cost_bps_grid`
- `start_date`, `end_date`
- `min_names`
- `benchmark`
- `long_only`

Returns: `SignalRobustnessResult`

## Result Dataclass Reference

### `FetchResult`

Fields:

- `raw_path`
- `processed_path`
- `metadata_path`
- `raw_rows`
- `processed_rows`
- `warnings`
- `start_date`
- `end_date`
- `source`
- `provenance`
- `tickers`
- `vendor_symbols`
- `missing_value_counts`

### `UniverseTemplateResult`

Fields:

- `output_path`
- `row_count`

### `UniverseFetchResult`

Fields:

- `raw_path`
- `raw_metadata_path`
- `processed_dir`
- `processed_metadata_path`
- `raw_rows`
- `processed_rows`
- `valid_tickers`
- `failed_tickers`
- `warnings`
- `start_date`
- `end_date`
- `source`
- `provenance`

### `FeaturePipelineResult`

Fields:

- `returns_path`
- `features_path`
- `row_count`

### `DiagnosticsResult`

Fields:

- `lagged_correlation_path`
- `rolling_lagged_correlation_path`
- `granger_tests_path`
- `cointegration_path`
- `spread_diagnostics_path`
- `rolling_correlation_summary_path`
- `lagged_correlation_figure_path`
- `rolling_best_lag_figure_path`
- `spread_zscore_figure_path`
- `rolling_correlation_figure_path`
- `report_path`

### `LatestForecastResult`

Fields:

- `forecast_path`
- `report_path`
- `model_used`
- `data_end_date`
- `generated_at`
- `data_provenance`
- `forecast_frame`

### `BacktestResult`

Fields:

- `predictions_path`
- `metrics_path`
- `pair_metrics_path`
- `gap_rule_metrics_path`
- `report_path`
- `n_forecasts`
- `horizon`
- `warnings`

### `GapStudyResult`

Fields:

- `summary_path`
- `events_path`
- `report_path`
- `cc_returns_figure_path`
- `gap_response_figure_path`
- `hit_rates_figure_path`
- `sensitivity_path`
- `event_sensitivity_path`

### `SpreadStudyResult`

Fields:

- `summary_path`
- `mode_summary_path`
- `events_path`
- `episodes_path`
- `report_path`
- `mode_report_path`
- `spread_zscore_figure_path`
- `forward_reversion_figure_path`

### `SignalGenerationResult`

Fields:

- `signals_path`
- `row_count`
- `signal_count`

### `RegimeAuditResult`

Fields:

- `regime_features_path`
- `summary_path`
- `report_path`
- `volatility_figure_path`
- `breadth_figure_path`
- `liquidity_figure_path`

### `SignalScanResult`

Fields:

- `results_path`
- `daily_returns_path`
- `ic_path`
- `report_path`
- `cumulative_returns_figure_path`
- `ic_figure_path`
- `excess_returns_figure_path`
- `drawdowns_figure_path`

### `SignalBacktestResult`

Fields:

- `daily_returns_path`
- `rebalances_path`
- `metrics_path`
- `report_path`
- `cumulative_returns_figure_path`
- `drawdowns_figure_path`
- `turnover_figure_path`

### `SignalMonitorResult`

Fields:

- `table_path`
- `report_path`
- `json_path`
- `output_date`
- `row_count`
- `flagged_count`
- `signal_names`

### `SignalRegimeResult`

Fields:

- `performance_path`
- `report_path`
- `excess_returns_figure_path`

### `SignalRobustnessResult`

Fields:

- `grid_path`
- `summary_path`
- `report_path`
- `heatmap_figure_path`
- `cost_sensitivity_figure_path`

## Typical Python Usage

```python
from pathlib import Path

from cafefin.signal_robustness import run_signal_robustness_pipeline

result = run_signal_robustness_pipeline(
    root=Path("."),
    universe="configs/vn30_universe.csv",
    signals=("momentum_20d", "momentum_5d"),
    rebalances=(5, 10, 20, 40),
    top_ns=(2, 3, 5),
    cost_bps_grid=(10.0, 30.0, 50.0, 100.0),
)

print(result.summary_path)
print(result.report_path)
```

## Error Handling

Common failure classes:

- `ValueError`
  - invalid parameter choices, unsupported modes, malformed input files
- `DataValidationError`
  - fetched or local data failed a hard validation check
- `FileNotFoundError`
  - required local artifacts are missing for a workflow

When scripting, treat the pipeline return object as the contract and the written
files as the side effects.

## Stability Guidance

You can safely build workflows around:

- CLI commands
- `run_*_pipeline(...)` functions
- result dataclass fields

You should treat underscore-prefixed helpers and internal report-building
functions as implementation details.
