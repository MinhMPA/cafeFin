# cafeFin Developer API Reference

This document describes the full code surface of `src/cafefin`, including
lower-level helpers. It is intended for contributors and maintainers working on
cafeFin while preserving the lowercase `cafefin` API convention.

## Architecture Overview

The codebase is organized around pipeline modules that read from `data/`,
compute research artifacts, and write results to `outputs/`.

Current implementation layout:

- shared pair helpers
  - `cafefin._pair`
- Data
  - `cafefin.data`
  - `cafefin.universe`
- Signals
  - `cafefin.features` for pair features
  - `cafefin.signals` for universe signal matrices
- Research
  - `cafefin.diagnostics`, `cafefin.forecast`, `cafefin.gap_study`,
    `cafefin.spread_study`
  - `cafefin.signal_scan`
  - `cafefin.signal_regime`
- Validation
  - `cafefin.backtest`
  - `cafefin.signal_backtest`
  - `cafefin.signal_robustness`
- Regime / Risk
  - `cafefin.regime`
  - optional guardrails consumed by `signal_backtest` and `signal_monitor`
- Monitoring
  - `cafefin.signal_monitor`
- CLI wiring
  - `cafefin.cli`

Two usage modes:

- pair-centric modules operate on a tuple of two tickers
- universe-centric modules operate on an arbitrary universe CSV

Some names in project discussions are conceptual labels rather than standalone
modules today:

- `guardrail-evaluate` maps to the guardrail checks embedded in
  `cafefin.signal_backtest` and `cafefin.signal_monitor`
- `signal-alert` maps to alert-label evaluation inside
  `cafefin.signal_monitor`
- `daily-report` maps to the monitoring outputs `daily_snapshot.md` and
  `daily_snapshot.json`
- `data-quality audit` maps to validation helpers, warnings, and metadata
  emitted by the fetch and diagnostics layers

## Module Reference

## `cafefin.__init__`

Purpose: package metadata.

Exports:

- `__version__`: package version string

## `cafefin._pair`

Purpose: shared pair validation, column naming, vendor symbol mapping, and date
serialization helpers.

Functions:

- `validate_pair(tickers)`
  - normalize a two-ticker sequence and enforce exactly two symbols
- `other_ticker(pair, current)`
  - return the other symbol from a validated pair
- `return_col(ticker)`
  - standardized return column name
- `vol_col(ticker, window)`
  - standardized rolling-volatility column name
- `lag_col(ticker, lag)`
  - standardized lagged-return column name
- `log_col(ticker)`
  - standardized log-price column name
- `beta_col(t1, t2, window)`
  - standardized rolling-beta column name
- `gap_col(ticker, suffix)`
  - standardized gap-study column name
- `vendor_symbol(ticker, source)`
  - map local ticker names to source-specific vendor symbols
- `build_log_price_frame(prices, tickers=...)`
  - create a pair log-price DataFrame from wide adjusted-close input
- `build_log_price_columns(prices, tickers=...)`
  - append standardized log-price columns to a pair price frame
- `serialize_dates(frame, columns=("date",))`
  - render datetime-like columns to ISO strings before CSV output

Developer note:

- pair-centric modules rely on these helpers to avoid hardcoded column names

## `cafefin.data`

Purpose: fetch, normalize, validate, and persist pair OHLCV data.

Important constants and types:

- `DEFAULT_TICKERS`
- `SUPPORTED_SOURCES`
- `MIN_OVERLAP_DATES`
- `RAW_COLUMNS`
- `DownloadedPrices`
- `Downloader`

Classes:

- `FetchResult`
  - pipeline result dataclass for pair fetch workflows

Public functions:

- `download_yahoo_prices(vendor_symbols, start=None, end=None)`
  - download daily OHLCV data via `yfinance`
- `download_vnstock_prices(vendor_symbols, start=None, end=None)`
  - download daily OHLCV data via `vnstock`
- `normalize_yahoo_prices(downloaded, ticker_map=None, source="yahoo")`
  - normalize raw Yahoo output into long-form OHLCV
- `normalize_vnstock_prices(downloaded, ticker_map=None, source="vnstock")`
  - normalize raw `vnstock` output into long-form OHLCV
- `build_adj_close_wide(prices, tickers=...)`
  - build a wide adjusted-close panel from normalized long data
- `write_price_outputs(prices, adj_close, root=".")`
  - persist raw-normalized long data and processed wide adjusted-close data
- `run_fetch_pipeline(root=".", tickers=..., start=None, end=None, source="yahoo", force=False, downloader=None)`
  - end-to-end fetch pipeline
- `build_fetch_metadata(...)`
  - assemble metadata JSON payload for persisted pair data
- `map_local_to_vendor_symbols(tickers, source)`
  - return ticker-to-vendor mapping for a source

Internal helpers:

- `_default_downloader_for_source(source)`
- `_load_vnstock_quote_class()`
- `_validate_fetch_prices(prices, tickers=...)`
- `_normalize_multiindex_ticker(...)`
- `_slice_multiindex_ticker(...)`
- `_normalize_flat_ticker(...)`
- `_normalize_vnstock_ticker(...)`
- `_overlap_dates(prices, tickers)`
- `_normalize_tickers(tickers)`
- `_missing_value_counts(prices)`
- `_download_contains_all_symbols(batch, vendor_symbols)`

Developer note:

- this module bridges vendor-specific raw formats and the project-wide
  normalized schema

## `cafefin.universe`

Purpose: universe configuration and universe-wide OHLCV fetching.

Important constants:

- `UNIVERSE_TEMPLATE_ROWS`
- `UNIVERSE_TEMPLATE_COLUMNS`
- `UNIVERSE_SUPPORTED_SOURCES`

Classes:

- `UniverseTemplateResult`
- `UniverseFetchResult`

Public functions:

- `write_universe_template(output)`
  - write a default editable Vietnam equity universe CSV
- `load_universe(path)`
  - load and validate a universe CSV
- `active_universe_tickers(path)`
  - return active ticker symbols only
- `run_fetch_universe_pipeline(root=".", universe=..., start=None, end=None, source="vnstock", force=False, downloader=None)`
  - fetch and persist a universe-wide panel

Internal helpers:

- `_build_universe_wide_matrix(prices, value_column)`
- `_default_universe_downloader(source)`
- `_universe_vendor_symbol(ticker, source)`
- `_prepare_output_paths(paths, force=False)`
- `_coerce_active_flag(value)`
- `_serialize_dates(frame)`

Developer note:

- universe workflows share the normalized pair fetch functions rather than
  duplicating vendor-specific logic

## `cafefin.features`

Purpose: pair-level return and rolling feature engineering.

Important constants:

- `DEFAULT_TICKERS`
- `LAG_RANGE`
- `VOL_WINDOWS`
- `RELATION_WINDOWS`
- `SPREAD_BETA_WINDOW`
- `SPREAD_ZSCORE_WINDOW`

Classes:

- `FeaturePipelineResult`

Public functions:

- `load_adj_close_prices(root=".", tickers=...)`
- `build_returns_frame(prices, tickers=...)`
- `build_feature_frame(prices, returns=None, tickers=...)`
- `write_feature_outputs(returns, features, root=".")`
- `run_feature_pipeline(root=".", tickers=...)`
- `prepare_lead_lag_features(prices, tickers=...)`

Internal helpers:

- `_validate_price_frame(prices, tickers=...)`

Developer note:

- this is the canonical source for pair returns and rolling relationship
  features used by diagnostics and forecasting

## `cafefin.signals`

Purpose: universe-level signal generation and forward-return matrix creation.

Important constants:

- `SIGNAL_NAMES`

Classes:

- `SignalGenerationResult`

Public functions:

- `load_universe_matrix(root, name)`
  - load one processed universe matrix by file name
- `build_signal_matrices(adj_close, open_prices=None, close_prices=None, volume=None)`
  - construct named signal matrices
- `build_forward_return_matrices(adj_close, horizons)`
  - construct horizon-indexed forward return matrices
- `write_signal_outputs(signal_matrices, root=".")`
  - persist a long-form signal table
- `run_signal_generation_pipeline(root=".")`
  - end-to-end signal generation

Internal helpers:

- `_prepare_matrix(frame)`
- `_try_load_matrix(root, name)`

Developer note:

- this module is the foundation for `signal_scan`, `signal_backtest`, and
  `signal_robustness`; `signal_monitor` also consumes these saved or computed
  signal matrices downstream

## `cafefin.regime`

Purpose: universe-level regime feature construction, regime summaries, and
guardrail source data.

Important constants:

- `GUARDRAIL_REGIME_COLUMNS`
- `REGIME_BUCKET_COLUMNS`
- `REGIME_FEATURE_COLUMNS`

Classes:

- `RegimeAuditResult`

Public functions:

- `run_regime_audit_pipeline(...)`
- `load_or_compute_regime_features(root=".", universe=...)`
- `build_regime_audit_report(...)`

Internal helpers:

- `_compute_regime_context(...)`
- `_build_regime_features(...)`
- `_build_regime_summary(...)`
- `_plot_regime_volatility(...)`
- `_plot_regime_breadth(...)`
- `_plot_regime_liquidity(...)`
- `_load_universe_metadata(root)`

Developer note:

- this module is the canonical source for saved regime features used by
  `signal_backtest`, `signal_regime`, and `signal_monitor`

## `cafefin.diagnostics`

Purpose: validation helpers and pair diagnostics tables, figures, and report.

Important constants:

- `DEFAULT_TICKERS`
- `GRANGER_LAGS`
- `LAGGED_CORRELATION_RANGE`
- `ROLLING_LAG_WINDOWS`
- `ROLLING_CORRELATION_WINDOWS`
- `SPREAD_ZSCORE_WINDOW`

Classes:

- `DataValidationError`
- `DiagnosticsResult`

Public functions:

- `validate_normalized_prices(prices, tickers=...)`
- `build_lagged_correlation_table(returns, max_lag=10, tickers=...)`
- `build_rolling_lagged_correlation_table(returns, max_lag=10, windows=..., tickers=...)`
- `build_granger_tests_table(returns, tickers=...)`
- `build_cointegration_table(log_prices, tickers=...)`
- `build_spread_diagnostics_table(features, tickers=...)`
- `build_rolling_correlation_frame(features, tickers=...)`
- `summarize_rolling_correlation(correlation_frame)`
- `run_diagnostics_pipeline(root=".", tickers=...)`
- `build_data_summary(prices, warnings, tickers=...)`
- `summarize_spread_diagnostics(spread_frame)`
- `build_lead_lag_interpretation(lagged, granger, rolling_lagged, tickers=...)`
- `build_diagnostics_report(...)`
- `build_log_price_frame(prices, tickers=...)`

Internal helpers:

- `_plot_lagged_correlation(...)`
- `_plot_rolling_best_lag(...)`
- `_plot_spread_zscore(...)`
- `_plot_rolling_correlation(...)`
- `_get_pyplot(root)`
- `_load_processed_metadata(root)`
- `_overlap_dates(prices, tickers)`
- `_describe_lag_stability(rolling_lagged)`

Developer note:

- `DataValidationError` is the main hard-validation exception reused across
  fetching and analysis modules

## `cafefin.forecast`

Purpose: baseline models and latest forecast reporting.

Important constants:

- `DEFAULT_TICKERS`
- `Z80`
- `Z95`
- `MIN_INTERVAL_WIDTH`

Classes:

- `NaiveZeroModel`
  - forecast all next returns as zero
- `RollingMeanReturnModel`
  - forecast next returns from trailing mean
- `VARReturnModel`
  - forecast joint returns with a VAR
- `LatestForecastResult`

Public functions:

- `forecast_next_prices(model, latest_prices, tickers=...)`
- `run_latest_forecast_pipeline(root=".", tickers=...)`
- `build_latest_forecast_report(...)`

Internal helpers:

- `_load_or_build_feature_outputs(root, prices)`
- `_fit_preferred_model(usable_returns, tickers)`
- `_estimate_prediction_intervals(...)`
- `_estimate_return_bounds(...)`
- `_residual_quantile_bounds(...)`
- `_extract_model_residuals(model)`
- `_fallback_return_sigma(...)`
- `_load_lead_lag_interpretation(root)`
- `_load_backtest_validation(root, current_model)`
- `_build_alert_status(...)`
- `_build_latest_forecast_frame(...)`
- `_latest_non_null(frame, column)`
- `_load_data_provenance(root)`
- `_format_optional_float(value)`
- `_format_uncertainty_warnings(warnings)`
- `_is_valid_interval_width(lower, upper)`
- `_validate_training_returns(training_returns, tickers)`
- `_require_fitted(is_fitted, model_name)`

Developer note:

- the three model classes provide a simple fit/predict interface used elsewhere

## `cafefin.backtest`

Purpose: walk-forward backtesting for pair forecasting models.

Important constants:

- `DEFAULT_TICKERS`
- `DEFAULT_MODELS`

Classes:

- `BacktestResult`
- `BacktestConfig`

Public functions:

- `run_backtest_pipeline(...)`
- `walk_forward_backtest(prices, config, raw_pair_frame)`
- `compute_backtest_metrics(predictions)`
- `compute_pair_metrics(predictions)`
- `compute_gap_rule_metrics(predictions)`
- `build_backtest_report(...)`

Internal helpers:

- `_predict_model(...)`
- `_predict_rolling_mean(...)`
- `_predict_var(...)`
- `_predict_spread_ecm(...)`
- `_predict_gap_rule(...)`
- `_gap_rule_training_events(...)`
- `_current_gap_event_type(row, leader)`
- `_cumulative_return_series(prices, horizon)`
- `_load_optional_gap_frame(root, tickers, gap_vol_window)`
- `_best_model_summary(metrics, value_column)`
- `_models_beating_naive(metrics)`
- `_model_vs_naive_summary(metrics, model_name)`
- `_compare_models(metrics, left, right)`
- `_gap_rule_value_summary(...)`
- `_forecast_usefulness_summary(metrics)`
- `_consistency_summary(metrics)`
- `_validate_models(models)`
- `_validate_backtest_config(config)`
- `_validate_price_frame(prices, tickers)`
- `_load_metadata(root)`
- `_require_prediction_columns(predictions)`
- `_is_failure_status(status)`
- `_safe_correlation(predicted, realized)`
- `_sign(value)`
- `_format_optional_float(value)`
- `_plot_backtest_metric(...)`
- `_plot_cumulative_abs_error(...)`
- `_configure_matplotlib(root)`

Developer note:

- this module combines purely statistical models with the event-driven
  `gap_rule` workflow

## `cafefin.gap_study`

Purpose: gap-event research using raw OHLCV data.

Important constants:

- `DEFAULT_HORIZONS`
- `DEFAULT_THRESHOLD`
- `DEFAULT_VOL_WINDOW`
- `DEFAULT_GAP_VOL_WINDOW`
- `DEFAULT_MIN_ABS_PCT`
- `DEFAULT_MIN_EVENTS`

Classes:

- `GapStudyResult`

Public functions:

- `run_gap_study_pipeline(...)`
- `load_raw_ohlcv(root=".", tickers=...)`
- `build_pair_event_frame(raw, tickers=..., vol_window=..., gap_vol_window=...)`
- `classify_event_flags(pair_frame, tickers=..., threshold=..., min_abs_pct=...)`
- `build_gap_event_table(pair_frame, tickers=..., threshold=..., min_abs_pct=..., horizons=..., non_overlap=False)`
- `summarize_gap_events(event_table, pair_frame, tickers=..., threshold=..., min_abs_pct=..., horizons=...)`
- `build_gap_threshold_sensitivity(...)`
- `build_return_threshold_sensitivity(...)`
- `build_gap_study_report(...)`

Internal helpers:

- `_baseline_forward_returns(pair_frame, ticker, horizon)`
- `_t_stat(values)`
- `_p_value(values)`
- `_bootstrap_ci(values, n_bootstrap=500)`
- `_plot_gap_summary(...)`
- `_get_pyplot(root)`
- `_load_metadata(root)`
- `_enforce_non_overlap(indices, horizon)`

Developer note:

- `load_raw_ohlcv` is public because it is reused by the backtest gap-rule path

## `cafefin.spread_study`

Purpose: spread-frame construction, spread events, and mean-reversion summaries.

Important constants:

- `DEFAULT_TICKERS`
- `DEFAULT_HORIZONS`
- `DEFAULT_BETA_MODE`
- `DEFAULT_BETA_WINDOW`
- `DEFAULT_MIN_BETA_OBS`
- `DEFAULT_Z_WINDOW`
- `DEFAULT_Z_ENTRY`
- `DEFAULT_Z_EXIT`
- `MIN_EVENT_COUNT_WARNING`

Classes:

- `SpreadStudyResult`

Public functions:

- `run_spread_study_pipeline(...)`
- `build_spread_frame(...)`
- `build_spread_event_table(...)`
- `summarize_spread_events(...)`
- `build_spread_episode_summary(event_table, horizons=...)`
- `build_spread_study_report(...)`

Internal helpers:

- `_estimate_beta_series(...)`
- `_ols_beta(y, x)`
- `_select_event_indices(...)`
- `_event_path_diagnostics(...)`
- `_event_answer(summary, event_type)`
- `_strongest_horizon(summary)`
- `_statistical_meaningfulness(summary)`
- `_sample_adequacy(summary)`
- `_survival_statement(...)`
- `_compare_20_60(summary)`
- `_close_used_as_adj_close(warnings)`
- `_bootstrap_ci(values, n_boot=1000)`
- `_t_stat(values)`
- `_p_value(values)`
- `_load_metadata(root)`
- `_plot_spread_zscore(...)`
- `_plot_forward_reversion(...)`
- `_configure_matplotlib(root)`
- `_format_optional_float(value)`
- `_validate_beta_mode(beta_mode)`
- `_validate_horizons(horizons)`
- `_validate_windows(beta_window, min_beta_obs, z_window)`

Developer note:

- `beta_mode` controls whether the hedge ratio is static, rolling, or expanding

## `cafefin.signal_scan`

Purpose: cross-sectional signal ranking diagnostics over a universe.

Classes:

- `SignalScanResult`

Public functions:

- `run_signal_scan_pipeline(...)`
- `build_signal_scan_report(results, universe, cost_bps)`

Internal helpers:

- `_scan_one_signal_horizon(...)`
- `_build_result_row(...)`
- `_empty_result_rows(...)`
- `_consistent_horizons(results)`
- `_promising_signals(results)`
- `_rejected_signals(results)`
- `_annualized_sharpe(returns, horizon)`
- `_max_drawdown(returns)`
- `_t_stat(values)`
- `_validate_requested_signals(signals)`
- `_validate_horizons(horizons)`
- `_prepare_matrix(frame)`
- `_try_load_matrix(root, name)`
- `_plot_signal_scan_lines(...)`
- `_plot_signal_scan_ic(...)`
- `_plot_drawdowns(...)`
- `_configure_matplotlib(root)`
- `_serialize_dates(frame)`

Developer note:

- this module focuses on ranking quality, not actual held-portfolio accounting

## `cafefin.signal_backtest`

Purpose: walk-forward long-only portfolio backtests for universe signals.

Classes:

- `SignalBacktestResult`

Public functions:

- `run_signal_backtest_pipeline(...)`
- `build_signal_backtest_report(metrics, metadata, rebalance, top_n, cost_bps)`

Internal helpers:

- `_build_metric_row(...)`
- `_empty_metric_row(signal, status)`
- `_validate_requested_signals(signals)`
- `_validate_requested_guardrails(guardrails)`
- `_load_guardrail_features(...)`
- `_evaluate_guardrails(...)`
- `_load_requested_signal_matrices(...)`
- `_filter_date_range(frame, start_date, end_date)`
- `_load_universe_metadata(root)`
- `_annualized_return_from_simple(returns)`
- `_annualized_volatility(returns)`
- `_sharpe_ratio(returns)`
- `_information_ratio(excess_returns)`
- `_max_drawdown_from_simple(returns)`
- `_compound_simple_returns(returns)`
- `_plot_cumulative_returns(...)`
- `_plot_drawdowns(...)`
- `_plot_turnover(...)`
- `_configure_matplotlib(root)`
- `_serialize_dates(frame)`
- `_resolve_output_base(root, output_dir)`

Developer note:

- `output_dir` exists to support sweep-style workflows without overwriting the
  standard `signal_backtest` artifact set
- this is where the current guardrail-evaluation responsibility lives for
  validation runs

## `cafefin.signal_monitor`

Purpose: downstream monitoring over saved signals, regime features, and latest
universe data.

Classes:

- `SignalMonitorResult`

Public functions:

- `run_signal_monitor_pipeline(...)`
- `build_signal_monitor_report(...)`

Internal helpers:

- `_build_signal_monitor_payload(...)`
- `_build_signal_snapshot_rows(...)`
- `_evaluate_alerts(...)`
- `_load_signal_matrices(...)`
- `_load_monitor_config(config)`
- `_resolve_requested_signals(signals, config)`
- `_resolve_watchlist(...)`
- `_validate_requested_guardrails(guardrails)`
- `_load_aligned_regime_features(...)`
- `_resolve_snapshot_date(...)`
- `_rolling_zscore(...)`
- `_volume_zscore(...)`
- `_evaluate_guardrails(...)`
- `_passes_feature_constraint(...)`

Developer note:

- this module is intentionally downstream-only: it consumes existing signals and
  regime features, produces candidate/warning labels, and does not invent new
  alpha or trading instructions

## `cafefin.signal_regime`

Purpose: compare one signal's backtest behavior across saved market-regime
states.

Classes:

- `SignalRegimeResult`

Public functions:

- `run_signal_regime_pipeline(...)`
- `build_signal_regime_report(...)`

Internal helpers:

- `_build_regime_performance(...)`
- `_build_performance_row(...)`
- `_compare_regime_answer(...)`
- `_trend_down_answer(...)`
- `_high_vol_answer(...)`
- `_useful_guardrails(...)`
- `_build_run_id(...)`
- `_plot_signal_regime_excess_returns(...)`

Developer note:

- this module sits in the research layer, but it reuses `signal_backtest`
  accounting and `regime` features rather than defining separate portfolio or
  regime logic

## `cafefin.signal_robustness`

Purpose: parameter sweeps on top of `signal_backtest`.

Classes:

- `SignalRobustnessResult`

Public functions:

- `run_signal_robustness_pipeline(...)`
- `build_signal_robustness_report(...)`

Internal helpers:

- `_build_summary(grid)`
- `_pick_best_row(frame, primary, secondary, ascending)`
- `_cost_sensitivity_summary(frame)`
- `_build_run_id(signal, rebalance, top_n, cost_bps)`
- `_validate_signals(signals)`
- `_validate_rebalances(rebalances)`
- `_validate_top_ns(top_ns)`
- `_validate_cost_grid(cost_bps_grid)`
- `_answer_momentum_positive(summary)`
- `_answer_cost_robustness(momentum_slice)`
- `_answer_top_n_robustness(momentum_slice)`
- `_answer_rebalance_robustness(momentum_slice)`
- `_most_robust_signal(summary)`
- `_fragile_rows(usable)`
- `_plot_momentum_heatmap(...)`
- `_plot_cost_sensitivity(...)`
- `_configure_matplotlib(root)`
- `_format_cost(value)`

Developer note:

- this module intentionally reuses the existing signal-backtest pipeline rather
  than duplicating portfolio accounting logic

## `cafefin.cli`

Purpose: Typer CLI wiring for all public workflows.

Public command functions:

- `universe_template(...)`
- `fetch_universe(...)`
- `regime_audit(...)`
- `fetch(...)`
- `diagnose(...)`
- `backtest(...)`
- `forecast(...)`
- `gap_study(...)`
- `spread_study(...)`
- `signal_scan(...)`
- `signal_backtest(...)`
- `signal_monitor(...)`
- `signal_regime(...)`
- `signal_robustness(...)`

CLI summary helpers:

- `_echo_fetch_summary(result)`
- `_echo_universe_template_summary(result)`
- `_echo_fetch_universe_summary(result)`
- `_echo_regime_audit_summary(result)`
- `_echo_diagnostics_summary(result)`
- `_echo_backtest_summary(result)`
- `_echo_latest_forecast_summary(result)`
- `_echo_gap_study_summary(result)`
- `_echo_spread_study_summary(result)`
- `_echo_signal_scan_summary(result)`
- `_echo_signal_backtest_summary(result)`
- `_echo_signal_monitor_summary(result)`
- `_echo_signal_regime_summary(result)`
- `_echo_signal_robustness_summary(result)`

Argument parsing helpers:

- `_parse_horizon_args(horizons, extras)`
- `_parse_signal_scan_args(context, signals, horizons)`
- `_parse_signal_list_args(context, signals)`
- `_parse_signal_backtest_args(context, signals, guardrails)`
- `_parse_signal_monitor_args(context, signals, watchlist, require_guardrails)`
- `_parse_signal_robustness_args(context, signals, rebalances, top_ns, cost_bps_grid)`
- `_partition_signal_robustness_numeric_extras(numeric_extras, base_rebalance, base_top_n)`

Other helper:

- `_exit_not_implemented(command_name)`

Developer note:

- CLI functions should remain thin wrappers over pipeline functions

## Contributor Guidance

When adding a new workflow, keep the project pattern consistent:

- define a `run_*_pipeline(...)` function
- return a frozen result dataclass
- write outputs under the shared project layout
- add a CLI command in `cafefin.cli`
- add tests for both the pipeline and the CLI wrapper

Existing known duplication remains in:

- matplotlib setup helpers
- bootstrap CI helpers
- optional-float formatting helpers
