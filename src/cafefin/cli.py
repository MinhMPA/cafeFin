"""Command-line interface for cafefin workflows."""

from __future__ import annotations

from pathlib import Path

import typer

from cafefin.backtest import BacktestResult, run_backtest_pipeline
from cafefin.data import FetchResult, run_fetch_pipeline
from cafefin.diagnostics import (
    DataValidationError,
    DiagnosticsResult,
    run_diagnostics_pipeline,
)
from cafefin.forecast import LatestForecastResult, run_latest_forecast_pipeline
from cafefin.gap_study import GapStudyResult, run_gap_study_pipeline
from cafefin.regime import (
    GUARDRAIL_REGIME_COLUMNS,
    RegimeAuditResult,
    run_regime_audit_pipeline,
)
from cafefin.signal_backtest import SignalBacktestResult, run_signal_backtest_pipeline
from cafefin.signal_monitor import SignalMonitorResult, run_signal_monitor_pipeline
from cafefin.signal_regime import SignalRegimeResult, run_signal_regime_pipeline
from cafefin.signal_robustness import (
    SignalRobustnessResult,
    run_signal_robustness_pipeline,
)
from cafefin.signal_scan import SignalScanResult, run_signal_scan_pipeline
from cafefin.signals import SIGNAL_NAMES
from cafefin.spread_study import SpreadStudyResult, run_spread_study_pipeline
from cafefin.universe import (
    UniverseFetchResult,
    UniverseTemplateResult,
    run_fetch_universe_pipeline,
    write_universe_template,
)

app = typer.Typer(
    help=(
        "cafefin — Let the market steep while you sip. "
        "Vietnam equity signal research CLI for universe ingestion, signal scans, "
        "portfolio backtests, robustness sweeps, and optional CafeF/vnstock enrichment."
    ),
    no_args_is_help=True,
)


@app.command("universe-template")
def universe_template(
    output: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--output",
        file_okay=True,
        dir_okay=False,
        writable=True,
        resolve_path=True,
        help="Destination CSV path for the editable universe template.",
    ),
) -> None:
    """Write an editable default Vietnam equity universe template."""
    result = write_universe_template(output=output)
    _echo_universe_template_summary(result)


@app.command("fetch-universe")
def fetch_universe(
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    start: str | None = typer.Option(
        None,
        "--start",
        help="Optional start date in YYYY-MM-DD format.",
    ),
    end: str | None = typer.Option(
        None,
        "--end",
        help="Optional end date in YYYY-MM-DD format.",
    ),
    source: str = typer.Option(
        "vnstock",
        "--source",
        help="Public data source identifier for the universe fetch.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing universe data outputs.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root where universe data will be written.",
    ),
) -> None:
    """Fetch and persist a multi-ticker Vietnam equity research universe."""
    try:
        result = run_fetch_universe_pipeline(
            root=root,
            universe=universe,
            start=start,
            end=end,
            source=source,
            force=force,
        )
    except (DataValidationError, FileExistsError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_fetch_universe_summary(result)


@app.command("regime-audit")
def regime_audit(
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Audit universe-level market regime features from local price and volume data."""
    try:
        result = run_regime_audit_pipeline(root=root, universe=universe)
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_regime_audit_summary(result)


@app.command()
def fetch(
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Local ticker pair to fetch. Two ticker symbols for pair analysis.",
    ),
    start: str | None = typer.Option(
        None,
        "--start",
        help="Optional start date in YYYY-MM-DD format.",
    ),
    end: str | None = typer.Option(
        None,
        "--end",
        help="Optional end date in YYYY-MM-DD format.",
    ),
    source: str = typer.Option(
        "yahoo",
        "--source",
        help="Public data source identifier. Supported: 'yahoo' and 'vnstock'.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Overwrite existing fetch outputs under data/raw and data/processed.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root where data/raw and data/processed will be written.",
    ),
) -> None:
    """Fetch and persist pair OHLCV data for Vietnam equity research."""
    try:
        result = run_fetch_pipeline(
            root=root,
            start=start,
            end=end,
            tickers=tickers,
            source=source,
            force=force,
        )
    except (DataValidationError, FileExistsError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_fetch_summary(result)


@app.command()
def diagnose(
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Ticker pair to diagnose. Two ticker symbols for pair analysis.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing data/processed and receiving outputs/.",
    ),
) -> None:
    """Run pair diagnostics and write tables, figures, and a report."""
    result = run_diagnostics_pipeline(root=root, tickers=tickers)
    _echo_diagnostics_summary(result)


@app.command()
def backtest(
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Ticker pair to backtest. Two ticker symbols for pair analysis.",
    ),
    train_window: int = typer.Option(
        500,
        "--train-window",
        min=1,
        help="Number of trading days used in each rolling training window.",
    ),
    horizon: int = typer.Option(
        1,
        "--horizon",
        min=1,
        help="Forecast horizon in trading days for cumulative log returns.",
    ),
    models: list[str] = typer.Option(
        ["naive_zero", "rolling_mean", "var", "spread_ecm", "gap_rule"],
        "--models",
        help="Models to compare in the walk-forward backtest.",
    ),
    threshold: float = typer.Option(
        2.0,
        "--threshold",
        help="Gap-event z-score threshold used by the gap_rule model.",
    ),
    min_abs_pct: float = typer.Option(
        0.015,
        "--min-abs-pct",
        help="Minimum absolute raw-percent gap used by the gap_rule model.",
    ),
    gap_vol_window: int = typer.Option(
        60,
        "--gap-vol-window",
        min=2,
        help="Rolling volatility window for gap-rule event normalization.",
    ),
    min_events: int = typer.Option(
        10,
        "--min-events",
        min=1,
        help="Minimum historical matching events required before gap_rule predicts nonzero.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing data/processed and receiving outputs/.",
    ),
) -> None:
    """Run walk-forward backtesting across return and gap-event models."""
    result = run_backtest_pipeline(
        root=root,
        tickers=tickers,
        train_window=train_window,
        horizon=horizon,
        models=tuple(models),
        threshold=threshold,
        min_abs_pct=min_abs_pct,
        gap_vol_window=gap_vol_window,
        min_events=min_events,
    )
    _echo_backtest_summary(result)


@app.command()
def forecast(
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Ticker pair to forecast. Two ticker symbols for pair analysis.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing data/processed and receiving outputs/.",
    ),
) -> None:
    """Generate the latest one-step-ahead forecast report for a ticker pair."""
    try:
        result = run_latest_forecast_pipeline(root=root, tickers=tickers)
    except FileNotFoundError as error:
        typer.echo(
            "Processed data missing. Expected local input at "
            f"`{root / 'data' / 'processed' / 'adj_close.csv'}`."
        )
        raise typer.Exit(code=1) from error
    _echo_latest_forecast_summary(result)


@app.command("gap-study")
def gap_study(
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Ticker pair to study. Two ticker symbols for pair analysis.",
    ),
    threshold: float = typer.Option(
        2.0,
        "--threshold",
        help="Volatility-normalized z-score threshold.",
    ),
    vol_window: int = typer.Option(
        60,
        "--vol-window",
        min=2,
        help="Rolling close-to-close volatility window used for return-event normalization.",
    ),
    gap_vol_window: int = typer.Option(
        60,
        "--gap-vol-window",
        min=2,
        help="Rolling gap volatility window used for gap-event normalization.",
    ),
    min_abs_pct: float = typer.Option(
        0.015,
        "--min-abs-pct",
        help="Minimum absolute raw-percent move required for an event.",
    ),
    horizons: list[int] = typer.Option(
        [1, 2, 3, 5, 10],
        "--horizons",
        help="Forward horizons to evaluate after each event.",
    ),
    min_events: int = typer.Option(
        20,
        "--min-events",
        min=1,
        help="Warn in the report when an event type has fewer than this many events.",
    ),
    non_overlap: bool = typer.Option(
        False,
        "--non-overlap",
        help="Drop overlapping events using the maximum requested horizon.",
    ),
    threshold_grid: list[float] = typer.Option(
        [],
        "--threshold-grid",
        help="Optional threshold grid for sensitivity analysis.",
    ),
    min_abs_pct_grid: list[float] = typer.Option(
        [],
        "--min-abs-pct-grid",
        help="Optional minimum-percent grid for sensitivity analysis.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing data/raw and receiving outputs/.",
    ),
) -> None:
    """Run the gap-event study using raw OHLCV data."""
    try:
        result = run_gap_study_pipeline(
            root=root,
            tickers=tickers,
            threshold=threshold,
            vol_window=vol_window,
            gap_vol_window=gap_vol_window,
            min_abs_pct=min_abs_pct,
            horizons=tuple(horizons),
            min_events=min_events,
            non_overlap=non_overlap,
            threshold_grid=tuple(threshold_grid),
            min_abs_pct_grid=tuple(min_abs_pct_grid),
        )
    except (DataValidationError, FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_gap_study_summary(result)


@app.command(
    "spread-study",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def spread_study(
    context: typer.Context,
    tickers: tuple[str, str] = typer.Option(
        ("VHM", "VIC"),
        "--tickers",
        help="Ticker pair to study. Two ticker symbols for pair analysis.",
    ),
    beta_mode: str = typer.Option(
        "static_full_sample",
        "--beta-mode",
        help="Hedge-ratio beta mode: static_full_sample, rolling, or expanding.",
    ),
    beta_window: int = typer.Option(
        504,
        "--beta-window",
        min=20,
        help="Rolling beta window used when --beta-mode rolling.",
    ),
    min_beta_obs: int = typer.Option(
        252,
        "--min-beta-obs",
        min=20,
        help="Minimum prior observations used when --beta-mode expanding.",
    ),
    z_window: int = typer.Option(
        252,
        "--z-window",
        min=5,
        help="Trailing window used for spread z-score normalization.",
    ),
    z_entry: float = typer.Option(
        2.0,
        "--z-entry",
        help="Entry threshold for high-spread and low-spread events.",
    ),
    z_exit: float = typer.Option(
        0.5,
        "--z-exit",
        help="Exit threshold used for time-to-reversion diagnostics.",
    ),
    horizons: list[int] = typer.Option(
        [1, 5, 10, 20, 60],
        "--horizons",
        help="Forward horizons to evaluate after each spread event.",
    ),
    non_overlap: bool = typer.Option(
        False,
        "--non-overlap",
        help="Drop overlapping same-type events within the maximum requested horizon.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing data/processed and receiving outputs/.",
    ),
) -> None:
    """Run the spread mean-reversion study."""
    parsed_horizons = _parse_horizon_args(horizons, context.args)
    try:
        result = run_spread_study_pipeline(
            root=root,
            tickers=tickers,
            beta_mode=beta_mode,
            beta_window=beta_window,
            min_beta_obs=min_beta_obs,
            z_window=z_window,
            z_entry=z_entry,
            z_exit=z_exit,
            horizons=parsed_horizons,
            non_overlap=non_overlap,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_spread_study_summary(result)


@app.command(
    "signal-scan",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def signal_scan(
    context: typer.Context,
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    signals: list[str] = typer.Option(
        [
            "reversal_1d",
            "momentum_5d",
            "momentum_20d",
            "gap_z",
            "volume_z",
            "vol_adjusted_momentum_5d",
        ],
        "--signals",
        help="Signal identifiers to rank cross-sectionally.",
    ),
    horizons: list[int] = typer.Option(
        [1, 5, 10, 20],
        "--horizons",
        help="Forward horizons in trading days.",
    ),
    top_n: int = typer.Option(
        3,
        "--top-n",
        min=1,
        help="Number of top-ranked tickers selected each rebalance date.",
    ),
    cost_bps: float = typer.Option(
        30.0,
        "--cost-bps",
        help="One-way transaction-cost assumption in basis points.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Run a cross-sectional research scan over a configured Vietnam equity universe."""
    parsed_signals, parsed_horizons = _parse_signal_scan_args(
        context=context,
        signals=signals,
        horizons=horizons,
    )
    try:
        result = run_signal_scan_pipeline(
            root=root,
            universe=universe,
            signals=parsed_signals,
            horizons=parsed_horizons,
            top_n=top_n,
            cost_bps=cost_bps,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_signal_scan_summary(result)


@app.command(
    "signal-backtest",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def signal_backtest(
    context: typer.Context,
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    signals: list[str] = typer.Option(
        ["momentum_20d", "momentum_5d", "vol_adjusted_momentum_5d"],
        "--signals",
        help="Signal identifiers to portfolio-backtest.",
    ),
    rebalance: int = typer.Option(
        20,
        "--rebalance",
        min=1,
        help="Rebalance frequency in trading days.",
    ),
    top_n: int = typer.Option(
        3,
        "--top-n",
        min=1,
        help="Number of names held in the long-only portfolio.",
    ),
    cost_bps: float = typer.Option(
        30.0,
        "--cost-bps",
        help="One-way transaction-cost assumption in basis points.",
    ),
    start_date: str | None = typer.Option(
        None,
        "--start-date",
        help="Optional inclusive backtest start date in YYYY-MM-DD format.",
    ),
    end_date: str | None = typer.Option(
        None,
        "--end-date",
        help="Optional inclusive backtest end date in YYYY-MM-DD format.",
    ),
    min_names: int = typer.Option(
        5,
        "--min-names",
        min=1,
        help="Minimum number of valid same-date signal values required to rebalance.",
    ),
    benchmark: str = typer.Option(
        "equal_weight",
        "--benchmark",
        help="Benchmark identifier. Currently only equal_weight is supported.",
    ),
    long_only: bool = typer.Option(
        True,
        "--long-only/--no-long-only",
        help="Keep the portfolio long-only.",
    ),
    guardrails: list[str] = typer.Option(
        [],
        "--guardrails",
        help="Optional regime guardrails. If any fail on a rebalance date, the portfolio moves to cash until the next rebalance.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Run a walk-forward long-only cross-sectional signal portfolio backtest."""
    parsed_signals, parsed_guardrails = _parse_signal_backtest_args(
        context=context,
        signals=signals,
        guardrails=guardrails,
    )
    try:
        result = run_signal_backtest_pipeline(
            root=root,
            universe=universe,
            signals=parsed_signals,
            rebalance=rebalance,
            top_n=top_n,
            cost_bps=cost_bps,
            start_date=start_date,
            end_date=end_date,
            min_names=min_names,
            benchmark=benchmark,
            long_only=long_only,
            guardrails=parsed_guardrails,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_signal_backtest_summary(result)


@app.command(
    "signal-monitor",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def signal_monitor(
    context: typer.Context,
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    signals: list[str] = typer.Option(
        [],
        "--signals",
        help="Signal identifiers to monitor.",
    ),
    watchlist: list[str] = typer.Option(
        [],
        "--watchlist",
        help="Optional ticker subset to include in the latest monitoring snapshot.",
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Optional YAML monitoring config with default signals, watchlist, and alert thresholds.",
    ),
    top_n: int = typer.Option(
        5,
        "--top-n",
        min=1,
        help="Top-rank cutoff used by default candidate logic.",
    ),
    output_date: str | None = typer.Option(
        None,
        "--output-date",
        help="Optional monitoring snapshot date in YYYY-MM-DD format. Defaults to the latest available date.",
    ),
    require_guardrails: list[str] = typer.Option(
        [],
        "--require-guardrails",
        help="Optional global guardrails that must pass for candidate labels.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Build a latest monitoring snapshot from saved signals and regime features."""
    parsed_signals, parsed_watchlist, parsed_guardrails = _parse_signal_monitor_args(
        context=context,
        signals=signals,
        watchlist=watchlist,
        require_guardrails=require_guardrails,
    )
    try:
        result = run_signal_monitor_pipeline(
            root=root,
            universe=universe,
            signals=parsed_signals,
            watchlist=parsed_watchlist,
            config=config,
            top_n=top_n,
            output_date=output_date,
            require_guardrails=parsed_guardrails,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_signal_monitor_summary(result)


@app.command("signal-regime")
def signal_regime(
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    signal: str = typer.Option(
        "momentum_20d",
        "--signal",
        help="Single signal identifier to analyze by regime.",
    ),
    rebalance: int = typer.Option(
        20,
        "--rebalance",
        min=1,
        help="Rebalance frequency in trading days.",
    ),
    top_n: int = typer.Option(
        3,
        "--top-n",
        min=1,
        help="Number of names held in the long-only portfolio.",
    ),
    cost_bps: float = typer.Option(
        30.0,
        "--cost-bps",
        help="One-way transaction-cost assumption in basis points.",
    ),
    start_date: str | None = typer.Option(
        None,
        "--start-date",
        help="Optional inclusive analysis start date in YYYY-MM-DD format.",
    ),
    end_date: str | None = typer.Option(
        None,
        "--end-date",
        help="Optional inclusive analysis end date in YYYY-MM-DD format.",
    ),
    min_names: int = typer.Option(
        5,
        "--min-names",
        min=1,
        help="Minimum number of valid same-date signal values required to rebalance.",
    ),
    benchmark: str = typer.Option(
        "equal_weight",
        "--benchmark",
        help="Benchmark identifier. Currently only equal_weight is supported.",
    ),
    long_only: bool = typer.Option(
        True,
        "--long-only/--no-long-only",
        help="Keep the portfolio long-only.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Analyze whether a signal works better or worse across market regimes."""
    try:
        result = run_signal_regime_pipeline(
            root=root,
            universe=universe,
            signal=signal,
            rebalance=rebalance,
            top_n=top_n,
            cost_bps=cost_bps,
            start_date=start_date,
            end_date=end_date,
            min_names=min_names,
            benchmark=benchmark,
            long_only=long_only,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_signal_regime_summary(result)


@app.command(
    "signal-robustness",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": False},
)
def signal_robustness(
    context: typer.Context,
    universe: Path = typer.Option(
        Path("configs/vn30_universe.csv"),
        "--universe",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        help="Universe CSV listing tickers and active flags.",
    ),
    signals: list[str] = typer.Option(
        ["momentum_20d", "momentum_5d", "vol_adjusted_momentum_5d"],
        "--signals",
        help="Signal identifiers to robustness-sweep.",
    ),
    rebalances: list[int] = typer.Option(
        [5, 10, 20, 40],
        "--rebalances",
        help="Rebalance intervals in trading days.",
    ),
    top_ns: list[int] = typer.Option(
        [2, 3, 5],
        "--top-ns",
        help="Long-only portfolio sizes to evaluate.",
    ),
    cost_bps_grid: list[float] = typer.Option(
        [10.0, 30.0, 50.0, 100.0],
        "--cost-bps-grid",
        help="Transaction-cost assumptions in basis points.",
    ),
    start_date: str | None = typer.Option(
        None,
        "--start-date",
        help="Optional inclusive backtest start date in YYYY-MM-DD format.",
    ),
    end_date: str | None = typer.Option(
        None,
        "--end-date",
        help="Optional inclusive backtest end date in YYYY-MM-DD format.",
    ),
    min_names: int = typer.Option(
        5,
        "--min-names",
        min=1,
        help="Minimum number of valid same-date signal values required to rebalance.",
    ),
    benchmark: str = typer.Option(
        "equal_weight",
        "--benchmark",
        help="Benchmark identifier. Currently only equal_weight is supported.",
    ),
    long_only: bool = typer.Option(
        True,
        "--long-only/--no-long-only",
        help="Keep the portfolio long-only.",
    ),
    root: Path = typer.Option(
        Path("."),
        "--root",
        file_okay=False,
        dir_okay=True,
        writable=True,
        resolve_path=True,
        help="Project root containing processed universe data and receiving outputs/.",
    ),
) -> None:
    """Run a robustness sweep over signal-backtest parameter choices."""
    parsed_signals, parsed_rebalances, parsed_top_ns, parsed_cost_bps_grid = (
        _parse_signal_robustness_args(
            context=context,
            signals=signals,
            rebalances=rebalances,
            top_ns=top_ns,
            cost_bps_grid=cost_bps_grid,
        )
    )
    try:
        result = run_signal_robustness_pipeline(
            root=root,
            universe=universe,
            signals=parsed_signals,
            rebalances=parsed_rebalances,
            top_ns=parsed_top_ns,
            cost_bps_grid=parsed_cost_bps_grid,
            start_date=start_date,
            end_date=end_date,
            min_names=min_names,
            benchmark=benchmark,
            long_only=long_only,
        )
    except (FileNotFoundError, ValueError) as error:
        typer.echo(str(error))
        raise typer.Exit(code=1) from error
    _echo_signal_robustness_summary(result)


def _echo_fetch_summary(result: FetchResult) -> None:
    """Print a concise fetch summary for CLI users."""
    typer.echo(f"Fetched {result.raw_rows} normalized rows.")
    typer.echo(
        f"Processed {result.processed_rows} overlapping dates "
        f"from {result.start_date:%Y-%m-%d} to {result.end_date:%Y-%m-%d}."
    )
    typer.echo(f"Source: {result.source}")
    typer.echo(f"Provenance: {result.provenance}")
    typer.echo(f"Tickers: {', '.join(result.tickers)}")
    typer.echo(f"Raw output: {result.raw_path}")
    typer.echo(f"Processed output: {result.processed_path}")
    typer.echo(f"Metadata output: {result.metadata_path}")
    missing_summary = ", ".join(
        f"{column}={count}" for column, count in result.missing_value_counts.items()
    )
    typer.echo(f"Missing values: {missing_summary}")
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}")


def _echo_universe_template_summary(result: UniverseTemplateResult) -> None:
    """Print a concise universe-template summary for CLI users."""
    typer.echo(f"Universe template output: {result.output_path}")
    typer.echo(f"Rows written: {result.row_count}")


def _echo_fetch_universe_summary(result: UniverseFetchResult) -> None:
    """Print a concise fetch-universe summary for CLI users."""
    typer.echo(f"Fetched {result.raw_rows} normalized universe rows.")
    typer.echo(
        f"Processed {result.processed_rows} dates from "
        f"{result.start_date:%Y-%m-%d} to {result.end_date:%Y-%m-%d}."
    )
    typer.echo(f"Source: {result.source}")
    typer.echo(f"Provenance: {result.provenance}")
    typer.echo(f"Valid tickers: {', '.join(result.valid_tickers)}")
    if result.failed_tickers:
        typer.echo(f"Failed tickers: {', '.join(result.failed_tickers)}")
    typer.echo(f"Raw output: {result.raw_path}")
    typer.echo(f"Raw metadata output: {result.raw_metadata_path}")
    typer.echo(f"Processed directory: {result.processed_dir}")
    typer.echo(f"Processed metadata output: {result.processed_metadata_path}")
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}")


def _echo_regime_audit_summary(result: RegimeAuditResult) -> None:
    """Print a concise summary of regime-audit outputs."""
    typer.echo(f"Regime features table: {result.regime_features_path}")
    typer.echo(f"Regime summary table: {result.summary_path}")
    typer.echo(f"Regime volatility figure: {result.volatility_figure_path}")
    typer.echo(f"Regime breadth figure: {result.breadth_figure_path}")
    typer.echo(f"Regime liquidity figure: {result.liquidity_figure_path}")
    typer.echo(f"Regime audit report: {result.report_path}")


def _echo_diagnostics_summary(result: DiagnosticsResult) -> None:
    """Print a concise diagnostics summary for CLI users."""
    typer.echo(f"Lagged correlation table: {result.lagged_correlation_path}")
    typer.echo(
        f"Rolling lagged correlation table: {result.rolling_lagged_correlation_path}"
    )
    typer.echo(f"Granger tests table: {result.granger_tests_path}")
    typer.echo(f"Cointegration table: {result.cointegration_path}")
    typer.echo(f"Spread diagnostics table: {result.spread_diagnostics_path}")
    typer.echo(
        f"Rolling correlation summary table: {result.rolling_correlation_summary_path}"
    )
    typer.echo(f"Lagged correlation figure: {result.lagged_correlation_figure_path}")
    typer.echo(f"Rolling best lag figure: {result.rolling_best_lag_figure_path}")
    typer.echo(f"Spread z-score figure: {result.spread_zscore_figure_path}")
    typer.echo(f"Rolling correlation figure: {result.rolling_correlation_figure_path}")
    typer.echo(f"Diagnostics report: {result.report_path}")


def _echo_backtest_summary(result: BacktestResult) -> None:
    """Print a concise backtest summary for CLI users."""
    typer.echo(f"Backtest predictions: {result.predictions_path}")
    typer.echo(f"Backtest metrics: {result.metrics_path}")
    typer.echo(f"Backtest pair metrics: {result.pair_metrics_path}")
    typer.echo(f"Backtest gap-rule metrics: {result.gap_rule_metrics_path}")
    typer.echo(f"Backtest report: {result.report_path}")
    typer.echo(
        f"Evaluated {result.n_forecasts} forecast dates at horizon {result.horizon}."
    )
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}")


def _echo_latest_forecast_summary(result: LatestForecastResult) -> None:
    """Print a concise latest forecast summary for CLI users."""
    typer.echo(f"Latest forecast table: {result.forecast_path}")
    typer.echo(f"Latest forecast report: {result.report_path}")
    typer.echo(f"Model used: {result.model_used}")
    typer.echo(f"Data end date: {result.data_end_date:%Y-%m-%d}")
    typer.echo(f"Data provenance: {result.data_provenance}")


def _echo_gap_study_summary(result: GapStudyResult) -> None:
    """Print a concise summary of gap-study outputs."""
    typer.echo(f"Gap study summary table: {result.summary_path}")
    typer.echo(f"Gap study events table: {result.events_path}")
    typer.echo(f"Gap study report: {result.report_path}")
    typer.echo(f"Gap study CC-returns figure: {result.cc_returns_figure_path}")
    typer.echo(f"Gap study gap-response figure: {result.gap_response_figure_path}")
    typer.echo(f"Gap study hit-rates figure: {result.hit_rates_figure_path}")
    if result.sensitivity_path is not None:
        typer.echo(f"Gap threshold sensitivity table: {result.sensitivity_path}")
    if result.event_sensitivity_path is not None:
        typer.echo(
            f"Event threshold sensitivity table: {result.event_sensitivity_path}"
        )


def _echo_spread_study_summary(result: SpreadStudyResult) -> None:
    """Print a concise summary of spread-study outputs."""
    typer.echo(f"Spread study summary table: {result.summary_path}")
    typer.echo(f"Spread study mode summary table: {result.mode_summary_path}")
    typer.echo(f"Spread study events table: {result.events_path}")
    typer.echo(f"Spread study episodes table: {result.episodes_path}")
    typer.echo(f"Spread study report: {result.report_path}")
    typer.echo(f"Spread study mode report: {result.mode_report_path}")
    typer.echo(f"Spread z-score figure: {result.spread_zscore_figure_path}")
    typer.echo(
        f"Spread forward-reversion figure: {result.forward_reversion_figure_path}"
    )


def _echo_signal_scan_summary(result: SignalScanResult) -> None:
    """Print a concise summary of signal-scan outputs."""
    typer.echo(f"Signal scan results table: {result.results_path}")
    typer.echo(f"Signal scan daily returns table: {result.daily_returns_path}")
    typer.echo(f"Signal scan IC table: {result.ic_path}")
    typer.echo(
        f"Signal scan cumulative returns figure: {result.cumulative_returns_figure_path}"
    )
    typer.echo(f"Signal scan IC figure: {result.ic_figure_path}")
    typer.echo(
        f"Signal scan excess returns figure: {result.excess_returns_figure_path}"
    )
    typer.echo(f"Signal scan drawdowns figure: {result.drawdowns_figure_path}")
    typer.echo(f"Signal scan report: {result.report_path}")


def _echo_signal_backtest_summary(result: SignalBacktestResult) -> None:
    """Print a concise summary of signal-backtest outputs."""
    typer.echo(f"Signal backtest daily returns table: {result.daily_returns_path}")
    typer.echo(f"Signal backtest rebalances table: {result.rebalances_path}")
    typer.echo(f"Signal backtest metrics table: {result.metrics_path}")
    typer.echo(
        f"Signal backtest cumulative returns figure: {result.cumulative_returns_figure_path}"
    )
    typer.echo(f"Signal backtest drawdowns figure: {result.drawdowns_figure_path}")
    typer.echo(f"Signal backtest turnover figure: {result.turnover_figure_path}")
    typer.echo(f"Signal backtest report: {result.report_path}")


def _echo_signal_monitor_summary(result: SignalMonitorResult) -> None:
    """Print a concise summary of signal-monitor outputs."""
    typer.echo(f"Signal monitor latest table: {result.table_path}")
    typer.echo(f"Daily snapshot report: {result.report_path}")
    typer.echo(f"Daily snapshot json: {result.json_path}")
    typer.echo(f"Output date: {result.output_date:%Y-%m-%d}")
    typer.echo(f"Signals monitored: {', '.join(result.signal_names)}")
    typer.echo(f"Snapshot rows: {result.row_count}")
    typer.echo(f"Flagged rows: {result.flagged_count}")


def _echo_signal_regime_summary(result: SignalRegimeResult) -> None:
    """Print a concise summary of signal-regime outputs."""
    typer.echo(f"Signal regime performance table: {result.performance_path}")
    typer.echo(
        f"Signal regime excess returns figure: {result.excess_returns_figure_path}"
    )
    typer.echo(f"Signal regime report: {result.report_path}")


def _echo_signal_robustness_summary(result: SignalRobustnessResult) -> None:
    """Print a concise summary of signal-robustness outputs."""
    typer.echo(f"Signal robustness grid table: {result.grid_path}")
    typer.echo(f"Signal robustness summary table: {result.summary_path}")
    typer.echo(f"Signal robustness heatmap figure: {result.heatmap_figure_path}")
    typer.echo(
        f"Signal robustness cost sensitivity figure: {result.cost_sensitivity_figure_path}"
    )
    typer.echo(f"Signal robustness report: {result.report_path}")


def _parse_horizon_args(horizons: list[int], extras: list[str]) -> tuple[int, ...]:
    """Support both repeated `--horizons` flags and one-shot `--horizons 1 5 10` input."""
    if not extras:
        return tuple(horizons)
    try:
        extra_horizons = [int(value) for value in extras]
    except ValueError as error:
        raise ValueError(
            "Unexpected extra arguments. Horizons must be integers."
        ) from error
    return tuple(horizons + extra_horizons)


def _parse_signal_scan_args(
    *,
    context: typer.Context,
    signals: list[str],
    horizons: list[int],
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Support `--signals a b c --horizons 1 5 10` input in addition to repeated flags."""
    if not context.args:
        return tuple(signals), tuple(horizons)

    signal_extras: list[str] = []
    horizon_extras: list[int] = []
    seen_integer = False
    for value in context.args:
        try:
            parsed = int(value)
        except ValueError:
            if seen_integer:
                raise ValueError(
                    "Unexpected extra arguments. Put signal names before horizon integers."
                ) from None
            signal_extras.append(value)
            continue
        seen_integer = True
        horizon_extras.append(parsed)

    return tuple(signals + signal_extras), tuple(horizons + horizon_extras)


def _parse_signal_list_args(
    *,
    context: typer.Context,
    signals: list[str],
) -> tuple[str, ...]:
    """Support `--signals a b c` input for signal commands."""
    if not context.args:
        return tuple(signals)
    return tuple(signals + list(context.args))


def _parse_signal_backtest_args(
    *,
    context: typer.Context,
    signals: list[str],
    guardrails: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Support one-shot signal or guardrail lists for signal-backtest."""
    if not context.args:
        return tuple(signals), tuple(guardrails)
    if guardrails:
        return tuple(signals), tuple(guardrails + list(context.args))
    return tuple(signals + list(context.args)), tuple()


def _parse_signal_monitor_args(
    *,
    context: typer.Context,
    signals: list[str],
    watchlist: list[str],
    require_guardrails: list[str],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Support one-shot signal, watchlist, and guardrail lists for signal-monitor."""
    if not context.args:
        return tuple(signals), tuple(watchlist), tuple(require_guardrails)

    signal_extras: list[str] = []
    watchlist_extras: list[str] = []
    guardrail_extras: list[str] = []
    known_signals = set(SIGNAL_NAMES)
    known_guardrails = set(GUARDRAIL_REGIME_COLUMNS)

    for value in context.args:
        if value in known_signals:
            signal_extras.append(value)
        elif value in known_guardrails:
            guardrail_extras.append(value)
        else:
            watchlist_extras.append(value)

    return (
        tuple(signals + signal_extras),
        tuple(watchlist + watchlist_extras),
        tuple(require_guardrails + guardrail_extras),
    )


def _parse_signal_robustness_args(
    *,
    context: typer.Context,
    signals: list[str],
    rebalances: list[int],
    top_ns: list[int],
    cost_bps_grid: list[float],
) -> tuple[tuple[str, ...], tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """Support one-shot multi-value flags for signal-robustness."""
    if not context.args:
        return tuple(signals), tuple(rebalances), tuple(top_ns), tuple(cost_bps_grid)

    extras = list(context.args)
    signal_extras: list[str] = []
    while extras:
        try:
            float(extras[0])
        except ValueError:
            signal_extras.append(extras.pop(0))
            continue
        break

    numeric_extras = extras
    extra_rebalances, extra_top_ns, extra_costs = (
        _partition_signal_robustness_numeric_extras(
            numeric_extras=numeric_extras,
            base_rebalance=rebalances[0],
            base_top_n=max(top_ns),
        )
    )

    return (
        tuple(signals + signal_extras),
        tuple(rebalances + extra_rebalances),
        tuple(top_ns + extra_top_ns),
        tuple(cost_bps_grid + extra_costs),
    )


def _partition_signal_robustness_numeric_extras(
    *,
    numeric_extras: list[str],
    base_rebalance: int,
    base_top_n: int,
) -> tuple[list[int], list[int], list[float]]:
    """Partition leftover numeric tokens into rebalance, top_n, and cost groups."""
    if not numeric_extras:
        return [], [], []

    as_floats = [float(value) for value in numeric_extras]
    rebalance_end = len(as_floats)
    for index in range(1, len(as_floats)):
        if as_floats[index] < as_floats[index - 1]:
            rebalance_end = index
            break

    rebalance_values = [int(value) for value in as_floats[:rebalance_end]]
    remaining = as_floats[rebalance_end:]
    if not remaining:
        return rebalance_values, [], []

    top_n_end = len(remaining)
    for index, value in enumerate(remaining):
        if value > max(base_rebalance, base_top_n):
            top_n_end = index
            break

    top_n_values = [int(value) for value in remaining[:top_n_end]]
    cost_values = [float(value) for value in remaining[top_n_end:]]
    return rebalance_values, top_n_values, cost_values


def _exit_not_implemented(command_name: str) -> None:
    """Exit cleanly for commands reserved for later tasks."""
    typer.echo(f"The '{command_name}' command is not implemented yet.")
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
