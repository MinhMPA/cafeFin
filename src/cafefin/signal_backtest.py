"""Walk-forward portfolio backtesting for cross-sectional universe signals."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.regime import GUARDRAIL_REGIME_COLUMNS, load_or_compute_regime_features
from cafefin.signal_scan import _prepare_matrix, _try_load_matrix
from cafefin.signals import (
    SIGNAL_NAMES,
    build_signal_matrices,
    load_universe_matrix,
    run_signal_generation_pipeline,
)
from cafefin.universe import load_universe


@dataclass(frozen=True)
class SignalBacktestResult:
    """Summary of signal-backtest outputs."""

    daily_returns_path: Path
    rebalances_path: Path
    metrics_path: Path
    report_path: Path
    cumulative_returns_figure_path: Path
    drawdowns_figure_path: Path
    turnover_figure_path: Path


def run_signal_backtest_pipeline(
    *,
    root: str | Path = ".",
    universe: str | Path,
    signals: tuple[str, ...],
    rebalance: int = 20,
    top_n: int = 3,
    cost_bps: float = 30.0,
    start_date: str | None = None,
    end_date: str | None = None,
    min_names: int = 5,
    benchmark: str = "equal_weight",
    long_only: bool = True,
    guardrails: tuple[str, ...] = (),
    output_dir: str | Path | None = None,
) -> SignalBacktestResult:
    """Run a walk-forward long-only signal portfolio backtest."""
    root_path = Path(root)
    if benchmark != "equal_weight":
        raise ValueError("Only benchmark='equal_weight' is currently supported.")
    if not long_only:
        raise ValueError("Only long-only signal backtests are currently supported.")
    if rebalance <= 0:
        raise ValueError("rebalance must be a positive integer.")
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if min_names <= 0:
        raise ValueError("min_names must be a positive integer.")

    requested_signals = _validate_requested_signals(signals)
    requested_guardrails = _validate_requested_guardrails(guardrails)
    universe_frame = load_universe(universe)
    active_tickers = tuple(
        universe_frame.loc[universe_frame["active"], "ticker"].astype(str).tolist()
    )
    if len(active_tickers) < 2:
        raise ValueError("Universe must contain at least two active tickers.")

    signal_path = root_path / "data" / "processed" / "universe" / "signals.csv"
    if not signal_path.exists():
        run_signal_generation_pipeline(root=root_path)

    adj_close_frame = load_universe_matrix(root_path, "adj_close")
    signal_matrices = _load_requested_signal_matrices(
        root=root_path,
        requested_signals=requested_signals,
        adj_close_frame=adj_close_frame,
    )

    prices = _prepare_matrix(adj_close_frame)
    prices = _filter_date_range(prices, start_date=start_date, end_date=end_date)
    simple_returns = prices.pct_change()
    regime_features = _load_guardrail_features(
        root=root_path,
        universe=universe,
        prices=prices,
        requested_guardrails=requested_guardrails,
    )

    metadata = _load_universe_metadata(root_path)
    daily_rows: list[dict[str, object]] = []
    rebalance_rows: list[dict[str, object]] = []
    period_rows: list[dict[str, object]] = []
    metric_rows: list[dict[str, object]] = []

    output_base = _resolve_output_base(root=root_path, output_dir=output_dir)
    outputs_tables = output_base / "tables"
    outputs_figures = output_base / "figures"
    outputs_reports = output_base / "reports"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)
    outputs_reports.mkdir(parents=True, exist_ok=True)

    for signal_name in requested_signals:
        signal_matrix = signal_matrices.get(signal_name)
        if signal_matrix is None:
            metric_rows.append(
                _empty_metric_row(
                    signal_name,
                    status="missing_signal",
                    guardrails=requested_guardrails,
                )
            )
            continue

        signal_subset = _filter_date_range(
            signal_matrix.reindex(prices.index),
            start_date=start_date,
            end_date=end_date,
        )
        signal_subset = signal_subset.loc[
            :, [t for t in active_tickers if t in signal_subset.columns]
        ]
        returns_subset = simple_returns.loc[signal_subset.index, signal_subset.columns]
        if signal_subset.empty or len(signal_subset.index) < 2:
            metric_rows.append(
                _empty_metric_row(
                    signal_name,
                    status="insufficient_dates",
                    guardrails=requested_guardrails,
                )
            )
            continue

        schedule_positions = list(range(0, len(signal_subset.index), rebalance))
        previous_holdings: tuple[str, ...] | None = None
        signal_daily_rows: list[dict[str, object]] = []
        signal_rebalance_rows: list[dict[str, object]] = []
        signal_period_rows: list[dict[str, object]] = []
        skipped_rebalances = 0
        guardrail_label = "|".join(requested_guardrails)

        for rebalance_number, start_pos in enumerate(schedule_positions):
            if start_pos >= len(signal_subset.index) - 1:
                break
            rebalance_date = signal_subset.index[start_pos]
            current_signals = signal_subset.iloc[start_pos].dropna()
            next_start = (
                schedule_positions[rebalance_number + 1]
                if rebalance_number + 1 < len(schedule_positions)
                else len(signal_subset.index) - 1
            )
            holding_dates = signal_subset.index[start_pos + 1 : next_start + 1]
            if len(holding_dates) == 0:
                continue

            passed_guardrails, failed_guardrails = _evaluate_guardrails(
                regime_features=regime_features,
                rebalance_date=rebalance_date,
                requested_guardrails=requested_guardrails,
            )
            if not passed_guardrails:
                signal_rebalance_rows.append(
                    {
                        "rebalance_date": rebalance_date,
                        "signal": signal_name,
                        "selected_tickers": "",
                        "previous_tickers": ""
                        if previous_holdings is None
                        else "|".join(previous_holdings),
                        "turnover": 0.0,
                        "cost": 0.0,
                        "signal_values": "{}",
                        "guardrails": guardrail_label,
                        "guardrails_passed": False,
                        "failed_guardrails": "|".join(failed_guardrails),
                        "cash_mode": True,
                        "status": "cash_guardrail",
                    }
                )

                period_benchmark: list[float] = []
                for day in holding_dates:
                    benchmark_returns = returns_subset.loc[day].dropna()
                    if benchmark_returns.empty:
                        continue
                    benchmark_return = float(benchmark_returns.mean())
                    signal_daily_rows.append(
                        {
                            "date": day,
                            "signal": signal_name,
                            "portfolio_return_gross": 0.0,
                            "portfolio_return_net": 0.0,
                            "benchmark_return": benchmark_return,
                            "excess_return_gross": -benchmark_return,
                            "excess_return_net": -benchmark_return,
                            "holdings": "",
                            "turnover": 0.0,
                            "cost": 0.0,
                            "guardrails": guardrail_label,
                            "guardrails_passed": False,
                            "failed_guardrails": "|".join(failed_guardrails),
                            "cash_mode": True,
                        }
                    )
                    period_benchmark.append(benchmark_return)

                if period_benchmark:
                    signal_period_rows.append(
                        {
                            "signal": signal_name,
                            "rebalance_date": rebalance_date,
                            "portfolio_period_return_net": 0.0,
                            "benchmark_period_return": _compound_simple_returns(
                                np.array(period_benchmark)
                            ),
                        }
                    )
                previous_holdings = None
                continue

            required_names = max(min_names, top_n)
            if len(current_signals) < required_names:
                skipped_rebalances += 1
                signal_rebalance_rows.append(
                    {
                        "rebalance_date": rebalance_date,
                        "signal": signal_name,
                        "selected_tickers": "",
                        "previous_tickers": ""
                        if previous_holdings is None
                        else "|".join(previous_holdings),
                        "turnover": float("nan"),
                        "cost": 0.0,
                        "signal_values": "{}",
                        "guardrails": guardrail_label,
                        "guardrails_passed": True,
                        "failed_guardrails": "",
                        "cash_mode": False,
                        "status": "insufficient_names",
                    }
                )
                previous_holdings = None
                continue

            selected = tuple(
                current_signals.sort_values(ascending=False).head(top_n).index.tolist()
            )
            turnover = (
                1.0
                if previous_holdings is None
                else 1.0 - (len(set(selected).intersection(previous_holdings)) / top_n)
            )
            cost = turnover * cost_bps / 10000.0

            signal_value_map = {
                ticker: float(current_signals[ticker]) for ticker in selected
            }
            signal_rebalance_rows.append(
                {
                    "rebalance_date": rebalance_date,
                    "signal": signal_name,
                    "selected_tickers": "|".join(selected),
                    "previous_tickers": ""
                    if previous_holdings is None
                        else "|".join(previous_holdings),
                        "turnover": turnover,
                        "cost": cost,
                        "signal_values": json.dumps(signal_value_map, sort_keys=True),
                        "guardrails": guardrail_label,
                        "guardrails_passed": True,
                        "failed_guardrails": "",
                        "cash_mode": False,
                        "status": "ok",
                    }
                )

            period_portfolio_gross: list[float] = []
            period_portfolio_net: list[float] = []
            period_benchmark: list[float] = []

            for day_number, day in enumerate(holding_dates):
                selected_returns = returns_subset.loc[day, list(selected)].dropna()
                benchmark_returns = returns_subset.loc[day].dropna()
                if benchmark_returns.empty:
                    continue
                portfolio_gross = (
                    float(selected_returns.mean())
                    if not selected_returns.empty
                    else float("nan")
                )
                day_cost = (
                    cost if day_number == 0 and not math.isnan(portfolio_gross) else 0.0
                )
                portfolio_net = (
                    portfolio_gross - day_cost
                    if not math.isnan(portfolio_gross)
                    else float("nan")
                )
                benchmark_return = float(benchmark_returns.mean())
                signal_daily_rows.append(
                    {
                        "date": day,
                        "signal": signal_name,
                        "portfolio_return_gross": portfolio_gross,
                        "portfolio_return_net": portfolio_net,
                        "benchmark_return": benchmark_return,
                        "excess_return_gross": portfolio_gross - benchmark_return
                        if not math.isnan(portfolio_gross)
                        else float("nan"),
                        "excess_return_net": portfolio_net - benchmark_return
                        if not math.isnan(portfolio_net)
                        else float("nan"),
                        "holdings": "|".join(selected),
                        "turnover": turnover if day_number == 0 else 0.0,
                        "cost": day_cost,
                        "guardrails": guardrail_label,
                        "guardrails_passed": True,
                        "failed_guardrails": "",
                        "cash_mode": False,
                    }
                )
                if not math.isnan(portfolio_gross):
                    period_portfolio_gross.append(portfolio_gross)
                    period_portfolio_net.append(portfolio_net)
                period_benchmark.append(benchmark_return)

            if period_portfolio_net and period_benchmark:
                portfolio_period_net = _compound_simple_returns(
                    np.array(period_portfolio_net)
                )
                benchmark_period = _compound_simple_returns(np.array(period_benchmark))
                signal_period_rows.append(
                    {
                        "signal": signal_name,
                        "rebalance_date": rebalance_date,
                        "portfolio_period_return_net": portfolio_period_net,
                        "benchmark_period_return": benchmark_period,
                    }
                )

            previous_holdings = selected

        signal_daily = pd.DataFrame(signal_daily_rows)
        signal_rebalances = pd.DataFrame(signal_rebalance_rows)
        signal_periods = pd.DataFrame(signal_period_rows)

        daily_rows.extend(signal_daily_rows)
        rebalance_rows.extend(signal_rebalance_rows)
        period_rows.extend(signal_period_rows)
        metric_rows.append(
            _build_metric_row(
                signal=signal_name,
                daily=signal_daily,
                rebalances=signal_rebalances,
                periods=signal_periods,
                skipped_rebalances=skipped_rebalances,
                guardrails=requested_guardrails,
            )
        )

    daily_returns = pd.DataFrame(daily_rows)
    rebalances = pd.DataFrame(rebalance_rows)
    metrics = pd.DataFrame(metric_rows)

    daily_returns_path = outputs_tables / "signal_backtest_daily_returns.csv"
    rebalances_path = outputs_tables / "signal_backtest_rebalances.csv"
    metrics_path = outputs_tables / "signal_backtest_metrics.csv"
    report_path = outputs_reports / "signal_backtest.md"
    cumulative_returns_figure_path = (
        outputs_figures / "signal_backtest_cumulative_returns.png"
    )
    drawdowns_figure_path = outputs_figures / "signal_backtest_drawdowns.png"
    turnover_figure_path = outputs_figures / "signal_backtest_turnover.png"

    _serialize_dates(daily_returns).to_csv(daily_returns_path, index=False)
    _serialize_dates(rebalances).to_csv(rebalances_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    _plot_cumulative_returns(
        daily_returns=daily_returns,
        output_path=cumulative_returns_figure_path,
        root=root_path,
    )
    _plot_drawdowns(
        daily_returns=daily_returns,
        output_path=drawdowns_figure_path,
        root=root_path,
    )
    _plot_turnover(
        rebalances=rebalances,
        output_path=turnover_figure_path,
        root=root_path,
    )
    report_path.write_text(
        build_signal_backtest_report(
            metrics=metrics,
            metadata=metadata,
            rebalance=rebalance,
            top_n=top_n,
            cost_bps=cost_bps,
            guardrails=requested_guardrails,
        )
    )

    return SignalBacktestResult(
        daily_returns_path=daily_returns_path,
        rebalances_path=rebalances_path,
        metrics_path=metrics_path,
        report_path=report_path,
        cumulative_returns_figure_path=cumulative_returns_figure_path,
        drawdowns_figure_path=drawdowns_figure_path,
        turnover_figure_path=turnover_figure_path,
    )


def build_signal_backtest_report(
    *,
    metrics: pd.DataFrame,
    metadata: dict[str, object],
    rebalance: int,
    top_n: int,
    cost_bps: float,
    guardrails: tuple[str, ...] = (),
) -> str:
    """Build the signal-backtest markdown report."""
    usable = metrics[metrics["status"].astype(str).str.startswith("ok")].copy()
    if usable.empty:
        return "\n".join(
            [
                "# Signal Backtest Report",
                "",
                "Generated by cafeFin — Let the market steep while you sip.",
                "",
                "No usable signal portfolio backtests were available.",
                "",
            ]
        )

    best_excess = usable.sort_values(
        "annualized_excess_return_net", ascending=False
    ).iloc[0]
    best_sharpe = usable.sort_values("sharpe_net", ascending=False).iloc[0]
    lowest_drawdown = usable.sort_values("max_drawdown_net", ascending=False).iloc[0]
    beating_benchmark = usable[usable["annualized_excess_return_net"] > 0.0]
    momentum_row = usable.loc[usable["signal"] == "momentum_20d"]
    momentum_answer = (
        "yes"
        if not momentum_row.empty
        and momentum_row.iloc[0]["annualized_excess_return_net"]
        >= usable["annualized_excess_return_net"].max() - 1e-12
        else "no"
    )
    high_turnover = usable["average_turnover"].max() > 0.5
    high_cost = usable["total_cost"].max() > 0.5
    warnings = metadata.get("warnings", [])
    guardrail_text = ", ".join(guardrails) if guardrails else "none"
    cash_fraction = (
        float(usable["cash_rebalance_fraction"].max())
        if "cash_rebalance_fraction" in usable.columns
        else 0.0
    )

    lines = [
        "# Signal Backtest Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report summarizes walk-forward long-only portfolio backtests using simple daily returns. It is not investment advice.",
        "",
        "## Run setup",
        f"- Rebalance interval: every {rebalance} trading day(s)",
        f"- Portfolio construction: equal-weight top {top_n} names, long-only",
        f"- Cost assumption: {cost_bps:.1f} bps one-way, applied from turnover on each rebalance",
        f"- Guardrails: {guardrail_text}",
        f"- Data provenance: {metadata.get('provenance', 'unknown')}",
        "",
        "## Answers",
        f"- Which signal has the best net annualized excess return: {best_excess['signal']} at {best_excess['annualized_excess_return_net']:.4f}.",
        f"- Which signal has the best Sharpe after costs: {best_sharpe['signal']} at {best_sharpe['sharpe_net']:.4f}.",
        f"- Which signal has the lowest drawdown: {lowest_drawdown['signal']} at {lowest_drawdown['max_drawdown_net']:.4f}.",
        f"- Does momentum_20d remain best under portfolio accounting: {momentum_answer}.",
        (
            f"- Does the strategy beat equal-weight benchmark after costs: yes for {', '.join(sorted(beating_benchmark['signal'].unique()))}."
            if not beating_benchmark.empty
            else "- Does the strategy beat equal-weight benchmark after costs: no signal clears the benchmark in this run."
        ),
        (
            "- Are results sensitive to turnover/costs: yes; at least one signal has high turnover or cumulative cost drag."
            if high_turnover or high_cost
            else "- Are results sensitive to turnover/costs: not obviously severe in this run, but cost stress tests are still needed."
        ),
        (
            f"- Did guardrails move the portfolio to cash: yes; up to {cash_fraction:.1%} of rebalances were in cash mode."
            if guardrails
            else "- Did guardrails move the portfolio to cash: no guardrails were requested in this run."
        ),
        "",
        "## Caveats",
        "- This is a research diagnostic, not investment advice.",
        "- Guardrails can reduce drawdown but can also miss rebounds.",
        "- Rankings use same-date signal values only; holdings are evaluated strictly after each rebalance.",
        "- Equal-weight benchmark is computed from the same active universe and available daily returns.",
        "- Using close as adj_close can create corporate-action risk when adjusted prices are unavailable.",
    ]
    if warnings:
        lines.extend(
            [
                "- Data-quality warnings:",
                *[f"  - {warning}" for warning in warnings],
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _build_metric_row(
    *,
    signal: str,
    daily: pd.DataFrame,
    rebalances: pd.DataFrame,
    periods: pd.DataFrame,
    skipped_rebalances: int,
    guardrails: tuple[str, ...],
) -> dict[str, object]:
    """Aggregate portfolio backtest metrics for one signal."""
    if daily.empty:
        status = "insufficient_rebalances" if skipped_rebalances else "no_observations"
        return _empty_metric_row(signal, status=status, guardrails=guardrails)

    gross = daily["portfolio_return_gross"].astype("float64").dropna()
    net = daily["portfolio_return_net"].astype("float64").dropna()
    benchmark = daily["benchmark_return"].astype("float64").dropna()
    excess_net = daily["excess_return_net"].astype("float64").dropna()
    usable = daily.dropna(
        subset=["portfolio_return_net", "benchmark_return", "excess_return_net"]
    )
    period_hit_rate = float("nan")
    if not periods.empty:
        period_hit_rate = float(
            (
                periods["portfolio_period_return_net"]
                > periods["benchmark_period_return"]
            ).mean()
        )
    status = "ok" if skipped_rebalances == 0 else "ok_with_skips"
    benchmark_dd = _max_drawdown_from_simple(benchmark.to_numpy(dtype="float64"))

    return {
        "signal": signal,
        "guardrails": "|".join(guardrails),
        "n_days": int(len(daily)),
        "n_rebalances": int((rebalances["status"] == "ok").sum())
        if not rebalances.empty
        else 0,
        "annualized_return_gross": _annualized_return_from_simple(
            gross.to_numpy(dtype="float64")
        ),
        "annualized_return_net": _annualized_return_from_simple(
            net.to_numpy(dtype="float64")
        ),
        "benchmark_annualized_return": _annualized_return_from_simple(
            benchmark.to_numpy(dtype="float64")
        ),
        "annualized_excess_return_net": _annualized_return_from_simple(
            net.to_numpy(dtype="float64")
        )
        - _annualized_return_from_simple(benchmark.to_numpy(dtype="float64")),
        "annualized_volatility": _annualized_volatility(net.to_numpy(dtype="float64")),
        "sharpe_net": _sharpe_ratio(net.to_numpy(dtype="float64")),
        "max_drawdown_net": _max_drawdown_from_simple(net.to_numpy(dtype="float64")),
        "benchmark_max_drawdown": benchmark_dd,
        "hit_rate_daily_vs_benchmark": float(
            (usable["portfolio_return_net"] > usable["benchmark_return"]).mean()
        )
        if not usable.empty
        else float("nan"),
        "hit_rate_rebalance_period_vs_benchmark": period_hit_rate,
        "average_turnover": float(
            rebalances.loc[rebalances["status"] == "ok", "turnover"].mean()
        )
        if not rebalances.empty
        else float("nan"),
        "cash_rebalance_fraction": float(
            rebalances["cash_mode"].fillna(False).astype(bool).mean()
        )
        if not rebalances.empty
        else 0.0,
        "total_cost": float(daily["cost"].sum()),
        "information_ratio_net": _information_ratio(
            excess_net.to_numpy(dtype="float64")
        ),
        "status": status,
    }


def _empty_metric_row(
    signal: str,
    *,
    status: str,
    guardrails: tuple[str, ...] = (),
) -> dict[str, object]:
    """Create an empty metric row for an unusable signal."""
    return {
        "signal": signal,
        "guardrails": "|".join(guardrails),
        "n_days": 0,
        "n_rebalances": 0,
        "annualized_return_gross": float("nan"),
        "annualized_return_net": float("nan"),
        "benchmark_annualized_return": float("nan"),
        "annualized_excess_return_net": float("nan"),
        "annualized_volatility": float("nan"),
        "sharpe_net": float("nan"),
        "max_drawdown_net": float("nan"),
        "benchmark_max_drawdown": float("nan"),
        "hit_rate_daily_vs_benchmark": float("nan"),
        "hit_rate_rebalance_period_vs_benchmark": float("nan"),
        "average_turnover": float("nan"),
        "cash_rebalance_fraction": float("nan"),
        "total_cost": float("nan"),
        "information_ratio_net": float("nan"),
        "status": status,
    }


def _validate_requested_signals(signals: tuple[str, ...]) -> tuple[str, ...]:
    """Validate signal identifiers requested for backtesting."""
    normalized = tuple(signal.strip() for signal in signals)
    unsupported = sorted(set(normalized).difference(SIGNAL_NAMES))
    if unsupported:
        raise ValueError(
            f"Unsupported signals: {', '.join(unsupported)}. Supported: {', '.join(SIGNAL_NAMES)}"
        )
    return normalized


def _validate_requested_guardrails(guardrails: tuple[str, ...]) -> tuple[str, ...]:
    """Validate optional regime guardrail identifiers for signal-backtest."""
    normalized = tuple(guardrail.strip() for guardrail in guardrails if guardrail.strip())
    unsupported = sorted(set(normalized).difference(GUARDRAIL_REGIME_COLUMNS))
    if unsupported:
        raise ValueError(
            "Unsupported guardrails: "
            f"{', '.join(unsupported)}. Supported: {', '.join(GUARDRAIL_REGIME_COLUMNS)}"
        )
    return normalized


def _load_guardrail_features(
    *,
    root: Path,
    universe: str | Path,
    prices: pd.DataFrame,
    requested_guardrails: tuple[str, ...],
) -> pd.DataFrame | None:
    """Load regime features aligned to the backtest dates when guardrails are used."""
    if not requested_guardrails:
        return None

    features = load_or_compute_regime_features(root=root, universe=universe)
    indexed = (
        features.copy()
        .assign(date=pd.to_datetime(features["date"]))
        .sort_values("date", ignore_index=True)
        .set_index("date")
        .reindex(prices.index)
    )

    for guardrail in requested_guardrails:
        if guardrail == "liquidity_ok" and indexed[guardrail].isna().all():
            raise ValueError(
                "Explicit liquidity guardrails require volume-based liquidity data, "
                "but liquidity_ok is unavailable for this universe."
            )
    return indexed


def _evaluate_guardrails(
    *,
    regime_features: pd.DataFrame | None,
    rebalance_date: pd.Timestamp,
    requested_guardrails: tuple[str, ...],
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate requested guardrails on one rebalance date."""
    if not requested_guardrails or regime_features is None:
        return True, ()

    row = regime_features.loc[rebalance_date]
    failed: list[str] = []
    for guardrail in requested_guardrails:
        value = row[guardrail]
        if pd.isna(value) or not bool(value):
            failed.append(guardrail)
    return len(failed) == 0, tuple(failed)


def _load_requested_signal_matrices(
    *,
    root: Path,
    requested_signals: tuple[str, ...],
    adj_close_frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load requested signals from the saved long file, falling back to recomputation."""
    signal_path = root / "data" / "processed" / "universe" / "signals.csv"
    if signal_path.exists():
        signal_frame = pd.read_csv(signal_path, parse_dates=["date"])
        matrices: dict[str, pd.DataFrame] = {}
        for signal_name in requested_signals:
            subset = signal_frame.loc[signal_frame["signal"] == signal_name].copy()
            if subset.empty:
                continue
            wide = (
                subset.pivot(index="date", columns="ticker", values="value")
                .sort_index()
                .astype("float64")
            )
            matrices[signal_name] = wide
        if matrices:
            return matrices

    open_prices = _try_load_matrix(root, "open")
    close_prices = _try_load_matrix(root, "close")
    volume = _try_load_matrix(root, "volume")
    matrices = build_signal_matrices(
        adj_close=adj_close_frame,
        open_prices=open_prices,
        close_prices=close_prices,
        volume=volume,
    )
    return {signal_name: matrices.get(signal_name) for signal_name in requested_signals}


def _filter_date_range(
    frame: pd.DataFrame,
    *,
    start_date: str | None,
    end_date: str | None,
) -> pd.DataFrame:
    """Apply an optional inclusive date filter to a date-indexed frame."""
    filtered = frame.copy()
    if start_date is not None:
        filtered = filtered.loc[filtered.index >= pd.Timestamp(start_date)]
    if end_date is not None:
        filtered = filtered.loc[filtered.index <= pd.Timestamp(end_date)]
    return filtered


def _load_universe_metadata(root: Path) -> dict[str, object]:
    """Load processed universe metadata if present."""
    path = root / "data" / "processed" / "universe" / "metadata.json"
    if not path.exists():
        return {"provenance": "unknown", "warnings": []}
    return json.loads(path.read_text())


def _annualized_return_from_simple(returns: np.ndarray) -> float:
    """Annualize a simple-return series by compounding daily wealth."""
    clean = returns[~np.isnan(returns)]
    if len(clean) == 0:
        return float("nan")
    wealth = float(np.prod(1.0 + clean))
    if wealth <= 0.0:
        return -1.0
    return float(wealth ** (252.0 / len(clean)) - 1.0)


def _annualized_volatility(returns: np.ndarray) -> float:
    """Annualize daily simple-return volatility."""
    clean = returns[~np.isnan(returns)]
    if len(clean) < 2:
        return float("nan")
    return float(np.std(clean, ddof=1) * math.sqrt(252.0))


def _sharpe_ratio(returns: np.ndarray) -> float:
    """Compute an annualized Sharpe ratio from daily simple returns."""
    clean = returns[~np.isnan(returns)]
    if len(clean) < 2:
        return float("nan")
    std = float(np.std(clean, ddof=1))
    if std == 0.0 or math.isnan(std):
        return float("nan")
    return float(np.mean(clean) / std * math.sqrt(252.0))


def _information_ratio(excess_returns: np.ndarray) -> float:
    """Compute an annualized information ratio from daily excess simple returns."""
    clean = excess_returns[~np.isnan(excess_returns)]
    if len(clean) < 2:
        return float("nan")
    std = float(np.std(clean, ddof=1))
    if std == 0.0 or math.isnan(std):
        return float("nan")
    return float(np.mean(clean) / std * math.sqrt(252.0))


def _max_drawdown_from_simple(returns: np.ndarray) -> float:
    """Compute max drawdown from simple returns."""
    clean = returns[~np.isnan(returns)]
    if len(clean) == 0:
        return float("nan")
    wealth = np.cumprod(1.0 + clean)
    peaks = np.maximum.accumulate(wealth)
    drawdowns = wealth / peaks - 1.0
    return float(np.min(drawdowns))


def _compound_simple_returns(returns: np.ndarray) -> float:
    """Compound a simple-return series into one holding-period return."""
    clean = returns[~np.isnan(returns)]
    if len(clean) == 0:
        return float("nan")
    return float(np.prod(1.0 + clean) - 1.0)


def _plot_cumulative_returns(
    *,
    daily_returns: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot cumulative net returns by signal plus the benchmark."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    if not daily_returns.empty:
        for signal_name, group in daily_returns.groupby("signal", sort=True):
            ordered = group.sort_values("date")
            wealth = np.cumprod(
                1.0 + ordered["portfolio_return_net"].fillna(0.0).to_numpy()
            )
            axis.plot(ordered["date"], wealth, label=f"{signal_name}_net")
        benchmark = (
            daily_returns.groupby("date", sort=True)["benchmark_return"]
            .mean()
            .reset_index()
        )
        if not benchmark.empty:
            benchmark_wealth = np.cumprod(
                1.0 + benchmark["benchmark_return"].fillna(0.0).to_numpy()
            )
            axis.plot(
                benchmark["date"], benchmark_wealth, label="benchmark", linestyle="--"
            )
        if axis.get_legend_handles_labels()[1]:
            axis.legend(fontsize=8, ncol=2)
    axis.set_title("Signal Backtest Cumulative Wealth")
    axis.set_ylabel("Cumulative wealth")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_drawdowns(
    *,
    daily_returns: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot drawdowns by signal."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    if not daily_returns.empty:
        for signal_name, group in daily_returns.groupby("signal", sort=True):
            ordered = group.sort_values("date")
            wealth = np.cumprod(
                1.0 + ordered["portfolio_return_net"].fillna(0.0).to_numpy()
            )
            peaks = np.maximum.accumulate(wealth)
            drawdown = wealth / peaks - 1.0
            axis.plot(ordered["date"], drawdown, label=signal_name)
        if axis.get_legend_handles_labels()[1]:
            axis.legend(fontsize=8, ncol=2)
    axis.set_title("Signal Backtest Drawdowns")
    axis.set_ylabel("Drawdown")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_turnover(
    *,
    rebalances: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot turnover at each rebalance by signal."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    usable = (
        rebalances[rebalances["status"] == "ok"].copy()
        if not rebalances.empty
        else rebalances
    )
    if not usable.empty:
        usable["rebalance_date"] = pd.to_datetime(usable["rebalance_date"])
        for signal_name, group in usable.groupby("signal", sort=True):
            ordered = group.sort_values("rebalance_date")
            axis.plot(
                ordered["rebalance_date"],
                ordered["turnover"],
                marker="o",
                label=signal_name,
            )
        if axis.get_legend_handles_labels()[1]:
            axis.legend(fontsize=8, ncol=2)
    axis.set_title("Signal Backtest Turnover")
    axis.set_ylabel("Turnover")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _configure_matplotlib(*, root: Path) -> None:
    """Configure a headless Matplotlib backend with repo-local cache."""
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")


def _serialize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Render datetime columns as ISO strings before CSV output."""
    serialized = frame.copy()
    for column in ("date", "rebalance_date"):
        if column in serialized.columns:
            serialized[column] = pd.to_datetime(serialized[column]).dt.strftime(
                "%Y-%m-%d"
            )
    return serialized


def _resolve_output_base(*, root: Path, output_dir: str | Path | None) -> Path:
    """Resolve the base directory used for report, table, and figure outputs."""
    if output_dir is None:
        return root / "outputs"
    candidate = Path(output_dir)
    if not candidate.is_absolute():
        candidate = root / candidate
    return candidate


__all__ = [
    "SignalBacktestResult",
    "build_signal_backtest_report",
    "run_signal_backtest_pipeline",
]
