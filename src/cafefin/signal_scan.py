"""Cross-sectional signal scanning over a Vietnam equity universe."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signals import (
    SIGNAL_NAMES,
    build_forward_return_matrices,
    build_signal_matrices,
    load_universe_matrix,
    run_signal_generation_pipeline,
)
from cafefin.universe import load_universe


@dataclass(frozen=True)
class SignalScanResult:
    """Summary of signal scan outputs."""

    results_path: Path
    daily_returns_path: Path
    ic_path: Path
    report_path: Path
    cumulative_returns_figure_path: Path
    ic_figure_path: Path
    excess_returns_figure_path: Path
    drawdowns_figure_path: Path


def run_signal_scan_pipeline(
    *,
    root: str | Path = ".",
    universe: str | Path,
    signals: tuple[str, ...],
    horizons: tuple[int, ...],
    top_n: int = 3,
    cost_bps: float = 30.0,
) -> SignalScanResult:
    """Run a cross-sectional signal scan over the processed universe data."""
    root_path = Path(root)
    requested_signals = _validate_requested_signals(signals)
    requested_horizons = _validate_horizons(horizons)
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    universe_frame = load_universe(universe)
    active_tickers = tuple(
        universe_frame.loc[universe_frame["active"], "ticker"].tolist()
    )
    if len(active_tickers) < 2:
        raise ValueError("Universe must contain at least two active tickers.")

    signal_path = root_path / "data" / "processed" / "universe" / "signals.csv"
    if not signal_path.exists():
        run_signal_generation_pipeline(root=root_path)

    adj_close = load_universe_matrix(root_path, "adj_close")
    open_prices = _try_load_matrix(root_path, "open")
    close_prices = _try_load_matrix(root_path, "close")
    volume = _try_load_matrix(root_path, "volume")
    signal_matrices = build_signal_matrices(
        adj_close=adj_close,
        open_prices=open_prices,
        close_prices=close_prices,
        volume=volume,
    )
    forward_returns = build_forward_return_matrices(
        adj_close=adj_close, horizons=requested_horizons
    )

    daily_rows: list[dict[str, object]] = []
    ic_rows: list[dict[str, object]] = []
    result_rows: list[dict[str, object]] = []

    cost_rate = cost_bps / 10000.0

    for signal_name in requested_signals:
        signal_matrix = signal_matrices.get(signal_name)
        if signal_matrix is None:
            result_rows.extend(
                _empty_result_rows(
                    signal_name,
                    requested_horizons,
                    top_n=top_n,
                    cost_bps=cost_bps,
                    status="missing_signal",
                )
            )
            continue
        for horizon in requested_horizons:
            fwd = forward_returns[horizon]
            daily, ic = _scan_one_signal_horizon(
                signal_name=signal_name,
                horizon=horizon,
                signal_matrix=signal_matrix,
                forward_returns=fwd,
                active_tickers=active_tickers,
                top_n=top_n,
                cost_rate=cost_rate,
            )
            if daily.empty:
                status = (
                    "all_nan_signal"
                    if signal_matrix.isna().all().all()
                    else "insufficient_dates"
                )
                result_rows.append(
                    _build_result_row(
                        signal=signal_name,
                        horizon=horizon,
                        top_n=top_n,
                        cost_bps=cost_bps,
                        daily=daily,
                        ic=ic,
                        status=status,
                    )
                )
                continue
            daily_rows.extend(daily.to_dict("records"))
            ic_rows.extend(ic.to_dict("records"))
            result_rows.append(
                _build_result_row(
                    signal=signal_name,
                    horizon=horizon,
                    top_n=top_n,
                    cost_bps=cost_bps,
                    daily=daily,
                    ic=ic,
                    status="ok",
                )
            )

    results = pd.DataFrame(result_rows)
    daily_returns = pd.DataFrame(daily_rows)
    ic_table = pd.DataFrame(ic_rows)

    outputs_tables = root_path / "outputs" / "tables"
    outputs_figures = root_path / "outputs" / "figures"
    outputs_reports = root_path / "outputs" / "reports"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)
    outputs_reports.mkdir(parents=True, exist_ok=True)

    results_path = outputs_tables / "signal_scan_results.csv"
    daily_returns_path = outputs_tables / "signal_scan_daily_returns.csv"
    ic_path = outputs_tables / "signal_scan_ic.csv"
    report_path = outputs_reports / "signal_scan.md"
    cumulative_returns_figure_path = (
        outputs_figures / "signal_scan_cumulative_returns.png"
    )
    ic_figure_path = outputs_figures / "signal_scan_ic.png"
    excess_returns_figure_path = outputs_figures / "signal_scan_excess_returns.png"
    drawdowns_figure_path = outputs_figures / "signal_scan_drawdowns.png"

    results.to_csv(results_path, index=False)
    _serialize_dates(daily_returns).to_csv(daily_returns_path, index=False)
    _serialize_dates(ic_table).to_csv(ic_path, index=False)
    _plot_signal_scan_lines(
        daily_returns=daily_returns,
        value_column="top_return_net",
        output_path=cumulative_returns_figure_path,
        title="Signal Scan: Cumulative Net Top Returns",
        root=root_path,
    )
    _plot_signal_scan_ic(
        results=results,
        output_path=ic_figure_path,
        root=root_path,
    )
    _plot_signal_scan_lines(
        daily_returns=daily_returns,
        value_column="excess_return_net",
        output_path=excess_returns_figure_path,
        title="Signal Scan: Cumulative Net Excess Returns",
        root=root_path,
    )
    _plot_drawdowns(
        daily_returns=daily_returns,
        output_path=drawdowns_figure_path,
        root=root_path,
    )
    report_path.write_text(
        build_signal_scan_report(
            results=results,
            universe=universe_frame,
            cost_bps=cost_bps,
        )
    )

    return SignalScanResult(
        results_path=results_path,
        daily_returns_path=daily_returns_path,
        ic_path=ic_path,
        report_path=report_path,
        cumulative_returns_figure_path=cumulative_returns_figure_path,
        ic_figure_path=ic_figure_path,
        excess_returns_figure_path=excess_returns_figure_path,
        drawdowns_figure_path=drawdowns_figure_path,
    )


def build_signal_scan_report(
    *,
    results: pd.DataFrame,
    universe: pd.DataFrame,
    cost_bps: float,
) -> str:
    """Build the signal scan markdown report."""
    usable = results[results["status"] == "ok"].copy()
    if usable.empty:
        lines = [
            "# Signal Scan Report",
            "",
            "Generated by cafeFin — Let the market steep while you sip.",
            "",
            "No usable signal/horizon combinations were available.",
            "",
        ]
        return "\n".join(lines)

    best_net = usable.sort_values("mean_excess_return_net", ascending=False).iloc[0]
    positive_ic = usable[usable["ic_mean"] > 0.0].sort_values(
        "ic_mean", ascending=False
    )
    surviving_costs = usable[usable["mean_excess_return_net"] > 0.0]
    consistent = _consistent_horizons(usable)
    too_few = usable[(usable["n_dates"] < 30) | (usable["status"] != "ok")]
    promising = _promising_signals(usable)
    rejected = _rejected_signals(results)

    lines = [
        "# Signal Scan Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report summarizes cross-sectional research diagnostics over the configured Vietnam equity universe. It is not investment advice.",
        "",
        "## Universe",
        f"- Active tickers: {int(universe['active'].sum())}",
        f"- Cost assumption: {cost_bps:.1f} bps one-way with a simple turnover-aware entry+exit penalty.",
        "",
        "## Answers",
        f"- Which signals have the best net excess return: {best_net['signal']} at horizon {int(best_net['horizon'])} with mean net excess return {best_net['mean_excess_return_net']:.4f}.",
        (
            f"- Which signals have positive average IC: {', '.join(positive_ic['signal'].unique().tolist())}."
            if not positive_ic.empty
            else "- Which signals have positive average IC: none."
        ),
        (
            f"- Which signals survive transaction costs: {', '.join(sorted(surviving_costs['signal'].unique()))}."
            if not surviving_costs.empty
            else "- Which signals survive transaction costs: none."
        ),
        f"- Are results consistent across horizons: {consistent}",
        (
            f"- Are results driven by too few dates or too few tickers: {len(too_few)} result rows look thin."
            if not too_few.empty
            else "- Are results driven by too few dates or too few tickers: not obviously, but deeper robustness checks are still needed."
        ),
        f"- Which signals look promising enough for deeper validation: {promising}",
        f"- Which signals should be rejected: {rejected}",
        "",
        "## Caveats",
        "- This is a research diagnostic, not investment advice.",
        "- Results should be followed by walk-forward validation, cost stress tests, and liquidity checks.",
        "- Using close as adj_close can create corporate-action risk when adjusted prices are unavailable.",
        "",
    ]
    return "\n".join(lines)


def _scan_one_signal_horizon(
    *,
    signal_name: str,
    horizon: int,
    signal_matrix: pd.DataFrame,
    forward_returns: pd.DataFrame,
    active_tickers: tuple[str, ...],
    top_n: int,
    cost_rate: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scan one signal/horizon combination across dates."""
    common_tickers = [
        ticker
        for ticker in active_tickers
        if ticker in signal_matrix.columns and ticker in forward_returns.columns
    ]
    signal_subset = signal_matrix.loc[:, common_tickers]
    fwd_subset = forward_returns.loc[:, common_tickers]
    dates = signal_subset.index.intersection(fwd_subset.index)
    previous_top: set[str] | None = None
    daily_rows: list[dict[str, object]] = []
    ic_rows: list[dict[str, object]] = []

    for date in dates:
        row_signal = signal_subset.loc[date]
        row_fwd = fwd_subset.loc[date]
        valid = pd.DataFrame({"signal": row_signal, "fwd": row_fwd}).dropna()
        if len(valid) < top_n * 2:
            continue
        ranked = valid.sort_values("signal", ascending=False)
        top = ranked.head(top_n)
        bottom = ranked.tail(top_n)
        benchmark_return = float(valid["fwd"].mean())
        top_return_gross = float(top["fwd"].mean())
        bottom_return = float(bottom["fwd"].mean())
        top_minus_bottom = top_return_gross - bottom_return
        top_set = set(top.index.tolist())
        if previous_top is None:
            turnover = 1.0
        else:
            turnover = 1.0 - (len(top_set.intersection(previous_top)) / top_n)
        previous_top = top_set
        cost_penalty = 2.0 * cost_rate * turnover
        top_return_net = top_return_gross - cost_penalty
        excess_return_gross = top_return_gross - benchmark_return
        excess_return_net = top_return_net - benchmark_return

        daily_rows.append(
            {
                "date": date,
                "signal": signal_name,
                "horizon": horizon,
                "top_n": top_n,
                "selected_top_tickers": "|".join(top.index.tolist()),
                "selected_bottom_tickers": "|".join(bottom.index.tolist()),
                "top_return_gross": top_return_gross,
                "top_return_net": top_return_net,
                "benchmark_return": benchmark_return,
                "excess_return_gross": excess_return_gross,
                "excess_return_net": excess_return_net,
                "bottom_return": bottom_return,
                "top_minus_bottom": top_minus_bottom,
                "turnover": turnover,
            }
        )

        spearman_ic = valid["signal"].corr(valid["fwd"], method="spearman")
        pearson_ic = valid["signal"].corr(valid["fwd"], method="pearson")
        ic_rows.append(
            {
                "date": date,
                "signal": signal_name,
                "horizon": horizon,
                "spearman_ic": float(spearman_ic)
                if not pd.isna(spearman_ic)
                else float("nan"),
                "pearson_ic": float(pearson_ic)
                if not pd.isna(pearson_ic)
                else float("nan"),
                "n_tickers": int(len(valid)),
            }
        )

    return pd.DataFrame(daily_rows), pd.DataFrame(ic_rows)


def _build_result_row(
    *,
    signal: str,
    horizon: int,
    top_n: int,
    cost_bps: float,
    daily: pd.DataFrame,
    ic: pd.DataFrame,
    status: str,
) -> dict[str, object]:
    """Aggregate daily results for one signal/horizon."""
    if daily.empty:
        return {
            "signal": signal,
            "horizon": horizon,
            "top_n": top_n,
            "n_dates": 0,
            "mean_top_return_gross": float("nan"),
            "mean_top_return_net": float("nan"),
            "mean_benchmark_return": float("nan"),
            "mean_excess_return_gross": float("nan"),
            "mean_excess_return_net": float("nan"),
            "hit_rate_vs_benchmark": float("nan"),
            "mean_bottom_return": float("nan"),
            "mean_top_minus_bottom": float("nan"),
            "ic_mean": float("nan"),
            "ic_t_stat": float("nan"),
            "top_annualized_return_gross": float("nan"),
            "top_annualized_return_net": float("nan"),
            "top_annualized_volatility": float("nan"),
            "top_sharpe_gross": float("nan"),
            "top_sharpe_net": float("nan"),
            "max_drawdown_gross": float("nan"),
            "max_drawdown_net": float("nan"),
            "average_turnover": float("nan"),
            "cost_bps": cost_bps,
            "status": status,
        }

    periods_per_year = 252.0 / horizon
    gross = daily["top_return_gross"].astype("float64")
    net = daily["top_return_net"].astype("float64")
    ic_mean = float(ic["spearman_ic"].mean()) if not ic.empty else float("nan")
    ic_t_stat = (
        _t_stat(ic["spearman_ic"].to_numpy(dtype="float64"))
        if not ic.empty
        else float("nan")
    )
    gross_vol = (
        float(gross.std(ddof=1) * math.sqrt(periods_per_year))
        if len(gross) > 1
        else float("nan")
    )
    gross_mean = float(gross.mean())
    net_mean = float(net.mean())
    gross_sharpe = _annualized_sharpe(gross.to_numpy(dtype="float64"), horizon=horizon)
    net_sharpe = _annualized_sharpe(net.to_numpy(dtype="float64"), horizon=horizon)

    return {
        "signal": signal,
        "horizon": horizon,
        "top_n": top_n,
        "n_dates": int(len(daily)),
        "mean_top_return_gross": gross_mean,
        "mean_top_return_net": net_mean,
        "mean_benchmark_return": float(daily["benchmark_return"].mean()),
        "mean_excess_return_gross": float(daily["excess_return_gross"].mean()),
        "mean_excess_return_net": float(daily["excess_return_net"].mean()),
        "hit_rate_vs_benchmark": float(
            (daily["top_return_net"] > daily["benchmark_return"]).mean()
        ),
        "mean_bottom_return": float(daily["bottom_return"].mean()),
        "mean_top_minus_bottom": float(daily["top_minus_bottom"].mean()),
        "ic_mean": ic_mean,
        "ic_t_stat": ic_t_stat,
        "top_annualized_return_gross": gross_mean * periods_per_year,
        "top_annualized_return_net": net_mean * periods_per_year,
        "top_annualized_volatility": gross_vol,
        "top_sharpe_gross": gross_sharpe,
        "top_sharpe_net": net_sharpe,
        "max_drawdown_gross": _max_drawdown(gross.to_numpy(dtype="float64")),
        "max_drawdown_net": _max_drawdown(net.to_numpy(dtype="float64")),
        "average_turnover": float(daily["turnover"].mean()),
        "cost_bps": cost_bps,
        "status": status,
    }


def _empty_result_rows(
    signal: str,
    horizons: tuple[int, ...],
    *,
    top_n: int,
    cost_bps: float,
    status: str,
) -> list[dict[str, object]]:
    """Create placeholder result rows for an unusable signal."""
    return [
        _build_result_row(
            signal=signal,
            horizon=horizon,
            top_n=top_n,
            cost_bps=cost_bps,
            daily=pd.DataFrame(),
            ic=pd.DataFrame(),
            status=status,
        )
        for horizon in horizons
    ]


def _consistent_horizons(results: pd.DataFrame) -> str:
    """Describe whether positive net excess appears across multiple horizons."""
    positives = results[results["mean_excess_return_net"] > 0.0]
    if positives.empty:
        return "no; positive net excess does not persist across horizons."
    counts = (
        positives.groupby("signal")["horizon"].nunique().sort_values(ascending=False)
    )
    best = counts.index[0]
    return f"mixed; {best} is positive on {int(counts.iloc[0])} horizon(s)."


def _promising_signals(results: pd.DataFrame) -> str:
    """List signals with positive net excess and positive IC."""
    promising = results[
        (results["status"] == "ok")
        & (results["mean_excess_return_net"] > 0.0)
        & (results["ic_mean"] > 0.0)
    ]
    if promising.empty:
        return "none yet."
    return ", ".join(sorted(promising["signal"].unique()))


def _rejected_signals(results: pd.DataFrame) -> str:
    """List signals that appear unpromising in this first scan."""
    rejected_signals: list[str] = []
    for signal_name, group in results.groupby("signal", sort=True):
        usable = group[group["status"] == "ok"]
        if usable.empty:
            rejected_signals.append(signal_name)
            continue
        if not (
            ((usable["mean_excess_return_net"] > 0.0) & (usable["ic_mean"] > 0.0)).any()
        ):
            rejected_signals.append(signal_name)
    if not rejected_signals:
        return "none conclusively."
    return ", ".join(rejected_signals)


def _annualized_sharpe(returns: np.ndarray, *, horizon: int) -> float:
    """Compute an annualized Sharpe ratio from period log returns."""
    if len(returns) < 2:
        return float("nan")
    std = float(np.std(returns, ddof=1))
    if std == 0.0 or math.isnan(std):
        return float("nan")
    return float(np.mean(returns) / std * math.sqrt(252.0 / horizon))


def _max_drawdown(returns: np.ndarray) -> float:
    """Compute max drawdown from cumulative log returns."""
    if len(returns) == 0:
        return float("nan")
    equity = np.exp(np.cumsum(returns))
    peaks = np.maximum.accumulate(equity)
    drawdowns = equity / peaks - 1.0
    return float(np.min(drawdowns))


def _t_stat(values: np.ndarray) -> float:
    """One-sample t-statistic against zero."""
    clean = values[~np.isnan(values)]
    if len(clean) < 2:
        return float("nan")
    std = float(np.std(clean, ddof=1))
    if std == 0.0:
        return float("nan")
    return float(np.mean(clean) / (std / math.sqrt(len(clean))))


def _validate_requested_signals(signals: tuple[str, ...]) -> tuple[str, ...]:
    """Validate signal identifiers."""
    normalized = tuple(signal.strip() for signal in signals)
    unsupported = sorted(set(normalized).difference(SIGNAL_NAMES))
    if unsupported:
        raise ValueError(
            f"Unsupported signals: {', '.join(unsupported)}. Supported: {', '.join(SIGNAL_NAMES)}"
        )
    return normalized


def _validate_horizons(horizons: tuple[int, ...]) -> tuple[int, ...]:
    """Validate signal-scan horizons."""
    if not horizons:
        raise ValueError("At least one horizon must be provided.")
    if any(horizon <= 0 for horizon in horizons):
        raise ValueError("All horizons must be positive integers.")
    return tuple(int(h) for h in horizons)


def _prepare_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Index a universe matrix by date."""
    indexed = frame.copy()
    indexed["date"] = pd.to_datetime(indexed["date"])
    indexed = indexed.sort_values("date", ignore_index=True).set_index("date")
    return indexed.astype("float64")


def _try_load_matrix(root: str | Path, name: str) -> pd.DataFrame | None:
    """Load an optional universe matrix if present."""
    path = Path(root) / "data" / "processed" / "universe" / f"{name}.csv"
    if not path.exists():
        return None
    return load_universe_matrix(root, name)


def _plot_signal_scan_lines(
    *,
    daily_returns: pd.DataFrame,
    value_column: str,
    output_path: Path,
    title: str,
    root: Path,
) -> None:
    """Plot cumulative series for signal/horizon combinations."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    if not daily_returns.empty:
        for (signal, horizon), group in daily_returns.groupby(
            ["signal", "horizon"], sort=True
        ):
            ordered = group.sort_values("date")
            cumulative = ordered[value_column].astype("float64").cumsum()
            axis.plot(ordered["date"], cumulative, label=f"{signal}_h{horizon}")
        handles, labels = axis.get_legend_handles_labels()
        if labels:
            axis.legend(fontsize=8, ncol=2)
    axis.set_title(title)
    axis.set_ylabel("Cumulative log return")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_signal_scan_ic(
    *,
    results: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot average IC by signal/horizon."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    usable = results[results["status"] == "ok"].copy()
    if not usable.empty:
        labels = [f"{row.signal}_h{int(row.horizon)}" for row in usable.itertuples()]
        axis.bar(labels, usable["ic_mean"].to_numpy(dtype="float64"), color="#457b9d")
        axis.tick_params(axis="x", rotation=60)
    axis.set_title("Average Spearman IC")
    axis.set_ylabel("IC mean")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_drawdowns(
    *,
    daily_returns: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot rolling drawdowns for signal/horizon combos."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 5))
    if not daily_returns.empty:
        for (signal, horizon), group in daily_returns.groupby(
            ["signal", "horizon"], sort=True
        ):
            ordered = group.sort_values("date")
            equity = np.exp(ordered["top_return_net"].astype("float64").cumsum())
            peaks = np.maximum.accumulate(equity)
            drawdown = equity / peaks - 1.0
            axis.plot(ordered["date"], drawdown, label=f"{signal}_h{horizon}")
        handles, labels = axis.get_legend_handles_labels()
        if labels:
            axis.legend(fontsize=8, ncol=2)
    axis.set_title("Signal Scan Drawdowns")
    axis.set_ylabel("Drawdown")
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
    """Render date columns as ISO strings before CSV output."""
    serialized = frame.copy()
    if "date" in serialized.columns:
        serialized["date"] = pd.to_datetime(serialized["date"]).dt.strftime("%Y-%m-%d")
    return serialized


__all__ = [
    "SignalScanResult",
    "build_signal_scan_report",
    "run_signal_scan_pipeline",
]
