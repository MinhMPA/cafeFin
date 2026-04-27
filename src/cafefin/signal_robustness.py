"""Robustness sweeps for cross-sectional signal backtests."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from cafefin.signal_backtest import run_signal_backtest_pipeline


@dataclass(frozen=True)
class SignalRobustnessResult:
    """Summary of signal robustness outputs."""

    grid_path: Path
    summary_path: Path
    report_path: Path
    heatmap_figure_path: Path
    cost_sensitivity_figure_path: Path


def run_signal_robustness_pipeline(
    *,
    root: str | Path = ".",
    universe: str | Path,
    signals: tuple[str, ...],
    rebalances: tuple[int, ...],
    top_ns: tuple[int, ...],
    cost_bps_grid: tuple[float, ...],
    start_date: str | None = None,
    end_date: str | None = None,
    min_names: int = 5,
    benchmark: str = "equal_weight",
    long_only: bool = True,
) -> SignalRobustnessResult:
    """Run a parameter sweep over signal-backtest settings."""
    root_path = Path(root)
    parsed_signals = _validate_signals(signals)
    parsed_rebalances = _validate_rebalances(rebalances)
    parsed_top_ns = _validate_top_ns(top_ns)
    parsed_costs = _validate_cost_grid(cost_bps_grid)

    outputs_tables = root_path / "outputs" / "tables"
    outputs_reports = root_path / "outputs" / "reports"
    outputs_figures = root_path / "outputs" / "figures"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_reports.mkdir(parents=True, exist_ok=True)
    outputs_figures.mkdir(parents=True, exist_ok=True)

    grid_rows: list[dict[str, object]] = []
    for signal_name in parsed_signals:
        for rebalance in parsed_rebalances:
            for top_n in parsed_top_ns:
                for cost_bps in parsed_costs:
                    run_id = _build_run_id(
                        signal=signal_name,
                        rebalance=rebalance,
                        top_n=top_n,
                        cost_bps=cost_bps,
                    )
                    result = run_signal_backtest_pipeline(
                        root=root_path,
                        universe=universe,
                        signals=(signal_name,),
                        rebalance=rebalance,
                        top_n=top_n,
                        cost_bps=cost_bps,
                        start_date=start_date,
                        end_date=end_date,
                        min_names=min_names,
                        benchmark=benchmark,
                        long_only=long_only,
                        output_dir=Path("outputs")
                        / "robustness"
                        / "intermediate"
                        / run_id,
                    )
                    metrics = pd.read_csv(result.metrics_path)
                    if metrics.empty:
                        metrics = pd.DataFrame(
                            [
                                {
                                    "signal": signal_name,
                                    "status": "missing_metrics",
                                }
                            ]
                        )
                    row = metrics.iloc[0].to_dict()
                    row.update(
                        {
                            "signal": signal_name,
                            "rebalance": rebalance,
                            "top_n": top_n,
                            "cost_bps": float(cost_bps),
                        }
                    )
                    grid_rows.append(row)

    grid = pd.DataFrame(grid_rows)
    summary = _build_summary(grid)

    grid_path = outputs_tables / "signal_robustness_grid.csv"
    summary_path = outputs_tables / "signal_robustness_summary.csv"
    report_path = outputs_reports / "signal_robustness.md"
    heatmap_figure_path = outputs_figures / "signal_robustness_heatmap_momentum_20d.png"
    cost_sensitivity_figure_path = (
        outputs_figures / "signal_robustness_cost_sensitivity.png"
    )

    grid.to_csv(grid_path, index=False)
    summary.to_csv(summary_path, index=False)
    report_path.write_text(
        build_signal_robustness_report(
            grid=grid,
            summary=summary,
            signals=parsed_signals,
            rebalances=parsed_rebalances,
            top_ns=parsed_top_ns,
            cost_bps_grid=parsed_costs,
        )
    )
    _plot_momentum_heatmap(
        grid=grid,
        signal_name="momentum_20d",
        output_path=heatmap_figure_path,
        root=root_path,
    )
    _plot_cost_sensitivity(
        grid=grid,
        output_path=cost_sensitivity_figure_path,
        root=root_path,
    )

    return SignalRobustnessResult(
        grid_path=grid_path,
        summary_path=summary_path,
        report_path=report_path,
        heatmap_figure_path=heatmap_figure_path,
        cost_sensitivity_figure_path=cost_sensitivity_figure_path,
    )


def build_signal_robustness_report(
    *,
    grid: pd.DataFrame,
    summary: pd.DataFrame,
    signals: tuple[str, ...],
    rebalances: tuple[int, ...],
    top_ns: tuple[int, ...],
    cost_bps_grid: tuple[float, ...],
) -> str:
    """Build the markdown report for the robustness sweep."""
    usable = grid[grid["status"].astype(str).str.startswith("ok")].copy()
    momentum_slice = usable.loc[usable["signal"] == "momentum_20d"].copy()
    robust_signal = _most_robust_signal(summary)
    fragile_rows = _fragile_rows(usable)

    lines = [
        "# Signal Robustness Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report summarizes a parameter sweep over the existing signal-backtest workflow. It is a research diagnostic only and includes no trading recommendation.",
        "",
        "## Sweep setup",
        f"- Signals: {', '.join(signals)}",
        f"- Rebalance intervals: {', '.join(str(value) for value in rebalances)} trading days",
        f"- Top-N settings: {', '.join(str(value) for value in top_ns)} names",
        f"- Cost grid (bps): {', '.join(_format_cost(value) for value in cost_bps_grid)}",
        "",
        "## Answers",
        f"- Does momentum_20d remain positive across most reasonable settings? {_answer_momentum_positive(summary)}",
        f"- Is performance robust to higher costs? {_answer_cost_robustness(momentum_slice)}",
        f"- Is performance robust to top_n choice? {_answer_top_n_robustness(momentum_slice)}",
        f"- Is performance robust to rebalance interval? {_answer_rebalance_robustness(momentum_slice)}",
        f"- Which signal is most robust? {robust_signal}.",
        f"- Which parameter choices are fragile? {fragile_rows}.",
        "- No trading recommendation.",
        "",
        "## Per-signal summary",
    ]

    if summary.empty:
        lines.append("- No usable robustness results were available.")
    else:
        for row in summary.sort_values(
            [
                "fraction_positive_net_excess_return",
                "fraction_positive_information_ratio",
                "median_net_excess_return",
            ],
            ascending=[False, False, False],
        ).itertuples(index=False):
            lines.append(
                "- "
                f"{row.signal}: positive net excess in {row.fraction_positive_net_excess_return:.1%} "
                f"of combinations, positive IR in {row.fraction_positive_information_ratio:.1%}, "
                f"median net excess {row.median_net_excess_return:.4f}, "
                f"median Sharpe {row.median_sharpe:.4f}, median max drawdown {row.median_max_drawdown:.4f}."
            )

    return "\n".join(lines) + "\n"


def _build_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the full grid into one summary row per signal."""
    if grid.empty:
        return pd.DataFrame(
            columns=[
                "signal",
                "n_parameter_combinations",
                "fraction_positive_net_excess_return",
                "fraction_positive_information_ratio",
                "median_net_excess_return",
                "median_sharpe",
                "median_max_drawdown",
                "best_parameter_set_by_information_ratio",
                "worst_parameter_set_by_net_excess_return",
                "cost_sensitivity_to_cost_bps",
            ]
        )

    rows: list[dict[str, object]] = []
    for signal_name, group in grid.groupby("signal", sort=True):
        usable = group[group["status"].astype(str).str.startswith("ok")].copy()
        best = _pick_best_row(
            usable,
            primary="information_ratio_net",
            secondary="annualized_excess_return_net",
            ascending=(False, False),
        )
        worst = _pick_best_row(
            usable,
            primary="annualized_excess_return_net",
            secondary="information_ratio_net",
            ascending=(True, True),
        )
        rows.append(
            {
                "signal": signal_name,
                "n_parameter_combinations": int(len(group)),
                "fraction_positive_net_excess_return": float(
                    (usable["annualized_excess_return_net"] > 0.0).mean()
                )
                if not usable.empty
                else float("nan"),
                "fraction_positive_information_ratio": float(
                    (usable["information_ratio_net"] > 0.0).mean()
                )
                if not usable.empty
                else float("nan"),
                "median_net_excess_return": float(
                    usable["annualized_excess_return_net"].median()
                )
                if not usable.empty
                else float("nan"),
                "median_sharpe": float(usable["sharpe_net"].median())
                if not usable.empty
                else float("nan"),
                "median_max_drawdown": float(usable["max_drawdown_net"].median())
                if not usable.empty
                else float("nan"),
                "best_parameter_set_by_information_ratio": json.dumps(
                    best, sort_keys=True
                ),
                "worst_parameter_set_by_net_excess_return": json.dumps(
                    worst, sort_keys=True
                ),
                "cost_sensitivity_to_cost_bps": json.dumps(
                    _cost_sensitivity_summary(usable),
                    sort_keys=True,
                ),
            }
        )
    return pd.DataFrame(rows)


def _pick_best_row(
    frame: pd.DataFrame,
    *,
    primary: str,
    secondary: str,
    ascending: tuple[bool, bool],
) -> dict[str, object]:
    """Return the parameter triple for the best or worst usable row."""
    if frame.empty:
        return {}
    picked = frame.sort_values([primary, secondary], ascending=list(ascending)).iloc[0]
    return {
        "rebalance": int(picked["rebalance"]),
        "top_n": int(picked["top_n"]),
        "cost_bps": float(picked["cost_bps"]),
    }


def _cost_sensitivity_summary(frame: pd.DataFrame) -> dict[str, float | None]:
    """Summarize median net excess return at each cost point."""
    if frame.empty:
        return {}
    rows: dict[str, float | None] = {}
    for cost_bps, group in frame.groupby("cost_bps", sort=True):
        value = group["annualized_excess_return_net"].median()
        rows[_format_cost(cost_bps)] = None if pd.isna(value) else float(value)
    return rows


def _build_run_id(*, signal: str, rebalance: int, top_n: int, cost_bps: float) -> str:
    """Create a stable path-safe identifier for one sweep combination."""
    signal_slug = signal.replace("/", "_").replace(" ", "_")
    cost_slug = _format_cost(cost_bps).replace(".", "p")
    return f"{signal_slug}__rebalance_{rebalance}__top_n_{top_n}__cost_bps_{cost_slug}"


def _validate_signals(signals: tuple[str, ...]) -> tuple[str, ...]:
    """Require at least one requested signal."""
    normalized = tuple(signal.strip() for signal in signals if signal.strip())
    if not normalized:
        raise ValueError("At least one signal is required.")
    return normalized


def _validate_rebalances(rebalances: tuple[int, ...]) -> tuple[int, ...]:
    """Require positive rebalance intervals."""
    if not rebalances:
        raise ValueError("At least one rebalance interval is required.")
    if any(value <= 0 for value in rebalances):
        raise ValueError("Rebalance intervals must be positive integers.")
    return rebalances


def _validate_top_ns(top_ns: tuple[int, ...]) -> tuple[int, ...]:
    """Require positive top-N settings."""
    if not top_ns:
        raise ValueError("At least one top_n value is required.")
    if any(value <= 0 for value in top_ns):
        raise ValueError("Top-N settings must be positive integers.")
    return top_ns


def _validate_cost_grid(cost_bps_grid: tuple[float, ...]) -> tuple[float, ...]:
    """Require a non-empty non-negative cost grid."""
    if not cost_bps_grid:
        raise ValueError("At least one transaction-cost assumption is required.")
    if any(value < 0.0 for value in cost_bps_grid):
        raise ValueError("Transaction costs must be non-negative.")
    return tuple(float(value) for value in cost_bps_grid)


def _answer_momentum_positive(summary: pd.DataFrame) -> str:
    """Answer the headline question for momentum_20d."""
    if summary.empty:
        return "no usable sweep results were available."
    row = summary.loc[summary["signal"] == "momentum_20d"]
    if row.empty or pd.isna(row.iloc[0]["fraction_positive_net_excess_return"]):
        return "momentum_20d did not produce enough usable runs to judge."
    fraction = float(row.iloc[0]["fraction_positive_net_excess_return"])
    if fraction >= 0.7:
        return f"yes; momentum_20d has positive net excess return in {fraction:.1%} of combinations."
    if fraction >= 0.5:
        return f"mixed; momentum_20d is positive in {fraction:.1%} of combinations."
    return f"no; momentum_20d is positive in only {fraction:.1%} of combinations."


def _answer_cost_robustness(momentum_slice: pd.DataFrame) -> str:
    """Assess whether momentum_20d degrades materially at higher cost."""
    if momentum_slice.empty:
        return "not enough usable momentum_20d runs to assess."
    medians = momentum_slice.groupby("cost_bps", sort=True)[
        "annualized_excess_return_net"
    ].median()
    if len(medians) < 2:
        return "cost sensitivity could not be assessed from a single cost point."
    first = float(medians.iloc[0])
    last = float(medians.iloc[-1])
    if last > 0.0 and last >= 0.5 * first:
        return (
            f"mostly yes; median net excess return declines from {first:.4f} to {last:.4f} "
            "but stays positive at the highest tested cost."
        )
    if last > 0.0:
        return (
            f"partially; median net excess return declines from {first:.4f} to {last:.4f} "
            "and remains positive, but the drag is material."
        )
    return (
        f"no; median net excess return declines from {first:.4f} to {last:.4f} "
        "and loses positivity at higher cost."
    )


def _answer_top_n_robustness(momentum_slice: pd.DataFrame) -> str:
    """Assess robustness across top_n settings for momentum_20d."""
    if momentum_slice.empty:
        return "not enough usable momentum_20d runs to assess."
    by_top_n = momentum_slice.groupby("top_n", sort=True)[
        "annualized_excess_return_net"
    ].median()
    positive_fraction = float((by_top_n > 0.0).mean())
    if positive_fraction == 1.0:
        return (
            "yes; median net excess return stays positive for every tested top_n "
            f"({', '.join(str(index) for index in by_top_n.index)})."
        )
    if positive_fraction >= 0.5:
        return "mixed; some top_n settings stay positive, but at least one does not."
    return (
        "no; most tested top_n settings fail to keep median net excess return positive."
    )


def _answer_rebalance_robustness(momentum_slice: pd.DataFrame) -> str:
    """Assess robustness across rebalance intervals for momentum_20d."""
    if momentum_slice.empty:
        return "not enough usable momentum_20d runs to assess."
    by_rebalance = momentum_slice.groupby("rebalance", sort=True)[
        "annualized_excess_return_net"
    ].median()
    positive_fraction = float((by_rebalance > 0.0).mean())
    if positive_fraction == 1.0:
        return (
            "yes; median net excess return stays positive for every tested rebalance interval "
            f"({', '.join(str(index) for index in by_rebalance.index)} days)."
        )
    if positive_fraction >= 0.5:
        return (
            "mixed; some rebalance intervals stay positive, but at least one does not."
        )
    return "no; most tested rebalance intervals fail to keep median net excess return positive."


def _most_robust_signal(summary: pd.DataFrame) -> str:
    """Pick the signal with the strongest robustness profile."""
    if summary.empty:
        return "no usable signal"
    winner = summary.sort_values(
        [
            "fraction_positive_net_excess_return",
            "fraction_positive_information_ratio",
            "median_net_excess_return",
        ],
        ascending=[False, False, False],
    ).iloc[0]
    return (
        f"{winner['signal']} with {winner['fraction_positive_net_excess_return']:.1%} "
        "positive net-excess combinations"
    )


def _fragile_rows(usable: pd.DataFrame) -> str:
    """Describe the weakest parameter combinations across all signals."""
    if usable.empty:
        return "no usable combinations were available."
    weakest = usable.sort_values(
        ["annualized_excess_return_net", "information_ratio_net"],
        ascending=[True, True],
    ).head(3)
    fragments = [
        (
            f"{row.signal} (rebalance={int(row.rebalance)}, top_n={int(row.top_n)}, "
            f"cost_bps={_format_cost(row.cost_bps)}, net_excess={row.annualized_excess_return_net:.4f})"
        )
        for row in weakest.itertuples(index=False)
    ]
    return "; ".join(fragments)


def _plot_momentum_heatmap(
    *,
    grid: pd.DataFrame,
    signal_name: str,
    output_path: Path,
    root: Path,
) -> None:
    """Plot a rebalance-by-top_n heatmap for one signal."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    subset = grid[
        (grid["signal"] == signal_name)
        & (grid["status"].astype(str).str.startswith("ok"))
    ].copy()
    if subset.empty:
        axis.text(0.5, 0.5, "No usable runs", ha="center", va="center")
    else:
        pivot = (
            subset.groupby(["rebalance", "top_n"], sort=True)[
                "annualized_excess_return_net"
            ]
            .median()
            .unstack("top_n")
            .sort_index()
        )
        image = axis.imshow(
            pivot.to_numpy(dtype="float64"), aspect="auto", cmap="RdYlGn"
        )
        axis.set_xticks(range(len(pivot.columns)))
        axis.set_xticklabels([str(value) for value in pivot.columns])
        axis.set_yticks(range(len(pivot.index)))
        axis.set_yticklabels([str(value) for value in pivot.index])
        axis.set_xlabel("top_n")
        axis.set_ylabel("rebalance")
        axis.set_title(f"{signal_name} median net excess return")
        for row_index, rebalance in enumerate(pivot.index):
            for col_index, top_n in enumerate(pivot.columns):
                value = pivot.loc[rebalance, top_n]
                if not pd.isna(value):
                    axis.text(
                        col_index, row_index, f"{value:.2f}", ha="center", va="center"
                    )
        figure.colorbar(image, ax=axis, shrink=0.9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_cost_sensitivity(
    *,
    grid: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot median net excess return against transaction cost for each signal."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 5))
    usable = grid[grid["status"].astype(str).str.startswith("ok")].copy()
    if not usable.empty:
        summary = (
            usable.groupby(["signal", "cost_bps"], sort=True)[
                "annualized_excess_return_net"
            ]
            .median()
            .reset_index()
        )
        for signal_name, group in summary.groupby("signal", sort=True):
            ordered = group.sort_values("cost_bps")
            axis.plot(
                ordered["cost_bps"],
                ordered["annualized_excess_return_net"],
                marker="o",
                label=signal_name,
            )
        axis.axhline(0.0, color="black", linewidth=1.0, linestyle="--")
        if axis.get_legend_handles_labels()[1]:
            axis.legend(fontsize=8)
    axis.set_title("Signal robustness cost sensitivity")
    axis.set_xlabel("Cost (bps)")
    axis.set_ylabel("Median annualized net excess return")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _configure_matplotlib(*, root: Path) -> None:
    """Configure a headless Matplotlib backend with repo-local cache."""
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")


def _format_cost(value: float) -> str:
    """Format a cost assumption into a stable compact string."""
    rounded = round(float(value), 10)
    if math.isclose(rounded, round(rounded)):
        return f"{rounded:.1f}"
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


__all__ = [
    "SignalRobustnessResult",
    "build_signal_robustness_report",
    "run_signal_robustness_pipeline",
]
