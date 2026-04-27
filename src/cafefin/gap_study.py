"""Gap-event study tooling for pair analysis using raw OHLCV data."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cafefin._pair import validate_pair
from cafefin.diagnostics import DataValidationError

DEFAULT_HORIZONS: tuple[int, ...] = (1, 2, 3, 5, 10)
DEFAULT_THRESHOLD = 2.0
DEFAULT_VOL_WINDOW = 60
DEFAULT_GAP_VOL_WINDOW = 60
DEFAULT_MIN_ABS_PCT = 0.015
DEFAULT_MIN_EVENTS = 20


@dataclass(frozen=True)
class GapStudyResult:
    """Summary of persisted gap-study outputs."""

    summary_path: Path
    events_path: Path
    report_path: Path
    cc_returns_figure_path: Path
    gap_response_figure_path: Path
    hit_rates_figure_path: Path
    sensitivity_path: Path | None
    event_sensitivity_path: Path | None


def run_gap_study_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = ("VHM", "VIC"),
    threshold: float = DEFAULT_THRESHOLD,
    vol_window: int = DEFAULT_VOL_WINDOW,
    gap_vol_window: int = DEFAULT_GAP_VOL_WINDOW,
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    min_events: int = DEFAULT_MIN_EVENTS,
    non_overlap: bool = False,
    threshold_grid: tuple[float, ...] = (),
    min_abs_pct_grid: tuple[float, ...] = (),
) -> GapStudyResult:
    """Run the full gap-event study and persist tables, figures, and report."""
    normalized_tickers = validate_pair(tickers)
    root_path = Path(root)
    raw, metadata = load_raw_ohlcv(root=root_path, tickers=normalized_tickers)
    pair_frame = build_pair_event_frame(
        raw,
        tickers=normalized_tickers,
        vol_window=vol_window,
        gap_vol_window=gap_vol_window,
    )
    event_table = build_gap_event_table(
        pair_frame,
        tickers=normalized_tickers,
        threshold=threshold,
        min_abs_pct=min_abs_pct,
        horizons=horizons,
        non_overlap=non_overlap,
    )
    summary = summarize_gap_events(
        event_table,
        pair_frame,
        tickers=normalized_tickers,
        threshold=threshold,
        min_abs_pct=min_abs_pct,
        horizons=horizons,
    )

    tables_dir = root_path / "outputs" / "tables"
    figures_dir = root_path / "outputs" / "figures"
    reports_dir = root_path / "outputs" / "reports"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = tables_dir / "gap_study_summary.csv"
    events_path = tables_dir / "gap_study_events.csv"
    summary.to_csv(summary_path, index=False)
    event_table.to_csv(events_path, index=False)

    sensitivity_path: Path | None = None
    event_sensitivity_path: Path | None = None
    if threshold_grid or min_abs_pct_grid:
        thresholds = threshold_grid or (threshold,)
        min_pcts = min_abs_pct_grid or (min_abs_pct,)

        gap_sensitivity = build_gap_threshold_sensitivity(
            pair_frame,
            tickers=normalized_tickers,
            thresholds=thresholds,
            min_abs_pcts=min_pcts,
            horizons=horizons,
            non_overlap=non_overlap,
        )
        sensitivity_path = tables_dir / "gap_threshold_sensitivity.csv"
        gap_sensitivity.to_csv(sensitivity_path, index=False)

        event_sensitivity = build_return_threshold_sensitivity(
            pair_frame,
            tickers=normalized_tickers,
            thresholds=thresholds,
            min_abs_pcts=min_pcts,
            horizons=horizons,
            non_overlap=non_overlap,
        )
        event_sensitivity_path = tables_dir / "event_threshold_sensitivity.csv"
        event_sensitivity.to_csv(event_sensitivity_path, index=False)

    cc_returns_figure_path = figures_dir / "gap_study_cc_returns.png"
    gap_response_figure_path = figures_dir / "gap_study_gap_response.png"
    hit_rates_figure_path = figures_dir / "gap_study_hit_rates.png"
    _plot_gap_summary(
        summary,
        value_column="mean_follower_cc_return",
        output_path=cc_returns_figure_path,
        title="Gap Study: Mean Follower Cumulative CC Return",
        ylabel="Mean CC return",
        root=root_path,
    )
    _plot_gap_summary(
        summary,
        value_column="mean_follower_gap_DplusN",
        output_path=gap_response_figure_path,
        title="Gap Study: Mean Follower Gap Response",
        ylabel="Mean gap response",
        root=root_path,
    )
    _plot_gap_summary(
        summary,
        value_column="hit_rate_same_direction_cc",
        output_path=hit_rates_figure_path,
        title="Gap Study: Same-Direction Hit Rate",
        ylabel="Hit rate",
        root=root_path,
    )

    report_path = reports_dir / "gap_study.md"
    report_path.write_text(
        build_gap_study_report(
            summary=summary,
            metadata=metadata,
            threshold=threshold,
            vol_window=vol_window,
            gap_vol_window=gap_vol_window,
            min_abs_pct=min_abs_pct,
            horizons=horizons,
            min_events=min_events,
            non_overlap=non_overlap,
            sensitivity_used=bool(threshold_grid or min_abs_pct_grid),
        )
    )

    return GapStudyResult(
        summary_path=summary_path,
        events_path=events_path,
        report_path=report_path,
        cc_returns_figure_path=cc_returns_figure_path,
        gap_response_figure_path=gap_response_figure_path,
        hit_rates_figure_path=hit_rates_figure_path,
        sensitivity_path=sensitivity_path,
        event_sensitivity_path=event_sensitivity_path,
    )


def load_raw_ohlcv(
    *, root: str | Path = ".", tickers: tuple[str, str] = ("VHM", "VIC")
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load raw OHLCV data for the active source or fail with a clear message."""
    root_path = Path(root)
    metadata = _load_metadata(root=root_path)
    source = str(metadata.get("source", "")).lower()
    candidates = []
    if source in {"vnstock", "yahoo"}:
        candidates.append(root_path / "data" / "raw" / f"{source}_prices.csv")
    candidates.extend(
        [
            root_path / "data" / "raw" / "vnstock_prices.csv",
            root_path / "data" / "raw" / "yahoo_prices.csv",
        ]
    )

    raw_path = next((path for path in candidates if path.exists()), None)
    if raw_path is None:
        raise DataValidationError(
            "Gap study requires raw OHLCV data with open and close columns. Run fetch first."
        )

    raw = pd.read_csv(raw_path, parse_dates=["date"])
    required_columns = {"date", "ticker", "open", "close"}
    if not required_columns.issubset(raw.columns):
        raise DataValidationError(
            "Gap study requires raw OHLCV data with open and close columns. Run fetch first."
        )

    filtered = raw.loc[raw["ticker"].isin(tickers)].copy()
    if filtered.empty:
        raise DataValidationError(
            "Raw OHLCV data does not contain the requested tickers."
        )

    filtered = filtered.sort_values(["ticker", "date"], ignore_index=True)
    return filtered, metadata


def build_pair_event_frame(
    raw: pd.DataFrame,
    *,
    tickers: tuple[str, str] = ("VHM", "VIC"),
    vol_window: int = DEFAULT_VOL_WINDOW,
    gap_vol_window: int = DEFAULT_GAP_VOL_WINDOW,
) -> pd.DataFrame:
    """Build a common-date event frame with returns, gaps, and shifted volatilities."""
    per_ticker: list[pd.DataFrame] = []
    for ticker in tickers:
        frame = raw.loc[raw["ticker"] == ticker, ["date", "open", "close"]].copy()
        frame = frame.sort_values("date", ignore_index=True)
        frame["prev_close"] = frame["close"].shift(1)
        frame["cc_return"] = np.log(frame["close"] / frame["prev_close"])
        frame["cc_pct"] = np.exp(frame["cc_return"]) - 1.0
        frame["return_noise"] = frame["cc_return"].rolling(vol_window).std().shift(1)
        frame["return_z"] = frame["cc_return"] / frame["return_noise"]
        frame["gap"] = np.log(frame["open"] / frame["prev_close"])
        frame["gap_pct"] = frame["open"] / frame["prev_close"] - 1.0
        frame["gap_noise"] = frame["gap"].rolling(gap_vol_window).std().shift(1)
        frame["gap_z"] = frame["gap"] / frame["gap_noise"]
        frame["intraday_return"] = np.log(frame["close"] / frame["open"])
        renamed = frame.rename(
            columns={
                "open": f"{ticker}_open",
                "close": f"{ticker}_close",
                "prev_close": f"{ticker}_prev_close",
                "cc_return": f"{ticker}_cc_return",
                "cc_pct": f"{ticker}_cc_pct",
                "return_noise": f"{ticker}_return_noise",
                "return_z": f"{ticker}_return_z",
                "gap": f"{ticker}_gap",
                "gap_pct": f"{ticker}_gap_pct",
                "gap_noise": f"{ticker}_gap_noise",
                "gap_z": f"{ticker}_gap_z",
                "intraday_return": f"{ticker}_intraday_return",
            }
        )
        per_ticker.append(renamed)

    merged = per_ticker[0]
    for frame in per_ticker[1:]:
        merged = merged.merge(frame, on="date", how="inner")
    return merged.sort_values("date", ignore_index=True)


def classify_event_flags(
    pair_frame: pd.DataFrame,
    *,
    tickers: tuple[str, str] = ("VHM", "VIC"),
    threshold: float = DEFAULT_THRESHOLD,
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT,
) -> pd.DataFrame:
    """Classify close-to-close and gap events using both z-score and raw thresholds."""
    classified = pair_frame.copy()
    for ticker in tickers:
        classified[f"{ticker}_up_event"] = (
            classified[f"{ticker}_return_z"] >= threshold
        ) & (classified[f"{ticker}_cc_pct"] >= min_abs_pct)
        classified[f"{ticker}_down_event"] = (
            classified[f"{ticker}_return_z"] <= -threshold
        ) & (classified[f"{ticker}_cc_pct"] <= -min_abs_pct)
        classified[f"{ticker}_gap_up_event"] = (
            classified[f"{ticker}_gap_z"] >= threshold
        ) & (classified[f"{ticker}_gap_pct"] >= min_abs_pct)
        classified[f"{ticker}_gap_down_event"] = (
            classified[f"{ticker}_gap_z"] <= -threshold
        ) & (classified[f"{ticker}_gap_pct"] <= -min_abs_pct)
    return classified


def build_gap_event_table(
    pair_frame: pd.DataFrame,
    *,
    tickers: tuple[str, str] = ("VHM", "VIC"),
    threshold: float = DEFAULT_THRESHOLD,
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    non_overlap: bool = False,
) -> pd.DataFrame:
    """Create event-level follower response records for gap events."""
    classified = classify_event_flags(
        pair_frame,
        tickers=tickers,
        threshold=threshold,
        min_abs_pct=min_abs_pct,
    )
    max_horizon = max(horizons)
    rows: list[dict[str, object]] = []

    for leader, follower in ((tickers[0], tickers[1]), (tickers[1], tickers[0])):
        for direction in ("up", "down"):
            event_column = f"{leader}_gap_{direction}_event"
            if event_column not in classified.columns:
                continue
            indices = classified.index[classified[event_column]].tolist()
            if non_overlap:
                indices = _enforce_non_overlap(indices, max_horizon)
            sign = 1.0 if direction == "up" else -1.0
            for index in indices:
                for horizon in horizons:
                    forward_index = index + horizon
                    if forward_index >= len(classified):
                        continue
                    row = classified.iloc[index]
                    forward_row = classified.iloc[forward_index]
                    rows.append(
                        {
                            "event_date": row["date"],
                            "event_type": f"{leader}_gap_{direction}",
                            "leader": leader,
                            "follower": follower,
                            "event_direction": direction,
                            "threshold": threshold,
                            "min_abs_pct": min_abs_pct,
                            "leader_gap": float(row[f"{leader}_gap"]),
                            "leader_gap_z": float(row[f"{leader}_gap_z"]),
                            "leader_intraday_return": float(
                                row[f"{leader}_intraday_return"]
                            ),
                            "follower_same_day_gap": float(row[f"{follower}_gap"]),
                            "follower_same_day_intraday": float(
                                row[f"{follower}_intraday_return"]
                            ),
                            "horizon": horizon,
                            "direction_sign": sign,
                            "follower_cc_return_D_to_DplusN": float(
                                np.log(
                                    forward_row[f"{follower}_close"]
                                    / row[f"{follower}_close"]
                                )
                            ),
                            "follower_gap_DplusN": float(
                                forward_row[f"{follower}_gap"]
                            ),
                            "follower_intraday_DplusN": float(
                                forward_row[f"{follower}_intraday_return"]
                            ),
                        }
                    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "event_date",
                "event_type",
                "leader",
                "follower",
                "leader_gap",
                "leader_gap_z",
                "leader_intraday_return",
                "follower_same_day_gap",
                "follower_same_day_intraday",
                "horizon",
                "follower_cc_return_D_to_DplusN",
                "follower_gap_DplusN",
                "follower_intraday_DplusN",
            ]
        )

    event_table = pd.DataFrame(rows)
    return event_table.drop(columns=["direction_sign"])


def summarize_gap_events(
    event_table: pd.DataFrame,
    pair_frame: pd.DataFrame,
    *,
    tickers: tuple[str, str] = ("VHM", "VIC"),
    threshold: float = DEFAULT_THRESHOLD,
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
) -> pd.DataFrame:
    """Summarize gap-event results by event type and horizon."""
    if event_table.empty:
        return pd.DataFrame(
            columns=[
                "event_type",
                "leader",
                "follower",
                "event_direction",
                "threshold",
                "min_abs_pct",
                "horizon",
                "n_events",
                "mean_follower_cc_return",
                "median_follower_cc_return",
                "t_stat_cc",
                "p_value_cc",
                "hit_rate_same_direction_cc",
                "mean_follower_gap_DplusN",
                "hit_rate_same_direction_gap_DplusN",
                "mean_follower_intraday_DplusN",
                "hit_rate_same_direction_intraday_DplusN",
                "baseline_mean_cc",
                "excess_mean_cc_vs_baseline",
                "bootstrap_95ci_cc_low",
                "bootstrap_95ci_cc_high",
            ]
        )

    rows: list[dict[str, object]] = []
    for (event_type, horizon), group in event_table.groupby(
        ["event_type", "horizon"], sort=True
    ):
        leader = str(group["leader"].iloc[0])
        follower = str(group["follower"].iloc[0])
        direction = str(group["event_direction"].iloc[0])
        sign = 1.0 if direction == "up" else -1.0
        baseline = _baseline_forward_returns(
            pair_frame, follower=follower, horizon=int(horizon)
        )
        cc = group["follower_cc_return_D_to_DplusN"].to_numpy(dtype="float64")
        gap = group["follower_gap_DplusN"].to_numpy(dtype="float64")
        intraday = group["follower_intraday_DplusN"].to_numpy(dtype="float64")
        rows.append(
            {
                "event_type": event_type,
                "leader": leader,
                "follower": follower,
                "event_direction": direction,
                "threshold": threshold,
                "min_abs_pct": min_abs_pct,
                "horizon": int(horizon),
                "n_events": int(len(group)),
                "mean_follower_cc_return": float(np.mean(cc)),
                "median_follower_cc_return": float(np.median(cc)),
                "t_stat_cc": _t_stat(cc),
                "p_value_cc": _p_value(cc),
                "hit_rate_same_direction_cc": float(np.mean(np.sign(cc) == sign)),
                "mean_follower_gap_DplusN": float(np.mean(gap)),
                "hit_rate_same_direction_gap_DplusN": float(
                    np.mean(np.sign(gap) == sign)
                ),
                "mean_follower_intraday_DplusN": float(np.mean(intraday)),
                "hit_rate_same_direction_intraday_DplusN": float(
                    np.mean(np.sign(intraday) == sign)
                ),
                "baseline_mean_cc": float(np.mean(baseline))
                if len(baseline)
                else float("nan"),
                "excess_mean_cc_vs_baseline": float(np.mean(cc) - np.mean(baseline))
                if len(baseline)
                else float("nan"),
                "bootstrap_95ci_cc_low": _bootstrap_ci(cc)[0],
                "bootstrap_95ci_cc_high": _bootstrap_ci(cc)[1],
            }
        )
    return pd.DataFrame(rows)


def build_gap_threshold_sensitivity(
    pair_frame: pd.DataFrame,
    *,
    tickers: tuple[str, str],
    thresholds: tuple[float, ...],
    min_abs_pcts: tuple[float, ...],
    horizons: tuple[int, ...],
    non_overlap: bool,
) -> pd.DataFrame:
    """Run gap-study sensitivity over threshold combinations."""
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        for min_abs_pct in min_abs_pcts:
            events = build_gap_event_table(
                pair_frame,
                tickers=tickers,
                threshold=threshold,
                min_abs_pct=min_abs_pct,
                horizons=horizons,
                non_overlap=non_overlap,
            )
            summary = summarize_gap_events(
                events,
                pair_frame,
                tickers=tickers,
                threshold=threshold,
                min_abs_pct=min_abs_pct,
                horizons=horizons,
            )
            for _, row in summary.iterrows():
                rows.append(
                    {
                        "threshold": threshold,
                        "min_abs_pct": min_abs_pct,
                        "event_type": row["event_type"],
                        "horizon": int(row["horizon"]),
                        "n_events": int(row["n_events"]),
                        "mean_forward_return": float(row["mean_follower_cc_return"]),
                        "hit_rate_same_direction": float(
                            row["hit_rate_same_direction_cc"]
                        ),
                        "p_value": float(row["p_value_cc"]),
                        "bootstrap_95ci_low": float(row["bootstrap_95ci_cc_low"]),
                        "bootstrap_95ci_high": float(row["bootstrap_95ci_cc_high"]),
                    }
                )
    return pd.DataFrame(rows)


def build_return_threshold_sensitivity(
    pair_frame: pd.DataFrame,
    *,
    tickers: tuple[str, str],
    thresholds: tuple[float, ...],
    min_abs_pcts: tuple[float, ...],
    horizons: tuple[int, ...],
    non_overlap: bool,
) -> pd.DataFrame:
    """Run close-to-close event sensitivity over threshold combinations."""
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        for min_abs_pct in min_abs_pcts:
            classified = classify_event_flags(
                pair_frame,
                tickers=tickers,
                threshold=threshold,
                min_abs_pct=min_abs_pct,
            )
            for leader, follower in (
                (tickers[0], tickers[1]),
                (tickers[1], tickers[0]),
            ):
                for direction in ("up", "down"):
                    event_column = f"{leader}_{direction}_event"
                    indices = classified.index[classified[event_column]].tolist()
                    if non_overlap:
                        indices = _enforce_non_overlap(indices, max(horizons))
                    sign = 1.0 if direction == "up" else -1.0
                    for horizon in horizons:
                        values: list[float] = []
                        for index in indices:
                            forward_index = index + horizon
                            if forward_index >= len(classified):
                                continue
                            values.append(
                                float(
                                    np.log(
                                        classified.iloc[forward_index][
                                            f"{follower}_close"
                                        ]
                                        / classified.iloc[index][f"{follower}_close"]
                                    )
                                )
                            )
                        array = np.asarray(values, dtype="float64")
                        rows.append(
                            {
                                "threshold": threshold,
                                "min_abs_pct": min_abs_pct,
                                "event_type": f"{leader}_{direction}",
                                "horizon": horizon,
                                "n_events": int(len(array)),
                                "mean_forward_return": float(np.mean(array))
                                if len(array)
                                else float("nan"),
                                "hit_rate_same_direction": float(
                                    np.mean(np.sign(array) == sign)
                                )
                                if len(array)
                                else float("nan"),
                                "p_value": _p_value(array),
                                "bootstrap_95ci_low": _bootstrap_ci(array)[0],
                                "bootstrap_95ci_high": _bootstrap_ci(array)[1],
                            }
                        )
    return pd.DataFrame(rows)


def build_gap_study_report(
    *,
    summary: pd.DataFrame,
    metadata: dict[str, object],
    threshold: float,
    vol_window: int,
    gap_vol_window: int,
    min_abs_pct: float,
    horizons: tuple[int, ...],
    min_events: int,
    non_overlap: bool,
    sensitivity_used: bool,
) -> str:
    """Build the markdown gap-study report."""
    provenance = (
        metadata.get("provenance")
        or metadata.get("data_provenance")
        or metadata.get("source")
        or "unknown"
    )
    warnings = (
        metadata.get("warnings") if isinstance(metadata.get("warnings"), list) else []
    )
    lines = [
        "# Gap Study Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report evaluates whether large opening gaps in one ticker are followed by moves in the other ticker. It is descriptive and does not provide a trading recommendation.",
        "",
        "## Event definition",
        "- Gap definition: `gap_t = log(open_t / close_(t-1))` using raw close, not adjusted close.",
        f"- Threshold: `{threshold}` standard deviations.",
        f"- Minimum absolute percent filter: `{min_abs_pct:.4f}`.",
        f"- Close-to-close volatility window: `{vol_window}` trading days.",
        f"- Gap volatility window: `{gap_vol_window}` trading days.",
        "- Rolling volatility was shifted by 1 day for event classification.",
        f"- Horizons: {', '.join(str(h) for h in horizons)} trading days.",
        f"- Non-overlap filter: {'on' if non_overlap else 'off'}.",
        f"- Sensitivity grid used: {'yes' if sensitivity_used else 'no'}.",
        "",
        "## Data provenance",
        f"- Source/provenance: {metadata.get('source', 'unknown')} / {provenance}",
    ]
    if warnings:
        lines.append("- Data-quality warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")

    lines.extend(
        [
            "",
            "## Event counts",
        ]
    )
    for event_type, frame in summary.groupby("event_type", sort=True):
        count = int(frame["n_events"].max()) if not frame.empty else 0
        warning = " Warning: low sample size." if count < min_events else ""
        lines.append(f"- {event_type}: {count} events.{warning}")

    lines.extend(["", "## Answers"])
    for event_type in (
        "VHM_gap_up",
        "VHM_gap_down",
        "VIC_gap_up",
        "VIC_gap_down",
    ):
        subset = summary.loc[summary["event_type"] == event_type].sort_values("horizon")
        if subset.empty:
            lines.append(f"- {event_type}: insufficient events.")
            continue
        best = subset.iloc[subset["excess_mean_cc_vs_baseline"].abs().argmax()]
        significance = (
            "statistically weak"
            if best["p_value_cc"] > 0.05
            else "more statistically notable"
        )
        lines.append(
            f"- {event_type}: the strongest horizon is D+{int(best['horizon'])} with mean excess close-to-close response `{best['excess_mean_cc_vs_baseline']:.4f}`; sample size `{int(best['n_events'])}` and signal is {significance}."
        )

    lines.extend(
        [
            "",
            "## Caveats",
            "- Gap mechanics use raw open and raw close because adjusted OHLC was not available.",
            "- Sample sizes below the configured minimum should be treated cautiously.",
            "- No trading recommendations are made.",
        ]
    )
    return "\n".join(lines)


def _baseline_forward_returns(
    pair_frame: pd.DataFrame, *, follower: str, horizon: int
) -> np.ndarray:
    """Compute unconditional follower cumulative returns for a given horizon."""
    values: list[float] = []
    for index in range(len(pair_frame) - horizon):
        values.append(
            float(
                np.log(
                    pair_frame.iloc[index + horizon][f"{follower}_close"]
                    / pair_frame.iloc[index][f"{follower}_close"]
                )
            )
        )
    return np.asarray(values, dtype="float64")


def _t_stat(values: np.ndarray) -> float:
    """Compute the one-sample t-statistic against zero."""
    if len(values) < 2:
        return float("nan")
    std = np.std(values, ddof=1)
    if std == 0 or not np.isfinite(std):
        return float("nan")
    return float(np.mean(values) / (std / np.sqrt(len(values))))


def _p_value(values: np.ndarray) -> float:
    """Compute a two-sided p-value against zero mean."""
    if len(values) < 2:
        return float("nan")
    try:
        return float(stats.ttest_1samp(values, popmean=0.0, nan_policy="omit").pvalue)
    except Exception:
        return float("nan")


def _bootstrap_ci(values: np.ndarray, *, n_bootstrap: int = 500) -> tuple[float, float]:
    """Bootstrap a 95% CI for the sample mean."""
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        value = float(values[0])
        return value, value
    generator = np.random.default_rng(42)
    samples = generator.choice(values, size=(n_bootstrap, len(values)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _plot_gap_summary(
    summary: pd.DataFrame,
    *,
    value_column: str,
    output_path: Path,
    title: str,
    ylabel: str,
    root: str | Path,
) -> None:
    """Plot a grouped line chart over horizon by event type."""
    plt = _get_pyplot(root=root)
    figure, axis = plt.subplots(figsize=(10, 5))
    for event_type, frame in summary.groupby("event_type", sort=True):
        axis.plot(frame["horizon"], frame[value_column], marker="o", label=event_type)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Horizon")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _get_pyplot(*, root: str | Path):
    """Import pyplot with a writable cache directory and a non-interactive backend."""
    os.environ.setdefault("MPLCONFIGDIR", str(Path(root) / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _load_metadata(*, root: Path) -> dict[str, object]:
    """Load processed metadata when available."""
    path = root / "data" / "processed" / "metadata.json"
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def _enforce_non_overlap(indices: list[int], horizon: int) -> list[int]:
    """Keep event indices separated by at least the max forecast horizon."""
    kept: list[int] = []
    last_kept = -(10**9)
    for index in indices:
        if index - last_kept >= horizon:
            kept.append(index)
            last_kept = index
    return kept


__all__ = [
    "GapStudyResult",
    "build_gap_event_table",
    "build_gap_study_report",
    "build_gap_threshold_sensitivity",
    "build_pair_event_frame",
    "build_return_threshold_sensitivity",
    "classify_event_flags",
    "load_raw_ohlcv",
    "run_gap_study_pipeline",
]
