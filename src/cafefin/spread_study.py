"""Spread mean-reversion study for ticker pairs."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from cafefin._pair import serialize_dates as _shared_serialize_dates
from cafefin._pair import validate_pair
from cafefin.features import load_adj_close_prices

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")
DEFAULT_HORIZONS: tuple[int, ...] = (1, 5, 10, 20, 60)
DEFAULT_BETA_MODE = "static_full_sample"
DEFAULT_BETA_WINDOW = 504
DEFAULT_MIN_BETA_OBS = 252
DEFAULT_Z_WINDOW = 252
DEFAULT_Z_ENTRY = 2.0
DEFAULT_Z_EXIT = 0.5
MIN_EVENT_COUNT_WARNING = 20


@dataclass(frozen=True)
class SpreadStudyResult:
    """Summary of persisted spread-study artifacts."""

    summary_path: Path
    mode_summary_path: Path
    events_path: Path
    episodes_path: Path
    report_path: Path
    mode_report_path: Path
    spread_zscore_figure_path: Path
    forward_reversion_figure_path: Path


def run_spread_study_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
    beta_mode: str = DEFAULT_BETA_MODE,
    beta_window: int = DEFAULT_BETA_WINDOW,
    min_beta_obs: int = DEFAULT_MIN_BETA_OBS,
    z_window: int = DEFAULT_Z_WINDOW,
    z_entry: float = DEFAULT_Z_ENTRY,
    z_exit: float = DEFAULT_Z_EXIT,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    non_overlap: bool = False,
) -> SpreadStudyResult:
    """Run the spread mean-reversion study and persist outputs."""
    normalized_tickers = validate_pair(tickers)
    normalized_beta_mode = _validate_beta_mode(beta_mode)
    normalized_horizons = _validate_horizons(horizons)
    _validate_windows(
        beta_window=beta_window, min_beta_obs=min_beta_obs, z_window=z_window
    )

    root_path = Path(root)
    prices = load_adj_close_prices(root=root_path)
    metadata = _load_metadata(root=root_path)
    spread_frame = build_spread_frame(
        prices,
        tickers=normalized_tickers,
        beta_mode=normalized_beta_mode,
        beta_window=beta_window,
        min_beta_obs=min_beta_obs,
        z_window=z_window,
    )
    event_table = build_spread_event_table(
        spread_frame,
        horizons=normalized_horizons,
        z_entry=z_entry,
        z_exit=z_exit,
        non_overlap=non_overlap,
    )
    summary = summarize_spread_events(
        event_table,
        beta_mode=normalized_beta_mode,
        beta_window=beta_window,
        min_beta_obs=min_beta_obs,
        z_entry=z_entry,
        z_exit=z_exit,
        z_window=z_window,
        non_overlap=non_overlap,
    )
    episodes = build_spread_episode_summary(event_table, horizons=normalized_horizons)

    tables_dir = root_path / "outputs" / "tables"
    figures_dir = root_path / "outputs" / "figures"
    reports_dir = root_path / "outputs" / "reports"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    summary_path = tables_dir / "spread_study_summary.csv"
    mode_summary_path = tables_dir / f"spread_study_summary_{normalized_beta_mode}.csv"
    events_path = tables_dir / "spread_study_events.csv"
    episodes_path = tables_dir / "spread_study_episodes.csv"
    report_path = reports_dir / "spread_study.md"
    mode_report_path = reports_dir / f"spread_study_{normalized_beta_mode}.md"
    spread_zscore_figure_path = figures_dir / "spread_zscore.png"
    forward_reversion_figure_path = figures_dir / "spread_study_forward_reversion.png"

    summary.to_csv(summary_path, index=False)
    summary.to_csv(mode_summary_path, index=False)
    _shared_serialize_dates(event_table, columns=("event_date",)).to_csv(
        events_path, index=False
    )
    episodes.to_csv(episodes_path, index=False)
    _plot_spread_zscore(
        spread_frame=spread_frame,
        z_entry=z_entry,
        z_exit=z_exit,
        output_path=spread_zscore_figure_path,
        root=root_path,
    )
    _plot_forward_reversion(
        summary=summary,
        output_path=forward_reversion_figure_path,
        root=root_path,
    )
    report = build_spread_study_report(
        summary=summary,
        episodes=episodes,
        spread_frame=spread_frame,
        metadata=metadata,
        beta_mode=normalized_beta_mode,
        beta_window=beta_window,
        min_beta_obs=min_beta_obs,
        z_window=z_window,
        z_entry=z_entry,
        z_exit=z_exit,
        horizons=normalized_horizons,
        non_overlap=non_overlap,
    )
    report_path.write_text(report)
    mode_report_path.write_text(report)

    return SpreadStudyResult(
        summary_path=summary_path,
        mode_summary_path=mode_summary_path,
        events_path=events_path,
        episodes_path=episodes_path,
        report_path=report_path,
        mode_report_path=mode_report_path,
        spread_zscore_figure_path=spread_zscore_figure_path,
        forward_reversion_figure_path=forward_reversion_figure_path,
    )


def build_spread_frame(
    prices: pd.DataFrame,
    *,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
    beta_mode: str = DEFAULT_BETA_MODE,
    beta_window: int = DEFAULT_BETA_WINDOW,
    min_beta_obs: int = DEFAULT_MIN_BETA_OBS,
    z_window: int = DEFAULT_Z_WINDOW,
) -> pd.DataFrame:
    """Build a spread frame with prior-only beta, spread, and z-score series."""
    normalized_tickers = validate_pair(tickers)
    normalized_beta_mode = _validate_beta_mode(beta_mode)
    _validate_windows(
        beta_window=beta_window, min_beta_obs=min_beta_obs, z_window=z_window
    )

    frame = prices.loc[:, ["date", *normalized_tickers]].copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date", ignore_index=True)
    frame["log_vhm"] = np.log(frame[normalized_tickers[0]].astype("float64"))
    frame["log_vic"] = np.log(frame[normalized_tickers[1]].astype("float64"))
    frame["beta"] = _estimate_beta_series(
        log_vhm=frame["log_vhm"],
        log_vic=frame["log_vic"],
        beta_mode=normalized_beta_mode,
        beta_window=beta_window,
        min_beta_obs=min_beta_obs,
    )
    frame["spread"] = frame["log_vhm"] - frame["beta"] * frame["log_vic"]
    shifted_spread = frame["spread"].shift(1)
    frame["spread_mean"] = shifted_spread.rolling(z_window).mean()
    frame["spread_std"] = shifted_spread.rolling(z_window).std()
    frame["spread_zscore"] = (frame["spread"] - frame["spread_mean"]) / frame[
        "spread_std"
    ]
    return frame


def build_spread_event_table(
    spread_frame: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
    z_entry: float = DEFAULT_Z_ENTRY,
    z_exit: float = DEFAULT_Z_EXIT,
    non_overlap: bool = False,
) -> pd.DataFrame:
    """Create event-level forward spread reversion records."""
    selected_indices = _select_event_indices(
        spread_frame=spread_frame,
        horizons=horizons,
        z_entry=z_entry,
        non_overlap=non_overlap,
    )
    rows: list[dict[str, object]] = []

    for event_type, indices in selected_indices.items():
        for episode_id, index in enumerate(indices, start=1):
            row = spread_frame.iloc[index]
            z_value = float(row["spread_zscore"])
            expected_sign = -1.0 if event_type == "high_spread" else 1.0
            time_to_exit, widens_further, adverse_move = _event_path_diagnostics(
                spread_frame=spread_frame,
                start_index=index,
                event_type=event_type,
                z_exit=z_exit,
            )

            for horizon in horizons:
                forward_index = index + horizon
                if forward_index >= len(spread_frame):
                    continue
                forward_row = spread_frame.iloc[forward_index]
                future_spread_change = float(forward_row["spread"] - row["spread"])
                vhm_return = float(forward_row["log_vhm"] - row["log_vhm"])
                vic_return = float(forward_row["log_vic"] - row["log_vic"])
                hedge_adjusted = vhm_return - float(row["beta"]) * vic_return
                rows.append(
                    {
                        "event_date": row["date"],
                        "event_type": event_type,
                        "episode_id": f"{event_type}_{episode_id}",
                        "horizon": int(horizon),
                        "z_score": z_value,
                        "beta_at_event": float(row["beta"]),
                        "spread_at_event": float(row["spread"]),
                        "future_spread_change": future_spread_change,
                        "hedge_adjusted_relative_return": hedge_adjusted,
                        "same_direction_reversion_hit": bool(
                            future_spread_change * expected_sign > 0.0
                        ),
                        "time_to_cross_z_exit": time_to_exit,
                        "episode_length": time_to_exit,
                        "max_adverse_spread_move_before_reversion": adverse_move,
                        "widens_further_before_reverting": widens_further,
                        "fraction_reverted_by_horizon": (
                            bool(time_to_exit is not None and time_to_exit <= horizon)
                        ),
                    }
                )

    if not rows:
        return pd.DataFrame(
            columns=[
                "event_date",
                "event_type",
                "episode_id",
                "horizon",
                "z_score",
                "beta_at_event",
                "spread_at_event",
                "future_spread_change",
                "hedge_adjusted_relative_return",
                "same_direction_reversion_hit",
                "time_to_cross_z_exit",
                "episode_length",
                "max_adverse_spread_move_before_reversion",
                "widens_further_before_reverting",
                "fraction_reverted_by_horizon",
            ]
        )
    return pd.DataFrame(rows)


def summarize_spread_events(
    event_table: pd.DataFrame,
    *,
    beta_mode: str,
    beta_window: int,
    min_beta_obs: int,
    z_entry: float,
    z_exit: float,
    z_window: int,
    non_overlap: bool,
) -> pd.DataFrame:
    """Summarize mean-reversion outcomes by event type and horizon."""
    if event_table.empty:
        return pd.DataFrame(
            columns=[
                "event_type",
                "horizon",
                "beta_mode",
                "beta_window",
                "min_beta_obs",
                "z_window",
                "z_entry",
                "z_exit",
                "non_overlap",
                "n_events",
                "mean_future_spread_change",
                "median_future_spread_change",
                "hit_rate_reversion",
                "mean_hedge_adjusted_relative_return",
                "median_hedge_adjusted_relative_return",
                "t_stat",
                "p_value",
                "bootstrap_95ci_low",
                "bootstrap_95ci_high",
                "average_time_to_cross_z_exit",
                "fraction_that_widens_further_before_reverting",
            ]
        )

    rows: list[dict[str, object]] = []
    for (event_type, horizon), group in event_table.groupby(
        ["event_type", "horizon"], sort=True
    ):
        future = group["future_spread_change"].to_numpy(dtype="float64")
        hedge = group["hedge_adjusted_relative_return"].to_numpy(dtype="float64")
        exit_times = group["time_to_cross_z_exit"].dropna().to_numpy(dtype="float64")
        rows.append(
            {
                "event_type": event_type,
                "horizon": int(horizon),
                "beta_mode": beta_mode,
                "beta_window": beta_window,
                "min_beta_obs": min_beta_obs,
                "z_window": z_window,
                "z_entry": z_entry,
                "z_exit": z_exit,
                "non_overlap": non_overlap,
                "n_events": int(group["episode_id"].nunique()),
                "mean_future_spread_change": float(np.mean(future)),
                "median_future_spread_change": float(np.median(future)),
                "hit_rate_reversion": float(
                    group["same_direction_reversion_hit"].mean()
                ),
                "mean_hedge_adjusted_relative_return": float(np.mean(hedge)),
                "median_hedge_adjusted_relative_return": float(np.median(hedge)),
                "t_stat": _t_stat(future),
                "p_value": _p_value(future),
                "bootstrap_95ci_low": _bootstrap_ci(future)[0],
                "bootstrap_95ci_high": _bootstrap_ci(future)[1],
                "average_time_to_cross_z_exit": float(np.mean(exit_times))
                if len(exit_times)
                else float("nan"),
                "fraction_that_widens_further_before_reverting": float(
                    group.drop_duplicates("episode_id")[
                        "widens_further_before_reverting"
                    ].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def build_spread_episode_summary(
    event_table: pd.DataFrame,
    *,
    horizons: tuple[int, ...],
) -> pd.DataFrame:
    """Build an episode-level summary table by event type and horizon."""
    if event_table.empty:
        return pd.DataFrame(
            columns=[
                "event_type",
                "horizon",
                "n_episodes",
                "average_episode_length",
                "max_adverse_spread_move_before_reversion",
                "average_time_to_z_exit",
                "fraction_reverted_by_horizon",
                "fraction_widened_further_before_reverting",
            ]
        )

    unique_episodes = event_table.drop_duplicates("episode_id").loc[
        :,
        [
            "episode_id",
            "event_type",
            "episode_length",
            "max_adverse_spread_move_before_reversion",
            "widens_further_before_reverting",
        ],
    ]
    rows: list[dict[str, object]] = []
    for event_type in sorted(event_table["event_type"].unique()):
        event_episodes = unique_episodes[unique_episodes["event_type"] == event_type]
        for horizon in horizons:
            horizon_rows = event_table[
                (event_table["event_type"] == event_type)
                & (event_table["horizon"] == horizon)
            ]
            rows.append(
                {
                    "event_type": event_type,
                    "horizon": int(horizon),
                    "n_episodes": int(event_episodes["episode_id"].nunique()),
                    "average_episode_length": float(
                        event_episodes["episode_length"].dropna().mean()
                    )
                    if not event_episodes["episode_length"].dropna().empty
                    else float("nan"),
                    "max_adverse_spread_move_before_reversion": float(
                        event_episodes["max_adverse_spread_move_before_reversion"].max()
                    )
                    if not event_episodes.empty
                    else float("nan"),
                    "average_time_to_z_exit": float(
                        event_episodes["episode_length"].dropna().mean()
                    )
                    if not event_episodes["episode_length"].dropna().empty
                    else float("nan"),
                    "fraction_reverted_by_horizon": float(
                        horizon_rows["fraction_reverted_by_horizon"].mean()
                    )
                    if not horizon_rows.empty
                    else float("nan"),
                    "fraction_widened_further_before_reverting": float(
                        event_episodes["widens_further_before_reverting"].mean()
                    )
                    if not event_episodes.empty
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def build_spread_study_report(
    *,
    summary: pd.DataFrame,
    episodes: pd.DataFrame,
    spread_frame: pd.DataFrame,
    metadata: dict[str, object],
    beta_mode: str,
    beta_window: int,
    min_beta_obs: int,
    z_window: int,
    z_entry: float,
    z_exit: float,
    horizons: tuple[int, ...],
    non_overlap: bool,
) -> str:
    """Build the markdown spread-study report."""
    provenance = (
        metadata.get("provenance")
        or metadata.get("data_provenance")
        or metadata.get("source")
        or "unknown"
    )
    warnings = (
        metadata.get("warnings") if isinstance(metadata.get("warnings"), list) else []
    )
    latest = spread_frame.iloc[-1]
    high_answer = _event_answer(summary, "high_spread")
    low_answer = _event_answer(summary, "low_spread")
    strongest = _strongest_horizon(summary)
    statistically_meaningful = _statistical_meaningfulness(summary)
    sample_adequacy = _sample_adequacy(summary)
    long_only = (
        "The evidence, if any, is about hedge-adjusted relative moves in a theoretical long/short pair. "
        "It does not by itself support a long-only directional preference."
    )
    independent_episodes = (
        int(episodes["n_episodes"].max()) if not episodes.empty else 0
    )
    survives = _survival_statement(
        summary, beta_mode=beta_mode, non_overlap=non_overlap
    )
    strongest_20_60 = _compare_20_60(summary)
    construction = (
        "descriptive only"
        if beta_mode == "static_full_sample"
        else "forward-valid construction"
    )

    lines = [
        "# Spread Study Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report evaluates whether large spread deviations tend to mean-revert. It is descriptive and does not provide a trading recommendation.",
        "",
        "## Study definition",
        "- Prices are converted to log prices.",
        f"- Beta mode: `{beta_mode}`.",
        f"- Beta window: `{beta_window}`."
        if beta_mode == "rolling"
        else f"- Minimum beta observations: `{min_beta_obs}`.",
        f"- Z-score window: `{z_window}` trading days.",
        f"- Entry threshold: `|z| >= {z_entry}`.",
        f"- Exit threshold: `|z| <= {z_exit}`.",
        f"- Horizons: {', '.join(str(h) for h in horizons)} trading days.",
        f"- Non-overlap: {'on' if non_overlap else 'off'}.",
        f"- This configuration is: {construction}.",
        "- Spread is defined as `log(VHM) - beta * log(VIC)`.",
        "- In rolling and expanding modes, beta_t is estimated using only data available before t.",
        "- Z-score uses only past spread observations up to t-1.",
        "",
        "## Data summary",
        f"- Source/provenance: {metadata.get('source', 'unknown')} / {provenance}",
        f"- First date: {pd.to_datetime(spread_frame['date']).min():%Y-%m-%d}",
        f"- Last date: {pd.to_datetime(spread_frame['date']).max():%Y-%m-%d}",
        f"- Row count: {len(spread_frame)}",
        f"- Latest spread z-score: {_format_optional_float(latest['spread_zscore'])}",
        f"- Close used as adj_close: {'yes' if _close_used_as_adj_close(warnings) else 'no'}",
        f"- Number of independent episodes: {independent_episodes}",
    ]
    if warnings:
        lines.append("- Data-quality warnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")

    lines.extend(
        [
            "",
            "## Answers",
            f"- Does high spread mean-revert: {high_answer}",
            f"- Does low spread mean-revert: {low_answer}",
            f"- Which horizon is strongest: {strongest}",
            f"- Are effects statistically meaningful: {statistically_meaningful}",
            f"- Are sample sizes adequate: {sample_adequacy}",
            f"- Does this support long-only preference or only theoretical long/short: {long_only}",
            f"- Does mean reversion survive without look-ahead: {survives}",
            f"- Are effects strongest at 20d or 60d: {strongest_20_60}",
            "",
            "## Caveats",
            "- Static full-sample beta is descriptive rather than a strict forward-looking construction."
            if beta_mode == "static_full_sample"
            else "- Rolling or expanding beta avoids look-ahead, but the hedge ratio is still a simple linear estimate.",
            "- Non-overlap reduces clustered-event inflation when enabled, but event studies remain descriptive.",
            "- No trading recommendations are made here.",
        ]
    )
    lines.append("")
    return "\n".join(lines)


def _estimate_beta_series(
    *,
    log_vhm: pd.Series,
    log_vic: pd.Series,
    beta_mode: str,
    beta_window: int,
    min_beta_obs: int,
) -> pd.Series:
    """Estimate the hedge-ratio beta series according to the requested mode."""
    if beta_mode == "static_full_sample":
        beta = _ols_beta(
            log_vhm.to_numpy(dtype="float64"), log_vic.to_numpy(dtype="float64")
        )
        return pd.Series(beta, index=log_vhm.index, dtype="float64")

    betas: list[float] = []
    for index in range(len(log_vhm)):
        if beta_mode == "rolling":
            end = index
            start = max(0, end - beta_window)
        else:
            start = 0
            end = index
        x = log_vic.iloc[start:end].to_numpy(dtype="float64")
        y = log_vhm.iloc[start:end].to_numpy(dtype="float64")
        required = beta_window if beta_mode == "rolling" else min_beta_obs
        if len(x) < required:
            betas.append(float("nan"))
            continue
        betas.append(_ols_beta(y, x))
    return pd.Series(betas, index=log_vhm.index, dtype="float64")


def _ols_beta(y: np.ndarray, x: np.ndarray) -> float:
    """Estimate beta from a simple OLS regression with intercept."""
    design = np.column_stack([np.ones(len(x)), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return float(coefficients[1])


def _select_event_indices(
    *,
    spread_frame: pd.DataFrame,
    horizons: tuple[int, ...],
    z_entry: float,
    non_overlap: bool,
) -> dict[str, list[int]]:
    """Select event indices by type, optionally enforcing non-overlap."""
    max_horizon = max(horizons)
    selected: dict[str, list[int]] = {"high_spread": [], "low_spread": []}
    last_selected = {"high_spread": -(10**9), "low_spread": -(10**9)}

    for index, row in spread_frame.iterrows():
        z_value = row["spread_zscore"]
        beta_value = row["beta"]
        if pd.isna(z_value) or pd.isna(beta_value):
            continue
        if float(z_value) >= z_entry:
            event_type = "high_spread"
        elif float(z_value) <= -z_entry:
            event_type = "low_spread"
        else:
            continue
        if non_overlap and index - last_selected[event_type] <= max_horizon:
            continue
        selected[event_type].append(index)
        last_selected[event_type] = index
    return selected


def _event_path_diagnostics(
    *,
    spread_frame: pd.DataFrame,
    start_index: int,
    event_type: str,
    z_exit: float,
) -> tuple[float | None, bool, float]:
    """Measure exit time, widening, and max adverse move before reversion."""
    event_z = float(spread_frame.loc[start_index, "spread_zscore"])
    event_spread = float(spread_frame.loc[start_index, "spread"])
    widens_further = False
    max_adverse_move = 0.0
    for offset in range(1, len(spread_frame) - start_index):
        future_z = spread_frame.loc[start_index + offset, "spread_zscore"]
        future_spread = float(spread_frame.loc[start_index + offset, "spread"])
        if pd.isna(future_z):
            continue
        future_z = float(future_z)
        spread_move = future_spread - event_spread
        if event_type == "high_spread":
            if future_z > event_z:
                widens_further = True
                max_adverse_move = max(max_adverse_move, spread_move)
            if future_z <= z_exit:
                return float(offset), widens_further, max_adverse_move
        else:
            if future_z < event_z:
                widens_further = True
                max_adverse_move = max(max_adverse_move, -spread_move)
            if future_z >= -z_exit:
                return float(offset), widens_further, max_adverse_move
    return None, widens_further, max_adverse_move


def _event_answer(summary: pd.DataFrame, event_type: str) -> str:
    """Summarize whether one event type appears to mean-revert."""
    subset = summary[summary["event_type"] == event_type]
    if subset.empty:
        return "no qualifying events were found."
    sign_ok = (
        subset["mean_future_spread_change"] < 0.0
        if event_type == "high_spread"
        else subset["mean_future_spread_change"] > 0.0
    )
    consistent = subset[sign_ok]
    if consistent.empty:
        return "the observed forward changes are not directionally consistent with reversion."
    strongest = consistent.sort_values(["p_value", "horizon"]).iloc[0]
    return (
        f"the strongest reversion appears at horizon {int(strongest['horizon'])} with "
        f"mean future spread change {strongest['mean_future_spread_change']:.4f}, "
        f"hit rate {strongest['hit_rate_reversion']:.3f}, and p-value {_format_optional_float(strongest['p_value'])}."
    )


def _strongest_horizon(summary: pd.DataFrame) -> str:
    """Describe the strongest event/horizon combination."""
    if summary.empty:
        return "not available"
    scored = summary.copy()
    scored["abs_mean_future_spread_change"] = scored["mean_future_spread_change"].abs()
    strongest = scored.sort_values(
        ["hit_rate_reversion", "abs_mean_future_spread_change"],
        ascending=[False, False],
    ).iloc[0]
    return (
        f"{strongest['event_type']} at horizon {int(strongest['horizon'])} with "
        f"hit rate {strongest['hit_rate_reversion']:.3f} and mean spread change "
        f"{strongest['mean_future_spread_change']:.4f}."
    )


def _statistical_meaningfulness(summary: pd.DataFrame) -> str:
    """Assess whether the summary contains conventionally significant results."""
    if summary.empty:
        return "not available."
    sign_consistent = summary[
        (
            (summary["event_type"] == "high_spread")
            & (summary["mean_future_spread_change"] < 0.0)
        )
        | (
            (summary["event_type"] == "low_spread")
            & (summary["mean_future_spread_change"] > 0.0)
        )
    ]
    significant = sign_consistent[
        (sign_consistent["p_value"] < 0.05)
        & (sign_consistent["n_events"] >= MIN_EVENT_COUNT_WARNING)
    ]
    if significant.empty:
        return "mostly weak; no horizon clears a 5% p-value threshold."
    supported_tails = set(significant["event_type"].tolist())
    if supported_tails != {"high_spread", "low_spread"}:
        best = significant.sort_values("p_value").iloc[0]
        return (
            f"mixed and not robust; only {best['event_type']} shows sign-consistent "
            f"evidence at horizon {int(best['horizon'])} with p-value {best['p_value']:.4f}."
        )
    best = significant.sort_values("p_value").iloc[0]
    return (
        f"some evidence exists; both high-spread and low-spread tails show sign-consistent "
        f"results, with the lowest p-value {best['p_value']:.4f} for "
        f"{best['event_type']} at horizon {int(best['horizon'])}."
    )


def _sample_adequacy(summary: pd.DataFrame) -> str:
    """Assess event counts against a simple adequacy threshold."""
    if summary.empty:
        return "no events."
    low = summary[summary["n_events"] < MIN_EVENT_COUNT_WARNING]
    if low.empty:
        return "yes; all reported cells have at least 20 events."
    return f"mixed; {len(low)} event/horizon cells have fewer than {MIN_EVENT_COUNT_WARNING} events."


def _survival_statement(
    summary: pd.DataFrame,
    *,
    beta_mode: str,
    non_overlap: bool,
) -> str:
    """State whether mean reversion survives in the hardened setup."""
    if beta_mode == "static_full_sample":
        return (
            "not assessed under static full-sample beta; this mode is descriptive only."
        )
    significant = summary[
        (summary["p_value"] < 0.05)
        & (
            (
                (summary["event_type"] == "high_spread")
                & (summary["mean_future_spread_change"] < 0)
            )
            | (
                (summary["event_type"] == "low_spread")
                & (summary["mean_future_spread_change"] > 0)
            )
        )
    ]
    if significant.empty:
        return (
            "no; the effect does not survive clearly under forward-valid construction."
        )
    suffix = " with non-overlap applied." if non_overlap else "."
    return (
        "yes; some sign-consistent reversion remains under forward-valid construction"
        + suffix
    )


def _compare_20_60(summary: pd.DataFrame) -> str:
    """Compare 20-day and 60-day horizons when available."""
    subset = summary[summary["horizon"].isin([20, 60])].copy()
    if subset.empty:
        return "not available."
    subset["score"] = (
        subset["hit_rate_reversion"] + subset["mean_future_spread_change"].abs()
    )
    best = subset.sort_values("score", ascending=False).iloc[0]
    return f"{int(best['horizon'])}d is stronger in this run, especially for {best['event_type']}."


def _close_used_as_adj_close(warnings: list[object]) -> bool:
    """Check whether metadata indicates close was used as adjusted close."""
    return any(
        "close was used as adj_close" in str(warning).lower() for warning in warnings
    )


def _bootstrap_ci(values: np.ndarray, n_boot: int = 1000) -> tuple[float, float]:
    """Bootstrap a 95% confidence interval for the mean."""
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(12345)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = samples.mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _t_stat(values: np.ndarray) -> float:
    """Return a one-sample t-statistic against zero."""
    if len(values) < 2:
        return float("nan")
    result = stats.ttest_1samp(values, popmean=0.0, nan_policy="omit")
    return float(result.statistic)


def _p_value(values: np.ndarray) -> float:
    """Return a one-sample p-value against zero."""
    if len(values) < 2:
        return float("nan")
    result = stats.ttest_1samp(values, popmean=0.0, nan_policy="omit")
    return float(result.pvalue)


def _load_metadata(*, root: Path) -> dict[str, object]:
    """Load processed metadata if available."""
    metadata_path = root / "data" / "processed" / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text())
    except json.JSONDecodeError:
        return {}


def _plot_spread_zscore(
    *,
    spread_frame: pd.DataFrame,
    z_entry: float,
    z_exit: float,
    output_path: Path,
    root: Path,
) -> None:
    """Plot the spread z-score with event thresholds."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 4))
    axis.plot(
        pd.to_datetime(spread_frame["date"]),
        spread_frame["spread_zscore"].to_numpy(dtype="float64"),
        color="#1d3557",
        label="Spread z-score",
    )
    axis.axhline(z_entry, color="#d62828", linestyle="--", label="+z entry")
    axis.axhline(-z_entry, color="#d62828", linestyle="--", label="-z entry")
    axis.axhline(z_exit, color="#2a9d8f", linestyle=":", label="+z exit")
    axis.axhline(-z_exit, color="#2a9d8f", linestyle=":", label="-z exit")
    axis.set_title("Spread Z-Score")
    axis.set_ylabel("z-score")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_forward_reversion(
    *,
    summary: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot mean future spread changes by horizon and event type."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(10, 4))
    for event_type, group in summary.groupby("event_type", sort=True):
        ordered = group.sort_values("horizon")
        axis.plot(
            ordered["horizon"].to_numpy(dtype="int64"),
            ordered["mean_future_spread_change"].to_numpy(dtype="float64"),
            marker="o",
            label=event_type,
        )
    axis.axhline(0.0, color="#555555", linewidth=1.0)
    axis.set_title("Forward Spread Reversion by Horizon")
    axis.set_xlabel("Horizon")
    axis.set_ylabel("Mean future spread change")
    handles, labels = axis.get_legend_handles_labels()
    if labels:
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _configure_matplotlib(*, root: Path) -> None:
    """Configure a headless Matplotlib backend with repo-local cache."""
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")


def _format_optional_float(value: object) -> str:
    """Format floats while leaving missing values as n/a."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(number):
        return "n/a"
    return f"{number:.4f}"


def _validate_beta_mode(beta_mode: str) -> str:
    """Validate beta-mode selection."""
    normalized = beta_mode.lower()
    allowed = {"static_full_sample", "rolling", "expanding"}
    if normalized not in allowed:
        raise ValueError(f"beta_mode must be one of: {', '.join(sorted(allowed))}.")
    return normalized


def _validate_horizons(horizons: tuple[int, ...]) -> tuple[int, ...]:
    """Validate forward horizons."""
    if not horizons:
        raise ValueError("At least one horizon must be provided.")
    if any(horizon <= 0 for horizon in horizons):
        raise ValueError("All horizons must be positive integers.")
    return tuple(int(horizon) for horizon in horizons)


def _validate_windows(*, beta_window: int, min_beta_obs: int, z_window: int) -> None:
    """Validate rolling window settings."""
    if beta_window < 20:
        raise ValueError("beta_window must be at least 20.")
    if min_beta_obs < 20:
        raise ValueError("min_beta_obs must be at least 20.")
    if z_window < 5:
        raise ValueError("z_window must be at least 5.")


__all__ = [
    "SpreadStudyResult",
    "build_spread_episode_summary",
    "build_spread_event_table",
    "build_spread_frame",
    "build_spread_study_report",
    "run_spread_study_pipeline",
    "summarize_spread_events",
]
