"""Validation helpers and diagnostics pipelines for pair analysis."""

from __future__ import annotations

import json
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import InfeasibleTestError
from statsmodels.tsa.stattools import coint, grangercausalitytests

from cafefin._pair import (
    build_log_price_frame as _build_log_price_frame,
)
from cafefin._pair import (
    log_col,
    return_col,
    validate_pair,
)
from cafefin.features import (
    build_returns_frame,
    load_adj_close_prices,
    run_feature_pipeline,
)

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")


class DataValidationError(ValueError):
    """Raised when fetched price data fails a hard validation check."""


GRANGER_LAGS: tuple[int, int, int, int, int] = (1, 2, 3, 5, 10)
LAGGED_CORRELATION_RANGE: range = range(-10, 11)
ROLLING_LAG_WINDOWS: tuple[int, int] = (252, 504)
ROLLING_CORRELATION_WINDOWS: tuple[int, int, int, int] = (20, 60, 120, 252)
SPREAD_ZSCORE_WINDOW = 60


@dataclass(frozen=True)
class DiagnosticsResult:
    """Summary of persisted diagnostics outputs."""

    lagged_correlation_path: Path
    rolling_lagged_correlation_path: Path
    granger_tests_path: Path
    cointegration_path: Path
    spread_diagnostics_path: Path
    rolling_correlation_summary_path: Path
    lagged_correlation_figure_path: Path
    rolling_best_lag_figure_path: Path
    spread_zscore_figure_path: Path
    rolling_correlation_figure_path: Path
    report_path: Path


def validate_normalized_prices(
    prices: pd.DataFrame,
    *,
    tickers: Sequence[str] = DEFAULT_TICKERS,
) -> list[str]:
    """Validate normalized daily prices and return non-fatal warnings."""
    required_columns = {"date", "ticker", "adj_close"}
    missing_columns = required_columns.difference(prices.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise DataValidationError(f"Missing required columns: {missing}")

    duplicates = prices.duplicated(subset=["date", "ticker"], keep=False)
    if duplicates.any():
        raise DataValidationError(
            "Duplicate date/ticker rows found in normalized data."
        )

    if not prices["date"].is_monotonic_increasing:
        raise DataValidationError("Dates must be sorted ascending in normalized data.")

    overlap = _overlap_dates(prices, tickers)
    if not overlap:
        raise DataValidationError(
            "No overlapping dates found between required tickers."
        )

    warnings_out: list[str] = []
    missing_adj_close = prices.loc[prices["adj_close"].isna(), ["ticker", "date"]]
    for ticker, group in missing_adj_close.groupby("ticker", sort=True):
        dates = ", ".join(group["date"].dt.strftime("%Y-%m-%d").tolist())
        warnings_out.append(f"Missing adjusted close values for {ticker} on {dates}.")
    return warnings_out


def build_lagged_correlation_table(
    returns: pd.DataFrame,
    *,
    max_lag: int = 10,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Compute corr(r_t1(t), r_t2(t+k)) for lags from -max_lag to max_lag."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    series = returns.loc[:, [rc1, rc2]].copy()
    rows: list[dict[str, float | int]] = []

    for lag in range(-max_lag, max_lag + 1):
        shifted = series[rc2].shift(-lag)
        valid = pd.DataFrame({rc1: series[rc1], "shifted": shifted}).dropna()
        correlation = (
            valid[rc1].corr(valid["shifted"]) if not valid.empty else float("nan")
        )
        rows.append({"lag": lag, "correlation": correlation, "n_obs": len(valid)})

    return pd.DataFrame(rows)


def build_rolling_lagged_correlation_table(
    returns: pd.DataFrame,
    *,
    max_lag: int = 10,
    windows: Sequence[int] = ROLLING_LAG_WINDOWS,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Compute rolling best lag by absolute correlation for each supported window."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    cleaned = returns.loc[:, ["date", rc1, rc2]].dropna().reset_index(drop=True)
    rows: list[dict[str, float | int | pd.Timestamp]] = []

    for window in windows:
        if len(cleaned) < window:
            continue
        for end_index in range(window - 1, len(cleaned)):
            window_frame = cleaned.iloc[
                end_index - window + 1 : end_index + 1
            ].reset_index(drop=True)
            lagged = build_lagged_correlation_table(
                window_frame, max_lag=max_lag, tickers=tickers
            )
            strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
            rows.append(
                {
                    "date": window_frame["date"].iloc[-1],
                    "window": window,
                    "best_lag": int(strongest["lag"]),
                    "best_correlation": float(strongest["correlation"]),
                    "n_obs": int(strongest["n_obs"]),
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["date", "window", "best_lag", "best_correlation", "n_obs"]
        )
    return pd.DataFrame(rows)


def build_granger_tests_table(
    returns: pd.DataFrame,
    *,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Run bidirectional Granger causality tests on daily log returns."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    cleaned = returns.loc[:, [rc1, rc2]].dropna().reset_index(drop=True)
    directions = (
        (f"{t1} -> {t2}", [rc2, rc1]),
        (f"{t2} -> {t1}", [rc1, rc2]),
    )
    rows: list[dict[str, float | int | str]] = []

    for direction, columns in directions:
        for lag in GRANGER_LAGS:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    result = grangercausalitytests(
                        cleaned[columns], maxlag=lag, verbose=False
                    )
                test_statistic, p_value, _, _ = result[lag][0]["ssr_ftest"]
                status = "ok"
            except InfeasibleTestError as error:
                test_statistic = float("nan")
                p_value = float("nan")
                status = error.__class__.__name__
            rows.append(
                {
                    "direction": direction,
                    "lag": lag,
                    "test": "ssr_ftest",
                    "test_statistic": test_statistic,
                    "p_value": p_value,
                    "n_obs": len(cleaned),
                    "status": status,
                }
            )

    return pd.DataFrame(rows)


def build_cointegration_table(
    log_prices: pd.DataFrame,
    *,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Run an Engle-Granger test and estimate a static hedge ratio by OLS."""
    t1, t2 = tickers
    lc1, lc2 = log_col(t1), log_col(t2)
    logs = log_prices.loc[:, [lc1, lc2]].dropna().reset_index(drop=True)
    design = np.column_stack([np.ones(len(logs)), logs[lc2].to_numpy()])
    coefficients, _, _, _ = np.linalg.lstsq(design, logs[lc1].to_numpy(), rcond=None)
    intercept = float(coefficients[0])
    beta = float(coefficients[1])
    test_statistic, p_value, critical_values = coint(logs[lc1], logs[lc2])
    return pd.DataFrame(
        [
            {
                "test": "Engle-Granger",
                "test_statistic": test_statistic,
                "p_value": p_value,
                "critical_value_1pct": critical_values[0],
                "critical_value_5pct": critical_values[1],
                "critical_value_10pct": critical_values[2],
                "beta": beta,
                "intercept": intercept,
                "n_obs": len(logs),
            }
        ]
    )


def build_spread_diagnostics_table(
    log_prices: pd.DataFrame,
    *,
    beta: float,
    zscore_window: int = SPREAD_ZSCORE_WINDOW,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Compute the static-beta spread and its rolling z-score diagnostics."""
    t1, t2 = tickers
    spread = log_prices[log_col(t1)] - beta * log_prices[log_col(t2)]
    rolling_mean = spread.rolling(zscore_window).mean()
    rolling_std = spread.rolling(zscore_window).std()
    return pd.DataFrame(
        {
            "date": log_prices["date"],
            "beta": beta,
            "spread": spread,
            f"spread_mean_{zscore_window}": rolling_mean,
            f"spread_std_{zscore_window}": rolling_std,
            f"spread_zscore_{zscore_window}": (spread - rolling_mean) / rolling_std,
        }
    )


def build_rolling_correlation_frame(
    returns: pd.DataFrame,
    *,
    windows: Sequence[int] = ROLLING_CORRELATION_WINDOWS,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Compute rolling return correlations for requested windows."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    frame = pd.DataFrame({"date": returns["date"]})
    for window in windows:
        frame[f"corr_{window}"] = returns[rc1].rolling(window).corr(returns[rc2])
    return frame


def summarize_rolling_correlation(correlation_frame: pd.DataFrame) -> pd.DataFrame:
    """Summarize rolling correlation series for reporting."""
    rows: list[dict[str, float | int]] = []
    for window in ROLLING_CORRELATION_WINDOWS:
        column = f"corr_{window}"
        if column not in correlation_frame.columns:
            continue
        series = correlation_frame[column].dropna()
        if series.empty:
            continue
        rows.append(
            {
                "window": window,
                "count": int(series.count()),
                "latest": float(series.iloc[-1]),
                "mean": float(series.mean()),
                "min": float(series.min()),
                "max": float(series.max()),
            }
        )
    return pd.DataFrame(rows)


def run_diagnostics_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> DiagnosticsResult:
    """Generate diagnostics tables, figures, and a cautious markdown report."""
    tickers = validate_pair(tickers)
    root_path = Path(root)
    run_feature_pipeline(root=root_path, tickers=tickers)
    prices = load_adj_close_prices(root=root_path, tickers=tickers)
    log_prices = _build_log_price_frame(prices, tickers)
    returns = build_returns_frame(prices, tickers)
    metadata = _load_processed_metadata(root=root_path)

    lagged = build_lagged_correlation_table(returns, tickers=tickers)
    rolling_lagged = build_rolling_lagged_correlation_table(returns, tickers=tickers)
    granger = build_granger_tests_table(returns, tickers=tickers)
    cointegration = build_cointegration_table(log_prices, tickers=tickers)
    beta = float(cointegration.loc[0, "beta"])
    spread_diagnostics = build_spread_diagnostics_table(
        log_prices, beta=beta, tickers=tickers
    )
    rolling_correlation_frame = build_rolling_correlation_frame(
        returns, tickers=tickers
    )
    rolling_correlation_summary = summarize_rolling_correlation(
        rolling_correlation_frame
    )
    data_summary = build_data_summary(prices, returns, metadata, tickers=tickers)
    spread_summary = summarize_spread_diagnostics(spread_diagnostics)
    interpretation = build_lead_lag_interpretation(
        lagged, rolling_lagged, tickers=tickers
    )

    tables_dir = root_path / "outputs" / "tables"
    figures_dir = root_path / "outputs" / "figures"
    reports_dir = root_path / "outputs" / "reports"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    lagged_path = tables_dir / "lagged_correlation.csv"
    rolling_lagged_path = tables_dir / "rolling_lagged_correlation.csv"
    granger_path = tables_dir / "granger_tests.csv"
    cointegration_path = tables_dir / "cointegration.csv"
    spread_path = tables_dir / "spread_diagnostics.csv"
    rolling_corr_summary_path = tables_dir / "rolling_correlation_summary.csv"
    lagged.to_csv(lagged_path, index=False)
    rolling_lagged.to_csv(rolling_lagged_path, index=False)
    granger.to_csv(granger_path, index=False)
    cointegration.to_csv(cointegration_path, index=False)
    spread_diagnostics.to_csv(spread_path, index=False)
    rolling_correlation_summary.to_csv(rolling_corr_summary_path, index=False)

    lagged_figure_path = figures_dir / "lagged_correlation.png"
    rolling_best_lag_figure_path = figures_dir / "rolling_best_lag.png"
    spread_figure_path = figures_dir / "spread_zscore.png"
    rolling_correlation_figure_path = figures_dir / "rolling_correlation.png"
    _plot_lagged_correlation(
        lagged, lagged_figure_path, root=root_path, tickers=tickers
    )
    _plot_rolling_best_lag(rolling_lagged, rolling_best_lag_figure_path, root=root_path)
    _plot_spread_zscore(spread_diagnostics, spread_figure_path, root=root_path)
    _plot_rolling_correlation(
        rolling_correlation_frame, rolling_correlation_figure_path, root=root_path
    )

    report_path = reports_dir / "diagnostics.md"
    report_path.write_text(
        build_diagnostics_report(
            data_summary=data_summary,
            lagged=lagged,
            rolling_lagged=rolling_lagged,
            granger=granger,
            cointegration=cointegration,
            spread_summary=spread_summary,
            rolling_correlation_summary=rolling_correlation_summary,
            interpretation=interpretation,
            tickers=tickers,
        )
    )

    return DiagnosticsResult(
        lagged_correlation_path=lagged_path,
        rolling_lagged_correlation_path=rolling_lagged_path,
        granger_tests_path=granger_path,
        cointegration_path=cointegration_path,
        spread_diagnostics_path=spread_path,
        rolling_correlation_summary_path=rolling_corr_summary_path,
        lagged_correlation_figure_path=lagged_figure_path,
        rolling_best_lag_figure_path=rolling_best_lag_figure_path,
        spread_zscore_figure_path=spread_figure_path,
        rolling_correlation_figure_path=rolling_correlation_figure_path,
        report_path=report_path,
    )


def build_data_summary(
    prices: pd.DataFrame,
    returns: pd.DataFrame,
    metadata: dict[str, object],
    *,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> dict[str, object]:
    """Summarize the processed input dataset for diagnostics reporting."""
    t1, t2 = tickers
    latest_row = prices.iloc[-1]
    warnings_list = (
        metadata.get("warnings") if isinstance(metadata.get("warnings"), list) else []
    )
    return {
        "source": str(metadata.get("source", "unknown")),
        "provenance": str(
            metadata.get("provenance")
            or metadata.get("data_provenance")
            or metadata.get("source")
            or "unknown"
        ),
        "first_date": pd.to_datetime(prices["date"]).min(),
        "last_date": pd.to_datetime(prices["date"]).max(),
        "row_count": len(prices),
        "missing_values": {
            t1: int(prices[t1].isna().sum()),
            t2: int(prices[t2].isna().sum()),
            return_col(t1): int(returns[return_col(t1)].isna().sum()),
            return_col(t2): int(returns[return_col(t2)].isna().sum()),
        },
        "latest_prices": {
            t1: float(latest_row[t1]),
            t2: float(latest_row[t2]),
        },
        "tickers": tickers,
        "close_used_as_adj_close": any(
            "close was used as adj_close" in str(warning).lower()
            for warning in warnings_list
        ),
        "warnings": [str(warning) for warning in warnings_list],
    }


def summarize_spread_diagnostics(
    spread_diagnostics: pd.DataFrame,
) -> dict[str, float | int | str]:
    """Summarize the current spread state from spread diagnostics."""
    zscore_column = f"spread_zscore_{SPREAD_ZSCORE_WINDOW}"
    series = spread_diagnostics[zscore_column].dropna()
    latest = float(series.iloc[-1]) if not series.empty else float("nan")
    if not np.isfinite(latest):
        status = "Current spread state is unavailable."
    elif abs(latest) >= 2:
        status = "Spread appears unusually wide currently."
    elif abs(latest) >= 1:
        status = "Spread is somewhat elevated but not extreme."
    else:
        status = "Spread is within a typical recent range."
    return {
        "latest_zscore": latest,
        "count": int(series.count()),
        "mean": float(series.mean()) if not series.empty else float("nan"),
        "std": float(series.std()) if not series.empty else float("nan"),
        "status": status,
    }


def build_lead_lag_interpretation(
    lagged: pd.DataFrame,
    rolling_lagged: pd.DataFrame,
    *,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> str:
    """Build a cautious textual interpretation of the lead-lag diagnostics."""
    t1, t2 = tickers
    strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
    lag = int(strongest["lag"])
    correlation = float(strongest["correlation"])

    if lag == 0:
        return (
            "no stable lead-lag direction detected; the strongest full-sample "
            f"correlation is contemporaneous at k=0 with corr={correlation:.4f}."
        )

    direction = (
        f"{t1} leading {t2} by {abs(lag)} trading day"
        if lag > 0
        else f"{t2} leading {t1} by {abs(lag)} trading day"
    )
    direction += "s" if abs(lag) != 1 else ""

    if rolling_lagged.empty:
        stability = "rolling diagnostics were unavailable"
    else:
        nonzero = rolling_lagged.loc[rolling_lagged["best_lag"] != 0].copy()
        if nonzero.empty:
            stability = "rolling diagnostics show no persistent off-zero lag"
        else:
            same_sign = (np.sign(nonzero["best_lag"]) == np.sign(lag)).mean()
            if same_sign >= 0.7:
                stability = "rolling diagnostics show moderate stability"
            elif same_sign >= 0.55:
                stability = "rolling diagnostics show weak stability"
            else:
                stability = "rolling diagnostics do not show stable direction"

    if rolling_lagged.empty or lag == 0:
        return (
            "no stable lead-lag direction detected."
            if lag == 0
            else (
                f"strongest full-sample lag is k={lag}, consistent with {direction}, "
                f"but {stability}."
            )
        )

    if "do not show stable direction" in stability or "weak stability" in stability:
        return (
            f"strongest full-sample lag is k={lag}, consistent with {direction}, "
            f"but {stability}."
        )

    return (
        f"strongest full-sample lag is k={lag}, consistent with {direction}, "
        f"and {stability}."
    )


def build_diagnostics_report(
    *,
    data_summary: dict[str, object],
    lagged: pd.DataFrame,
    rolling_lagged: pd.DataFrame,
    granger: pd.DataFrame,
    cointegration: pd.DataFrame,
    spread_summary: dict[str, float | int | str],
    rolling_correlation_summary: pd.DataFrame,
    interpretation: str,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> str:
    """Build a conservative markdown diagnostics report."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
    best_granger = (
        granger.dropna(subset=["p_value"])
        .sort_values(["direction", "p_value", "lag"])
        .groupby("direction", as_index=False)
        .first()
    )
    cointegration_row = cointegration.iloc[0]
    warning_lines = data_summary["warnings"] or ["None"]
    latest_prices = data_summary["latest_prices"]
    missing_values = data_summary["missing_values"]

    lines = [
        "# Diagnostics Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report summarizes patterns that may be evidence consistent with lead-lag. It does not establish structural causation.",
        "",
        "## Data summary",
        f"- Source/provenance: {data_summary['source']} / {data_summary['provenance']}",
        f"- First date: {pd.Timestamp(data_summary['first_date']):%Y-%m-%d}",
        f"- Last date: {pd.Timestamp(data_summary['last_date']):%Y-%m-%d}",
        f"- Row count: {int(data_summary['row_count'])}",
        (
            "- Missing values: "
            f"{t1}={missing_values[t1]}, {t2}={missing_values[t2]}, "
            f"{rc1}={missing_values[rc1]}, {rc2}={missing_values[rc2]}"
        ),
        (
            "- Latest prices: "
            f"{t1}={latest_prices[t1]:.4f}, {t2}={latest_prices[t2]:.4f}"
        ),
        (
            "- Close used as adj_close: yes"
            if data_summary["close_used_as_adj_close"]
            else "- Close used as adj_close: no"
        ),
        "- Data-quality warnings:",
    ]
    for warning in warning_lines:
        lines.append(f"  - {warning}")

    lines.extend(
        [
            "",
            "## Lagged cross-correlation",
            (
                f"- Strongest lag by absolute correlation: k={int(strongest['lag'])} "
                f"with corr={strongest['correlation']:.4f} over {int(strongest['n_obs'])} observations."
            ),
            f"- Positive k means {t1} today is compared with {t2} in the future.",
        ]
    )
    if not rolling_lagged.empty:
        latest_rolling = (
            rolling_lagged.sort_values(["window", "date"])
            .groupby("window", as_index=False)
            .last()
        )
        lines.append("- Rolling best-lag summary:")
        for _, row in latest_rolling.iterrows():
            lines.append(
                f"  - Window {int(row['window'])}: latest best lag k={int(row['best_lag'])}, corr={row['best_correlation']:.4f}."
            )

    lines.extend(
        [
            "",
            "## Granger causality",
            "- These tests report predictive content only. They do not establish economic causation.",
        ]
    )
    for _, row in best_granger.iterrows():
        lines.append(
            f"- {row['direction']}: lowest p-value {row['p_value']:.4g} at lag {int(row['lag'])}."
        )

    lines.extend(
        [
            "",
            "## Cointegration and spread",
            f"- Engle-Granger p-value: {cointegration_row['p_value']:.4g}.",
            f"- Static hedge ratio beta: {cointegration_row['beta']:.4f}.",
            f"- Current spread z-score: {spread_summary['latest_zscore']:.4f}.",
            f"- Spread status: {spread_summary['status']}",
            "",
            "## Rolling correlation",
        ]
    )
    for _, row in rolling_correlation_summary.iterrows():
        lines.append(
            f"- Window {int(row['window'])}: latest {row['latest']:.4f}, mean {row['mean']:.4f}, range [{row['min']:.4f}, {row['max']:.4f}]."
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            f"- Strongest lag by absolute correlation: k={int(strongest['lag'])}.",
            f"- Lag stability: {_describe_lag_stability(rolling_lagged)}",
            f"- Lead-lag interpretation: {interpretation}",
            f"- Spread appears unusually wide currently: {'yes' if abs(float(spread_summary['latest_zscore'])) >= 2 else 'no'}",
            "",
            "## Caveats",
            "- Results are descriptive diagnostics based on historical prices and returns only.",
            "- If close was used as adj_close, return construction may not fully reflect corporate actions.",
            "- No trading recommendation is made here.",
        ]
    )
    return "\n".join(lines)


def _plot_lagged_correlation(
    lagged: pd.DataFrame,
    output_path: Path,
    *,
    root: str | Path,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> None:
    """Plot lagged cross-correlation as a line chart."""
    t1, t2 = tickers
    plt = _get_pyplot(root=root)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(lagged["lag"], lagged["correlation"], marker="o")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axvline(0, color="gray", linewidth=0.8, linestyle="--")
    axis.set_xlabel("Lag k")
    axis.set_ylabel(f"corr(r_{t1}(t), r_{t2}(t+k))")
    axis.set_title("Lagged Cross-Correlation")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_rolling_best_lag(
    rolling_lagged: pd.DataFrame, output_path: Path, *, root: str | Path
) -> None:
    """Plot the rolling best lag over time for each supported window."""
    plt = _get_pyplot(root=root)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    if not rolling_lagged.empty:
        for window, frame in rolling_lagged.groupby("window"):
            axis.plot(frame["date"], frame["best_lag"], label=f"{int(window)}d")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Date")
    axis.set_ylabel("Best lag")
    axis.set_title("Rolling Best Lag by Window")
    if not rolling_lagged.empty:
        axis.legend()
        figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_spread_zscore(
    spread_diagnostics: pd.DataFrame, output_path: Path, *, root: str | Path
) -> None:
    """Plot the rolling spread z-score with reference thresholds."""
    plt = _get_pyplot(root=root)
    zscore_column = f"spread_zscore_{SPREAD_ZSCORE_WINDOW}"
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.plot(
        spread_diagnostics["date"], spread_diagnostics[zscore_column], linewidth=1.2
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.axhline(2.0, color="gray", linewidth=0.8, linestyle="--")
    axis.axhline(-2.0, color="gray", linewidth=0.8, linestyle="--")
    axis.set_xlabel("Date")
    axis.set_ylabel("Spread z-score")
    axis.set_title("Rolling Spread Z-Score (60d)")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_rolling_correlation(
    rolling_correlation_frame: pd.DataFrame, output_path: Path, *, root: str | Path
) -> None:
    """Plot rolling correlations for the supported windows."""
    plt = _get_pyplot(root=root)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    for window in ROLLING_CORRELATION_WINDOWS:
        column = f"corr_{window}"
        if column in rolling_correlation_frame.columns:
            axis.plot(
                rolling_correlation_frame["date"],
                rolling_correlation_frame[column],
                label=column,
            )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xlabel("Date")
    axis.set_ylabel("Rolling correlation")
    axis.set_title("Rolling Return Correlation")
    axis.legend()
    figure.autofmt_xdate()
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


def build_log_price_frame(
    prices: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Construct log-price series for a ticker pair.

    Thin wrapper kept for backward compatibility.
    """
    return _build_log_price_frame(prices, tickers)


def _load_processed_metadata(*, root: Path) -> dict[str, object]:
    """Load processed-data metadata when available."""
    path = root / "data" / "processed" / "metadata.json"
    if not path.exists():
        return {"source": "unknown", "provenance": "unknown", "warnings": []}
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {"source": "unknown", "provenance": "unknown", "warnings": []}
    return (
        payload
        if isinstance(payload, dict)
        else {"source": "unknown", "provenance": "unknown", "warnings": []}
    )


def _overlap_dates(prices: pd.DataFrame, tickers: Sequence[str]) -> set[pd.Timestamp]:
    """Return the set of overlapping dates across required tickers."""
    date_sets = [
        set(prices.loc[prices["ticker"] == ticker, "date"]) for ticker in tickers
    ]
    return set.intersection(*date_sets) if date_sets else set()


def _describe_lag_stability(rolling_lagged: pd.DataFrame) -> str:
    """Summarize whether the rolling best lag direction is stable."""
    if rolling_lagged.empty:
        return "rolling lag diagnostics unavailable."
    nonzero = rolling_lagged.loc[rolling_lagged["best_lag"] != 0]
    if nonzero.empty:
        return "rolling windows do not show persistent off-zero lags."
    counts = nonzero["best_lag"].apply(np.sign).value_counts(normalize=True)
    dominant_share = float(counts.iloc[0])
    if dominant_share >= 0.7:
        return "rolling windows show moderate directional stability."
    if dominant_share >= 0.55:
        return "rolling windows show weak directional stability."
    return "rolling windows do not show stable direction."


__all__ = [
    "DataValidationError",
    "DiagnosticsResult",
    "build_cointegration_table",
    "build_data_summary",
    "build_diagnostics_report",
    "build_granger_tests_table",
    "build_lagged_correlation_table",
    "build_log_price_frame",
    "build_rolling_lagged_correlation_table",
    "build_spread_diagnostics_table",
    "build_rolling_correlation_frame",
    "build_lead_lag_interpretation",
    "run_diagnostics_pipeline",
    "summarize_rolling_correlation",
    "validate_normalized_prices",
]
