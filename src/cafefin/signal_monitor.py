"""Downstream monitoring over saved universe signals and regime features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from cafefin.regime import GUARDRAIL_REGIME_COLUMNS, load_or_compute_regime_features
from cafefin.signal_scan import _try_load_matrix
from cafefin.signals import SIGNAL_NAMES, build_signal_matrices, load_universe_matrix
from cafefin.universe import load_universe

DEFAULT_SIGNAL_MONITOR_CONFIG: dict[str, Any] = {
    "signals": ["momentum_20d"],
    "watchlist": [],
    "alerts": {
        "momentum_pullback": {
            "enabled": True,
            "min_signal_rank_pct": 0.30,
            "min_momentum_20d": 0.0,
            "max_1d_return": -0.04,
            "max_1d_z": -1.5,
            "require_price_above_ma50": True,
            "require_guardrails": [],
        },
        "trend_break": {
            "enabled": True,
            "require_prev_top_rank": True,
            "price_below_ma50": True,
            "ret_5d_below": -0.08,
            "max_1d_return": -0.04,
            "min_momentum_20d": 0.0,
        },
        "extended_momentum": {
            "enabled": True,
            "min_signal_rank_pct": 0.10,
            "min_1d_return": 0.03,
            "min_1d_z": 2.0,
            "min_price_vs_ma50": 0.20,
        },
        "regime_warning": {
            "enabled": True,
            "fail_if": [
                "extreme_vol",
                "crisis_regime",
                "breadth_regime_positive",
            ],
        },
    },
}
RISK_ON_TRUE_COLUMNS: frozenset[str] = frozenset(
    {"high_vol", "extreme_vol", "deep_drawdown", "crisis_regime"}
)
ALERT_SEVERITY_ORDER: dict[str, int] = {"none": 0, "candidate": 1, "warning": 2}


@dataclass(frozen=True)
class SignalMonitorResult:
    """Summary of signal-monitor outputs."""

    table_path: Path
    report_path: Path
    json_path: Path
    output_date: pd.Timestamp
    row_count: int
    flagged_count: int
    signal_names: tuple[str, ...]


def run_signal_monitor_pipeline(
    *,
    root: str | Path = ".",
    universe: str | Path,
    signals: tuple[str, ...] = (),
    watchlist: tuple[str, ...] = (),
    config: str | Path | None = None,
    top_n: int = 5,
    output_date: str | None = None,
    require_guardrails: tuple[str, ...] = (),
) -> SignalMonitorResult:
    """Build a latest monitoring snapshot over saved signals and regime features."""
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")

    root_path = Path(root)
    monitor_config = _load_monitor_config(config)
    requested_signals = _resolve_requested_signals(signals, monitor_config)
    requested_guardrails = _validate_requested_guardrails(require_guardrails)

    universe_frame = load_universe(universe)
    active_tickers = tuple(
        universe_frame.loc[universe_frame["active"], "ticker"].astype(str).tolist()
    )
    if len(active_tickers) < 2:
        raise ValueError("Universe must contain at least two active tickers.")

    requested_watchlist = _resolve_watchlist(
        watchlist=watchlist,
        config=monitor_config,
        active_tickers=active_tickers,
    )

    adj_close_frame = load_universe_matrix(root_path, "adj_close")
    close_frame = _try_load_matrix(root_path, "close")
    volume_frame = _try_load_matrix(root_path, "volume")
    latest_price_frame = close_frame if close_frame is not None else adj_close_frame

    price_matrix = _prepare_matrix(latest_price_frame)
    price_matrix = price_matrix.loc[
        :, [ticker for ticker in active_tickers if ticker in price_matrix.columns]
    ]
    if price_matrix.empty:
        raise ValueError("No active-universe price columns were available.")

    snapshot_date = _resolve_snapshot_date(price_matrix.index, output_date=output_date)
    signal_matrices = _load_signal_matrices(
        root=root_path,
        requested_signals=tuple(
            sorted(set(requested_signals + ("momentum_20d",)), key=str)
        ),
        adj_close_frame=adj_close_frame,
    )
    regime_features = _load_aligned_regime_features(
        root=root_path,
        universe=universe,
        price_index=price_matrix.index,
    )
    metadata = _load_universe_metadata(root_path)

    signal_rows: list[pd.DataFrame] = []
    for signal_name in requested_signals:
        rows = _build_signal_snapshot_rows(
            signal_name=signal_name,
            snapshot_date=snapshot_date,
            top_n=top_n,
            price_matrix=price_matrix,
            volume_frame=volume_frame,
            signal_matrices=signal_matrices,
            regime_features=regime_features,
            requested_guardrails=requested_guardrails,
            config=monitor_config,
            active_tickers=active_tickers,
            requested_watchlist=requested_watchlist,
        )
        signal_rows.append(rows)

    snapshot = (
        pd.concat(signal_rows, ignore_index=True)
        if signal_rows
        else pd.DataFrame(columns=_snapshot_columns())
    )

    outputs_tables = root_path / "outputs" / "tables"
    outputs_reports = root_path / "outputs" / "reports"
    outputs_tables.mkdir(parents=True, exist_ok=True)
    outputs_reports.mkdir(parents=True, exist_ok=True)

    table_path = outputs_tables / "signal_monitor_latest.csv"
    report_path = outputs_reports / "daily_snapshot.md"
    json_path = outputs_reports / "daily_snapshot.json"

    _serialize_dates(snapshot).to_csv(table_path, index=False)

    regime_row = (
        regime_features.loc[snapshot_date]
        if snapshot_date in regime_features.index
        else pd.Series(dtype="object")
    )
    report_path.write_text(
        build_signal_monitor_report(
            snapshot=snapshot,
            output_date=snapshot_date,
            signal_names=requested_signals,
            watchlist=requested_watchlist,
            regime_row=regime_row,
            requested_guardrails=requested_guardrails,
            metadata=metadata,
        )
    )
    json_path.write_text(
        json.dumps(
            _build_signal_monitor_payload(
                snapshot=snapshot,
                output_date=snapshot_date,
                signal_names=requested_signals,
                watchlist=requested_watchlist,
                regime_row=regime_row,
                requested_guardrails=requested_guardrails,
                metadata=metadata,
            ),
            indent=2,
            default=_json_default,
        )
        + "\n"
    )

    flagged_count = int(snapshot["alert_labels"].astype(str).ne("none").sum())
    return SignalMonitorResult(
        table_path=table_path,
        report_path=report_path,
        json_path=json_path,
        output_date=snapshot_date,
        row_count=int(len(snapshot)),
        flagged_count=flagged_count,
        signal_names=requested_signals,
    )


def build_signal_monitor_report(
    *,
    snapshot: pd.DataFrame,
    output_date: pd.Timestamp,
    signal_names: tuple[str, ...],
    watchlist: tuple[str, ...],
    regime_row: pd.Series,
    requested_guardrails: tuple[str, ...],
    metadata: dict[str, object],
) -> str:
    """Build the monitoring markdown report."""
    flagged = snapshot.loc[snapshot["alert_labels"].astype(str).ne("none")].copy()
    watchlist_text = ", ".join(watchlist) if watchlist else "all active universe names"
    guardrail_text = ", ".join(requested_guardrails) if requested_guardrails else "none"
    lines = [
        "# Daily Snapshot",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "This report is a monitoring aid, not investment advice.",
        "",
        "## Run metadata",
        f"- Output date: {output_date:%Y-%m-%d}",
        f"- Signals monitored: {', '.join(signal_names)}",
        f"- Watchlist scope: {watchlist_text}",
        f"- Global required guardrails: {guardrail_text}",
        f"- Data provenance: {metadata.get('provenance', 'unknown')}",
        f"- Snapshot rows: {len(snapshot)}",
        f"- Rows with research flags or warnings: {len(flagged)}",
        "",
        "## Market regime summary",
    ]
    if regime_row.empty:
        lines.append("- Regime features were unavailable for the requested output date.")
    else:
        regime_summary = _summarize_regime_row(regime_row)
        lines.extend(f"- {item}" for item in regime_summary)

    lines.extend(
        [
            "",
            "## Top signal names",
        ]
    )
    if snapshot.empty:
        lines.append("- No snapshot rows were available.")
    else:
        for signal_name, group in snapshot.groupby("signal", sort=True):
            ordered = group.sort_values(["signal_rank", "ticker"], ignore_index=True).head(5)
            summary = ", ".join(
                f"{row.ticker} (rank {int(row.signal_rank)})"
                for row in ordered.itertuples(index=False)
            )
            lines.append(f"- {signal_name}: {summary}")

    lines.extend(
        [
            "",
            "## Watchlist status",
        ]
    )
    if snapshot.empty:
        lines.append("- No watchlist rows were available.")
    else:
        for row in snapshot.itertuples(index=False):
            labels = (
                row.alert_labels
                if str(row.alert_labels) != "none"
                else "no current research flag"
            )
            lines.append(
                f"- {row.ticker} / {row.signal}: rank={int(row.signal_rank)}, "
                f"ret_1d={row.ret_1d:.2%}, ret_5d={row.ret_5d:.2%}, "
                f"labels={labels}, status={row.alert_severity}."
            )

    lines.extend(
        [
            "",
            "## Alerts / research flags",
        ]
    )
    if flagged.empty:
        lines.append("- No current research flags met the configured thresholds.")
    else:
        for row in flagged.sort_values(
            ["alert_severity", "signal_rank", "ticker"],
            ascending=[False, True, True],
            ignore_index=True,
        ).itertuples(index=False):
            lines.append(
                f"- {row.ticker} / {row.signal}: {row.alert_labels}. "
                f"{row.explanation} This name requires review."
            )

    lines.extend(
        [
            "",
            "## Caveats",
            "- Monitoring is downstream of existing research signals and regime features; it does not create new alpha.",
            "- Labels identify candidates, warnings, and research flags only.",
            "- Thresholds remain descriptive until validated out of sample.",
            "- This report is a monitoring aid, not investment advice.",
        ]
    )
    warnings = metadata.get("warnings", [])
    if warnings:
        lines.append("- Data-quality warnings:")
        lines.extend(f"  - {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)


def _build_signal_monitor_payload(
    *,
    snapshot: pd.DataFrame,
    output_date: pd.Timestamp,
    signal_names: tuple[str, ...],
    watchlist: tuple[str, ...],
    regime_row: pd.Series,
    requested_guardrails: tuple[str, ...],
    metadata: dict[str, object],
) -> dict[str, object]:
    """Build a JSON-ready payload for future automation."""
    return {
        "run_metadata": {
            "output_date": output_date,
            "signal_count": len(signal_names),
            "signal_names": list(signal_names),
            "watchlist": list(watchlist),
            "required_guardrails": list(requested_guardrails),
            "row_count": int(len(snapshot)),
            "flagged_count": int(snapshot["alert_labels"].astype(str).ne("none").sum()),
            "provenance": metadata.get("provenance", "unknown"),
        },
        "market_regime_summary": _summarize_regime_row(regime_row),
        "alerts": snapshot.loc[snapshot["alert_labels"].astype(str).ne("none"), :]
        .to_dict("records"),
        "rows": snapshot.to_dict("records"),
    }


def _build_signal_snapshot_rows(
    *,
    signal_name: str,
    snapshot_date: pd.Timestamp,
    top_n: int,
    price_matrix: pd.DataFrame,
    volume_frame: pd.DataFrame | None,
    signal_matrices: dict[str, pd.DataFrame],
    regime_features: pd.DataFrame,
    requested_guardrails: tuple[str, ...],
    config: dict[str, Any],
    active_tickers: tuple[str, ...],
    requested_watchlist: tuple[str, ...],
) -> pd.DataFrame:
    """Build latest snapshot rows for one requested signal."""
    signal_matrix = signal_matrices.get(signal_name)
    if signal_matrix is None:
        return pd.DataFrame(columns=_snapshot_columns())

    momentum_matrix = signal_matrices.get("momentum_20d")
    aligned_signal = signal_matrix.reindex(price_matrix.index)
    if snapshot_date not in aligned_signal.index:
        raise ValueError(
            f"Output date {snapshot_date:%Y-%m-%d} was unavailable for signal '{signal_name}'."
        )

    latest_prices = price_matrix.loc[snapshot_date]
    ret_1d = price_matrix.pct_change()
    ret_5d = price_matrix.pct_change(5)
    ret_1d_z = _rolling_zscore(ret_1d, window=60)
    ma50 = price_matrix.rolling(50, min_periods=50).mean()
    volume_z = _volume_zscore(volume_frame, price_matrix.index)

    latest_signal = aligned_signal.loc[snapshot_date].dropna()
    if latest_signal.empty:
        return pd.DataFrame(columns=_snapshot_columns())
    latest_signal = latest_signal.loc[
        [ticker for ticker in active_tickers if ticker in latest_signal.index]
    ]
    signal_rank = latest_signal.rank(ascending=False, method="min")
    denominator = max(len(latest_signal) - 1, 1)
    signal_rank_pct = (signal_rank - 1.0) / denominator

    previous_signal = (
        aligned_signal.shift(1).loc[snapshot_date].dropna()
        if snapshot_date in aligned_signal.index
        else pd.Series(dtype="float64")
    )
    previous_rank_pct = (
        previous_signal.rank(ascending=False, method="min") / len(previous_signal)
        if not previous_signal.empty
        else pd.Series(dtype="float64")
    )

    momentum_latest = (
        momentum_matrix.reindex(price_matrix.index).loc[snapshot_date]
        if momentum_matrix is not None and snapshot_date in momentum_matrix.index
        else pd.Series(dtype="float64")
    )
    regime_row = (
        regime_features.loc[snapshot_date]
        if snapshot_date in regime_features.index
        else pd.Series(dtype="object")
    )
    global_guardrails_passed, global_failed_guardrails = _evaluate_guardrails(
        regime_row=regime_row,
        requested_guardrails=requested_guardrails,
    )

    tickers = requested_watchlist or tuple(latest_signal.index.tolist())
    rows: list[dict[str, object]] = []
    for ticker in tickers:
        if ticker not in latest_signal.index:
            continue
        alert_labels, alert_severity, explanation = _evaluate_alerts(
            signal_name=signal_name,
            ticker=ticker,
            top_n=top_n,
            signal_value=float(latest_signal[ticker]),
            signal_rank=int(signal_rank[ticker]),
            signal_rank_pct=float(signal_rank_pct[ticker]),
            momentum_20d=float(momentum_latest.get(ticker, np.nan)),
            ret_1d=float(ret_1d.loc[snapshot_date, ticker]),
            ret_5d=float(ret_5d.loc[snapshot_date, ticker]),
            ret_1d_z=float(ret_1d_z.loc[snapshot_date, ticker]),
            price_vs_ma50=float(_safe_ratio(latest_prices[ticker], ma50.loc[snapshot_date, ticker])),
            previous_signal_rank_pct=float(previous_rank_pct.get(ticker, np.nan)),
            regime_row=regime_row,
            global_required_guardrails=requested_guardrails,
            config=config,
        )
        rows.append(
            {
                "date": snapshot_date,
                "ticker": ticker,
                "latest_price": float(latest_prices[ticker]),
                "ret_1d": float(ret_1d.loc[snapshot_date, ticker]),
                "ret_5d": float(ret_5d.loc[snapshot_date, ticker]),
                "signal": signal_name,
                "signal_value": float(latest_signal[ticker]),
                "momentum_20d": float(momentum_latest.get(ticker, np.nan)),
                "signal_rank": int(signal_rank[ticker]),
                "signal_rank_pct": float(signal_rank_pct[ticker]),
                "ret_1d_z": float(ret_1d_z.loc[snapshot_date, ticker]),
                "price_vs_ma50": float(
                    _safe_ratio(latest_prices[ticker], ma50.loc[snapshot_date, ticker])
                ),
                "volume_z_60": float(volume_z.loc[snapshot_date, ticker])
                if volume_z is not None and ticker in volume_z.columns
                else float("nan"),
                "guardrails_passed": bool(global_guardrails_passed),
                "failed_guardrails": "|".join(global_failed_guardrails),
                "alert_labels": "|".join(alert_labels) if alert_labels else "none",
                "alert_severity": alert_severity,
                "explanation": explanation,
            }
        )

    snapshot = pd.DataFrame(rows, columns=_snapshot_columns())
    if requested_watchlist:
        order_map = {ticker: position for position, ticker in enumerate(requested_watchlist)}
        snapshot = snapshot.sort_values(
            by=["signal", "ticker"],
            key=lambda column: column.map(order_map) if column.name == "ticker" else column,
            ignore_index=True,
        )
    else:
        snapshot = snapshot.sort_values(
            ["signal_rank", "ticker"], ignore_index=True
        )
    return snapshot


def _evaluate_alerts(
    *,
    signal_name: str,
    ticker: str,
    top_n: int,
    signal_value: float,
    signal_rank: int,
    signal_rank_pct: float,
    momentum_20d: float,
    ret_1d: float,
    ret_5d: float,
    ret_1d_z: float,
    price_vs_ma50: float,
    previous_signal_rank_pct: float,
    regime_row: pd.Series,
    global_required_guardrails: tuple[str, ...],
    config: dict[str, Any],
) -> tuple[tuple[str, ...], str, str]:
    """Evaluate default monitoring labels for one ticker."""
    alerts: list[str] = []
    explanations: list[str] = []
    severity = "none"
    alert_config = config["alerts"]

    if signal_name == "momentum_20d":
        pullback = alert_config["momentum_pullback"]
        pullback_guardrails = tuple(
            sorted(set(global_required_guardrails + tuple(pullback["require_guardrails"])))
        )
        pullback_guardrails_passed, _ = _evaluate_guardrails(
            regime_row=regime_row,
            requested_guardrails=pullback_guardrails,
        )
        no_crisis = _passes_feature_constraint(regime_row, "crisis_regime")
        in_top_slice = signal_rank <= top_n or signal_rank_pct <= float(
            pullback["min_signal_rank_pct"]
        )
        above_ma50 = (
            price_vs_ma50 > 0.0 if pullback["require_price_above_ma50"] else True
        )
        pullback_trigger = (
            bool(pullback["enabled"])
            and in_top_slice
            and not np.isnan(momentum_20d)
            and momentum_20d >= float(pullback["min_momentum_20d"])
            and (ret_1d <= float(pullback["max_1d_return"]) or ret_1d_z <= float(pullback["max_1d_z"]))
            and above_ma50
            and no_crisis
            and pullback_guardrails_passed
        )
        if pullback_trigger:
            alerts.append("momentum_pullback_candidate")
            explanations.append(
                "Strong recent momentum with sharp latest pullback; trend not obviously broken and candidate for review."
            )
            severity = _max_severity(severity, "candidate")

        trend_break = alert_config["trend_break"]
        prev_top_ok = (
            previous_signal_rank_pct <= 0.30
            if bool(trend_break["require_prev_top_rank"])
            else True
        )
        below_ma50 = price_vs_ma50 < 0.0 if bool(trend_break["price_below_ma50"]) else True
        trend_break_trigger = (
            bool(trend_break["enabled"])
            and not np.isnan(momentum_20d)
            and momentum_20d >= float(trend_break["min_momentum_20d"])
            and prev_top_ok
            and (below_ma50 or ret_5d <= float(trend_break["ret_5d_below"]))
            and ret_1d <= float(trend_break["max_1d_return"])
        )
        if trend_break_trigger:
            alerts.append("trend_break_warning")
            explanations.append(
                "Momentum candidate may have broken trend/risk conditions."
            )
            severity = _max_severity(severity, "warning")

        extended = alert_config["extended_momentum"]
        extended_trigger = (
            bool(extended["enabled"])
            and signal_rank_pct <= float(extended["min_signal_rank_pct"])
            and ret_1d >= float(extended["min_1d_return"])
            and ret_1d_z >= float(extended["min_1d_z"])
            and price_vs_ma50 >= float(extended["min_price_vs_ma50"])
        )
        if extended_trigger:
            alerts.append("extended_momentum_warning")
            explanations.append(
                "Momentum is showing overextension relative to its recent trend and requires review."
            )
            severity = _max_severity(severity, "warning")

    regime_warning = alert_config["regime_warning"]
    if bool(regime_warning["enabled"]):
        failing_features = [
            feature
            for feature in regime_warning["fail_if"]
            if not _passes_feature_constraint(regime_row, feature)
        ]
        if failing_features:
            alerts.append("regime_warning")
            explanations.append("Momentum environment is less supportive.")
            severity = _max_severity(severity, "warning")

    return tuple(alerts), severity, " ".join(explanations)


def _load_signal_matrices(
    *,
    root: Path,
    requested_signals: tuple[str, ...],
    adj_close_frame: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Load saved signal matrices or compute them from processed universe data."""
    signal_path = root / "data" / "processed" / "universe" / "signals.csv"
    matrices: dict[str, pd.DataFrame] = {}
    if signal_path.exists():
        signal_frame = pd.read_csv(signal_path, parse_dates=["date"])
        for signal_name in requested_signals:
            subset = signal_frame.loc[signal_frame["signal"] == signal_name].copy()
            if subset.empty:
                continue
            matrices[signal_name] = (
                subset.pivot(index="date", columns="ticker", values="value")
                .sort_index()
                .astype("float64")
            )
    missing = [signal_name for signal_name in requested_signals if signal_name not in matrices]
    if not missing:
        return matrices

    open_prices = _try_load_matrix(root, "open")
    close_prices = _try_load_matrix(root, "close")
    volume = _try_load_matrix(root, "volume")
    computed = build_signal_matrices(
        adj_close=adj_close_frame,
        open_prices=open_prices,
        close_prices=close_prices,
        volume=volume,
    )
    for signal_name in missing:
        matrices[signal_name] = computed.get(signal_name)
    return matrices


def _load_monitor_config(config: str | Path | None) -> dict[str, Any]:
    """Load and merge the optional monitoring YAML config."""
    merged = json.loads(json.dumps(DEFAULT_SIGNAL_MONITOR_CONFIG))
    if config is None:
        return merged

    path = Path(config)
    if not path.exists():
        raise FileNotFoundError(f"Monitoring config not found: {path}")
    loaded = yaml.safe_load(path.read_text()) or {}
    if not isinstance(loaded, dict):
        raise ValueError("Monitoring config must be a YAML mapping.")
    return _deep_merge(merged, loaded)


def _resolve_requested_signals(
    signals: tuple[str, ...], config: dict[str, Any]
) -> tuple[str, ...]:
    """Resolve requested signals from CLI or config and validate them."""
    raw_signals = tuple(signal.strip() for signal in signals if signal.strip()) or tuple(
        str(signal).strip() for signal in config.get("signals", []) if str(signal).strip()
    )
    if not raw_signals:
        raw_signals = ("momentum_20d",)
    unsupported = sorted(set(raw_signals).difference(SIGNAL_NAMES))
    if unsupported:
        raise ValueError(
            f"Unsupported signals: {', '.join(unsupported)}. Supported: {', '.join(SIGNAL_NAMES)}"
        )
    return raw_signals


def _resolve_watchlist(
    *,
    watchlist: tuple[str, ...],
    config: dict[str, Any],
    active_tickers: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve the optional watchlist and validate its members."""
    raw_watchlist = tuple(ticker.strip().upper() for ticker in watchlist if ticker.strip()) or tuple(
        str(ticker).strip().upper()
        for ticker in config.get("watchlist", [])
        if str(ticker).strip()
    )
    if not raw_watchlist:
        return ()
    unknown = sorted(set(raw_watchlist).difference(active_tickers))
    if unknown:
        raise ValueError(
            f"Watchlist tickers not found in the active universe: {', '.join(unknown)}"
        )
    deduped: list[str] = []
    for ticker in raw_watchlist:
        if ticker not in deduped:
            deduped.append(ticker)
    return tuple(deduped)


def _validate_requested_guardrails(guardrails: tuple[str, ...]) -> tuple[str, ...]:
    """Validate optional global guardrail identifiers."""
    normalized = tuple(guardrail.strip() for guardrail in guardrails if guardrail.strip())
    unsupported = sorted(set(normalized).difference(GUARDRAIL_REGIME_COLUMNS))
    if unsupported:
        raise ValueError(
            "Unsupported guardrails: "
            f"{', '.join(unsupported)}. Supported: {', '.join(GUARDRAIL_REGIME_COLUMNS)}"
        )
    return normalized


def _load_aligned_regime_features(
    *,
    root: Path,
    universe: str | Path,
    price_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Load or compute regime features and align them to the price index."""
    features = load_or_compute_regime_features(root=root, universe=universe)
    return (
        features.copy()
        .assign(date=pd.to_datetime(features["date"]))
        .sort_values("date", ignore_index=True)
        .set_index("date")
        .reindex(price_index)
    )


def _prepare_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Index a matrix by date and preserve ticker columns."""
    indexed = frame.copy()
    indexed["date"] = pd.to_datetime(indexed["date"])
    indexed = indexed.sort_values("date", ignore_index=True).set_index("date")
    return indexed.astype("float64")


def _resolve_snapshot_date(
    price_index: pd.DatetimeIndex,
    *,
    output_date: str | None,
) -> pd.Timestamp:
    """Resolve the monitoring snapshot date."""
    if output_date is None:
        return pd.Timestamp(price_index.max())
    candidate = pd.Timestamp(output_date)
    if candidate not in price_index:
        raise ValueError(
            f"Requested output date {candidate:%Y-%m-%d} is not available in the price history."
        )
    return candidate


def _rolling_zscore(frame: pd.DataFrame, *, window: int) -> pd.DataFrame:
    """Compute a trailing z-score using prior observations only."""
    trailing_mean = frame.rolling(window, min_periods=window).mean().shift(1)
    trailing_std = frame.rolling(window, min_periods=window).std(ddof=1).shift(1)
    return (frame - trailing_mean) / trailing_std.replace(0.0, np.nan)


def _volume_zscore(
    volume_frame: pd.DataFrame | None, price_index: pd.DatetimeIndex
) -> pd.DataFrame | None:
    """Compute trailing volume z-scores when volume is available."""
    if volume_frame is None:
        return None
    volume_matrix = _prepare_matrix(volume_frame).reindex(price_index)
    log_volume = np.log(volume_matrix.replace(0.0, np.nan))
    trailing_mean = log_volume.rolling(60, min_periods=60).mean().shift(1)
    trailing_std = log_volume.rolling(60, min_periods=60).std(ddof=1).shift(1)
    return (log_volume - trailing_mean) / trailing_std.replace(0.0, np.nan)


def _evaluate_guardrails(
    *,
    regime_row: pd.Series,
    requested_guardrails: tuple[str, ...],
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate boolean regime guardrails on the snapshot date."""
    if not requested_guardrails:
        return True, ()
    failed = [
        guardrail
        for guardrail in requested_guardrails
        if not _passes_feature_constraint(regime_row, guardrail)
    ]
    return len(failed) == 0, tuple(failed)


def _passes_feature_constraint(regime_row: pd.Series, feature: str) -> bool:
    """Interpret a regime feature as pass/fail for monitoring logic."""
    if regime_row.empty or feature not in regime_row.index:
        return False
    value = regime_row[feature]
    if pd.isna(value):
        return False
    boolean_value = bool(value)
    if feature in RISK_ON_TRUE_COLUMNS:
        return not boolean_value
    return boolean_value


def _summarize_regime_row(regime_row: pd.Series) -> list[str]:
    """Summarize the latest regime state in a few diagnostic bullets."""
    if regime_row.empty:
        return []
    return [
        f"breadth_regime_positive={_format_bool(regime_row.get('breadth_regime_positive'))}",
        f"extreme_vol={_format_bool(regime_row.get('extreme_vol'))}",
        f"crisis_regime={_format_bool(regime_row.get('crisis_regime'))}",
        f"liquidity_ok={_format_bool(regime_row.get('liquidity_ok'))}",
        f"trend_up_20d={_format_bool(regime_row.get('trend_up_20d'))}",
    ]


def _load_universe_metadata(root: Path) -> dict[str, object]:
    """Load processed universe metadata if present."""
    path = root / "data" / "processed" / "universe" / "metadata.json"
    if not path.exists():
        return {"provenance": "unknown", "warnings": []}
    return json.loads(path.read_text())


def _snapshot_columns() -> list[str]:
    """Return the canonical signal-monitor output columns."""
    return [
        "date",
        "ticker",
        "latest_price",
        "ret_1d",
        "ret_5d",
        "signal",
        "signal_value",
        "momentum_20d",
        "signal_rank",
        "signal_rank_pct",
        "ret_1d_z",
        "price_vs_ma50",
        "volume_z_60",
        "guardrails_passed",
        "failed_guardrails",
        "alert_labels",
        "alert_severity",
        "explanation",
    ]


def _serialize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Render datetime columns as ISO strings before CSV output."""
    serialized = frame.copy()
    if "date" in serialized.columns:
        serialized["date"] = pd.to_datetime(serialized["date"]).dt.strftime("%Y-%m-%d")
    return serialized


def _safe_ratio(numerator: float, denominator: float) -> float:
    """Return percentage distance from a moving average when available."""
    if pd.isna(numerator) or pd.isna(denominator) or float(denominator) == 0.0:
        return float("nan")
    return float(numerator / denominator - 1.0)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two config mappings."""
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _json_default(value: object) -> object:
    """Serialize Pandas/Numpy objects into plain JSON values."""
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _format_bool(value: object) -> str:
    """Format an optional boolean regime feature."""
    if pd.isna(value):
        return "unavailable"
    return "true" if bool(value) else "false"


def _max_severity(left: str, right: str) -> str:
    """Return the more severe of two monitoring severity labels."""
    return left if ALERT_SEVERITY_ORDER[left] >= ALERT_SEVERITY_ORDER[right] else right


__all__ = [
    "SignalMonitorResult",
    "build_signal_monitor_report",
    "run_signal_monitor_pipeline",
]
