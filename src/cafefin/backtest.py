"""Walk-forward backtesting for pair forecasting models."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin._pair import other_ticker as _other_ticker
from cafefin._pair import return_col, serialize_dates, validate_pair
from cafefin.diagnostics import DataValidationError
from cafefin.features import build_returns_frame, load_adj_close_prices
from cafefin.forecast import VARReturnModel
from cafefin.gap_study import (
    DEFAULT_GAP_VOL_WINDOW,
    DEFAULT_MIN_ABS_PCT,
    DEFAULT_THRESHOLD,
    build_pair_event_frame,
    classify_event_flags,
    load_raw_ohlcv,
)

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")
DEFAULT_MODELS: tuple[str, ...] = (
    "naive_zero",
    "rolling_mean",
    "var",
    "spread_ecm",
    "gap_rule",
)


@dataclass(frozen=True)
class BacktestResult:
    """Summary of persisted backtest outputs."""

    predictions_path: Path
    metrics_path: Path
    pair_metrics_path: Path
    gap_rule_metrics_path: Path
    report_path: Path
    n_forecasts: int
    horizon: int
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class BacktestConfig:
    """Runtime configuration for the walk-forward backtest."""

    tickers: tuple[str, str] = DEFAULT_TICKERS
    train_window: int = 500
    horizon: int = 1
    models: tuple[str, ...] = DEFAULT_MODELS
    threshold: float = DEFAULT_THRESHOLD
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT
    gap_vol_window: int = DEFAULT_GAP_VOL_WINDOW
    min_events: int = 10


def run_backtest_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
    train_window: int = 500,
    horizon: int = 1,
    models: tuple[str, ...] = DEFAULT_MODELS,
    threshold: float = DEFAULT_THRESHOLD,
    min_abs_pct: float = DEFAULT_MIN_ABS_PCT,
    gap_vol_window: int = DEFAULT_GAP_VOL_WINDOW,
    min_events: int = 10,
) -> BacktestResult:
    """Load local data, run walk-forward backtesting, and persist artifacts."""
    config = BacktestConfig(
        tickers=validate_pair(tickers),
        train_window=train_window,
        horizon=horizon,
        models=_validate_models(models),
        threshold=threshold,
        min_abs_pct=min_abs_pct,
        gap_vol_window=gap_vol_window,
        min_events=min_events,
    )
    _validate_backtest_config(config)

    root_path = Path(root)
    prices = _validate_price_frame(
        load_adj_close_prices(root=root_path), config.tickers
    )
    metadata = _load_metadata(root=root_path)
    raw_pair_frame, warnings = _load_optional_gap_frame(
        root=root_path,
        tickers=config.tickers,
        gap_vol_window=config.gap_vol_window,
    )

    predictions = walk_forward_backtest(
        prices=prices,
        config=config,
        raw_pair_frame=raw_pair_frame,
    )
    metrics = compute_backtest_metrics(predictions)
    pair_metrics = compute_pair_metrics(predictions)
    gap_rule_metrics = compute_gap_rule_metrics(predictions)
    report = build_backtest_report(
        metrics=metrics,
        pair_metrics=pair_metrics,
        gap_rule_metrics=gap_rule_metrics,
        metadata=metadata,
        config=config,
        n_forecasts=int(predictions["forecast_date"].nunique()),
        warnings=warnings,
        data_start=pd.to_datetime(prices["date"]).min(),
        data_end=pd.to_datetime(prices["date"]).max(),
    )

    tables_dir = root_path / "outputs" / "tables"
    figures_dir = root_path / "outputs" / "figures"
    reports_dir = root_path / "outputs" / "reports"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    predictions_path = tables_dir / "backtest_predictions.csv"
    metrics_path = tables_dir / "backtest_metrics.csv"
    pair_metrics_path = tables_dir / "backtest_pair_metrics.csv"
    gap_rule_metrics_path = tables_dir / "backtest_gap_rule_metrics.csv"
    report_path = reports_dir / "backtest.md"

    serialize_dates(predictions, columns=("forecast_date", "target_date")).to_csv(
        predictions_path, index=False
    )
    metrics.to_csv(metrics_path, index=False)
    pair_metrics.to_csv(pair_metrics_path, index=False)
    gap_rule_metrics.to_csv(gap_rule_metrics_path, index=False)
    report_path.write_text(report)

    suffix = f"_h{config.horizon}"
    serialize_dates(predictions, columns=("forecast_date", "target_date")).to_csv(
        tables_dir / f"backtest_predictions{suffix}.csv", index=False
    )
    metrics.to_csv(tables_dir / f"backtest_metrics{suffix}.csv", index=False)
    pair_metrics.to_csv(tables_dir / f"backtest_pair_metrics{suffix}.csv", index=False)
    gap_rule_metrics.to_csv(
        tables_dir / f"backtest_gap_rule_metrics{suffix}.csv", index=False
    )
    (reports_dir / f"backtest{suffix}.md").write_text(report)

    _plot_backtest_metric(
        metrics,
        value_column="rmse",
        output_path=figures_dir / "backtest_rmse_by_model.png",
        title=f"Backtest RMSE by Model (h={config.horizon})",
        ylabel="RMSE",
        root=root_path,
    )
    _plot_backtest_metric(
        metrics,
        value_column="mae",
        output_path=figures_dir / "backtest_mae_by_model.png",
        title=f"Backtest MAE by Model (h={config.horizon})",
        ylabel="MAE",
        root=root_path,
    )
    _plot_backtest_metric(
        metrics,
        value_column="directional_accuracy",
        output_path=figures_dir / "backtest_directional_accuracy.png",
        title=f"Backtest Directional Accuracy (h={config.horizon})",
        ylabel="Directional accuracy",
        root=root_path,
    )
    _plot_cumulative_abs_error(
        predictions=predictions,
        output_path=figures_dir / "backtest_cumulative_abs_error.png",
        root=root_path,
    )

    return BacktestResult(
        predictions_path=predictions_path,
        metrics_path=metrics_path,
        pair_metrics_path=pair_metrics_path,
        gap_rule_metrics_path=gap_rule_metrics_path,
        report_path=report_path,
        n_forecasts=int(predictions["forecast_date"].nunique()),
        horizon=config.horizon,
        warnings=warnings,
    )


def walk_forward_backtest(
    *,
    prices: pd.DataFrame,
    config: BacktestConfig,
    raw_pair_frame: pd.DataFrame | None,
) -> pd.DataFrame:
    """Run a walk-forward backtest and return per-date long-form predictions."""
    returns = build_returns_frame(prices)
    rows: list[dict[str, object]] = []

    for origin_index in range(config.train_window - 1, len(prices) - config.horizon):
        forecast_date = pd.to_datetime(prices.loc[origin_index, "date"])
        target_index = origin_index + config.horizon
        target_date = pd.to_datetime(prices.loc[target_index, "date"])
        latest_prices = prices.loc[origin_index, list(config.tickers)]
        realized_prices = prices.loc[target_index, list(config.tickers)]

        train_prices = prices.iloc[
            origin_index - config.train_window + 1 : origin_index + 1
        ].reset_index(drop=True)
        train_returns = returns.iloc[
            origin_index - config.train_window + 1 : origin_index + 1
        ].reset_index(drop=True)

        realized_cumulative = {
            ticker: float(
                math.log(float(realized_prices[ticker]) / float(latest_prices[ticker]))
            )
            for ticker in config.tickers
        }

        for model_name in config.models:
            model_predictions = _predict_model(
                model_name=model_name,
                train_prices=train_prices,
                train_returns=train_returns,
                all_prices=prices,
                raw_pair_frame=raw_pair_frame,
                origin_index=origin_index,
                config=config,
            )
            for ticker in config.tickers:
                predicted_log_return = float(model_predictions["predictions"][ticker])
                latest_price = float(latest_prices[ticker])
                realized_log_return = realized_cumulative[ticker]
                row_status = str(
                    model_predictions["status_by_ticker"].get(ticker, "ok")
                )
                current_event_type = str(
                    model_predictions["event_type_by_ticker"].get(ticker, "")
                )
                n_training_events = int(
                    model_predictions["training_events_by_ticker"].get(ticker, 0)
                )
                rows.append(
                    {
                        "forecast_date": forecast_date,
                        "target_date": target_date,
                        "horizon": config.horizon,
                        "model": model_name,
                        "ticker": ticker,
                        "predicted_log_return": predicted_log_return,
                        "realized_log_return": realized_log_return,
                        "predicted_price": latest_price
                        * math.exp(predicted_log_return),
                        "realized_price": float(realized_prices[ticker]),
                        "error": predicted_log_return - realized_log_return,
                        "abs_error": abs(predicted_log_return - realized_log_return),
                        "direction_correct": _sign(predicted_log_return)
                        == _sign(realized_log_return),
                        "current_event_type": current_event_type,
                        "n_training_events": n_training_events,
                        "model_status": row_status,
                    }
                )

    return pd.DataFrame(rows)


def compute_backtest_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute per-model per-ticker backtest metrics."""
    _require_prediction_columns(predictions)
    rows: list[dict[str, object]] = []

    for (model, ticker, horizon), group in predictions.groupby(
        ["model", "ticker", "horizon"], sort=True
    ):
        errors = group["error"].astype("float64")
        rmse = (
            math.sqrt(float(np.mean(np.square(errors)))) if len(group) else float("nan")
        )
        mae = float(group["abs_error"].mean()) if len(group) else float("nan")
        directional_accuracy = (
            float(group["direction_correct"].mean()) if len(group) else float("nan")
        )
        corr = _safe_correlation(
            group["predicted_log_return"].astype("float64"),
            group["realized_log_return"].astype("float64"),
        )
        statuses = group["model_status"].astype(str)
        n_failures = int(sum(_is_failure_status(status) for status in statuses))
        model_status = "ok" if n_failures == 0 else "contains_failures"
        rows.append(
            {
                "model": model,
                "ticker": ticker,
                "horizon": int(horizon),
                "n_obs": int(len(group)),
                "rmse": rmse,
                "mae": mae,
                "directional_accuracy": directional_accuracy,
                "corr_pred_realized": corr,
                "n_failures": n_failures,
                "model_status": model_status,
            }
        )

    metrics = pd.DataFrame(rows)
    if metrics.empty:
        return pd.DataFrame(
            columns=[
                "model",
                "ticker",
                "horizon",
                "n_obs",
                "rmse",
                "mae",
                "directional_accuracy",
                "corr_pred_realized",
                "skill_rmse_vs_naive_zero",
                "skill_mae_vs_naive_zero",
                "n_failures",
                "model_status",
            ]
        )

    naive = metrics.loc[
        metrics["model"] == "naive_zero", ["ticker", "horizon", "rmse", "mae"]
    ].rename(columns={"rmse": "naive_rmse", "mae": "naive_mae"})
    metrics = metrics.merge(naive, on=["ticker", "horizon"], how="left")
    metrics["skill_rmse_vs_naive_zero"] = 1.0 - (
        metrics["rmse"] / metrics["naive_rmse"]
    )
    metrics["skill_mae_vs_naive_zero"] = 1.0 - (metrics["mae"] / metrics["naive_mae"])
    metrics.loc[metrics["model"] == "naive_zero", "skill_rmse_vs_naive_zero"] = 0.0
    metrics.loc[metrics["model"] == "naive_zero", "skill_mae_vs_naive_zero"] = 0.0
    return metrics.loc[
        :,
        [
            "model",
            "ticker",
            "horizon",
            "n_obs",
            "rmse",
            "mae",
            "directional_accuracy",
            "corr_pred_realized",
            "skill_rmse_vs_naive_zero",
            "skill_mae_vs_naive_zero",
            "n_failures",
            "model_status",
        ],
    ].sort_values(["horizon", "ticker", "model"], ignore_index=True)


def compute_pair_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compute pair-level aggregate metrics across both tickers."""
    _require_prediction_columns(predictions)
    rows: list[dict[str, object]] = []
    for (model, horizon), group in predictions.groupby(["model", "horizon"], sort=True):
        errors = group["error"].astype("float64")
        rows.append(
            {
                "model": model,
                "horizon": int(horizon),
                "n_obs": int(len(group)),
                "pair_rmse": math.sqrt(float(np.mean(np.square(errors)))),
                "pair_mae": float(group["abs_error"].mean()),
                "mean_abs_realized_move": float(
                    group["realized_log_return"].abs().mean()
                ),
                "mean_abs_predicted_move": float(
                    group["predicted_log_return"].abs().mean()
                ),
                "alert_or_nonzero_prediction_count": int(
                    (group["predicted_log_return"].abs() > 1e-15).sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["horizon", "model"], ignore_index=True)


def compute_gap_rule_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize gap-rule rows conditioned on actual current gap events."""
    _require_prediction_columns(predictions)
    gap_rows = predictions[
        (predictions["model"] == "gap_rule")
        & (predictions["current_event_type"].astype(str) != "")
    ].copy()
    if gap_rows.empty:
        return pd.DataFrame(
            columns=[
                "horizon",
                "ticker",
                "event_type",
                "n_current_events",
                "n_predictions_nonzero",
                "rmse",
                "mae",
                "directional_accuracy",
                "mean_realized_return_when_triggered",
                "mean_predicted_return_when_triggered",
            ]
        )

    rows: list[dict[str, object]] = []
    for (horizon, ticker, event_type), group in gap_rows.groupby(
        ["horizon", "ticker", "current_event_type"], sort=True
    ):
        errors = group["error"].astype("float64")
        rows.append(
            {
                "horizon": int(horizon),
                "ticker": ticker,
                "event_type": event_type,
                "n_current_events": int(len(group)),
                "n_predictions_nonzero": int(
                    (group["predicted_log_return"].abs() > 1e-15).sum()
                ),
                "rmse": math.sqrt(float(np.mean(np.square(errors)))),
                "mae": float(group["abs_error"].mean()),
                "directional_accuracy": float(group["direction_correct"].mean()),
                "mean_realized_return_when_triggered": float(
                    group["realized_log_return"].mean()
                ),
                "mean_predicted_return_when_triggered": float(
                    group["predicted_log_return"].mean()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["horizon", "ticker", "event_type"], ignore_index=True
    )


def build_backtest_report(
    *,
    metrics: pd.DataFrame,
    pair_metrics: pd.DataFrame,
    gap_rule_metrics: pd.DataFrame,
    metadata: dict[str, object],
    config: BacktestConfig,
    n_forecasts: int,
    warnings: tuple[str, ...],
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
) -> str:
    """Build the walk-forward backtest markdown report."""
    provenance = (
        metadata.get("provenance")
        or metadata.get("data_provenance")
        or metadata.get("source")
        or "unknown"
    )
    close_as_adj = any(
        "close was used as adj_close" in str(warning).lower()
        for warning in metadata.get("warnings", [])
        if isinstance(metadata.get("warnings"), list)
    )
    best_rmse = _best_model_summary(metrics, value_column="rmse")
    best_mae = _best_model_summary(metrics, value_column="mae")
    any_beats = _models_beating_naive(metrics)
    var_vs_naive = _model_vs_naive_summary(metrics, "var")
    spread_vs_var = _compare_models(metrics, "spread_ecm", "var")
    gap_rule_summary = _gap_rule_value_summary(metrics, gap_rule_metrics)
    usefulness = _forecast_usefulness_summary(metrics)
    consistency = _consistency_summary(metrics)
    first_date = str(metadata.get("start") or data_start.strftime("%Y-%m-%d"))
    last_date = str(metadata.get("end") or data_end.strftime("%Y-%m-%d"))

    lines = [
        "# Walk-Forward Backtest Report",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "## Run metadata",
        f"- Data provenance: {metadata.get('source', 'unknown')} / {provenance}",
        f"- Date range evaluated: {first_date} to {last_date}",
        f"- Train window: {config.train_window} trading days",
        f"- Horizon: {config.horizon} trading day(s)",
        f"- Tickers: {', '.join(config.tickers)}",
        f"- Models: {', '.join(config.models)}",
        f"- Forecast dates evaluated: {n_forecasts}",
        "",
        "## Summary",
        f"- Best model by RMSE: {best_rmse}",
        f"- Best model by MAE: {best_mae}",
        f"- Any model beats naive_zero: {any_beats}",
        f"- Does VAR beat naive_zero: {var_vs_naive}",
        f"- Does spread_ecm beat VAR: {spread_vs_var}",
        f"- Does gap_rule add predictive value: {gap_rule_summary}",
        f"- Are forecasts useful or diagnostic only: {usefulness}",
        f"- Are results consistent across {config.tickers[0]} and {config.tickers[1]}: {consistency}",
        "",
        "## Per-ticker metrics",
    ]
    for _, row in metrics.sort_values(["ticker", "model"]).iterrows():
        lines.append(
            f"- {row['ticker']} / {row['model']}: RMSE {row['rmse']:.6f}, "
            f"MAE {row['mae']:.6f}, directional accuracy {row['directional_accuracy']:.3f}, "
            f"corr {_format_optional_float(row['corr_pred_realized'])}, "
            f"RMSE skill vs naive_zero {row['skill_rmse_vs_naive_zero']:.3f}, "
            f"MAE skill vs naive_zero {row['skill_mae_vs_naive_zero']:.3f}, "
            f"failures {int(row['n_failures'])}."
        )

    if not pair_metrics.empty:
        lines.extend(["", "## Pair-level metrics"])
        for _, row in pair_metrics.sort_values("model").iterrows():
            lines.append(
                f"- {row['model']}: pair RMSE {row['pair_rmse']:.6f}, pair MAE {row['pair_mae']:.6f}, "
                f"mean abs realized move {row['mean_abs_realized_move']:.6f}, "
                f"mean abs predicted move {row['mean_abs_predicted_move']:.6f}, "
                f"nonzero predictions {int(row['alert_or_nonzero_prediction_count'])}."
            )

    if not gap_rule_metrics.empty:
        lines.extend(["", "## Gap-rule diagnostics"])
        for _, row in gap_rule_metrics.iterrows():
            lines.append(
                f"- {row['ticker']} on {row['event_type']}: {int(row['n_current_events'])} triggered forecasts, "
                f"{int(row['n_predictions_nonzero'])} nonzero predictions, RMSE {row['rmse']:.6f}, "
                f"MAE {row['mae']:.6f}, directional accuracy {row['directional_accuracy']:.3f}."
            )

    lines.extend(
        [
            "",
            "## Caveats",
            "- This report is descriptive out-of-sample validation, not a trading recommendation.",
            "- Every forecast date uses only information available up to that date.",
            (
                "- Adjusted-close series came from raw close rather than vendor adjusted close."
                if close_as_adj
                else "- Adjusted-close input did not trigger the close-as-adj_close caveat."
            ),
        ]
    )
    for warning in warnings:
        lines.append(f"- Warning: {warning}")
    lines.append("")
    return "\n".join(lines)


def _predict_model(
    *,
    model_name: str,
    train_prices: pd.DataFrame,
    train_returns: pd.DataFrame,
    all_prices: pd.DataFrame,
    raw_pair_frame: pd.DataFrame | None,
    origin_index: int,
    config: BacktestConfig,
) -> dict[str, dict[str, float | int | str]]:
    """Dispatch a single model prediction for the current forecast date."""
    zero_predictions = {ticker: 0.0 for ticker in config.tickers}
    ok_status = {ticker: "ok" for ticker in config.tickers}
    empty_events = {ticker: "" for ticker in config.tickers}
    zero_counts = {ticker: 0 for ticker in config.tickers}

    try:
        if model_name == "naive_zero":
            return {
                "predictions": zero_predictions,
                "status_by_ticker": ok_status,
                "event_type_by_ticker": empty_events,
                "training_events_by_ticker": zero_counts,
            }
        if model_name == "rolling_mean":
            return {
                "predictions": _predict_rolling_mean(
                    train_prices=train_prices,
                    tickers=config.tickers,
                    horizon=config.horizon,
                ),
                "status_by_ticker": ok_status,
                "event_type_by_ticker": empty_events,
                "training_events_by_ticker": zero_counts,
            }
        if model_name == "var":
            return {
                "predictions": _predict_var(
                    train_returns=train_returns,
                    tickers=config.tickers,
                    horizon=config.horizon,
                ),
                "status_by_ticker": ok_status,
                "event_type_by_ticker": empty_events,
                "training_events_by_ticker": zero_counts,
            }
        if model_name == "spread_ecm":
            return {
                "predictions": _predict_spread_ecm(
                    train_prices=train_prices,
                    train_returns=train_returns,
                    tickers=config.tickers,
                    horizon=config.horizon,
                ),
                "status_by_ticker": ok_status,
                "event_type_by_ticker": empty_events,
                "training_events_by_ticker": zero_counts,
            }
        if model_name == "gap_rule":
            return _predict_gap_rule(
                raw_pair_frame=raw_pair_frame,
                all_prices=all_prices,
                origin_index=origin_index,
                config=config,
            )
    except Exception as error:
        failure_status = {
            ticker: f"error:{error.__class__.__name__}" for ticker in config.tickers
        }
        return {
            "predictions": zero_predictions,
            "status_by_ticker": failure_status,
            "event_type_by_ticker": empty_events,
            "training_events_by_ticker": zero_counts,
        }

    raise ValueError(f"Unsupported model: {model_name}")


def _predict_rolling_mean(
    *,
    train_prices: pd.DataFrame,
    tickers: tuple[str, str],
    horizon: int,
) -> dict[str, float]:
    """Predict cumulative horizon returns with the historical training mean."""
    predictions: dict[str, float] = {}
    for ticker in tickers:
        cumulative = _cumulative_return_series(train_prices[ticker], horizon=horizon)
        valid = cumulative.dropna()
        if valid.empty:
            raise ValueError(
                "Not enough history to estimate rolling-mean backtest model."
            )
        predictions[ticker] = float(valid.mean())
    return predictions


def _predict_var(
    *,
    train_returns: pd.DataFrame,
    tickers: tuple[str, str],
    horizon: int,
) -> dict[str, float]:
    """Predict cumulative horizon returns with a VAR over daily returns."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    model = VARReturnModel(maxlags=1, tickers=tickers)
    valid_returns = train_returns.loc[:, [rc1, rc2]].dropna().reset_index(drop=True)
    if len(valid_returns) < 10:
        raise ValueError("Not enough non-null returns to fit VAR.")
    model.fit(valid_returns)

    rolling_history = valid_returns.copy()
    cumulative = {t: 0.0 for t in tickers}
    for _ in range(horizon):
        predicted = model.predict_next_returns(recent_returns=rolling_history)
        for t in tickers:
            cumulative[t] += float(predicted[return_col(t)])
        next_row = pd.DataFrame(
            [{return_col(t): float(predicted[return_col(t)]) for t in tickers}]
        )
        rolling_history = pd.concat([rolling_history, next_row], ignore_index=True)
    return {ticker: cumulative[ticker] for ticker in tickers}


def _predict_spread_ecm(
    *,
    train_prices: pd.DataFrame,
    train_returns: pd.DataFrame,
    tickers: tuple[str, str],
    horizon: int,
) -> dict[str, float]:
    """Predict cumulative returns from spread and one-day returns within the train window."""
    t1, t2 = tickers
    rc1, rc2 = return_col(t1), return_col(t2)
    logs = np.log(train_prices.loc[:, list(tickers)].to_numpy(dtype="float64"))
    leg2 = logs[:, 1]
    leg1 = logs[:, 0]
    design = np.column_stack([np.ones(len(train_prices)), leg2])
    coefficients, _, _, _ = np.linalg.lstsq(design, leg1, rcond=None)
    beta = float(coefficients[1])

    spread = leg1 - beta * leg2
    spread_mean = float(np.mean(spread))
    spread_std = float(np.std(spread, ddof=1))
    latest_spread = float(spread[-1])
    latest_z = (
        0.0
        if spread_std == 0.0 or math.isnan(spread_std)
        else (latest_spread - spread_mean) / spread_std
    )

    features = pd.DataFrame(
        {
            "spread": spread,
            "spread_z": 0.0
            if spread_std == 0.0 or math.isnan(spread_std)
            else (spread - spread_mean) / spread_std,
            rc1: train_returns[rc1].to_numpy(dtype="float64"),
            rc2: train_returns[rc2].to_numpy(dtype="float64"),
        }
    )
    features = features.fillna(0.0)

    predictions: dict[str, float] = {}
    for ticker in tickers:
        target = _cumulative_return_series(train_prices[ticker], horizon=horizon)
        regression_frame = features.copy()
        regression_frame["target"] = target.to_numpy(dtype="float64")
        regression_frame = (
            regression_frame.iloc[:-horizon].dropna().reset_index(drop=True)
        )
        if len(regression_frame) < 20:
            raise ValueError("Not enough training samples to fit spread_ecm.")
        x = regression_frame.loc[:, ["spread", "spread_z", rc1, rc2]].to_numpy()
        x = np.column_stack([np.ones(len(x)), x])
        y = regression_frame["target"].to_numpy(dtype="float64")
        coefs, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
        latest_x = np.array(
            [
                1.0,
                latest_spread,
                latest_z,
                float(train_returns[rc1].iloc[-1])
                if not math.isnan(float(train_returns[rc1].iloc[-1]))
                else 0.0,
                float(train_returns[rc2].iloc[-1])
                if not math.isnan(float(train_returns[rc2].iloc[-1]))
                else 0.0,
            ]
        )
        predictions[ticker] = float(latest_x @ coefs)
    return predictions


def _predict_gap_rule(
    *,
    raw_pair_frame: pd.DataFrame | None,
    all_prices: pd.DataFrame,
    origin_index: int,
    config: BacktestConfig,
) -> dict[str, dict[str, float | int | str]]:
    """Predict follower returns from same-type historical gap events only."""
    zero_predictions = {ticker: 0.0 for ticker in config.tickers}
    zero_counts = {ticker: 0 for ticker in config.tickers}
    empty_events = {ticker: "" for ticker in config.tickers}

    if raw_pair_frame is None:
        return {
            "predictions": zero_predictions,
            "status_by_ticker": {
                ticker: "skipped_missing_raw" for ticker in config.tickers
            },
            "event_type_by_ticker": empty_events,
            "training_events_by_ticker": zero_counts,
        }

    forecast_date = pd.to_datetime(all_prices.loc[origin_index, "date"])
    pair_frame = raw_pair_frame[raw_pair_frame["date"] <= forecast_date].reset_index(
        drop=True
    )
    if pair_frame.empty or pair_frame["date"].iloc[-1] != forecast_date:
        return {
            "predictions": zero_predictions,
            "status_by_ticker": {
                ticker: "date_not_in_raw" for ticker in config.tickers
            },
            "event_type_by_ticker": empty_events,
            "training_events_by_ticker": zero_counts,
        }

    classified = classify_event_flags(
        pair_frame,
        tickers=config.tickers,
        threshold=config.threshold,
        min_abs_pct=config.min_abs_pct,
    )
    current_row = classified.iloc[-1]

    predictions = zero_predictions.copy()
    status_by_ticker = {ticker: "no_current_event" for ticker in config.tickers}
    event_type_by_ticker = empty_events.copy()
    training_counts = zero_counts.copy()

    for follower in config.tickers:
        leader = _other_ticker(config.tickers, follower)
        event_type = _current_gap_event_type(current_row, leader)
        if event_type is None:
            continue
        event_type_by_ticker[follower] = event_type
        historical = _gap_rule_training_events(
            classified=classified,
            follower=follower,
            leader=leader,
            horizon=config.horizon,
            train_window=config.train_window,
            min_events=config.min_events,
        )
        training_counts[follower] = int(len(historical))
        if len(historical) < config.min_events:
            status_by_ticker[follower] = "insufficient_training_events"
            continue
        predictions[follower] = float(historical.mean())
        status_by_ticker[follower] = "ok"

    return {
        "predictions": predictions,
        "status_by_ticker": status_by_ticker,
        "event_type_by_ticker": event_type_by_ticker,
        "training_events_by_ticker": training_counts,
    }


def _gap_rule_training_events(
    *,
    classified: pd.DataFrame,
    follower: str,
    leader: str,
    horizon: int,
    train_window: int,
    min_events: int,
) -> pd.Series:
    """Collect training-window follower returns for the active leader event type."""
    lookback_start = max(0, len(classified) - train_window - 1)
    training = classified.iloc[lookback_start:-1].reset_index(drop=True)
    eligible_max = len(training) - horizon
    if eligible_max <= 0:
        return pd.Series(dtype="float64")

    rows: list[float] = []
    event_type = _current_gap_event_type(classified.iloc[-1], leader)
    if event_type is None:
        return pd.Series(dtype="float64")

    direction = "up" if event_type.endswith("_up") else "down"
    event_column = f"{leader}_gap_{direction}_event"
    for index in range(0, eligible_max):
        if not bool(training.loc[index, event_column]):
            continue
        start_price = float(training.loc[index, f"{follower}_close"])
        target_price = float(training.loc[index + horizon, f"{follower}_close"])
        rows.append(math.log(target_price / start_price))

    if len(rows) < min_events:
        return pd.Series(rows, dtype="float64")
    return pd.Series(rows, dtype="float64")


def _current_gap_event_type(row: pd.Series, leader: str) -> str | None:
    """Return the leader gap-event type at the current forecast date, if any."""
    if bool(row.get(f"{leader}_gap_up_event", False)):
        return f"{leader}_gap_up"
    if bool(row.get(f"{leader}_gap_down_event", False)):
        return f"{leader}_gap_down"
    return None


def _cumulative_return_series(prices: pd.Series, *, horizon: int) -> pd.Series:
    """Compute cumulative log returns from t to t+horizon."""
    shifted = prices.shift(-horizon)
    return np.log(shifted / prices)


def _load_optional_gap_frame(
    *,
    root: Path,
    tickers: tuple[str, str],
    gap_vol_window: int,
) -> tuple[pd.DataFrame | None, tuple[str, ...]]:
    """Load raw gap inputs when available, otherwise return a non-fatal warning."""
    try:
        raw, _ = load_raw_ohlcv(root=root, tickers=tickers)
    except (DataValidationError, FileNotFoundError):
        return None, ("gap_rule skipped because raw OHLCV data was not available.",)
    pair_frame = build_pair_event_frame(
        raw,
        tickers=tickers,
        vol_window=gap_vol_window,
        gap_vol_window=gap_vol_window,
    )
    return pair_frame, ()


def _best_model_summary(metrics: pd.DataFrame, *, value_column: str) -> str:
    """Summarize the best model by a metric averaged across tickers."""
    if metrics.empty:
        return "not available"
    grouped = metrics.groupby("model", sort=True)[value_column].mean().sort_values()
    winner = grouped.index[0]
    return f"{winner} ({value_column}={grouped.iloc[0]:.6f})"


def _models_beating_naive(metrics: pd.DataFrame) -> str:
    """Report whether any model beats naive_zero on RMSE or MAE."""
    better = metrics[
        (metrics["model"] != "naive_zero")
        & (
            (metrics["skill_rmse_vs_naive_zero"] > 0.0)
            | (metrics["skill_mae_vs_naive_zero"] > 0.0)
        )
    ]
    if better.empty:
        return "no"
    models = ", ".join(sorted(better["model"].unique()))
    return f"yes ({models})"


def _model_vs_naive_summary(metrics: pd.DataFrame, model_name: str) -> str:
    """Summarize whether one model beats naive_zero on RMSE or MAE."""
    subset = metrics[metrics["model"] == model_name]
    if subset.empty:
        return "not available"
    beats = subset[
        (subset["skill_rmse_vs_naive_zero"] > 0.0)
        | (subset["skill_mae_vs_naive_zero"] > 0.0)
    ]
    if beats.empty:
        return "no"
    tickers = ", ".join(sorted(beats["ticker"].unique()))
    return f"yes ({tickers})"


def _compare_models(metrics: pd.DataFrame, left: str, right: str) -> str:
    """Compare two models on average RMSE and MAE."""
    left_metrics = metrics[metrics["model"] == left]
    right_metrics = metrics[metrics["model"] == right]
    if left_metrics.empty or right_metrics.empty:
        return "not available"
    left_rmse = float(left_metrics["rmse"].mean())
    right_rmse = float(right_metrics["rmse"].mean())
    left_mae = float(left_metrics["mae"].mean())
    right_mae = float(right_metrics["mae"].mean())
    if left_rmse < right_rmse and left_mae < right_mae:
        return f"yes ({left} beats {right} on average RMSE and MAE)"
    if left_rmse < right_rmse or left_mae < right_mae:
        return f"mixed ({left} improves one metric but not both versus {right})"
    return f"no ({left} does not improve on {right})"


def _gap_rule_value_summary(
    metrics: pd.DataFrame, gap_rule_metrics: pd.DataFrame
) -> str:
    """Describe whether the gap-rule added value."""
    subset = metrics[metrics["model"] == "gap_rule"]
    if subset.empty:
        return "not available"
    if gap_rule_metrics.empty:
        return "no triggered events or insufficient historical events"
    better = subset[
        (subset["skill_rmse_vs_naive_zero"] > 0.0)
        | (subset["skill_mae_vs_naive_zero"] > 0.0)
    ]
    if better.empty:
        return "not on RMSE/MAE versus naive_zero"
    tickers = ", ".join(sorted(better["ticker"].unique()))
    return f"some evidence on {tickers}, but check event counts"


def _forecast_usefulness_summary(metrics: pd.DataFrame) -> str:
    """Convert backtest metrics into a forecast-utility summary."""
    better = metrics[
        (metrics["model"] != "naive_zero")
        & (
            (metrics["skill_rmse_vs_naive_zero"] > 0.0)
            | (metrics["skill_mae_vs_naive_zero"] > 0.0)
        )
    ]
    if better.empty:
        return "diagnostic only; no model beat naive_zero"
    return "some out-of-sample value is present, but use as a statistical diagnostic rather than a rule"


def _consistency_summary(metrics: pd.DataFrame) -> str:
    """Report whether one winner holds across both tickers."""
    if metrics.empty:
        return "not available"
    winners = (
        metrics.sort_values(["ticker", "rmse", "mae"])
        .groupby("ticker", sort=True)["model"]
        .first()
    )
    if winners.nunique() == 1:
        return f"yes ({winners.iloc[0]} is best by RMSE for both tickers)"
    return f"mixed across {' and '.join(winners.index.tolist())}"


def _validate_models(models: tuple[str, ...]) -> tuple[str, ...]:
    """Validate and normalize model identifiers."""
    normalized = tuple(model.lower() for model in models)
    unsupported = sorted(set(normalized).difference(DEFAULT_MODELS))
    if unsupported:
        raise ValueError(f"Unsupported backtest model(s): {', '.join(unsupported)}")
    return normalized


def _validate_backtest_config(config: BacktestConfig) -> None:
    """Validate the user-facing backtest configuration."""
    if config.train_window < 30:
        raise ValueError("train_window must be at least 30 trading days.")
    if config.horizon <= 0:
        raise ValueError("horizon must be a positive integer.")
    if config.min_events <= 0:
        raise ValueError("min_events must be a positive integer.")
    if config.gap_vol_window < 2:
        raise ValueError("gap_vol_window must be at least 2.")


def _validate_price_frame(
    prices: pd.DataFrame,
    tickers: tuple[str, str],
) -> pd.DataFrame:
    """Normalize and validate adjusted-close inputs."""
    required = {"date", *tickers}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(
            f"Prices are missing required columns: {', '.join(sorted(missing))}"
        )
    validated = prices.loc[:, ["date", *tickers]].copy()
    validated["date"] = pd.to_datetime(validated["date"])
    validated = validated.sort_values("date", ignore_index=True)
    if validated["date"].duplicated().any():
        raise ValueError("Adjusted-close input contains duplicate dates.")
    if len(validated) <= 2:
        raise ValueError("Not enough price history for walk-forward backtesting.")
    return validated


def _load_metadata(*, root: Path) -> dict[str, object]:
    """Load processed metadata when present."""
    metadata_path = root / "data" / "processed" / "metadata.json"
    if not metadata_path.exists():
        return {}
    try:
        return json.loads(metadata_path.read_text())
    except json.JSONDecodeError:
        return {}


def _require_prediction_columns(predictions: pd.DataFrame) -> None:
    """Ensure the backtest prediction table has the expected columns."""
    required = {
        "forecast_date",
        "target_date",
        "horizon",
        "model",
        "ticker",
        "predicted_log_return",
        "realized_log_return",
        "error",
        "abs_error",
        "direction_correct",
        "current_event_type",
        "n_training_events",
        "model_status",
    }
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            f"Predictions frame is missing required columns: {', '.join(sorted(missing))}"
        )


def _is_failure_status(status: str) -> bool:
    """Treat explicit errors/skips as failures for summary purposes."""
    return status.startswith("error:") or status == "skipped_missing_raw"


def _safe_correlation(predicted: pd.Series, realized: pd.Series) -> float:
    """Compute correlation only when both vectors vary."""
    if len(predicted) < 2:
        return float("nan")
    if float(predicted.std()) == 0.0 or float(realized.std()) == 0.0:
        return float("nan")
    return float(predicted.corr(realized))


def _sign(value: float) -> int:
    """Map a return value to its sign."""
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def _format_optional_float(value: object) -> str:
    """Format floats while leaving NaN as n/a."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(number):
        return "n/a"
    return f"{number:.3f}"


def _plot_backtest_metric(
    metrics: pd.DataFrame,
    *,
    value_column: str,
    output_path: Path,
    title: str,
    ylabel: str,
    root: Path,
) -> None:
    """Render a simple backtest comparison figure."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    summary = metrics.groupby("model", sort=True)[value_column].mean()
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar(summary.index.tolist(), summary.to_numpy(dtype="float64"), color="#2a6f97")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.set_xlabel("Model")
    axis.tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _plot_cumulative_abs_error(
    *,
    predictions: pd.DataFrame,
    output_path: Path,
    root: Path,
) -> None:
    """Plot cumulative absolute error by model across forecast dates."""
    _configure_matplotlib(root=root)
    import matplotlib.pyplot as plt

    ordered = predictions.sort_values(["forecast_date", "model", "ticker"]).copy()
    figure, axis = plt.subplots(figsize=(9, 4))
    for model, group in ordered.groupby("model", sort=True):
        cumulative = (
            group.groupby("forecast_date", sort=True)["abs_error"].mean().cumsum()
        )
        axis.plot(cumulative.index, cumulative.to_numpy(dtype="float64"), label=model)
    axis.set_title("Cumulative Mean Absolute Error")
    axis.set_ylabel("Cumulative abs error")
    axis.set_xlabel("Forecast date")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _configure_matplotlib(*, root: Path) -> None:
    """Use a repo-local Matplotlib cache and headless backend."""
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")


__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "build_backtest_report",
    "compute_backtest_metrics",
    "compute_gap_rule_metrics",
    "compute_pair_metrics",
    "run_backtest_pipeline",
    "walk_forward_backtest",
]
