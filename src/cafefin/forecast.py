"""Baseline models and latest forecast reporting for pair log returns."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import exp
from pathlib import Path
from statistics import NormalDist

import pandas as pd
from statsmodels.tsa.api import VAR

from cafefin._pair import return_col, serialize_dates, validate_pair, vol_col
from cafefin.features import load_adj_close_prices, run_feature_pipeline

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")
Z80 = NormalDist().inv_cdf(0.90)
Z95 = NormalDist().inv_cdf(0.975)
MIN_INTERVAL_WIDTH = 1e-12


@dataclass
class NaiveZeroModel:
    """Forecast tomorrow's log return as zero for each series."""

    tickers: tuple[str, str] = DEFAULT_TICKERS
    _is_fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, training_returns: pd.DataFrame) -> NaiveZeroModel:
        """Validate and record the training slice."""
        _validate_training_returns(training_returns, self.tickers)
        self._is_fitted = True
        return self

    def predict_next_returns(
        self, recent_returns: pd.DataFrame | None = None
    ) -> pd.Series:
        """Predict zero log returns for the ticker pair."""
        _require_fitted(self._is_fitted, self.__class__.__name__)
        return pd.Series({return_col(t): 0.0 for t in self.tickers}, dtype="float64")


@dataclass
class RollingMeanReturnModel:
    """Forecast tomorrow's log return as the recent mean training return."""

    window: int = 20
    tickers: tuple[str, str] = DEFAULT_TICKERS
    _mean_returns: pd.Series | None = field(default=None, init=False, repr=False)

    def fit(self, training_returns: pd.DataFrame) -> RollingMeanReturnModel:
        """Estimate the trailing mean returns from the training slice only."""
        validated = _validate_training_returns(training_returns, self.tickers)
        if self.window <= 0:
            raise ValueError("window must be a positive integer.")

        trailing = validated.tail(self.window)
        self._mean_returns = trailing.mean()
        return self

    def predict_next_returns(
        self, recent_returns: pd.DataFrame | None = None
    ) -> pd.Series:
        """Predict next-period returns from the fitted trailing mean."""
        _require_fitted(self._mean_returns is not None, self.__class__.__name__)
        assert self._mean_returns is not None
        return self._mean_returns.copy()


@dataclass
class VARReturnModel:
    """Forecast joint log returns with a vector autoregression."""

    maxlags: int = 1
    tickers: tuple[str, str] = DEFAULT_TICKERS
    _fit_result: object | None = field(default=None, init=False, repr=False)
    _training_values: pd.DataFrame | None = field(default=None, init=False, repr=False)

    def fit(self, training_returns: pd.DataFrame) -> VARReturnModel:
        """Fit a VAR on the ordered training return slice only."""
        validated = _validate_training_returns(training_returns, self.tickers)
        if self.maxlags <= 0:
            raise ValueError("maxlags must be a positive integer.")

        model = VAR(validated)
        self._fit_result = model.fit(maxlags=self.maxlags, ic=None, trend="c")
        self._training_values = validated
        return self

    def predict_next_returns(
        self, recent_returns: pd.DataFrame | None = None
    ) -> pd.Series:
        """Forecast one-step-ahead joint log returns."""
        _require_fitted(
            self._fit_result is not None and self._training_values is not None,
            self.__class__.__name__,
        )
        assert self._fit_result is not None
        assert self._training_values is not None

        lag_order = self._fit_result.k_ar
        recent = (
            self._training_values
            if recent_returns is None
            else _validate_training_returns(recent_returns, self.tickers)
        )
        if lag_order <= 0:
            forecast = self._fit_result.forecast(recent.to_numpy()[-1:], steps=1)[0]
        else:
            forecast = self._fit_result.forecast(
                recent.to_numpy()[-lag_order:], steps=1
            )[0]
        t1, t2 = self.tickers
        return pd.Series(
            {return_col(t1): float(forecast[0]), return_col(t2): float(forecast[1])}
        )


@dataclass(frozen=True)
class LatestForecastResult:
    """Summary of the latest forecast artifacts."""

    forecast_path: Path
    report_path: Path
    model_used: str
    data_end_date: pd.Timestamp
    generated_at: str
    data_provenance: str
    forecast_frame: pd.DataFrame


def forecast_next_prices(
    model: object,
    latest_prices: pd.Series,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.Series:
    """Map predicted next log returns into next prices via exp(return)."""
    if not hasattr(model, "predict_next_returns"):
        raise TypeError("model must define predict_next_returns().")

    missing = set(tickers).difference(latest_prices.index)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"latest_prices is missing required values: {missing_list}")

    predicted_returns = model.predict_next_returns()
    return pd.Series(
        {
            t: float(latest_prices[t]) * exp(float(predicted_returns[return_col(t)]))
            for t in tickers
        }
    )


def run_latest_forecast_pipeline(
    *,
    root: str | Path = ".",
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> LatestForecastResult:
    """Generate the latest one-step forecast report from local processed data."""
    root_path = Path(root)
    tickers = validate_pair(tickers)
    prices = load_adj_close_prices(root=root_path, tickers=tickers)
    data_provenance = _load_data_provenance(root=root_path)
    returns, features = _load_or_build_feature_outputs(root=root_path, prices=prices)

    usable_returns = returns.dropna().reset_index(drop=True)
    if usable_returns.empty:
        raise ValueError("Not enough processed history to forecast returns.")

    model_used, model, fallback_reason = _fit_preferred_model(usable_returns, tickers)
    predicted_returns = model.predict_next_returns(recent_returns=usable_returns)
    latest_row = prices.iloc[-1]
    latest_returns = usable_returns.iloc[-1]
    intervals, uncertainty_warnings = _estimate_prediction_intervals(
        model=model,
        predicted_returns=predicted_returns,
        latest_prices=latest_row,
        features=features,
        returns=usable_returns,
        tickers=tickers,
    )

    spread_zscore = _latest_non_null(features, "spread_zscore_60")
    rolling_correlation = (
        _latest_non_null(features, "corr_60")
        or _latest_non_null(features, "corr_20")
        or _latest_non_null(features, "corr_120")
    )
    lead_lag_interpretation = _load_lead_lag_interpretation(root=root_path)
    validation = _load_backtest_validation(root=root_path, current_model=model_used)
    alert_status = _build_alert_status(
        spread_zscore=spread_zscore,
        rolling_correlation=rolling_correlation,
        validation=validation,
        fallback_reason=fallback_reason,
    )

    generated_at = datetime.now(UTC).isoformat()
    forecast_frame = _build_latest_forecast_frame(
        tickers=tickers,
        latest_prices=latest_row,
        latest_returns=latest_returns,
        predicted_returns=predicted_returns,
        intervals=intervals,
        model_used=model_used,
        spread_zscore=spread_zscore,
        rolling_correlation=rolling_correlation,
        lead_lag_interpretation=lead_lag_interpretation,
        alert_status=alert_status,
        data_end_date=pd.to_datetime(latest_row["date"]),
        generated_at=generated_at,
        data_provenance=data_provenance,
        uncertainty_warnings=uncertainty_warnings,
    )

    forecasts_dir = root_path / "outputs" / "forecasts"
    reports_dir = root_path / "outputs" / "reports"
    forecasts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    forecast_path = forecasts_dir / "latest_forecast.csv"
    report_path = reports_dir / "latest_forecast.md"
    serialize_dates(forecast_frame, columns=("data_end_date",)).to_csv(
        forecast_path, index=False
    )
    report_path.write_text(
        build_latest_forecast_report(
            forecast_frame=forecast_frame,
            model_used=model_used,
            generated_at=generated_at,
            data_end_date=pd.to_datetime(latest_row["date"]),
            tickers=tickers,
            spread_zscore=spread_zscore,
            rolling_correlation=rolling_correlation,
            lead_lag_interpretation=lead_lag_interpretation,
            alert_status=alert_status,
            validation=validation,
            data_provenance=data_provenance,
            uncertainty_warnings=uncertainty_warnings,
        )
    )

    return LatestForecastResult(
        forecast_path=forecast_path,
        report_path=report_path,
        model_used=model_used,
        data_end_date=pd.to_datetime(latest_row["date"]),
        generated_at=generated_at,
        data_provenance=data_provenance,
        forecast_frame=forecast_frame,
    )


def build_latest_forecast_report(
    *,
    forecast_frame: pd.DataFrame,
    model_used: str,
    generated_at: str,
    data_end_date: pd.Timestamp,
    tickers: tuple[str, str],
    spread_zscore: float | None,
    rolling_correlation: float | None,
    lead_lag_interpretation: str,
    alert_status: dict[str, str],
    validation: dict[str, object],
    data_provenance: str,
    uncertainty_warnings: dict[str, str | None],
) -> str:
    """Build the markdown latest forecast report."""
    latest_prices_lines = [
        "| Ticker | Latest close | Latest log return |",
        "| --- | ---: | ---: |",
    ]
    forecast_lines = [
        (
            "| Ticker | Predicted log return | Predicted price | "
            "80% interval | 95% interval |"
        ),
        "| --- | ---: | ---: | --- | --- |",
    ]
    for _, row in forecast_frame.iterrows():
        latest_prices_lines.append(
            f"| {row['ticker']} | {row['latest_close']:.6f} | "
            f"{row['latest_log_return']:.6f} |"
        )
        forecast_lines.append(
            f"| {row['ticker']} | {row['predicted_log_return']:.6f} | "
            f"{row['predicted_price']:.6f} | "
            f"[{row['lower_80']:.6f}, {row['upper_80']:.6f}] | "
            f"[{row['lower_95']:.6f}, {row['upper_95']:.6f}] |"
        )

    validation_caveat = validation["message"]
    validation_lines = [
        f"- Best validated model: {validation['best_model']}",
        f"- Current forecast model: {validation['current_model']}",
        (
            f"- Current model beats naive_zero: {validation['current_model_beats_naive_zero']}"
        ),
        (
            f"- Current model RMSE skill vs naive_zero: "
            f"{_format_optional_float(validation['current_model_skill_rmse'])}"
        ),
        (
            f"- Current model MAE skill vs naive_zero: "
            f"{_format_optional_float(validation['current_model_skill_mae'])}"
        ),
        f"- Walk-forward validation: {validation['evidence']}",
    ]
    lines = [
        f"# {'/'.join(tickers)} Latest Forecast",
        "",
        "Generated by cafeFin — Let the market steep while you sip.",
        "",
        "## Run metadata",
        f"- Generated at: {generated_at}",
        f"- Data end date: {data_end_date:%Y-%m-%d}",
        f"- Tickers: {', '.join(tickers)}",
        f"- Model used: {model_used}",
        f"- Data provenance: {data_provenance}",
        "",
        "## Latest prices",
        *latest_prices_lines,
        "",
        "## Forecast",
        *forecast_lines,
        "",
        "## Pair diagnostics",
        f"- Spread z-score: {_format_optional_float(spread_zscore)}",
        f"- Rolling correlation: {_format_optional_float(rolling_correlation)}",
        f"- Lead-lag interpretation: {lead_lag_interpretation}",
        f"- Uncertainty warning: {_format_uncertainty_warnings(uncertainty_warnings)}",
        "",
        "## Alert status",
        f"- Alert: {alert_status['alert']}",
        f"- Severity: {alert_status['severity']}",
        f"- Evidence: {alert_status['evidence']}",
        "",
        "## Validation",
        *validation_lines,
        "",
        "## Caveats",
        "- This is not investment advice.",
        "- Forecasts are based only on historical price/return data.",
        f"- {validation_caveat}",
        "",
    ]
    return "\n".join(lines)


def _load_or_build_feature_outputs(
    *,
    root: Path,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load existing returns/features or regenerate them if missing or stale."""
    processed_dir = root / "data" / "processed"
    returns_path = processed_dir / "returns.csv"
    features_path = processed_dir / "features.csv"
    data_end_date = pd.to_datetime(prices["date"]).max()

    if returns_path.exists() and features_path.exists():
        returns = pd.read_csv(returns_path, parse_dates=["date"])
        features = pd.read_csv(features_path, parse_dates=["date"])
        if (
            not returns.empty
            and not features.empty
            and pd.to_datetime(returns["date"]).max() == data_end_date
            and pd.to_datetime(features["date"]).max() == data_end_date
        ):
            return returns, features

    result = run_feature_pipeline(root=root)
    returns = pd.read_csv(result.returns_path, parse_dates=["date"])
    features = pd.read_csv(result.features_path, parse_dates=["date"])
    return returns, features


def _fit_preferred_model(
    returns: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> tuple[str, object, str | None]:
    """Fit the preferred model on the full available history, with fallback."""
    try:
        model = VARReturnModel(maxlags=1, tickers=tickers)
        model.fit(returns)
        return "var", model, None
    except Exception as error:  # pragma: no cover
        fallback = NaiveZeroModel(tickers=tickers)
        fallback.fit(returns)
        return "naive_zero", fallback, f"VAR unavailable or failed: {error}"


def _estimate_prediction_intervals(
    *,
    model: object,
    predicted_returns: pd.Series,
    latest_prices: pd.Series,
    features: pd.DataFrame,
    returns: pd.DataFrame,
    tickers: tuple[str, str],
) -> tuple[dict[str, dict[str, float | str]], dict[str, str | None]]:
    """Estimate 80% and 95% price intervals from residuals or volatility."""
    residuals = _extract_model_residuals(model)
    intervals: dict[str, dict[str, float | str]] = {}
    warnings: dict[str, str | None] = {}

    for ticker in tickers:
        rc = return_col(ticker)
        predicted_return = float(predicted_returns[rc])
        latest_price = float(latest_prices[ticker])
        residual_column = residuals.get(rc) if residuals is not None else None
        bounds = _estimate_return_bounds(
            ticker=ticker,
            predicted_return=predicted_return,
            residuals=residual_column,
            features=features,
            returns=returns,
        )
        warnings[ticker] = bounds["warning"]  # type: ignore[index]

        lower_80_return = float(bounds["lower_80_return"])
        upper_80_return = float(bounds["upper_80_return"])
        lower_95_return = float(bounds["lower_95_return"])
        upper_95_return = float(bounds["upper_95_return"])
        intervals[ticker] = {
            "lower_80": latest_price * exp(lower_80_return),
            "upper_80": latest_price * exp(upper_80_return),
            "lower_95": latest_price * exp(lower_95_return),
            "upper_95": latest_price * exp(upper_95_return),
            "uncertainty_source": str(bounds["source"]),
        }

    return intervals, warnings


def _estimate_return_bounds(
    *,
    ticker: str,
    predicted_return: float,
    residuals: pd.Series | None,
    features: pd.DataFrame,
    returns: pd.DataFrame,
) -> dict[str, float | str | None]:
    """Estimate prediction bounds in return space."""
    if residuals is not None:
        clean_residuals = residuals.dropna()
        quantile_bounds = _residual_quantile_bounds(
            predicted_return=predicted_return,
            residuals=clean_residuals,
        )
        if quantile_bounds is not None:
            return {
                **quantile_bounds,
                "source": "model_residual_quantiles",
                "warning": None,
            }

    sigma = _fallback_return_sigma(ticker=ticker, features=features, returns=returns)
    if sigma is not None and sigma > 0:
        return {
            "lower_80_return": predicted_return - Z80 * sigma,
            "upper_80_return": predicted_return + Z80 * sigma,
            "lower_95_return": predicted_return - Z95 * sigma,
            "upper_95_return": predicted_return + Z95 * sigma,
            "source": "historical_return_volatility",
            "warning": None,
        }

    return {
        "lower_80_return": predicted_return,
        "upper_80_return": predicted_return,
        "lower_95_return": predicted_return,
        "upper_95_return": predicted_return,
        "source": "no_valid_uncertainty_source",
        "warning": (
            f"Historical volatility was unavailable or zero for {ticker}; "
            "prediction intervals are degenerate."
        ),
    }


def _residual_quantile_bounds(
    *,
    predicted_return: float,
    residuals: pd.Series,
) -> dict[str, float] | None:
    """Estimate return-space bounds from residual quantiles when informative."""
    if len(residuals) < 20:
        return None

    q10 = float(residuals.quantile(0.10))
    q90 = float(residuals.quantile(0.90))
    q025 = float(residuals.quantile(0.025))
    q975 = float(residuals.quantile(0.975))
    if not _is_valid_interval_width(q10, q90):
        return None
    if not _is_valid_interval_width(q025, q975):
        return None

    return {
        "lower_80_return": predicted_return + q10,
        "upper_80_return": predicted_return + q90,
        "lower_95_return": predicted_return + q025,
        "upper_95_return": predicted_return + q975,
    }


def _extract_model_residuals(model: object) -> dict[str, pd.Series] | None:
    """Extract per-series residuals when the fitted model exposes them."""
    if isinstance(model, VARReturnModel) and model._fit_result is not None:  # noqa: SLF001
        residuals = model._fit_result.resid  # noqa: SLF001
        if isinstance(residuals, pd.DataFrame):
            return {column: residuals[column] for column in residuals.columns}
    return None


def _fallback_return_sigma(
    *,
    ticker: str,
    features: pd.DataFrame,
    returns: pd.DataFrame,
) -> float | None:
    """Fallback uncertainty estimate from rolling volatility or recent returns."""
    candidates: list[float] = []
    vc = vol_col(ticker, 20)
    latest_vol = _latest_non_null(features, vc)
    if latest_vol is not None and latest_vol > 0:
        candidates.append(latest_vol)

    rc = return_col(ticker)
    recent_returns = returns[rc].dropna().tail(20)
    rolling_std = recent_returns.rolling(5, min_periods=3).std().dropna()
    if not rolling_std.empty:
        rolling_max = float(rolling_std.max())
        if rolling_max > 0:
            candidates.append(rolling_max)

    recent_std = recent_returns.std()
    if pd.notna(recent_std) and float(recent_std) > 0:
        candidates.append(float(recent_std))

    full_std = returns[rc].dropna().std()
    if pd.notna(full_std) and float(full_std) > 0:
        candidates.append(float(full_std))

    if not candidates:
        return None
    return max(candidates)


def _load_lead_lag_interpretation(*, root: Path) -> str:
    """Load a concise lead-lag interpretation from diagnostics artifacts."""
    report_path = root / "outputs" / "reports" / "diagnostics.md"
    if report_path.exists():
        for line in report_path.read_text().splitlines():
            prefix = "- Lead-lag interpretation:"
            if line.startswith(prefix):
                return line.removeprefix(prefix).strip()

    lagged_path = root / "outputs" / "tables" / "lagged_correlation.csv"
    granger_path = root / "outputs" / "tables" / "granger_tests.csv"
    if not lagged_path.exists() or not granger_path.exists():
        return "Diagnostics not available."

    lagged = pd.read_csv(lagged_path)
    granger = pd.read_csv(granger_path)
    if lagged.empty or granger.empty:
        return "Diagnostics not available."

    strongest = lagged.loc[lagged["correlation"].abs().idxmax()]
    valid_granger = granger.dropna(subset=["p_value"])
    if valid_granger.empty:
        return (
            f"Strongest lagged correlation appears at k={int(strongest['lag'])} "
            f"with corr={strongest['correlation']:.4f}. "
            "Evidence is consistent with lead-lag, not causation."
        )

    best = valid_granger.sort_values(["p_value", "lag"]).iloc[0]
    return (
        f"Strongest lagged correlation appears at k={int(strongest['lag'])} "
        f"with corr={strongest['correlation']:.4f}; best Granger p-value is "
        f"{best['p_value']:.4g} for {best['direction']} at lag {int(best['lag'])}. "
        "This is evidence consistent with lead-lag, not causation."
    )


def _load_backtest_validation(*, root: Path, current_model: str) -> dict[str, object]:
    """Load walk-forward validation evidence when available."""
    metrics_path = root / "outputs" / "tables" / "backtest_metrics_h1.csv"
    if not metrics_path.exists():
        metrics_path = root / "outputs" / "tables" / "backtest_metrics.csv"
    base_caveat = (
        "If the model does not beat naive baselines in walk-forward validation, "
        "use this as a diagnostic signal only."
    )
    if not metrics_path.exists():
        return {
            "available": False,
            "current_model": current_model,
            "best_model": "unknown",
            "current_model_beats_naive_zero": "unknown",
            "current_model_skill_rmse": float("nan"),
            "current_model_skill_mae": float("nan"),
            "message": base_caveat,
            "evidence": "Walk-forward validation artifact not available.",
        }

    metrics = pd.read_csv(metrics_path)
    required = {
        "model",
        "ticker",
        "horizon",
        "rmse",
        "mae",
        "skill_rmse_vs_naive_zero",
        "skill_mae_vs_naive_zero",
    }
    if not required.issubset(metrics.columns):
        return {
            "available": False,
            "current_model": current_model,
            "best_model": "unknown",
            "current_model_beats_naive_zero": "unknown",
            "current_model_skill_rmse": float("nan"),
            "current_model_skill_mae": float("nan"),
            "message": base_caveat,
            "evidence": "Walk-forward validation artifact is incomplete.",
        }

    by_model = metrics.groupby("model", sort=True).agg(
        rmse=("rmse", "mean"),
        mae=("mae", "mean"),
        skill_rmse_vs_naive_zero=("skill_rmse_vs_naive_zero", "mean"),
        skill_mae_vs_naive_zero=("skill_mae_vs_naive_zero", "mean"),
    )
    best_model = by_model.sort_values(["mae", "rmse"]).index[0]
    current_summary = (
        by_model.loc[current_model] if current_model in by_model.index else None
    )
    current_beats = (
        bool(
            float(current_summary["skill_rmse_vs_naive_zero"]) > 0.0
            or float(current_summary["skill_mae_vs_naive_zero"]) > 0.0
        )
        if current_summary is not None
        else "unknown"
    )
    if current_beats is True:
        message = (
            "Walk-forward validation shows the current forecast model beating "
            "naive_zero on at least one error metric, but it remains a historical diagnostic."
        )
    else:
        message = (
            "The current forecast model did not beat naive baselines in "
            "available walk-forward validation, so use this as a diagnostic signal only."
        )
    evidence_parts = [
        f"best average MAE model={best_model}",
        f"best average RMSE model={by_model.sort_values('rmse').index[0]}",
    ]
    if current_summary is not None:
        evidence_parts.append(
            f"{current_model} mean RMSE skill={float(current_summary['skill_rmse_vs_naive_zero']):.3f}"
        )
        evidence_parts.append(
            f"{current_model} mean MAE skill={float(current_summary['skill_mae_vs_naive_zero']):.3f}"
        )
    return {
        "available": True,
        "current_model": current_model,
        "best_model": best_model,
        "current_model_beats_naive_zero": current_beats,
        "current_model_skill_rmse": float(current_summary["skill_rmse_vs_naive_zero"])
        if current_summary is not None
        else float("nan"),
        "current_model_skill_mae": float(current_summary["skill_mae_vs_naive_zero"])
        if current_summary is not None
        else float("nan"),
        "message": message,
        "evidence": "; ".join(evidence_parts),
    }


def _build_alert_status(
    *,
    spread_zscore: float | None,
    rolling_correlation: float | None,
    validation: dict[str, object],
    fallback_reason: str | None,
) -> dict[str, str]:
    """Build a small alert summary without making trading recommendations."""
    evidence: list[str] = []
    severity = "low"
    alert = "No strong statistical alert"

    if spread_zscore is not None:
        evidence.append(f"spread z-score={spread_zscore:.3f}")
        if abs(spread_zscore) >= 2.0:
            alert = "Large pair divergence"
            severity = "high"
        elif abs(spread_zscore) >= 1.0:
            alert = "Moderate pair divergence"
            severity = "medium"

    if rolling_correlation is not None:
        evidence.append(f"rolling correlation={rolling_correlation:.3f}")

    validation_evidence = str(validation["evidence"])
    evidence.append(validation_evidence)
    if validation["current_model_beats_naive_zero"] is False:
        alert = "Diagnostic-only signal"
        if severity == "high":
            severity = "medium"
        elif severity == "medium":
            severity = "low"

    if fallback_reason is not None:
        evidence.append(fallback_reason)
        alert = "Fallback forecast"
        severity = "low"

    return {
        "alert": alert,
        "severity": severity,
        "evidence": "; ".join(evidence),
    }


def _build_latest_forecast_frame(
    *,
    tickers: tuple[str, str],
    latest_prices: pd.Series,
    latest_returns: pd.Series,
    predicted_returns: pd.Series,
    intervals: dict[str, dict[str, float | str]],
    model_used: str,
    spread_zscore: float | None,
    rolling_correlation: float | None,
    lead_lag_interpretation: str,
    alert_status: dict[str, str],
    data_end_date: pd.Timestamp,
    generated_at: str,
    data_provenance: str,
    uncertainty_warnings: dict[str, str | None],
) -> pd.DataFrame:
    """Create the per-ticker latest forecast output table."""
    rows: list[dict[str, object]] = []
    for ticker in tickers:
        rc = return_col(ticker)
        latest_close = float(latest_prices[ticker])
        predicted_log_return = float(predicted_returns[rc])
        predicted_price = latest_close * exp(predicted_log_return)
        ticker_intervals = intervals[ticker]
        rows.append(
            {
                "generated_at": generated_at,
                "data_end_date": data_end_date,
                "data_provenance": data_provenance,
                "model_used": model_used,
                "ticker": ticker,
                "latest_close": latest_close,
                "latest_log_return": float(latest_returns[rc]),
                "predicted_log_return": predicted_log_return,
                "predicted_price": predicted_price,
                "lower_80": float(ticker_intervals["lower_80"]),
                "upper_80": float(ticker_intervals["upper_80"]),
                "lower_95": float(ticker_intervals["lower_95"]),
                "upper_95": float(ticker_intervals["upper_95"]),
                "uncertainty_source": str(ticker_intervals["uncertainty_source"]),
                "uncertainty_warning": uncertainty_warnings[ticker] or "",
                "spread_zscore": spread_zscore,
                "rolling_correlation": rolling_correlation,
                "lead_lag_interpretation": lead_lag_interpretation,
                "alert": alert_status["alert"],
                "severity": alert_status["severity"],
                "evidence": alert_status["evidence"],
            }
        )
    return pd.DataFrame(rows)


def _latest_non_null(frame: pd.DataFrame, column: str) -> float | None:
    """Return the latest non-null value from a feature column, if present."""
    if column not in frame.columns:
        return None
    series = frame[column].dropna()
    if series.empty:
        return None
    return float(series.iloc[-1])


def _load_data_provenance(*, root: Path) -> str:
    """Load processed-data provenance from metadata when available."""
    metadata_path = root / "data" / "processed" / "metadata.json"
    if not metadata_path.exists():
        return "unknown"
    try:
        payload = json.loads(metadata_path.read_text())
    except json.JSONDecodeError:
        return "unknown"

    provenance = (
        payload.get("provenance")
        or payload.get("data_provenance")
        or payload.get("source")
    )
    if not provenance:
        return "unknown"
    return str(provenance)


def _format_optional_float(value: float | None) -> str:
    """Render an optional float for markdown output."""
    if value is None:
        return "Not available"
    return f"{value:.6f}"


def _format_uncertainty_warnings(warnings: dict[str, str | None]) -> str:
    """Render ticker-level uncertainty warnings for markdown output."""
    messages = [message for message in warnings.values() if message]
    if not messages:
        return "None"
    return " | ".join(messages)


def _is_valid_interval_width(lower: float, upper: float) -> bool:
    """Return whether an interval width is finite and nonzero."""
    if pd.isna(lower) or pd.isna(upper):
        return False
    return (upper - lower) > MIN_INTERVAL_WIDTH


def _validate_training_returns(
    training_returns: pd.DataFrame,
    tickers: tuple[str, str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Validate and normalize ordered training returns."""
    required = tuple(return_col(t) for t in tickers)
    missing_columns = set(required).difference(training_returns.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Training returns are missing required columns: {missing}")

    validated = training_returns.loc[:, list(required)].copy()
    validated = validated.dropna().reset_index(drop=True)
    if validated.empty:
        raise ValueError("Training returns contain no usable observations.")
    return validated


def _require_fitted(is_fitted: bool, model_name: str) -> None:
    """Raise a clear error if prediction is attempted before fitting."""
    if not is_fitted:
        raise ValueError(f"{model_name} must be fitted before prediction.")


__all__ = [
    "LatestForecastResult",
    "NaiveZeroModel",
    "RollingMeanReturnModel",
    "VARReturnModel",
    "build_latest_forecast_report",
    "forecast_next_prices",
    "run_latest_forecast_pipeline",
]
