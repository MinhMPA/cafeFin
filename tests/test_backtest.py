"""Tests for walk-forward backtesting."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.backtest import (
    BacktestConfig,
    BacktestResult,
    compute_backtest_metrics,
    compute_gap_rule_metrics,
    run_backtest_pipeline,
    walk_forward_backtest,
)
from cafefin.forecast import run_latest_forecast_pipeline


def test_walk_forward_backtest_does_not_leak_future_prices() -> None:
    """Predictions before a cutoff should not change when later prices are edited."""
    prices = make_lead_lag_prices(periods=260)
    config = BacktestConfig(
        train_window=80,
        horizon=1,
        models=("rolling_mean", "var", "spread_ecm"),
    )

    baseline = walk_forward_backtest(prices=prices, config=config, raw_pair_frame=None)

    mutated = prices.copy()
    cutoff = pd.Timestamp("2024-07-15")
    mutated.loc[mutated["date"] >= cutoff, "VHM"] *= 1.25
    mutated.loc[mutated["date"] >= cutoff, "VIC"] *= 0.80
    perturbed = walk_forward_backtest(
        prices=mutated,
        config=config,
        raw_pair_frame=None,
    )

    comparable = baseline["forecast_date"] < cutoff
    left = baseline.loc[comparable].reset_index(drop=True)
    right = perturbed.loc[comparable].reset_index(drop=True)
    pd.testing.assert_series_equal(
        left["predicted_log_return"], right["predicted_log_return"]
    )


def test_naive_zero_is_hard_to_beat_on_random_walk_data() -> None:
    """On a near-random walk, naive_zero should remain the best RMSE model."""
    prices = make_random_walk_prices(periods=260)
    config = BacktestConfig(
        train_window=100,
        horizon=1,
        models=("naive_zero", "rolling_mean", "var", "spread_ecm"),
    )

    predictions = walk_forward_backtest(
        prices=prices, config=config, raw_pair_frame=None
    )
    metrics = compute_backtest_metrics(predictions)
    non_naive = metrics[metrics["model"] != "naive_zero"]
    best_skill = float(non_naive["skill_rmse_vs_naive_zero"].max())

    assert best_skill < 0.015


def test_var_improves_over_naive_zero_on_synthetic_lead_lag_data() -> None:
    """VAR should beat naive_zero on VHM when VIC leads VHM."""
    prices = make_lead_lag_prices(periods=320)
    config = BacktestConfig(
        train_window=100,
        horizon=1,
        models=("naive_zero", "rolling_mean", "var"),
    )

    predictions = walk_forward_backtest(
        prices=prices, config=config, raw_pair_frame=None
    )
    metrics = compute_backtest_metrics(predictions)
    vhm = metrics[metrics["ticker"] == "VHM"].set_index("model")

    assert vhm.loc["var", "rmse"] < vhm.loc["naive_zero", "rmse"]
    assert vhm.loc["var", "skill_rmse_vs_naive_zero"] > 0.0


def test_spread_ecm_beats_var_on_cointegrated_pair_data() -> None:
    """A cointegrated synthetic pair should favor spread_ecm on pair MAE."""
    prices = make_cointegrated_prices(periods=320)
    config = BacktestConfig(
        train_window=120,
        horizon=5,
        models=("naive_zero", "var", "spread_ecm"),
    )

    predictions = walk_forward_backtest(
        prices=prices, config=config, raw_pair_frame=None
    )
    metrics = compute_backtest_metrics(predictions)
    vhm = metrics[metrics["ticker"] == "VHM"].set_index("model")
    average_mae = metrics.groupby("model", sort=True)["mae"].mean()

    assert vhm.loc["spread_ecm", "mae"] < vhm.loc["var", "mae"]
    assert average_mae["spread_ecm"] < average_mae["naive_zero"]


def test_gap_rule_uses_training_events_and_can_improve_on_triggered_rows() -> None:
    """Gap-rule should learn from repeated leader gaps when enough events exist."""
    prices, raw = make_gap_effect_dataset(periods=320)
    config = BacktestConfig(
        train_window=120,
        horizon=1,
        models=("naive_zero", "gap_rule"),
        min_events=5,
    )
    pair_frame = _build_pair_frame_for_test(raw)

    predictions = walk_forward_backtest(
        prices=prices, config=config, raw_pair_frame=pair_frame
    )
    triggered = predictions[
        (predictions["ticker"] == "VIC")
        & (predictions["current_event_type"] == "VHM_gap_up")
    ].copy()

    assert not triggered.empty
    gap_rule = triggered[triggered["model"] == "gap_rule"]
    naive = predictions[
        (predictions["ticker"] == "VIC")
        & (predictions["model"] == "naive_zero")
        & (predictions["forecast_date"].isin(gap_rule["forecast_date"]))
    ]
    assert gap_rule["predicted_log_return"].abs().max() > 0.0
    assert gap_rule["abs_error"].mean() < naive["abs_error"].mean()

    gap_metrics = compute_gap_rule_metrics(predictions)
    vic_gap = gap_metrics[
        (gap_metrics["ticker"] == "VIC") & (gap_metrics["event_type"] == "VHM_gap_up")
    ]
    assert not vic_gap.empty
    assert int(vic_gap["n_current_events"].iloc[0]) >= 5


def test_gap_rule_falls_back_to_zero_when_training_events_are_insufficient() -> None:
    """Gap-rule should not emit directional forecasts without enough matching history."""
    prices, raw = make_gap_effect_dataset(periods=140, event_stride=50)
    config = BacktestConfig(
        train_window=80,
        horizon=1,
        models=("gap_rule",),
        min_events=10,
    )
    pair_frame = _build_pair_frame_for_test(raw)

    predictions = walk_forward_backtest(
        prices=prices, config=config, raw_pair_frame=pair_frame
    )
    insufficient = predictions[
        predictions["model_status"] == "insufficient_training_events"
    ]

    assert not insufficient.empty
    assert (insufficient["predicted_log_return"] == 0.0).all()


def test_run_backtest_pipeline_writes_expected_outputs_and_forecast_reads_validation(
    tmp_path: Path,
) -> None:
    """Pipeline should persist all requested artifacts and forecast should use them."""
    root = tmp_path
    prices, raw = make_gap_effect_dataset(periods=320)
    _write_processed_inputs(root, prices)
    _write_raw_inputs(root, raw)

    result_h1 = run_backtest_pipeline(
        root=root,
        tickers=("VHM", "VIC"),
        train_window=120,
        horizon=1,
        models=("naive_zero", "rolling_mean", "var", "spread_ecm", "gap_rule"),
        min_events=5,
    )
    result_h5 = run_backtest_pipeline(
        root=root,
        tickers=("VHM", "VIC"),
        train_window=120,
        horizon=5,
        models=("naive_zero", "rolling_mean", "var", "spread_ecm", "gap_rule"),
        min_events=5,
    )

    assert isinstance(result_h1, BacktestResult)
    assert result_h1.predictions_path.exists()
    assert result_h1.metrics_path.exists()
    assert result_h1.pair_metrics_path.exists()
    assert result_h1.gap_rule_metrics_path.exists()
    assert result_h1.report_path.exists()
    assert (root / "outputs" / "tables" / "backtest_metrics_h1.csv").exists()
    assert (root / "outputs" / "tables" / "backtest_metrics_h5.csv").exists()
    assert result_h5.horizon == 5

    metrics = pd.read_csv(result_h1.metrics_path)
    assert {
        "model",
        "ticker",
        "horizon",
        "rmse",
        "mae",
        "skill_rmse_vs_naive_zero",
        "skill_mae_vs_naive_zero",
        "n_failures",
        "model_status",
    }.issubset(metrics.columns)

    report = result_h1.report_path.read_text().lower()
    assert "walk-forward backtest report" in report
    assert "does var beat naive_zero" in report
    assert "does gap_rule add predictive value" in report

    forecast = run_latest_forecast_pipeline(root=root, tickers=("VHM", "VIC"))
    forecast_text = forecast.report_path.read_text().lower()
    assert "best validated model" in forecast_text
    assert "current forecast model" in forecast_text
    assert "walk-forward validation" in forecast_text


def make_random_walk_prices(periods: int = 260) -> pd.DataFrame:
    """Create a deterministic random-walk-like price pair."""
    rng = np.random.default_rng(7)
    vic_returns = rng.normal(0.0, 0.01, periods)
    vhm_returns = rng.normal(0.0, 0.01, periods)
    return _returns_to_prices(vhm_returns=vhm_returns, vic_returns=vic_returns)


def make_lead_lag_prices(periods: int = 260) -> pd.DataFrame:
    """Create prices where VIC leads VHM by one day."""
    vic_returns = np.array(
        [
            0.0012 + 0.0035 * math.sin(index / 6.0) + 0.0010 * ((index % 4) - 1.5)
            for index in range(periods)
        ],
        dtype="float64",
    )
    vhm_returns = np.zeros(periods, dtype="float64")
    for index in range(1, periods):
        vhm_returns[index] = (
            0.0002 + 0.70 * vic_returns[index - 1] + 0.10 * vhm_returns[index - 1]
        )
    return _returns_to_prices(vhm_returns=vhm_returns, vic_returns=vic_returns)


def make_cointegrated_prices(periods: int = 320) -> pd.DataFrame:
    """Create a cointegrated pair where spread reversion matters."""
    rng = np.random.default_rng(11)
    vic_returns = rng.normal(0.0006, 0.010, periods)
    log_vic = np.cumsum(vic_returns) + math.log(80.0)
    spread = np.zeros(periods, dtype="float64")
    for index in range(1, periods):
        spread[index] = -0.75 * spread[index - 1] + rng.normal(0.0, 0.012)
    log_vhm = 0.80 * log_vic + spread + 0.50
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-02", periods=periods, freq="B"),
            "VHM": np.exp(log_vhm),
            "VIC": np.exp(log_vic),
        }
    )


def make_gap_effect_dataset(
    periods: int = 320,
    event_stride: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create raw OHLCV where VHM gap-ups tend to lift VIC the next day."""
    rng = np.random.default_rng(21)
    dates = pd.date_range("2023-01-02", periods=periods, freq="B")

    vhm_close = [100.0]
    vic_close = [80.0]
    vhm_open = [100.0]
    vic_open = [80.0]

    event_days = set(range(70, periods - 2, event_stride))
    for index in range(1, periods):
        vhm_prev = vhm_close[-1]
        vic_prev = vic_close[-1]
        vhm_gap = 0.04 if index in event_days else rng.normal(0.0, 0.003)
        vic_gap = rng.normal(0.0, 0.003)
        vhm_open.append(vhm_prev * math.exp(vhm_gap))
        vic_open.append(vic_prev * math.exp(vic_gap))

        vhm_intraday = rng.normal(0.0004, 0.006)
        vic_intraday = rng.normal(0.0002, 0.005)
        if (index - 1) in event_days:
            vic_intraday += 0.018

        vhm_close.append(vhm_open[-1] * math.exp(vhm_intraday))
        vic_close.append(vic_open[-1] * math.exp(vic_intraday))

    prices = pd.DataFrame({"date": dates, "VHM": vhm_close, "VIC": vic_close})
    raw_rows: list[dict[str, object]] = []
    for ticker, opens, closes in (
        ("VHM", vhm_open, vhm_close),
        ("VIC", vic_open, vic_close),
    ):
        for date, open_price, close_price in zip(dates, opens, closes, strict=True):
            high = max(open_price, close_price) * 1.01
            low = min(open_price, close_price) * 0.99
            raw_rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": open_price,
                    "high": high,
                    "low": low,
                    "close": close_price,
                    "adj_close": close_price,
                    "volume": 1_000_000,
                    "source": "vnstock",
                    "vendor_symbol": ticker,
                }
            )
    raw = pd.DataFrame(raw_rows)
    return prices, raw


def _returns_to_prices(
    *,
    vhm_returns: np.ndarray,
    vic_returns: np.ndarray,
) -> pd.DataFrame:
    """Convert synthetic returns into adjusted-close prices."""
    vic_prices = [80.0]
    vhm_prices = [100.0]
    for index in range(1, len(vhm_returns)):
        vic_prices.append(vic_prices[-1] * math.exp(float(vic_returns[index])))
        vhm_prices.append(vhm_prices[-1] * math.exp(float(vhm_returns[index])))
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-02", periods=len(vhm_returns), freq="B"),
            "VHM": vhm_prices,
            "VIC": vic_prices,
        }
    )


def _build_pair_frame_for_test(raw: pd.DataFrame) -> pd.DataFrame:
    """Build the raw pair frame used by the gap-rule tests."""
    from cafefin.gap_study import build_pair_event_frame

    return build_pair_event_frame(raw, tickers=("VHM", "VIC"))


def _write_processed_inputs(root: Path, prices: pd.DataFrame) -> None:
    """Write processed prices and metadata for an end-to-end backtest."""
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    prices.to_csv(processed_dir / "adj_close.csv", index=False)
    metadata = {
        "source": "vnstock",
        "provenance": "vnstock",
        "tickers": ["VHM", "VIC"],
        "vendor_symbols": {"VHM": "VHM", "VIC": "VIC"},
        "start": str(pd.to_datetime(prices["date"]).min().date()),
        "end": str(pd.to_datetime(prices["date"]).max().date()),
        "warnings": [
            "close was used as adj_close for VHM because vnstock did not provide adjusted close.",
            "close was used as adj_close for VIC because vnstock did not provide adjusted close.",
        ],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata))


def _write_raw_inputs(root: Path, raw: pd.DataFrame) -> None:
    """Write raw OHLCV data for the gap-rule model."""
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_dir / "vnstock_prices.csv", index=False)
