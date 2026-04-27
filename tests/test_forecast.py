"""Tests for baseline and VAR forecasting models."""

from __future__ import annotations

import math

import pandas as pd

from cafefin.forecast import (
    NaiveZeroModel,
    RollingMeanReturnModel,
    VARReturnModel,
    forecast_next_prices,
)


def make_return_frame() -> pd.DataFrame:
    """Create a small return frame for baseline model checks."""
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=6, freq="D"),
            "ret_vhm": [0.01, 0.02, -0.01, 0.03, 0.02, -0.02],
            "ret_vic": [0.00, 0.01, 0.01, 0.02, -0.01, 0.00],
        }
    )


def make_price_series() -> pd.Series:
    """Create the latest prices aligned to the return frame."""
    return pd.Series({"VHM": 125.0, "VIC": 82.0})


def make_lead_lag_returns(periods: int = 160) -> pd.DataFrame:
    """Create synthetic returns where VIC leads VHM by one day."""
    vic = []
    for index in range(periods):
        vic.append(0.002 + 0.0008 * math.sin(index / 4.0) + 0.0004 * ((index % 3) - 1))

    vhm = [0.0]
    for index in range(1, periods):
        vhm.append(0.0005 + 0.65 * vic[index - 1] + 0.1 * vhm[index - 1])

    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-02", periods=periods, freq="D"),
            "ret_vhm": vhm,
            "ret_vic": vic,
        }
    )


def test_naive_zero_model_predicts_zero_log_returns() -> None:
    """Naive zero should forecast zero log return for both series."""
    model = NaiveZeroModel()
    training = make_return_frame()

    model.fit(training)
    prediction = model.predict_next_returns()

    assert prediction["ret_vhm"] == 0.0
    assert prediction["ret_vic"] == 0.0


def test_rolling_mean_model_uses_recent_mean_return() -> None:
    """Rolling mean should average the most recent training returns only."""
    model = RollingMeanReturnModel(window=3)
    training = make_return_frame()

    model.fit(training)
    prediction = model.predict_next_returns()

    assert prediction["ret_vhm"] == pytest_approx((0.03 + 0.02 + (-0.02)) / 3.0)
    assert prediction["ret_vic"] == pytest_approx((0.02 + (-0.01) + 0.00) / 3.0)


def test_price_reconstruction_uses_exponential_return_mapping() -> None:
    """Next prices should be reconstructed from log-return forecasts."""
    model = RollingMeanReturnModel(window=2)
    training = make_return_frame()
    latest_prices = make_price_series()

    model.fit(training)
    next_prices = forecast_next_prices(model, latest_prices)
    prediction = model.predict_next_returns()

    assert next_prices["VHM"] == pytest_approx(
        latest_prices["VHM"] * math.exp(prediction["ret_vhm"])
    )
    assert next_prices["VIC"] == pytest_approx(
        latest_prices["VIC"] * math.exp(prediction["ret_vic"])
    )


def test_var_model_uses_only_training_data() -> None:
    """Fitting should not depend on future observations outside the training slice."""
    returns = make_lead_lag_returns()
    training = returns.iloc[:120].reset_index(drop=True)
    future = returns.iloc[120:].reset_index(drop=True)
    contaminated = training.copy()
    contaminated.loc[contaminated.index[-1], "ret_vhm"] = future.loc[0, "ret_vhm"] + 5.0

    clean_model = VARReturnModel(maxlags=1)
    dirty_model = VARReturnModel(maxlags=1)

    clean_model.fit(training)
    dirty_model.fit(contaminated)

    clean_prediction = clean_model.predict_next_returns()
    dirty_prediction = dirty_model.predict_next_returns()

    assert abs(clean_prediction["ret_vhm"] - dirty_prediction["ret_vhm"]) > 1e-5


def test_var_model_improves_on_naive_when_one_series_leads_another() -> None:
    """VAR should exploit cross-series structure on synthetic lead-lag data."""
    returns = make_lead_lag_returns()
    training = returns.iloc[:140].reset_index(drop=True)
    test_target = returns.iloc[140]

    naive_model = NaiveZeroModel()
    var_model = VARReturnModel(maxlags=1)

    naive_model.fit(training)
    var_model.fit(training)

    naive_prediction = naive_model.predict_next_returns()
    var_prediction = var_model.predict_next_returns()

    naive_error = abs(test_target["ret_vhm"] - naive_prediction["ret_vhm"])
    var_error = abs(test_target["ret_vhm"] - var_prediction["ret_vhm"])

    assert var_error < naive_error


def pytest_approx(value: float) -> object:
    """Small local helper to keep tests readable without importing pytest."""
    import pytest

    return pytest.approx(value)
