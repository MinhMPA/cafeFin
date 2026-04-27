"""Tests for spread mean-reversion study."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.spread_study import (
    build_spread_episode_summary,
    build_spread_event_table,
    build_spread_frame,
    run_spread_study_pipeline,
)


def test_cointegrated_pair_shows_mean_reversion_in_spread_study(tmp_path: Path) -> None:
    """A mean-reverting spread should produce sign-consistent forward spread changes."""
    root = tmp_path
    prices = make_cointegrated_mean_reverting_prices(periods=520)
    _write_spread_inputs(root, prices)

    result = run_spread_study_pipeline(
        root=root,
        tickers=("VHM", "VIC"),
        beta_mode="static_full_sample",
        z_entry=2.0,
        z_window=60,
        horizons=(5, 10, 20),
        non_overlap=False,
    )
    summary = pd.read_csv(result.summary_path)

    high = summary.loc[
        (summary["event_type"] == "high_spread") & (summary["horizon"] == 10)
    ].iloc[0]
    low = summary.loc[
        (summary["event_type"] == "low_spread") & (summary["horizon"] == 10)
    ].iloc[0]

    assert high["mean_future_spread_change"] < 0.0
    assert low["mean_future_spread_change"] > 0.0
    assert high["hit_rate_reversion"] > 0.55
    assert low["hit_rate_reversion"] >= 0.55


def test_random_pair_report_stays_cautious(tmp_path: Path) -> None:
    """Independent random walks should not imply robust forward-valid reversion."""
    root = tmp_path
    prices = make_random_pair_prices(periods=520)
    _write_spread_inputs(root, prices)

    result = run_spread_study_pipeline(
        root=root,
        tickers=("VHM", "VIC"),
        beta_mode="rolling",
        beta_window=120,
        z_entry=2.0,
        z_window=60,
        horizons=(5, 10, 20),
        non_overlap=True,
    )
    report = result.report_path.read_text().lower()

    assert "not robust" in report or "mostly weak" in report or "mixed" in report


def test_rolling_beta_uses_only_prior_data() -> None:
    """Rolling beta_t should be estimated from data ending at t-1 only."""
    prices = make_cointegrated_mean_reverting_prices(periods=320)

    baseline = build_spread_frame(
        prices,
        tickers=("VHM", "VIC"),
        beta_mode="rolling",
        beta_window=60,
        min_beta_obs=40,
        z_window=40,
    )

    mutated = prices.copy()
    cutoff = pd.Timestamp("2024-10-01")
    mutated.loc[mutated["date"] >= cutoff, "VHM"] *= 1.40
    mutated.loc[mutated["date"] >= cutoff, "VIC"] *= 0.75
    perturbed = build_spread_frame(
        mutated,
        tickers=("VHM", "VIC"),
        beta_mode="rolling",
        beta_window=60,
        min_beta_obs=40,
        z_window=40,
    )

    mask = baseline["date"] <= cutoff
    pd.testing.assert_series_equal(
        baseline.loc[mask, "beta"].reset_index(drop=True),
        perturbed.loc[mask, "beta"].reset_index(drop=True),
        check_names=False,
    )


def test_expanding_beta_uses_only_prior_data() -> None:
    """Expanding beta_t should not change from future-only perturbations."""
    prices = make_cointegrated_mean_reverting_prices(periods=320)

    baseline = build_spread_frame(
        prices,
        tickers=("VHM", "VIC"),
        beta_mode="expanding",
        min_beta_obs=60,
        z_window=40,
    )

    mutated = prices.copy()
    cutoff = pd.Timestamp("2024-10-01")
    mutated.loc[mutated["date"] > cutoff, "VHM"] *= 0.60
    mutated.loc[mutated["date"] > cutoff, "VIC"] *= 1.35
    perturbed = build_spread_frame(
        mutated,
        tickers=("VHM", "VIC"),
        beta_mode="expanding",
        min_beta_obs=60,
        z_window=40,
    )

    mask = baseline["date"] <= cutoff
    pd.testing.assert_series_equal(
        baseline.loc[mask, "beta"].reset_index(drop=True),
        perturbed.loc[mask, "beta"].reset_index(drop=True),
        check_names=False,
    )


def test_zscore_uses_only_prior_spread_values() -> None:
    """Spread z-score should be based on a lagged rolling mean and std."""
    prices = make_cointegrated_mean_reverting_prices(periods=220)
    frame = build_spread_frame(
        prices,
        tickers=("VHM", "VIC"),
        beta_mode="static_full_sample",
        z_window=40,
    )
    index = 80
    past = frame["spread"].iloc[index - 40 : index]
    expected = (frame.loc[index, "spread"] - past.mean()) / past.std()
    assert frame.loc[index, "spread_zscore"] == pytest_approx(expected)


def test_non_overlap_reduces_clustered_event_count() -> None:
    """Non-overlap should reduce event count on clustered spread episodes."""
    prices = make_clustered_event_prices(periods=420)
    frame = build_spread_frame(
        prices,
        tickers=("VHM", "VIC"),
        beta_mode="static_full_sample",
        z_window=40,
    )
    overlap = build_spread_event_table(
        frame,
        horizons=(5, 10, 20),
        z_entry=1.5,
        z_exit=0.5,
        non_overlap=False,
    )
    non_overlap = build_spread_event_table(
        frame,
        horizons=(5, 10, 20),
        z_entry=1.5,
        z_exit=0.5,
        non_overlap=True,
    )

    assert non_overlap["episode_id"].nunique() <= overlap["episode_id"].nunique()
    assert len(non_overlap) <= len(overlap)


def test_static_report_is_marked_descriptive_only(tmp_path: Path) -> None:
    """Static full-sample beta must be labeled descriptive only."""
    root = tmp_path
    prices = make_cointegrated_mean_reverting_prices(periods=360)
    _write_spread_inputs(root, prices)

    result = run_spread_study_pipeline(root=root, beta_mode="static_full_sample")
    report = result.report_path.read_text().lower()

    assert "descriptive" in report
    assert "forward-valid" not in report


def test_expanding_report_is_marked_forward_valid(tmp_path: Path) -> None:
    """Expanding beta should be labeled as a forward-valid construction."""
    root = tmp_path
    prices = make_cointegrated_mean_reverting_prices(periods=420)
    _write_spread_inputs(root, prices)

    result = run_spread_study_pipeline(
        root=root,
        beta_mode="expanding",
        min_beta_obs=60,
        non_overlap=True,
        horizons=(5, 10, 20, 60),
    )
    report = result.report_path.read_text().lower()

    assert "forward-valid" in report
    assert "non-overlap" in report


def test_mode_specific_outputs_and_episode_table_are_generated(tmp_path: Path) -> None:
    """Pipeline should write generic and mode-specific outputs plus episodes table."""
    root = tmp_path
    prices = make_cointegrated_mean_reverting_prices(periods=420)
    _write_spread_inputs(root, prices)

    result = run_spread_study_pipeline(
        root=root,
        beta_mode="rolling",
        beta_window=120,
        min_beta_obs=60,
        non_overlap=True,
        horizons=(5, 10, 20),
    )

    assert result.summary_path.exists()
    assert result.mode_summary_path.exists()
    assert result.events_path.exists()
    assert result.episodes_path.exists()
    assert result.report_path.exists()
    assert result.mode_report_path.exists()

    episodes = pd.read_csv(result.episodes_path)
    assert {
        "event_type",
        "horizon",
        "n_episodes",
        "average_episode_length",
        "fraction_reverted_by_horizon",
    }.issubset(episodes.columns)


def test_spread_event_table_contains_forward_metrics() -> None:
    """Event rows should include forward spread and hedge-adjusted return fields."""
    prices = make_cointegrated_mean_reverting_prices(periods=300)
    spread_frame = build_spread_frame(
        prices,
        tickers=("VHM", "VIC"),
        beta_mode="static_full_sample",
        z_window=60,
    )
    events = build_spread_event_table(
        spread_frame,
        horizons=(1, 5, 10),
        z_entry=2.0,
        z_exit=0.5,
        non_overlap=False,
    )
    episodes = build_spread_episode_summary(events, horizons=(1, 5, 10))

    assert {
        "future_spread_change",
        "hedge_adjusted_relative_return",
        "same_direction_reversion_hit",
        "time_to_cross_z_exit",
        "widens_further_before_reverting",
        "episode_id",
    }.issubset(events.columns)
    assert not episodes.empty


def make_cointegrated_mean_reverting_prices(periods: int = 420) -> pd.DataFrame:
    """Create a cointegrated pair with a noisy mean-reverting spread."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-02", periods=periods, freq="B")
    vic_returns = rng.normal(0.0006, 0.012, periods)
    log_vic = np.cumsum(vic_returns) + math.log(80.0)

    spread = np.zeros(periods, dtype="float64")
    for index in range(1, periods):
        shock = rng.normal(0.0, 0.03)
        if index % 70 == 0:
            shock += 0.12
        if index % 95 == 0:
            shock -= 0.12
        spread[index] = 0.82 * spread[index - 1] + shock

    beta = 0.75
    log_vhm = beta * log_vic + spread + 0.65
    return pd.DataFrame(
        {
            "date": dates,
            "VHM": np.exp(log_vhm),
            "VIC": np.exp(log_vic),
        }
    )


def make_random_pair_prices(periods: int = 420) -> pd.DataFrame:
    """Create two independent random-walk price series."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-02", periods=periods, freq="B")
    vhm_returns = rng.normal(0.0005, 0.015, periods)
    vic_returns = rng.normal(0.0005, 0.015, periods)
    return pd.DataFrame(
        {
            "date": dates,
            "VHM": 100.0 * np.exp(np.cumsum(vhm_returns)),
            "VIC": 80.0 * np.exp(np.cumsum(vic_returns)),
        }
    )


def make_clustered_event_prices(periods: int = 420) -> pd.DataFrame:
    """Create clustered spread episodes for non-overlap tests."""
    dates = pd.date_range("2024-01-02", periods=periods, freq="B")
    vic_log = np.cumsum(np.full(periods, 0.0005)) + math.log(80.0)
    spread = np.zeros(periods)
    for start in (80, 180, 280):
        for offset in range(8):
            if start + offset < periods:
                spread[start + offset] = 0.18 - 0.01 * offset
        for offset in range(8, 20):
            if start + offset < periods:
                spread[start + offset] = max(0.0, 0.10 - 0.01 * (offset - 8))
    log_vhm = 0.7 * vic_log + spread + 0.5
    return pd.DataFrame({"date": dates, "VHM": np.exp(log_vhm), "VIC": np.exp(vic_log)})


def _write_spread_inputs(root: Path, prices: pd.DataFrame) -> None:
    """Write processed prices and metadata for spread-study tests."""
    processed_dir = root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    prices.to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        json.dumps({"source": "vnstock", "provenance": "vnstock", "warnings": []})
    )


def pytest_approx(value: float) -> object:
    """Local helper to keep tests readable without importing pytest globally."""
    import pytest

    return pytest.approx(value)
