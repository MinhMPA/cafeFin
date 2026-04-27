"""Tests for gap-event study and threshold classification."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cafefin.diagnostics import DataValidationError
from cafefin.gap_study import (
    build_pair_event_frame,
    build_return_threshold_sensitivity,
    classify_event_flags,
    load_raw_ohlcv,
    run_gap_study_pipeline,
)


def make_raw_ohlcv_with_gap_effect(periods: int = 220) -> pd.DataFrame:
    """Create synthetic raw OHLCV where VHM gap-up tends to precede VIC D+3 strength."""
    dates = pd.date_range("2024-01-02", periods=periods, freq="B")
    rows: list[dict[str, object]] = []
    vhm_close_prev = 100.0
    vic_close_prev = 90.0
    vhm_event_indices = {70, 110, 150, 190}

    for index, date in enumerate(dates):
        vhm_gap_pct = 0.04 if index in vhm_event_indices else 0.001
        vic_gap_pct = 0.0005

        vhm_open = vhm_close_prev * (1 + vhm_gap_pct)
        vic_open = vic_close_prev * (1 + vic_gap_pct)

        vhm_close = vhm_open * (1 + 0.002)
        vic_intraday = 0.001
        if index - 3 in vhm_event_indices:
            vic_intraday = 0.03
        vic_close = vic_open * (1 + vic_intraday)

        rows.append(
            {
                "date": date,
                "ticker": "VHM",
                "open": vhm_open,
                "high": vhm_close * 1.001,
                "low": vhm_open * 0.999,
                "close": vhm_close,
                "adj_close": vhm_close,
                "volume": 1_000_000,
                "source": "vnstock",
                "vendor_symbol": "VHM",
            }
        )
        rows.append(
            {
                "date": date,
                "ticker": "VIC",
                "open": vic_open,
                "high": vic_close * 1.001,
                "low": vic_open * 0.999,
                "close": vic_close,
                "adj_close": vic_close,
                "volume": 900_000,
                "source": "vnstock",
                "vendor_symbol": "VIC",
            }
        )
        vhm_close_prev = vhm_close
        vic_close_prev = vic_close

    return pd.DataFrame(rows)


def make_raw_ohlcv_no_effect(periods: int = 220) -> pd.DataFrame:
    """Create synthetic raw OHLCV with gap events but no follower response."""
    dates = pd.date_range("2024-01-02", periods=periods, freq="B")
    rows: list[dict[str, object]] = []
    vhm_close_prev = 100.0
    vic_close_prev = 90.0
    vhm_event_indices = {70, 110, 150, 190}

    for index, date in enumerate(dates):
        vhm_gap_pct = 0.04 if index in vhm_event_indices else 0.001
        vhm_open = vhm_close_prev * (1 + vhm_gap_pct)
        vic_open = vic_close_prev * 1.001
        vhm_close = vhm_open * 1.002
        vic_close = vic_open * 1.001
        for ticker, open_price, close_price in (
            ("VHM", vhm_open, vhm_close),
            ("VIC", vic_open, vic_close),
        ):
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "open": open_price,
                    "high": close_price * 1.001,
                    "low": open_price * 0.999,
                    "close": close_price,
                    "adj_close": close_price,
                    "volume": 1_000_000,
                    "source": "vnstock",
                    "vendor_symbol": ticker,
                }
            )
        vhm_close_prev = vhm_close
        vic_close_prev = vic_close

    return pd.DataFrame(rows)


def test_gap_definition_uses_open_t_over_close_t_minus_1() -> None:
    """Gap should be defined as log(open_t / close_(t-1))."""
    raw = make_raw_ohlcv_with_gap_effect(periods=80)
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)

    row = pair_frame.iloc[1]
    expected = pytest.approx(np.log(row["VHM_open"] / pair_frame.iloc[0]["VHM_close"]))
    assert row["VHM_gap"] == expected


def test_gap_zscore_uses_shifted_rolling_volatility() -> None:
    """The current gap should not contribute to its own volatility estimate."""
    raw = make_raw_ohlcv_with_gap_effect(periods=90)
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)
    row = pair_frame.iloc[70]
    manual_noise = pair_frame["VHM_gap"].iloc[65:70].std()
    assert row["VHM_gap_noise"] == pytest.approx(manual_noise)


def test_event_classification_requires_both_filters() -> None:
    """Gap events should satisfy both z-score and raw-percent thresholds."""
    raw = make_raw_ohlcv_with_gap_effect(periods=100)
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)
    classified = classify_event_flags(pair_frame, threshold=2.0, min_abs_pct=0.015)

    assert classified["VHM_gap_up_event"].any()
    assert not classified.loc[
        classified["VHM_gap_pct"] < 0.015, "VHM_gap_up_event"
    ].any()


def test_low_vol_tiny_moves_do_not_pass_if_below_min_abs_pct() -> None:
    """A tiny percent move should fail even if z-score is elevated."""
    raw = make_raw_ohlcv_with_gap_effect(periods=80)
    raw.loc[
        (raw["ticker"] == "VHM") & (raw["date"] == raw["date"].unique()[20]), "open"
    ] *= 1.01
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)
    classified = classify_event_flags(pair_frame, threshold=0.5, min_abs_pct=0.015)

    tiny = classified.loc[classified["VHM_gap_pct"].abs() < 0.015, "VHM_gap_up_event"]
    assert not tiny.any()


def test_high_raw_percent_move_does_not_pass_if_below_z_threshold() -> None:
    """A large raw move still fails if the volatility-normalized threshold is not met."""
    raw = make_raw_ohlcv_with_gap_effect(periods=100)
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)
    pair_frame.loc[10, "VHM_gap_pct"] = 0.05
    pair_frame.loc[10, "VHM_gap_z"] = 1.0
    classified = classify_event_flags(pair_frame, threshold=2.0, min_abs_pct=0.015)
    assert not bool(classified.loc[10, "VHM_gap_up_event"])


def test_sensitivity_grid_generates_expected_rows() -> None:
    """Sensitivity output should contain rows for all threshold combinations."""
    raw = make_raw_ohlcv_with_gap_effect(periods=120)
    pair_frame = build_pair_event_frame(raw, vol_window=5, gap_vol_window=5)

    sensitivity = build_return_threshold_sensitivity(
        pair_frame,
        tickers=("VHM", "VIC"),
        thresholds=(1.5, 2.0),
        min_abs_pcts=(0.01, 0.02),
        horizons=(1, 2),
        non_overlap=False,
    )

    assert len(sensitivity) == 2 * 2 * 4 * 2


def test_synthetic_gap_effect_is_detected(tmp_path: Path) -> None:
    """VHM gap-up should produce a positive VIC D+3 response in the summary."""
    root = tmp_path
    _write_gap_inputs(root, make_raw_ohlcv_with_gap_effect())

    result = run_gap_study_pipeline(
        root=root,
        threshold=2.0,
        gap_vol_window=20,
        vol_window=20,
        horizons=(1, 2, 3, 5),
    )
    summary = pd.read_csv(result.summary_path)
    row = summary.loc[
        (summary["event_type"] == "VHM_gap_up") & (summary["horizon"] == 3)
    ].iloc[0]
    assert row["mean_follower_cc_return"] > 0
    assert row["excess_mean_cc_vs_baseline"] > 0


def test_no_effect_data_does_not_show_false_strong_signal(tmp_path: Path) -> None:
    """No-effect synthetic data should not imply a strong positive excess mean."""
    root = tmp_path
    _write_gap_inputs(root, make_raw_ohlcv_no_effect())

    result = run_gap_study_pipeline(
        root=root,
        threshold=2.0,
        gap_vol_window=20,
        vol_window=20,
        horizons=(1, 2, 3),
    )
    summary = pd.read_csv(result.summary_path)
    row = summary.loc[
        (summary["event_type"] == "VHM_gap_up") & (summary["horizon"] == 3)
    ].iloc[0]
    assert abs(row["excess_mean_cc_vs_baseline"]) < 0.01


def test_non_overlap_reduces_event_count(tmp_path: Path) -> None:
    """The non-overlap option should reduce or preserve the number of events."""
    root = tmp_path
    _write_gap_inputs(root, make_raw_ohlcv_with_gap_effect())

    overlap = run_gap_study_pipeline(
        root=root,
        threshold=2.0,
        gap_vol_window=20,
        vol_window=20,
        horizons=(1, 2, 3, 5),
        non_overlap=False,
    )
    non_overlap = run_gap_study_pipeline(
        root=root,
        threshold=2.0,
        gap_vol_window=20,
        vol_window=20,
        horizons=(1, 2, 3, 5),
        non_overlap=True,
    )
    overlap_events = pd.read_csv(overlap.events_path)
    non_overlap_events = pd.read_csv(non_overlap.events_path)
    assert len(non_overlap_events) <= len(overlap_events)


def test_missing_raw_ohlcv_gives_clear_error(tmp_path: Path) -> None:
    """Gap study should fail clearly when raw OHLCV inputs are missing."""
    with pytest.raises(DataValidationError, match="Gap study requires raw OHLCV data"):
        load_raw_ohlcv(root=tmp_path, tickers=("VHM", "VIC"))


def test_gap_study_outputs_are_generated(tmp_path: Path) -> None:
    """Pipeline should generate the summary CSVs and markdown report."""
    root = tmp_path
    _write_gap_inputs(root, make_raw_ohlcv_with_gap_effect())

    result = run_gap_study_pipeline(
        root=root,
        threshold=2.0,
        gap_vol_window=20,
        vol_window=20,
        horizons=(1, 2, 3),
        threshold_grid=(1.5, 2.0),
        min_abs_pct_grid=(0.01, 0.02),
    )

    assert result.summary_path.exists()
    assert result.events_path.exists()
    assert result.report_path.exists()
    assert result.sensitivity_path is not None and result.sensitivity_path.exists()
    assert (
        result.event_sensitivity_path is not None
        and result.event_sensitivity_path.exists()
    )


def _write_gap_inputs(root: Path, raw: pd.DataFrame) -> None:
    """Write raw and processed inputs for gap-study tests."""
    raw_dir = root / "data" / "raw"
    processed_dir = root / "data" / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(raw_dir / "vnstock_prices.csv", index=False)
    wide = raw.pivot(index="date", columns="ticker", values="adj_close").reset_index()
    wide.to_csv(processed_dir / "adj_close.csv", index=False)
    (processed_dir / "metadata.json").write_text(
        json.dumps({"source": "vnstock", "provenance": "vnstock", "warnings": []})
    )
