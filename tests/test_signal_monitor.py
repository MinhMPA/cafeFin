"""Tests for the signal monitoring layer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.regime import REGIME_FEATURE_COLUMNS
from cafefin.signal_monitor import run_signal_monitor_pipeline


def test_signal_monitor_computes_latest_metrics_and_writes_outputs(
    tmp_path: Path,
) -> None:
    """Monitoring should compute latest per-ticker metrics and write CSV/Markdown/JSON."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        top_n=2,
    )

    table = pd.read_csv(result.table_path)
    row = table.loc[table["ticker"] == "AAA"].iloc[0]

    assert result.table_path.exists()
    assert result.report_path.exists()
    assert result.json_path.exists()
    assert set(
        [
            "date",
            "ticker",
            "latest_price",
            "ret_1d",
            "ret_5d",
            "signal",
            "signal_value",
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
    ).issubset(table.columns)
    assert row["signal"] == "momentum_20d"
    assert row["latest_price"] > 0.0
    assert row["signal_rank"] >= 1
    assert 0.0 <= row["signal_rank_pct"] <= 1.0

    payload = json.loads(result.json_path.read_text())
    assert payload["run_metadata"]["signal_count"] == 1
    assert payload["run_metadata"]["row_count"] == len(table)


def test_momentum_pullback_candidate_fires_on_synthetic_example(tmp_path: Path) -> None:
    """A sharp pullback in a still-strong momentum name should be flagged for review."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        top_n=2,
    )

    table = pd.read_csv(result.table_path)
    row = table.loc[table["ticker"] == "AAA"].iloc[0]
    assert "momentum_pullback_candidate" in row["alert_labels"]
    assert "candidate" in row["explanation"].lower()


def test_trend_break_warning_fires_on_synthetic_example(tmp_path: Path) -> None:
    """A recent momentum name that drops through trend support should be warned on."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        top_n=2,
    )

    table = pd.read_csv(result.table_path)
    row = table.loc[table["ticker"] == "BBB"].iloc[0]
    assert "trend_break_warning" in row["alert_labels"]
    assert "warning" in row["alert_labels"]


def test_extended_momentum_warning_fires_on_synthetic_example(tmp_path: Path) -> None:
    """An overstretched momentum name should be flagged as extended rather than promoted."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
    )

    table = pd.read_csv(result.table_path)
    row = table.loc[table["ticker"] == "CCC"].iloc[0]
    assert "extended_momentum_warning" in row["alert_labels"]
    assert "overextension" in row["explanation"].lower()


def test_regime_warning_fires_when_regime_deteriorates(tmp_path: Path) -> None:
    """A deteriorated market regime should produce regime warnings across the snapshot."""
    _write_monitor_inputs(tmp_path, scenario="deteriorated")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
    )

    table = pd.read_csv(result.table_path)
    assert table["alert_labels"].str.contains("regime_warning").any()
    assert table["explanation"].str.contains("less supportive", case=False).any()


def test_signal_monitor_report_avoids_trading_language(tmp_path: Path) -> None:
    """The report should stay diagnostic and avoid buy/sell/DCA wording."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
    )

    report = result.report_path.read_text().lower()
    assert "buy" not in report
    assert "sell" not in report
    assert "dca" not in report
    assert "monitoring aid" in report


def test_watchlist_filters_output_correctly(tmp_path: Path) -> None:
    """An explicit watchlist should restrict the output universe."""
    _write_monitor_inputs(tmp_path, scenario="supportive")

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        watchlist=("AAA", "CCC"),
    )

    table = pd.read_csv(result.table_path)
    assert table["ticker"].tolist() == ["AAA", "CCC"]


def test_monitor_config_thresholds_override_defaults(tmp_path: Path) -> None:
    """YAML config thresholds should override the built-in defaults."""
    _write_monitor_inputs(tmp_path, scenario="supportive")
    config_path = tmp_path / "configs" / "monitoring.yaml"
    config_path.write_text(
        "\n".join(
            [
                "signals:",
                "  - momentum_20d",
                "alerts:",
                "  momentum_pullback:",
                "    enabled: true",
                "    min_signal_rank_pct: 0.30",
                "    min_momentum_20d: 0.30",
                "    max_1d_return: -0.04",
                "    max_1d_z: -1.5",
                "    require_price_above_ma50: true",
            ]
        )
        + "\n"
    )

    result = run_signal_monitor_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        config=config_path,
    )

    table = pd.read_csv(result.table_path)
    row = table.loc[table["ticker"] == "AAA"].iloc[0]
    assert "momentum_pullback_candidate" not in row["alert_labels"]


def _write_monitor_inputs(root: Path, *, scenario: str) -> None:
    """Write a synthetic universe, matrices, signals, regime features, and metadata."""
    tickers = ("AAA", "BBB", "CCC", "DDD")
    config_path = root / "configs" / "vn30_universe.csv"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "ticker,name,exchange,sector,active\n"
        + "\n".join(f"{ticker},{ticker},HOSE,Sector,1" for ticker in tickers)
        + "\n"
    )

    processed_dir = root / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)

    dates = pd.date_range("2024-01-01", periods=80, freq="D")
    price_map = {
        "AAA": _prices_from_returns(_aaa_returns(len(dates) - 1)),
        "BBB": _prices_from_returns(_bbb_returns(len(dates) - 1)),
        "CCC": _prices_from_returns(_ccc_returns(len(dates) - 1)),
        "DDD": _prices_from_returns(_ddd_returns(len(dates) - 1)),
    }
    volumes = {
        ticker: np.exp(
            12.0 + 0.02 * idx + 0.03 * np.sin(np.arange(len(dates)) / 6.0 + idx)
        )
        for idx, ticker in enumerate(tickers)
    }

    price_frame = pd.DataFrame({"date": dates, **price_map})
    volume_frame = pd.DataFrame({"date": dates, **volumes})
    price_frame.to_csv(processed_dir / "adj_close.csv", index=False)
    price_frame.to_csv(processed_dir / "close.csv", index=False)
    volume_frame.to_csv(processed_dir / "volume.csv", index=False)

    metadata = {
        "provenance": "synthetic_monitor_test",
        "warnings": [],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata))

    signal_rows: list[dict[str, object]] = []
    for date in dates[:-1]:
        signal_rows.extend(
            [
                {"date": date, "ticker": "AAA", "signal": "momentum_20d", "value": 0.22},
                {"date": date, "ticker": "BBB", "signal": "momentum_20d", "value": 0.32},
                {"date": date, "ticker": "CCC", "signal": "momentum_20d", "value": 0.28},
                {"date": date, "ticker": "DDD", "signal": "momentum_20d", "value": 0.05},
            ]
        )
    signal_rows.extend(
        [
            {
                "date": dates[-1],
                "ticker": "AAA",
                "signal": "momentum_20d",
                "value": 0.20,
            },
            {
                "date": dates[-1],
                "ticker": "BBB",
                "signal": "momentum_20d",
                "value": 0.15,
            },
            {
                "date": dates[-1],
                "ticker": "CCC",
                "signal": "momentum_20d",
                "value": 0.30,
            },
            {
                "date": dates[-1],
                "ticker": "DDD",
                "signal": "momentum_20d",
                "value": 0.05,
            },
        ]
    )
    pd.DataFrame(signal_rows).to_csv(processed_dir / "signals.csv", index=False)

    regime_features = _make_regime_features_frame(dates=dates, scenario=scenario)
    regime_features.to_csv(processed_dir / "regime_features.csv", index=False)


def _make_regime_features_frame(*, dates: pd.DatetimeIndex, scenario: str) -> pd.DataFrame:
    """Create a complete regime-features frame with a configurable latest regime."""
    rows: list[dict[str, object]] = []
    for index, date in enumerate(dates):
        row: dict[str, object] = {}
        for column in REGIME_FEATURE_COLUMNS:
            if column == "date":
                row[column] = date
            elif column in {
                "trend_up_20d",
                "trend_up_60d",
                "ew_above_ma_50",
                "ew_above_ma_100",
                "high_vol",
                "extreme_vol",
                "not_extreme_vol",
                "breadth_regime_positive",
                "liquidity_ok",
                "high_liquidity",
                "deep_drawdown",
                "crisis_regime",
            }:
                row[column] = False
            else:
                row[column] = float(index) / max(len(dates) - 1, 1)

        row["trend_up_20d"] = True
        row["trend_up_60d"] = True
        row["ew_above_ma_50"] = True
        row["ew_above_ma_100"] = True
        row["not_extreme_vol"] = True
        row["breadth_regime_positive"] = True
        row["liquidity_ok"] = True
        row["high_liquidity"] = True
        row["high_vol"] = False
        row["extreme_vol"] = False
        row["deep_drawdown"] = False
        row["crisis_regime"] = False
        rows.append(row)

    frame = pd.DataFrame(rows, columns=REGIME_FEATURE_COLUMNS)
    if scenario == "deteriorated":
        frame.loc[frame.index[-1], "extreme_vol"] = True
        frame.loc[frame.index[-1], "not_extreme_vol"] = False
        frame.loc[frame.index[-1], "crisis_regime"] = True
        frame.loc[frame.index[-1], "breadth_regime_positive"] = False
    return frame


def _prices_from_returns(returns: np.ndarray, *, start: float = 100.0) -> np.ndarray:
    """Build a price path from a simple-return series."""
    prices = np.empty(len(returns) + 1, dtype="float64")
    prices[0] = start
    for index, ret in enumerate(returns, start=1):
        prices[index] = prices[index - 1] * (1.0 + float(ret))
    return prices


def _aaa_returns(length: int) -> np.ndarray:
    """Uptrend with a sharp latest pullback that preserves the broader trend."""
    base = 0.004 + 0.0006 * np.sin(np.arange(length) / 8.0)
    base[-5:] = np.array([0.008, 0.009, 0.007, 0.006, -0.05])
    return base


def _bbb_returns(length: int) -> np.ndarray:
    """Momentum that breaks down over the latest week."""
    base = 0.0015 + 0.0005 * np.sin(np.arange(length) / 7.0)
    base[-5:] = np.array([-0.012, -0.012, -0.012, -0.012, -0.05])
    return base


def _ccc_returns(length: int) -> np.ndarray:
    """Strong trend with a late upside extension."""
    base = 0.006 + 0.0008 * np.sin(np.arange(length) / 6.0)
    base[-1] = 0.06
    return base


def _ddd_returns(length: int) -> np.ndarray:
    """Mild positive trend used for regime-only warnings."""
    return 0.002 + 0.0004 * np.sin(np.arange(length) / 5.0)
