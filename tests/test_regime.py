"""Tests for universe-level regime feature computation and reporting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.regime import _trailing_percentile_rank, run_regime_audit_pipeline


def test_trailing_percentile_rank_uses_past_values_only() -> None:
    """Percentile ranks should exclude the current observation from history."""
    series = pd.Series([2.0, 1.0, 1.0, 3.0], dtype="float64")

    result = _trailing_percentile_rank(series, window=3)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == 0.0
    assert result.iloc[2] == 0.5
    assert result.iloc[3] == 1.0


def test_regime_audit_computes_trend_breadth_and_liquidity_features(
    tmp_path: Path,
) -> None:
    """A regime-switching synthetic universe should produce sensible flags."""
    _write_regime_inputs(tmp_path, include_volume=True)

    result = run_regime_audit_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
    )

    features = pd.read_csv(result.regime_features_path, parse_dates=["date"])
    early = features.iloc[180]
    late = features.iloc[-1]

    assert early["trend_up_20d"]
    assert early["breadth_regime_positive"]
    assert early["liquidity_ok"]

    assert not late["trend_up_20d"]
    assert late["high_vol"]
    assert late["extreme_vol"]
    assert not late["breadth_regime_positive"]
    assert late["universe_liquidity"] < early["universe_liquidity"]
    assert late["crisis_regime"]


def test_regime_audit_handles_missing_volume_by_emitting_nan_liquidity(
    tmp_path: Path,
) -> None:
    """Liquidity features should become NaN when volume data is unavailable."""
    _write_regime_inputs(tmp_path, include_volume=False)

    result = run_regime_audit_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
    )

    features = pd.read_csv(result.regime_features_path)
    assert features["universe_liquidity"].isna().all()
    assert features["liquidity_z_60"].isna().all()
    assert features["liquidity_ok"].isna().all()
    assert features["high_liquidity"].isna().all()


def test_regime_audit_writes_expected_outputs_and_report_answers(
    tmp_path: Path,
) -> None:
    """Regime-audit should emit its tables, figures, and markdown report."""
    _write_regime_inputs(tmp_path, include_volume=True)

    result = run_regime_audit_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
    )

    summary = pd.read_csv(result.summary_path)
    report = result.report_path.read_text().lower()

    assert result.regime_features_path.exists()
    assert result.summary_path.exists()
    assert result.report_path.exists()
    assert result.volatility_figure_path.exists()
    assert result.breadth_figure_path.exists()
    assert result.liquidity_figure_path.exists()
    assert summary.iloc[0]["n_universe_tickers"] == 6
    assert "fraction of days trend_up_20d" in report
    assert "fraction of days extreme_vol" in report
    assert "worst drawdown period" in report
    assert "supportive for momentum" in report


def _write_regime_inputs(root: Path, *, include_volume: bool) -> None:
    """Write a synthetic universe with supportive and stressed market halves."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    config_path = root / "configs" / "vn30_universe.csv"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "ticker,name,exchange,sector,active\n"
        + "\n".join(f"{ticker},{ticker},HOSE,Sector,1" for ticker in tickers)
        + "\n"
    )

    processed_dir = root / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=420, freq="D")
    adj_close: dict[str, object] = {"date": dates}
    close_prices: dict[str, object] = {"date": dates}
    volume_matrix: dict[str, object] = {"date": dates}

    late_pattern = np.resize(np.array([-0.08, 0.04], dtype="float64"), len(dates))

    for idx, ticker in enumerate(tickers):
        early_return = np.full(len(dates), 0.0025 + 0.0002 * idx, dtype="float64")
        stressed_return = late_pattern.copy()
        if idx == 0:
            stressed_return = np.full(len(dates), 0.004, dtype="float64")
        elif idx == 1:
            stressed_return = np.full(len(dates), -0.001, dtype="float64")

        regime_split = len(dates) // 2
        returns = np.concatenate(
            [
                early_return[:regime_split],
                stressed_return[: len(dates) - regime_split],
            ]
        )
        prices = 100.0 * np.exp(np.cumsum(returns))
        close_series = prices * (1.0 + 0.0005)

        adj_close[ticker] = prices
        close_prices[ticker] = close_series
        if include_volume:
            early_volume = np.full(regime_split, 1_200_000 + idx * 40_000)
            late_volume = np.full(len(dates) - regime_split, 8_000 + idx * 500)
            volume_matrix[ticker] = np.concatenate([early_volume, late_volume])

    pd.DataFrame(adj_close).to_csv(processed_dir / "adj_close.csv", index=False)
    pd.DataFrame(close_prices).to_csv(processed_dir / "close.csv", index=False)
    if include_volume:
        pd.DataFrame(volume_matrix).to_csv(processed_dir / "volume.csv", index=False)
    metadata = {
        "source": "synthetic",
        "provenance": "synthetic_regime_test",
        "warnings": [],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
