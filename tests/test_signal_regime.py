"""Tests for signal performance conditional on market regimes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signal_regime import run_signal_regime_pipeline


def test_signal_regime_shows_momentum_working_better_in_supportive_regimes(
    tmp_path: Path,
) -> None:
    """A regime-switching synthetic universe should favor momentum in trend-up phases."""
    _write_signal_regime_inputs(tmp_path, include_volume=True)

    result = run_signal_regime_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signal="momentum_20d",
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    performance = pd.read_csv(result.performance_path)
    trend_up_true = performance.loc[
        (performance["regime"] == "trend_up_20d")
        & (performance["regime_value"].astype(str) == "True")
    ].iloc[0]
    trend_up_false = performance.loc[
        (performance["regime"] == "trend_up_20d")
        & (performance["regime_value"].astype(str) == "False")
    ].iloc[0]
    breadth_true = performance.loc[
        (performance["regime"] == "breadth_regime_positive")
        & (performance["regime_value"].astype(str) == "True")
    ].iloc[0]
    breadth_false = performance.loc[
        (performance["regime"] == "breadth_regime_positive")
        & (performance["regime_value"].astype(str) == "False")
    ].iloc[0]

    assert trend_up_true["annualized_excess_return_net"] > 0.0
    assert trend_up_false["annualized_excess_return_net"] < 0.0
    assert (
        trend_up_true["annualized_excess_return_net"]
        > trend_up_false["annualized_excess_return_net"]
    )
    assert (
        breadth_true["annualized_excess_return_net"]
        > breadth_false["annualized_excess_return_net"]
    )


def test_signal_regime_writes_expected_outputs_and_report_answers(
    tmp_path: Path,
) -> None:
    """Signal-regime should emit its table, figure, and markdown report."""
    _write_signal_regime_inputs(tmp_path, include_volume=True)

    result = run_signal_regime_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signal="momentum_20d",
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    performance = pd.read_csv(result.performance_path)
    report = result.report_path.read_text().lower()

    assert result.performance_path.exists()
    assert result.report_path.exists()
    assert result.excess_returns_figure_path.exists()
    assert {
        "regime",
        "regime_value",
        "n_days",
        "annualized_return_net",
        "benchmark_annualized_return",
        "annualized_excess_return_net",
        "annualized_volatility",
        "sharpe_net",
        "max_drawdown_net",
        "hit_rate_daily_vs_benchmark",
        "mean_excess_return_net",
        "information_ratio_net",
    }.issubset(performance.columns)
    assert "does momentum_20d work better in trend-up regimes?" in report
    assert "does high/extreme volatility hurt performance?" in report
    assert "which guardrails look useful?" in report
    assert "no trading recommendation" in report


def _write_signal_regime_inputs(root: Path, *, include_volume: bool) -> None:
    """Write a synthetic universe where momentum breaks in stressed regimes."""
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
    dates = pd.date_range("2020-01-01", periods=360, freq="D")
    regime_split = len(dates) // 2
    adj_close: dict[str, object] = {"date": dates}
    close_prices: dict[str, object] = {"date": dates}
    volume_matrix: dict[str, object] = {"date": dates}
    signal_rows: list[dict[str, object]] = []

    for idx, ticker in enumerate(tickers):
        if idx < 3:
            early = np.full(regime_split, 0.0045 - idx * 0.0003)
            late = np.resize(np.array([-0.028, 0.012], dtype="float64"), len(dates))[
                : len(dates) - regime_split
            ]
            signal_value = 3.0 - idx
        else:
            early = np.full(regime_split, 0.0010 + (idx - 3) * 0.0001)
            late = np.full(len(dates) - regime_split, -0.001 + (idx - 3) * 0.0004)
            signal_value = -1.0 - (idx - 3)

        returns = np.concatenate([early, late])
        prices = 100.0 * np.exp(np.cumsum(returns))
        adj_close[ticker] = prices
        close_prices[ticker] = prices * (1.0 + 0.0005)

        if include_volume:
            early_volume = np.full(regime_split, 1_100_000 + idx * 30_000)
            late_volume = np.full(len(dates) - regime_split, 220_000 + idx * 5_000)
            volume_matrix[ticker] = np.concatenate([early_volume, late_volume])

        for date in dates:
            signal_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "momentum_20d",
                    "value": signal_value,
                }
            )

    pd.DataFrame(adj_close).to_csv(processed_dir / "adj_close.csv", index=False)
    pd.DataFrame(close_prices).to_csv(processed_dir / "close.csv", index=False)
    if include_volume:
        pd.DataFrame(volume_matrix).to_csv(processed_dir / "volume.csv", index=False)
    pd.DataFrame(signal_rows).to_csv(processed_dir / "signals.csv", index=False)
    metadata = {
        "source": "synthetic",
        "provenance": "synthetic_signal_regime_test",
        "warnings": [],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
