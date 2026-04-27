"""Tests for walk-forward cross-sectional signal portfolio backtesting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signal_backtest import run_signal_backtest_pipeline


def test_momentum_backtest_produces_positive_excess_return(tmp_path: Path) -> None:
    """A synthetic momentum universe should beat equal-weight after costs."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="momentum")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    metrics = pd.read_csv(result.metrics_path)
    row = metrics.iloc[0]
    assert row["status"] == "ok"
    assert row["annualized_excess_return_net"] > 0.0
    assert row["information_ratio_net"] > 0.0


def test_noise_backtest_does_not_show_false_strong_edge(tmp_path: Path) -> None:
    """A null synthetic universe should not produce a large excess return."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="noise")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    metrics = pd.read_csv(result.metrics_path)
    row = metrics.iloc[0]
    assert abs(row["annualized_excess_return_net"]) < 0.25


def test_transaction_costs_reduce_net_returns(tmp_path: Path) -> None:
    """Net annualized return should be no greater than gross after costs."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="momentum")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=50.0,
    )

    metrics = pd.read_csv(result.metrics_path)
    row = metrics.iloc[0]
    assert row["annualized_return_net"] <= row["annualized_return_gross"] + 1e-12
    assert row["total_cost"] > 0.0


def test_turnover_is_computed_correctly(tmp_path: Path) -> None:
    """Turnover should reflect changed names between rebalances."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="turnover")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    rebalances = pd.read_csv(result.rebalances_path)
    assert rebalances.iloc[0]["turnover"] == 1.0
    assert rebalances.iloc[1]["turnover"] == 1.0
    assert rebalances.iloc[2]["turnover"] == 0.0


def test_rebalance_dates_and_holdings_use_current_signal_values(tmp_path: Path) -> None:
    """Selections should come from same-date signals on the rebalance schedule only."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    dates = _write_backtest_inputs(tmp_path, tickers=tickers, mode="turnover")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    rebalances = pd.read_csv(result.rebalances_path)
    assert rebalances["rebalance_date"].tolist()[:3] == [
        dates[0].strftime("%Y-%m-%d"),
        dates[20].strftime("%Y-%m-%d"),
        dates[40].strftime("%Y-%m-%d"),
    ]
    assert rebalances.iloc[0]["selected_tickers"] == "AAA|BBB|CCC"
    assert rebalances.iloc[1]["selected_tickers"] == "DDD|EEE|FFF"
    assert rebalances.iloc[2]["selected_tickers"] == "DDD|EEE|FFF"


def test_signal_backtest_generates_expected_outputs(tmp_path: Path) -> None:
    """The backtest should write tables, figures, and a report."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="momentum")

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d", "momentum_5d"),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )

    assert result.daily_returns_path.exists()
    assert result.rebalances_path.exists()
    assert result.metrics_path.exists()
    assert result.report_path.exists()
    assert result.cumulative_returns_figure_path.exists()
    assert result.drawdowns_figure_path.exists()
    assert result.turnover_figure_path.exists()
    report = result.report_path.read_text().lower()
    assert "not investment advice" in report
    assert "momentum_20d" in report


def test_signal_backtest_without_guardrails_remains_unchanged(tmp_path: Path) -> None:
    """An empty guardrail list should not change backtest metrics."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(tmp_path, tickers=tickers, mode="momentum")

    baseline = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
    )
    guarded = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
        guardrails=(),
        output_dir=Path("outputs") / "guardrail_empty",
    )

    baseline_metrics = pd.read_csv(baseline.metrics_path)
    guarded_metrics = pd.read_csv(guarded.metrics_path)
    pd.testing.assert_frame_equal(
        baseline_metrics.loc[:, baseline_metrics.columns.intersection(guarded_metrics.columns)],
        guarded_metrics.loc[:, baseline_metrics.columns.intersection(guarded_metrics.columns)],
    )


def test_guardrails_move_strategy_to_cash_when_regime_fails(tmp_path: Path) -> None:
    """Failing guardrails should hold cash until the next rebalance."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    dates = _write_backtest_inputs(tmp_path, tickers=tickers, mode="momentum")
    _write_manual_regime_features(
        tmp_path,
        dates=dates,
        guardrail_values={
            dates[0]: True,
            dates[20]: False,
            dates[40]: True,
            dates[60]: True,
            dates[80]: True,
        },
    )

    result = run_signal_backtest_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalance=20,
        top_n=3,
        cost_bps=30.0,
        guardrails=("trend_up_20d",),
    )

    rebalances = pd.read_csv(result.rebalances_path)
    daily = pd.read_csv(result.daily_returns_path)

    assert "guardrails" in rebalances.columns
    assert "failed_guardrails" in rebalances.columns
    assert "cash_mode" in rebalances.columns
    assert not rebalances.iloc[0]["cash_mode"]
    assert rebalances.iloc[1]["cash_mode"]
    assert rebalances.iloc[1]["failed_guardrails"] == "trend_up_20d"

    cash_slice = daily.iloc[20:40]
    assert cash_slice["cash_mode"].all()
    assert (cash_slice["portfolio_return_net"] == 0.0).all()
    assert (cash_slice["holdings"].fillna("") == "").all()


def test_signal_backtest_rejects_liquidity_guardrail_without_volume_data(
    tmp_path: Path,
) -> None:
    """Explicit liquidity guardrails should fail clearly when volume is unavailable."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_backtest_inputs(
        tmp_path, tickers=tickers, mode="momentum", include_volume=False
    )

    try:
        run_signal_backtest_pipeline(
            root=tmp_path,
            universe=tmp_path / "configs" / "vn30_universe.csv",
            signals=("momentum_20d",),
            rebalance=20,
            top_n=3,
            cost_bps=30.0,
            guardrails=("liquidity_ok",),
        )
    except ValueError as error:
        assert "liquidity" in str(error).lower()
    else:  # pragma: no cover - the test should fail before reaching this branch
        raise AssertionError("Expected explicit liquidity guardrail to raise ValueError.")


def _write_backtest_inputs(
    root: Path,
    *,
    tickers: tuple[str, ...],
    mode: str,
    include_volume: bool = True,
) -> pd.DatetimeIndex:
    """Write a synthetic universe config, prices, metadata, and signals."""
    config_path = root / "configs" / "vn30_universe.csv"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "ticker,name,exchange,sector,active\n"
        + "\n".join(f"{ticker},{ticker},HOSE,Sector,1" for ticker in tickers)
        + "\n"
    )

    processed_dir = root / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    adj_close: dict[str, np.ndarray] = {"date": dates}
    close_prices: dict[str, np.ndarray] = {"date": dates}
    volume_matrix: dict[str, np.ndarray] = {"date": dates}
    signals_rows: list[dict[str, object]] = []

    for idx, ticker in enumerate(tickers):
        if mode == "momentum":
            drift = 0.003 if idx < 3 else -0.001
            rng = np.random.default_rng(10 + idx)
            returns = drift + rng.normal(0.0, 0.002, len(dates))
            signal_value = 3 - idx if idx < 3 else -(idx - 2)
            signal_series = np.full(len(dates), signal_value, dtype="float64")
        elif mode == "noise":
            rng = np.random.default_rng(100 + idx)
            returns = rng.normal(0.0, 0.01, len(dates))
            signal_series = np.random.default_rng(500 + idx).normal(
                0.0, 1.0, len(dates)
            )
        else:
            rng = np.random.default_rng(200 + idx)
            returns = 0.001 + rng.normal(0.0, 0.002, len(dates))
            if idx < 3:
                signal_series = np.where(np.arange(len(dates)) < 20, 3 - idx, -2.0)
            else:
                signal_series = np.where(
                    np.arange(len(dates)) < 20, -2.0, 3 - (idx - 3)
                )
            if idx >= 3:
                signal_series = np.where(
                    np.arange(len(dates)) < 40, signal_series, 3 - (idx - 3)
                )
            else:
                signal_series = np.where(
                    np.arange(len(dates)) >= 40, -2.0, signal_series
                )

        prices = 100.0 * np.exp(np.cumsum(returns))
        adj_close[ticker] = prices
        close_prices[ticker] = prices * (1.0 + 0.0005)
        if include_volume:
            volume_matrix[ticker] = np.full(len(dates), 1_000_000 + idx * 10_000)
        for date, value in zip(dates, signal_series, strict=True):
            signals_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "momentum_20d",
                    "value": value,
                }
            )
            signals_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "momentum_5d",
                    "value": value * 0.8,
                }
            )
            signals_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "vol_adjusted_momentum_5d",
                    "value": value * 0.6,
                }
            )

    pd.DataFrame(adj_close).to_csv(processed_dir / "adj_close.csv", index=False)
    pd.DataFrame(close_prices).to_csv(processed_dir / "close.csv", index=False)
    if include_volume:
        pd.DataFrame(volume_matrix).to_csv(processed_dir / "volume.csv", index=False)
    pd.DataFrame(signals_rows).to_csv(processed_dir / "signals.csv", index=False)
    metadata = {
        "source": "synthetic",
        "provenance": "synthetic_test",
        "warnings": [],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return dates


def _write_manual_regime_features(
    root: Path,
    *,
    dates: pd.DatetimeIndex,
    guardrail_values: dict[pd.Timestamp, bool],
) -> None:
    """Write a minimal regime feature file aligned with rebalance dates."""
    rows: list[dict[str, object]] = []
    for date in dates:
        passed = guardrail_values.get(date, True)
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "ew_return": 0.001,
                "ew_ret_20d": 0.02,
                "ew_ret_60d": 0.06,
                "ew_price_index": 1.0,
                "ew_above_ma_50": True,
                "ew_above_ma_100": True,
                "ew_vol_20d": 0.1,
                "ew_vol_60d": 0.1,
                "vol_percentile_252": 0.5,
                "high_vol": False,
                "extreme_vol": False,
                "not_extreme_vol": True,
                "breadth_positive_1d": 0.7,
                "breadth_positive_20d": 0.7,
                "breadth_above_ma_50": 0.8,
                "breadth_regime_positive": True,
                "universe_liquidity": 1_000_000.0,
                "liquidity_z_60": 0.0,
                "liquidity_ok": True,
                "high_liquidity": True,
                "ew_drawdown": -0.02,
                "deep_drawdown": False,
                "crisis_regime": False,
                "trend_up_20d": passed,
                "trend_up_60d": True,
            }
        )
    regime_path = root / "data" / "processed" / "universe" / "regime_features.csv"
    pd.DataFrame(rows).to_csv(regime_path, index=False)
