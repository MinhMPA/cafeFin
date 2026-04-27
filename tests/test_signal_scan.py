"""Tests for cross-sectional signal scanning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signal_scan import run_signal_scan_pipeline


def test_momentum_signal_ranks_well_on_synthetic_trending_universe(
    tmp_path: Path,
) -> None:
    """Synthetic trend persistence should show up as positive momentum scan results."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_universe_inputs(tmp_path, tickers=tickers, mode="trend")

    result = run_signal_scan_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_5d",),
        horizons=(5,),
        top_n=2,
        cost_bps=30.0,
    )

    results = pd.read_csv(result.results_path)
    row = results.iloc[0]
    assert row["status"] == "ok"
    assert row["mean_excess_return_net"] > 0.0
    assert row["ic_mean"] > 0.0
    assert row["top_sharpe_net"] > 0.0


def test_costs_reduce_net_returns(tmp_path: Path) -> None:
    """Net performance should be no better than gross after costs."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_universe_inputs(tmp_path, tickers=tickers, mode="trend")

    result = run_signal_scan_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_5d",),
        horizons=(5,),
        top_n=2,
        cost_bps=50.0,
    )

    results = pd.read_csv(result.results_path)
    row = results.iloc[0]
    assert row["mean_top_return_net"] <= row["mean_top_return_gross"] + 1e-12
    assert row["max_drawdown_net"] <= row["max_drawdown_gross"] + 1e-12


def test_nan_signal_is_skipped_with_status(tmp_path: Path) -> None:
    """Signals that cannot be computed should be marked unusable rather than crashing."""
    tickers = ("AAA", "BBB", "CCC", "DDD")
    _write_universe_inputs(
        tmp_path, tickers=tickers, mode="noise", include_open_close=False
    )

    result = run_signal_scan_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("gap_z",),
        horizons=(1,),
        top_n=2,
        cost_bps=30.0,
    )

    results = pd.read_csv(result.results_path)
    assert results.iloc[0]["status"] == "all_nan_signal"


def test_signal_scan_writes_expected_outputs(tmp_path: Path) -> None:
    """Signal-scan should write result tables, ICs, daily returns, and a report."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_universe_inputs(tmp_path, tickers=tickers, mode="trend")

    result = run_signal_scan_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("reversal_1d", "momentum_5d"),
        horizons=(1, 5),
        top_n=2,
        cost_bps=30.0,
    )

    assert result.results_path.exists()
    assert result.daily_returns_path.exists()
    assert result.ic_path.exists()
    assert result.report_path.exists()
    assert result.cumulative_returns_figure_path.exists()
    assert result.ic_figure_path.exists()
    assert result.excess_returns_figure_path.exists()
    assert result.drawdowns_figure_path.exists()

    report = result.report_path.read_text().lower()
    assert "research diagnostic" in report
    assert "not investment advice" in report


def test_noise_universe_does_not_show_strong_signal(tmp_path: Path) -> None:
    """A no-signal universe should not produce obviously strong momentum output."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_universe_inputs(tmp_path, tickers=tickers, mode="noise")

    result = run_signal_scan_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_5d",),
        horizons=(5,),
        top_n=2,
        cost_bps=30.0,
    )

    results = pd.read_csv(result.results_path)
    row = results.iloc[0]
    assert abs(row["ic_mean"]) < 0.4
    assert abs(row["mean_excess_return_net"]) < 0.05


def _write_universe_inputs(
    root: Path,
    *,
    tickers: tuple[str, ...],
    mode: str,
    include_open_close: bool = True,
) -> None:
    """Write a synthetic universe config plus processed matrices."""
    config_path = root / "configs" / "vn30_universe.csv"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "ticker,name,exchange,sector,active\n"
        + "\n".join(f"{ticker},{ticker},HOSE,Sector,1" for ticker in tickers)
        + "\n"
    )

    processed_dir = root / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=140, freq="D")
    close_matrix: dict[str, np.ndarray] = {"date": dates}
    open_matrix: dict[str, np.ndarray] = {"date": dates}
    volume_matrix: dict[str, np.ndarray] = {"date": dates}

    for idx, ticker in enumerate(tickers):
        if mode == "trend":
            base = 100.0 + idx * 3.0
            drift = 0.004 if idx < len(tickers) // 2 else -0.004
            seasonal = 0.001 * np.sin(np.arange(len(dates)) / 4.0 + idx)
            returns = drift + seasonal
        else:
            base = 100.0 + idx * 2.0
            rng = np.random.default_rng(100 + idx)
            returns = rng.normal(0.0, 0.01, len(dates))

        prices = base * np.exp(np.cumsum(returns))
        opens = prices / np.exp(returns / 2.0)
        volumes = np.exp(
            12.0 + 0.01 * idx + 0.02 * np.sin(np.arange(len(dates)) / 7.0 + idx)
        )
        close_matrix[ticker] = prices
        open_matrix[ticker] = opens
        volume_matrix[ticker] = volumes

    close_frame = pd.DataFrame(close_matrix)
    close_frame.to_csv(processed_dir / "adj_close.csv", index=False)
    close_frame.to_csv(processed_dir / "close.csv", index=False)
    if include_open_close:
        pd.DataFrame(open_matrix).to_csv(processed_dir / "open.csv", index=False)
    pd.DataFrame(volume_matrix).to_csv(processed_dir / "volume.csv", index=False)
