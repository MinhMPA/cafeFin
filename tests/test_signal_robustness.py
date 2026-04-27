"""Tests for signal-robustness parameter sweeps."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cafefin.signal_robustness import run_signal_robustness_pipeline


def test_signal_robustness_grid_has_expected_rows(tmp_path: Path) -> None:
    """The robustness sweep should emit one grid row per parameter combination."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_robustness_inputs(tmp_path, tickers=tickers)

    result = run_signal_robustness_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d", "momentum_5d"),
        rebalances=(5, 10),
        top_ns=(2, 3),
        cost_bps_grid=(10.0, 50.0),
    )

    grid = pd.read_csv(result.grid_path)
    assert len(grid) == 16
    assert {
        "signal",
        "rebalance",
        "top_n",
        "cost_bps",
        "annualized_return_net",
        "benchmark_annualized_return",
        "annualized_excess_return_net",
        "annualized_volatility",
        "sharpe_net",
        "max_drawdown_net",
        "information_ratio_net",
        "average_turnover",
        "total_cost",
        "n_days",
        "n_rebalances",
        "status",
    }.issubset(grid.columns)
    assert result.summary_path.exists()
    assert result.report_path.exists()
    assert result.heatmap_figure_path.exists()
    assert result.cost_sensitivity_figure_path.exists()


def test_signal_robustness_cost_increases_do_not_improve_net_returns(
    tmp_path: Path,
) -> None:
    """Higher transaction costs should not improve net annualized returns."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_robustness_inputs(tmp_path, tickers=tickers)

    result = run_signal_robustness_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalances=(5, 10),
        top_ns=(2, 3),
        cost_bps_grid=(10.0, 30.0, 50.0),
    )

    grid = pd.read_csv(result.grid_path)
    for _, group in grid.groupby(["signal", "rebalance", "top_n"], sort=True):
        usable = group[group["status"].astype(str).str.startswith("ok")].sort_values(
            "cost_bps"
        )
        returns = usable["annualized_return_net"].to_numpy(dtype="float64")
        assert np.all(np.diff(returns) <= 1e-12)


def test_signal_robustness_summary_matches_grid_aggregation(tmp_path: Path) -> None:
    """The summary should agree with the full grid for a single signal."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_robustness_inputs(tmp_path, tickers=tickers)

    result = run_signal_robustness_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d",),
        rebalances=(5, 10),
        top_ns=(2, 3),
        cost_bps_grid=(10.0, 30.0, 50.0),
    )

    grid = pd.read_csv(result.grid_path)
    summary = pd.read_csv(result.summary_path)
    row = summary.iloc[0]
    usable = grid[grid["status"].astype(str).str.startswith("ok")].copy()

    assert row["n_parameter_combinations"] == len(grid)
    assert (
        row["fraction_positive_net_excess_return"]
        == (usable["annualized_excess_return_net"] > 0.0).mean()
    )
    assert (
        row["fraction_positive_information_ratio"]
        == (usable["information_ratio_net"] > 0.0).mean()
    )
    assert (
        row["median_net_excess_return"]
        == usable["annualized_excess_return_net"].median()
    )
    assert row["median_sharpe"] == usable["sharpe_net"].median()
    assert row["median_max_drawdown"] == usable["max_drawdown_net"].median()

    best_expected = (
        usable.sort_values(
            ["information_ratio_net", "annualized_excess_return_net"],
            ascending=[False, False],
        )
        .iloc[0][["rebalance", "top_n", "cost_bps"]]
        .to_dict()
    )
    worst_expected = (
        usable.sort_values(
            ["annualized_excess_return_net", "information_ratio_net"],
            ascending=[True, True],
        )
        .iloc[0][["rebalance", "top_n", "cost_bps"]]
        .to_dict()
    )

    best_actual = json.loads(row["best_parameter_set_by_information_ratio"])
    worst_actual = json.loads(row["worst_parameter_set_by_net_excess_return"])
    assert best_actual == {
        "rebalance": int(best_expected["rebalance"]),
        "top_n": int(best_expected["top_n"]),
        "cost_bps": float(best_expected["cost_bps"]),
    }
    assert worst_actual == {
        "rebalance": int(worst_expected["rebalance"]),
        "top_n": int(worst_expected["top_n"]),
        "cost_bps": float(worst_expected["cost_bps"]),
    }
    cost_sensitivity = json.loads(row["cost_sensitivity_to_cost_bps"])
    assert set(cost_sensitivity) == {"10.0", "30.0", "50.0"}


def test_signal_robustness_report_is_generated_with_required_answers(
    tmp_path: Path,
) -> None:
    """The report should answer the required robustness questions."""
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    _write_robustness_inputs(tmp_path, tickers=tickers)

    result = run_signal_robustness_pipeline(
        root=tmp_path,
        universe=tmp_path / "configs" / "vn30_universe.csv",
        signals=("momentum_20d", "momentum_5d", "vol_adjusted_momentum_5d"),
        rebalances=(5, 10),
        top_ns=(2, 3),
        cost_bps_grid=(10.0, 30.0, 50.0),
    )

    summary = pd.read_csv(result.summary_path)
    momentum_row = summary.loc[summary["signal"] == "momentum_20d"].iloc[0]
    assert momentum_row["fraction_positive_net_excess_return"] > 0.5

    report = result.report_path.read_text().lower()
    assert (
        "does momentum_20d remain positive across most reasonable settings?" in report
    )
    assert "is performance robust to higher costs?" in report
    assert "is performance robust to top_n choice?" in report
    assert "is performance robust to rebalance interval?" in report
    assert "which signal is most robust?" in report
    assert "which parameter choices are fragile?" in report
    assert "no trading recommendation" in report


def _write_robustness_inputs(
    root: Path, *, tickers: tuple[str, ...]
) -> pd.DatetimeIndex:
    """Write a synthetic universe with one robust momentum signal."""
    config_path = root / "configs" / "vn30_universe.csv"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        "ticker,name,exchange,sector,active\n"
        + "\n".join(f"{ticker},{ticker},HOSE,Sector,1" for ticker in tickers)
        + "\n"
    )

    processed_dir = root / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    dates = pd.date_range("2020-01-01", periods=160, freq="D")
    adj_close: dict[str, object] = {"date": dates}
    signal_rows: list[dict[str, object]] = []

    for idx, ticker in enumerate(tickers):
        if idx < 3:
            drift = 0.0035 - idx * 0.0004
            momentum_20d = float(4 - idx)
            momentum_5d = float(2 - idx * 0.4)
            vol_adjusted = float(1 - idx * 0.6)
        else:
            drift = -0.0015 - (idx - 3) * 0.0004
            momentum_20d = float(-(idx - 2))
            momentum_5d = float(np.sin(idx))
            vol_adjusted = float(3 - idx)

        rng = np.random.default_rng(100 + idx)
        returns = drift + rng.normal(0.0, 0.0015, len(dates))
        prices = 100.0 * np.exp(np.cumsum(returns))
        adj_close[ticker] = prices

        for date, base_m20 in zip(
            dates, np.full(len(dates), momentum_20d), strict=True
        ):
            signal_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "momentum_20d",
                    "value": base_m20,
                }
            )
            signal_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "momentum_5d",
                    "value": momentum_5d,
                }
            )
            signal_rows.append(
                {
                    "date": date.strftime("%Y-%m-%d"),
                    "ticker": ticker,
                    "signal": "vol_adjusted_momentum_5d",
                    "value": vol_adjusted,
                }
            )

    pd.DataFrame(adj_close).to_csv(processed_dir / "adj_close.csv", index=False)
    pd.DataFrame(signal_rows).to_csv(processed_dir / "signals.csv", index=False)
    metadata = {
        "source": "synthetic",
        "provenance": "synthetic_robustness_test",
        "warnings": [],
    }
    (processed_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return dates
