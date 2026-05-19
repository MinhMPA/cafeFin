"""Generate Markdown research reports and final 30-day recommendation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from data_fetch import ANALYSIS_DATE, TICKERS


def run_generate_report(root: str | Path = ".") -> None:
    root_path = Path(root)
    results_dir = root_path / "results"
    raw_dir = root_path / "data" / "raw"
    clean_dir = root_path / "data" / "clean"

    source_log = _read_csv(raw_dir / "source_log.csv")
    quality = _read_csv(clean_dir / "data_quality.csv")
    features = _read_csv(results_dir / "latest_features.csv")
    rankings = _read_csv(results_dir / "latest_rankings.csv")
    metrics = _read_csv(results_dir / "backtest_metrics.csv")

    comparison = _strategy_comparison(metrics)
    (results_dir / "strategy_comparison.md").write_text(comparison, encoding="utf-8")

    recommendation = _recommendation(source_log, quality, features, rankings, metrics)
    (results_dir / f"recommendation_{ANALYSIS_DATE}.md").write_text(
        recommendation, encoding="utf-8"
    )

    project_readme = _project_readme(source_log, quality)
    (root_path / "README.md").write_text(project_readme, encoding="utf-8")


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return pd.DataFrame()


def _strategy_comparison(metrics: pd.DataFrame) -> str:
    lines = [
        "# Strategy Comparison",
        "",
        "This table summarizes historical walk-forward diagnostics. It is evidence for ranking simple rules, not a guarantee of next-period returns.",
        "",
    ]
    if metrics.empty:
        lines.extend(["No backtest metrics were produced because no usable price history was available.", ""])
        return "\n".join(lines)

    base = metrics[metrics["cost_per_side"].round(4) == 0.002].copy()
    if base.empty:
        base = metrics.copy()
    cols = [
        "strategy",
        "holding_period_trading_days",
        "total_return",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "hit_rate",
        "average_turnover",
        "worst_5d_loss",
        "worst_10d_loss",
        "mean_return_vnindex_above_ma50",
        "mean_return_vnindex_below_ma50",
    ]
    table = base.sort_values(["sharpe_ratio", "total_return"], ascending=False).loc[:, cols]
    lines.append(_to_markdown(table, floatfmt=".4f"))
    lines.extend(
        [
            "",
            "## Cost Sensitivity",
            "",
            _to_markdown(
                metrics.groupby(["strategy", "cost_per_side"], as_index=False)
                .agg(mean_total_return=("total_return", "mean"), mean_sharpe=("sharpe_ratio", "mean")),
                floatfmt=".4f",
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _recommendation(
    source_log: pd.DataFrame,
    quality: pd.DataFrame,
    features: pd.DataFrame,
    rankings: pd.DataFrame,
    metrics: pd.DataFrame,
) -> str:
    data_stale = _data_staleness_notice(quality)
    allocation = _allocation(rankings, data_stale)
    best_strategy = _best_strategy(metrics)
    signal_table = _signal_table(rankings)
    backtest_summary = _backtest_summary(metrics)

    lines = [
        "# 30-Day Trading Strategy Recommendation",
        "",
        f"Analysis date: {ANALYSIS_DATE}",
        "Forward-looking window: approximately 2026-05-20 to 2026-06-18.",
        "",
        "This is quantitative research support, not personalized financial advice. Future returns are uncertain, and the rules below should be reviewed against live market prices before execution.",
        "",
        "## 1. Executive Summary",
        "",
        _executive_summary(rankings, allocation, data_stale, best_strategy),
        "",
        "## 2. Data Sources Used",
        "",
        _source_summary(source_log),
        "",
        "## 3. Data Limitations",
        "",
        _limitations(source_log, quality, data_stale),
        "",
        "## 4. Latest Signal Table",
        "",
        signal_table,
        "",
        "## 5. Backtest Summary",
        "",
        backtest_summary,
        "",
        "## 6. Recommended Allocation",
        "",
        _allocation_table(allocation),
        "",
        "## 7. Trade Plan For Each Ticker",
        "",
        _trade_plans(rankings, allocation),
        "",
        "## 8. Risk Controls",
        "",
        _risk_controls(),
        "",
        "## 9. Scenario Analysis",
        "",
        _scenario_analysis(rankings, allocation),
        "",
        "## 10. Clear Statement Of Uncertainty",
        "",
        "The recommendation is based on historical daily OHLCV evidence, simple interpretable signals, and the latest available data in this environment. It cannot know future news, policy shocks, earnings surprises, foreign-flow regime shifts, liquidity gaps, or corporate actions after the latest retrieved data point. If live market data differs from these inputs, recompute the workflow before trading.",
        "",
    ]
    return "\n".join(lines)


def _data_staleness_notice(quality: pd.DataFrame) -> bool:
    if quality.empty or "end_date" not in quality:
        return True
    end_dates = pd.to_datetime(quality["end_date"], errors="coerce")
    if end_dates.dropna().empty:
        return True
    return bool(end_dates.max() < pd.Timestamp("2026-05-01"))


def _allocation(rankings: pd.DataFrame, data_stale: bool) -> dict[str, float]:
    allocation = {ticker: 0.0 for ticker in TICKERS}
    allocation["Cash"] = 100.0
    if data_stale or rankings.empty:
        return allocation
    buy_hold = rankings[rankings["action"].isin(["Buy", "Hold"])].copy()
    buy_hold = buy_hold[buy_hold["score"] > 0]
    if buy_hold.empty:
        return allocation
    buy_hold["raw_weight"] = buy_hold["score"].clip(lower=0)
    buy_hold["cap"] = buy_hold["max_position"].fillna(0) * 100
    invest_budget = 70.0 if str(buy_hold["market_regime"].iloc[0]) == "bullish" else 45.0
    total = buy_hold["raw_weight"].sum()
    used = 0.0
    for _, row in buy_hold.sort_values("score", ascending=False).iterrows():
        weight = min(float(row["cap"]), invest_budget * float(row["raw_weight"]) / total)
        allocation[str(row["ticker"])] = round(weight, 1)
        used += allocation[str(row["ticker"])]
    allocation["Cash"] = round(100.0 - used, 1)
    diff = round(100.0 - sum(allocation.values()), 1)
    allocation["Cash"] = round(allocation["Cash"] + diff, 1)
    return allocation


def _best_strategy(metrics: pd.DataFrame) -> str:
    if metrics.empty:
        return "cash_preserving"
    base = metrics[(metrics["cost_per_side"].round(4) == 0.002) & (metrics["holding_period_trading_days"].isin([20, 21]))]
    if base.empty:
        base = metrics
    usable = base.replace([np.inf, -np.inf], np.nan).dropna(subset=["sharpe_ratio"], how="all")
    if usable.empty:
        return "cash_preserving"
    return str(usable.sort_values(["sharpe_ratio", "max_drawdown"], ascending=[False, False]).iloc[0]["strategy"])


def _signal_table(rankings: pd.DataFrame) -> str:
    if rankings.empty:
        return "No latest signal table is available."
    cols = [
        "date",
        "ticker",
        "action",
        "score",
        "close",
        "return_5d",
        "return_10d",
        "return_20d",
        "return_60d",
        "distance_ma_20d",
        "distance_ma_50d",
        "rsi_14",
        "bollinger_z_20d",
        "realized_vol_20d",
        "atr_14",
        "max_drawdown_20d",
        "avg_volume_20d",
        "avg_traded_value_20d",
        "volume_vs_avg_20d",
        "market_regime",
        "relative_strength_20d_vs_vnindex",
        "liquidity_filter",
    ]
    available = [col for col in cols if col in rankings.columns]
    return _to_markdown(rankings.loc[:, available], floatfmt=".4f")


def _backtest_summary(metrics: pd.DataFrame) -> str:
    if metrics.empty:
        return "Backtesting could not run because no usable clean price table was available."
    base = metrics[metrics["cost_per_side"].round(4) == 0.002].copy()
    if base.empty:
        base = metrics.copy()
    best = base.sort_values(["sharpe_ratio", "total_return"], ascending=False).head(5)
    cols = [
        "strategy",
        "holding_period_trading_days",
        "n_invested_trades",
        "total_return",
        "annualized_volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown",
        "hit_rate",
        "average_win",
        "average_loss",
        "average_turnover",
        "worst_5d_loss",
        "worst_10d_loss",
        "mean_return_vnindex_above_ma50",
        "mean_return_vnindex_below_ma50",
    ]
    return _to_markdown(best.loc[:, cols], floatfmt=".4f")


def _executive_summary(
    rankings: pd.DataFrame,
    allocation: dict[str, float],
    data_stale: bool,
    best_strategy: str,
) -> str:
    if data_stale:
        return (
            "Available data is stale or incomplete relative to 2026-05-19, so the evidence-based plan defaults to capital preservation: no new entries until live data is refreshed and the filters pass."
        )
    buys = rankings[rankings["action"] == "Buy"]["ticker"].tolist() if not rankings.empty else []
    cash = allocation.get("Cash", 100.0)
    buy_text = ", ".join(buys) if buys else "none"
    return (
        f"The strongest tested framework is `{best_strategy}` under the base 0.20% one-way cost assumption. Current Buy candidates: {buy_text}. The proposed portfolio keeps {cash:.1f}% in cash unless entry filters trigger at live prices."
    )


def _source_summary(source_log: pd.DataFrame) -> str:
    if source_log.empty:
        return "No source log was created."
    summary = (
        source_log.groupby(["source", "status"], as_index=False)
        .agg(symbols=("symbol", "count"), rows=("rows", "sum"))
        .sort_values(["source", "status"])
    )
    return _to_markdown(summary)


def _limitations(source_log: pd.DataFrame, quality: pd.DataFrame, data_stale: bool) -> str:
    lines = []
    if data_stale:
        lines.append("- Latest retrieved data appears stale versus 2026-05-19; forward recommendations must be recomputed with live data before execution.")
    lines.append(
        "- Sector, foreign-flow, earnings, and corporate-action fields were not available through a stable parsed endpoint in this run; page probes were saved under `data/raw/`, and the model uses OHLCV/liquidity/regime evidence only."
    )
    lines.append(
        "- Preferred cleaned prices come from `vnstock`; the source log marks them as unadjusted/unconfirmed for corporate-action adjustment."
    )
    if not quality.empty:
        lines.append(_to_markdown(quality))
    failed = source_log[source_log["status"] != "succeeded"] if not source_log.empty else pd.DataFrame()
    if not failed.empty:
        lines.append("")
        lines.append("Failed or partial source attempts:")
        lines.append(_to_markdown(failed.loc[:, ["source", "symbol", "message"]]))
    return "\n".join(lines) if lines else "No material data limitations were detected by the automated checks."


def _allocation_table(allocation: dict[str, float]) -> str:
    frame = pd.DataFrame(
        [{"asset": asset, "allocation_pct": weight} for asset, weight in allocation.items()]
    )
    return _to_markdown(frame, floatfmt=".1f")


def _trade_plans(rankings: pd.DataFrame, allocation: dict[str, float]) -> str:
    if rankings.empty:
        return "No ticker trade plans are available because no latest ranking table exists."
    lines = []
    for _, row in rankings.iterrows():
        ticker = str(row["ticker"])
        close = float(row.get("close", np.nan))
        atr = float(row.get("atr_14", np.nan))
        vol = float(row.get("realized_vol_20d", np.nan))
        action = str(row.get("action", "Watchlist only"))
        entry = _entry_rule(row)
        stop = close - 1.5 * atr if np.isfinite(close) and np.isfinite(atr) else np.nan
        take_profit_low = close + 2.0 * atr if np.isfinite(close) and np.isfinite(atr) else np.nan
        take_profit_high = close + 3.0 * atr if np.isfinite(close) and np.isfinite(atr) else np.nan
        lines.extend(
            [
                f"### {ticker}: {action}",
                "",
                f"- Allocation: {allocation.get(ticker, 0.0):.1f}%; maximum position size: {float(row.get('max_position', 0.0)) * 100:.1f}%.",
                f"- Entry condition: {entry}",
                f"- Initial stop-loss: {stop:.2f} or 6% below entry, whichever is tighter, after confirming current tick size rules.",
                f"- Trailing stop: trail by 1.5 x ATR-14 after price closes above entry by at least 1 x ATR.",
                f"- Take-profit zone: {take_profit_low:.2f} to {take_profit_high:.2f}; scale out rather than all-or-nothing.",
                f"- Early exit: close below 20-day moving average, MACD histogram turns negative after entry, VN-Index enters bearish regime, or realized volatility spikes above {max(vol * 1.5, 0.45):.2f}.",
                "- Do not enter: liquidity filter fails, latest close is below the 50-day moving average, VN-Index is below its 50-day average with negative 20-day return, or the source data is stale.",
                "",
            ]
        )
    return "\n".join(lines)


def _entry_rule(row: pd.Series) -> str:
    action = str(row.get("action", "Watchlist only"))
    if action == "Buy":
        return "enter on next close above the latest close with volume at least 1.1 x 20-day average, or on a pullback that holds above the 20-day moving average."
    if action == "Hold":
        return "add only if price reclaims the 20-day moving average and relative strength versus VN-Index remains positive."
    if action == "Reduce":
        return "no new entry; reduce into strength unless price recovers above the 20-day and 50-day averages."
    if action == "Avoid":
        return "no entry during this window unless the workflow is recomputed and all trend, liquidity, and risk filters pass."
    return "watch for RSI recovery above 40 or a Bollinger z-score reset above -1.0 with market regime not bearish."


def _risk_controls() -> str:
    return "\n".join(
        [
            "- Base transaction cost assumption: 0.20% per side; sensitivity tested at 0.10%, 0.30%, and 0.50%.",
            "- Keep total invested exposure at or below the recommended allocation; unused budget remains cash.",
            "- No averaging down after a stop. Re-entry requires a fresh close back above the entry trigger.",
            "- Review positions daily for gap risk, corporate-action notices, and abnormal zero-volume/stale-price days.",
            "- If every ticker fails trend, liquidity, or risk-adjusted momentum filters, hold 100% cash.",
        ]
    )


def _scenario_analysis(rankings: pd.DataFrame, allocation: dict[str, float]) -> str:
    leaders = rankings.head(2)["ticker"].tolist() if not rankings.empty else []
    leader_text = ", ".join(leaders) if leaders else "no ranked leaders"
    return "\n".join(
        [
            "1. Bullish VN-Index regime: deploy toward the recommended allocation, prioritizing ranked leaders "
            f"({leader_text}) and allowing breakout entries with volume confirmation.",
            "2. Sideways / range-bound regime: halve new entries, prefer pullbacks to the 20-day moving average, and take profits at the lower end of the ATR target zone.",
            "3. Bearish / risk-off regime: do not open new long positions; reduce or exit positions that close below their 20-day average and raise cash toward 100%.",
        ]
    )


def _project_readme(source_log: pd.DataFrame, quality: pd.DataFrame) -> str:
    return "\n".join(
        [
            "# VCB BID BVH VGI 30-Day Quant Research",
            "",
            f"Analysis date: {ANALYSIS_DATE}.",
            "",
            "Run order:",
            "",
            "```bash",
            ".venv/bin/python data_fetch.py",
            ".venv/bin/python clean_data.py",
            ".venv/bin/python features.py",
            ".venv/bin/python backtest.py",
            ".venv/bin/python rank_signals.py",
            ".venv/bin/python generate_report.py",
            "```",
            "",
            "Key outputs:",
            "",
            "- `data/raw/source_log.csv`",
            "- `data/clean/clean_prices.csv`",
            "- `results/latest_features.csv`",
            "- `results/backtest_metrics.csv`",
            "- `results/strategy_comparison.md`",
            f"- `results/recommendation_{ANALYSIS_DATE}.md`",
            "",
            "Data source status:",
            "",
            _source_summary(source_log),
            "",
            "Data quality:",
            "",
            _to_markdown(quality) if not quality.empty else "No quality table available.",
            "",
        ]
    )


def _to_markdown(frame: pd.DataFrame, *, floatfmt: str = ".4f") -> str:
    if frame.empty:
        return "_No rows._"
    clean = frame.copy()
    for column in clean.columns:
        if pd.api.types.is_float_dtype(clean[column]):
            clean[column] = clean[column].map(
                lambda value: "" if pd.isna(value) else format(float(value), floatfmt)
            )
        else:
            clean[column] = clean[column].map(lambda value: "" if pd.isna(value) else str(value))
    headers = [str(column) for column in clean.columns]
    rows = clean.astype(str).values.tolist()
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def fmt_row(values: list[str]) -> str:
        cells = [values[index].ljust(widths[index]) for index in range(len(values))]
        return "| " + " | ".join(cells) + " |"

    separator = "| " + " | ".join("-" * width for width in widths) + " |"
    return "\n".join([fmt_row(headers), separator, *[fmt_row(row) for row in rows]])


if __name__ == "__main__":
    run_generate_report()
