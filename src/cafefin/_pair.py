"""Shared utilities for pair-centric analysis modules."""

from __future__ import annotations

from collections.abc import Sequence
from math import log

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Ticker validation
# ---------------------------------------------------------------------------

_DEFAULT_PAIR: tuple[str, str] = ("VHM", "VIC")


def validate_pair(tickers: Sequence[str]) -> tuple[str, str]:
    """Normalize and validate a ticker pair.

    Accepts any two distinct ticker strings.  Returns an uppercased,
    whitespace-stripped pair.
    """
    normalized = tuple(t.strip().upper() for t in tickers)
    if len(normalized) != 2:
        raise ValueError(
            f"Exactly two tickers are required for pair analysis, got {len(normalized)}."
        )
    if normalized[0] == normalized[1]:
        raise ValueError(
            f"The two tickers must be distinct, got '{normalized[0]}' twice."
        )
    return (normalized[0], normalized[1])


def other_ticker(pair: tuple[str, str], current: str) -> str:
    """Return the ticker in *pair* that is not *current*."""
    if current == pair[0]:
        return pair[1]
    if current == pair[1]:
        return pair[0]
    raise ValueError(f"'{current}' is not in the pair {pair}.")


# ---------------------------------------------------------------------------
# Column-name helpers
# ---------------------------------------------------------------------------


def return_col(ticker: str) -> str:
    """Return column name for a ticker's log-return series."""
    return f"ret_{ticker.lower()}"


def vol_col(ticker: str, window: int) -> str:
    """Return column name for rolling volatility."""
    return f"{ticker.lower()}_vol_{window}"


def lag_col(ticker: str, lag: int) -> str:
    """Return column name for a lagged return."""
    return f"{ticker.lower()}_ret_lag_{lag}"


def log_col(ticker: str) -> str:
    """Return column name for a log-price series."""
    return f"log_{ticker.lower()}"


def beta_col(t1: str, t2: str, window: int) -> str:
    """Return column name for a regression beta (t1 on t2)."""
    return f"beta_{t1.lower()}_on_{t2.lower()}_{window}"


def gap_col(ticker: str, suffix: str) -> str:
    """Return column name for a gap-event metric.

    Uses uppercase ticker to match event-type naming conventions
    (e.g. ``VHM_gap_up``).
    """
    return f"{ticker}_{suffix}"


# ---------------------------------------------------------------------------
# Vendor symbol mapping
# ---------------------------------------------------------------------------

_YAHOO_VN_SUFFIX = ".VN"


def vendor_symbol(
    ticker: str,
    source: str,
    vendor_map: dict[str, str] | None = None,
) -> str:
    """Map a local ticker to a vendor-specific symbol.

    When *vendor_map* is provided the lookup is exact.  Otherwise a
    convention is applied:

    * ``yahoo``   → ``{TICKER}.VN``
    * ``vnstock`` → ``{TICKER}`` (identity)
    """
    if vendor_map is not None:
        upper = ticker.upper()
        if upper in vendor_map:
            return vendor_map[upper]
    if source == "yahoo":
        return f"{ticker.upper()}{_YAHOO_VN_SUFFIX}"
    if source == "vnstock":
        return ticker.upper()
    raise ValueError(f"Unsupported data source: {source!r}")


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------


def build_log_price_frame(
    prices: pd.DataFrame,
    tickers: tuple[str, str],
) -> pd.DataFrame:
    """Build a log-price DataFrame with a ``date`` column.

    *prices* must contain columns matching each ticker symbol and a
    ``date`` column.
    """
    return pd.DataFrame(
        {
            "date": prices["date"],
            log_col(tickers[0]): np.log(prices[tickers[0]].astype("float64")),
            log_col(tickers[1]): np.log(prices[tickers[1]].astype("float64")),
        }
    )


def build_log_price_columns(
    prices: pd.DataFrame,
    tickers: tuple[str, str],
) -> pd.DataFrame:
    """Build a log-price DataFrame *without* a date column.

    Useful inside ``build_feature_frame`` where the date lives on the
    outer frame already.
    """
    return pd.DataFrame(
        {
            log_col(tickers[0]): prices[tickers[0]].map(log),
            log_col(tickers[1]): prices[tickers[1]].map(log),
        }
    )


def serialize_dates(
    frame: pd.DataFrame,
    columns: Sequence[str] = ("date",),
) -> pd.DataFrame:
    """Render datetime *columns* as ISO-date strings for CSV output."""
    serialized = frame.copy()
    for column in columns:
        if column in serialized.columns:
            serialized[column] = pd.to_datetime(serialized[column]).dt.strftime(
                "%Y-%m-%d"
            )
    return serialized


__all__ = [
    "beta_col",
    "build_log_price_columns",
    "build_log_price_frame",
    "gap_col",
    "lag_col",
    "log_col",
    "other_ticker",
    "return_col",
    "serialize_dates",
    "validate_pair",
    "vendor_symbol",
    "vol_col",
]
