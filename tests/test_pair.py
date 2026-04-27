"""Tests for shared pair utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cafefin._pair import (
    beta_col,
    build_log_price_columns,
    build_log_price_frame,
    gap_col,
    lag_col,
    log_col,
    other_ticker,
    return_col,
    serialize_dates,
    validate_pair,
    vendor_symbol,
    vol_col,
)

# ---------------------------------------------------------------------------
# validate_pair
# ---------------------------------------------------------------------------


class TestValidatePair:
    def test_uppercases_and_strips(self) -> None:
        assert validate_pair(("  fpt ", "mwg")) == ("FPT", "MWG")

    def test_rejects_single_ticker(self) -> None:
        with pytest.raises(ValueError, match="Exactly two"):
            validate_pair(("VHM",))

    def test_rejects_three_tickers(self) -> None:
        with pytest.raises(ValueError, match="Exactly two"):
            validate_pair(("VHM", "VIC", "FPT"))

    def test_rejects_duplicate(self) -> None:
        with pytest.raises(ValueError, match="distinct"):
            validate_pair(("VHM", "VHM"))

    def test_accepts_any_pair(self) -> None:
        assert validate_pair(("FPT", "MWG")) == ("FPT", "MWG")
        assert validate_pair(("AAPL", "MSFT")) == ("AAPL", "MSFT")


# ---------------------------------------------------------------------------
# other_ticker
# ---------------------------------------------------------------------------


class TestOtherTicker:
    def test_returns_complement(self) -> None:
        pair = ("VHM", "VIC")
        assert other_ticker(pair, "VHM") == "VIC"
        assert other_ticker(pair, "VIC") == "VHM"

    def test_raises_on_unknown(self) -> None:
        with pytest.raises(ValueError, match="not in the pair"):
            other_ticker(("VHM", "VIC"), "FPT")


# ---------------------------------------------------------------------------
# Column name helpers
# ---------------------------------------------------------------------------


class TestColumnHelpers:
    def test_return_col(self) -> None:
        assert return_col("VHM") == "ret_vhm"
        assert return_col("FPT") == "ret_fpt"

    def test_vol_col(self) -> None:
        assert vol_col("VHM", 20) == "vhm_vol_20"
        assert vol_col("MWG", 60) == "mwg_vol_60"

    def test_lag_col(self) -> None:
        assert lag_col("VHM", 1) == "vhm_ret_lag_1"
        assert lag_col("FPT", 10) == "fpt_ret_lag_10"

    def test_log_col(self) -> None:
        assert log_col("VHM") == "log_vhm"
        assert log_col("FPT") == "log_fpt"

    def test_beta_col(self) -> None:
        assert beta_col("VHM", "VIC", 60) == "beta_vhm_on_vic_60"
        assert beta_col("FPT", "MWG", 120) == "beta_fpt_on_mwg_120"

    def test_gap_col(self) -> None:
        assert gap_col("VHM", "gap_up") == "VHM_gap_up"
        assert gap_col("FPT", "gap_z") == "FPT_gap_z"


# ---------------------------------------------------------------------------
# vendor_symbol
# ---------------------------------------------------------------------------


class TestVendorSymbol:
    def test_yahoo_convention(self) -> None:
        assert vendor_symbol("VHM", "yahoo") == "VHM.VN"
        assert vendor_symbol("FPT", "yahoo") == "FPT.VN"

    def test_vnstock_identity(self) -> None:
        assert vendor_symbol("VHM", "vnstock") == "VHM"
        assert vendor_symbol("fpt", "vnstock") == "FPT"

    def test_explicit_map_overrides(self) -> None:
        custom = {"VHM": "VHM-CUSTOM", "FPT": "FPT-X"}
        assert vendor_symbol("VHM", "yahoo", vendor_map=custom) == "VHM-CUSTOM"
        assert vendor_symbol("FPT", "vnstock", vendor_map=custom) == "FPT-X"

    def test_fallback_when_not_in_map(self) -> None:
        custom = {"VHM": "VHM-CUSTOM"}
        assert vendor_symbol("FPT", "yahoo", vendor_map=custom) == "FPT.VN"

    def test_rejects_unknown_source(self) -> None:
        with pytest.raises(ValueError, match="Unsupported data source"):
            vendor_symbol("VHM", "bloomberg")


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------


class TestBuildLogPriceFrame:
    def test_produces_log_columns_with_date(self) -> None:
        prices = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=3),
                "AA": [100, 110, 121],
                "BB": [50, 55, 60],
            }
        )
        result = build_log_price_frame(prices, ("AA", "BB"))
        assert list(result.columns) == ["date", "log_aa", "log_bb"]
        assert result["log_aa"].iloc[0] == pytest.approx(np.log(100))
        assert result["log_bb"].iloc[2] == pytest.approx(np.log(60))


class TestBuildLogPriceColumns:
    def test_produces_log_columns_without_date(self) -> None:
        prices = pd.DataFrame({"XX": [100, 200], "YY": [50, 100]})
        result = build_log_price_columns(prices, ("XX", "YY"))
        assert list(result.columns) == ["log_xx", "log_yy"]
        assert "date" not in result.columns


class TestSerializeDates:
    def test_default_date_column(self) -> None:
        frame = pd.DataFrame(
            {"date": pd.to_datetime(["2024-01-01", "2024-06-15"]), "val": [1, 2]}
        )
        result = serialize_dates(frame)
        assert result["date"].iloc[0] == "2024-01-01"
        assert result["date"].iloc[1] == "2024-06-15"

    def test_custom_columns(self) -> None:
        frame = pd.DataFrame(
            {
                "event_date": pd.to_datetime(["2024-01-01"]),
                "forecast_date": pd.to_datetime(["2024-02-01"]),
            }
        )
        result = serialize_dates(frame, columns=("event_date", "forecast_date"))
        assert result["event_date"].iloc[0] == "2024-01-01"
        assert result["forecast_date"].iloc[0] == "2024-02-01"

    def test_skips_missing_column(self) -> None:
        frame = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "val": [1]})
        result = serialize_dates(frame, columns=("date", "nonexistent"))
        assert result["date"].iloc[0] == "2024-01-01"
