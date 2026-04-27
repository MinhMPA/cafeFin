"""Tests for data fetching, normalization, validation, and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cafefin.data import (
    RAW_COLUMNS,
    DataValidationError,
    build_adj_close_wide,
    map_local_to_vendor_symbols,
    normalize_vnstock_prices,
    normalize_yahoo_prices,
    run_fetch_pipeline,
    write_price_outputs,
)


def make_download_frame(*, include_missing_adj_close: bool = False) -> pd.DataFrame:
    """Create synthetic yfinance-style multi-index OHLCV data."""
    index = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    columns = pd.MultiIndex.from_tuples(
        [
            ("VHM.VN", "Open"),
            ("VHM.VN", "High"),
            ("VHM.VN", "Low"),
            ("VHM.VN", "Close"),
            ("VHM.VN", "Adj Close"),
            ("VHM.VN", "Volume"),
            ("VIC.VN", "Open"),
            ("VIC.VN", "High"),
            ("VIC.VN", "Low"),
            ("VIC.VN", "Close"),
            ("VIC.VN", "Adj Close"),
            ("VIC.VN", "Volume"),
        ]
    )
    vic_adj_close = None if include_missing_adj_close else 20.4
    values = [
        [10.0, 11.0, 9.5, 10.5, 10.2, 1000, 20.0, 20.5, 19.5, 20.2, 20.1, 2000],
        [
            10.5,
            11.2,
            10.1,
            10.7,
            10.4,
            1100,
            20.2,
            20.8,
            19.8,
            20.5,
            vic_adj_close,
            2100,
        ],
        [10.8, 11.4, 10.4, 11.0, 10.8, 1200, 20.6, 21.0, 20.1, 20.9, 20.7, 2200],
    ]
    return pd.DataFrame(values, index=index, columns=columns)


def make_vnstock_frame(*, include_adj_close: bool = False) -> pd.DataFrame:
    """Create synthetic vnstock-style OHLCV data for one ticker."""
    frame = pd.DataFrame(
        {
            "time": ["2024-01-02", "2024-01-03", "2024-01-04"],
            "open": [10.0, 10.5, 10.8],
            "high": [11.0, 11.2, 11.4],
            "low": [9.5, 10.1, 10.4],
            "close": [10.2, 10.4, 10.8],
            "volume": [1000, 1100, 1200],
        }
    )
    if include_adj_close:
        frame["adj_close"] = [10.15, 10.35, 10.75]
    return frame


def test_map_local_to_vendor_symbols_uses_yahoo_suffixes() -> None:
    """Local tickers should map to Yahoo vendor symbols via .VN convention."""
    assert map_local_to_vendor_symbols(["VHM", "VIC"]) == {
        "VHM": "VHM.VN",
        "VIC": "VIC.VN",
    }


def test_map_local_to_vendor_symbols_uses_identity_for_vnstock() -> None:
    """vnstock should use the local ticker symbol as the vendor symbol."""
    assert map_local_to_vendor_symbols(["VHM", "VIC"], source="vnstock") == {
        "VHM": "VHM",
        "VIC": "VIC",
    }


def test_map_local_to_vendor_symbols_accepts_arbitrary_tickers() -> None:
    """Any tickers should be accepted, not just VHM/VIC."""
    assert map_local_to_vendor_symbols(["FPT", "MWG"]) == {
        "FPT": "FPT.VN",
        "MWG": "MWG.VN",
    }
    assert map_local_to_vendor_symbols(["FPT", "MWG"], source="vnstock") == {
        "FPT": "FPT",
        "MWG": "MWG",
    }


def test_normalize_yahoo_prices_returns_required_schema() -> None:
    """Normalize synthetic Yahoo data into the long-form project schema."""
    normalized = normalize_yahoo_prices(
        make_download_frame(),
        ticker_map={"VHM": "VHM.VN", "VIC": "VIC.VN"},
    )

    assert list(normalized.columns) == list(RAW_COLUMNS)
    assert normalized["ticker"].tolist() == ["VHM", "VIC", "VHM", "VIC", "VHM", "VIC"]
    assert normalized["vendor_symbol"].tolist() == [
        "VHM.VN",
        "VIC.VN",
        "VHM.VN",
        "VIC.VN",
        "VHM.VN",
        "VIC.VN",
    ]
    assert normalized["source"].tolist() == ["yahoo"] * 6
    assert normalized["date"].tolist() == sorted(normalized["date"].tolist())


def test_build_adj_close_wide_uses_local_ticker_columns() -> None:
    """Wide adjusted-close output should match downstream expectations."""
    normalized = normalize_yahoo_prices(
        make_download_frame(),
        ticker_map={"VHM": "VHM.VN", "VIC": "VIC.VN"},
    )

    wide = build_adj_close_wide(normalized)

    assert list(wide.columns) == ["date", "VHM", "VIC"]
    assert wide["date"].tolist() == sorted(wide["date"].tolist())
    assert wide.loc[wide["date"] == pd.Timestamp("2024-01-03"), "VIC"].item() == 20.4


def test_normalize_vnstock_prices_uses_close_as_adj_close_when_missing() -> None:
    """vnstock rows should fall back from close to adj_close when needed."""
    downloaded = {"VHM": make_vnstock_frame(), "VIC": make_vnstock_frame()}

    normalized, warnings = normalize_vnstock_prices(
        downloaded,
        ticker_map={"VHM": "VHM", "VIC": "VIC"},
    )

    assert list(normalized.columns) == list(RAW_COLUMNS)
    assert normalized["source"].tolist() == ["vnstock"] * 6
    assert normalized["vendor_symbol"].tolist() == [
        "VHM",
        "VIC",
        "VHM",
        "VIC",
        "VHM",
        "VIC",
    ]
    assert normalized["adj_close"].tolist() == normalized["close"].tolist()
    assert len(warnings) == 2
    assert "close was used as adj_close for VHM" in warnings[0]


def test_normalize_vnstock_prices_preserves_explicit_adj_close() -> None:
    """When vnstock provides adjusted closes, they should be preserved."""
    downloaded = {
        "VHM": make_vnstock_frame(include_adj_close=True),
        "VIC": make_vnstock_frame(include_adj_close=True),
    }

    normalized, warnings = normalize_vnstock_prices(
        downloaded,
        ticker_map={"VHM": "VHM", "VIC": "VIC"},
    )

    assert warnings == []
    assert normalized.loc[normalized["ticker"] == "VHM", "adj_close"].tolist() == [
        10.15,
        10.35,
        10.75,
    ]


def test_write_price_outputs_creates_csv_and_metadata_files(tmp_path: Path) -> None:
    """Persist raw, processed, and metadata outputs in the expected directories."""
    normalized = normalize_yahoo_prices(
        make_download_frame(),
        ticker_map={"VHM": "VHM.VN", "VIC": "VIC.VN"},
    )
    wide = build_adj_close_wide(normalized)
    metadata = {
        "source": "yahoo",
        "provenance": "yfinance",
        "tickers": ["VHM", "VIC"],
        "vendor_symbols": {"VHM": "VHM.VN", "VIC": "VIC.VN"},
        "start": "2018-01-01",
        "end": None,
        "generated_at": "2026-04-26T08:00:00+00:00",
        "raw_path": "data/raw/yahoo_prices.csv",
        "processed_path": "data/processed/adj_close.csv",
    }

    raw_path, processed_path, metadata_path = write_price_outputs(
        normalized,
        wide,
        root=tmp_path,
        metadata=metadata,
        force=True,
    )

    assert raw_path == tmp_path / "data" / "raw" / "yahoo_prices.csv"
    assert processed_path == tmp_path / "data" / "processed" / "adj_close.csv"
    assert metadata_path == tmp_path / "data" / "processed" / "metadata.json"
    assert raw_path.exists()
    assert processed_path.exists()
    assert metadata_path.exists()

    raw_frame = pd.read_csv(raw_path)
    wide_frame = pd.read_csv(processed_path)
    payload = json.loads(metadata_path.read_text())
    assert list(raw_frame.columns) == list(RAW_COLUMNS)
    assert list(wide_frame.columns) == ["date", "VHM", "VIC"]
    assert payload["provenance"] == "yfinance"
    assert payload["vendor_symbols"]["VHM"] == "VHM.VN"


def test_run_fetch_pipeline_uses_injected_downloader_and_writes_outputs(
    tmp_path: Path,
) -> None:
    """Pipeline should be testable without network calls."""

    def fake_downloader(
        *, vendor_symbols: tuple[str, str], start: str | None, end: str | None
    ) -> pd.DataFrame:
        assert vendor_symbols == ("VHM.VN", "VIC.VN")
        assert start == "2024-01-01"
        assert end == "2024-01-31"
        return make_download_frame()

    result = run_fetch_pipeline(
        root=tmp_path,
        start="2024-01-01",
        end="2024-01-31",
        tickers=("VHM", "VIC"),
        source="yahoo",
        force=True,
        downloader=fake_downloader,
        min_overlap_dates=3,
    )

    assert result.raw_rows == 6
    assert result.processed_rows == 3
    assert result.raw_path.exists()
    assert result.processed_path.exists()
    assert result.metadata_path.exists()
    assert result.warnings == []
    assert result.start_date == pd.Timestamp("2024-01-02")
    assert result.end_date == pd.Timestamp("2024-01-04")
    assert result.source == "yahoo"
    assert result.provenance == "yfinance"
    assert result.vendor_symbols == {"VHM": "VHM.VN", "VIC": "VIC.VN"}

    payload = json.loads(result.metadata_path.read_text())
    assert payload["source"] == "yahoo"
    assert payload["provenance"] == "yfinance"
    assert payload["tickers"] == ["VHM", "VIC"]


def test_run_fetch_pipeline_dispatches_to_vnstock_downloader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """source=vnstock should dispatch to the vnstock adapter by default."""

    def fake_vnstock_downloader(
        *, vendor_symbols: tuple[str, str], start: str | None, end: str | None
    ) -> dict[str, pd.DataFrame]:
        assert vendor_symbols == ("VHM", "VIC")
        assert start == "2024-01-01"
        assert end is None
        return {"VHM": make_vnstock_frame(), "VIC": make_vnstock_frame()}

    monkeypatch.setattr(
        "cafefin.data.download_vnstock_prices", fake_vnstock_downloader
    )

    result = run_fetch_pipeline(
        root=tmp_path,
        start="2024-01-01",
        tickers=("VHM", "VIC"),
        source="vnstock",
        force=True,
        min_overlap_dates=3,
    )

    assert result.source == "vnstock"
    assert result.provenance == "vnstock"
    assert result.vendor_symbols == {"VHM": "VHM", "VIC": "VIC"}
    assert result.raw_path.name == "vnstock_prices.csv"
    payload = json.loads(result.metadata_path.read_text())
    assert payload["source"] == "vnstock"
    assert payload["provenance"] == "vnstock"
    assert len(payload["warnings"]) == 2


def test_run_fetch_pipeline_vnstock_missing_dependency_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Missing vnstock should produce the documented install message."""

    def missing_dependency() -> object:
        raise ModuleNotFoundError("No module named 'vnstock'")

    monkeypatch.setattr("cafefin.data._load_vnstock_quote_class", missing_dependency)

    with pytest.raises(
        DataValidationError, match="vnstock is required for --source vnstock"
    ):
        run_fetch_pipeline(
            root=tmp_path,
            start="2024-01-01",
            tickers=("VHM", "VIC"),
            source="vnstock",
            force=True,
            min_overlap_dates=3,
        )


def test_run_fetch_pipeline_raises_on_empty_data(tmp_path: Path) -> None:
    """Empty Yahoo responses should fail with a clear validation error."""

    def empty_downloader(**_: object) -> pd.DataFrame:
        return pd.DataFrame()

    with pytest.raises(
        DataValidationError, match="Downloaded Yahoo Finance data is empty"
    ):
        run_fetch_pipeline(
            root=tmp_path,
            tickers=("VHM", "VIC"),
            source="yahoo",
            force=True,
            downloader=empty_downloader,
            min_overlap_dates=1,
        )


def test_run_fetch_pipeline_raises_on_missing_adj_close(tmp_path: Path) -> None:
    """Missing adjusted close values should fail the real-data fetch pipeline."""

    def fake_downloader(**_: object) -> pd.DataFrame:
        return make_download_frame(include_missing_adj_close=True)

    with pytest.raises(DataValidationError, match="Adjusted close data is missing"):
        run_fetch_pipeline(
            root=tmp_path,
            tickers=("VHM", "VIC"),
            source="yahoo",
            force=True,
            downloader=fake_downloader,
            min_overlap_dates=3,
        )
