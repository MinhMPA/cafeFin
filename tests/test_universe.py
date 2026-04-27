"""Tests for universe configuration and multi-ticker fetching."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from cafefin.diagnostics import DataValidationError
from cafefin.universe import (
    active_universe_tickers,
    load_universe,
    run_fetch_universe_pipeline,
    write_universe_template,
)


def test_write_universe_template_creates_expected_columns(tmp_path: Path) -> None:
    """The default universe template should be editable and well-formed."""
    output = tmp_path / "configs" / "vn30_universe.csv"

    result = write_universe_template(output=output)

    frame = pd.read_csv(output)
    assert result.output_path == output
    assert result.row_count >= 10
    assert list(frame.columns) == ["ticker", "name", "exchange", "sector", "active"]
    assert {"VHM", "VIC", "VNM", "HPG", "VCB"}.issubset(set(frame["ticker"]))


def test_active_universe_tickers_filters_on_active_flag(tmp_path: Path) -> None:
    """Only active tickers should be returned from the universe config."""
    universe_path = tmp_path / "universe.csv"
    universe_path.write_text(
        "\n".join(
            [
                "ticker,name,exchange,sector,active",
                "VHM,VHM,HOSE,Real Estate,1",
                "VIC,VIC,HOSE,Conglomerate,true",
                "HPG,HPG,HOSE,Materials,0",
            ]
        )
    )

    loaded = load_universe(universe_path)

    assert loaded["active"].tolist() == [True, True, False]
    assert active_universe_tickers(universe_path) == ("VHM", "VIC")


def test_run_fetch_universe_pipeline_writes_processed_outputs(tmp_path: Path) -> None:
    """Universe fetch should be testable without live network access."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "\n".join(
            [
                "ticker,name,exchange,sector,active",
                "VHM,VHM,HOSE,Real Estate,1",
                "VIC,VIC,HOSE,Conglomerate,1",
                "HPG,HPG,HOSE,Materials,1",
            ]
        )
    )

    def fake_downloader(
        *, vendor_symbols: tuple[str, ...], start: str | None, end: str | None
    ) -> dict[str, pd.DataFrame]:
        assert start == "2020-01-01"
        assert end is None
        symbol = vendor_symbols[0]
        if symbol == "HPG":
            raise RuntimeError("mock failure")
        return {
            symbol: pd.DataFrame(
                {
                    "time": ["2020-01-02", "2020-01-03", "2020-01-06"],
                    "open": [10.0, 10.2, 10.4],
                    "high": [10.5, 10.7, 10.9],
                    "low": [9.8, 10.0, 10.2],
                    "close": [10.1, 10.3, 10.5],
                    "volume": [1000, 1100, 1200],
                }
            )
        }

    result = run_fetch_universe_pipeline(
        root=tmp_path,
        universe=universe_path,
        start="2020-01-01",
        source="vnstock",
        force=True,
        downloader=fake_downloader,
    )

    assert result.raw_rows == 6
    assert result.processed_rows == 3
    assert result.valid_tickers == ("VHM", "VIC")
    assert result.failed_tickers == ("HPG",)
    assert result.raw_path.exists()
    assert (result.processed_dir / "adj_close.csv").exists()
    assert (result.processed_dir / "close.csv").exists()
    assert (result.processed_dir / "open.csv").exists()
    assert (result.processed_dir / "volume.csv").exists()

    metadata = json.loads(result.processed_metadata_path.read_text())
    assert metadata["source"] == "vnstock"
    assert metadata["provenance"] == "vnstock"
    assert metadata["tickers_requested"] == ["VHM", "VIC", "HPG"]
    assert metadata["tickers_failed"] == ["HPG"]
    assert "Fetch failed for HPG" in metadata["warnings"][-1]

    wide = pd.read_csv(result.processed_dir / "adj_close.csv")
    assert list(wide.columns) == ["date", "VHM", "VIC"]


def test_run_fetch_universe_pipeline_requires_two_valid_tickers(tmp_path: Path) -> None:
    """The universe panel should fail cleanly if fewer than two tickers fetch."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "\n".join(
            [
                "ticker,name,exchange,sector,active",
                "VHM,VHM,HOSE,Real Estate,1",
                "VIC,VIC,HOSE,Conglomerate,1",
            ]
        )
    )

    def fake_downloader(
        *, vendor_symbols: tuple[str, ...], start: str | None, end: str | None
    ) -> dict[str, pd.DataFrame]:
        symbol = vendor_symbols[0]
        if symbol == "VIC":
            raise RuntimeError("mock failure")
        return {
            symbol: pd.DataFrame(
                {
                    "time": ["2020-01-02", "2020-01-03"],
                    "open": [10.0, 10.2],
                    "high": [10.5, 10.7],
                    "low": [9.8, 10.0],
                    "close": [10.1, 10.3],
                    "volume": [1000, 1100],
                }
            )
        }

    with pytest.raises(DataValidationError):
        run_fetch_universe_pipeline(
            root=tmp_path,
            universe=universe_path,
            start="2020-01-01",
            source="vnstock",
            force=True,
            downloader=fake_downloader,
        )


def test_run_fetch_universe_pipeline_deduplicates_date_ticker_rows(
    tmp_path: Path,
) -> None:
    """Duplicate vendor rows should be removed with an explicit warning."""
    universe_path = tmp_path / "configs" / "vn30_universe.csv"
    universe_path.parent.mkdir(parents=True, exist_ok=True)
    universe_path.write_text(
        "\n".join(
            [
                "ticker,name,exchange,sector,active",
                "VHM,VHM,HOSE,Real Estate,1",
                "VIC,VIC,HOSE,Conglomerate,1",
            ]
        )
    )

    def fake_downloader(
        *, vendor_symbols: tuple[str, ...], start: str | None, end: str | None
    ) -> dict[str, pd.DataFrame]:
        symbol = vendor_symbols[0]
        return {
            symbol: pd.DataFrame(
                {
                    "time": ["2020-01-02", "2020-01-02", "2020-01-03"],
                    "open": [10.0, 10.1, 10.2],
                    "high": [10.5, 10.6, 10.7],
                    "low": [9.8, 9.9, 10.0],
                    "close": [10.1, 10.15, 10.3],
                    "volume": [1000, 1010, 1100],
                }
            )
        }

    result = run_fetch_universe_pipeline(
        root=tmp_path,
        universe=universe_path,
        start="2020-01-01",
        source="vnstock",
        force=True,
        downloader=fake_downloader,
    )

    assert any("duplicate date/ticker rows" in warning for warning in result.warnings)
    raw_frame = pd.read_csv(result.raw_path)
    assert not raw_frame.duplicated(subset=["date", "ticker"]).any()
