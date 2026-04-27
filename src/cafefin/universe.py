"""Universe-level configuration and data fetching for Vietnam equities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cafefin.data import (
    download_vnstock_prices,
    download_yahoo_prices,
    normalize_vnstock_prices,
    normalize_yahoo_prices,
)
from cafefin.diagnostics import DataValidationError

UNIVERSE_TEMPLATE_ROWS: tuple[dict[str, object], ...] = (
    {
        "ticker": "VHM",
        "name": "Vinhomes",
        "exchange": "HOSE",
        "sector": "Real Estate",
        "active": True,
    },
    {
        "ticker": "VIC",
        "name": "Vingroup",
        "exchange": "HOSE",
        "sector": "Conglomerate",
        "active": True,
    },
    {
        "ticker": "VNM",
        "name": "Vinamilk",
        "exchange": "HOSE",
        "sector": "Consumer Staples",
        "active": True,
    },
    {
        "ticker": "HPG",
        "name": "Hoa Phat Group",
        "exchange": "HOSE",
        "sector": "Materials",
        "active": True,
    },
    {
        "ticker": "VCB",
        "name": "Vietcombank",
        "exchange": "HOSE",
        "sector": "Financials",
        "active": True,
    },
    {
        "ticker": "TCB",
        "name": "Techcombank",
        "exchange": "HOSE",
        "sector": "Financials",
        "active": True,
    },
    {
        "ticker": "SSI",
        "name": "SSI Securities",
        "exchange": "HOSE",
        "sector": "Financials",
        "active": True,
    },
    {
        "ticker": "FPT",
        "name": "FPT Corporation",
        "exchange": "HOSE",
        "sector": "Technology",
        "active": True,
    },
    {
        "ticker": "MWG",
        "name": "Mobile World",
        "exchange": "HOSE",
        "sector": "Consumer Discretionary",
        "active": True,
    },
    {
        "ticker": "MSN",
        "name": "Masan Group",
        "exchange": "HOSE",
        "sector": "Consumer Staples",
        "active": True,
    },
)
UNIVERSE_TEMPLATE_COLUMNS: tuple[str, ...] = (
    "ticker",
    "name",
    "exchange",
    "sector",
    "active",
)
UNIVERSE_SUPPORTED_SOURCES: tuple[str, ...] = ("vnstock", "yahoo")


@dataclass(frozen=True)
class UniverseTemplateResult:
    """Summary of the written universe template."""

    output_path: Path
    row_count: int


@dataclass(frozen=True)
class UniverseFetchResult:
    """Summary of universe fetch outputs."""

    raw_path: Path
    raw_metadata_path: Path
    processed_dir: Path
    processed_metadata_path: Path
    raw_rows: int
    processed_rows: int
    valid_tickers: tuple[str, ...]
    failed_tickers: tuple[str, ...]
    warnings: tuple[str, ...]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    source: str
    provenance: str


def write_universe_template(*, output: str | Path) -> UniverseTemplateResult:
    """Write an editable default Vietnam equity universe template."""
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(UNIVERSE_TEMPLATE_ROWS, columns=UNIVERSE_TEMPLATE_COLUMNS)
    frame.to_csv(output_path, index=False)
    return UniverseTemplateResult(output_path=output_path, row_count=len(frame))


def load_universe(path: str | Path) -> pd.DataFrame:
    """Load and normalize a universe configuration CSV."""
    universe = pd.read_csv(path)
    missing = set(UNIVERSE_TEMPLATE_COLUMNS).difference(universe.columns)
    if missing:
        raise ValueError(
            f"Universe file is missing required columns: {', '.join(sorted(missing))}"
        )
    normalized = universe.loc[:, UNIVERSE_TEMPLATE_COLUMNS].copy()
    normalized["ticker"] = normalized["ticker"].astype(str).str.upper().str.strip()
    normalized["active"] = normalized["active"].map(_coerce_active_flag)
    if normalized["ticker"].duplicated().any():
        raise ValueError("Universe file contains duplicate tickers.")
    return normalized


def active_universe_tickers(path: str | Path) -> tuple[str, ...]:
    """Return active ticker symbols from a universe CSV."""
    universe = load_universe(path)
    active = universe.loc[universe["active"], "ticker"].tolist()
    if len(active) < 2:
        raise ValueError("Universe must contain at least two active tickers.")
    return tuple(active)


def run_fetch_universe_pipeline(
    *,
    root: str | Path = ".",
    universe: str | Path,
    start: str | None = None,
    end: str | None = None,
    source: str = "vnstock",
    force: bool = False,
    downloader=None,
) -> UniverseFetchResult:
    """Fetch and persist a universe-wide OHLCV panel."""
    resolved_source = source.lower()
    if resolved_source not in UNIVERSE_SUPPORTED_SOURCES:
        raise ValueError(
            f"Unsupported universe source '{source}'. Supported sources: {', '.join(UNIVERSE_SUPPORTED_SOURCES)}."
        )
    root_path = Path(root)
    tickers = active_universe_tickers(universe)
    fetch_fn = downloader or _default_universe_downloader(resolved_source)

    normalized_frames: list[pd.DataFrame] = []
    warnings: list[str] = []
    failed_tickers: list[str] = []
    vendor_symbols: dict[str, str] = {}

    for ticker in tickers:
        vendor_symbol = _universe_vendor_symbol(ticker, resolved_source)
        vendor_symbols[ticker] = vendor_symbol
        try:
            downloaded = fetch_fn(
                vendor_symbols=(vendor_symbol,),
                start=start,
                end=end,
            )
            if resolved_source == "vnstock":
                assert isinstance(downloaded, dict)
                normalized, ticker_warnings = normalize_vnstock_prices(
                    downloaded,
                    ticker_map={ticker: vendor_symbol},
                    source=resolved_source,
                )
            else:
                normalized = normalize_yahoo_prices(
                    downloaded,
                    ticker_map={ticker: vendor_symbol},
                    source=resolved_source,
                )
                ticker_warnings = []
            normalized_frames.append(normalized)
            warnings.extend(ticker_warnings)
        except Exception as error:  # pragma: no cover - vendor/network failure path
            failed_tickers.append(ticker)
            warnings.append(f"Fetch failed for {ticker}: {error}")

    if len(normalized_frames) < 2:
        raise DataValidationError(
            "Fewer than two universe tickers were fetched successfully. "
            "Cannot build a usable research panel."
        )

    prices = pd.concat(normalized_frames, ignore_index=True)
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.sort_values(["date", "ticker"], ignore_index=True)
    duplicate_mask = prices.duplicated(subset=["date", "ticker"], keep="last")
    duplicate_count = int(duplicate_mask.sum())
    if duplicate_count:
        warnings.append(
            "Removed "
            f"{duplicate_count} duplicate date/ticker rows before building universe matrices."
        )
        prices = prices.loc[~duplicate_mask].reset_index(drop=True)

    raw_dir = root_path / "data" / "raw" / f"universe_{resolved_source}"
    processed_dir = root_path / "data" / "processed" / "universe"
    raw_path = raw_dir / "prices.csv"
    raw_metadata_path = raw_dir / "metadata.json"
    processed_metadata_path = processed_dir / "metadata.json"
    processed_paths = {
        "adj_close": processed_dir / "adj_close.csv",
        "close": processed_dir / "close.csv",
        "open": processed_dir / "open.csv",
        "volume": processed_dir / "volume.csv",
    }
    _prepare_output_paths(
        [
            raw_path,
            raw_metadata_path,
            processed_metadata_path,
            *processed_paths.values(),
        ],
        force=force,
    )
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    _serialize_dates(prices).to_csv(raw_path, index=False)
    wide_matrices = {
        name: _build_universe_wide_matrix(prices, value_column=name, tickers=tickers)
        for name in processed_paths
    }
    for name, frame in wide_matrices.items():
        _serialize_dates(frame).to_csv(processed_paths[name], index=False)

    provenance = "vnstock" if resolved_source == "vnstock" else "yfinance"
    raw_metadata = {
        "source": resolved_source,
        "provenance": provenance,
        "tickers_requested": list(tickers),
        "tickers_valid": sorted(prices["ticker"].unique().tolist()),
        "tickers_failed": failed_tickers,
        "vendor_symbols": vendor_symbols,
        "start": start,
        "end": end,
        "generated_at": datetime.now(UTC).isoformat(),
        "raw_path": raw_path.relative_to(root_path).as_posix(),
        "warnings": warnings,
    }
    processed_metadata = {
        **raw_metadata,
        "processed_paths": {
            key: path.relative_to(root_path).as_posix()
            for key, path in processed_paths.items()
        },
    }
    raw_metadata_path.write_text(json.dumps(raw_metadata, indent=2))
    processed_metadata_path.write_text(json.dumps(processed_metadata, indent=2))

    adj_close = wide_matrices["adj_close"]
    return UniverseFetchResult(
        raw_path=raw_path,
        raw_metadata_path=raw_metadata_path,
        processed_dir=processed_dir,
        processed_metadata_path=processed_metadata_path,
        raw_rows=len(prices),
        processed_rows=len(adj_close),
        valid_tickers=tuple(sorted(prices["ticker"].unique().tolist())),
        failed_tickers=tuple(failed_tickers),
        warnings=tuple(warnings),
        start_date=pd.to_datetime(adj_close["date"]).min(),
        end_date=pd.to_datetime(adj_close["date"]).max(),
        source=resolved_source,
        provenance=provenance,
    )


def _build_universe_wide_matrix(
    prices: pd.DataFrame,
    *,
    value_column: str,
    tickers: tuple[str, ...],
) -> pd.DataFrame:
    """Pivot a normalized long price column into a wide date-by-ticker matrix."""
    wide = prices.pivot(
        index="date", columns="ticker", values=value_column
    ).reset_index()
    ordered = ["date", *[ticker for ticker in tickers if ticker in wide.columns]]
    return wide.loc[:, ordered].sort_values("date", ignore_index=True)


def _default_universe_downloader(source: str):
    """Resolve the appropriate built-in downloader for the universe source."""
    if source == "vnstock":
        return download_vnstock_prices
    if source == "yahoo":
        return download_yahoo_prices
    raise ValueError(f"Unsupported source '{source}'.")


def _universe_vendor_symbol(ticker: str, source: str) -> str:
    """Map a local ticker to a universe vendor symbol."""
    if source == "vnstock":
        return ticker
    if source == "yahoo":
        return f"{ticker}.VN"
    raise ValueError(f"Unsupported source '{source}'.")


def _prepare_output_paths(paths: list[Path], *, force: bool) -> None:
    """Create parent directories or raise if outputs already exist."""
    if not force:
        existing = [path for path in paths if path.exists()]
        if existing:
            raise FileExistsError(
                "Universe fetch outputs already exist. Re-run with --force to overwrite: "
                + ", ".join(str(path) for path in existing)
            )
    else:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)


def _coerce_active_flag(value: object) -> bool:
    """Convert CSV active flags into booleans."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"1", "true", "yes", "y", "active"}


def _serialize_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Render datetime columns as ISO dates before CSV output."""
    serialized = frame.copy()
    if "date" in serialized.columns:
        serialized["date"] = pd.to_datetime(serialized["date"]).dt.strftime("%Y-%m-%d")
    return serialized


__all__ = [
    "UNIVERSE_TEMPLATE_COLUMNS",
    "UNIVERSE_TEMPLATE_ROWS",
    "UniverseFetchResult",
    "UniverseTemplateResult",
    "active_universe_tickers",
    "load_universe",
    "run_fetch_universe_pipeline",
    "write_universe_template",
]
