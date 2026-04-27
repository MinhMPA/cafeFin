"""Data access, normalization, validation, and persistence for equity prices."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import sleep

import pandas as pd

from cafefin._pair import serialize_dates as _shared_serialize_dates
from cafefin._pair import vendor_symbol as _vendor_symbol
from cafefin.diagnostics import DataValidationError, validate_normalized_prices

DEFAULT_TICKERS: tuple[str, str] = ("VHM", "VIC")
SUPPORTED_SOURCES: tuple[str, ...] = ("yahoo", "vnstock")
MIN_OVERLAP_DATES = 30
RAW_COLUMNS: tuple[str, ...] = (
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "source",
    "vendor_symbol",
)
_YAHOO_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}
_VNSTOCK_RENAME_MAP = {
    "time": "date",
    "date": "date",
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "volume": "volume",
    "vol": "volume",
    "adj_close": "adj_close",
    "adjusted_close": "adj_close",
}


@dataclass(frozen=True)
class FetchResult:
    """Summary of the fetch pipeline outputs."""

    raw_path: Path
    processed_path: Path
    metadata_path: Path
    raw_rows: int
    processed_rows: int
    warnings: list[str]
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    source: str
    provenance: str
    tickers: tuple[str, ...]
    vendor_symbols: dict[str, str]
    missing_value_counts: dict[str, int]


DownloadedPrices = pd.DataFrame | dict[str, pd.DataFrame]
Downloader = Callable[..., DownloadedPrices]


def download_yahoo_prices(
    *,
    vendor_symbols: Sequence[str],
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """Download daily OHLCV price data from Yahoo Finance via yfinance."""
    import yfinance as yf

    last_error: Exception | None = None
    try:
        batch = yf.download(
            list(vendor_symbols),
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            actions=False,
            group_by="ticker",
            progress=False,
            threads=False,
        )
    except Exception as error:  # pragma: no cover - vendor/network failure path
        last_error = error
        batch = pd.DataFrame()
    if _download_contains_all_symbols(batch, vendor_symbols):
        return batch

    fallback_frames: dict[str, pd.DataFrame] = {}
    for vendor_symbol in vendor_symbols:
        try:
            single = yf.download(
                vendor_symbol,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                actions=False,
                progress=False,
                threads=False,
            )
        except Exception as error:  # pragma: no cover - vendor/network failure path
            last_error = error
            single = pd.DataFrame()
        if single.empty:
            try:
                single = yf.Ticker(vendor_symbol).history(
                    start=start,
                    end=end,
                    interval="1d",
                    auto_adjust=False,
                    actions=False,
                )
            except Exception as error:  # pragma: no cover - vendor/network failure path
                last_error = error
                single = pd.DataFrame()
        if single.empty:
            continue
        fallback_frames[vendor_symbol] = single
        sleep(0.5)

    if not fallback_frames:
        if last_error is not None:
            raise DataValidationError(
                "Yahoo Finance request failed or was rate limited. Try again later."
            ) from last_error
        return batch
    return pd.concat(fallback_frames, axis=1)


def download_vnstock_prices(
    *,
    vendor_symbols: Sequence[str],
    start: str | None = None,
    end: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV price data from vnstock."""
    try:
        quote_class = _load_vnstock_quote_class()
    except ModuleNotFoundError as error:
        raise DataValidationError(
            "vnstock is required for --source vnstock. Install with: "
            'python -m pip install -e ".[vnstock]"'
        ) from error
    downloaded: dict[str, pd.DataFrame] = {}

    for vendor_symbol in vendor_symbols:
        try:
            quote = quote_class(source="kbs", symbol=vendor_symbol, show_log=False)
            history = quote.history(start=start, end=end, interval="1D")
        except Exception as error:  # pragma: no cover - vendor/network failure path
            raise DataValidationError(
                "vnstock request failed. Check network access or try again later."
            ) from error
        downloaded[vendor_symbol] = history
    return downloaded


def normalize_yahoo_prices(
    downloaded: pd.DataFrame,
    *,
    ticker_map: dict[str, str] | None = None,
    source: str = "yahoo",
) -> pd.DataFrame:
    """Normalize yfinance output to the project's long-form OHLCV schema."""
    if downloaded.empty:
        raise DataValidationError("Downloaded Yahoo Finance data is empty.")

    resolved_map = ticker_map or {}
    if isinstance(downloaded.columns, pd.MultiIndex):
        frames = [
            _normalize_multiindex_ticker(
                downloaded,
                local_ticker=local_ticker,
                vendor_symbol=vendor_symbol,
                source=source,
            )
            for local_ticker, vendor_symbol in resolved_map.items()
        ]
    else:
        if len(resolved_map) != 1:
            raise DataValidationError(
                "Expected multi-ticker Yahoo data with MultiIndex columns."
            )
        local_ticker, vendor_symbol = next(iter(resolved_map.items()))
        frames = [
            _normalize_flat_ticker(
                downloaded,
                local_ticker=local_ticker,
                vendor_symbol=vendor_symbol,
                source=source,
            )
        ]

    normalized = pd.concat(frames, ignore_index=True)
    normalized["date"] = pd.to_datetime(normalized["date"])
    normalized = normalized.sort_values(["date", "ticker"], ignore_index=True)
    return normalized.loc[:, RAW_COLUMNS]


def normalize_vnstock_prices(
    downloaded: dict[str, pd.DataFrame],
    *,
    ticker_map: dict[str, str] | None = None,
    source: str = "vnstock",
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize vnstock output to the project's long-form OHLCV schema."""
    resolved_map = ticker_map or {}
    frames: list[pd.DataFrame] = []
    warnings: list[str] = []

    for local_ticker, vendor_symbol in resolved_map.items():
        ticker_frame = downloaded.get(vendor_symbol)
        if ticker_frame is None or ticker_frame.empty:
            raise DataValidationError(
                f"vnstock returned empty data for ticker {local_ticker}."
            )

        normalized_frame, ticker_warnings = _normalize_vnstock_ticker(
            ticker_frame,
            local_ticker=local_ticker,
            vendor_symbol=vendor_symbol,
            source=source,
        )
        frames.append(normalized_frame)
        warnings.extend(ticker_warnings)

    normalized = pd.concat(frames, ignore_index=True)
    normalized["date"] = pd.to_datetime(normalized["date"], errors="coerce")
    if normalized["date"].isna().any():
        raise DataValidationError("vnstock returned unparseable date values.")

    normalized = normalized.sort_values(["date", "ticker"], ignore_index=True)
    return normalized.loc[:, RAW_COLUMNS], warnings


def build_adj_close_wide(
    prices: pd.DataFrame,
    *,
    tickers: Sequence[str] = DEFAULT_TICKERS,
) -> pd.DataFrame:
    """Build wide adjusted-close prices for overlapping ticker dates."""
    overlap_dates = _overlap_dates(prices, tickers)
    if not overlap_dates:
        raise DataValidationError(
            "No overlapping dates found between required tickers."
        )

    filtered = prices.loc[
        prices["date"].isin(sorted(overlap_dates)),
        ["date", "ticker", "adj_close"],
    ]
    wide = filtered.pivot(
        index="date", columns="ticker", values="adj_close"
    ).reset_index()
    ordered_columns = ["date", *tickers]
    wide = wide.loc[:, ordered_columns]
    return wide.sort_values("date", ignore_index=True)


def write_price_outputs(
    prices: pd.DataFrame,
    wide_prices: pd.DataFrame,
    *,
    root: str | Path = ".",
    source: str | None = None,
    metadata: dict[str, object],
    force: bool = False,
) -> tuple[Path, Path, Path]:
    """Write normalized raw prices, processed closes, and metadata to disk."""
    root_path = Path(root)
    resolved_source = source or str(metadata.get("source", "prices"))
    raw_path = root_path / "data" / "raw" / f"{resolved_source}_prices.csv"
    processed_path = root_path / "data" / "processed" / "adj_close.csv"
    metadata_path = root_path / "data" / "processed" / "metadata.json"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    processed_path.parent.mkdir(parents=True, exist_ok=True)

    if not force:
        existing = [
            path for path in (raw_path, processed_path, metadata_path) if path.exists()
        ]
        if existing:
            joined = ", ".join(str(path) for path in existing)
            raise FileExistsError(
                "Fetch outputs already exist. Re-run with --force to overwrite: "
                f"{joined}"
            )

    _shared_serialize_dates(prices).to_csv(raw_path, index=False)
    _shared_serialize_dates(wide_prices).to_csv(processed_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return raw_path, processed_path, metadata_path


def run_fetch_pipeline(
    *,
    root: str | Path = ".",
    start: str | None = None,
    end: str | None = None,
    tickers: Sequence[str] = DEFAULT_TICKERS,
    source: str = "yahoo",
    force: bool = False,
    downloader: Downloader | None = None,
    min_overlap_dates: int = MIN_OVERLAP_DATES,
) -> FetchResult:
    """Fetch, normalize, validate, align, and persist public price data."""
    resolved_source = source.lower()
    if resolved_source not in SUPPORTED_SOURCES:
        supported = ", ".join(SUPPORTED_SOURCES)
        raise ValueError(
            f"Unsupported source '{source}'. Supported sources: {supported}."
        )

    local_tickers = _normalize_tickers(tickers)
    vendor_symbol_map = map_local_to_vendor_symbols(
        local_tickers, source=resolved_source
    )
    active_downloader = downloader or _default_downloader_for_source(resolved_source)
    downloaded = active_downloader(
        vendor_symbols=tuple(vendor_symbol_map.values()),
        start=start,
        end=end,
    )

    if resolved_source == "yahoo":
        normalized = normalize_yahoo_prices(
            downloaded,
            ticker_map=vendor_symbol_map,
            source=resolved_source,
        )
        warnings: list[str] = []
        provenance = "yfinance"
    else:
        assert isinstance(downloaded, dict)
        normalized, warnings = normalize_vnstock_prices(
            downloaded,
            ticker_map=vendor_symbol_map,
            source=resolved_source,
        )
        provenance = "vnstock"

    warnings.extend(
        _validate_fetch_prices(
            normalized,
            tickers=local_tickers,
            source=resolved_source,
            min_overlap_dates=min_overlap_dates,
        )
    )
    wide = build_adj_close_wide(normalized, tickers=local_tickers)
    metadata = build_fetch_metadata(
        tickers=local_tickers,
        vendor_symbols=vendor_symbol_map,
        source=resolved_source,
        provenance=provenance,
        start=start,
        end=end,
        warnings=warnings,
        root=root,
    )
    raw_path, processed_path, metadata_path = write_price_outputs(
        normalized,
        wide,
        root=root,
        source=resolved_source,
        metadata=metadata,
        force=force,
    )

    return FetchResult(
        raw_path=raw_path,
        processed_path=processed_path,
        metadata_path=metadata_path,
        raw_rows=len(normalized),
        processed_rows=len(wide),
        warnings=warnings,
        start_date=wide["date"].min(),
        end_date=wide["date"].max(),
        source=resolved_source,
        provenance=provenance,
        tickers=local_tickers,
        vendor_symbols=vendor_symbol_map,
        missing_value_counts=_missing_value_counts(normalized),
    )


def build_fetch_metadata(
    *,
    tickers: Sequence[str],
    vendor_symbols: dict[str, str],
    source: str,
    provenance: str,
    start: str | None,
    end: str | None,
    warnings: list[str],
    root: str | Path = ".",
) -> dict[str, object]:
    """Build metadata describing the processed public-data artifact."""
    root_path = Path(root)
    raw_path = root_path / "data" / "raw" / f"{source}_prices.csv"
    processed_path = root_path / "data" / "processed" / "adj_close.csv"
    return {
        "source": source,
        "provenance": provenance,
        "data_provenance": provenance,
        "tickers": list(tickers),
        "vendor_symbols": vendor_symbols,
        "start": start,
        "end": end,
        "generated_at": datetime.now(UTC).isoformat(),
        "raw_path": raw_path.relative_to(root_path).as_posix(),
        "processed_path": processed_path.relative_to(root_path).as_posix(),
        "warnings": warnings,
    }


def map_local_to_vendor_symbols(
    tickers: Sequence[str],
    *,
    source: str = "yahoo",
    vendor_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map local ticker symbols to source-specific vendor symbols."""
    resolved = _normalize_tickers(tickers)
    return {
        ticker: _vendor_symbol(ticker, source, vendor_map=vendor_map)
        for ticker in resolved
    }


def _default_downloader_for_source(source: str) -> Downloader:
    """Return the built-in downloader for the requested source."""
    if source == "yahoo":
        return download_yahoo_prices
    if source == "vnstock":
        return download_vnstock_prices
    raise ValueError(f"Unsupported source '{source}'.")


def _load_vnstock_quote_class() -> object:
    """Load vnstock's Quote adapter or raise a clear optional-dependency error."""
    try:
        from vnstock import Quote
    except ModuleNotFoundError as error:
        raise DataValidationError(
            "vnstock is required for --source vnstock. Install with: "
            "python -m pip install vnstock"
        ) from error
    return Quote


def _validate_fetch_prices(
    prices: pd.DataFrame,
    *,
    tickers: Sequence[str],
    source: str,
    min_overlap_dates: int,
) -> list[str]:
    """Run strict fetch-time validation before writing processed data."""
    warnings = validate_normalized_prices(prices, tickers=tickers)
    if warnings:
        joined = " ".join(warnings)
        raise DataValidationError(
            f"Adjusted close data is missing in fetched prices. Details: {joined}"
        )

    if prices["date"].isna().any():
        raise DataValidationError(f"{source} returned unparseable date values.")

    numeric_columns = ("open", "high", "low", "close", "adj_close", "volume")
    for column in numeric_columns:
        converted = pd.to_numeric(prices[column], errors="coerce")
        if column in {"close", "adj_close"} and converted.isna().any():
            raise DataValidationError(
                f"{source} returned non-numeric values in required column '{column}'."
            )
        prices.loc[:, column] = converted

    for ticker in tickers:
        ticker_rows = prices.loc[prices["ticker"] == ticker]
        if ticker_rows.empty:
            raise DataValidationError(
                f"{source} returned empty data for ticker {ticker}."
            )

    overlap_count = len(_overlap_dates(prices, tickers))
    if overlap_count < min_overlap_dates:
        raise DataValidationError(
            "Overlapping date range is too short for downstream analysis: "
            f"found {overlap_count} common dates, need at least {min_overlap_dates}."
        )

    return []


def _normalize_multiindex_ticker(
    downloaded: pd.DataFrame,
    *,
    local_ticker: str,
    vendor_symbol: str,
    source: str,
) -> pd.DataFrame:
    """Normalize one ticker slice from a multi-index yfinance response."""
    ticker_frame = _slice_multiindex_ticker(downloaded, vendor_symbol)
    return _normalize_flat_ticker(
        ticker_frame,
        local_ticker=local_ticker,
        vendor_symbol=vendor_symbol,
        source=source,
    )


def _slice_multiindex_ticker(
    downloaded: pd.DataFrame,
    vendor_symbol: str,
) -> pd.DataFrame:
    """Extract one ticker's frame regardless of MultiIndex level ordering."""
    columns = downloaded.columns
    if not isinstance(columns, pd.MultiIndex):
        raise DataValidationError("Expected MultiIndex columns from Yahoo Finance.")

    if vendor_symbol in columns.get_level_values(0):
        return downloaded[vendor_symbol].copy()
    if vendor_symbol in columns.get_level_values(1):
        return downloaded.xs(vendor_symbol, axis=1, level=1).copy()

    raise DataValidationError(
        f"Ticker {vendor_symbol} is missing from downloaded Yahoo data."
    )


def _normalize_flat_ticker(
    ticker_frame: pd.DataFrame,
    *,
    local_ticker: str,
    vendor_symbol: str,
    source: str,
) -> pd.DataFrame:
    """Normalize one Yahoo ticker frame into the project's raw long schema."""
    frame = ticker_frame.reset_index().rename(
        columns={ticker_frame.index.name or "index": "date"}
    )
    frame.columns = [
        column if isinstance(column, str) else str(column) for column in frame.columns
    ]
    frame = frame.rename(columns={"Date": "date", **_YAHOO_COLUMN_MAP})

    missing_columns = set(_YAHOO_COLUMN_MAP.values()).difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise DataValidationError(
            f"Ticker {vendor_symbol} is missing required Yahoo columns: {missing}"
        )

    frame = frame.dropna(subset=list(_YAHOO_COLUMN_MAP.values()), how="all")
    if frame.empty:
        raise DataValidationError(
            f"Yahoo returned empty data for ticker {local_ticker}."
        )

    frame["ticker"] = local_ticker
    frame["source"] = source
    frame["vendor_symbol"] = vendor_symbol
    return frame.loc[:, RAW_COLUMNS]


def _normalize_vnstock_ticker(
    ticker_frame: pd.DataFrame,
    *,
    local_ticker: str,
    vendor_symbol: str,
    source: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Normalize one vnstock ticker frame into the project's raw long schema."""
    frame = ticker_frame.copy()
    frame.columns = [str(column).lower() for column in frame.columns]
    frame = frame.rename(columns=_VNSTOCK_RENAME_MAP)

    required_columns = {"date", "open", "high", "low", "close", "volume"}
    missing_required = required_columns.difference(frame.columns)
    if missing_required:
        missing = ", ".join(sorted(missing_required))
        raise DataValidationError(
            f"vnstock data for {local_ticker} is missing required columns: {missing}"
        )

    warnings: list[str] = []
    if "adj_close" not in frame.columns or frame["adj_close"].isna().all():
        frame["adj_close"] = frame["close"]
        warnings.append(
            f"close was used as adj_close for {local_ticker} because vnstock did not "
            "provide adjusted close."
        )
    else:
        frame["adj_close"] = frame["adj_close"].fillna(frame["close"])
        if frame["adj_close"].isna().any():
            raise DataValidationError(
                f"vnstock returned missing close/adj_close values for {local_ticker}."
            )

    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise DataValidationError(
            f"vnstock returned unparseable date values for {local_ticker}."
        )

    for column in ("open", "high", "low", "close", "adj_close", "volume"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if frame["close"].isna().any() or frame["adj_close"].isna().any():
        raise DataValidationError(
            f"vnstock returned non-numeric close/adj_close values for {local_ticker}."
        )

    frame = frame.dropna(subset=["date", "close", "adj_close"], how="any")
    if frame.empty:
        raise DataValidationError(
            f"vnstock returned empty data for ticker {local_ticker}."
        )

    frame["ticker"] = local_ticker
    frame["source"] = source
    frame["vendor_symbol"] = vendor_symbol
    return frame.loc[:, RAW_COLUMNS], warnings


def _overlap_dates(
    prices: pd.DataFrame,
    tickers: Sequence[str],
) -> set[pd.Timestamp]:
    """Return the set of overlapping dates across all required tickers."""
    date_sets = [
        set(prices.loc[prices["ticker"] == ticker, "date"]) for ticker in tickers
    ]
    return set.intersection(*date_sets) if date_sets else set()


def _normalize_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    """Normalize and validate requested tickers (any symbols accepted)."""
    normalized = tuple(t.strip().upper() for t in tickers)
    if not normalized:
        raise ValueError("At least one ticker is required.")
    if len(normalized) != len(set(normalized)):
        raise ValueError("Duplicate tickers are not allowed.")
    return normalized


def _missing_value_counts(prices: pd.DataFrame) -> dict[str, int]:
    """Count missing values across the normalized raw schema."""
    return {
        column: int(prices[column].isna().sum())
        for column in ("open", "high", "low", "close", "adj_close", "volume")
    }


def _download_contains_all_symbols(
    downloaded: pd.DataFrame,
    vendor_symbols: Sequence[str],
) -> bool:
    """Return True when a Yahoo response contains non-empty data for all symbols."""
    if downloaded.empty:
        return False
    if not isinstance(downloaded.columns, pd.MultiIndex):
        return len(vendor_symbols) == 1 and not downloaded.dropna(how="all").empty

    for vendor_symbol in vendor_symbols:
        try:
            ticker_frame = _slice_multiindex_ticker(downloaded, vendor_symbol)
        except DataValidationError:
            return False
        if ticker_frame.dropna(how="all").empty:
            return False
    return True


__all__ = [
    "DEFAULT_TICKERS",
    "DataValidationError",
    "FetchResult",
    "MIN_OVERLAP_DATES",
    "RAW_COLUMNS",
    "SUPPORTED_SOURCES",
    "build_adj_close_wide",
    "build_fetch_metadata",
    "download_vnstock_prices",
    "download_yahoo_prices",
    "map_local_to_vendor_symbols",
    "normalize_vnstock_prices",
    "normalize_yahoo_prices",
    "run_fetch_pipeline",
    "validate_normalized_prices",
    "write_price_outputs",
]
