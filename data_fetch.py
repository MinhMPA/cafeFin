"""Fetch raw market data for the 2026-05-19 Vietnam equity study."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

TICKERS = ("VCB", "BID", "BVH", "VGI")
INDEX_TICKER = "VNINDEX"
ALL_LOCAL_SYMBOLS = (*TICKERS, INDEX_TICKER)
ANALYSIS_DATE = "2026-05-19"
START_DATE = "2018-01-01"
END_DATE = "2026-05-20"

YFINANCE_SYMBOLS = {
    "VCB": "VCB.VN",
    "BID": "BID.VN",
    "BVH": "BVH.VN",
    "VGI": "VGI.VN",
    "VNINDEX": "^VNINDEX",
}

SOURCE_PROBES = {
    "cafefin_package": "local editable package",
    "CafeF": "https://s.cafef.vn/",
    "Vietstock": "https://finance.vietstock.vn/",
    "FireAnt": "https://fireant.vn/",
    "SSI_iBoard": "https://iboard.ssi.com.vn/",
    "TradingView": "https://www.tradingview.com/symbols/HOSE-VCB/",
    "Investing.com": "https://www.investing.com/equities/vietcombank",
    "HOSE": "https://www.hsx.vn/",
    "HNX_UPCoM": "https://hnx.vn/",
}


@dataclass
class SourceLog:
    source: str
    symbol: str
    status: str
    rows: int = 0
    raw_path: str = ""
    adjusted: str = "unknown"
    message: str = ""
    retrieved_at: str = ""


def run_data_fetch(root: str | Path = ".") -> pd.DataFrame:
    """Run all fetch attempts and write ``data/raw/source_log.csv``."""
    root_path = Path(root)
    raw_dir = root_path / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    logs: list[SourceLog] = []
    logs.extend(_try_yfinance(raw_dir))
    logs.extend(_try_vnstock(raw_dir))
    logs.extend(_probe_public_sources(raw_dir))

    log_frame = pd.DataFrame([asdict(log) for log in logs])
    log_frame.to_csv(raw_dir / "source_log.csv", index=False)
    (raw_dir / "source_log.json").write_text(
        json.dumps([asdict(log) for log in logs], indent=2), encoding="utf-8"
    )
    return log_frame


def _try_yfinance(raw_dir: Path) -> list[SourceLog]:
    logs: list[SourceLog] = []
    try:
        import yfinance as yf
    except Exception as error:
        return [
            _log(
                "yfinance",
                symbol,
                "failed",
                message=f"import failed: {error}",
            )
            for symbol in ALL_LOCAL_SYMBOLS
        ]

    for local_symbol, vendor_symbol in YFINANCE_SYMBOLS.items():
        try:
            frame = yf.download(
                vendor_symbol,
                start=START_DATE,
                end=END_DATE,
                interval="1d",
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=False,
            )
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = [
                    "_".join(str(part) for part in col if part)
                    for col in frame.columns.to_flat_index()
                ]
            if frame.empty:
                logs.append(
                    _log(
                        "yfinance",
                        local_symbol,
                        "failed",
                        message=f"{vendor_symbol} returned an empty frame",
                    )
                )
                continue
            frame = frame.reset_index()
            frame.insert(1, "ticker", local_symbol)
            frame.insert(2, "vendor_symbol", vendor_symbol)
            path = raw_dir / f"yfinance_{local_symbol}.csv"
            frame.to_csv(path, index=False)
            logs.append(
                _log(
                    "yfinance",
                    local_symbol,
                    "succeeded",
                    rows=len(frame),
                    raw_path=str(path),
                    adjusted="contains raw OHLC and Yahoo Adj Close when provided",
                    message=f"downloaded {vendor_symbol}",
                )
            )
        except Exception as error:
            logs.append(
                _log(
                    "yfinance",
                    local_symbol,
                    "failed",
                    message=f"{vendor_symbol}: {type(error).__name__}: {error}",
                )
            )
    return logs


def _try_vnstock(raw_dir: Path) -> list[SourceLog]:
    logs: list[SourceLog] = []
    try:
        import vnstock  # noqa: F401
    except Exception as error:
        return [
            _log(
                "vnstock",
                symbol,
                "failed",
                message=f"import failed: {type(error).__name__}: {error}",
            )
            for symbol in ALL_LOCAL_SYMBOLS
        ]

    loaders: list[Callable[[str], pd.DataFrame]] = [
        _load_vnstock_api_quote_vci,
        _load_vnstock_modern_vci,
        _load_vnstock_modern_tcbs,
        _load_vnstock_quote,
    ]
    for symbol in ALL_LOCAL_SYMBOLS:
        last_error = ""
        for loader in loaders:
            try:
                frame = loader(symbol)
                if frame.empty:
                    last_error = f"{loader.__name__} returned empty data"
                    continue
                frame = frame.copy()
                frame.insert(0, "ticker", symbol)
                path = raw_dir / f"vnstock_{symbol}.csv"
                frame.to_csv(path, index=False)
                logs.append(
                    _log(
                        "vnstock",
                        symbol,
                        "succeeded",
                        rows=len(frame),
                        raw_path=str(path),
                        adjusted="unconfirmed; vnstock daily OHLCV is usually unadjusted unless vendor provides adjusted fields",
                        message=f"loaded with {loader.__name__}",
                    )
                )
                break
            except Exception as error:
                last_error = f"{loader.__name__}: {type(error).__name__}: {error}"
        else:
            logs.append(_log("vnstock", symbol, "failed", message=last_error))
    return logs


def _load_vnstock_modern_vci(symbol: str) -> pd.DataFrame:
    from vnstock import Vnstock

    stock = Vnstock().stock(symbol=symbol, source="VCI")
    return stock.quote.history(start=START_DATE, end=END_DATE, interval="1D")


def _load_vnstock_modern_tcbs(symbol: str) -> pd.DataFrame:
    from vnstock import Vnstock

    stock = Vnstock().stock(symbol=symbol, source="TCBS")
    return stock.quote.history(start=START_DATE, end=END_DATE, interval="1D")


def _load_vnstock_quote(symbol: str) -> pd.DataFrame:
    from vnstock import Quote

    quote = Quote(source="VCI", symbol=symbol, show_log=False)
    return quote.history(start=START_DATE, end=END_DATE, interval="1D")


def _load_vnstock_api_quote_vci(symbol: str) -> pd.DataFrame:
    from vnstock.api.quote import Quote

    quote = Quote(symbol=symbol, source="VCI")
    return quote.history(start=START_DATE, end=END_DATE, interval="1D")


def _probe_public_sources(raw_dir: Path) -> list[SourceLog]:
    logs: list[SourceLog] = [
        _log(
            "cafefin_package",
            "ALL",
            "succeeded",
            message="local package installed and used for project conventions; task-specific pipeline added for this study",
        )
    ]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 quantitative research data availability probe; "
            "contact: local reproducible workflow"
        )
    }
    for source, url in SOURCE_PROBES.items():
        if source == "cafefin_package":
            continue
        try:
            response = requests.get(url, headers=headers, timeout=15)
            path = raw_dir / f"probe_{source.lower().replace('.', '').replace(' ', '_')}.txt"
            path.write_text(response.text[:50000], encoding="utf-8", errors="ignore")
            status = "succeeded" if response.ok else "failed"
            logs.append(
                _log(
                    source,
                    "ALL",
                    status,
                    rows=1 if response.ok else 0,
                    raw_path=str(path),
                    adjusted="not applicable",
                    message=f"HTTP {response.status_code}; page probe only, no stable OHLCV parser used",
                )
            )
        except Exception as error:
            logs.append(
                _log(
                    source,
                    "ALL",
                    "failed",
                    adjusted="not applicable",
                    message=f"probe failed: {type(error).__name__}: {error}",
                )
            )
    return logs


def _log(
    source: str,
    symbol: str,
    status: str,
    *,
    rows: int = 0,
    raw_path: str = "",
    adjusted: str = "unknown",
    message: str = "",
) -> SourceLog:
    return SourceLog(
        source=source,
        symbol=symbol,
        status=status,
        rows=rows,
        raw_path=raw_path,
        adjusted=adjusted,
        message=message,
        retrieved_at=datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )


if __name__ == "__main__":
    run_data_fetch()
