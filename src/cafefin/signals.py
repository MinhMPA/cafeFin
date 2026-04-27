"""Universe-level signal generation for Vietnam equity research."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SIGNAL_NAMES: tuple[str, ...] = (
    "reversal_1d",
    "momentum_5d",
    "momentum_20d",
    "gap_z",
    "volume_z",
    "vol_adjusted_momentum_5d",
)


@dataclass(frozen=True)
class SignalGenerationResult:
    """Summary of generated signal artifacts."""

    signals_path: Path
    row_count: int
    signal_count: int


def load_universe_matrix(root: str | Path, name: str) -> pd.DataFrame:
    """Load one processed universe matrix by name."""
    path = Path(root) / "data" / "processed" / "universe" / f"{name}.csv"
    frame = pd.read_csv(path, parse_dates=["date"])
    return frame.sort_values("date", ignore_index=True)


def build_signal_matrices(
    *,
    adj_close: pd.DataFrame,
    open_prices: pd.DataFrame | None = None,
    close_prices: pd.DataFrame | None = None,
    volume: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Build cross-sectional signal matrices from wide universe inputs."""
    aligned_adj = _prepare_matrix(adj_close)
    log_prices = np.log(aligned_adj)
    ret_1d = log_prices - log_prices.shift(1)
    ret_5d = log_prices - log_prices.shift(5)
    ret_20d = log_prices - log_prices.shift(20)
    vol_20d = ret_1d.rolling(20).std().shift(1)

    signals: dict[str, pd.DataFrame] = {
        "reversal_1d": -ret_1d,
        "momentum_5d": ret_5d,
        "momentum_20d": ret_20d,
        "vol_adjusted_momentum_5d": ret_5d / vol_20d,
    }

    if open_prices is not None and close_prices is not None:
        aligned_open = _prepare_matrix(open_prices).reindex_like(aligned_adj)
        aligned_close = _prepare_matrix(close_prices).reindex_like(aligned_adj)
        gap = np.log(aligned_open / aligned_close.shift(1))
        gap_std = gap.rolling(60).std().shift(1)
        signals["gap_z"] = gap / gap_std
    else:
        signals["gap_z"] = pd.DataFrame(
            index=aligned_adj.index, columns=aligned_adj.columns, dtype="float64"
        )

    if volume is not None:
        aligned_volume = _prepare_matrix(volume).reindex_like(aligned_adj)
        log_volume = np.log(aligned_volume.replace(0.0, np.nan))
        volume_mean = log_volume.rolling(60).mean().shift(1)
        volume_std = log_volume.rolling(60).std().shift(1)
        signals["volume_z"] = (log_volume - volume_mean) / volume_std
    else:
        signals["volume_z"] = pd.DataFrame(
            index=aligned_adj.index, columns=aligned_adj.columns, dtype="float64"
        )

    return signals


def build_forward_return_matrices(
    *,
    adj_close: pd.DataFrame,
    horizons: tuple[int, ...],
) -> dict[int, pd.DataFrame]:
    """Compute forward cumulative log-return matrices over requested horizons."""
    aligned_adj = _prepare_matrix(adj_close)
    log_prices = np.log(aligned_adj)
    matrices: dict[int, pd.DataFrame] = {}
    for horizon in horizons:
        frame = log_prices.shift(-horizon) - log_prices
        frame.attrs["horizon"] = horizon
        matrices[horizon] = frame
    return matrices


def write_signal_outputs(
    signal_matrices: dict[str, pd.DataFrame],
    *,
    root: str | Path = ".",
) -> SignalGenerationResult:
    """Persist long-format signal values to the processed universe directory."""
    processed_dir = Path(root) / "data" / "processed" / "universe"
    processed_dir.mkdir(parents=True, exist_ok=True)
    signals_path = processed_dir / "signals.csv"

    rows: list[pd.DataFrame] = []
    for signal_name, matrix in signal_matrices.items():
        long_frame = (
            matrix.reset_index()
            .melt(id_vars="date", var_name="ticker", value_name="value")
            .assign(signal=signal_name)
        )
        rows.append(long_frame.loc[:, ["date", "ticker", "signal", "value"]])

    all_signals = pd.concat(rows, ignore_index=True)
    all_signals["date"] = pd.to_datetime(all_signals["date"]).dt.strftime("%Y-%m-%d")
    all_signals.to_csv(signals_path, index=False)
    return SignalGenerationResult(
        signals_path=signals_path,
        row_count=len(all_signals),
        signal_count=len(signal_matrices),
    )


def run_signal_generation_pipeline(*, root: str | Path = ".") -> SignalGenerationResult:
    """Load processed universe matrices, compute signals, and persist them."""
    adj_close = load_universe_matrix(root, "adj_close")
    open_prices = _try_load_matrix(root, "open")
    close_prices = _try_load_matrix(root, "close")
    volume = _try_load_matrix(root, "volume")
    matrices = build_signal_matrices(
        adj_close=adj_close,
        open_prices=open_prices,
        close_prices=close_prices,
        volume=volume,
    )
    return write_signal_outputs(matrices, root=root)


def _prepare_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Index a universe matrix by date and preserve ticker columns."""
    indexed = frame.copy()
    indexed["date"] = pd.to_datetime(indexed["date"])
    indexed = indexed.sort_values("date", ignore_index=True).set_index("date")
    return indexed.astype("float64")


def _try_load_matrix(root: str | Path, name: str) -> pd.DataFrame | None:
    """Load a matrix if present, otherwise return None."""
    path = Path(root) / "data" / "processed" / "universe" / f"{name}.csv"
    if not path.exists():
        return None
    return load_universe_matrix(root, name)


__all__ = [
    "SIGNAL_NAMES",
    "SignalGenerationResult",
    "build_forward_return_matrices",
    "build_signal_matrices",
    "load_universe_matrix",
    "run_signal_generation_pipeline",
    "write_signal_outputs",
]
