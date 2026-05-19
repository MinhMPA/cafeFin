"""Run the full 2026-05-19 Vietnam equity research pipeline."""

from data_fetch import run_data_fetch
from clean_data import run_clean_data
from features import run_features
from backtest import run_backtests
from rank_signals import run_rank_signals
from generate_report import run_generate_report


def main() -> None:
    run_data_fetch()
    run_clean_data()
    run_features()
    run_backtests()
    run_rank_signals()
    run_generate_report()


if __name__ == "__main__":
    main()
