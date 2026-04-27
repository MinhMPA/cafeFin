"""Compatibility tests for deprecated import aliases."""

from __future__ import annotations

import importlib


def test_vvleadlag_import_alias_exposes_signal_backtest_module() -> None:
    """Legacy vvleadlag imports should resolve to the cafefin implementation."""
    module = importlib.import_module("vvleadlag.signal_backtest")

    assert hasattr(module, "run_signal_backtest_pipeline")


def test_vvleadlag_import_alias_exposes_cli_module() -> None:
    """Legacy vvleadlag CLI imports should still resolve during the transition."""
    module = importlib.import_module("vvleadlag.cli")

    assert hasattr(module, "app")
