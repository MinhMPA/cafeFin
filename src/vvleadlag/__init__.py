"""Compatibility shim for the deprecated vvleadlag package name."""

from __future__ import annotations

from importlib import import_module

_cafefin = import_module("cafefin")

__all__ = getattr(_cafefin, "__all__", [])
__path__ = _cafefin.__path__
__version__ = getattr(_cafefin, "__version__", "0.1.0")


def __getattr__(name: str):
    """Resolve deprecated vvleadlag attribute access from cafefin."""
    return getattr(_cafefin, name)
