"""AutoFancam Studio — Phase 2 PySide6 Dark-Mode GUI (lazy PEP 562 exports)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .main_window import MainWindow
    from .preset_io import StudioPreset
    from .theme import DARK_STUDIO_QSS

__all__ = ["DARK_STUDIO_QSS", "MainWindow", "StudioPreset"]

_LAZY_EXPORTS = {
    "MainWindow": (".main_window", "MainWindow"),
    "StudioPreset": (".preset_io", "StudioPreset"),
    "DARK_STUDIO_QSS": (".theme", "DARK_STUDIO_QSS"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr_name = target
    mod = import_module(module_name, __name__)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
