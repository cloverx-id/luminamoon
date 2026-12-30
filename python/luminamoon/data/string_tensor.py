"""Compatibility shim re-exporting `LuneString` and deprecated `StringTensor`."""

from __future__ import annotations

from .lune_string import LuneString, StringTensor

__all__ = ["LuneString", "StringTensor"]
