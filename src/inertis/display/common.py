"""Shared helpers: config and paths."""
from __future__ import annotations

import functools
import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "config" / "viewer.yaml"


@functools.lru_cache(maxsize=1)
def display_cfg() -> dict[str, Any]:
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
