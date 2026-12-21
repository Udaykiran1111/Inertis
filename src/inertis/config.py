"""Config loading. All tunables live in config/*.yaml."""
from __future__ import annotations

import copy
import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def apply_tracker_flag(cfg: dict[str, Any]) -> dict[str, Any]:
    """detector.botsort_reid.enabled (v4 candidate, default off) -> detector.tracker = that tracker file.
    The tracker string is part of the detection-cache key, so BoT-SORT tracks never mix with ByteTrack caches."""
    d = cfg.get("detector", {})
    br = d.get("botsort_reid") or {}
    if br.get("enabled"):
        d["tracker"] = br["tracker"]
    return cfg


def apply_overrides(cfg: dict[str, Any], tracker: str | None = None, weights: str | None = None,
                    imgsz: int | None = None) -> dict[str, Any]:
    """Evaluation-only overrides (Part 3 / Part 4): tracker 'bytetrack' | 'botsort_reid', detector weights, imgsz.
    Returns a modified deep copy; the yaml files are never changed."""
    c = copy.deepcopy(cfg)
    d = c["detector"]
    if tracker == "botsort_reid":
        d.setdefault("botsort_reid", {})["enabled"] = True
        d["tracker"] = d["botsort_reid"]["tracker"]
    elif tracker == "bytetrack":
        d.setdefault("botsort_reid", {})["enabled"] = False
        d["tracker"] = "bytetrack.yaml"
    elif tracker is not None:
        raise ValueError(f"unknown tracker {tracker}")
    if weights is not None:
        d["weights"] = weights
    if imgsz is not None:
        d["imgsz"] = int(imgsz)
    return c


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Nested dict merge (over wins); used for `pipeline_overrides` in real-eval configs."""
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_pipeline_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    """Load config/pipeline.yaml (or an explicit path)."""
    p = path or CONFIG_DIR / "pipeline.yaml"
    return apply_tracker_flag(yaml.safe_load(p.read_text(encoding="utf-8")))


def load_physics_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    """Load config/physics.yaml (or an explicit path)."""
    p = path or CONFIG_DIR / "physics.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))
