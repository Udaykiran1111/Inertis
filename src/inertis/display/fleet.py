"""which representative body is drawn for a replay vehicle. Display only.

Rule: the detector class limits the choice; inside the class, the body whose nominal length and width are nearest to
the measured display size wins (sum of |ln ratio|; tie: config order). The body is then drawn at the measured size.
The replay's size comes from ONE scale per track times the class shape, so length and width are not independent
measurements: the choice is a plausible shape, not a recognised make or model.
"""
from __future__ import annotations

import math
from typing import Any

from inertis.report.common import read_json, report_cfg
from inertis.display.common import ROOT, display_cfg


def load_manifest() -> dict[str, Any]:
    p = ROOT / display_cfg()["fleet"]["manifest"]
    return read_json(p) if p.is_file() else {"models": {}}


def size_reliable(cls: str, dims: dict[str, float] | None) -> bool:
    """The size sanity guard, unchanged (config/report.yaml models.size_guard)."""
    sg = report_cfg()["models"].get("size_guard") or {}
    if not dims or cls not in sg.get("classes", []):
        return True
    return not (float(dims["L"]) > float(sg["max_length_m"]) or float(dims["H"]) > float(sg["max_height_m"]))


def choose(cls: str | None, dims: dict[str, float] | None) -> dict[str, Any]:
    """{model, size_reliable, reason} for one vehicle; model None = unsupported class (two-wheelers)."""
    cfg = display_cfg()["fleet"]
    cls = (cls or "car").lower()
    if cls in report_cfg()["models"]["unsupported_classes"]:
        return {"model": None, "size_reliable": True, "reason": "two-wheelers are not supported"}
    cls = cls if cls in cfg["class_candidates"] else "car"
    default = cfg["class_default"][cls]
    if not dims or not dims.get("L") or not dims.get("W"):
        return {"model": default, "size_reliable": True, "reason": f"class '{cls}', no measured size: class default"}
    if not size_reliable(cls, dims):
        return {"model": default, "size_reliable": False,
                "reason": f"size not reliable (L={dims['L']:.2f} m, H={dims['H']:.2f} m): class default body and size"}
    nom = cfg["nominal_m"]

    def dist(m: str) -> float:
        return sum(abs(math.log(float(dims[k]) / float(nom[m][k]))) for k in ("L", "W"))
    best = min(cfg["class_candidates"][cls], key=dist)
    return {"model": best, "size_reliable": True,
            "reason": f"class '{cls}', nearest nominal size to L={dims['L']:.2f} m, W={dims['W']:.2f} m"}


def plan(replay: dict[str, Any], identity: dict[str, Any] | None) -> dict[str, Any]:
    """Fleet plan for the viewer: model and body colour per track. Reads the replay; never changes it."""
    cfg = display_cfg()["fleet"]
    ids = {v["track_id"]: v for v in (identity or {}).get("vehicles", [])}
    out = {}
    for role, key in (("collision", "vehicles"), ("other", "context_vehicles")):
        for v in replay.get(key) or []:
            col = v.get("colour") or {}
            measured = col.get("rgb_hex") if col.get("source") not in (None, "class_default") else None
            c = choose(v.get("display_class") or v.get("class"), v.get("display_dims_m"))
            out[str(v["id"])] = {**c, "role": role,
                                 "body_colour": ids.get(v["id"], {}).get("body_colour") or measured or cfg["neutral_grey"]}
    return {"label": cfg["label"], "vehicles": out}
