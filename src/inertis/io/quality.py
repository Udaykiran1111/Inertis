"""Stage 1f: basic quality gate.

Rules:
- Decision 7: timing is gated on the LARGEST real frame interval and on the share of
  duplicated frames, not on the interval jitter ratio (VFR clips are fine if no
  interval is long).
- Decision 1: blur threshold kept (config); blur is measured on the whole frame and, when a
  crash region is given, on that region too. A region not given is reported as not measured.
If any check fails the clip gets "insufficient input quality".
"""
from __future__ import annotations

import pathlib
from typing import Any, Sequence

import cv2
import numpy as np

from inertis.io.video import blur_score, iter_frames

INSUFFICIENT = "insufficient input quality"


def frame_difference_stats(
    path: str | pathlib.Path, timestamps: np.ndarray, percentile: float, max_abs_diff: float
) -> dict[str, Any]:
    """Duplicate-frame count. A frame is a duplicate of the previous one when the
    `percentile`-th percentile of |grey difference| (full resolution) is below `max_abs_diff`,
    i.e. nothing changed anywhere, not even locally. (A whole-frame mean is NOT used: on a
    fixed camera it is tiny for genuinely new frames because the background is static.)"""
    prev = None
    vals: list[float] = []
    for _i, _t, fr in iter_frames(path, 1, timestamps):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            vals.append(float(np.percentile(np.abs(g - prev), percentile)))
        prev = g
    d = np.asarray(vals)
    n_dup = int(np.sum(d < max_abs_diff)) if len(d) else 0
    return {"n_pairs": int(len(d)), "n_duplicate": n_dup,
            "duplicate_share": (n_dup / len(d)) if len(d) else 0.0,
            "diff_percentile": percentile,
            "diff_at_percentile_median": float(np.median(d)) if len(d) else None,
            "diff_at_percentile_min": float(d.min()) if len(d) else None}


def region_blur(
    path: str | pathlib.Path, region_xyxy: Sequence[float], timestamps: np.ndarray,
    t_range: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Median Laplacian variance of the crop over frames in t_range (all frames if None)."""
    x1, y1, x2, y2 = (int(round(v)) for v in region_xyxy)
    vals = []
    for _i, t, fr in iter_frames(path, 1, timestamps):
        if t_range is not None and not (t_range[0] <= t <= t_range[1]):
            continue
        crop = fr[max(0, y1):y2, max(0, x1):x2]
        if crop.size:
            vals.append(blur_score(crop))
    return {"region_xyxy": [x1, y1, x2, y2], "t_range_s": list(t_range) if t_range else None,
            "n_frames": len(vals), "median": float(np.median(vals)) if vals else None}


def quality_gate(
    probe: dict[str, Any],
    timestamps: np.ndarray,
    dup: dict[str, Any],
    mean_track_conf: float | None,
    cfg: dict[str, Any],
    crash_region_blur: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return {passed, reasons, metrics, notes}. reasons lists failed checks only."""
    q = cfg["quality_gate"]
    reasons: list[str] = []
    notes: list[str] = []
    w, h = int(probe["width"]), int(probe["height"])
    if w < int(q["min_width_px"]) or h < int(q["min_height_px"]):
        reasons.append(f"resolution {w}x{h} below {q['min_width_px']}x{q['min_height_px']}")
    dt = np.diff(np.asarray(timestamps, dtype=float))
    max_gap = float(dt.max()) if len(dt) else float("inf")
    if not max_gap <= float(q["max_gap_s"]):
        reasons.append(f"largest frame interval {max_gap:.3f} s above {q['max_gap_s']} s")
    if dup["duplicate_share"] > float(q["max_duplicate_share"]):
        reasons.append(f"duplicated frames {dup['duplicate_share']:.3f} above {q['max_duplicate_share']}")
    if mean_track_conf is None:
        reasons.append("no tracked vehicles")
    elif mean_track_conf < float(q["min_mean_conf"]):
        reasons.append(f"mean tracked-vehicle conf {mean_track_conf:.3f} below {q['min_mean_conf']}")
    blur_thr = float(q["min_blur_laplacian_var"])
    blur_whole = float(probe["blur"]["median"])
    if blur_whole < blur_thr:
        reasons.append(f"whole-frame blur {blur_whole:.1f} below {blur_thr}")
    if crash_region_blur is None or crash_region_blur.get("median") is None:
        notes.append("crash-region blur not measured (no region given)")
    elif crash_region_blur["median"] < blur_thr:
        reasons.append(f"crash-region blur {crash_region_blur['median']:.1f} below {blur_thr}")
    return {
        "passed": not reasons,
        "reasons": reasons,
        "result": "passed" if not reasons else INSUFFICIENT,
        "notes": notes,
        "metrics": {
            "width": w, "height": h, "max_gap_s": max_gap,
            "duplicate_share": dup["duplicate_share"], "n_duplicate": dup["n_duplicate"],
            "mean_track_conf": mean_track_conf, "blur_whole_median": blur_whole,
            "blur_crash_region": crash_region_blur,
        },
    }
