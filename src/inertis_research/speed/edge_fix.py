"""edge-truncation fix for speed fitting (general rule, not tuned on UTFPR;).

A detection whose box touches the image border (within edge_fix.border_margin_px of any edge) is dropped before the
frozen 1e trajectory fit (build_trajectory), because a truncated box moves the ground-contact point and corrupts the
fitted speed. Everything else is frozen and reused: the same cached detections, the same fragment set, the same saved
1d-auto homography and scale range (no MoGe rerun). The frozen code is called, never modified.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from inertis_research.speed.speed_val import vehicle_estimate


def touches_border(box: list[float], W: float, H: float, m: float) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= m or y1 <= m or x2 >= W - m or y2 >= H - m


def rebuild_without_border(video, cfg: dict[str, Any], frozen: dict[str, Any], W: float, H: float,
                           ef: dict[str, Any]) -> dict[str, Any]:
    """Frozen 1e trajectory rebuilt with border-touching detections removed. Returns {track_id: vehicle dict}."""
    from dataclasses import asdict

    from inertis.detect.tracks import build_tracks_doc
    from inertis.detect.yolo_track import load_or_run_cached
    from inertis.io.video import read_timestamps
    from inertis.traj.build import Calibration, build_trajectory

    records, stats = load_or_run_cached(video, cfg)       # cached: no detector run
    tdoc = build_tracks_doc(records, video.stem, cfg, stats)  # fragment set decided on ALL detections, as frozen
    m = float(ef["border_margin_px"])
    keep = [r for r in records if not touches_border(list(r.box_xyxy), W, H, m)]
    n_min = int(ef["min_window_points"])
    cnt: dict[int, int] = {}
    for r in keep:
        cnt[int(r.track_id)] = cnt.get(int(r.track_id), 0) + 1
    tdoc["records"] = [asdict(r) for r in keep if cnt[int(r.track_id)] >= n_min]
    calib = Calibration(np.asarray(frozen["homography"]), {"description": "1d-auto MoGe-2 road plane (frozen run, reused)",
                                                           "value_m": float(frozen["camera_height_m"])})
    ts, _ = read_timestamps(video)
    fps = float(len(ts) / (ts[-1] - ts[0])) if len(ts) > 1 else 30.0
    traj = build_trajectory(video.stem, tdoc, calib, ts, fps, {"passed": True, "reasons": []}, cfg)
    out = {}
    for v in traj["vehicles"]:
        pts = v["points"]
        out[int(v["id"])] = {"id": v["id"], "frame": [p["frame"] for p in pts], "t": [p["t"] for p in pts],
                             "speed": [p["speed_mps"] for p in pts],
                             "sd": [float(np.sqrt(p["var_speed_mps2"])) for p in pts]}
    return {"vehicles": out, "n_dropped_border": len(records) - len(keep), "n_records": len(records)}


def estimate_with_fallback(v: dict[str, Any] | None, f0: int, f1: int, fps: float, scale: list[float], k: float,
                           ef: dict[str, Any]) -> dict[str, Any]:
    """GT window first; if < min_window_points non-border points, the window grows to at most +-window_extend_max_s."""
    if v is None:
        return {"fail": "track has no non-border points"}
    est = vehicle_estimate(v, f0, f1, scale, k)
    if est is not None:
        return {**est, "window": "gt"}
    ext = int(round(float(ef["window_extend_max_s"]) * fps))
    fr = np.asarray(v["frame"])
    n_min = int(ef["min_window_points"])
    for d in range(1, ext + 1):
        if int(((fr >= f0 - d) & (fr <= f1 + d)).sum()) >= n_min:
            est = vehicle_estimate(v, f0 - d, f1 + d, scale, k)
            return {**est, "window": f"extended {d} frames"}
    return {"fail": "insufficient input quality (fewer than 3 non-border points near the GT window)"}
