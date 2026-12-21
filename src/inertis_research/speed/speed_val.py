"""Speed validation of the detector + ByteTrack + 1d-auto calibration + 1e trajectory on real footage
with measured speeds. Nothing of the datasets' own calibration (UTFPR matrix.txt / lanes.xml) enters the pipeline.

Per clip/segment (a local mp4 with real timestamps):
  1. frozen detection+tracking cache (inertis.detect.yolo_track.load_or_run_cached);
  2. tracks doc (fragments excluded) and frozen 1d-auto calibration (auto_calibrate: median background + MoGe-2 + road
     plane + car-size cross-check), MoGe cache in data/cache/;
  3. frozen 1e trajectory (build_trajectory): per-point speed and speed variance.
Per matched vehicle over the ground-truth window:
  point estimate = median 1e speed x middle of the calibration scale range;
  frozen speed range = [median(speed - k sigma) x s_lo, median(speed + k sigma) x s_hi], k = stage9.k_sigma (2).
Outputs only under results/speed/ (never results/stage1/).
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np

from inertis.config import ROOT


def run_frozen(video: pathlib.Path, cfg: dict[str, Any], phys: dict[str, Any], out_dir: pathlib.Path) -> dict[str, Any]:
    from inertis.detect.tracks import build_tracks_doc
    from inertis.detect.yolo_track import load_or_run_cached
    from inertis.geometry.auto_calib import auto_calibrate
    from inertis.io.video import read_timestamps
    from inertis.traj.build import Calibration, build_trajectory

    out_dir.mkdir(parents=True, exist_ok=True)
    tp = out_dir / "trajectory.json"
    if tp.exists():
        return json.loads(tp.read_text(encoding="utf-8"))
    records, stats = load_or_run_cached(video, cfg)
    tdoc = build_tracks_doc(records, video.stem, cfg, stats)
    vcls = set(cfg["detector"]["vehicle_classes"])
    frag = {f["track_id"] for f in tdoc["fragments"]}
    vdets = [r for r in records if r.cls_name in vcls and r.track_id not in frag]
    res: dict[str, Any] = {"clip": video.stem, "n_tracks": len(tdoc["tracks"]), "n_fragments": len(frag),
                           "detector_weights": cfg["detector"]["weights"]}
    try:
        gmap, rep = auto_calibrate(video, vdets, cfg["calibration_auto"], ROOT / "data" / "cache" / f"{video.stem}_moge2.npz")
    except ValueError as e:
        if not str(e).startswith("insufficient input quality"):
            raise
        res.update(status=str(e), vehicles=[])
        tp.write_text(json.dumps(res), encoding="utf-8")
        return res
    ts, _ = read_timestamps(video)
    calib = Calibration(gmap.H, {"description": "1d-auto MoGe-2 road plane", "value_m": float(rep["camera_height_m"])})
    gate = {"passed": True, "reasons": []}
    fps = float(len(ts) / (ts[-1] - ts[0])) if len(ts) > 1 else 30.0
    traj = build_trajectory(video.stem, tdoc, calib, ts, fps, gate, cfg)
    k = float(phys["stage9"]["k_sigma"])
    vehicles = []
    for v in traj["vehicles"]:
        pts = v["points"]
        vehicles.append({"id": v["id"], "class": v["class"],
                         "frame": [p["frame"] for p in pts], "t": [p["t"] for p in pts],
                         "speed": [p["speed_mps"] for p in pts], "sd": [float(np.sqrt(p["var_speed_mps2"])) for p in pts]})
    boxes: dict[int, dict[int, list[float]]] = {}
    for r in records:
        boxes.setdefault(int(r.track_id), {})[int(r.frame)] = list(r.box_xyxy)
    res.update(status="ok", k_sigma=k, scale_range=list(gmap.scale_range), calib_flags=list(gmap.flags),
               homography=np.asarray(gmap.H).tolist(), camera_height_m=rep["camera_height_m"],
               size_check=rep["size_check"], vehicles=vehicles,
               boxes={str(t): {str(f): b for f, b in d.items()} for t, d in boxes.items()})
    tp.write_text(json.dumps(res), encoding="utf-8")
    return res


def vehicle_estimate(v: dict[str, Any], f0: int, f1: int, scale: list[float], k: float) -> dict[str, Any] | None:
    fr = np.asarray(v["frame"])
    sel = (fr >= f0) & (fr <= f1)
    if sel.sum() < 3:
        return None
    sp, sd = np.asarray(v["speed"])[sel], np.asarray(v["sd"])[sel]
    mid = float(np.median(sp))
    s_mid = 0.5 * (float(scale[0]) + float(scale[1]))
    lo = max(0.0, float(np.median(sp - k * sd))) * float(scale[0])
    hi = float(np.median(sp + k * sd)) * float(scale[1])
    return {"est_kmh": mid * s_mid * 3.6, "range_kmh": [lo * 3.6, hi * 3.6], "n_points": int(sel.sum()),
            "unscaled_kmh": mid * 3.6}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("est_kmh") is not None]
    if not ok:
        return {"n_gt": len(rows), "n_matched": 0}
    err = np.array([r["est_kmh"] - r["gt_kmh"] for r in ok])
    cov = [r["range_kmh"][0] <= r["gt_kmh"] <= r["range_kmh"][1] for r in ok]
    rel = np.abs(err) / np.array([r["gt_kmh"] for r in ok])
    return {"n_gt": len(rows), "n_matched": len(ok), "median_abs_err_kmh": round(float(np.median(np.abs(err))), 2),
            "p90_abs_err_kmh": round(float(np.percentile(np.abs(err), 90)), 2), "bias_kmh": round(float(np.mean(err)), 2),
            "median_bias_kmh": round(float(np.median(err)), 2), "median_abs_rel_err_pct": round(100 * float(np.median(rel)), 1),
            "range_contains_truth_pct": round(100 * float(np.mean(cov)), 1),
            "median_range_width_kmh": round(float(np.median([r["range_kmh"][1] - r["range_kmh"][0] for r in ok])), 1)}
