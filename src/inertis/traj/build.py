"""Stage 1e: tracks (pixels) -> trajectories in road-plane metres with variance.

- Ground point of each box (bottom-centre, ASSUMPTION) is projected with the clip homography.
- Smoothing: local polynomial weighted least squares on REAL timestamps. This is the
  Savitzky-Golay idea generalised to irregular sampling (some clips have mixed 1/24 and 1/12 s
  intervals); window and order from config, shrunk for short tracks.
- Position variance: bbox-size model (config), inflated when the box area departs from its
  own recent median (decision 8, change 2: partial or merged boxes).
- No interpolation across gaps: points exist only where a detection exists.
- Tracks shorter than min_track_detections or min_track_span_s are not trajectories;
  they stay in tracks.json as fragments.
"""
from __future__ import annotations

import pathlib
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import yaml

from inertis.config import ROOT
from inertis.detect.yolo_track import Detection

SCHEMA_CLASSES = {"car", "truck", "bus", "motorcycle", "bicycle", "person", "auto_rickshaw"}


class CalibrationMissing(RuntimeError):
    """No config/clips/<clip_id>.yaml with a homography (Stage 1d not done for this clip)."""


@dataclass
class Calibration:
    homography: np.ndarray        # 3x3, image pixels -> road-plane metres
    scale_ref: dict[str, Any]     # {"description": str, "value_m": float}


def load_calibration(clip_id: str, clips_dir: pathlib.Path | None = None) -> Calibration:
    p = (clips_dir or ROOT / "config" / "clips") / f"{clip_id}.yaml"
    if not p.exists():
        raise CalibrationMissing(f"no calibration file {p}")
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if "homography" not in d or "scale_ref" not in d:
        raise CalibrationMissing(f"{p} has no homography/scale_ref")
    H = np.asarray(d["homography"], dtype=float)
    if H.shape != (3, 3):
        raise ValueError(f"homography in {p} is not 3x3")
    return Calibration(H, dict(d["scale_ref"]))


def project(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Apply homography to (N,2) pixel points -> (N,2) metres."""
    pts = np.asarray(pts_px, dtype=float).reshape(-1, 2)
    hom = np.c_[pts, np.ones(len(pts))] @ H.T
    return hom[:, :2] / hom[:, 2:3]


def ground_point(box: Sequence[float], mode: str) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    if mode == "bottom_centre":
        return (x1 + x2) / 2.0, y2
    if mode == "centre":
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    raise ValueError(f"unknown ground_point mode {mode}")


def bbox_position_variance(box_h: np.ndarray, vcfg: dict[str, Any]) -> np.ndarray:
    """Larger box => smaller variance: ref_var * (ref_h / h)^2 (model from config)."""
    h = np.maximum(np.asarray(box_h, dtype=float), 1.0)
    return float(vcfg["ref_var_m2"]) * (float(vcfg["ref_box_height_px"]) / h) ** 2


def area_inflation(areas: np.ndarray, ref_frames: int, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """Factor >= 1 per point: 1 + (|A/A_med - 1| / tol)^2, A_med = median of the previous
    `ref_frames` areas of the same track (none for the first point -> factor 1).
    Returns (factor, relative_deviation)."""
    a = np.asarray(areas, dtype=float)
    fac = np.ones(len(a))
    dev = np.zeros(len(a))
    for i in range(1, len(a)):
        med = float(np.median(a[max(0, i - ref_frames):i]))
        if med > 0:
            dev[i] = abs(a[i] / med - 1.0)
            fac[i] = 1.0 + (dev[i] / tolerance) ** 2
    return fac, dev


def smoothing_window(n: int, window: int, polyorder: int) -> tuple[int, int]:
    """Window = min(window, largest odd <= n); polyorder = min(polyorder, window - 1)."""
    w = min(int(window), n if n % 2 == 1 else n - 1)
    w = max(w, 1)
    return w, max(0, min(int(polyorder), w - 1))


def local_poly_fit(
    t: np.ndarray, y: np.ndarray, var: np.ndarray, i: int, window: int, order: int
) -> tuple[float, float, float, float, float]:
    """Weighted LS polynomial in (t - t_i) over a window of `window` points around i
    (shifted at the track ends). Returns (value, slope, var_value, var_slope, cov)."""
    n = len(t)
    half = window // 2
    lo = min(max(0, i - half), max(0, n - window))
    hi = min(n, lo + window)
    tt = t[lo:hi] - t[i]
    w = 1.0 / np.maximum(var[lo:hi], 1e-12)
    k = min(order, len(tt) - 1)
    A = np.vander(tt, k + 1, increasing=True)            # columns 1, dt, dt^2 ...
    AtW = A.T * w
    cov = np.linalg.pinv(AtW @ A)
    beta = cov @ (AtW @ y[lo:hi])
    val = float(beta[0])
    if k >= 1:
        return val, float(beta[1]), float(cov[0, 0]), float(cov[1, 1]), float(cov[0, 1])
    return val, 0.0, float(cov[0, 0]), float("inf"), 0.0


def build_vehicle(
    recs: Sequence[Detection], calib: Calibration, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Trajectory dict for one track (assumed long enough)."""
    tc = cfg["trajectory"]
    rs = sorted(recs, key=lambda r: r.frame)
    t = np.array([r.t for r in rs], dtype=float)
    boxes = np.array([r.box_xyxy for r in rs], dtype=float)
    gp = np.array([ground_point(b, tc["ground_point"]) for b in boxes])
    xy = project(calib.homography, gp)
    h = boxes[:, 3] - boxes[:, 1]
    area = (boxes[:, 2] - boxes[:, 0]) * h
    var0 = bbox_position_variance(h, tc["variance"])
    fac, dev = area_inflation(area, int(tc["area_inflation"]["ref_frames"]),
                              float(tc["area_inflation"]["tolerance"]))
    var = var0 * fac
    win, order = smoothing_window(len(rs), int(tc["savgol_window"]), int(tc["savgol_polyorder"]))
    if win < 3 or order < 1:
        raise ValueError(f"track {rs[0].track_id}: {len(rs)} points is too short for a velocity fit")
    vmin = float(tc["min_speed_for_heading_mps"])
    undef_var = float(tc["heading_undefined_var_deg2"])
    tol = float(tc["area_inflation"]["tolerance"])
    pts = []
    last_heading = None
    for i, r in enumerate(rs):
        x, vx, _vxx, svx, cx = local_poly_fit(t, xy[:, 0], var, i, win, order)
        y, vy, _vyy, svy, cy = local_poly_fit(t, xy[:, 1], var, i, win, order)
        speed = float(np.hypot(vx, vy))
        flags: list[str] = []
        if dev[i] > tol:
            flags.append("box_area_jump")
        if speed > 0:
            jx, jy = vx / speed, vy / speed
            var_speed = jx * jx * svx + jy * jy * svy
        else:
            var_speed = max(svx, svy)
        if speed >= vmin:
            heading = float(np.degrees(np.arctan2(vy, vx)))
            hx, hy = -vy / speed ** 2, vx / speed ** 2
            var_heading = float(np.degrees(1.0) ** 2 * (hx * hx * svx + hy * hy * svy))
            last_heading = heading
        else:
            heading = last_heading if last_heading is not None else 0.0
            var_heading = undef_var
            flags.append("heading_undefined_low_speed")
        pts.append({
            "frame": int(r.frame), "t": float(r.t), "x_m": float(x), "y_m": float(y),
            "speed_mps": speed, "heading_deg": float(heading),
            "var_pos_m2": float(var[i]), "var_speed_mps2": float(max(var_speed, 0.0)),
            "var_heading_deg2": float(max(var_heading, 0.0)),
            "conf": float(r.conf), "quality_flags": flags,
        })
    cls = majority_class(rs)
    return {"id": int(rs[0].track_id), "class": cls if cls in SCHEMA_CLASSES else "other", "points": pts}


def majority_class(recs: Sequence[Detection]) -> str:
    cnt: dict[str, int] = defaultdict(int)
    for r in recs:
        cnt[r.cls_name] += 1
    return max(sorted(cnt), key=lambda c: cnt[c])


def build_trajectory(
    clip_id: str,
    tracks_doc: dict[str, Any],
    calib: Calibration,
    timestamps: np.ndarray,
    fps_nominal: float,
    quality_gate: dict[str, Any],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """trajectory.json document (schemas/trajectory.json). Fragments are excluded."""
    keep_cls = set(cfg["detector"]["vehicle_classes"])
    frag = {f["track_id"] for f in tracks_doc["fragments"]}
    by_id: dict[int, list[Detection]] = defaultdict(list)
    for r in tracks_doc["records"]:
        d = Detection(**r)
        if d.track_id not in frag:
            by_id[d.track_id].append(d)
    vehicles = []
    for tid in sorted(by_id):
        if majority_class(by_id[tid]) not in keep_cls:
            continue
        vehicles.append(build_vehicle(by_id[tid], calib, cfg))
    return {
        "clip_id": clip_id,
        "fps_nominal": float(fps_nominal),
        "timestamps_s": [float(v) for v in timestamps],
        "calibration": {"homography": calib.homography.tolist(), "scale_ref": calib.scale_ref},
        "vehicles": vehicles,
        "quality_gate": {"passed": bool(quality_gate["passed"]), "reasons": list(quality_gate["reasons"])},
    }


def plot_speeds(traj: dict[str, Any], out_png: str | pathlib.Path) -> str:
    """Speed vs time per vehicle, with +/- 2 sigma band."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for v in traj["vehicles"]:
        t = np.array([p["t"] for p in v["points"]])
        s = np.array([p["speed_mps"] for p in v["points"]])
        sd = np.sqrt([p["var_speed_mps2"] for p in v["points"]])
        line, = ax.plot(t, s, lw=1, label=f"{v['class']} #{v['id']}")
        ax.fill_between(t, np.maximum(s - 2 * sd, 0), s + 2 * sd, color=line.get_color(), alpha=0.15)
    ax.set_xlabel("time (s, real timestamps)")
    ax.set_ylabel("speed (m/s)")
    ax.set_title(f"{traj['clip_id']}: speed per track (band = +/- 2 sigma)")
    if len(traj["vehicles"]) <= 12:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return str(out_png)
