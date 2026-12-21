"""Stage 8 v5 P1: temporal prior, the "when" signal. No training, no labels.

Per clip, a motion-anomaly signal over time from two sources:
  - frame difference: mean |I_t - I_{t-1}| of a greyscale copy scaled to `width_px` wide, inside the road region
    (ground side of the horizon of the 1d-auto road plane; fallback without a calibration: rows below a low
    percentile of the tracked box bottoms), divided by the frame interval, robust z-score over the clip;
  - tracks: per track sudden change of the box-centre velocity (speed or heading), in box heights / s^2, robust
    z-score over all tracks; per frame the maximum over tracks.
Combined signal = max(z_diff, z_track), clipped at 0. Peaks: greedy, strongest first, at least `min_sep_s` apart.
Prior(t) = max_k (strength_k / strength_1) * exp(-0.5 ((t - t_k) / sigma_s)^2), bounded in [0, 1].
Stage 8 uses it only to ORDER candidate events (the ranker score and both thresholds are unchanged).
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Iterable, Sequence

import numpy as np


def robust_z(x: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 MAD); MAD 0 -> std; both 0 -> zeros."""
    x = np.asarray(x, float)
    if x.size == 0:
        return x
    med = float(np.median(x))
    mad = 1.4826 * float(np.median(np.abs(x - med)))
    s = mad if mad > 1e-12 else float(np.std(x))
    return (x - med) / s if s > 1e-12 else np.zeros_like(x)


def horizon_mask(shape_hw: tuple[int, int], full_wh: Sequence[float], K: Sequence[Sequence[float]],
                 normal_cam: Sequence[float]) -> np.ndarray | None:
    """Ground side of the horizon line l = K^-T n (in full-resolution pixels), sampled on a small grid."""
    h, w = shape_hw
    try:
        l = np.linalg.inv(np.asarray(K, float)).T @ np.asarray(normal_cam, float)
    except np.linalg.LinAlgError:
        return None
    sx, sy = float(full_wh[0]) / w, float(full_wh[1]) / h
    u = (np.arange(w) + 0.5) * sx
    v = (np.arange(h) + 0.5) * sy
    val = l[0] * u[None, :] + l[1] * v[:, None] + l[2]
    ref = l[0] * float(full_wh[0]) / 2 + l[1] * float(full_wh[1]) * 0.98 + l[2]   # bottom centre is road
    if abs(ref) < 1e-12:
        return None
    m = np.sign(val) == np.sign(ref)
    return m if m.mean() > 0.05 else None


def box_bottom_mask(shape_hw: tuple[int, int], full_wh: Sequence[float], boxes: Iterable[Sequence[float]],
                    pct: float) -> np.ndarray:
    """Fallback road region: rows below the `pct` percentile of tracked box bottoms."""
    h, w = shape_hw
    ys = [float(b[3]) for b in boxes]
    y0 = float(np.percentile(ys, pct)) if ys else 0.0
    rows = (np.arange(h) + 0.5) * float(full_wh[1]) / h >= y0
    return np.repeat(rows[:, None], w, axis=1)


def frame_diff_signal(video: str | pathlib.Path, times: np.ndarray, width_px: int,
                      mask_fn: Any) -> tuple[np.ndarray, np.ndarray, str]:
    """Returns (t, diff rate per s, mask source). mask_fn(shape_hw) -> (mask, source)."""
    import av   # multithreaded decode; swscale gives the small greyscale copy directly
    prev = None
    mask = None
    src = ""
    out_t: list[float] = []
    out_v: list[float] = []
    t_prev = None
    with av.open(str(video)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        hs = max(2, int(round(st.codec_context.height * width_px / st.codec_context.width)))
        for k, fr in enumerate(c.decode(st)):
            t = float(times[k]) if k < len(times) else (t_prev or 0.0) + 1.0 / 25
            g = fr.reformat(width=width_px, height=hs, format="gray").to_ndarray().astype(np.float32)
            if mask is None:
                mask, src = mask_fn(g.shape[:2])
            if prev is not None:
                dt = max(t - t_prev, 1e-3)
                d = np.abs(g - prev)[mask]
                out_t.append(t)
                out_v.append(float(d.mean()) / dt if d.size else 0.0)
            prev, t_prev = g, t
    return np.array(out_t), np.array(out_v), src


def track_change_signal(recs: Iterable[Any], vehicle_classes: set[str], min_dets: int) -> dict[float, float]:
    """Per frame time: max over tracks of |v_k - v_(k-1)| / dt (box-centre velocity in box heights / s)."""
    by: dict[int, list[Any]] = {}
    for r in recs:
        if r.cls_name in vehicle_classes:
            by.setdefault(r.track_id, []).append(r)
    out: dict[float, float] = {}
    for rs in by.values():
        if len(rs) < min_dets:
            continue
        rs.sort(key=lambda r: r.t)
        hmed = float(np.median([r.box_xyxy[3] - r.box_xyxy[1] for r in rs])) or 1.0
        c = np.array([[(r.box_xyxy[0] + r.box_xyxy[2]) / 2, (r.box_xyxy[1] + r.box_xyxy[3]) / 2] for r in rs]) / hmed
        t = np.array([r.t for r in rs])
        dt = np.diff(t)
        ok = dt > 1e-6
        v = np.zeros((len(dt), 2))
        v[ok] = np.diff(c, axis=0)[ok] / dt[ok, None]
        for k in range(1, len(v)):
            if not (ok[k] and ok[k - 1]):
                continue
            dtm = 0.5 * (dt[k] + dt[k - 1])
            a = float(np.hypot(*(v[k] - v[k - 1]))) / dtm
            tk = round(float(t[k]), 4)
            out[tk] = max(out.get(tk, 0.0), a)
    return out


def combine(t_diff: np.ndarray, v_diff: np.ndarray, track: dict[float, float]) -> dict[str, Any]:
    zd = robust_z(v_diff) if len(v_diff) else np.zeros(0)
    tt = np.array(sorted(track))
    zt_vals = robust_z(np.array([track[k] for k in tt])) if len(tt) else np.zeros(0)
    times = np.array(sorted(set(np.round(t_diff, 4).tolist()) | set(tt.tolist())))
    zmap_d = dict(zip(np.round(t_diff, 4).tolist(), zd.tolist()))
    zmap_t = dict(zip(tt.tolist(), zt_vals.tolist()))
    zd_all = np.array([zmap_d.get(t, 0.0) for t in times.tolist()])
    zt_all = np.array([zmap_t.get(t, 0.0) for t in times.tolist()])
    comb = np.clip(np.maximum(zd_all, zt_all), 0.0, None)
    return {"t": times.tolist(), "z_diff": zd_all.tolist(), "z_track": zt_all.tolist(), "combined": comb.tolist()}


def find_peaks(t: Sequence[float], s: Sequence[float], n_peaks: int, min_sep_s: float) -> list[dict[str, float]]:
    """Greedy: strongest first, each at least min_sep_s from the ones kept. Only strictly positive values."""
    t, s = np.asarray(t, float), np.asarray(s, float)
    order = np.argsort(-s, kind="stable")
    peaks: list[dict[str, float]] = []
    for i in order:
        if s[i] <= 0 or len(peaks) >= n_peaks:
            break
        if all(abs(t[i] - p["t"]) >= min_sep_s for p in peaks):
            peaks.append({"t": float(t[i]), "strength": float(s[i])})
    return peaks


def prior_at(t: float, peaks: Sequence[dict[str, float]], sigma_s: float) -> float:
    """Bounded in [0, 1]; 0 without peaks."""
    if not peaks or sigma_s <= 0:
        return 0.0
    s1 = max(p["strength"] for p in peaks)
    if s1 <= 0:
        return 0.0
    return float(max((p["strength"] / s1) * math.exp(-0.5 * ((t - p["t"]) / sigma_s) ** 2) for p in peaks))


def clip_signal(clip: str, video: str | pathlib.Path, times: np.ndarray, recs: Sequence[Any], vehicle_classes: set[str],
                tp: dict[str, Any], calib: dict[str, Any] | None, frame_wh: Sequence[float],
                cache_dir: pathlib.Path) -> dict[str, Any]:
    """Cached per clip (cache_dir/<clip>.json, keyed by the signal settings)."""
    key = {k: tp[k] for k in ("width_px", "fallback_box_bottom_pct", "track_min_dets")}
    cp = cache_dir / f"{clip}.json"
    if cp.exists():
        d = json.loads(cp.read_text(encoding="utf-8"))
        if d.get("settings") == key:
            return d

    def mask_fn(shape_hw: tuple[int, int]) -> tuple[np.ndarray, str]:
        if calib and calib.get("K_px") and calib.get("plane_normal_cam"):
            m = horizon_mask(shape_hw, frame_wh, calib["K_px"], calib["plane_normal_cam"])
            if m is not None:
                return m, "1d-auto road plane (ground side of the horizon)"
        return (box_bottom_mask(shape_hw, frame_wh, [r.box_xyxy for r in recs], float(tp["fallback_box_bottom_pct"])),
                f"fallback: rows below the {tp['fallback_box_bottom_pct']}th percentile of tracked box bottoms")

    td, vd, src = frame_diff_signal(video, times, int(tp["width_px"]), mask_fn)
    trk = track_change_signal(recs, vehicle_classes, int(tp["track_min_dets"]))
    d = {"clip": clip, "settings": key, "mask_source": src, **combine(td, vd, trk)}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) and k != "t" else v)
                              for k, v in d.items()}), encoding="utf-8")
    return d


def peaks_for(sig: dict[str, Any], tp: dict[str, Any]) -> list[dict[str, float]]:
    return find_peaks(sig["t"], sig["combined"], int(tp["n_peaks"]), float(tp["min_sep_s"]))
