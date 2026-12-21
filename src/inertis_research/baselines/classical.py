"""classical accident-detection baseline in the style of Ijjina et al. 2019 ("Computer Vision-based Accident
Detection in Traffic Surveillance", arXiv 1911.10037), run on the frozen detector+ByteTrack caches.

From the paper (read 2026-12-09 from the arXiv HTML version):
  - overlap: 2|a.x - b.x| < a.w + b.w and 2|a.y - b.y| < a.h + b.h (box intersection);
  - speed: centroid displacement over Interval = 5 frames / (tau * Interval), scaled by ((H - h)/H + 1);
  - acceleration A = dSs / (tau * Interval); anomaly from the AVERAGE acceleration over 15 frames before the overlap
    vs the MAXIMUM over 15 frames after;
  - trajectory vectors over 5 frames; theta = angle between the two vehicles' trajectories (beta);
  - gamma = change of a vehicle's own trajectory angle over 5 frames;
  - score f(alpha, beta, gamma) in [0, 1]; accident if score > 0.5.
NOT stated in the paper (ASSUMPTION / tuned on development clips): the alpha/beta/gamma conditions and thresholds, the
weights (equal weights used), the minimum trajectory magnitude. Here every anomaly is graded in [0, 1]:
  alpha = min(1, r / accel_rel), r = (max |A| after - mean |A| before) / mean Ss before  [1/s], max over both vehicles
  beta  = min(1, theta / angle_thresh_deg)
  gamma = min(1, dheading / gamma_thresh_deg), dheading = own heading change before vs after, max over both
  score = (alpha + beta + gamma) / 3
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

INTERVAL = 5          # paper
WIN = 15              # paper
SCORE_THRESH = 0.5    # paper


def _per_track(tr: dict[str, np.ndarray], H: float) -> dict[str, np.ndarray]:
    b, t = tr["box"], tr["t"]
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    h = b[:, 3] - b[:, 1]
    n = len(t)
    ss = np.full(n, np.nan)
    vec = np.full((n, 2), np.nan)
    for i in range(INTERVAL, n):
        dt = t[i] - t[i - INTERVAL]
        if dt <= 0:
            continue
        d = c[i] - c[i - INTERVAL]
        vec[i] = d
        ss[i] = ((H - h[i]) / H + 1) * float(np.hypot(*d)) / dt
    acc = np.full(n, np.nan)
    for i in range(2 * INTERVAL, n):
        dt = t[i] - t[i - INTERVAL]
        if dt > 0 and np.isfinite(ss[i]) and np.isfinite(ss[i - INTERVAL]):
            acc[i] = (ss[i] - ss[i - INTERVAL]) / dt
    return {"c": c, "h": h, "ss": ss, "vec": vec, "acc": acc}


def _angle(u: np.ndarray, v: np.ndarray) -> float:
    nu, nv = float(np.hypot(*u)), float(np.hypot(*v))
    if nu < 1e-9 or nv < 1e-9:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(u @ v / (nu * nv), -1, 1))))


def _side(tr: dict[str, np.ndarray], pt: dict[str, np.ndarray], f0: int, min_move_frac: float) -> dict[str, float] | None:
    fr = tr["frame"]
    pre = np.flatnonzero((fr < f0) & (fr >= f0 - WIN))
    post = np.flatnonzero((fr > f0) & (fr <= f0 + WIN))
    i0 = int(np.searchsorted(fr, f0))
    if len(pre) < 2 or len(post) < 2:
        return None
    a_pre = np.abs(pt["acc"][pre])
    a_post = np.abs(pt["acc"][post])
    s_pre = pt["ss"][pre]
    if not (np.isfinite(a_pre).any() and np.isfinite(a_post).any() and np.isfinite(s_pre).any()):
        r = float("nan")
    else:
        r = (float(np.nanmax(a_post)) - float(np.nanmean(a_pre))) / max(float(np.nanmean(s_pre)), 1e-6)
    # trajectory vectors: last valid 5-frame vector before f0, first valid after (min magnitude = frac x box height)
    def valid(idx: np.ndarray) -> list[int]:
        return [int(i) for i in idx if np.isfinite(pt["vec"][i]).all() and
                np.hypot(*pt["vec"][i]) >= min_move_frac * max(pt["h"][i], 1.0)]
    vb = valid(pre)
    va = valid(np.flatnonzero((fr > f0) & (fr <= f0 + WIN + INTERVAL)))
    v_pre = pt["vec"][vb[-1]] if vb else None
    dh = _angle(v_pre, pt["vec"][va[-1]]) if (vb and va) else float("nan")
    return {"r": r, "v_pre": v_pre, "dh": dh, "i0": i0}


def candidate_events(tracks: dict[int, dict[str, np.ndarray]], H: float, W: float, min_move_frac: float) -> list[dict[str, Any]]:
    """Raw paper-style features at the first frame of every overlap episode of every vehicle-track pair."""
    pts = {tid: _per_track(tr, H) for tid, tr in tracks.items()}
    by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for tid, tr in tracks.items():
        for f, b in zip(tr["frame"], tr["box"]):
            by_frame.setdefault(int(f), []).append((tid, b))
    last_overlap: dict[tuple[int, int], int] = {}
    starts: list[tuple[int, int, int, np.ndarray]] = []
    for f in sorted(by_frame):
        items = by_frame[f]
        if len(items) < 2:
            continue
        ids = np.array([i for i, _ in items])
        B = np.array([b for _, b in items])
        cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
        w, h = B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]
        ov = (2 * np.abs(cx[:, None] - cx[None]) < w[:, None] + w[None]) & (2 * np.abs(cy[:, None] - cy[None]) < h[:, None] + h[None])
        ii, jj = np.nonzero(np.triu(ov, 1))
        for i, j in zip(ii, jj):
            key = (int(min(ids[i], ids[j])), int(max(ids[i], ids[j])))
            if last_overlap.get(key, -10) < f - 1:          # new overlap episode
                ib = np.array([max(B[i, 0], B[j, 0]), max(B[i, 1], B[j, 1]), min(B[i, 2], B[j, 2]), min(B[i, 3], B[j, 3])])
                starts.append((key[0], key[1], f, ib))
            last_overlap[key] = f
    out = []
    for a, b, f0, ib in starts:
        sa = _side(tracks[a], pts[a], f0, min_move_frac)
        sb = _side(tracks[b], pts[b], f0, min_move_frac)
        if sa is None or sb is None:
            continue
        theta = _angle(sa["v_pre"], sb["v_pre"]) if (sa["v_pre"] is not None and sb["v_pre"] is not None) else float("nan")
        ta = tracks[a]["t"][min(sa["i0"], len(tracks[a]["t"]) - 1)]
        out.append({"pair": [a, b], "frame": f0, "t": float(ta),
                    "r": float(np.nanmax([sa["r"], sb["r"]])) if np.isfinite([sa["r"], sb["r"]]).any() else float("nan"),
                    "theta": theta, "dh": float(np.nanmax([sa["dh"], sb["dh"]])) if np.isfinite([sa["dh"], sb["dh"]]).any() else float("nan"),
                    "n_min": int(min(len(tracks[a]["t"]), len(tracks[b]["t"]))),
                    "loc_norm": [float((ib[0] + ib[2]) / 2 / W), float((ib[1] + ib[3]) / 2 / H)]})
    return out


def score_events(ev: list[dict[str, Any]], p: dict[str, float]) -> list[float]:
    s = []
    for e in ev:
        if e["n_min"] < p["min_track_dets"]:
            s.append(-1.0)
            continue
        al = 0.0 if not np.isfinite(e["r"]) else min(1.0, max(0.0, e["r"]) / p["accel_rel"])
        be = 0.0 if not np.isfinite(e["theta"]) else min(1.0, e["theta"] / p["angle_thresh_deg"])
        ga = 0.0 if not np.isfinite(e["dh"]) else min(1.0, e["dh"] / p["gamma_thresh_deg"])
        s.append((al + be + ga) / 3)
    return s


def clip_decision(ev: list[dict[str, Any]], p: dict[str, float]) -> dict[str, Any] | None:
    """Highest-scoring overlap event; an accident if its score > the paper's 0.5."""
    if not ev:
        return None
    s = score_events(ev, p)
    k = int(np.argmax(s))
    if s[k] <= SCORE_THRESH:
        return None
    return {**ev[k], "score": float(s[k])}
