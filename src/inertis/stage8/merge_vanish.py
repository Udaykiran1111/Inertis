"""Stage 8 v6 A2: merge / vanish contact evidence. No training, no labels.

At a collision the two cars often merge into one box or both lose their boxes. For a track A that ENDS at t_a (not at
the image border, not near the clip end) and a track B present near t_a, with the two approaching over the
`approach_s` before t_a (centre distance in box heights decreasing):
  merge : within `window_s` after t_a some box C (any track) has IoU(C, union(last box A, box B at t_a)) >= merge_iou_min;
  vanish: B also ends within `window_s` of t_a and the two last box centres are within `vanish_car_lengths` car lengths
          (car length in px = the larger last-box width, ASSUMPTION).
Event: time t_a (merge) or the mean end time (vanish), contact point = centre of the union box (merge) or midpoint of the
last centres (vanish). Used by Stage 8 v3 only when the ranker accepts no event; verdict 'possible collision (low
confidence)'. All thresholds in config stage8.merge_vanish.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _union(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _centre(b: Sequence[float]) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _at_border(b: Sequence[float], wh: Sequence[float], frac: float) -> bool:
    w, h = wh
    m = frac * max(w, h)
    return b[0] <= m or b[1] <= m or b[2] >= w - m or b[3] >= h - m


def _box_at(ix: Any, tid: int, t: float, tol: float) -> Sequence[float] | None:
    fr = ix.by_t.get(tid, {})
    if not fr:
        return None
    f = min(fr, key=lambda g: abs(ix.times[g] - t))
    return fr[f].box_xyxy if abs(ix.times[f] - t) <= tol else None


def merge_vanish_events(ix: Any, frame_wh: Sequence[float], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """All merge / vanish events of the clip, strongest approach first."""
    win, app, tol = float(cfg["window_s"]), float(cfg["approach_s"]), float(cfg["match_tol_s"])
    if not ix.frames:
        return []
    t_end_clip = max(ix.times[f] for f in ix.frames)
    t_start_clip = min(ix.times[f] for f in ix.frames)
    ends: dict[int, tuple[float, Sequence[float]]] = {}
    for tid, fr in ix.by_t.items():
        if len(fr) < int(cfg["min_track_dets"]):
            continue
        f = max(fr)
        ends[tid] = (ix.times[f], fr[f].box_xyxy)
    by_frame_boxes = [(ix.times[f], d.track_id, d.box_xyxy) for f in ix.frames for d in ix.by_f.get(f, [])]
    out: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for a, (t_a, box_a) in ends.items():
        if t_a > t_end_clip - float(cfg["clip_end_margin_s"]) or t_a - app < t_start_clip:
            continue
        if _at_border(box_a, frame_wh, float(cfg["border_frac"])):
            continue
        for b in ix.by_t:
            if b == a or tuple(sorted((a, b))) in seen:
                continue
            box_b = _box_at(ix, b, t_a, tol)
            if box_b is None:
                continue
            pa0, pb0 = _box_at(ix, a, t_a - app, tol), _box_at(ix, b, t_a - app, tol)
            if pa0 is None or pb0 is None:
                continue
            h = max(box_a[3] - box_a[1], box_b[3] - box_b[1], 1.0)
            d0 = float(np.linalg.norm(_centre(pa0) - _centre(pb0))) / h
            d1 = float(np.linalg.norm(_centre(box_a) - _centre(box_b))) / h
            if d1 >= d0:                                   # not approaching
                continue
            rate = (d0 - d1) / app
            ub = _union(box_a, box_b)
            merged = [c for (t, tid, c) in by_frame_boxes if t_a < t <= t_a + win and tid != a and _iou(c, ub) >= float(cfg["merge_iou_min"])]
            ev = None
            if merged:
                ev = {"kind": "merge", "t": t_a, "point_px": _centre(ub).round(2).tolist()}
            elif b in ends:
                t_b, lb = ends[b]
                carlen = max(box_a[2] - box_a[0], lb[2] - lb[0], 1.0)
                dist = float(np.linalg.norm(_centre(box_a) - _centre(lb)))
                if (abs(t_b - t_a) <= win and dist <= float(cfg["vanish_car_lengths"]) * carlen
                        and t_b <= t_end_clip - float(cfg["clip_end_margin_s"])
                        and not _at_border(lb, frame_wh, float(cfg["border_frac"]))):
                    ev = {"kind": "vanish", "t": (t_a + t_b) / 2, "point_px": ((_centre(box_a) + _centre(lb)) / 2).round(2).tolist()}
            if ev:
                seen.add(tuple(sorted((a, b))))
                out.append({"pair": [int(a), int(b)], **ev, "approach_rate_h_per_s": round(rate, 4)})
    out.sort(key=lambda e: -e["approach_rate_h_per_s"])
    return out
