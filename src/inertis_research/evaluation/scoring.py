"""Scoring helpers for labelled clips: seeded split by video, matching our tracks to labelled ids, pair, impact time and
verdict scores. No data is read here."""
from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

def split_by_video(video_ids: Iterable[str], seed: int, tune_fraction: float) -> tuple[list[str], list[str]]:
    """Seeded split by VIDEO (never by frame). Sorted first so the split does not depend on listing order."""
    ids = sorted(set(video_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_tune = int(round(tune_fraction * len(ids)))
    tune = sorted(ids[i] for i in perm[:n_tune])
    test = sorted(ids[i] for i in perm[n_tune:])
    return tune, test


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def match_tracks_to_gt(pred: Iterable[tuple[int, int, Sequence[float]]], gt: Iterable[tuple[int, int, Sequence[float]]],
                       iou_min: float) -> dict[int, int | None]:
    """pred, gt: (frame, id, box_xyxy). Each predicted track id -> the gt id it overlaps (IoU >= iou_min) on most
    frames, or None. Used to tell whether a detected pair is the labelled colliding pair."""
    pred = list(pred)   # iterated twice below (a generator would be exhausted after the first pass)
    by_f: dict[int, list[tuple[int, Sequence[float]]]] = {}
    for f, gid, b in gt:
        by_f.setdefault(f, []).append((gid, b))
    votes: dict[int, dict[int, int]] = {}
    for f, pid, b in pred:
        best, bi = None, iou_min
        for gid, gb in by_f.get(f, []):
            v = _iou(b, gb)
            if v >= bi:
                best, bi = gid, v
        if best is not None:
            votes.setdefault(pid, {}).setdefault(best, 0)
            votes[pid][best] += 1
    out: dict[int, int | None] = {}
    for f, pid, _ in pred:
        if pid not in out:
            vv = votes.get(pid)
            out[pid] = max(vv, key=lambda g: (vv[g], -g)) if vv else None
    return out


def pair_correct(pred_pair: Sequence[int] | None, gt_pair: Sequence[int], id_map: dict[int, int | None] | None = None) -> bool:
    """True if the predicted pair maps onto the labelled colliding pair (order-free). Oracle mode: id_map None."""
    if pred_pair is None:
        return False
    mapped = [p if id_map is None else id_map.get(p) for p in pred_pair]
    return None not in mapped and sorted(mapped) == sorted(gt_pair)


def impact_time_error(pred_range: Sequence[float] | None, t_gt: float) -> dict[str, Any]:
    """Distance from the labelled impact time to the reported range (0 if inside) and to its midpoint."""
    if pred_range is None:
        return {"inside": None, "dist_to_range_s": None, "dist_to_mid_s": None}
    lo, hi = float(pred_range[0]), float(pred_range[1])
    d = 0.0 if lo <= t_gt <= hi else min(abs(t_gt - lo), abs(t_gt - hi))
    return {"inside": lo <= t_gt <= hi, "dist_to_range_s": d, "dist_to_mid_s": abs(t_gt - (lo + hi) / 2)}


def verdict_outcome(status: str, gt_has_collision: bool) -> str:
    """Per-clip verdict class: TP / FN / FP / TN, plus 'possible' and 'not evaluable' kept separate."""
    from inertis.stage8.contact import INSUFFICIENT
    from inertis.stage8.detect import NO_COLLISION_EVALUABLE
    from inertis.stage8.motion import COLLISION, NO_COLLISION, POSSIBLE
    if status == POSSIBLE:
        return "possible (collision clip)" if gt_has_collision else "possible (no-collision clip)"
    if status == INSUFFICIENT:
        return "not evaluable"
    called = status == COLLISION
    if status not in (COLLISION, NO_COLLISION, NO_COLLISION_EVALUABLE):
        return f"other: {status}"
    return ("TP" if called else "FN") if gt_has_collision else ("FP" if called else "TN")
