"""Track continuity timeline around the impact (Part 2, B2; spec Section 3.B2).

Reads cached ByteTrack records (results/stage1/<clip>/tracks.json); never runs a detector. Bins of bin_s from
-half_window_s to +half_window_s around the centre time (the v4 event window midpoint; for Tier 3 the v7 audit
candidate window when v4 has none). Pixel-space only (display; no metric claim). Settings: config/app.yaml continuity.

Bin labels (first that applies): FRAME GAP > ID SWITCH > CONTACT / MERGED > OCCLUDED > STOPPED > CLOSING > BOTH VISIBLE.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABELS = ("FRAME GAP", "ID SWITCH", "CONTACT / MERGED", "OCCLUDED", "STOPPED", "CLOSING", "BOTH VISIBLE")


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _ctr(b: list[float]) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _speed(obs: list[dict[str, Any]]) -> float | None:
    if len(obs) < 2 or obs[-1]["t"] <= obs[0]["t"]:
        return None
    (x0, y0), (x1, y1) = _ctr(obs[0]["box_xyxy"]), _ctr(obs[-1]["box_xyxy"])
    return math.hypot(x1 - x0, y1 - y0) / (obs[-1]["t"] - obs[0]["t"])


def load_records(tracks_path: pathlib.Path) -> tuple[list[dict[str, Any]], tuple[float, float] | None]:
    doc = json.loads(tracks_path.read_text(encoding="utf-8"))
    return doc.get("records", []), None


def build_timeline(records: list[dict[str, Any]], pair: list[int] | None, t_center: float | None,
                   cfg: dict[str, Any], frame_wh: list[float] | None = None,
                   frame_times: list[float] | None = None) -> dict[str, Any]:
    c = cfg["continuity"]
    if not pair or len(pair) != 2 or t_center is None:
        return {"available": False, "reason": "no candidate pair / time (nothing to follow)", "bins": []}
    a_id, b_id = int(pair[0]), int(pair[1])
    hw, bs = float(c["half_window_s"]), float(c["bin_s"])
    n = int(round(2 * hw / bs))
    by: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by.setdefault(int(r["track_id"]), []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["t"])
    times = sorted(set(frame_times if frame_times is not None else (r["t"] for r in records)))
    if frame_wh:
        diag = math.hypot(*frame_wh)
    else:
        xs = [r["box_xyxy"][2] for r in records] or [1.0]
        ys = [r["box_xyxy"][3] for r in records] or [1.0]
        diag = math.hypot(max(xs), max(ys))
    A, B = by.get(a_id, []), by.get(b_id, [])
    bins = []
    for i in range(n):
        t0 = t_center - hw + i * bs
        t1 = t0 + bs
        inb = lambda obs: [o for o in obs if t0 <= o["t"] < t1]  # noqa: E731
        a, b = inb(A), inb(B)
        ts = [t for t in times if t0 - 1e-9 <= t < t1]
        prev = [t for t in times if t < t0]
        seq = ([prev[-1]] if prev else []) + ts
        gap = max((y - x for x, y in zip(seq, seq[1:])), default=(bs if not ts else 0.0))
        sa, sb = _speed(a), _speed(b)
        # contact / merge: overlapping boxes in a common frame
        fa = {o["frame"]: o["box_xyxy"] for o in a}
        contact = any(_iou(fa[o["frame"]], o["box_xyxy"]) > float(c["contact_iou"]) for o in b if o["frame"] in fa)
        # id switch: a pair track has ended before t1 and a new id starts in this bin near its last position
        switch = None
        for tid, obs in ((a_id, A), (b_id, B)):
            if not obs or obs[-1]["t"] >= t1:
                continue
            last = obs[-1]
            lx, ly = _ctr(last["box_xyxy"])
            for oid, o2 in by.items():
                if oid in (a_id, b_id) or not o2:
                    continue
                f = o2[0]
                if t0 <= f["t"] < t1 and f["t"] >= last["t"] and f["t"] - last["t"] <= 1.0:
                    fx, fy = _ctr(f["box_xyxy"])
                    if math.hypot(fx - lx, fy - ly) <= float(c["id_switch_max_jump_frac"]) * diag:
                        switch = {"from": tid, "to": oid}
                        break
            if switch:
                break
        closing = False
        common = sorted(set(fa) & {o["frame"] for o in b})
        if len(common) >= 2:
            fb = {o["frame"]: o for o in b}
            fat = {o["frame"]: o["t"] for o in a}
            d = [(fat[f], math.dist(_ctr(fa[f]), _ctr(fb[f]["box_xyxy"]))) for f in (common[0], common[-1])]
            if d[1][0] > d[0][0]:
                closing = (d[0][1] - d[1][1]) / (d[1][0] - d[0][0]) > float(c["closing_min_rate_px_s"])
        stopped = (sa is not None and sb is not None and sa < float(c["stopped_max_px_s"]) and sb < float(c["stopped_max_px_s"]))
        if gap > float(c["frame_gap_s"]):
            label = "FRAME GAP"
        elif switch:
            label = "ID SWITCH"
        elif contact:
            label = "CONTACT / MERGED"
        elif not a or not b:
            label = "OCCLUDED"
        elif stopped:
            label = "STOPPED"
        elif closing:
            label = "CLOSING"
        else:
            label = "BOTH VISIBLE"

        def st(obs, s, all_obs):
            if obs:
                return {"state": "visible", "n_obs": len(obs), "speed_px_s": None if s is None else round(s, 1)}
            if all_obs and all_obs[-1]["t"] < t0:
                return {"state": "track ended", "n_obs": 0, "speed_px_s": None}
            if all_obs and all_obs[0]["t"] >= t1:
                return {"state": "not yet tracked", "n_obs": 0, "speed_px_s": None}
            return {"state": "not visible", "n_obs": 0, "speed_px_s": None}
        bins.append({"t0_s": round(t0, 3), "t1_s": round(t1, 3), "rel_t0_s": round(t0 - t_center, 2),
                     "label": label, "A": st(a, sa, A), "B": st(b, sb, B), "max_frame_gap_s": round(gap, 3),
                     "id_switch": switch})
    return {"available": True, "pair": [a_id, b_id], "t_center_s": round(t_center, 3), "bins": bins,
            "note": "Pixel-space track states from cached ByteTrack records (display only; no rerun)."}


def timeline_for_case(case: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    v4 = case.get("v4") or {}
    pair, tr, src = v4.get("pair"), v4.get("t_range_s"), "v4 event window"
    if not pair or not tr:
        v7 = case.get("v7") or {}
        pair, tr, src = v7.get("pair"), v7.get("t_range_s"), "v7 audit candidate window"
    tp = ROOT / ((case.get("artifacts") or {}).get("tracks") or "")
    if not pair or not tr:
        return {"available": False, "reason": "no candidate pair / time (nothing to follow)", "bins": []}
    if not tp.is_file():
        return {"available": False, "reason": "tracks.json not cached", "bins": []}
    recs, _ = load_records(tp)
    out = build_timeline(recs, pair, (float(tr[0]) + float(tr[1])) / 2, cfg, v4.get("frame_wh"))
    out["centre_source"] = src
    return out
