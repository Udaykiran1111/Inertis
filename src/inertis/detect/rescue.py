"""v6 A1: rescue cars at contact. Inference only, no training, no labels.

At a crash both cars often merge into one blob and lose their boxes. Around the top-N Stage 8 candidate events (any
score) and the strongest motion-anomaly peak, detection is re-run at a lower confidence on every frame of a
+-half_window_s window and re-tracked inside the window (fresh ByteTrack per window). Window tracks are stitched to
the outside tracks: same id when they overlap a base track (mean IoU >= stitch_iou over shared frames) or continue it
(IoU >= continue_iou with its nearest box within continue_s of the window track's ends); otherwise a new id.
A window box is added only where no base box of the frame overlaps it (IoU >= dup_iou) and its id has no box there.
Windows are cached per clip.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection, _device, _resolve_weights, resolve_classes, results_to_records

NEW_ID_BASE = 10_000_000


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def merge_windows(centres: Sequence[float], half: float, t_max: float) -> list[list[float]]:
    w = sorted([max(0.0, c - half), min(t_max, c + half)] for c in centres)
    out: list[list[float]] = []
    for a, b in w:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in out]


def window_centres(r8: dict[str, Any], peaks: Sequence[dict[str, float]] | None, n_top: int) -> list[float]:
    """Top-n candidate events (any score, distinct pairs) + the strongest anomaly peak."""
    cs, seen = [], set()
    for x in r8.get("candidates") or []:
        k = tuple(sorted(x["pair"]))
        if k in seen:
            continue
        seen.add(k)
        cs.append(float(x["t0"]))
        if len(cs) >= n_top:
            break
    if peaks:
        cs.append(float(max(peaks, key=lambda p: p["strength"])["t"]))
    return cs


def detect_windows(video: pathlib.Path, windows: Sequence[Sequence[float]], ts: np.ndarray, cfg: dict[str, Any],
                   rcfg: dict[str, Any]) -> list[list[Detection]]:
    """Per window: detection at rcfg.conf on every frame inside it, fresh tracker per window."""
    import cv2
    from ultralytics import YOLO
    d = cfg["detector"]
    from inertis.config import ROOT
    tracker = str(ROOT / d["tracker"]) if (ROOT / d["tracker"]).is_file() else d["tracker"]
    out: list[list[Detection]] = []
    spans = [(int(np.searchsorted(ts, a, "left")), int(np.searchsorted(ts, b, "right")) - 1) for a, b in windows]
    out: list[list[Detection]] = [[] for _ in windows]
    cap = cv2.VideoCapture(str(video))
    cur, model, names, classes = -1, None, None, None
    k = -1
    last = max((f1 for _, f1 in spans), default=-1)
    while k < last:
        if not cap.grab():
            break
        k += 1
        wi = next((i for i, (f0, f1) in enumerate(spans) if f0 <= k <= f1), None)
        if wi is None:
            continue
        if wi != cur:                                       # fresh model + tracker per window
            model = YOLO(_resolve_weights(cfg))
            classes, names = resolve_classes(getattr(model, "names", None), cfg)
            cur = wi
        ok, frame = cap.retrieve()
        if not ok:
            continue
        res = model.track(frame, persist=True, tracker=tracker, imgsz=int(d["imgsz"]), conf=float(rcfg["conf"]),
                          classes=list(classes), device=_device(), verbose=False)[0]
        out[wi].extend(results_to_records(res, k, float(ts[k]) if k < len(ts) else float("nan"), names))
    cap.release()
    return out


def stitch(base: Sequence[Detection], wins: Sequence[Sequence[Detection]], rcfg: dict[str, Any]) -> tuple[list[Detection], dict[str, Any]]:
    by_tid: dict[int, dict[int, Detection]] = {}
    by_f: dict[int, list[Detection]] = {}
    for r in base:
        by_tid.setdefault(r.track_id, {})[r.frame] = r
        by_f.setdefault(r.frame, []).append(r)
    added: list[Detection] = []
    stats = {"window_tracks": 0, "stitched_same": 0, "stitched_continue": 0, "new_ids": 0, "boxes_added": 0}
    for wi, recs in enumerate(wins):
        wt: dict[int, list[Detection]] = {}
        for r in recs:
            wt.setdefault(r.track_id, []).append(r)
        for wid, rs in wt.items():
            stats["window_tracks"] += 1
            best, best_v = None, 0.0
            for tid, fr in by_tid.items():
                ious = [_iou(r.box_xyxy, fr[r.frame].box_xyxy) for r in rs if r.frame in fr]
                if len(ious) >= 2 and float(np.mean(ious)) > best_v:
                    best, best_v = tid, float(np.mean(ious))
            if best is not None and best_v >= float(rcfg["stitch_iou"]):
                new_id = best
                stats["stitched_same"] += 1
            else:
                new_id = None
                rs.sort(key=lambda r: r.t)
                for end in (rs[0], rs[-1]):
                    cand, cv = None, 0.0
                    for tid, fr in by_tid.items():
                        near = [d for d in fr.values() if abs(d.t - end.t) <= float(rcfg["continue_s"]) and d.frame != end.frame]
                        if near:
                            v = max(_iou(end.box_xyxy, d.box_xyxy) for d in near)
                            if v > cv:
                                cand, cv = tid, v
                    if cand is not None and cv >= float(rcfg["continue_iou"]):
                        new_id = cand
                        break
                if new_id is not None:
                    stats["stitched_continue"] += 1
                else:
                    new_id = NEW_ID_BASE + wi * 10_000 + int(wid)
                    stats["new_ids"] += 1
            for r in rs:
                if r.frame in by_tid.get(new_id, {}):
                    continue
                if any(_iou(r.box_xyxy, b.box_xyxy) >= float(rcfg["dup_iou"]) for b in by_f.get(r.frame, [])):
                    continue
                d = Detection(r.frame, r.t, int(new_id), r.cls_id, r.cls_name, r.conf, list(r.box_xyxy))
                added.append(d)
                by_tid.setdefault(new_id, {})[r.frame] = d
                by_f.setdefault(r.frame, []).append(d)
    stats["boxes_added"] = len(added)
    return sorted(list(base) + added, key=lambda r: (r.frame, r.track_id)), stats


def rescue(clip: str, video: pathlib.Path, base: Sequence[Detection], windows: Sequence[Sequence[float]], ts: np.ndarray,
           cfg: dict[str, Any], cache_dir: pathlib.Path) -> tuple[list[Detection], dict[str, Any]]:
    rcfg = cfg["detector"]["rescue"]
    d = cfg["detector"]
    key = json.dumps({"w": windows, "weights": d["weights"], "imgsz": d["imgsz"], "conf": rcfg["conf"],
                      "tracker": d["tracker"]}, sort_keys=True)
    cp = cache_dir / f"{clip}_{hashlib.sha1(key.encode()).hexdigest()[:10]}.json"
    if cp.exists():
        wins = [[Detection(**r) for r in w] for w in json.loads(cp.read_text(encoding="utf-8"))["windows_records"]]
    else:
        wins = detect_windows(video, windows, ts, cfg, rcfg)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cp.write_text(json.dumps({"clip": clip, "key": json.loads(key),
                                  "windows_records": [[r.__dict__ for r in w] for w in wins]}), encoding="utf-8")
    merged, st = stitch(base, wins, rcfg)
    return merged, {"windows_s": [list(w) for w in windows], **st, "cache": cp.name}
