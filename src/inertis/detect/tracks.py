"""tracks.json (schemas/tracks.json): records, per-track summary, fragments."""
from __future__ import annotations

import json
import pathlib
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection


def summarise_tracks(
    records: Sequence[Detection], min_detections: int, min_span_s: float
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Per-track summary and the fragment list. Class shares are plain detection counts."""
    by_id: dict[int, list[Detection]] = defaultdict(list)
    for r in records:
        by_id[r.track_id].append(r)
    tracks: list[dict[str, Any]] = []
    fragments: list[dict[str, Any]] = []
    for tid in sorted(by_id):
        rs = sorted(by_id[tid], key=lambda r: r.frame)
        n = len(rs)
        ts = [r.t for r in rs if np.isfinite(r.t)]
        t0, t1 = (min(ts), max(ts)) if ts else (float("nan"), float("nan"))
        span = (t1 - t0) if ts else 0.0
        cnt = Counter(r.cls_name for r in rs)
        maj, k = cnt.most_common(1)[0]
        reasons = []
        if n < min_detections:
            reasons.append("too_few_detections")
        if span < min_span_s:
            reasons.append("too_short_span")
        tracks.append({
            "track_id": tid, "n_detections": n, "t_first": t0, "t_last": t1, "span_s": span,
            "class_shares": {c: v / n for c, v in sorted(cnt.items())},
            "majority_class": maj, "majority_share": k / n,
            "median_box_height_px": float(np.median([r.box_xyxy[3] - r.box_xyxy[1] for r in rs])),
            "is_fragment": bool(reasons),
        })
        if reasons:
            fragments.append({"track_id": tid, "n_detections": n, "span_s": span, "reasons": reasons})
    return tracks, fragments


def build_tracks_doc(
    records: Sequence[Detection], clip_id: str, cfg: dict[str, Any], stats: dict[str, Any]
) -> dict[str, Any]:
    d = cfg["detector"]
    tcfg = cfg["trajectory"]
    tracks, fragments = summarise_tracks(
        records, int(tcfg["min_track_detections"]), float(tcfg["min_track_span_s"]))
    return {
        "clip_id": clip_id,
        "detector": {
            "weights": str(d["weights"]), "imgsz": int(d["imgsz"]), "vid_stride": int(d["vid_stride"]),
            "conf": float(d["conf"]), "tracker": str(d["tracker"]), "classes": [int(c) for c in d["classes"]],
        },
        "timestamp_source": str(stats.get("timestamp_source", "unknown")),
        "frames_processed": int(stats.get("frames_processed", 0)),
        "min_track": {"min_detections": int(tcfg["min_track_detections"]),
                      "min_span_s": float(tcfg["min_track_span_s"])},
        "records": [asdict(r) for r in records],
        "tracks": tracks,
        "fragments": fragments,
    }


def write_tracks_doc(doc: dict[str, Any], out_path: str | pathlib.Path) -> None:
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc), encoding="utf-8")


def read_tracks_doc(path: str | pathlib.Path) -> dict[str, Any]:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def records_from_doc(doc: dict[str, Any]) -> list[Detection]:
    return [Detection(**r) for r in doc["records"]]
