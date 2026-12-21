"""Loader for a labelled set of simulated crash videos.

EVALUATION ONLY (project rule): never train on these videos. Results are "SIMULATED held-out test".

Expected layout:
- labels.csv: one row per video; used columns: rgb_path, type, accident_time (s),
  accident_frame, annotations_start_offset, no_frames, duration (s). annotations_path says *.json.gz, but the
  files on disk are directories video_annotations/<stem>.json/<stem>.json (plain JSON).
- split.json: {"test": [...], "val": [...], "train": [...]} video stems.
- annotation JSON: base = per frame {iteration, objects: [{id, tag, 2d_bbox [[x1, y1], [x2, y2]], ...}]};
  collision = per frame {iteration, ids [a, b], collision_bbox}. Video frame k = iteration - annotations_start_offset
  (checked: first collision iteration - offset == accident_frame).
"""
from __future__ import annotations

import csv
import json
import pathlib
from collections import Counter
from dataclasses import dataclass
from typing import Any

from inertis.detect.yolo_track import Detection


@dataclass
class VideoLabel:
    stem: str
    crash_type: str
    video_path: pathlib.Path
    ann_path: pathlib.Path
    accident_time_s: float
    accident_frame: int
    offset: int
    n_frames: int
    fps: float
    split: str             # test / val / train / none
    width: int = 1920      # labels.csv width / height (frame size, used to normalise features)
    height: int = 1080


def load_labels(root: pathlib.Path) -> dict[str, VideoLabel]:
    """Only videos that are present on disk. Split from split.json ('none' if not listed)."""
    split = json.loads((root / "split.json").read_text(encoding="utf-8"))
    which = {s: k for k, v in split.items() for s in v}
    out: dict[str, VideoLabel] = {}
    with (root / "labels.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            vp = root / r["rgb_path"]
            stem = vp.stem
            ap = root / "video_annotations" / f"{stem}.json" / f"{stem}.json"
            if not vp.exists() or not ap.exists():
                continue
            n, dur = int(r["no_frames"]), float(r["duration"])
            out[stem] = VideoLabel(stem, r["type"], vp, ap, float(r["accident_time"]), int(r["accident_frame"]),
                                   int(r["annotations_start_offset"]), n, n / dur, which.get(stem, "none"),
                                   int(r["width"]), int(r["height"]))
    return out


def load_annotation(lab: VideoLabel) -> dict[str, Any]:
    return json.loads(lab.ann_path.read_text(encoding="utf-8"))


def gt_pair(ann: dict[str, Any]) -> tuple[int, int] | None:
    """Most frequent colliding id pair over the collision records (sorted), or None if none."""
    c = Counter(tuple(sorted(int(i) for i in x["ids"])) for x in ann.get("collision", []) if len(x["ids"]) == 2)
    return c.most_common(1)[0][0] if c else None


def gt_records(ann: dict[str, Any], lab: VideoLabel, tag_to_class: dict[int, str], conf: float) -> list[Detection]:
    """Ground-truth boxes and ids as Detection records (oracle mode). t = frame / fps (labels fps)."""
    recs: list[Detection] = []
    for b in ann["base"]:
        f = int(b["iteration"]) - lab.offset
        if f < 0:
            continue
        for o in b["objects"]:
            name = tag_to_class.get(int(o["tag"]))
            if name is None:
                continue
            (x1, y1), (x2, y2) = o["2d_bbox"]
            if x2 <= x1 or y2 <= y1:
                continue
            recs.append(Detection(f, f / lab.fps, int(o["id"]), int(o["tag"]), name, conf,
                                  [float(x1), float(y1), float(x2), float(y2)]))
    return recs


def gt_boxes(ann: dict[str, Any], lab: VideoLabel) -> list[tuple[int, int, list[float]]]:
    """(frame, id, box) for all annotated objects (used to match detector tracks to GT ids)."""
    out = []
    for b in ann["base"]:
        f = int(b["iteration"]) - lab.offset
        for o in b["objects"]:
            (x1, y1), (x2, y2) = o["2d_bbox"]
            if x2 > x1 and y2 > y1:
                out.append((f, int(o["id"]), [float(x1), float(y1), float(x2), float(y2)]))
    return out
