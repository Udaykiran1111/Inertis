"""Annotated video (boxes, IDs, short trails; h264, real timestamps) and a minimal tracks file."""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict, deque
from dataclasses import asdict
from typing import Any, Sequence

import cv2
import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.io.video import iter_frames, read_timestamps


def _color(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id * 7919 + 13)  # deterministic per id
    c = rng.integers(60, 256, size=3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_frame(
    frame: np.ndarray,
    dets: Sequence[Detection],
    trails: dict[int, Sequence[tuple[float, float]]],
    cfg: dict[str, Any],
) -> np.ndarray:
    """Return a copy of `frame` with boxes, `cls #id conf` labels and trails drawn."""
    a = cfg["annotate"]
    out = frame.copy()
    for tid, pts in trails.items():
        col = _color(tid)
        for i in range(1, len(pts)):
            p0 = (int(pts[i - 1][0]), int(pts[i - 1][1]))
            p1 = (int(pts[i][0]), int(pts[i][1]))
            cv2.line(out, p0, p1, col, 2)
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.box_xyxy)
        col = _color(d.track_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), col, int(a["box_thickness"]))
        label = f"{d.cls_name} #{d.track_id} {d.conf:.2f}"
        cv2.putText(
            out, label, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
            float(a["font_scale"]), col, 1, cv2.LINE_AA,
        )
    return out


def write_annotated(
    clip_path: str | pathlib.Path,
    records: Sequence[Detection],
    out_path: str | pathlib.Path,
    cfg: dict[str, Any],
    fps_nominal: float,
) -> dict[str, Any]:
    """Write annotated.mp4 with the processed frames only (every vid_stride-th).

    h264 via PyAV, each frame's pts is its REAL timestamp
    (variable frame rate), so playback runs at real speed even for irregular clips.
    `fps_nominal` is only used as the container's nominal rate hint.
    """
    import fractions

    import av  # PyAV is a project dependency (requirements.txt)

    stride = int(cfg["detector"]["vid_stride"])
    a = cfg["annotate"]
    by_frame: dict[int, list[Detection]] = defaultdict(list)
    for r in records:
        by_frame[r.frame].append(r)
    ts, _ = read_timestamps(clip_path)
    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=int(a["trail_length"])))
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    container = av.open(str(out_path), "w")
    tb = fractions.Fraction(1, 1000)
    stream = None
    n = 0
    t_first = t_last = float("nan")
    last_pts = -1
    try:
        for idx, t, frame in iter_frames(clip_path, stride, ts):
            dets = by_frame.get(idx, [])
            active = {d.track_id for d in dets}
            for d in dets:
                x1, y1, x2, y2 = d.box_xyxy
                trails[d.track_id].append(((x1 + x2) / 2.0, y2))  # bottom-centre
            for tid in list(trails):
                if tid not in active:  # lost track: let its trail shrink away
                    trails[tid].popleft()
                    if not trails[tid]:
                        del trails[tid]
            img = draw_frame(frame, dets, {k: list(v) for k, v in trails.items()}, cfg)
            h, w = img.shape[:2]
            if stream is None:
                stream = container.add_stream(str(a["codec"]), rate=max(1, int(round(fps_nominal))))
                stream.pix_fmt = "yuv420p"
                stream.width, stream.height = w - (w % 2), h - (h % 2)
                stream.codec_context.time_base = tb
                stream.codec_context.options = {"crf": str(a["crf"])}
                t_first = t
            pts = int(round((t - t_first) * 1000))
            if pts <= last_pts:  # duplicate/non-monotonic timestamp: keep order, 1 ms later
                pts = last_pts + 1
            last_pts = pts
            vf = av.VideoFrame.from_ndarray(img[: stream.height, : stream.width], format="bgr24")
            vf.pts = pts
            vf.time_base = tb
            for pkt in stream.encode(vf):
                container.mux(pkt)
            n += 1
            t_last = t
        if stream is not None:
            for pkt in stream.encode():
                container.mux(pkt)
    finally:
        container.close()
    dur = t_last - t_first if n > 1 else 0.0
    return {
        "path": str(out_path), "frames_written": n, "codec": str(a["codec"]),
        "timing": "real_timestamps", "t_first_s": t_first, "t_last_s": t_last,
        "fps_out_mean": (n - 1) / dur if dur > 0 else None,
    }


def write_tracks_json(
    records: Sequence[Detection], out_path: str | pathlib.Path, clip_id: str
) -> None:
    """Minimal {clip_id, records} file. The pipeline writes the full schema version with
    inertis.detect.tracks.build_tracks_doc; this helper is kept for diagnostics and tests."""
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps({"clip_id": clip_id, "records": [asdict(r) for r in records]}),
        encoding="utf-8",
    )


def read_tracks_json(path: str | pathlib.Path) -> tuple[str, list[Detection]]:
    d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return d["clip_id"], [Detection(**r) for r in d["records"]]
