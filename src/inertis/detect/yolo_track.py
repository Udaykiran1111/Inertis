"""Pretrained YOLO + Ultralytics ByteTrack. Inference only, CPU only, no training.

Frame mapping: with `vid_stride=s`, the k-th streamed result is source frame `k * s`.
That index is set explicitly here and checked by a test on a synthetic clip.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Iterator

import numpy as np

from inertis.config import ROOT
from inertis.io.video import read_timestamps


@dataclass
class Detection:
    frame: int          # source frame index (k * vid_stride)
    t: float            # real timestamp of that source frame, seconds
    track_id: int
    cls_id: int
    cls_name: str
    conf: float
    box_xyxy: list[float]  # pixels


def _resolve_weights(cfg: dict[str, Any]) -> str:
    d = cfg["detector"]
    for name in (d["weights"], d.get("fallback_weights")):
        if name and (ROOT / name).exists():
            return str(ROOT / name)
    return d["weights"]  # let Ultralytics try to download it


def _device() -> str:
    """CUDA GPU if available, else CPU."""
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def weights_sha256(name: str) -> str | None:
    """SHA-256 of a weights file under the repo root."""
    p = ROOT / name
    if not p.exists():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_hash(cfg: dict[str, Any]) -> str:
    d = cfg["detector"]
    keys = ["weights", "imgsz", "vid_stride", "conf", "classes", "tracker"]
    blob = json.dumps({k: d[k] for k in keys}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def cache_path(clip_path: pathlib.Path, cfg: dict[str, Any]) -> pathlib.Path:
    st = clip_path.stat()
    sig = hashlib.sha1(f"{clip_path.name}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:8]
    cdir = ROOT / cfg["paths"]["cache_dir"]
    return cdir / f"{clip_path.stem}_{sig}_{config_hash(cfg)}.json"


def resolve_classes(model_names: dict[int, str] | None, cfg: dict[str, Any]) -> tuple[list[int], dict[int, str]]:
    """Class ids to keep and id -> pipeline class name, mapped by NAME.

    detector.class_map_by_name maps a model class name to the pipeline name (e.g. van -> car: physics.yaml has no van
    mass range, so van uses the car range). Model classes whose name is not in the map are not detected. Without model
    names (test stand-ins) or without the map, the fixed config ids detector.classes / class_names are used.
    For the old COCO-id weights this gives exactly the old ids [0, 1, 2, 3, 5, 7] and names.
    """
    d = cfg["detector"]
    cmap = d.get("class_map_by_name")
    if not model_names or not cmap:
        return list(d["classes"]), {int(k): v for k, v in d["class_names"].items()}
    names = {int(k): cmap[str(v)] for k, v in dict(model_names).items() if str(v) in cmap}
    if not names:
        raise ValueError(f"no model class name is in detector.class_map_by_name: {dict(model_names)}")
    return sorted(names), names


def results_to_records(
    result: Any, frame: int, t: float, class_names: dict[int, str]
) -> list[Detection]:
    """Convert one Ultralytics Results object to Detection records.

    Boxes without a track id (tracker has not confirmed them) are dropped.
    """
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return []
    ids = np.asarray(boxes.id).astype(int).reshape(-1)
    cls = np.asarray(boxes.cls).astype(int).reshape(-1)
    conf = np.asarray(boxes.conf).astype(float).reshape(-1)
    xyxy = np.asarray(boxes.xyxy).astype(float).reshape(-1, 4)
    out: list[Detection] = []
    for i in range(len(ids)):
        cid = int(cls[i])
        out.append(
            Detection(
                frame=frame,
                t=float(t),
                track_id=int(ids[i]),
                cls_id=cid,
                cls_name=class_names.get(cid, "other"),
                conf=float(conf[i]),
                box_xyxy=[float(v) for v in xyxy[i]],
            )
        )
    return out


def load_model(cfg: dict[str, Any]) -> Any:
    from ultralytics import YOLO

    return YOLO(_resolve_weights(cfg))


def stream_tracking(
    clip_path: pathlib.Path, cfg: dict[str, Any], timestamps: np.ndarray, model: Any = None,
    classes: list[int] | None = None,
) -> Iterator[tuple[int, Any]]:
    """Yield (source_frame_index, Results) using model.track(stream=True)."""
    d = cfg["detector"]
    if model is None:
        model = load_model(cfg)
    if classes is None:
        classes = resolve_classes(getattr(model, "names", None), cfg)[0]
    stride = int(d["vid_stride"])
    tracker = str(ROOT / d["tracker"]) if (ROOT / d["tracker"]).is_file() else d["tracker"]   # repo file or built-in name
    gen = model.track(
        source=str(clip_path),
        stream=True,
        persist=True,
        tracker=tracker,
        imgsz=int(d["imgsz"]),
        vid_stride=stride,
        conf=float(d["conf"]),
        classes=list(classes),
        device=_device(),
        verbose=False,
    )
    for k, res in enumerate(gen):
        yield k * stride, res  # explicit mapping: k-th result = frame k * stride


def run_tracking(
    clip_path: str | pathlib.Path, cfg: dict[str, Any], model: Any = None
) -> tuple[list[Detection], dict[str, Any]]:
    """Run detection + tracking. Returns (records, stats). No cache involved."""
    p = pathlib.Path(clip_path)
    ts, ts_source = read_timestamps(p)
    if model is None:
        model = load_model(cfg)
    classes, class_names = resolve_classes(getattr(model, "names", None), cfg)
    records: list[Detection] = []
    n_frames = 0
    t0 = time.perf_counter()
    for frame_idx, res in stream_tracking(p, cfg, ts, model, classes):
        n_frames += 1
        t = float(ts[frame_idx]) if frame_idx < len(ts) else float("nan")
        records.extend(results_to_records(res, frame_idx, t, class_names))
    elapsed = time.perf_counter() - t0
    stats = {
        "frames_processed": n_frames,
        "vid_stride": int(cfg["detector"]["vid_stride"]),
        "timestamp_source": ts_source,
        "track_seconds": elapsed,
        "from_cache": False,
    }
    stats.update(summarise(records))
    return records, stats


def summarise(records: Iterable[Detection]) -> dict[str, Any]:
    """Track counts and mean confidence per class. Counts only; no accuracy claim."""
    by_cls: dict[str, dict[str, Any]] = {}
    tracks: dict[str, set[int]] = {}
    for r in records:
        c = by_cls.setdefault(r.cls_name, {"n_detections": 0, "conf_sum": 0.0})
        c["n_detections"] += 1
        c["conf_sum"] += r.conf
        tracks.setdefault(r.cls_name, set()).add(r.track_id)
    out = {}
    for name, c in by_cls.items():
        out[name] = {
            "n_tracks": len(tracks[name]),
            "n_detections": c["n_detections"],
            "mean_conf": c["conf_sum"] / c["n_detections"],
        }
    return {"per_class": out, "n_tracks_total": len({(r.track_id) for r in records})}


def load_or_run_cached(
    clip_path: str | pathlib.Path, cfg: dict[str, Any], model: Any = None
) -> tuple[list[Detection], dict[str, Any]]:
    """Return cached records when the clip and detector config are unchanged."""
    p = pathlib.Path(clip_path)
    cp = cache_path(p, cfg)
    if cp.exists():
        data = json.loads(cp.read_text(encoding="utf-8"))
        records = [Detection(**r) for r in data["records"]]
        stats = dict(data["stats"])
        stats["from_cache"] = True
        stats["cache_file"] = str(cp)
        return records, stats
    records, stats = run_tracking(p, cfg, model)
    cp.parent.mkdir(parents=True, exist_ok=True)
    cp.write_text(
        json.dumps({"records": [asdict(r) for r in records], "stats": stats}),
        encoding="utf-8",
    )
    stats["cache_file"] = str(cp)
    return records, stats
