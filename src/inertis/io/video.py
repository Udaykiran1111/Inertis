"""Video I/O: frames, real per-frame timestamps, blur score, clip probe.

Timestamps come from the container (PyAV) when available. If PyAV is missing or fails,
OpenCV's CAP_PROP_POS_MSEC is used. OpenCV may synthesise those from the nominal fps, so
the source is always recorded and a caveat is attached when it is the fallback.
"""
from __future__ import annotations

import pathlib
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator

import cv2
import numpy as np

try:  # PyAV is optional: never hard-fail when it is missing.
    import av  # type: ignore

    HAVE_AV = True
except Exception:  # pragma: no cover - depends on environment
    av = None  # type: ignore
    HAVE_AV = False

CAVEAT_OPENCV_TS = (
    "Timestamps came from OpenCV CAP_PROP_POS_MSEC, which may be synthesised from the "
    "nominal fps. Variable frame rate is not verifiable from this source."
)
CAVEAT_SYNTHETIC_LOOKING = (
    "All frame intervals are identical to 1/fps; the container may be constant frame rate "
    "or the timestamps may be synthesised. Regularity cannot be separated from synthesis."
)


@dataclass
class ClipInfo:
    path: str
    clip_id: str
    width: int
    height: int
    fps_nominal: float
    frame_count_header: int
    frame_count_decoded: int
    duration_s: float
    codec: str
    file_bytes: int
    timestamp_source: str
    timestamp_stats: dict[str, Any]
    blur: dict[str, float]
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def blur_score(frame: np.ndarray) -> float:
    """Variance of the Laplacian (higher = sharper)."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _timestamps_pyav(path: str) -> np.ndarray:
    ts: list[float] = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.pts is None or frame.time is None:
                raise ValueError("frame without pts")
            ts.append(float(frame.time))
    return np.asarray(ts, dtype=float)


def _timestamps_opencv(path: str) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    ts: list[float] = []
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    finally:
        cap.release()
    return np.asarray(ts, dtype=float)


def read_timestamps(path: str | pathlib.Path, prefer_av: bool = True) -> tuple[np.ndarray, str]:
    """Return (timestamps_s, source). Source is 'pyav' or 'opencv'.

    Timestamps are shifted so the first frame is t=0 only if the container starts later;
    the raw container offset is not hidden: it is reported by `timestamp_stats` as t0_raw_s.
    """
    p = str(path)
    if prefer_av and HAVE_AV:
        try:
            return _timestamps_pyav(p), "pyav"
        except Exception:
            pass
    return _timestamps_opencv(p), "opencv"


def timestamp_stats(ts: np.ndarray, fps_nominal: float, max_log: int = 5) -> dict[str, Any]:
    """Summarise frame-interval regularity from real timestamps."""
    n = int(len(ts))
    if n < 2:
        return {"n": n, "insufficient": True}
    dt = np.diff(ts)
    med = float(np.median(dt))
    jitter = float(np.max(np.abs(dt - med)) / med) if med > 0 else float("inf")
    bad = np.flatnonzero(np.abs(dt - med) > 0.25 * med) if med > 0 else np.array([], dtype=int)
    return {
        "n": n,
        "t0_raw_s": float(ts[0]),
        "t_last_s": float(ts[-1]),
        "dt_median_s": med,
        "dt_min_s": float(dt.min()),
        "dt_max_s": float(dt.max()),
        "dt_std_s": float(dt.std()),
        "fps_from_median_dt": float(1.0 / med) if med > 0 else None,
        "fps_nominal": float(fps_nominal),
        "jitter_ratio": jitter,  # max |dt - median| / median
        "n_nonmonotonic": int(np.sum(dt <= 0)),
        "n_duplicate": int(np.sum(dt == 0)),
        "n_irregular_gt_25pct": int(len(bad)),
        "first_irregular": [
            {"index": int(i), "dt_s": float(dt[i])} for i in bad[:max_log]
        ],
        "all_dt_equal_nominal": bool(
            fps_nominal > 0 and np.allclose(dt, 1.0 / fps_nominal, rtol=1e-6, atol=1e-9)
        ),
    }


def iter_frames(
    path: str | pathlib.Path,
    stride: int = 1,
    timestamps: np.ndarray | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, t_s, frame_bgr) for frame indices 0, stride, 2*stride, ...

    t_s is the real timestamp of that frame (from `timestamps` or read_timestamps).
    """
    if stride < 1:
        raise ValueError("stride must be >= 1")
    if timestamps is None:
        timestamps, _ = read_timestamps(path)
    cap = cv2.VideoCapture(str(path))
    try:
        idx = 0
        while True:
            if not cap.grab():
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = float(timestamps[idx]) if idx < len(timestamps) else float("nan")
                yield idx, t, frame
            idx += 1
    finally:
        cap.release()


def _fourcc_to_str(v: float) -> str:
    code = int(v)
    return "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ")


def probe_clip(path: str | pathlib.Path, cfg: dict[str, Any]) -> ClipInfo:
    """Report resolution, fps, frame count, timestamp regularity and blur for a clip."""
    p = pathlib.Path(path)
    vcfg = cfg["video"]
    ts, source = read_timestamps(p)
    cap = cv2.VideoCapture(str(p))
    try:
        if not cap.isOpened():
            raise IOError(f"cannot open {p}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        header_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        codec = _fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
        # Decode all frames once: count them and sample blur evenly.
        decoded = 0
        h = w = 0
        sample_at: set[int] = set()
        scores: list[float] = []
        # frame count is unknown until decoded; sample from the header count, then top up.
        n_guess = header_n if header_n > 0 else len(ts)
        if n_guess > 0:
            k = min(int(vcfg["blur_sample_frames"]), n_guess)
            sample_at = set(np.linspace(0, n_guess - 1, k).astype(int).tolist())
        while cap.grab():
            if decoded in sample_at:
                ok, fr = cap.retrieve()
                if ok:
                    h, w = fr.shape[:2]
                    scores.append(blur_score(fr))
            decoded += 1
        if h == 0:  # no sampled frame retrieved; fall back to header size
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()

    stats = timestamp_stats(ts, fps, int(vcfg["max_probe_dt_log"]))
    caveats: list[str] = []
    if source == "opencv":
        caveats.append(CAVEAT_OPENCV_TS)
    if stats.get("all_dt_equal_nominal"):
        caveats.append(CAVEAT_SYNTHETIC_LOOKING)
    if len(ts) != decoded:
        caveats.append(f"timestamp count {len(ts)} != OpenCV decoded frames {decoded}")
    if header_n != decoded:
        caveats.append(f"header frame count {header_n} != decoded frames {decoded}")
    blur = (
        {
            "n_sampled": len(scores),
            "median": float(np.median(scores)),
            "p10": float(np.percentile(scores, 10)),
            "min": float(np.min(scores)),
        }
        if scores
        else {"n_sampled": 0}
    )
    duration = float(ts[-1] - ts[0]) if len(ts) > 1 else 0.0
    return ClipInfo(
        path=str(p),
        clip_id=p.stem,
        width=int(w),
        height=int(h),
        fps_nominal=fps,
        frame_count_header=header_n,
        frame_count_decoded=int(decoded),
        duration_s=duration,
        codec=codec,
        file_bytes=p.stat().st_size,
        timestamp_source=source,
        timestamp_stats=stats,
        blur=blur,
        caveats=caveats,
    )
