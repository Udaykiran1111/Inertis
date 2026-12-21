"""Upload pipeline : Stage 0 pre-flight + single-worker reconstruction jobs.

- preflight(): duration, resolution, effective FPS (median PTS step), max PTS gap, median Laplacian blur, and a
  static-camera / scene-cut check (phase correlation between sampled consecutive frames; grey-histogram correlation
  between every pair of consecutive thumbnails). Clips over preflight.max_duration_s are rejected.
- JobManager: ONE heavy job at a time (16 GB laptop). Each job runs `python -m app.run_job` in a child process, which
  calls the full-clip pipeline (inertis.run_pipeline.run with the overrides
  of config/final_pipeline.yaml), records measured elapsed time per stage, then triage. No trim, no
  manual input, no time hint. gc.collect() after every job.
"""
from __future__ import annotations

import gc
import json
import math
import pathlib
import subprocess
import sys
import threading
import time
import uuid
from typing import Any, Callable

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------------------------- Stage 0 pre-flight
def preflight(video: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    import av
    import cv2

    pc = cfg["preflight"]
    t_start = time.perf_counter()
    ts: list[float] = []
    thumbs: list[np.ndarray] = []
    with av.open(str(video)) as cont:
        st = cont.streams.video[0]
        W, H = st.codec_context.width, st.codec_context.height
        dur_hdr = float(cont.duration / 1e6) if cont.duration else None
        if dur_hdr is not None and dur_hdr > float(pc["max_duration_s"]) + 1.0:
            return {"accepted": False, "reason": f"clip is {dur_hdr:.1f} s long; the limit is {pc['max_duration_s']:.0f} s. "
                    "Upload a shorter clip.", "duration_s": dur_hdr, "width": W, "height": H,
                    "elapsed_s": round(time.perf_counter() - t_start, 2)}
        tw = 160
        th = max(2, int(round(H * tw / max(W, 1))))
        for fr in cont.decode(st):
            if fr.time is None:
                continue
            ts.append(float(fr.time))
            thumbs.append(fr.reformat(width=tw, height=th, format="gray").to_ndarray().astype(np.float32))
    n = len(ts)
    if n < 2:
        return {"accepted": False, "reason": "could not decode at least two frames", "width": W, "height": H,
                "elapsed_s": round(time.perf_counter() - t_start, 2)}
    t = np.asarray(ts) - ts[0]
    dt = np.diff(t)
    duration = float(t[-1] + (np.median(dt) if len(dt) else 0.0))
    fps_eff = float(1.0 / np.median(dt)) if np.median(dt) > 0 else None
    # blur on full-resolution frames at evenly spaced indices
    k = min(int(pc["blur_sample_frames"]), n)
    idx = set(np.linspace(0, n - 1, k).astype(int).tolist())
    blur: list[float] = []
    cap = cv2.VideoCapture(str(video))
    i = 0
    while cap.grab():
        if i in idx:
            ok, fr = cap.retrieve()
            if ok:
                blur.append(float(cv2.Laplacian(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()))
        i += 1
    cap.release()
    # camera motion: phase-correlation shift between sampled consecutive thumbnails, scaled to full resolution
    m = min(int(pc["motion_sample_pairs"]), n - 1)
    pairs = sorted(set(np.linspace(0, n - 2, m).astype(int).tolist()))
    win = cv2.createHanningWindow((thumbs[0].shape[1], thumbs[0].shape[0]), cv2.CV_32F)
    scale = W / thumbs[0].shape[1]
    shifts = []
    for p in pairs:
        (sx, sy), _ = cv2.phaseCorrelate(thumbs[p], thumbs[p + 1], win)
        shifts.append(math.hypot(sx, sy) * scale)
    moving = [s > float(pc["motion_max_median_shift_px"]) for s in shifts]
    # scene cuts: histogram correlation of every consecutive thumbnail pair
    cuts = []
    prev = None
    for j, g in enumerate(thumbs):
        h = cv2.calcHist([g], [0], None, [32], [0, 256])
        cv2.normalize(h, h)
        if prev is not None and cv2.compareHist(prev, h, cv2.HISTCMP_CORREL) < float(pc["scene_cut_hist_corr_min"]):
            cuts.append(round(float(t[j]), 3))
        prev = h
    share = float(np.mean(moving)) if moving else 0.0
    cam_fail = share >= float(pc["camera_motion_fail_share"]) or bool(cuts)
    accepted = duration <= float(pc["max_duration_s"])
    out = {"accepted": accepted,
           "reason": None if accepted else f"clip is {duration:.1f} s long; the limit is {pc['max_duration_s']:.0f} s. "
                                            "Upload a shorter clip.",
           "duration_s": round(duration, 3), "width": W, "height": H, "n_frames": n,
           "fps_effective": None if fps_eff is None else round(fps_eff, 3),
           "max_pts_gap_s": round(float(dt.max()), 4), "blur_median": round(float(np.median(blur)), 1) if blur else None,
           "camera": {"median_shift_px": round(float(np.median(shifts)), 2) if shifts else None,
                      "moving_pair_share": round(share, 2), "scene_cuts_s": cuts[:20], "n_scene_cuts": len(cuts),
                      "verdict": "scene cut detected" if cuts else ("moving camera" if share >= float(pc["camera_motion_fail_share"])
                                                                     else "static camera")},
           "camera_motion_fail": cam_fail}
    out["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    return out


# ----------------------------------------------------------------------------------------------- jobs
class Busy(RuntimeError):
    pass


def default_command(job_dir: pathlib.Path) -> list[str]:
    return [sys.executable, "-m", "app.run_job", str(job_dir)]


class JobManager:
    """Single worker. Job state lives in <upload_dir>/<job_id>/status.json (written by the child process)."""

    def __init__(self, upload_dir: pathlib.Path, command: Callable[[pathlib.Path], list[str]] = default_command):
        self.dir = upload_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.command = command
        self.lock = threading.Lock()
        self.running: str | None = None

    def new_job(self) -> tuple[str, pathlib.Path]:
        jid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        d = self.dir / jid
        d.mkdir(parents=True)
        return jid, d

    def job_dir(self, jid: str) -> pathlib.Path:
        if not jid or any(c not in "0123456789abcdef_" for c in jid):
            raise KeyError(jid)
        d = self.dir / jid
        if not d.is_dir():
            raise KeyError(jid)
        return d

    def status(self, jid: str) -> dict[str, Any]:
        d = self.job_dir(jid)
        p = d / "status.json"
        if p.exists():
            try:
                st = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError:   # being rewritten; report the last known state
                time.sleep(0.05)
                st = json.loads(p.read_text(encoding="utf-8"))
            if st.get("state") == "running" and st.get("started_unix"):   # live measured elapsed time
                st["elapsed_total_s"] = round(time.time() - float(st["started_unix"]), 1)
                if st.get("stage_started_unix"):
                    for s in st.get("stages", []):
                        if s.get("state") == "running":
                            s["elapsed_so_far_s"] = round(time.time() - float(st["stage_started_unix"]), 1)
            return st
        pf = d / "preflight.json"
        return {"job_id": jid, "state": "uploaded", "preflight": json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else None}

    def start(self, jid: str) -> dict[str, Any]:
        d = self.job_dir(jid)
        pf = json.loads((d / "preflight.json").read_text(encoding="utf-8"))
        if not pf.get("accepted"):
            raise ValueError(pf.get("reason") or "pre-flight rejected the clip")
        with self.lock:
            if self.running is not None:
                raise Busy(self.running)
            self.running = jid
        (d / "status.json").write_text(json.dumps({"job_id": jid, "state": "queued", "stages": []}), encoding="utf-8")
        threading.Thread(target=self._work, args=(jid, d), daemon=True).start()
        return {"job_id": jid, "state": "queued"}

    def _work(self, jid: str, d: pathlib.Path) -> None:
        try:
            with (d / "job.log").open("w", encoding="utf-8") as log:
                rc = subprocess.call(self.command(d), cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
            st = self.status(jid)
            if rc != 0 and st.get("state") != "error":
                st.update(state="error", error=f"worker exited with code {rc}; see job.log")
                (d / "status.json").write_text(json.dumps(st, indent=1), encoding="utf-8")
        finally:
            with self.lock:
                self.running = None
            gc.collect()
