"""Processing page (): the job's stages mapped to six plain steps, plus an estimate of the time left.
Time left = sum over unfinished steps of (median seconds per second of video, measured on earlier finished jobs on this
computer) x this video's length, minus the time already spent in the running step. Without history: the config
defaults (ASSUMPTION), and the page says which one was used."""
from __future__ import annotations

import pathlib
import statistics
import time
from typing import Any

from inertis.report.common import read_json, report_cfg


def _safe(p: pathlib.Path) -> dict[str, Any] | None:
    try:
        return read_json(p) if p.is_file() else None
    except Exception:  # noqa: BLE001  file being rewritten
        return None


def step_seconds(status: dict[str, Any], report_st: dict[str, Any] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for st in report_cfg()["progress"]["steps"]:
        tot = sum(float(s.get("elapsed_s") or 0.0) for s in status.get("stages") or [] if s.get("name") in st["pipeline_stages"])
        if st["key"] == "report" and report_st and report_st.get("elapsed_s") is not None:
            tot += float(report_st["elapsed_s"])
        out[st["key"]] = tot
    return out


def history(upload_dir: pathlib.Path, exclude: str | None = None, limit: int = 40) -> dict[str, list[float]]:
    """Seconds per second of video, per step, over earlier finished jobs (newest first)."""
    rates: dict[str, list[float]] = {st["key"]: [] for st in report_cfg()["progress"]["steps"]}
    n = 0
    for d in sorted((p for p in upload_dir.iterdir() if p.is_dir()), reverse=True):
        if d.name == exclude or n >= limit:
            continue
        st, pf = _safe(d / "status.json"), _safe(d / "preflight.json")
        if not st or st.get("state") != "done" or not pf or not pf.get("duration_s"):
            continue
        report_st = _safe(d / "report_status.json")
        secs = step_seconds(st, report_st if report_st and report_st.get("state") == "done" else None)
        dur = float(pf["duration_s"])
        for k, s in secs.items():
            if s > 0 and (k != "report" or (report_st and report_st.get("state") == "done")):
                rates[k].append(s / dur)
        n += 1
    return rates


def merged(job_dir: pathlib.Path, upload_dir: pathlib.Path) -> dict[str, Any]:
    st = _safe(job_dir / "status.json") or {"state": "uploaded", "stages": []}
    if st.get("state") == "running" and st.get("stage_started_unix"):     # live elapsed (as app.runner.status)
        for s in st.get("stages") or []:
            if s.get("state") == "running":
                s["elapsed_so_far_s"] = round(time.time() - float(st["stage_started_unix"]), 1)
    report_st = _safe(job_dir / "report_status.json")
    pf = _safe(job_dir / "preflight.json") or {}
    steps_cfg = report_cfg()["progress"]["steps"]
    job_state = st.get("state")
    stages = {s.get("name"): s for s in st.get("stages") or []}
    cur = st.get("current")
    report_state = (report_st or {}).get("state")
    steps = []
    for i, sc in enumerate(steps_cfg):
        if sc["key"] == "report":
            if job_state == "error":
                state = "error" if cur in sc["pipeline_stages"] else "pending"
            elif report_state in ("done", "skipped"):
                state = "done"
            elif report_state == "error":
                state = "error"
            elif job_state == "done" or cur in sc["pipeline_stages"]:
                state = "running"
            else:
                state = "pending"
        else:
            ss = [stages[n] for n in sc["pipeline_stages"] if n in stages]
            if job_state == "error" and cur in sc["pipeline_stages"]:
                state = "error"
            elif ss and all(s.get("state") == "done" for s in ss) and cur not in sc["pipeline_stages"]:
                state = "done"
            elif cur in sc["pipeline_stages"]:
                state = "running"
            elif job_state == "done":
                state = "done"
            else:
                state = "pending"
        steps.append({"key": sc["key"], "label": sc["label"], "state": state, "n": i + 1})
    done = job_state == "done" and report_state in ("done", "error", "skipped")
    overall = "error" if job_state == "error" else ("done" if done else (job_state or "uploaded"))
    if job_state == "done" and not done:
        overall = "running"
    # time left
    dur = float(pf.get("duration_s") or 0.0)
    hist = history(upload_dir, exclude=job_dir.name)
    used_hist = all(hist[sc["key"]] for sc in steps_cfg)
    rate = {sc["key"]: (statistics.median(hist[sc["key"]]) if used_hist else float(sc["default_s_per_video_s"])) for sc in steps_cfg}
    left = None
    if overall in ("running", "queued") and dur > 0:
        secs = step_seconds(st, report_st)
        left = 0.0
        for s in steps:
            if s["state"] == "pending":
                left += rate[s["key"]] * dur
            elif s["state"] == "running":
                spent = secs.get(s["key"], 0.0)
                if s["key"] != "report":
                    for sv in st.get("stages") or []:
                        if sv.get("state") == "running" and sv.get("name") == cur:
                            spent += float(sv.get("elapsed_so_far_s") or 0.0)
                elif report_st and report_st.get("started_unix"):
                    spent = time.time() - float(report_st["started_unix"])
                left += max(0.0, rate[s["key"]] * dur - spent)
        left = round(left)
    return {"job_id": job_dir.name, "state": overall, "steps": steps, "error": st.get("error"),
            "report_state": report_state, "report_error": (report_st or {}).get("error"),
            "elapsed_total_s": st.get("elapsed_total_s"), "time_left_s": left,
            "time_left_basis": (f"median of {min(len(v) for v in hist.values())}+ earlier jobs on this computer"
                                if used_hist else "default estimate (no earlier finished job on this computer)"),
            "duration_s": dur or None}
