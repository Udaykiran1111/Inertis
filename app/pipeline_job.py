"""Child process for one upload job . Usage: python -m app.pipeline_job <job_dir>

Runs the full-clip pipeline: inertis.run_pipeline.run with
config/pipeline.yaml + config/physics.yaml merged with the overrides of config/final_pipeline.yaml
(Stage 8 v3 = v4 fallback, rescue off, merge/vanish off, temporal prior 0, Stage 9 estimated mode on). No time hint,
no trim, no manual input. Pipeline code is not modified: per-stage elapsed time is measured by wrapping the module
functions it calls. Writes status.json (progress) and result.json (case + triage + continuity) into the job dir.
The v7 audit is NOT run for uploads (it needs a second, rescue-enabled detector pass).
"""
from __future__ import annotations

import gc
import hashlib
import json
import pathlib
import shutil
import sys
import time
import traceback
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

STAGES = ["Stage 0: Audit", "Stage 1-3: Detector + ByteTrack", "Stage 4-7: MoGe-2 calibration + trajectories",
          "Stage 8: Collision", "Stage 9: Physics + 3D replay", "Triage", "Done"]


class Progress:
    def __init__(self, d: pathlib.Path, jid: str, pre_s: float | None):
        self.d, self.jid = d, jid
        self.stages: list[dict[str, Any]] = [{"name": STAGES[0], "elapsed_s": pre_s, "state": "done"}]
        self.cur: dict[str, Any] | None = None
        self.t0 = time.perf_counter()
        self.started_unix = time.time()
        self.state = "running"
        self.extra: dict[str, Any] = {}
        self.write()

    def enter(self, name: str) -> None:
        if self.cur and self.cur["name"] == name:
            return
        self.close()
        self.cur = {"name": name, "state": "running", "_t": time.perf_counter(), "elapsed_s": None}
        self.stages.append(self.cur)
        self.write()

    def close(self) -> None:
        if self.cur:
            self.cur["elapsed_s"] = round(time.perf_counter() - self.cur.pop("_t"), 2)
            self.cur["state"] = "done"
            self.cur = None

    def write(self) -> None:
        st = [{k: v for k, v in s.items() if not k.startswith("_")} for s in self.stages]
        doc = {"job_id": self.jid, "state": self.state, "stages": st, "current": self.cur["name"] if self.cur else None,
               "elapsed_total_s": round(time.perf_counter() - self.t0, 2), "started_unix": self.started_unix,
               "stage_started_unix": (time.time() - (time.perf_counter() - self.cur["_t"])) if self.cur else None, **self.extra}
        tmp = self.d / "status.json.tmp"
        tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        tmp.replace(self.d / "status.json")


def final_configs() -> tuple[dict[str, Any], dict[str, Any], str, str]:
    from inertis.config import deep_merge, load_physics_config, load_pipeline_config
    ecfg = yaml.safe_load((ROOT / "config" / "final_pipeline.yaml").read_text(encoding="utf-8"))
    cfg, phys = load_pipeline_config(), load_physics_config()
    if ecfg.get("pipeline_overrides"):
        cfg = deep_merge(cfg, ecfg["pipeline_overrides"])
    if ecfg.get("physics_overrides"):
        phys = deep_merge(phys, ecfg["physics_overrides"])
    src = "config/final_pipeline.yaml"
    b = upload_backend()
    if b:                                            # uploads only; the benchmark config files are untouched
        cfg["detector"]["weights"] = b["weights"]
        src += f" + upload detector runtime {b['backend']} ({b['weights']}; gate {b['gate_file']})"
    return cfg, phys, ecfg["stage8_version"], src


def upload_replay_extended(clip: str, d: pathlib.Path, art: dict[str, Any]) -> str:
    """(display only): replay-0.2 into the job folder (also for Stage 9 ESTIMATED mode). The replay-0.1
    copy is kept as replay_v01.json; on any failure the 0.1 replay (if any) stays the one shown."""
    try:
        from inertis.config import load_pipeline_config
        from inertis.replay import extended as r8
        if (d / "replay.json").exists():
            shutil.copy2(d / "replay.json", d / "replay_v01.json")
        info = r8.build_extended(clip, ROOT, next(d.glob("upload_*.mp4")), d, ROOT, load_pipeline_config(),
                           rel_base=d.relative_to(ROOT).as_posix())
        art["replay"] = (d / "replay.json").relative_to(ROOT).as_posix()
        return f"replay-0.2 ({info['mode']}; {info['n_context']} context vehicles)"
    except Exception as e:  # noqa: BLE001  display extra: never fails the job
        if (d / "replay_v01.json").exists():
            shutil.copy2(d / "replay_v01.json", d / "replay.json")
        return f"not built: {type(e).__name__}: {str(e)[:200]}"


def upload_backend() -> dict[str, Any] | None:
    """The SAME detector weights in a faster runtime, for uploads only, and only when the comparison
    gate (recall >= 0.99 vs PyTorch and identical Stage 8 verdicts on development clips) chose exactly this backend."""
    app_cfg = yaml.safe_load((ROOT / "config" / "app.yaml").read_text(encoding="utf-8"))
    u = app_cfg.get("upload_detector") or {}
    name = u.get("backend", "pytorch")
    if name == "pytorch":
        return None
    gate_p = ROOT / u["gate_file"]
    gate = json.loads(gate_p.read_text(encoding="utf-8")) if gate_p.is_file() else {}
    ok = gate.get("chosen_for_uploads") == name and (gate.get("pooled", {}).get(name) or {}).get("gate_pass") is True
    w = u.get("weights", {}).get(name)
    if not ok or not w or not (ROOT / w).exists():
        raise RuntimeError(f"upload detector backend {name!r} not approved by {u['gate_file']} or weights missing: refused")
    if (ROOT / w).is_dir():                          # OpenVINO export = directory: hash its files (run_pipeline records it)
        import inertis.detect.yolo_track as yt
        import inertis.run_pipeline as rp
        import inertis.run_stage1 as s1
        real = yt.weights_sha256

        def dir_sha(name_: str) -> str | None:
            p = ROOT / name_
            if not p.is_dir():
                return real(name_)
            h = hashlib.sha256()
            for f in sorted(q for q in p.rglob("*") if q.is_file()):
                h.update(f.relative_to(p).as_posix().encode())
                h.update(f.read_bytes())
            return h.hexdigest()
        rp.weights_sha256 = s1.weights_sha256 = dir_sha
    return {"backend": name, "weights": w, "gate_file": u["gate_file"]}


def wrap_timing(prog: Progress) -> None:
    import inertis.run_pipeline as rp
    import inertis.run_replay as rr
    import inertis.stage8.v3 as s8v3
    import inertis.stage9.estimated as s9e

    def w(mod, name, stage):
        f = getattr(mod, name)

        def g(*a, **k):
            prog.enter(stage)
            return f(*a, **k)
        setattr(mod, name, g)
    w(rp, "process_clip", STAGES[1])
    w(rp, "auto_calibrate", STAGES[2])
    w(rp, "build_trajectory", STAGES[2])
    w(s8v3, "rank_stage8_v3", STAGES[3])
    w(rp, "rank_stage8", STAGES[3])
    w(rp, "run_stage8", STAGES[3])
    w(rp, "rigid_event", STAGES[4])
    w(s9e, "estimate_event", STAGES[4])
    w(rr, "write_replay", STAGES[4])


def build_upload_case(clip: str, out: dict[str, Any], pre: dict[str, Any], d: pathlib.Path) -> dict[str, Any]:
    from app.case_data import physics_lines, speeds_from_stage9, stage0_from_files
    s0 = stage0_from_files(ROOT / "results/stage1" / clip)
    s0.update(camera_motion_fail=pre.get("camera_motion_fail"), camera=pre.get("camera"),
              camera_motion_note="measured by the pre-flight check", max_gap_s=pre.get("max_pts_gap_s", s0.get("max_gap_s")),
              blur_median=s0.get("blur_median") if s0.get("blur_median") is not None else pre.get("blur_median"))
    ev = (out.get("stage8") or {}).get("event") or {}
    s9p = ROOT / "results/stage9" / clip / "stage9_result.json"
    s9 = json.loads(s9p.read_text(encoding="utf-8")) if s9p.exists() else None
    art: dict[str, Any] = {"replay": None, "detections_mp4": None, "tracks": f"results/stage1/{clip}/tracks.json"}
    for src, name, key in ((ROOT / "results/replay" / clip / "replay.json", "replay.json", "replay"),
                           (ROOT / "results/replay" / clip / "ground_texture.png", "ground_texture.png", None),
                           (ROOT / "results/stage1" / clip / "annotated.mp4", "detections.mp4", "detections_mp4")):
        if src.exists():
            shutil.copy2(src, d / name)
            if key:
                art[key] = str((d / name).relative_to(ROOT)).replace("\\", "/")
    art["replay_extended"] = upload_replay_extended(clip, d, art)
    return {"clip": clip, "source": "upload", "provenance": "Fully automatic (uploaded clip; final pipeline)",
            "stage0": s0,
            "v4": {"status": out.get("status"), "pair": ev.get("pair"), "t_range_s": ev.get("t_range_s"),
                   "gate": (out.get("stage1") or {}).get("gate"), "gate_reasons": (out.get("stage1") or {}).get("reasons") or [],
                   "calib_flags": (out.get("calibration") or {}).get("flags") or [], "frame_wh": [pre.get("width"), pre.get("height")]},
            "stage9": ({"status": "estimated" if s9.get("status") == "estimated" else "run", "flags": s9.get("flags", []),
                        "speeds": speeds_from_stage9(s9), "source": f"results/stage9/{clip}/stage9_result.json",
                        "structured": True, "e_range": s9.get("e_range"), "mu_range": s9.get("mu_range"),
                        "masses": {str(v.get("track_id")): v.get("mass_range_kg") for v in s9.get("vehicles", [])},
                        "lines": physics_lines(s9)} if s9 else {"status": (out.get("stage9") or {}).get("status"),
                                                               "speeds": [], "flags": [], "lines": []}),
            "v7": {"verdict": None, "reason_codes": [], "status": "not run for uploads"},
            "gt": None, "artifacts": art, "stage9_verified_identical": None}


def main(job_dir: str) -> int:
    d = pathlib.Path(job_dir).resolve()
    jid = d.name
    pre = json.loads((d / "preflight.json").read_text(encoding="utf-8"))
    video = next(d.glob("upload_*.mp4"))
    clip = video.stem
    prog = Progress(d, jid, pre.get("elapsed_s"))
    try:
        cfg, phys, ver, src = final_configs()
        prog.extra = {"config": src, "stage8_version": ver, "clip_id": clip}
        wrap_timing(prog)
        from inertis.run_pipeline import run
        prog.enter(STAGES[1])
        out = run(clip, cfg, phys, video=video, stage8_version=ver)
        prog.enter(STAGES[5])
        from app.continuity import timeline_for_case
        from app.triage import load_app_config, triage
        acfg = load_app_config()
        case = build_upload_case(clip, out, pre, d)
        tri = triage(case, acfg)
        cont = timeline_for_case(case, acfg)
        prog.close()
        result = {"id": jid, "case": case, "triage": tri, "continuity": cont,
                  "pipeline_wall_s": out.get("wall_s"), "stages": prog.stages}
        (d / "result.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
        prog.state = "done"
        prog.stages.append({"name": STAGES[6], "elapsed_s": 0.0, "state": "done"})
        prog.extra["status"] = out.get("status")
        prog.extra["tier"] = tri["tier"]
        prog.write()
        return 0
    except Exception as e:
        prog.close()
        prog.state = "error"
        prog.extra["error"] = f"{type(e).__name__}: {e}"
        prog.extra["traceback"] = traceback.format_exc()[-3000:]
        prog.write()
        return 1
    finally:
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
