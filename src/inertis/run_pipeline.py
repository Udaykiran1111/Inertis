"""Thin product chain. NO human input: no crash hint, no manual
measurement (a manual calibration file, if present, is an optional override and is reported as such).

    Stage 1 (detect + track + 1f gate) -> 1d-auto (MoGe-2 road plane) -> 1e trajectories in metres
    -> Stage 8 whole clip, metric -> Stage 9 rigid-body -> handoff.json

Usage: python -m inertis.run_pipeline [--stage8=v2] path/to/video.mp4 [...]
Outputs: results/stage1/<clip>/ (tracks, gate, calibration_auto.json, trajectory.json),
results/stage8/<clip>/stage8_result.json, results/stage9/<clip>/{stage9_result,handoff}.json,
results/pipeline_<date>.json. Real-clip numbers: no ground truth, no accuracy claim.
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator

from inertis.config import ROOT, load_physics_config, load_pipeline_config
from inertis.detect.tracks import read_tracks_doc, records_from_doc
from inertis.detect.yolo_track import weights_sha256
from inertis.geometry.auto_calib import auto_calibrate, load_ground_map
from inertis.run_stage1 import process_clip
from inertis.stage8.contact import TrackIndex
from inertis.stage8.detect import run_stage8, strip_frames
from inertis.stage8.collision_event import build_collision_event
from inertis.stage8.motion import COLLISION, POSSIBLE
from inertis.stage8.rank import load_ranker, rank_stage8
from inertis.stage8.v3 import EVENT_STATUSES, POSSIBLE_LOW, collision_event_v3, widen_speeds
from inertis.stage9.adapter import inputs_from_stage8, to_handoff
from inertis.stage9.event import rigid_event
from inertis.traj.build import Calibration, build_trajectory
from inertis.io.video import read_timestamps


def _dump(p: pathlib.Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def clean_track_speeds(traj: dict[str, Any]) -> dict[str, Any]:
    """Per-track median speed over points without quality flags (plausibility check, decision E)."""
    meds = []
    for v in traj["vehicles"]:
        sp = [p["speed_mps"] for p in v["points"] if not p["quality_flags"]]
        if len(sp) >= 5:
            meds.append(float(np.median(sp)))
    if not meds:
        return {"n_tracks": 0}
    return {"n_tracks": len(meds), "median_of_track_medians_mps": float(np.median(meds)),
            "p10_p90_mps": [float(np.percentile(meds, 10)), float(np.percentile(meds, 90))]}


def run(clip: str, cfg: dict[str, Any], phys: dict[str, Any], video: pathlib.Path | None = None,
        stage8_version: str | None = None, time_hint_s: float | None = None) -> dict[str, Any]:
    """clip = output id; video defaults to <clips_dir>/<clip>.mp4 (its stem must equal clip); stage8_version
    overrides pipeline.yaml for this run only."""
    t0 = time.perf_counter()
    video = video or ROOT / cfg["paths"]["clips_dir"] / f"{clip}.mp4"
    assert video.stem == clip, (video, clip)
    out: dict[str, Any] = {"clip_id": clip, "human_input": "none (product mode)",
                           "detector": {"weights": cfg["detector"]["weights"],
                                        "weights_sha256": weights_sha256(cfg["detector"]["weights"])}}
    s1 = process_clip(video, cfg)
    s1dir = ROOT / "results" / "stage1" / clip
    gate = s1["quality_gate"]
    out["stage1"] = {"gate": gate["result"], "reasons": gate["reasons"], "n_tracks": s1["tracks_summary"]["n_tracks"]}
    version = stage8_version or cfg.get("stage8_version", "v1")
    graceful = version == "v3" and not bool(phys["stage8"]["v3"]["legacy_gate"])   # A1
    if not gate["passed"] and graceful:
        out["stage1"]["gate_mode"] = "graceful (v3 A1): findings kept as flags, ranges widened"
    elif not gate["passed"]:
        out["status"] = "insufficient input quality"
        return out
    doc = read_tracks_doc(s1dir / "tracks.json")
    recs = records_from_doc(doc)
    vcls = set(cfg["detector"]["vehicle_classes"])
    frag = {f["track_id"] for f in doc["fragments"]}
    vdets = [r for r in recs if r.cls_name in vcls and r.track_id not in frag]
    # 1d-auto (manual override wins only if a manual file exists)
    gmap, src = load_ground_map(clip, ROOT)
    if gmap is None or src.endswith("calibration_auto.json"):
        try:
            gmap, rep = auto_calibrate(video, vdets, cfg["calibration_auto"], ROOT / "data" / "cache" / f"{clip}_moge2.npz")
        except ValueError as e:                          # too few road points is a status, not a crash
            if not str(e).startswith("insufficient input quality"):
                raise
            out["calibration"] = {"status": str(e)}
            out["status"] = "insufficient input quality"
            return out
        _dump(s1dir / "calibration_auto.json", rep)
        src = "results/stage1/%s/calibration_auto.json" % clip
    else:
        rep = {"source": src, "note": "manual override (optional, not product default)"}
    out["calibration"] = {"source": src, "scale_range": list(gmap.scale_range), "flags": gmap.flags,
                          **{k: rep.get(k) for k in ("camera_height_m", "n_road_points", "ransac_inlier_share",
                                                     "plane_scale_range_bootstrap", "size_check")}}
    # 1e metres
    ts, _ = read_timestamps(video)
    calib = Calibration(gmap.H, {"description": f"1d-auto MoGe-2 road plane; camera height (m); scale range "
                                                f"{gmap.scale_range}", "value_m": float(rep.get("camera_height_m") or 1.0)})
    traj = build_trajectory(clip, doc, calib, ts, s1["probe"]["fps_nominal"], gate, cfg)
    _dump(s1dir / "trajectory.json", traj)
    out["trajectory"] = {"n_vehicles": len(traj["vehicles"]), "clean_track_speeds": clean_track_speeds(traj),
                         "speed_note": f"speeds x scale range {list(gmap.scale_range)}"}
    # Stage 8 whole clip, metric
    ft = {int(i): float(t) for i, t in enumerate(ts)}
    use_v2 = version in ("v2", "v3")
    if version == "v3":   # Stage 8 v3 (A1-A5), v2 ranker weights unchanged
        import cv2
        from inertis.stage8.v3 import rank_stage8_v3
        cap = cv2.VideoCapture(str(video))
        wh = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        rk = load_ranker(ROOT / phys["stage8"]["rank"]["model_path"])
        tp = phys["stage8"].get("temporal_prior") or {}
        peaks, sig = None, None
        rcfg = cfg["detector"].get("rescue") or {}
        if (tp.get("enabled") and float(tp.get("weight", 0)) > 0) or rcfg.get("enabled"):   # v5 P1 / v6 A1 (no labels)
            from inertis.stage8.temporal_prior import clip_signal, peaks_for
            sig = clip_signal(clip, video, ts, recs, vcls, tp, rep if isinstance(rep, dict) else None, wh,
                              ROOT / "results" / "v5" / "signals" / "real")
            peaks = peaks_for(sig, tp) if float(tp.get("weight", 0)) > 0 else None
        gate8 = None if gate["passed"] else gate
        if rcfg.get("enabled"):   # v6 A1: rescue detection around the top candidates + strongest anomaly peak
            from inertis.detect.rescue import merge_windows, rescue, window_centres
            from inertis.stage8.temporal_prior import peaks_for as _pk
            r0 = rank_stage8_v3(recs, phys, vcls, wh, rk, "full", frame_times=ft, gmap=gmap, gate=gate8,
                                qcfg=cfg["quality_gate"], peaks=peaks)
            wins = merge_windows(window_centres(r0, _pk(sig, tp), int(rcfg["n_top"])), float(rcfg["half_window_s"]),
                                 float(ts[-1]) if len(ts) else 0.0)
            recs, rst = rescue(clip, video, recs, wins, ts, cfg, ROOT / "results" / "v6" / "rescue")
            out["rescue"] = rst
        r8 = rank_stage8_v3(recs, phys, vcls, wh, rk, "full", frame_times=ft, gmap=gmap,
                            gate=gate8, qcfg=cfg["quality_gate"], peaks=peaks, time_hint_s=time_hint_s)
        if time_hint_s is not None:
            out["time_hint_s"] = {"value": float(time_hint_s), "note": "EVALUATION ONLY (ASSISTED / time-oracle); not a product input"}
    elif use_v2:   # learned pair ranker (sim TRAIN only); default OFF (pipeline.yaml stage8_version)
        import cv2
        cap = cv2.VideoCapture(str(video))
        wh = (cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        rk = load_ranker(ROOT / phys["stage8"]["rank"]["model_path"])
        r8 = rank_stage8(recs, phys, vcls, wh, rk, "full", frame_times=ft, gmap=gmap)
    else:
        r8 = run_stage8(recs, phys, vcls, None, frame_times=ft, gmap=gmap, video_path=str(video))
    out["stage8_version"] = {"v3": "v3 (A1-A5, v2 ranker)", "v2": "v2 ranker"}.get(version, "v1 gates")
    ix = TrackIndex.build(recs, vcls, ft)
    out["stage8"] = {k: r8.get(k) for k in ("status", "status_text", "mode", "units", "n_candidates", "n_evaluable",
                                             "n_not_evaluable", "verdict_counts", "event")}
    cand = None
    if r8["status"] in (COLLISION, POSSIBLE, POSSIBLE_LOW):
        cand = (r8.get("event_candidate") if use_v2 else
                next(x for x in r8["candidates"] if x.get("verdict") == r8["status"] and x["pair"] == r8["event"]["pair"]))
    if version == "v3":   # no stale event files from an earlier run of this clip (v3 only)
        for f in (ROOT / "results" / "stage8" / clip / "collision_event.json", ROOT / "results" / "stage9" / clip / "handoff.json",
                  ROOT / "results" / "stage9" / clip / "stage9_result.json", ROOT / "results" / "replay" / clip / "replay.json"):
            f.unlink(missing_ok=True)
    if version == "v3" and r8["status"] in EVENT_STATUSES:   # A3/A5: every v3 event gets collision_event.json
        ce = collision_event_v3(clip, r8, gmap, phys, ix)
        Draft202012Validator(json.loads((ROOT / "schemas" / "collision_event.json").read_text(encoding="utf-8"))).validate(ce)
        _dump(ROOT / "results" / "stage8" / clip / "collision_event.json", ce)
        out["collision_event"] = ce
    if cand is not None:
        ce = (out["collision_event"] if version == "v3" else build_collision_event(clip, r8["event"], cand, gmap, phys))
        Draft202012Validator(json.loads((ROOT / "schemas" / "collision_event.json").read_text(encoding="utf-8"))).validate(ce)
        _dump(ROOT / "results" / "stage8" / clip / "collision_event.json", ce)
        out["collision_event"] = ce
        inp = inputs_from_stage8(ix, cand, phys, gmap)
        inp["flags"] = list(dict.fromkeys(inp["flags"] + list(r8["event"]["flags"])))   # decision P: keep one-sided flag
        s9 = rigid_event(inp, phys)
        if version == "v3" and r8["event"].get("speed_widen_frac"):     # A1: degraded input widens speed ranges
            s9 = widen_speeds(s9, float(r8["event"]["speed_widen_frac"]))
            s9["flags"] = list(s9.get("flags", [])) + [f"speed ranges widened by {r8['event']['speed_widen_frac']:.0%} (input quality flags)"]
        h = to_handoff(clip, ix, cand, s9, phys, gmap, r8["event"]["t_range_s"])
        Draft202012Validator(json.loads((ROOT / "schemas" / "handoff.json").read_text(encoding="utf-8"))).validate(h)
        _dump(ROOT / "results" / "stage9" / clip / "stage9_result.json", s9)
        _dump(ROOT / "results" / "stage9" / clip / "handoff.json", h)
        out["stage9"] = {"status": "run", "handoff": f"results/stage9/{clip}/handoff.json (schema-validated)",
                         "vehicles": s9["vehicles"], "closing_speed_range_mps": s9["closing_speed_range_mps"],
                         "closing_physics_check": s9["closing_physics_check"],
                         "impact_angle_range_deg": s9["impact_angle_range_deg"], "identity": s9["identity"],
                         "kept_assignments": s9["kept_assignments"], "flags": s9["flags"]}
    elif r8["status"] in (COLLISION, POSSIBLE, POSSIBLE_LOW) and (phys["stage9"].get("estimated") or {}).get("enabled"):
        # v5 P2: contact not measured -> Stage 9 still runs from the tracks around the window (flagged, low confidence)
        from inertis.stage9.estimated import estimate_event
        ev = r8["event"]
        s9 = estimate_event(ix, ev["pair"], float(ev["t_range_s"][0]), float(ev["t_range_s"][1]), gmap, phys,
                            ev.get("post_bodies"))
        if ev.get("speed_widen_frac"):
            s9 = widen_speeds(s9, float(ev["speed_widen_frac"]))
            s9["flags"].append(f"speed ranges widened by {ev['speed_widen_frac']:.0%} (input quality flags)")
        s9["clip_id"] = clip
        s9["note"] = "no handoff.json / replay (schemas/handoff.json needs measured contact; schema unchanged)"
        _dump(ROOT / "results" / "stage9" / clip / "stage9_result.json", s9)
        out["stage9"] = {"status": "estimated", "confidence": "low", "vehicles": s9["vehicles"],
                         "closing_speed_mps": s9["closing_speed_mps"], "momentum_check": s9["momentum_check"],
                         "flags": s9["flags"], "result": f"results/stage9/{clip}/stage9_result.json"}
    elif r8["status"] in (COLLISION, POSSIBLE, POSSIBLE_LOW):   # v2/v3: pair found but its contact window is not testable
        out["stage9"] = {"status": "not run", "reason": "insufficient input quality: contact window of the ranked pair "
                                                        "not testable (no kinematic outputs)"}
    else:
        out["stage9"] = {"status": "not run", "reason": f"Stage 8: {r8['status']} (no kinematic outputs)"}
    for side in ("pre", "post"):
        for x in (r8.get("event_candidate") or {}).get(side, []):
            x.pop("frames", None)
    _dump(ROOT / "results" / "stage8" / clip / "stage8_result.json",
          {**strip_frames(r8), "clip_id": clip, "detector": out["detector"], "calibration": out["calibration"]})
    if cand is not None:
        from inertis.run_replay import write_replay       # decision T: automatic scene, template fallback
        out["replay"] = write_replay(clip, cfg, video)
    if "collision_event" not in out:
        out["collision_event_json"] = f"not written: Stage 8 status {r8['status']}"
    out["status"] = r8["status"]
    out["wall_s"] = time.perf_counter() - t0
    return out


def main(argv: list[str]) -> int:
    cfg, phys = load_pipeline_config(), load_physics_config()
    res = {"stage": "thin chain (Batch 5)", "date": dt.date.today().isoformat(),
           "note": "Real clips, no ground truth: counts, ranges and flags only, no accuracy claim.",
           "clips": {}}
    ver = None
    if argv[:1] and argv[0].startswith("--stage8="):
        ver, argv = argv[0].split("=", 1)[1], argv[1:]
    for a in argv:   # clip id under clips_dir, or a path to a video file
        v = pathlib.Path(a) if a.lower().endswith(".mp4") else None
        c = v.stem if v else a
        r = run(c, cfg, phys, video=(v if v is None or v.is_absolute() else ROOT / v), stage8_version=ver)
        res["clips"][c] = r
        print(f"[{c}] {r['status']}  calib={r.get('calibration', {}).get('scale_range')}  "
              f"flags={r.get('calibration', {}).get('flags')}")
    p = ROOT / "results" / f"pipeline_{res['date']}.json"
    _dump(p, res)
    print(f"results: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
