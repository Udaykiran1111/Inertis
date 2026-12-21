"""Replay writer runner.

Usage: python -m inertis.run_replay <clip_id> [...]
Reads results/stage9/<clip>/{handoff,stage9_result}.json, results/stage8/<clip>/stage8_result.json,
results/stage1/<clip>/{trajectory,calibration_auto}.json and the clip video; writes
results/replay/<clip>/{replay.json, ground_texture.png}, validated against schemas/replay.json.
Scene: automatic (1d-auto ground plane + warped median background). A template scene file
(config/clips/<clip>.scene.yaml) is used only as a fallback when the automatic texture cannot be built.
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np

from inertis.config import ROOT, load_pipeline_config
from inertis.geometry.auto_calib import load_ground_map, median_background
from inertis.replay.writer import SceneMissing, auto_scene, build_replay, ground_texture, load_scene, validate_replay


def _load(p: pathlib.Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def write_replay(clip: str, cfg: dict[str, Any], video: pathlib.Path | None = None) -> dict[str, Any]:
    s8 = _load(ROOT / "results" / "stage8" / clip / "stage8_result.json")
    ev = s8.get("event")
    if not ev:
        return {"clip_id": clip, "replay": f"not written: Stage 8 status {s8['status']} (no event)"}
    cand = s8.get("event_candidate") or next(   # v2 ranker stores the event's contact candidate separately
        x for x in s8["candidates"] if x["pair"] == ev["pair"] and x.get("verdict") == ev.get("evidence", s8["status"]))
    h = _load(ROOT / "results" / "stage9" / clip / "handoff.json")
    s9 = _load(ROOT / "results" / "stage9" / clip / "stage9_result.json")
    traj = _load(ROOT / "results" / "stage1" / clip / "trajectory.json")
    gmap, calib_file = load_ground_map(clip, ROOT)
    calib_rel = str(pathlib.Path(calib_file).resolve().relative_to(ROOT)).replace("\\", "/") if gmap else "none"
    out_dir = ROOT / "results" / "replay" / clip
    scene_note = ""
    try:
        bg = median_background(video or ROOT / cfg["paths"]["clips_dir"] / f"{clip}.mp4", int(cfg["calibration_auto"]["background_frames"]))
        pts = np.array([[p["x_m"], p["y_m"]] for v in traj["vehicles"] for p in v["points"]])
        tex = ground_texture(bg, gmap, pts, cfg["replay"], out_dir / "ground_texture.png",
                             f"results/replay/{clip}/ground_texture.png")
        scene = auto_scene(gmap, calib_rel, tex)
    except Exception as e:                                   # fallback: template
        scene_note = f"automatic scene failed ({e}); "
        try:
            scene, _ = load_scene(clip, ROOT, gmap, calib_rel)
        except SceneMissing as e2:
            return {"clip_id": clip, "replay": f"not written: {scene_note}{e2}"}
    rp = build_replay(clip, h, traj, ev, cand, s9, scene, cfg["replay"])
    validate_replay(rp, ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "replay.json").write_text(json.dumps(rp, indent=1), encoding="utf-8")
    return {"clip_id": clip, "replay": f"results/replay/{clip}/replay.json (schema-validated)", "scene_source": scene["source"],
            "scene_note": scene_note or None, "ground_texture": scene.get("ground_texture"),
            "n_vehicles": len(rp["vehicles"]), "n_points": [len(v["points"]) for v in rp["vehicles"]],
            "time_range_s": rp["time_range_s"], "flags": rp["flags"],
            "speeds": {str(v["id"]): {"pre": v["pre_impact_speed_mps"], "post": v["post_impact_speed_mps"]} for v in rp["vehicles"]}}


def main(argv: list[str]) -> int:
    cfg = load_pipeline_config()
    for c in argv:
        r = write_replay(c, cfg)
        (ROOT / "results" / "replay").mkdir(parents=True, exist_ok=True)
        (ROOT / "results" / "replay" / f"{c}_replay_summary.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
