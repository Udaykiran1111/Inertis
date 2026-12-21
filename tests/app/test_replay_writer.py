"""Replay writer tests: synthetic scene end to end -> replay.json validates (unit test, no reported result)."""
from __future__ import annotations

import copy
import pathlib

import numpy as np
import pytest
import yaml
from jsonschema import ValidationError

from inertis.config import load_physics_config, load_pipeline_config
from inertis.detect.tracks import build_tracks_doc
from inertis.geometry.ground import GroundMap
from inertis.replay.writer import SceneMissing, auto_scene, build_replay, ground_texture, load_scene, validate_replay
from inertis.stage8.contact import TrackIndex
from inertis.stage8.detect import run_stage8
from inertis.stage8.motion import COLLISION
from inertis.stage9.adapter import inputs_from_stage8, to_handoff
from inertis.stage9.event import rigid_event
from inertis_research.simulation.generator import generate
from inertis.traj.build import Calibration, build_trajectory

PHYS, CFG = load_physics_config(), load_pipeline_config()
ROOT = pathlib.Path(__file__).resolve().parents[2]
VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}

SCENE = {"template": "straight_n_lane", "ground_texture": None, "parameters": {
    "lane_count": {"value": 2, "unit": "lanes", "source": "unit test value", "kind": "assumption"},
    "lane_width_m": {"value": 3.5, "unit": "m", "source": "unit test value", "kind": "assumption"},
    "road_length_m": {"value": 60.0, "unit": "m", "source": "unit test value", "kind": "assumption"},
    "road_heading_deg": {"value": 0.0, "unit": "deg", "source": "unit test value", "kind": "assumption"},
    "origin_xy_m": {"value": [0.0, 0.0], "unit": "m", "source": "unit test value", "kind": "assumption"}}}


def _chain():
    gmap = GroundMap.linear(1.0 / float(PHYS["synth"]["px_per_m"]))
    for seed in range(60):
        dets, ft, tr = generate("collision", 7_000 + seed, PHYS)
        r = run_stage8(dets, PHYS, VEH, None, frame_times=ft, gmap=gmap)
        if r["status"] != COLLISION:
            continue
        ix = TrackIndex.build(dets, VEH, ft)
        cand = next(x for x in r["candidates"] if x["verdict"] == COLLISION and x["pair"] == r["event"]["pair"])
        s9 = rigid_event(inputs_from_stage8(ix, cand, PHYS, gmap), PHYS)
        h = to_handoff("unit", ix, cand, s9, PHYS, gmap, r["event"]["t_range_s"])
        doc = build_tracks_doc(dets, "unit", CFG, {"frames_processed": len(ft)})
        ts = np.array([ft[k] for k in sorted(ft)])
        traj = build_trajectory("unit", doc, Calibration(gmap.H, {"description": "unit", "value_m": 1.0}), ts, 12.0,
                                {"passed": True, "reasons": []}, CFG)
        return h, traj, r["event"], cand, s9, gmap
    pytest.fail("no synthetic collision in 60 seeds")


def test_replay_auto_scene_with_ground_texture_validates(tmp_path):
    """Decision T: automatic scene, no template; texture = background warped onto the ground plane."""
    h, traj, ev, cand, s9, gmap = _chain()
    pts = np.array([[p["x_m"], p["y_m"]] for v in traj["vehicles"] for p in v["points"]])
    bg = np.full((400, 1400, 3), 120, np.uint8)
    tex = ground_texture(bg, gmap, pts, CFG["replay"], tmp_path / "tex.png", "tex.png")
    assert (tmp_path / "tex.png").exists() and tex["extent_xy_m"][2] > tex["extent_xy_m"][0]
    rp = build_replay("unit", h, traj, ev, cand, s9, auto_scene(gmap, "unit_calibration.json", tex), CFG["replay"])
    validate_replay(rp, ROOT)
    assert "template" not in rp["scene"] and rp["scene"]["source"] == "auto_ground_plane"


def test_replay_template_fallback_validates_and_skips_contact_window(tmp_path):
    h, traj, ev, cand, s9, gmap = _chain()
    (tmp_path / "config" / "clips").mkdir(parents=True)
    (tmp_path / "config" / "clips" / "unit.scene.yaml").write_text(yaml.safe_dump(SCENE), encoding="utf-8")
    scene, rel = load_scene("unit", tmp_path, gmap, "unit_calibration.json")
    rp = build_replay("unit", h, traj, ev, cand, s9, scene, CFG["replay"])
    validate_replay(rp, ROOT)
    t_cs, t_ce = ev["contact_window_s"]
    assert all(not (t_cs <= p["t"] <= t_ce) for v in rp["vehicles"] for p in v["points"])
    assert rp["render_rule"] == "Solid = measured. Translucent = estimated."
    bad = copy.deepcopy(rp)
    bad["fault"] = "x"
    with pytest.raises(ValidationError):
        validate_replay(bad, ROOT)


def test_missing_scene_file_is_refused(tmp_path):
    with pytest.raises(SceneMissing):
        load_scene("clip_without_scene", tmp_path)
