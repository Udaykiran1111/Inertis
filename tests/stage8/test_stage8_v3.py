"""Stage 8 v3 (A1-A5) unit tests on synthetic tracks; the ranker here is a fake one-feature model."""
import copy

import numpy as np
import pytest

from inertis.config import load_physics_config, load_pipeline_config
from inertis.detect.yolo_track import Detection
from inertis.stage8.contact import INSUFFICIENT, TrackIndex, _area_ok
from inertis.stage8.motion import COLLISION
from inertis.stage8.rank import NO_COLLISION_EVALUABLE
from inertis.stage8.v3 import (POSSIBLE_LOW, box_contact_point, effective_phys, frame_params, quality_flags,
                               rank_stage8_v3, usable_side_frames, widen_speeds, widen_time)

FPS = 5.0
RANKER = {"features": ["touched"], "models": {"full": {"mu": [0.0], "sd": [1.0], "beta": [10.0, -2.0]}},
          "threshold": 0.99}        # touched -> sigmoid(8) = 0.99966


def _det(f, tid, box, conf=0.9):
    return Detection(frame=f, t=f / FPS, track_id=tid, cls_id=2, cls_name="car", conf=conf, box_xyxy=list(box))


def scene(parked=True, n=31):
    """Cars 1, 2 approach at 100 px/s, touch at t=1.8 s, bounce apart at 20 px/s (5 fps). Cars 3, 4 parked, touching."""
    d = []
    for f in range(n):
        t = f / FPS
        if t < 1.8 - 1e-9:
            x1, x2 = 100 + 100 * t, 500 - 100 * t
        else:
            x1, x2 = 280 - 20 * (t - 1.8), 320 + 20 * (t - 1.8)
        d += [_det(f, 1, (x1, 200, x1 + 50, 230)), _det(f, 2, (x2, 200, x2 + 50, 230))]
        if parked:
            d += [_det(f, 3, (100, 400, 150, 430)), _det(f, 4, (150, 400, 200, 430))]
    return d


def phys_v3(thr_low=0.9):
    p = copy.deepcopy(load_physics_config())
    p["stage8"]["v3"]["threshold_low"] = thr_low
    return p


# ---------------------------------------------------------------- A2 time-based
def test_frame_params_match_v2_at_20fps_and_scale_down():
    v3 = load_physics_config()["stage8"]["v3"]
    phys = load_physics_config()
    at20 = frame_params(v3, 0.05)
    c, m = phys["stage8"]["contact"], phys["stage8"]["motion"]
    assert at20 == {"k_sep": c["k_sep"], "guard_frames": c["guard_frames"],
                    "impact_margin_frames": c["impact_margin_frames"], "k_persist": m["k_persist"]}
    at4 = frame_params(v3, 0.25)
    assert at4 == {"k_sep": 2, "guard_frames": 0, "impact_margin_frames": 1, "k_persist": 1}


def test_area_check_is_a_rate_per_second():
    c = effective_phys(load_physics_config(), 0.25)["stage8"]["contact"]
    for dt, grow, ok in ((0.05, 1.14, True), (0.05, 1.20, False), (0.25, 1.60, True), (0.25, 1.90, False)):
        dets = [Detection(0, 0.0, 1, 2, "car", 0.9, [0, 0, 10, 10]),
                Detection(1, dt, 1, 2, "car", 0.9, [0, 0, 10, 10 * grow])]
        ix = TrackIndex.build(dets, {"car"})
        assert _area_ok(ix, 1, 1, False, c) is ok, (dt, grow)


def test_v1_v2_area_check_unchanged_without_rate():
    c = load_physics_config()["stage8"]["contact"]
    assert "area_jump_rate_per_s" not in c
    dets = [Detection(0, 0.0, 1, 2, "car", 0.9, [0, 0, 10, 10]), Detection(1, 0.25, 1, 2, "car", 0.9, [0, 0, 10, 16])]
    assert _area_ok(TrackIndex.build(dets, {"car"}), 1, 1, False, c) is False


# ---------------------------------------------------------------- A3 contact point
def test_box_contact_point_overlap_and_gap():
    assert box_contact_point([0, 0, 10, 10], [8, 2, 20, 12]) == [9.0, 6.0]      # overlap midpoint
    assert box_contact_point([0, 0, 10, 10], [14, 0, 20, 10]) == [12.0, 5.0]    # gap midpoint


# ---------------------------------------------------------------- A1 graceful gate
def test_quality_flags_and_widening():
    gate = {"reasons": ["largest frame interval 0.375 s above 0.2 s"], "metrics": {"duplicate_share": 0.2}}
    assert quality_flags(gate) == ["input quality: largest frame interval 0.375 s above 0.2 s"]
    assert quality_flags(None) == []
    ts = [0.0, 0.1, 0.2, 0.575, 0.675]
    ix = TrackIndex.build([Detection(i, t, 1, 2, "car", 0.9, [0, 0, 1, 1]) for i, t in enumerate(ts)], {"car"})
    v3 = load_physics_config()["stage8"]["v3"]
    q = load_pipeline_config()["quality_gate"]
    rng, notes = widen_time([0.2, 0.575], ix, gate, q, v3, 0.1)
    e = 0.5 * 0.375 + 1 * 0.1
    assert rng == pytest.approx([max(0.0, 0.2 - e), 0.575 + e], abs=1e-4) and len(notes) == 2   # clipped at 0
    assert widen_time([0.2, 0.575], ix, None, q, v3, 0.1)[0] == [0.2, 0.575]
    w = widen_speeds({"a_mps": [2.0, 10.0], "nested": [{"b_mps": [0.0, 5.0]}], "n": 3}, 0.1)
    assert w["a_mps"] == pytest.approx([1.8, 11.0]) and w["nested"][0]["b_mps"] == pytest.approx([0.0, 5.5])


def test_usable_side_frames():
    ix = TrackIndex.build(scene(parked=False), {"car"})
    pre, post = usable_side_frames(ix, [1, 2], [1, 2], 1.8, 1.8, 1.0, 0.25)
    assert (pre, post) == (5, 5)


# ---------------------------------------------------------------- A4 two levels, A5 competing events
def test_two_level_verdict_low_fps_and_contact_point():
    r = rank_stage8_v3(scene(parked=False), phys_v3(0.9), {"car"}, (640, 480), RANKER)
    assert r["status"] == COLLISION and r["event"]["pair"] == [1, 2]
    px = r["event"]["contact_point_px"]
    assert 320 <= px[0] <= 330 and px[1] == pytest.approx(215.0)
    assert r["frame_params"]["k_sep"] == 2 and r["median_dt_s"] == pytest.approx(0.2)
    rk = {**RANKER, "threshold": 0.9999}
    r = rank_stage8_v3(scene(parked=False), phys_v3(0.99), {"car"}, (640, 480), rk)
    assert r["status"] == POSSIBLE_LOW and r["event"]["confidence"] == "low"
    r = rank_stage8_v3(scene(parked=False), phys_v3(0.9999), {"car"}, (640, 480), rk)
    assert r["status"] == NO_COLLISION_EVALUABLE


def test_competing_events_prefer_contact_and_motion_change():
    r = rank_stage8_v3(scene(parked=True), phys_v3(0.9), {"car"}, (640, 480), RANKER)
    ev = r["event"]
    assert ev["pair"] == [1, 2]
    assert [e["rank"] for e in ev["top_events"]] == [1, 2] and ev["top_events"][1]["pair"] == [3, 4]
    assert ev["top_events"][0]["motion_change_bl_s"] > ev["top_events"][1]["motion_change_bl_s"]
    assert all(len(e["pixel_xy"]) == 2 for e in ev["top_events"])


def test_reject_only_with_too_few_frames_at_contact():
    d = [x for x in scene(parked=False) if x.t >= 1.6 - 1e-9]       # both cars first seen 0.2 s before the touch
    r = rank_stage8_v3(d, phys_v3(0.9), {"car"}, (640, 480), RANKER)
    assert r["status"] == INSUFFICIENT and r["usable_frames"]["pre"] == 1


def test_legacy_gate_flag_present_and_off():
    assert load_physics_config()["stage8"]["v3"]["legacy_gate"] is False
