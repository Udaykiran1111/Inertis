"""Unit tests only."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import pytest
from jsonschema import Draft202012Validator, ValidationError

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from test_identity_and_momentum import bounce_one_sided, det, times  # noqa: E402
from test_stage8 import head_on  # noqa: E402
from test_stage9 import _inp  # noqa: E402

from inertis.config import load_physics_config
from inertis.detect.yolo_track import Detection
from inertis.geometry.ground import GroundMap
from inertis.stage8.collision_event import build_collision_event, confidence_of
from inertis.stage8.contact import INSUFFICIENT
from inertis.stage8.detect import ONE_SIDED, run_stage8
from inertis.stage8.motion import COLLISION, POSSIBLE, motion_verdict
from inertis.stage9.event import rigid_event
from inertis.stage9.fuse import INCONSISTENT

PHYS = load_physics_config()
VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
ROOT = pathlib.Path(__file__).resolve().parents[2]
DT = 1.0 / 12.0
W, H = 80.0, 50.0


def test_contact_window_capped_at_max_window_s():
    """Post bodies appear 1.2 s after contact start on top of each other and drift apart at 30 px/s each
    (not at rest): they separate about 2.4 s after t_cs -> window > 2.0 s -> not evaluable."""
    out = []
    for f in range(0, 22):
        t = f * DT
        out += [det(f, 1, 100 + 200 * t, 300), det(f, 2, 900 - 200 * t, 300)]
    xa, xb = 100 + 200 * 22 * DT, 900 - 200 * 22 * DT
    xm = 0.5 * (xa + xb)
    for f in range(22, 36):
        out.append(Detection(frame=f, t=f * DT, track_id=1, cls_id=2, cls_name="car", conf=0.8,
                             box_xyxy=[xa - W / 2, 300 - H / 2, xb + W / 2, 300 + H / 2]))
    for f in range(36, 80):
        tau = (f - 36) * DT
        out += [det(f, 11, xm - 30 * tau, 300), det(f, 12, xm + 30 * tau, 300)]
    r = run_stage8(out, PHYS, VEH, None, frame_times=times(80))
    c = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    assert c["status"] == INSUFFICIENT and "longer than max_window_s" in c["fail_reasons"][0]


def _veh(**kw):
    v = {"significant": True, "persistent": True, "direction_angle_deg": 10.0, "momentum_ok": True,
         "momentum_testable": True, "step_ok": True, "continuous": False}
    v.update(kw)
    return v


def test_step_rule_rejects_a_trend():
    st, reasons = motion_verdict([_veh(step_ok=False), _veh(significant=False)], 90.0)
    assert st != COLLISION and any("trend" in r for r in reasons)


def test_one_sided_untestable_is_possible_collision():
    st, _ = motion_verdict([_veh(momentum_testable=False), _veh(significant=False, momentum_testable=None)], 90.0)
    assert st == POSSIBLE
    st2, _ = motion_verdict([_veh(), _veh()], 90.0)                       # two-sided change
    assert st2 == COLLISION


def test_head_on_is_still_collision_and_two_sided():
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47), gmap=GroundMap.linear(0.05))
    assert r["status"] == COLLISION and ONE_SIDED not in r["event"]["flags"]


def test_one_sided_flag_reaches_event():
    """bounce_one_sided with a very noisy counterpart: make b's post track jittery so H cannot test it."""
    rng = np.random.default_rng(0)
    dets = []
    for d in bounce_one_sided():
        if d.track_id == 12:
            j = rng.normal(0, 25, 2)
            b = d.box_xyxy
            d = Detection(frame=d.frame, t=d.t, track_id=12, cls_id=2, cls_name="car", conf=0.8,
                          box_xyxy=[b[0] + j[0], b[1] + j[1], b[2] + j[0], b[3] + j[1]])
        dets.append(d)
    r = run_stage8(dets, PHYS, VEH, None, frame_times=times(47))
    c = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    v = c["motion"]["vehicles"]
    if c["verdict"] == POSSIBLE:
        assert r["status"] == POSSIBLE and ONE_SIDED in r["event"]["flags"]
    else:                                                               # noise still too small: H rejects
        assert any(x.get("momentum_testable") for x in v)


def test_identity_resolution_sets_the_assignment_for_h(tmp_path):
    from test_identity_and_momentum import _id_swap_video
    dets, ft = _id_swap_video(str(tmp_path / "s.mp4"))
    r = run_stage8(dets, PHYS, VEH, None, frame_times=ft, video_path=str(tmp_path / "s.mp4"))
    c = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    assert c["identity"]["status"] == "resolved"
    assert c["motion"]["assignment_source"] == "identity cues"
    assert c["motion"]["assignment"] == {str(k): v for k, v in c["identity"]["resolved"].items()}


def test_plausibility_net_drops_implausible_speed():
    inp = _inp(v1=(70.0, 0.0), v2=(-6.0, 0.0))
    r = rigid_event(inp, PHYS)
    v = r["vehicles"][0]
    assert v["pre_impact_speed_range_mps"] is None and v["pre_source"] == INCONSISTENT and INCONSISTENT in r["flags"]


def _schema():
    return json.loads((ROOT / "schemas" / "collision_event.json").read_text(encoding="utf-8"))


def test_collision_event_written_in_metric_mode_validates():
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47), gmap=GroundMap.linear(0.05))
    c = next(x for x in r["candidates"] if x["verdict"] == COLLISION)
    ce = build_collision_event("unit", r["event"], c, GroundMap.linear(0.05), PHYS)
    Draft202012Validator(_schema()).validate(ce)
    assert ce["confidence"] in ("high", "medium", "low") and ce["ceiling_test"] is None
    assert ce["confidence"] != "high"                                   # ceiling test untestable -> at most medium


def test_collision_event_rejects_numeric_confidence_missing_reason_and_fault_field():
    ex = json.loads((ROOT / "schemas" / "examples" / "collision_event.example.json").read_text(encoding="utf-8"))
    v = Draft202012Validator(_schema())
    for bad in ({"confidence": 0.8}, {"null_reasons": {}}, {"fault": "x"}):
        e = copy.deepcopy(ex)
        e.update(bad)
        with pytest.raises(ValidationError):
            v.validate(e)


def test_confidence_mapping():
    cc = PHYS["stage9"]["confidence"]
    assert confidence_of({"a": True, "b": True}, cc) == "high"
    assert confidence_of({"a": True, "b": None}, cc) == "medium"
    assert confidence_of({"a": False, "b": None}, cc) == "low"


def test_decision_u_flag_on_after_val_check_and_labelled_when_on():
    # on by default
    assert PHYS["stage8"]["motion"]["h_both_assignments"] is True
    p_off = copy.deepcopy(PHYS)
    p_off["stage8"]["motion"]["h_both_assignments"] = False
    p2 = copy.deepcopy(PHYS)
    r_off = run_stage8(bounce_one_sided(), p_off, VEH, None, frame_times=times(47))
    r_on = run_stage8(bounce_one_sided(), p2, VEH, None, frame_times=times(47))
    c_off = next(x for x in r_off["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    c_on = next(x for x in r_on["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    assert c_off["motion"]["assignment_source"] == "min change"
    # with the flag on, the other assignment is adopted only if it passes; either way the source is labelled
    assert c_on["motion"]["assignment_source"] in ("min change", "other assignment (decision U)")
    if c_on["motion"]["assignment_source"] == "min change":
        assert c_on["verdict"] == c_off["verdict"]
