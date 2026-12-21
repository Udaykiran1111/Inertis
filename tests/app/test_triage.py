"""Triage rules on small synthetic JSON fixtures only."""
import copy

import pytest

from app.case_data import speeds_from_stage9
from app.triage import load_app_config, triage


@pytest.fixture(scope="module")
def cfg():
    return load_app_config()


def _speeds(pre=(5.0, 9.0), post=(1.0, 4.0), closing=(3.0, 8.0)):
    return [{"vehicle": 1, "quantity": "pre", "kind": "measured", "lo": pre[0], "hi": pre[1]},
            {"vehicle": 1, "quantity": "post", "kind": "measured", "lo": post[0], "hi": post[1]},
            {"vehicle": None, "quantity": "closing", "kind": "measured", "lo": closing[0], "hi": closing[1]}]


CLEAN = {"stage0": {"max_gap_s": 0.04, "blur_median": 200.0, "camera_motion_fail": False},
         "v4": {"status": "collision detected", "gate_reasons": [], "calib_flags": []},
         "stage9": {"status": "run", "flags": [], "speeds": _speeds()},
         "v7": {"verdict": "two_vehicle_collision", "reason_codes": []}}


def _with(**kw):
    c = copy.deepcopy(CLEAN)
    for path, v in kw.items():
        a, b = path.split("__")
        c[a][b] = v
    return c


def test_clean_is_tier1(cfg):
    r = triage(CLEAN, cfg)
    assert r["tier"] == 1 and r["badge"] == "NO QUALITY FLAGS" and r["sub_reason"] is None


def test_estimated_mode_allowed_in_tier1(cfg):
    c = _with(stage9__status="estimated")
    c["stage9"]["speeds"] = [dict(s, kind="estimated") for s in c["stage9"]["speeds"]]
    assert triage(c, cfg)["tier"] == 1


@pytest.mark.parametrize("mut,code", [
    ({"stage9__speeds": _speeds(post=(1.0, 60.0))}, "speed_above_review_threshold"),
    ({"stage9__speeds": _speeds(closing=(3.0, 56.0))}, "speed_above_review_threshold"),
    ({"v4__calib_flags": ["scale disagreement"]}, "scale_disagreement"),
    ({"stage9__flags": ["inconsistent: low trust"]}, "inconsistent_low_trust"),
    ({"stage9__flags": ["identity ambiguous across contact"]}, "identity_ambiguous"),
    ({"stage0__blur_median": 30.0}, "blur_below_threshold"),
    ({"v4__status": "possible collision (low confidence)"}, "low_confidence_verdict"),
    ({"stage9__speeds": []}, "no_valid_pre_post_speed_range"),
])
def test_tier2_reasons(cfg, mut, code):
    r = triage(_with(**mut), cfg)
    assert r["tier"] == 2 and r["badge"] == "FLAGGED" and code in r["tier2_reasons"]


def test_hidden_implausible_counts(cfg):
    c = copy.deepcopy(CLEAN)
    c["stage9"]["speeds"].append({"vehicle": 1, "quantity": "physics_pre", "kind": "physics inverse (model)",
                                  "lo": None, "hi": None, "implausible_hidden": True})
    r = triage(c, cfg)
    assert r["tier"] == 2 and r["implausible"][0]["quantity"] == "physics_pre"


def test_threshold_is_from_config(cfg):
    c = _with(stage9__speeds=_speeds(post=(1.0, 60.0)))
    loose = copy.deepcopy(cfg)
    loose["triage"]["speed_plausibility_max_mps"] = 70.0
    assert triage(c, loose)["tier"] == 1


@pytest.mark.parametrize("mut,code,sub", [
    ({"v4__status": "no collision among evaluable pairs"}, "v4_no_collision", "no two-vehicle collision found"),
    ({"stage0__camera_motion_fail": True}, "camera_motion_fail", "camera moving or scene cut"),
    ({"v7__verdict": "inconclusive"}, "v7_audit_inconclusive", None),
    ({"v7__verdict": "single_vehicle_event"}, "v7_audit_single_vehicle_event", None),
])
def test_tier3(cfg, mut, code, sub):
    r = triage(_with(**mut), cfg)
    assert r["tier"] == 3 and r["badge"] == "NOT RECONSTRUCTED" and code in r["tier3_reasons"] and r["sub_reason"]
    if sub:
        assert r["sub_reason"] == sub


def test_fatal_gap_only_without_event(cfg):
    assert triage(_with(stage0__max_gap_s=0.9), cfg)["tier"] == 1
    r = triage(_with(stage0__max_gap_s=0.9, v4__status="no collision among evaluable pairs"), cfg)
    assert "fatal_frame_gap" in r["tier3_reasons"]


def test_tier3_beats_tier2(cfg):
    r = triage(_with(v7__verdict="inconclusive", stage0__blur_median=10.0), cfg)
    assert r["tier"] == 3 and "blur_below_threshold" in r["tier2_reasons"]


def test_deterministic(cfg):
    assert triage(CLEAN, cfg) == triage(copy.deepcopy(CLEAN), cfg)


def test_no_fault_fields(cfg):
    r = triage(CLEAN, cfg)
    assert not any("fault" in k or "liab" in k for k in r)
    assert r["footer"] == "Automatic estimate. Not validated for legal use. Does not assign fault."





def test_stage9_struct_parser():
    s9 = {"status": "estimated", "vehicles": [{"track_id": 4, "pre_speed_mps": [1, 2], "post_speed_mps": [0, 1],
                                                "delta_v_mps": [0.5, 2]}], "closing_speed_mps": [1, 3]}
    s = speeds_from_stage9(s9)
    assert len(s) == 4 and all(x["kind"] == "estimated" for x in s)
