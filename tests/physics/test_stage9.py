"""Stage 9 rigid-body tests and pipeline tests. Rigid-body path only."""
from __future__ import annotations

import copy
import json
import pathlib

import numpy as np
import pytest
from jsonschema import Draft202012Validator

from inertis.config import load_physics_config
from inertis.stage8.contact import INSUFFICIENT, CrashHint, TrackIndex
from inertis.stage8.detect import run_stage8
from inertis.stage8.motion import COLLISION
from inertis.geometry.ground import GroundMap
from inertis.stage9.adapter import NotMetric, inputs_from_stage8, to_handoff
from inertis.stage9.event import AMBIGUOUS_ID, rigid_event
from inertis.stage9.fuse import INCONSISTENT, fuse
from inertis.stage9.inverse import NOT_IDENTIFIABLE, inverse_impact
from inertis.stage9.rigid import impact, slide_speed
from inertis_research.simulation.generator import generate

PHYS = load_physics_config()
ROOT = pathlib.Path(__file__).resolve().parents[2]
VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}


def test_equal_masses_e1_head_on_exchange():
    v1p, v2p = impact(np.array([10.0, 0]), np.array([-4.0, 0]), 1500, 1500, 1.0, np.array([1.0, 0]))
    assert np.allclose(v1p, [-4, 0]) and np.allclose(v2p, [10, 0])


def test_e0_common_normal_velocity():
    n = np.array([1.0, 1.0]) / np.sqrt(2)
    v1p, v2p = impact(np.array([10.0, 2]), np.array([0.0, -3]), 1200, 1800, 0.0, n)
    assert abs(v1p @ n - v2p @ n) < 1e-9


def test_momentum_conserved_and_tangential_unchanged_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v1, v2 = rng.normal(0, 10, 2), rng.normal(0, 10, 2)
        m1, m2, e = rng.uniform(800, 20000), rng.uniform(800, 20000), rng.uniform(0, 1)
        n = rng.normal(size=2)
        n /= np.linalg.norm(n)
        t = np.array([-n[1], n[0]])
        v1p, v2p = impact(v1, v2, m1, m2, e, n)
        assert np.allclose(m1 * v1 + m2 * v2, m1 * v1p + m2 * v2p)
        assert np.isclose(v1 @ t, v1p @ t) and np.isclose(v2 @ t, v2p @ t)


def test_inverse_recovers_forward_inputs():
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.normal(size=2)
        n /= np.linalg.norm(n)
        v1, v2 = rng.normal(0, 10, 2), rng.normal(0, 10, 2)
        if (v1 - v2) @ n <= 0.1:                       # bodies must approach along n
            continue
        m1, m2, e = rng.uniform(800, 3000), rng.uniform(800, 3000), rng.uniform(0.05, 0.9)
        v1p, v2p = impact(v1, v2, m1, m2, e, n)
        a, b, ok = inverse_impact(v1p, v2p, np.array([m1]), np.array([m2]), np.array([e]), n[None])
        assert ok[0] and np.allclose(a[0], v1) and np.allclose(b[0], v2)


def test_slide_speed():
    assert np.isclose(slide_speed(10.0, 0.8, 9.81), np.sqrt(2 * 0.8 * 9.81 * 10))


def _inp(e: float = 0.3, v1=(12.0, 0.0), v2=(-6.0, 0.0), m=(1500.0, 1500.0), sig: float = 0.05) -> dict:
    n = np.array([1.0, 0.0])
    v1, v2 = np.array(v1), np.array(v2)
    v1p, v2p = impact(v1, v2, m[0], m[1], e, n)
    c = (sig ** 2, sig ** 2)
    return {"t_cs": 1.0, "t_ce": 1.0, "e_range": [0.05, 0.5], "classes": ["car", "car"],
            "pre": [{"track_id": 1, "v": v1.tolist(), "cov_v": c, "p": [0.0, 0.0], "cov_p": c},
                    {"track_id": 2, "v": v2.tolist(), "cov_v": c, "p": [4.5, 0.0], "cov_p": c}],
            "post": [{"track_id": 11, "v": v1p.tolist(), "cov_v": c, "p": [0.0, 0.0], "cov_p": c, "rest_point": None},
                     {"track_id": 12, "v": v2p.tolist(), "cov_v": c, "p": [4.5, 0.0], "cov_p": c, "rest_point": None}],
            "mass_range_kg": [[1000.0, 2200.0], [1000.0, 2200.0]]}


def test_rigid_event_covers_truth_exact_inputs():
    r = rigid_event(_inp(), PHYS)
    for v, true in zip(r["vehicles"], (12.0, 6.0)):
        lo, hi = v["pre_impact_speed_range_mps"]
        assert lo <= true <= hi and v["physics_status"] == "ok"
    lo, hi = r["closing_speed_range_mps"]
    assert lo <= 18.0 <= hi


def test_e_range_from_zero_is_not_identifiable():
    inp = _inp()
    inp["e_range"] = [0.0, 0.5]
    r = rigid_event(inp, PHYS)
    assert all(v["physics_status"] == NOT_IDENTIFIABLE for v in r["vehicles"])
    assert all(v["pre_source"] == "measured" for v in r["vehicles"])


def test_fuse_empty_intersection_widens_and_flags():
    rng, src, fl = fuse([1.0, 2.0], [3.0, 4.0])
    assert rng == [1.0, 4.0] and INCONSISTENT in fl


def test_head_on_equal_masses_assignment_ambiguity_reported():
    """Head-on, equal mass ranges: swapping post bodies is also momentum-consistent unless velocities differ
    enough; whatever is kept, an ambiguous identity must be flagged, never picked silently."""
    r = rigid_event(_inp(), PHYS)
    kept = r["kept_assignments"]
    assert kept
    if len(kept) == 2:
        assert AMBIGUOUS_ID in r["flags"]


def _crossing(m1: float, m2: float, ranges: list) -> dict:
    inp = _inp(sig=0.05)
    v1, v2 = np.array([12.0, 0.0]), np.array([0.0, 9.0])
    n = (v1 - v2) / np.linalg.norm(v1 - v2)                 # generator convention: impulse along relative velocity
    v1p, v2p = impact(v1, v2, m1, m2, 0.2, n)
    inp["pre"][0]["v"], inp["pre"][1]["v"] = v1.tolist(), v2.tolist()
    inp["post"][0]["v"], inp["post"][1]["v"] = v1p.tolist(), v2p.tolist()
    inp["pre"][1]["p"] = (n * 4.0).tolist()
    inp["mass_range_kg"] = ranges
    return inp


def test_momentum_check_equal_mass_ranges_cannot_tell_assignments():
    """With overlapping mass ranges that include mP = mQ, the swapped assignment conserves momentum exactly
    (sum of velocities is permutation invariant): both are kept and the ambiguity is flagged."""
    r = rigid_event(_crossing(1500, 1500, [[1000.0, 2200.0], [1000.0, 2200.0]]), PHYS)
    assert len(r["kept_assignments"]) == 2 and AMBIGUOUS_ID in r["flags"]


def test_momentum_rejects_wrong_assignment_car_vs_truck():
    r = rigid_event(_crossing(1500, 8000, [[1000.0, 2200.0], [3500.0, 20000.0]]), PHYS)
    assert r["kept_assignments"] == [{"1": 11, "2": 12}]


def test_rest_overlapping_post_speeds_insufficient():
    inp = _inp()
    inp["post_insufficient"] = True
    r = rigid_event(inp, PHYS)
    assert all(v["post_status"] == INSUFFICIENT and v["post_impact_speed_range_mps"] is None for v in r["vehicles"])
    assert all(v["pre_source"] == "measured" for v in r["vehicles"])


def _no_fault_keys(x) -> bool:
    x = {k: v for k, v in x.items() if k != "disclaimer"}     # the disclaimer itself says "No fault or liability"
    s = json.dumps(x).lower()
    return not any(w in s for w in ("fault", "liab", "blame", "culp", "at_fault"))


def test_synthetic_scene_end_to_end_handoff_validates():
    """Seeded synthetic collision -> Stage 8 (hint) -> Stage 9 -> handoff.json validates (SIMULATED)."""
    s = PHYS["synth"]
    gmap = GroundMap.linear(1.0 / float(s["px_per_m"]))
    for seed in range(40):
        dets, ft, tr = generate("collision", 4242_00000 + seed, PHYS)
        r = run_stage8(dets, PHYS, VEH, None, frame_times=ft, gmap=gmap)
        if r["status"] != COLLISION:
            continue
        ix = TrackIndex.build(dets, VEH, ft)
        cand = next(x for x in r["candidates"] if x["verdict"] == COLLISION and x["pair"] == r["event"]["pair"])
        s9 = rigid_event(inputs_from_stage8(ix, cand, PHYS, gmap), PHYS)
        h = to_handoff(f"synthetic_{seed}", ix, cand, s9, PHYS, gmap, r["event"]["t_range_s"])
        schema = json.loads((ROOT / "schemas" / "handoff.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(h)
        assert _no_fault_keys(h) and _no_fault_keys(s9)
        return
    pytest.fail("no synthetic collision detected in 40 seeds")


def test_decision_j_reported_range_is_measured_physics_is_check():
    r = rigid_event(_inp(), PHYS)
    for v in r["vehicles"]:
        assert v["pre_impact_speed_range_mps"] == v["pre_impact_speed_measured_mps"]
        assert v["physics_check"] == "consistent"
    inp = _inp()
    inp["pre"][0]["v"] = [30.0, 0.0]                    # measured pre speed far from what post + physics allow
    r = rigid_event(inp, PHYS)
    assert INCONSISTENT in r["flags"]
    assert r["vehicles"][0]["pre_impact_speed_range_mps"] == r["vehicles"][0]["pre_impact_speed_measured_mps"]


def test_decision_k_resolved_identity_fixes_assignment():
    inp = _inp()
    inp["identity_resolved"] = {"1": 11, "2": 12}
    r = rigid_event(inp, PHYS)
    assert r["kept_assignments"] == [{"1": 11, "2": 12}] and AMBIGUOUS_ID not in r["flags"]
    assert r["identity"] == "resolved"


def test_scale_range_widens_speed_ranges():
    a = rigid_event(_inp(), PHYS)
    inp = _inp()
    inp["scale_range"] = [0.8, 1.25]
    b = rigid_event(inp, PHYS)
    lo, hi = a["vehicles"][0]["pre_impact_speed_range_mps"]
    assert np.allclose(b["vehicles"][0]["pre_impact_speed_range_mps"], [lo * 0.8, hi * 1.25])


def test_pixel_mode_candidate_is_refused():
    with pytest.raises(NotMetric):
        inputs_from_stage8(None, {"motion": {"units": "px"}}, PHYS, GroundMap.linear(0.05))
