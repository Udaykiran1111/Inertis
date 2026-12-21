"""Stage 8 tests: contact window (decision 8.1 + 11 + round-8 1-4), classes (8.2, decision 3, 9),
motion test, clip verdict, synthetic generator. Hand-built pixel scenes at 12 fps."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from inertis.config import load_physics_config
from inertis.detect.yolo_track import Detection
from inertis.stage8.classes import assess_class
from inertis.stage8.contact import CrashHint, TrackIndex, eligible_bodies, pick_bodies
from inertis.stage8.contact import INSUFFICIENT
from inertis.stage8.detect import NO_COLLISION_EVALUABLE, UNSUPPORTED, aggregate, candidate_verdict, run_stage8
from inertis.stage8.motion import COLLISION, NO_COLLISION, fit_cv
from inertis_research.simulation.generator import CASES_NEG, generate

PHYS = load_physics_config()
VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
DT = 1.0 / 12.0
W, H = 80.0, 50.0


def det(f: int, tid: int, x: float, y: float, cls: str = "car", w: float = W, h: float = H) -> Detection:
    return Detection(frame=f, t=f * DT, track_id=tid, cls_id=2, cls_name=cls, conf=0.8,
                     box_xyxy=[x - w / 2, y - h / 2, x + w / 2, y + h / 2])


def times(n: int) -> dict[int, float]:
    return {f: f * DT for f in range(n)}


def head_on(cls_a: str = "car", post_frames: int = 20, cls_b: str = "car") -> list[Detection]:
    """a from the left (+200 px/s), b from the right (-200 px/s); contact at f22 (b lost, a merged until f26);
    new IDs 11/12 born at f27 moving apart at 80 px/s."""
    out = []
    for f in range(0, 22):
        t = f * DT
        out += [det(f, 1, 100 + 200 * t, 300, cls_a), det(f, 2, 900 - 200 * t, 300, cls_b)]
    xa, xb = 100 + 200 * 22 * DT, 900 - 200 * 22 * DT
    for f in range(22, 27):
        out.append(Detection(frame=f, t=f * DT, track_id=1, cls_id=2, cls_name=cls_a, conf=0.8,
                             box_xyxy=[xa - W / 2, 300 - H / 2, xb + W / 2, 300 + H / 2]))
    for f in range(27, 27 + post_frames):
        tau = (f - 27) * DT
        out += [det(f, 11, xa - 20 - 80 * tau, 300, cls_a), det(f, 12, xb + 20 + 80 * tau, 300, cls_b)]
    return out


def id_swap() -> list[Detection]:
    """b overtakes a in an adjacent (overlapping) lane; both lost f24-27; re-acquired with swapped IDs."""
    out = []
    for f in range(0, 60):
        t = f * DT
        if 24 <= f <= 27:
            continue
        xa, xb = 100 + 100 * t, -200 + 250 * t
        ia, ib = (1, 2) if f < 24 else (2, 1)
        out += [det(f, ia, xa, 300), det(f, ib, xb, 330)]
    return out


# ---------------- contact window ----------------

def test_head_on_is_collision_in_both_modes():
    for hint in (None, CrashHint(1.8, (300, 200, 700, 400))):
        r = run_stage8(head_on(), PHYS, VEH, hint, frame_times=times(47))
        assert r["status"] == COLLISION, r["verdict_counts"]
        assert sorted(r["event"]["pair"]) == [1, 2]
        lo, hi = r["event"]["t_range_s"]
        assert lo <= 22 * DT <= hi


def test_reacquire_needs_dropout_of_025_s():
    c = PHYS["stage8"]["contact"]
    base = [det(f, 1, 400, 300) for f in range(0, 10)]
    one_frame = base + [det(f, 1, 400, 300) for f in range(11, 20)]          # 0.167 s gap
    four_frames = base + [det(f, 1, 400, 300) for f in range(14, 20)]        # 0.417 s gap
    rect = (350, 270, 450, 330)
    ix1 = TrackIndex.build(one_frame, VEH, times(20))
    ix4 = TrackIndex.build(four_frames, VEH, times(20))
    assert eligible_bodies(ix1, 9, rect, 200.0, c) == []
    e = eligible_bodies(ix4, 9, rect, 200.0, c)
    assert [x["how"] for x in e] == ["re-acquired"]


@pytest.mark.parametrize("d3,amb", [(22.0, True), (40.0, False)])
def test_tiebreak_closest_then_ambiguous(d3, amb):
    elig = [{"track_id": 1, "dist_px": 10.0, "t": 1.0}, {"track_id": 2, "dist_px": 20.0, "t": 1.0},
            {"track_id": 3, "dist_px": d3, "t": 0.5}]
    s1, s2, a = pick_bodies(elig, PHYS["stage8"]["contact"]["tiebreak_ambiguous_ratio"])
    assert (s1["track_id"], s2["track_id"], a) == (1, 2, amb)


def test_clean_frames_only_within_t_fit():
    r = run_stage8(head_on(post_frames=40), PHYS, VEH, None, frame_times=times(67))
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    tf = PHYS["stage8"]["contact"]["t_fit_s"]
    for s in cand["pre"] + cand["post"]:
        assert s["n_clean_within_T_fit"] <= int(tf / DT) + 1
        assert s["span_s"] <= tf + 1e-9


def test_short_post_tracks_are_insufficient_not_no_collision():
    r = run_stage8(head_on(post_frames=5), PHYS, VEH, None, frame_times=times(32))
    assert r["status"] == "insufficient input quality"


# ---------------- classes ----------------

def test_small_box_is_flag_not_fail():
    d = [det(f, 1, 100, 100, h=20) for f in range(10)]
    a = assess_class(d, PHYS["stage8"]["classes"], PHYS["mass_range_kg"])
    assert a["stable"] and "small box" in a["flags"]
    assert a["mass_range_kg"] == [1000.0, 2200.0]


def test_unstable_class_mass_hull():
    d = [det(f, 1, 100, 100, cls="car" if f < 6 else "truck") for f in range(10)]
    a = assess_class(d, PHYS["stage8"]["classes"], PHYS["mass_range_kg"])
    assert not a["stable"] and "class uncertain" in a["flags"]
    assert a["mass_range_kg"] == [1000.0, 20000.0]


def test_decision9_two_wheeler_unsupported():
    # both two-wheelers: equal and opposite dv is momentum-consistent only for similar masses
    r = run_stage8(head_on(cls_a="motorcycle", cls_b="motorcycle"), PHYS, VEH, CrashHint(1.8, (300, 200, 700, 400)),
                   frame_times=times(47))
    assert r["status"] == UNSUPPORTED
    assert "event" not in r and r["unsupported_pair"]["pair"] == [1, 2]


# ---------------- motion ----------------

def test_fit_cv_and_ca_recover_velocity():
    t = np.arange(12) * DT
    xy = np.stack([10 + 5 * t, 3 - 2 * t], axis=1)
    f = fit_cv(t, xy, np.full(12, 0.01), 0.0)
    assert np.allclose(f["v"], [5, -2], atol=1e-6)
    xy2 = np.stack([10 * t - 4 * t ** 2, 0 * t], axis=1)                     # decelerating, v(0) = 10
    assert abs(fit_cv(t, xy2, np.full(12, 0.01), 0.0, order=2)["v"][0] - 10) < 1e-6
    assert fit_cv(t, xy2, np.full(12, 0.01), 0.0, order=1)["v"][0] < 9        # CV fit is biased under decel


def test_id_swap_is_no_collision():
    r = run_stage8(id_swap(), PHYS, VEH, None, frame_times=times(60))
    assert r["status"] == NO_COLLISION_EVALUABLE, r["verdict_counts"]
    assert r["verdict_counts"].get(NO_COLLISION, 0) >= 1 and r["verdict_counts"].get(COLLISION, 0) == 0


def test_direction_sign_convention_head_on():
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47))
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    for v in cand["motion"]["vehicles"]:
        assert v["direction_angle_deg"] < 5.0                                    # pushed away from the other


def test_direction_tolerance_rejects_wrong_direction():
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47))
    cand = copy.deepcopy(next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2]))
    for v in cand["motion"]["vehicles"]:
        v["direction_angle_deg"] = 100.0
    assert candidate_verdict(cand, False, 60.0) == NO_COLLISION
    assert candidate_verdict(cand, False, 120.0) == COLLISION


def _rejected() -> dict:
    r = run_stage8(id_swap(), PHYS, VEH, None, frame_times=times(60))
    return next(x for x in r["candidates"] if x["verdict"] == NO_COLLISION)


def test_aggregate_rules_decision_c():
    ins = {"status": INSUFFICIENT}
    rej = _rejected()
    assert aggregate([], False)["status"] == NO_COLLISION_EVALUABLE
    assert aggregate([ins], False)["status"] == INSUFFICIENT
    assert aggregate([ins], True)["status"] == INSUFFICIENT
    # region given: all evaluable pairs rejected -> no collision, even with insufficient pairs around
    a = aggregate([rej, ins, ins], True)
    assert a["status"] == NO_COLLISION and a["n_not_evaluable"] == 2
    # no region: never a claim of absence
    w = aggregate([rej, ins, ins], False)
    assert w["status"] == NO_COLLISION_EVALUABLE
    assert w["status_text"] == "no collision among evaluable pairs, 2 not evaluable"


# ---------------- synthetic generator ----------------

def test_generator_is_deterministic():
    a, _, ta = generate("collision", 7, PHYS)
    b, _, tb = generate("collision", 7, PHYS)
    assert ta == tb and [d.box_xyxy for d in a] == [d.box_xyxy for d in b]


def test_generator_collision_conserves_momentum():
    for seed in range(20):
        _, _, tr = generate("collision", seed, PHYS)
        m1, m2 = tr["masses"]
        pre = m1 * np.array(tr["v_pre"][0]) + m2 * np.array(tr["v_pre"][1])
        post = m1 * np.array(tr["v_post"][0]) + m2 * np.array(tr["v_post"][1])
        assert np.allclose(pre, post)


@pytest.mark.parametrize("case", CASES_NEG)
def test_generator_negative_cases_render(case):
    d, ft, tr = generate(case, 3, PHYS)
    assert d and not tr["is_collision"] and len(ft) > 50


# ---------------- contact rules ----------------

def head_on_continuous(post_frames: int = 20, cls_flip: bool = False) -> list[Detection]:
    """Like head_on but both original IDs continue after the contact: a keeps ID 1 through the
    merged box, b reappears as ID 2 after a 3-frame loss (< 0.25 s, so not 're-acquired')."""
    out = []
    for f in range(0, 22):
        t = f * DT
        ca = ("truck" if f % 2 else "car") if cls_flip else "car"
        out += [det(f, 1, 100 + 200 * t, 300, ca), det(f, 2, 900 - 200 * t, 300)]
    xa, xb = 100 + 200 * 22 * DT, 900 - 200 * 22 * DT
    for f in range(22, 25):
        out.append(Detection(frame=f, t=f * DT, track_id=1, cls_id=2, cls_name="car", conf=0.8,
                             box_xyxy=[xa - W / 2, 300 - H / 2, xb + W / 2, 300 + H / 2]))
    for f in range(25, 25 + post_frames):
        tau = (f - 25) * DT
        out += [det(f, 1, xa - 20 - 80 * tau, 300), det(f, 2, xb + 20 + 80 * tau, 300)]
    return out


def test_decision_a_continuing_originals_are_post_bodies():
    r = run_stage8(head_on_continuous(), PHYS, VEH, None, frame_times=times(45))
    assert r["status"] == COLLISION, r["verdict_counts"]
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    assert sorted(cand["post_bodies"]) == [1, 2]
    assert {e["how"] for e in cand["eligible"] if e["track_id"] in (1, 2)} == {"continuing"}


def test_class_instability_is_flag_not_fail_and_uses_all_clean_frames():
    r = run_stage8(head_on_continuous(cls_flip=True), PHYS, VEH, None, frame_times=times(45))
    assert r["status"] == COLLISION, r["verdict_counts"]
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    pre1 = next(s for s in cand["pre"] if s["track_id"] == 1)
    assert not pre1["stable"] and "class uncertain" in pre1["flags"] and not pre1["fails"]
    # class frames: all clean frames of track 1 outside the window (pre and post), more than the T_fit side
    assert pre1["n_class_frames"] > pre1["n_clean_within_T_fit"]


def head_on_rest(post_frames: int = 24) -> list[Detection]:
    """Head-on, then both bodies stop touching (boxes overlap, IoU > iou_sep) and stay at rest."""
    out = []
    for f in range(0, 22):
        t = f * DT
        out += [det(f, 1, 100 + 200 * t, 300), det(f, 2, 900 - 200 * t, 300)]
    xa, xb = 100 + 200 * 22 * DT, 900 - 200 * 22 * DT
    for f in range(22, 25):
        out.append(Detection(frame=f, t=f * DT, track_id=1, cls_id=2, cls_name="car", conf=0.8,
                             box_xyxy=[xa - W / 2, 300 - H / 2, xb + W / 2, 300 + H / 2]))
    for f in range(25, 25 + post_frames):
        out += [det(f, 1, xa, 300), det(f, 2, xb, 300)]               # IoU 0.09 > iou_sep, centres 0.71 BL apart
    return out


def test_decision_b_rest_overlapping():
    r = run_stage8(head_on_rest(), PHYS, VEH, None, frame_times=times(49))
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2])
    assert cand["rest_overlapping"] and "rest overlapping" in cand["flags"]
    assert all(v == INSUFFICIENT for v in cand["outputs"]["post_velocity"].values())
    assert cand["status"] == "pass" and cand["verdict"] == COLLISION


def test_impact_time_range_has_one_frame_margin():
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47))
    ev = r["event"]
    lo, hi = ev["contact_window_s"]
    assert PHYS["stage8"]["contact"]["impact_margin_frames"] == 1
    assert ev["t_range_s"] == [round(lo - DT, 4), round(hi + DT, 4)]
