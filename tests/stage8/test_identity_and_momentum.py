"""H momentum consistency, K identity cues,
metric Stage 8 through a GroundMap. Unit tests only (decision F: no reported synthetic results)."""
from __future__ import annotations

import cv2
import numpy as np

from inertis.config import load_physics_config
from inertis.detect.yolo_track import Detection
from inertis.geometry.ground import GroundMap
from inertis.stage8.contact import TrackIndex
from inertis.stage8.detect import run_stage8
from inertis.stage8.identity import AMBIGUOUS_ID, identity_cues
from inertis.stage8.motion import COLLISION, NO_COLLISION, momentum_consistency

PHYS = load_physics_config()
VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
DT = 1.0 / 12.0
W, H = 80.0, 50.0


def det(f: int, tid: int, x: float, y: float) -> Detection:
    return Detection(frame=f, t=f * DT, track_id=tid, cls_id=2, cls_name="car", conf=0.8,
                     box_xyxy=[x - W / 2, y - H / 2, x + W / 2, y + H / 2])


def times(n: int) -> dict[int, float]:
    return {f: f * DT for f in range(n)}


def bounce_one_sided() -> list[Detection]:
    """a bounces back off b, but b keeps its pre-contact velocity: a one-sided change (like a hard brake or a
    single-vehicle impact next to another car). Momentum says b must change too."""
    out = []
    t22 = 22 * DT
    xa = 100 + 200 * t22
    xb = xa + 70.0                                     # b crosses downwards just ahead of a

    def yb(t: float) -> float:
        return 300 + 200 * (t - t22)
    for f in range(0, 22):
        t = f * DT
        out += [det(f, 1, 100 + 200 * t, 300), det(f, 2, xb, yb(t))]
    for f in range(22, 27):
        out.append(Detection(frame=f, t=f * DT, track_id=1, cls_id=2, cls_name="car", conf=0.8,
                             box_xyxy=[xa - W / 2, 300 - H / 2, xb + W / 2, yb(f * DT) + H / 2]))
    for f in range(27, 47):
        tau = (f - 27) * DT
        out += [det(f, 11, xa - 20 - 150 * tau, 300), det(f, 12, xb, yb(f * DT))]   # b unchanged
    return out


def test_momentum_rejects_one_sided_change():
    r = run_stage8(bounce_one_sided(), PHYS, VEH, None, frame_times=times(47))
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    assert cand["verdict"] == NO_COLLISION
    assert "expected momentum counterpart absent in the other vehicle" in cand["motion"]["reasons"]


def test_momentum_is_permissive_when_noise_hides_the_counterpart():
    v = {"significant": True, "dv": [10.0, 0.0], "dv_lower_abs": 8.0, "dv_var": [1.0, 1.0]}
    o = {"significant": False, "dv": [0.0, 0.0], "dv_lower_abs": 0.0, "dv_var": [100.0, 100.0]}   # very noisy
    momentum_consistency([v, o], [[1000, 2200], [1000, 2200]], 2.0)
    assert v["momentum_ok"] and not v["momentum"]["expected_above_noise"]
    o["dv_var"] = [0.01, 0.01]                                     # now the counterpart would be visible
    momentum_consistency([v, o], [[1000, 2200], [1000, 2200]], 2.0)
    assert not v["momentum_ok"]


def test_momentum_light_vs_heavy_small_counterpart_ok():
    """Car hits a truck: the truck's expected change is small (mass ratio), so a small truck change is fine."""
    v = {"significant": True, "dv": [10.0, 0.0], "dv_lower_abs": 9.0, "dv_var": [0.1, 0.1]}
    o = {"significant": False, "dv": [-0.6, 0.0], "dv_lower_abs": 0.0, "dv_var": [0.05, 0.05]}
    momentum_consistency([v, o], [[1000, 2200], [3500, 20000]], 2.0)
    assert v["momentum_ok"]


def test_ground_map_linear_and_jacobian():
    g = GroundMap.linear(0.05)
    assert np.allclose(g.project(np.array([[100.0, 40.0]])), [[5.0, 2.0]])
    assert np.allclose(g.local_scale(np.array([[10.0, 10.0]])), [0.05])
    Hm = np.array([[0.02, 0.001, -3.0], [0.0005, 0.05, -10.0], [0.0, 0.002, 1.0]])
    gm = GroundMap(Hm)
    p = np.array([300.0, 200.0])
    e = 1e-3
    num = np.stack([(gm.project(p + [e, 0]) - gm.project(p - [e, 0]))[0] / (2 * e),
                    (gm.project(p + [0, e]) - gm.project(p - [0, e]))[0] / (2 * e)], axis=1)
    assert np.allclose(gm.jacobian(p), num, atol=1e-6)


def test_metric_mode_collision_and_units():
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_stage8 import head_on
    r = run_stage8(head_on(), PHYS, VEH, None, frame_times=times(47), gmap=GroundMap.linear(0.05))
    assert r["units"] == "m" and r["status"] == COLLISION
    cand = next(x for x in r["candidates"] if x["verdict"] == COLLISION)
    assert cand["motion"]["units"] == "m"
    # pre speed 200 px/s * 0.05 = 10 m/s
    assert abs(np.linalg.norm(cand["motion"]["fits"]["pre"][0]["v"]) - 10.0) < 0.5


def _id_swap_video(path: str) -> tuple[list[Detection], dict[int, float]]:
    """Overtake with occlusion; IDs swap at f24-27; vehicle A drawn red, B blue (true identities)."""
    out, n = [], 60
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (1200, 400))
    for f in range(n):
        t = f * DT
        img = np.full((400, 1200, 3), 90, np.uint8)
        xa, xb = 100 + 100 * t, -200 + 250 * t
        for x, y, col in ((xa, 300, (0, 0, 230)), (xb, 330, (230, 60, 0))):
            cv2.rectangle(img, (int(x - W / 2), int(y - H / 2)), (int(x + W / 2), int(y + H / 2)), col, -1)
        vw.write(img)
        if 24 <= f <= 27:
            continue
        ia, ib = (1, 2) if f < 24 else (2, 1)
        out += [det(f, ia, xa, 300), det(f, ib, xb, 330)]
    vw.release()
    return out, times(n)


def test_identity_resolved_only_when_colour_and_path_agree(tmp_path):
    dets, ft = _id_swap_video(str(tmp_path / "swap.mp4"))
    r = run_stage8(dets, PHYS, VEH, None, frame_times=ft)
    cand = next(x for x in r["candidates"] if sorted(x["pair"]) == [1, 2] and x["status"] == "pass")
    ix = TrackIndex.build(dets, VEH, ft)
    idn = identity_cues(ix, cand, PHYS["stage8"], str(tmp_path / "swap.mp4"))
    truth = {"1": 2, "2": 1}                          # pre ID 1 (A) continues as ID 2, and vice versa
    assert idn["colour"]["status"] == "ok" and idn["colour"]["pick"] == truth
    assert idn["path"]["pick"] == truth and idn["status"] == "resolved" and idn["resolved"] == truth
    # without the video the colour cue is unavailable -> ambiguous, never resolved by path alone
    idn2 = identity_cues(ix, cand, PHYS["stage8"], None)
    assert idn2["status"] == AMBIGUOUS_ID and idn2["resolved"] is None
