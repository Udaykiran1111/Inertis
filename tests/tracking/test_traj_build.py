import json
import pathlib

import cv2
import numpy as np
import pytest
from jsonschema import Draft202012Validator

from inertis.detect.tracks import build_tracks_doc
from inertis.detect.yolo_track import Detection
from inertis.traj.build import (
    Calibration, CalibrationMissing, area_inflation, build_trajectory, build_vehicle,
    load_calibration, project, smoothing_window,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCALE = 0.05  # metres per pixel in the synthetic calibrations


def vfr_times(n, seed=0):
    """Irregular intervals: a mix of 1/24 s and 1/12 s."""
    rng = np.random.default_rng(seed)
    return np.concatenate([[0.0], np.cumsum(rng.choice([1 / 24, 1 / 12], size=n - 1))])


def scale_calib():
    return Calibration(np.diag([SCALE, SCALE, 1.0]), {"description": "synthetic", "value_m": 1.0})


def track(t, x_px, y_px=200.0, h=100.0, w=80.0, tid=1, cls="car"):
    recs = []
    for i, (ti, xi) in enumerate(zip(t, x_px)):
        hh = h[i] if np.ndim(h) else h
        recs.append(Detection(frame=i, t=float(ti), track_id=tid, cls_id=2, cls_name=cls, conf=0.9,
                              box_xyxy=[xi - w / 2, y_px - hh, xi + w / 2, y_px]))
    return recs


def test_homography_known_points():
    # 4 image points of a 3.5 m x 10 m road rectangle -> recover metres for other points
    img = np.float32([[400, 600], [700, 600], [620, 300], [480, 300]])
    road = np.float32([[0, 0], [3.5, 0], [3.5, 10], [0, 10]])
    H, _ = cv2.findHomography(img, road)
    assert np.allclose(project(H, img), road, atol=1e-6)
    Hinv = np.linalg.inv(H)
    probe_road = np.array([[1.75, 5.0], [0.5, 2.0]])
    probe_img = project(Hinv, probe_road)
    assert np.allclose(project(H, probe_img), probe_road, atol=1e-6)


def test_smoothing_window_shrinks_for_short_tracks():
    assert smoothing_window(5, 7, 2) == (5, 2)
    assert smoothing_window(6, 7, 2) == (5, 2)
    assert smoothing_window(20, 7, 2) == (7, 2)
    assert smoothing_window(3, 7, 2) == (3, 2)


def test_constant_velocity_irregular_timestamps_exact(cfg):
    t = vfr_times(30)
    v_px = 200.0                                   # px/s -> 10 m/s
    recs = track(t, 100 + v_px * t)
    veh = build_vehicle(recs, scale_calib(), cfg)
    for p in veh["points"]:
        assert p["speed_mps"] == pytest.approx(10.0, abs=1e-6)
        assert p["heading_deg"] == pytest.approx(0.0, abs=1e-6)


def test_noisy_speed_coverage(cfg):
    """True speed inside estimate +/- 2 sigma for most points (variance model matches noise)."""
    vc = cfg["trajectory"]["variance"]
    sd_m = np.sqrt(vc["ref_var_m2"])               # h == ref height -> var = ref_var
    rng = np.random.default_rng(42)
    inside = total = 0
    for k in range(40):
        t = vfr_times(25, seed=k)
        x_m = 5.0 + 8.0 * t + rng.normal(0, sd_m, len(t))
        recs = track(t, x_m / SCALE, h=float(vc["ref_box_height_px"]))
        # y noise too
        for r in recs:
            dy = rng.normal(0, sd_m) / SCALE
            r.box_xyxy[1] += dy
            r.box_xyxy[3] += dy
        veh = build_vehicle(recs, scale_calib(), cfg)
        for p in veh["points"][3:-3]:              # interior points
            total += 1
            inside += abs(p["speed_mps"] - 8.0) <= 2 * np.sqrt(p["var_speed_mps2"])
    assert 0.85 <= inside / total <= 1.0, inside / total


def test_area_jump_inflates_variance_and_flags(cfg):
    a = np.array([100.0] * 6 + [50.0] + [100.0] * 3)
    fac, dev = area_inflation(a, 5, 0.3)
    assert np.allclose(fac[:6], 1.0) and fac[6] == pytest.approx(1 + (0.5 / 0.3) ** 2)
    t = vfr_times(10)
    h = np.array([100.0] * 6 + [50.0] + [100.0] * 3)
    veh = build_vehicle(track(t, 100 + 100 * t, h=h), scale_calib(), cfg)
    p = veh["points"]
    assert "box_area_jump" in p[6]["quality_flags"] and "box_area_jump" not in p[5]["quality_flags"]
    assert p[6]["var_pos_m2"] > p[5]["var_pos_m2"] * 2


def test_too_short_track_raises(cfg):
    t = vfr_times(2)
    with pytest.raises(ValueError):
        build_vehicle(track(t, 100 + 100 * t), scale_calib(), cfg)


def test_trajectory_doc_validates_and_excludes_fragments_and_persons(cfg):
    t = vfr_times(12)
    recs = track(t, 100 + 100 * t, tid=1) + track(t[:3], 300 + 0 * t[:3], tid=2)
    recs += track(t, 500 + 20 * t, tid=3, cls="person")
    doc = build_tracks_doc(recs, "clipX", cfg, {"timestamp_source": "test", "frames_processed": 12})
    gate = {"passed": True, "reasons": []}
    traj = build_trajectory("clipX", doc, scale_calib(), t, 15.0, gate, cfg)
    schema = json.loads((ROOT / "schemas" / "trajectory.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(json.loads(json.dumps(traj)))
    assert [v["id"] for v in traj["vehicles"]] == [1]   # 2 = fragment, 3 = person


def test_calibration_missing(tmp_path):
    with pytest.raises(CalibrationMissing):
        load_calibration("nope", tmp_path)
    (tmp_path / "c.yaml").write_text(
        "homography: [[1,0,0],[0,1,0],[0,0,1]]\nscale_ref: {description: x, value_m: 1.0}\n", encoding="utf-8")
    assert load_calibration("c", tmp_path).homography.shape == (3, 3)
