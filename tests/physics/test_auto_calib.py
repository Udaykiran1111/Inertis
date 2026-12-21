"""Stage 1d-auto unit tests on exact synthetic geometry (no MoGe call, no reported result)."""
from __future__ import annotations

import numpy as np

from inertis.config import load_pipeline_config
from inertis.detect.yolo_track import Detection
from inertis.geometry.auto_calib import SCALE_DISAGREE, fit_plane, plane_homography, size_scale
from inertis.geometry.ground import GroundMap

CFG = load_pipeline_config()["calibration_auto"]
K = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
CAM_H = 6.0
PITCH = np.radians(25.0)


def _ground_to_cam(g: np.ndarray) -> np.ndarray:
    """World: x right, y forward on the road, camera at height CAM_H pitched down by PITCH.
    Camera axes: x right, y down, z forward."""
    X = np.c_[g[:, 0], np.full(len(g), -CAM_H), g[:, 1]]            # before pitch: y down = -height
    c, s = np.cos(PITCH), np.sin(PITCH)
    R = np.array([[1, 0, 0], [0, c, s], [0, -s, c]])                 # rotate about x
    return X @ R.T


def _px(Xc: np.ndarray) -> np.ndarray:
    p = Xc @ K.T
    return p[:, :2] / p[:, 2:3]


def test_plane_fit_and_homography_recover_metric_distances():
    rng = np.random.default_rng(0)
    g = np.c_[rng.uniform(-8, 8, 300), rng.uniform(8, 40, 300)]
    Xc = _ground_to_cam(g)
    P = Xc + rng.normal(0, 0.02, Xc.shape)
    P[:20] += rng.normal(0, 2.0, (20, 3))                            # outliers (not road)
    n, d, inl = fit_plane(P, np.random.default_rng(1), 300, 0.15)
    assert abs(d - CAM_H) < 0.05 and inl[20:].mean() > 0.95
    Hm = plane_homography(K, n, d, _px(Xc))
    gm = GroundMap(Hm)
    a, b = gm.project(_px(_ground_to_cam(np.array([[0.0, 10.0], [3.0, 14.0]]))))
    assert abs(np.linalg.norm(b - a) - 5.0) < 0.05                   # 3-4-5 metres on the road


def test_size_scale_detects_a_wrong_map_scale():
    """Cars 4.4 x 1.8 m driving along +y: the bottom-edge extent seen from behind is the width. With a map that
    is 2x too large the size check says scale ~0.5 (outside 25 % -> the caller flags disagreement)."""
    dets, f = [], 0
    for tid, x0 in ((1, -3.0), (2, 3.0)):
        for k in range(12):
            y = 10.0 + 1.0 * k
            corners = np.array([[x0 - 0.9, y], [x0 + 0.9, y]])
            uv = _px(_ground_to_cam(corners))
            top = _px(_ground_to_cam(np.array([[x0, y + 4.4]])))[0, 1] - 60
            dets.append(Detection(frame=k, t=k / 12, track_id=tid, cls_id=2, cls_name="car", conf=0.9,
                                  box_xyxy=[float(uv[0, 0]), float(top), float(uv[1, 0]), float(uv[0, 1])]))
            f += 1
    g = np.c_[np.linspace(-8, 8, 50), np.linspace(8, 40, 50)]
    Xc = _ground_to_cam(g)
    n = np.array([0.0, -np.cos(PITCH), np.sin(PITCH)])
    n = -n if n @ Xc[0] < 0 else n
    good = GroundMap(plane_homography(K, n, CAM_H, _px(Xc)))
    s = size_scale(dets, good, CFG, (720, 1280))
    assert s["status"] == "ok" and s["scale_range"][0] <= 1.0 <= s["scale_range"][1]
    bad = GroundMap(np.diag([2.0, 2.0, 1.0]) @ good.H)
    s2 = size_scale(dets, bad, CFG, (720, 1280))
    assert abs(s2["scale_mid"] - 0.5) / 0.5 < 0.3 and abs(s2["scale_mid"] - 1.0) > CFG["scale_disagree_frac"]
    assert SCALE_DISAGREE == "scale disagreement"


def test_no_road_samples_is_insufficient_not_a_crash(monkeypatch):
    """Bug fix 2026-11-30 (clip accident-clip-339): no vehicle boxes -> 'insufficient input quality', not IndexError."""
    import numpy as np
    import pytest
    from inertis.config import load_pipeline_config
    from inertis.geometry import auto_calib as ac
    monkeypatch.setattr(ac, "median_background", lambda v, n: np.zeros((40, 60, 3), np.uint8))
    monkeypatch.setattr(ac, "run_moge", lambda *a, **k: {"points": np.zeros((40, 60, 3)), "mask": np.ones((40, 60), bool),
                                                          "K": np.eye(3)})
    with pytest.raises(ValueError, match="insufficient input quality"):
        ac.auto_calibrate("x.mp4", [], load_pipeline_config()["calibration_auto"])
