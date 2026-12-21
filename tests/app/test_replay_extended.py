"""replay builder (src/inertis/replay/extended.py): display-only helpers."""
import json
import pathlib
import re

import numpy as np

from inertis.replay import extended as r8

ROOT = pathlib.Path(__file__).resolve().parents[2]


def _calib():
    K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])
    a = np.radians(30)                       # camera 8 m above the road, pitched down 30 deg past horizontal
    s, c = np.sin(a), np.cos(a)            # optical axis towards +y and down onto the road (+z); image y points down
    R = np.array([[-1, 0, 0], [0, -s, c], [0, c, s]])
    C = np.array([0.0, -20.0, -8.0])         # road frame: camera centre has z < 0 (above the road, as in every clip)
    t = -R @ C
    G = K @ np.column_stack([R[:, 0], R[:, 1], t])
    return K, R, t, {"K_px": K.tolist(), "homography": np.linalg.inv(G).tolist(), "image_size": [1280, 720]}


def test_camera_from_calibration_recovers_pose_and_reprojects():
    K, R, t, cal = _calib()
    cam = r8.camera_from_calibration(cal, [0.0, 0.0])
    assert np.allclose(cam["R"], R, atol=1e-9) and np.allclose(cam["t"], t, atol=1e-9)
    H = np.asarray(cal["homography"])
    for xy in ([0, 0], [3, 5], [-4, 12]):
        px = r8._project(cam, np.array([[xy[0], xy[1], 0.0]]))[0]
        q = H @ np.array([px[0], px[1], 1.0])
        assert np.allclose(q[:2] / q[2], xy, atol=1e-6)


def test_majority_class_four_wheeled_only():
    recs = [{"cls_name": c, "conf": 0.5} for c in ["car", "truck", "truck", "motorcycle", "motorcycle", "motorcycle"]]
    assert r8.majority_class(recs) == "truck"
    assert r8.majority_class([{"cls_name": "bicycle", "conf": 0.9}]) is None


def test_display_dims_equal_viewer_dims():
    js = (ROOT / "app/static/viewer/vehicleFactory.js").read_text(encoding="utf-8")
    cfg = r8.load_cfg(ROOT)
    for cls, d in cfg["size"]["display_dims"].items():
        m = re.search(rf"{cls}: \{{ L: ([\d.]+), W: ([\d.]+), H: ([\d.]+)", js)
        assert m and [float(x) for x in m.groups()] == [d["L"], d["W"], d["H"]]


def test_schema_extends_replay_01_without_changes():
    s01 = json.loads((ROOT / "schemas/replay.json").read_text(encoding="utf-8"))
    s02 = json.loads((ROOT / "schemas/replay_extended.json").read_text(encoding="utf-8"))
    assert s02 == r8.make_schema(ROOT)                                    # file is the generated one
    assert set(s01["required"]) <= set(s02["required"])
    for k, v in s01["$defs"]["point"]["properties"].items():
        assert s02["$defs"]["point"]["properties"][k] == v
    keys = re.findall(r'"([A-Za-z_]+)":', json.dumps({k: v.get("properties", {}) for k, v in s02["$defs"].items()}) + json.dumps(s02["properties"]))
    assert s02["additionalProperties"] is False and not any(("fault" in k.lower() and k != "class_default") or "liab" in k.lower() for k in keys)


def test_track_scale_recovers_known_factor():
    _, _, _, cal = _calib()
    cam = r8.camera_from_calibration(cal, [0.0, 0.0])
    cfg = r8.load_cfg(ROOT)
    dims = cfg["size"]["display_dims"]["car"]
    true = 0.5
    recs, pts = [], {}
    for f, (x, y, h) in enumerate([(0, 0, 0), (2, 4, 30), (-3, 8, 80), (1, 12, 120)]):
        P = r8._project(cam, r8.body_corners(cam, (x, y), h, dims["L"] * true, dims["W"] * true, dims["H"] * true))
        recs.append({"frame": f, "box_xyxy": [P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()]})
        pts[f] = {"x_m": x, "y_m": y, "heading_deg": h}
    s = r8.track_scale(cam, recs, pts, dims, cfg)
    assert abs(s - true) / true < 0.05
