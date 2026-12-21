"""scene context from a synthetic point map (a flat road and a wall); no video, no model."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from inertis.display import scene_context as sc
from inertis.display.common import ROOT, display_cfg

CFG = display_cfg()["scene_context"]
W, H, F = 320, 240, 300.0


def scene():
    """Camera 8 m above the road looking down 30 deg; road frame (x, y, 0), height = -z; a wall 12 m ahead of the centre."""
    a = np.radians(30)
    R = np.array([[1, 0, 0], [0, -np.sin(a), np.cos(a)], [0, np.cos(a), np.sin(a)]], float)
    C = np.array([0.0, 0.0, -8.0])
    cam = {"K_px": [[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], "R": R.tolist(), "t": (-R @ C).tolist(), "image_wh": [W, H]}
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    ray = np.stack([(uu - W / 2) / F, (vv - H / 2) / F, np.ones_like(uu)], 2) @ R
    with np.errstate(divide="ignore"):
        s = np.where(ray[..., 2] > 1e-6, 8.0 / ray[..., 2], np.inf)
    s_wall = 26.0 / ray[..., 1]
    wall = (s_wall > 0) & (s_wall < s) & (np.abs(ray[..., 0] * s_wall) < 6) & (8 - ray[..., 2] * s_wall < 5)
    s = np.where(wall, s_wall, s)
    g = ray * s[..., None] + C
    return np.where(np.isfinite(g), g @ R.T + np.asarray(cam["t"]), 0).astype(np.float32), np.isfinite(s), cam, wall


def test_mesh_contains_the_wall_and_not_the_road():
    P, mask, cam, _ = scene()
    m = sc.mesh(P, mask, cam, np.array([0.0, 14.0]), {**CFG, "min_piece_triangles": 10})
    V = m["vertices"][m["mesh"]]
    assert len(m["mesh"]) > 100
    assert (V[..., 1].max(axis=1) > CFG["ground_band_m"]).all()              # no triangle lies on the road
    top = V[..., 1].max()
    assert 4.0 < top <= 5.01
    assert np.abs(V[V[..., 1] > 1.0][:, 2] - 26.0).max() < 0.05              # the wall is where it was put
    assert ((V[..., 5] >= 0) & (V[..., 5] <= 1)).all()


def test_ground_image_hides_what_stands_on_the_road():
    P, mask, cam, wall = scene()
    bg = np.full((H, W, 3), 120, np.uint8)
    bg[wall] = (0, 0, 255)
    c = np.array([0.0, 14.0])
    im = sc.ground_image(bg, P, mask, cam, c, CFG)
    res, r = CFG["ground_m_per_px"], CFG["max_range_m"]
    at = lambda x, y: im[int((y - c[1] + r) / res), int((x - c[0] + r) / res)]  # noqa: E731
    assert at(0, 14)[3] > 250 and at(0, 14)[:3].tolist() == [120, 120, 120]
    assert at(0, 40)[3] < 5                                                  # the wall's shadow on the plane is transparent
    assert at(0, -20)[3] == 0                                                # behind the camera


def test_range_limit_and_too_little_geometry():
    P, mask, cam, _ = scene()
    m = sc.mesh(P, mask, cam, np.array([0.0, 14.0]), {**CFG, "min_piece_triangles": 10, "max_range_m": 5.0})
    assert len(m["mesh"]) == 0
    assert sc.mesh(P, np.zeros_like(mask), cam, np.array([0.0, 14.0]), CFG) is None


def test_no_cache_means_no_context_and_no_model_run(tmp_path):
    rep = {"clip_id": "no_such_clip", "camera": {"image_wh": [W, H]}, "vehicles": []}
    before = copy.deepcopy(rep)
    assert sc.build(rep, tmp_path / "none.mp4", tmp_path / "out") is None and rep == before
    assert not (tmp_path / "out").exists()
    src = (ROOT / "src/inertis/display/scene_context.py").read_text(encoding="utf-8")
    assert "run_moge" not in src and "from_pretrained" not in src


@pytest.mark.parametrize("bad", ["../x", "a/b", ""])
def test_clip_id_cannot_leave_the_cache(bad):
    with pytest.raises(ValueError):
        sc.cache_path(bad)


def test_off_by_default_and_labelled():
    assert CFG["default_on"] is False and CFG["label"] == "Scene context (estimated, not measured)"


def test_server_withholds_context_of_a_rejected_case(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import server
    (tmp_path / "result.json").write_text(json.dumps({"triage": {"tier": 3}}), encoding="utf-8")
    monkeypatch.setattr(server, "_job", lambda jid: tmp_path)
    c = TestClient(server.app)
    for u in ("display.json", "scene/scene.json", "scene/ground.png"):
        assert c.get(f"/api/cases/x/{u}").status_code == 403
    assert c.get("/api/cases/x/scene/secret.txt").status_code == 404
