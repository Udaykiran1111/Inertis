"""Vehicle models: class and size choice, licences, wheels, paint only; the replay is never changed."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import struct

import pytest

from inertis.display import fleet
from inertis.display.common import ROOT, display_cfg

MODELS = ROOT / "app/static/models/fleet"
MAN = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))["models"]


def read_glb(p) -> dict:
    """The JSON part of a .glb file."""
    b = p.read_bytes()
    return json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])


@pytest.mark.parametrize("cls,L,W,want", [("car", 3.8, 1.65, "hatchback"), ("car", 4.5, 1.82, "sedan"), ("car", 5.2, 2.0, "estate"),
                                          ("truck", 5.3, 1.9, "pickup"), ("truck", 7.6, 2.5, "truck"), ("bus", 4.0, 1.8, "bus"),
                                          ("van", 5.0, 2.0, "van")])
def test_class_then_size(cls, L, W, want):
    assert fleet.choose(cls, {"L": L, "W": W, "H": 1.5})["model"] == want


def test_size_guard_still_works():
    r = fleet.choose("car", {"L": 9.0, "W": 3.7, "H": 2.9})
    assert r["model"] == "sedan" and r["size_reliable"] is False and "not reliable" in r["reason"]
    assert fleet.choose("truck", {"L": 9.0, "W": 2.9, "H": 3.5})["size_reliable"] is True


def test_two_wheeler_and_missing_size():
    assert fleet.choose("motorcycle", None)["model"] is None
    assert fleet.choose("car", None)["model"] == "sedan"


def test_plan_never_changes_the_replay():
    rep = {"vehicles": [{"id": 1, "display_class": "car", "display_dims_m": {"L": 4.2, "W": 1.7, "H": 1.4},
                         "colour": {"rgb_hex": "#112233", "source": "measured_crop"}, "points": [{"t": 0, "x_m": 1, "y_m": 2}]}],
           "context_vehicles": [{"id": 2, "display_class": "bus", "colour": {"rgb_hex": "#999999", "source": "class_default"}}]}
    before = copy.deepcopy(rep)
    p = fleet.plan(rep, None)
    assert rep == before
    assert p["vehicles"]["1"]["body_colour"] == "#112233" and p["vehicles"]["2"]["body_colour"] == display_cfg()["fleet"]["neutral_grey"]
    assert p["label"].startswith("Representative class models")


def test_every_candidate_is_packed_and_cc0():
    cfg = display_cfg()["fleet"]
    assert {m for c in cfg["class_candidates"].values() for m in c} == set(MAN) == set(cfg["nominal_m"])
    lic = (MODELS / "LICENSES.md").read_text(encoding="utf-8")
    for k, v in MAN.items():
        assert v["licence"].startswith("CC0") and f"| {k}.glb |" in lic
        assert hashlib.sha256((MODELS / v["file"]).read_bytes()).hexdigest() == v["sha256"]


@pytest.mark.parametrize("name", sorted(MAN))
def test_parts_and_wheels(name):
    j, _ = read_glb(MODELS / f"{name}.glb"), None
    parts = {m["name"] for m in j["materials"]}
    assert {"paint", "glass", "tyre", "light_front", "light_rear"} <= parts
    assert "images" not in j and "textures" not in j                      # no texture: nothing but flat part materials
    low, wheel_low = [], []
    for n in j["nodes"]:
        for prim in j["meshes"][n["mesh"]]["primitives"]:
            y = j["accessors"][prim["attributes"]["POSITION"]]["min"][1] + n["translation"][1]
            (wheel_low if n["name"].startswith("wheel-") else low).append(float(y))
            assert n["name"] == "body" or j["materials"][prim["material"]]["name"] != "paint"     # wheels are never tinted
    assert sum(n["name"].startswith("wheel-") for n in j["nodes"]) == 4
    assert min(wheel_low) <= min(low) + 1e-3                              # the wheels are the lowest points


def test_viewer_tints_only_paint_and_never_moves_a_group():
    js = (ROOT / "app/static/viewer/fleet_viewer.js").read_text(encoding="utf-8")
    assert "if (part === 'paint') { byPart[part].color.set(hex)" in js
    assert not re.search(r"x\.group\.(position|rotation|scale)\.(set|copy|add|multiply)", js)
    assert not re.search(r"\.points\s*(=[^=]|\.push|\.splice)|\.smooth\s*(=[^=]|\.push)", js)
    assert "http" not in re.sub(r"//.*", "", js)                          # no remote address
