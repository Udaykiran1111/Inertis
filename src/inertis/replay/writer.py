"""Replay writer: handoff.json + trajectory.json + scene config -> replay.json,
validated against schemas/replay.json before the viewer may load it.

- Scene: automatic - 1d-auto ground plane + median background warped onto it
  (ground_texture). Template from config/clips/<clip>.scene.yaml only as a fallback; never invented.
- Vehicles: handoff vehicles (four-wheeled only). Points = trajectory.json points of the pre-contact track (and of
  the post body when identity across contact is resolved), outside the contact window; source "measured" (solid).
  Inside the window no point is written or interpolated.
- Size: class default ranges (config pipeline.yaml replay.class_size, ASSUMPTION) -> source "class_default".
  Colour: class default (no measured crop yet) -> source "class_default".
- Speeds: handoff ranges -> {"range", "status": "estimated"}; a null range -> "insufficient input quality"
  (the Stage 9 reason is kept in the vehicle flags), or "not identifiable" when Stage 9 said so.
No fault field is possible (schema additionalProperties false).
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import numpy as np
import yaml
from jsonschema import Draft202012Validator

RENDER_RULE = "Solid = measured. Translucent = estimated."
DISCLAIMER = "Estimates with ranges. No fault or liability determination."
FOUR_WHEEL = ("car", "truck", "bus")
SHARE_NAMES = ("car", "truck", "bus", "motorcycle", "bicycle")


class SceneMissing(FileNotFoundError):
    """No config/clips/<clip>.scene.yaml: the road template must come from a scene file."""


def _ground_plane(gmap: Any, calib_file: str) -> dict[str, Any]:
    gp = {"calibration_file": calib_file, "method": gmap.source, "scale_range": [float(x) for x in gmap.scale_range]}
    if gmap.flags:
        gp["flags"] = list(gmap.flags)
    return gp


def ground_texture(bg_bgr: np.ndarray, gmap: Any, pts_m: np.ndarray, rcfg: dict[str, Any],
                   out_png: pathlib.Path, rel_path: str) -> dict[str, Any]:
    """Median background warped top-down onto the ground plane. Extent = bounding box of
    the tracked ground points + texture_margin_m, capped at texture_max_extent_m around their median."""
    import cv2
    mpp, margin, cap = float(rcfg["texture_m_per_px"]), float(rcfg["texture_margin_m"]), float(rcfg["texture_max_extent_m"])
    med = np.median(pts_m, axis=0)
    lo = np.maximum(pts_m.min(axis=0) - margin, med - cap / 2)
    hi = np.minimum(pts_m.max(axis=0) + margin, med + cap / 2)
    w, h = int(np.ceil((hi[0] - lo[0]) / mpp)), int(np.ceil((hi[1] - lo[1]) / mpp))
    S = np.array([[1 / mpp, 0, -lo[0] / mpp], [0, 1 / mpp, -lo[1] / mpp], [0, 0, 1.0]])
    tex = cv2.warpPerspective(bg_bgr, S @ gmap.H, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), tex)
    return {"kind": "median_background", "path": rel_path,
            "extent_xy_m": [float(lo[0]), float(lo[1]), float(lo[0] + w * mpp), float(lo[1] + h * mpp)],
            "m_per_px": mpp}


def auto_scene(gmap: Any, calib_file: str, texture: dict[str, Any] | None) -> dict[str, Any]:
    """Decision T: automatic scene = 1d-auto ground plane + warped median background, no template."""
    return {"source": "auto_ground_plane", "ground_plane": _ground_plane(gmap, calib_file), "ground_texture": texture}


def load_scene(clip: str, root: pathlib.Path, gmap: Any = None, calib_file: str = "none",
               texture: dict[str, Any] | None = None) -> tuple[dict[str, Any], str]:
    """Template FALLBACK: config/clips/<clip>.scene.yaml."""
    p = root / "config" / "clips" / f"{clip}.scene.yaml"
    if not p.exists():
        raise SceneMissing(f"no scene file {p.relative_to(root)}")
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    rel = str(p.relative_to(root)).replace("\\", "/")
    gp = _ground_plane(gmap, calib_file) if gmap is not None else \
        {"calibration_file": calib_file, "method": "none", "scale_range": [1.0, 1.0]}
    return {"source": "template", "ground_plane": gp, "template": d["template"], "scene_file": rel,
            "parameters": d["parameters"], "ground_texture": texture}, rel


def _estimate(rng: list[float] | None, status: str | None) -> dict[str, Any]:
    if rng is not None:
        return {"range": [float(rng[0]), float(rng[1])], "status": "estimated"}
    return {"range": None, "status": "not identifiable" if status == "not identifiable" else "insufficient input quality"}


def build_replay(clip: str, handoff: dict[str, Any], trajectory: dict[str, Any], stage8_event: dict[str, Any],
                 stage8_cand: dict[str, Any], stage9: dict[str, Any], scene: dict[str, Any],
                 rcfg: dict[str, Any]) -> dict[str, Any]:
    cw = stage8_event.get("contact_window_s") or [   # v2 ranker event: window lives on the candidate
        stage8_cand["contact_start"]["t"], stage8_cand["contact_end"]["t"]]
    t_cs, t_ce = (float(x) for x in cw)
    traj = {v["id"]: v for v in trajectory["vehicles"]}
    s9v = {v["track_id"]: v for v in stage9["vehicles"]}
    side = {s["track_id"]: s for s in stage8_cand["pre"]}
    vehicles = []
    for hv in handoff["vehicles"]:
        tid = hv["id"]
        if hv["class"] not in FOUR_WHEEL:
            raise ValueError(f"vehicle {tid} class {hv['class']} outside four-wheeled scope (decision 9)")
        v9 = s9v[tid]
        tracks = [tid] + (list(v9["post_bodies"]) if len(v9["post_bodies"]) == 1 else [])
        pts = []
        for tr in tracks:
            for p in traj.get(tr, {"points": []})["points"]:
                if t_cs <= p["t"] <= t_ce:
                    continue
                if tr == tid and p["t"] > t_ce and len(tracks) > 1:
                    continue                                  # pre track ID reused after contact: use the post body
                pts.append({"t": p["t"], "x_m": p["x_m"], "y_m": p["y_m"], "var_pos_m2": p["var_pos_m2"],
                            "heading_deg": p["heading_deg"], "var_heading_deg2": p["var_heading_deg2"],
                            "source": "measured"})
        pts.sort(key=lambda p: p["t"])
        if not pts:
            raise ValueError(f"vehicle {tid}: no trajectory points outside the contact window")
        share = {k: float(v) for k, v in side[tid]["class_share"].items() if k in SHARE_NAMES}
        size = rcfg["class_size"][hv["class"]]
        flags = sorted(set(side[tid]["flags"]))
        if v9.get("pre_source") not in (None, "measured"):
            flags.append(f"pre-impact speed: {v9['pre_source']}")
        if v9.get("post_status") not in (None, "ok"):
            flags.append(f"post-impact speed: {v9['post_status']}")
        vehicles.append({
            "id": int(tid), "class": hv["class"], "class_share": share or {hv["class"]: 1.0},
            "size": {"length_m": size["length_m"], "width_m": size["width_m"], "height_m": size["height_m"],
                     "source": "class_default"},
            "colour": {"rgb_hex": rcfg["class_colour"][hv["class"]], "source": "class_default"},
            "points": pts, "mass_range_kg": [float(x) for x in v9["mass_range_kg"]],
            "pre_impact_speed_mps": _estimate(hv["pre_impact_speed_range_mps"], None),   # reported = measured (J)
            "post_impact_speed_mps": _estimate(hv["post_impact_speed_range_mps"], None),
            "flags": flags})
    ts = [p["t"] for v in vehicles for p in v["points"]]
    return {"schema_version": "replay-0.1", "clip_id": clip, "time_range_s": [min(ts), max(ts)], "scene": scene,
            "vehicles": vehicles,
            "contact_window": {"t_range_s": [t_cs, t_ce], "region": handoff["impact"]["region"]},
            "impact_time_range_s": [float(x) for x in handoff["impact"]["t_range_s"]],
            "flags": list(dict.fromkeys(handoff["flags"])), "render_rule": RENDER_RULE, "disclaimer": DISCLAIMER}


def validate_replay(replay: dict[str, Any], root: pathlib.Path) -> None:
    schema = json.loads((root / "schemas" / "replay.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(replay)
    for v in replay["vehicles"]:
        for key in ("pre_impact_speed_mps", "post_impact_speed_mps"):
            r = v[key]["range"]
            if r is not None and r[0] > r[1]:
                raise ValueError(f"vehicle {v['id']} {key} range not ordered")
