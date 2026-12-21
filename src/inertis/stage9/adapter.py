"""Stage 8 candidate -> Stage 9 metre inputs, and Stage 9 -> handoff.json.

Stage 9 needs road-plane metres: the Stage 8 motion fits must come from a metric run (GroundMap from
Stage 1d-auto or a manual override). A pixel-mode candidate is refused.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from inertis.geometry.ground import GroundMap
from inertis.stage8.contact import TrackIndex
from inertis.traj.build import ground_point

DISCLAIMER = "Estimates with ranges. No fault or liability determination."


class NotMetric(ValueError):
    """Stage 8 ran in pixel mode; Stage 9 needs metres."""


def _fit(f: dict[str, Any]) -> dict[str, Any]:
    return {"track_id": f["track_id"], "v": list(f["v"]), "cov_v": list(f["var_v"]),
            "p": list(f["p"]), "cov_p": list(f["var_p"])}


def rest_point(ix: TrackIndex, tid: int, t_after: float, gmap: GroundMap, phys: dict[str, Any]) -> tuple[list[float] | None, list[float] | None]:
    """Mean ground point over the last rest_window_s of the track if it moved < rest_disp_m there (at rest in view)."""
    c9, m = phys["stage9"], phys["stage8"]["motion"]
    fr = [f for f in ix.track_frames(tid) if ix.times[f] > t_after]
    if not fr:
        return None, None
    t_end = ix.times[fr[-1]]
    last = [f for f in fr if ix.times[f] >= t_end - float(c9["rest_window_s"])]
    if len(last) < 3 or t_end - ix.times[last[0]] < float(c9["rest_window_s"]) - 1e-9:
        return None, None
    mode = phys["stage8"]["ground_point"]
    px = np.array([ground_point(ix.by_t[tid][f].box_xyxy, mode) for f in last])
    xy = gmap.project(px)
    if np.max(np.linalg.norm(xy - xy.mean(axis=0), axis=1)) >= float(c9["rest_disp_m"]):
        return None, None
    h = np.array([ix.by_t[tid][f].box_xyxy[3] - ix.by_t[tid][f].box_xyxy[1] for f in last]) * gmap.local_scale(px)
    var = float(np.mean((float(m["pos_sigma_frac_h"]) * h) ** 2)) / len(last)
    return xy.mean(axis=0).tolist(), [var, var]


def inputs_from_stage8(ix: TrackIndex, cand: dict[str, Any], phys: dict[str, Any], gmap: GroundMap) -> dict[str, Any]:
    """Metre-space Stage 9 input from a Stage 8 candidate that passed a METRIC run."""
    if cand["motion"].get("units") != "m":
        raise NotMetric("Stage 8 motion fits are in pixels; run Stage 8 with a GroundMap")
    fits = cand["motion"]["fits"]
    pre = [_fit(f) for f in fits["pre"]]
    post = [_fit(f) for f in fits["post"]]
    t_ce = cand["contact_end"]["t"]
    for b in post:
        b["rest_point"], b["rest_cov"] = rest_point(ix, b["track_id"], t_ce, gmap, phys)
    ident = cand.get("identity") or {}
    return {"t_cs": cand["contact_start"]["t"], "t_ce": t_ce, "pre": pre, "post": post,
            "mass_range_kg": [s["mass_range_kg"] for s in cand["pre"]],
            "classes": [s["dominant"] for s in cand["pre"]],
            "flags": [f for f in cand["flags"]] + list(gmap.flags), "post_insufficient": bool(cand.get("rest_overlapping")),
            "identity_resolved": ident.get("resolved"), "scale_range": list(gmap.scale_range)}


def to_handoff(clip_id: str, ix: TrackIndex, cand: dict[str, Any], s9: dict[str, Any], phys: dict[str, Any],
               gmap: GroundMap, impact_t_range: list[float]) -> dict[str, Any]:
    """handoff.json (schema contract, unchanged). corrected_points = clean measured points in metres."""
    mode = phys["stage8"]["ground_point"]
    side = {s["track_id"]: s for s in cand["pre"]}
    vehicles = []
    for v in s9["vehicles"]:
        tid = v["track_id"]
        pts = [(ix.times[f], ix.by_t[tid][f]) for f in side[tid]["frames"]]
        if len(v["post_bodies"]) == 1:              # identity resolved: append the post body's points
            ps = next(s for s in cand["post"] if s["track_id"] == v["post_bodies"][0])
            pts += [(ix.times[f], ix.by_t[ps["track_id"]][f]) for f in ps["frames"]]
        pts.sort(key=lambda x: x[0])
        xy = gmap.project(np.array([ground_point(d.box_xyxy, mode) for _, d in pts])) if pts else np.zeros((0, 2))
        vehicles.append({"id": int(tid), "class": v["class"] if v["class"] in ("car", "truck", "bus") else "other",
                         "stage9_path": "rigid_body",
                         "corrected_points": [{"t": float(t), "x_m": float(p[0]), "y_m": float(p[1])}
                                              for (t, _), p in zip(pts, xy)],
                         "pre_impact_speed_range_mps": v["pre_impact_speed_range_mps"],
                         "post_impact_speed_range_mps": v["post_impact_speed_range_mps"]})
    fp = cand["motion"]["fits"]["pre"]
    p0, p1 = np.asarray(fp[0]["p"]), np.asarray(fp[1]["p"])
    sd = float(np.sqrt(max(np.max(fp[0]["var_p"]), np.max(fp[1]["var_p"]))))
    smax = float(gmap.scale_range[1])
    return {"clip_id": clip_id, "vehicles": vehicles,
            "closing_speed_range_mps": s9["closing_speed_range_mps"],
            "impact_angle_range_deg": s9["impact_angle_range_deg"],
            "impact": {"t_range_s": [float(x) for x in impact_t_range],
                       "region": {"road_xy_m": ((p0 + p1) / 2).tolist(),
                                  "radius_m": float((np.linalg.norm(p1 - p0) / 2 + float(phys["stage9"]["k_sigma"]) * sd) * smax)}},
            "flags": list(s9["flags"]), "disclaimer": DISCLAIMER}
