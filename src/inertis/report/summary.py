"""Plain-language one-page summary (), built only from the job's own files (result.json, replay.json,
identity). Raw values are never changed: speeds above the review limit are hidden (as in the app), not edited."""
from __future__ import annotations

from typing import Any

import numpy as np

from inertis.report import plain


def project(camera: dict[str, Any] | None, x: float, y: float) -> list[float] | None:
    """Road point (x, y, 0) m -> image pixel with the replay camera: x_img ~ K (R g + t)."""
    if not camera or not camera.get("K_px") or not camera.get("R"):
        return None
    K, R, t = (np.asarray(camera[k], float) for k in ("K_px", "R", "t"))
    p = K @ (R @ np.array([x, y, 0.0]) + t.ravel())
    if p[2] <= 0:
        return None
    return [float(p[0] / p[2]), float(p[1] / p[2])]


def where_in_picture(px: list[float] | None, wh: list[float] | None) -> str | None:
    if not px or not wh:
        return None
    u, v = px[0] / wh[0], px[1] / wh[1]
    if not (0 <= u <= 1 and 0 <= v <= 1):
        return "outside the picture"
    col = "left" if u < 1 / 3 else ("right" if u > 2 / 3 else "centre")
    row = "top" if v < 1 / 3 else ("bottom" if v > 2 / 3 else "middle")
    return "centre of the picture" if (row, col) == ("middle", "centre") else f"{row} {col} of the picture"


def speed_rows(case: dict[str, Any], tri: dict[str, Any], identity: dict[str, Any], lim_mps: float) -> list[dict[str, Any]]:
    speeds = (case.get("stage9") or {}).get("speeds") or []
    est = (case.get("stage9") or {}).get("status") == "estimated"
    rows = []
    for v in identity.get("vehicles", []):
        if v["role"] != "collision":
            continue
        row: dict[str, Any] = {"name": v["name"], "letter": v["letter"], "track_id": v["track_id"],
                               "identity_colour": v["identity_colour"], "class": v.get("class")}
        for q in ("pre", "post"):
            s = next((s for s in speeds if s.get("vehicle") == v["track_id"] and s.get("quantity") == q), None)
            if s is None or s.get("lo") is None:
                row[q] = {"text": "not available", "lo_kmh": None, "hi_kmh": None, "estimated": est, "hidden": False}
            elif s.get("implausible_hidden") or float(s["hi"]) > lim_mps:
                row[q] = {"text": f"hidden: the range goes above the review limit ({plain.kmh(lim_mps):.0f} km/h)",
                          "lo_kmh": None, "hi_kmh": None, "estimated": est, "hidden": True}
            else:
                row[q] = {"text": plain.speed_range(s["lo"], s["hi"]), "lo_kmh": round(plain.kmh(s["lo"]), 1),
                          "hi_kmh": round(plain.kmh(s["hi"]), 1), "estimated": est or s.get("kind") == "estimated",
                          "hidden": False}
        rows.append(row)
    return rows


def build(result: dict[str, Any], replay: dict[str, Any] | None, identity: dict[str, Any], lim_mps: float) -> dict[str, Any]:
    case, tri = result["case"], result["triage"]
    t = int(tri["tier"])
    v4 = case.get("v4") or {}
    out: dict[str, Any] = {"tier": plain.tier(t), "reasons": plain.reasons(tri),
                           "status": plain.status(v4.get("status")),
                           "flag_notes": plain.flag_sentences(list(v4.get("gate_reasons") or []) + list(v4.get("calib_flags") or [])
                                                              + list((case.get("stage9") or {}).get("flags") or [])),
                           "estimated_mode": (case.get("stage9") or {}).get("status") == "estimated" or
                                             (replay or {}).get("mode") == "estimated"}
    if t == 3 or replay is None:
        out.update(impact=None, contact=None, speeds=[], reconstructed=False)
        return out
    win = replay.get("impact_time_range_s") or v4.get("t_range_s")
    out["impact"] = {"t_range_s": win, "text": f"between {win[0]:.2f} s and {win[1]:.2f} s into the video"} if win else None
    reg = (replay.get("contact_window") or {}).get("region")
    if reg:
        x, y = reg["road_xy_m"]
        cam = replay.get("camera")
        px = project(cam, x, y)
        wh = (cam or {}).get("image_wh")
        place = where_in_picture(px, wh)
        out["contact"] = {"road_xy_m": [x, y], "radius_m": reg.get("radius_m"), "image_px": px, "picture_region": place,
                          "text": (f"within about {reg.get('radius_m', 0):.1f} m of the marked point"
                                   + (f", in the {place}" if place else "") + " (marked on the diagrams)")}
    else:
        out["contact"] = None
    out["speeds"] = speed_rows(case, tri, identity, lim_mps)
    out["reconstructed"] = True
    return out
