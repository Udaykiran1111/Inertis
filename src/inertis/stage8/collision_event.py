"""collision_event.json writer. Metric mode only.

Confidence is CATEGORICAL from the checks (never a probability): count failed + untestable checks;
high if <= confidence.high_min_failed, medium if <= confidence.medium_max_failed, else low (config/physics.yaml
stage9.confidence, ASSUMPTION mapping). The friction-ceiling test and the tiebreak score are not computed by
the contact-window Stage 8: they are null with a reason.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from inertis.geometry.ground import GroundMap
from inertis.stage8.motion import POSSIBLE

CEILING_REASON = ("friction-ceiling test not computed: the contact-window Stage 8 (decisions 8.1, 12, H) replaced "
                  "the z-score + ceiling path")
TIEBREAK_REASON = "tiebreak score not computed (no tiebreaker stage built)"


def checks_of(cand: dict[str, Any]) -> dict[str, bool | None]:
    veh = cand["motion"]["vehicles"]
    tol = cand["motion"]["direction_tol_deg"]
    changed = [v for v in veh if v["significant"]]
    mom = [v.get("momentum_ok") if v.get("momentum_testable") else None for v in changed]
    return {
        "persistent_significant_change": any(v["persistent"] for v in changed),
        "direction": bool(changed) and all(v["direction_angle_deg"] <= tol for v in changed),
        "momentum": None if any(x is None for x in mom) else all(mom),
        "step_inside_window": all(v.get("step_ok", True) for v in changed),
        "two_sided_change": len(changed) == 2,
        "identity_resolved": (cand.get("identity") or {}).get("status") == "resolved",
        "ceiling_test": None,
    }


def confidence_of(checks: dict[str, bool | None], ccfg: dict[str, Any]) -> str:
    bad = sum(1 for v in checks.values() if v is not True)
    if bad <= int(ccfg["high_min_failed"]):
        return "high"
    if bad <= int(ccfg["medium_max_failed"]):
        return "medium"
    return "low"


def build_collision_event(clip: str, event: dict[str, Any], cand: dict[str, Any], gmap: GroundMap,
                          phys: dict[str, Any]) -> dict[str, Any]:
    if cand["motion"].get("units") != "m":
        raise ValueError("collision_event.json is written only in metric mode (decision E)")
    fp = cand["motion"]["fits"]["pre"]
    p0, p1 = np.asarray(fp[0]["p"]), np.asarray(fp[1]["p"])
    sd = float(np.sqrt(max(np.max(fp[0]["var_p"]), np.max(fp[1]["var_p"]))))
    k = float(phys["stage9"]["k_sigma"])
    r = cand["contact_rect_px"]
    checks = checks_of(cand)
    return {"clip_id": clip, "pair": [int(x) for x in event["pair"]], "t_range_s": [float(x) for x in event["t_range_s"]],
            "location": {"road_xy_m": ((p0 + p1) / 2).tolist(),
                         "region_radius_m": float((np.linalg.norm(p1 - p0) / 2 + k * sd) * float(gmap.scale_range[1])),
                         "pixel_xy": [float((r[0] + r[2]) / 2), float((r[1] + r[3]) / 2)]},
            "z_scores": {str(t): float(v) for t, v in event["z_scores"].items()},
            "ceiling_test": None, "tiebreak_score": None,
            "confidence": confidence_of(checks, phys["stage9"]["confidence"]),
            "evidence": event.get("evidence", POSSIBLE if "one-sided evidence" in event["flags"] else "collision detected"),
            "checks": checks,
            "null_reasons": {"ceiling_test": CEILING_REASON, "tiebreak_score": TIEBREAK_REASON},
            "flags": list(event["flags"]) + list(gmap.flags)}
