"""Stage 8 orchestrator: candidates -> contact window -> decision 12 motion test -> decision 9 -> clip verdict.

Candidate verdicts: "collision detected", "no two-vehicle collision detected" (evaluated and rejected),
"insufficient input quality" (contact-window sides too thin: not evaluable), "unsupported vehicle type"
(decision 9, applied only to a detected collision: detection itself never uses class).
Clip verdict (decision 12 + Batch-3 decision C):
- any collision -> "collision detected" (highest z wins; "unsupported vehicle type" if that pair is two-wheeled);
- region given: >= 1 evaluable pair and all evaluable pairs rejected -> "no two-vehicle collision
  detected" (n_not_evaluable reported); no evaluable pair -> "insufficient input quality";
- no region (whole clip): >= 1 evaluable pair, all rejected -> "no collision among evaluable pairs" with
  "N not evaluable" (never a claim of absence); no evaluable pair but some insufficient -> "insufficient input
  quality"; no candidate pair at all -> "no collision among evaluable pairs" (0 evaluable, 0 not evaluable).
"""
from __future__ import annotations

from typing import Any, Iterable

from inertis.detect.yolo_track import Detection
from inertis.stage8.contact import INSUFFICIENT, CrashHint, TrackIndex, evaluate_pair, find_candidates
from inertis.geometry.ground import GroundMap
from inertis.stage8.identity import compute_hists, identity_cues
from inertis.stage8.motion import COLLISION, NO_COLLISION, POSSIBLE, assess_motion, motion_verdict

UNSUPPORTED = "unsupported vehicle type"
NO_COLLISION_EVALUABLE = "no collision among evaluable pairs"
ONE_SIDED = "one-sided evidence"


def candidate_verdict(cr: dict[str, Any], hinted: bool, tol_deg: float | None = None) -> str:
    """Verdict of one candidate. With tol_deg, the direction check is re-applied at that tolerance
    (used by the synthetic tolerance sweep; angles are stored in the motion result). `hinted` is kept for
    the call signature; decision 9 applies to detected (or possible) collisions in both modes."""
    if cr["status"] != "pass":
        return INSUFFICIENT
    mot = cr["motion"]
    if tol_deg is not None:
        status, _ = motion_verdict(mot["vehicles"], tol_deg)
    else:
        status = mot["status"]
    if status in (COLLISION, POSSIBLE) and any(s["unsupported"] for s in cr["pre"]):
        return UNSUPPORTED
    return status


def aggregate(cands: list[dict[str, Any]], hinted: bool, tol_deg: float | None = None) -> dict[str, Any]:
    """Clip verdict from candidate verdicts (rules in the module docstring; decision P: a clip whose best event
    has only one-sided evidence is "possible collision (one-sided evidence)")."""
    verdicts = [candidate_verdict(x, hinted, tol_deg) for x in cands]
    counts: dict[str, int] = {}
    for v in verdicts:
        counts[v] = counts.get(v, 0) + 1
    coll = [(x, v) for x, v in zip(cands, verdicts) if v in (COLLISION, UNSUPPORTED)]
    poss = [(x, v) for x, v in zip(cands, verdicts) if v == POSSIBLE]
    n_not = counts.get(INSUFFICIENT, 0)
    n_eval = len(cands) - n_not
    if coll or poss:
        best, status = max(coll or poss, key=lambda xv: xv[0]["motion"]["max_z"])
    else:
        best = None
        if n_eval == 0 and n_not > 0:
            status = INSUFFICIENT
        elif hinted:
            status = NO_COLLISION if n_eval > 0 else INSUFFICIENT
        else:
            status = NO_COLLISION_EVALUABLE
    out: dict[str, Any] = {"status": status, "n_evaluable": n_eval, "n_not_evaluable": n_not,
                           "verdict_counts": counts, "verdicts": verdicts}
    if status == NO_COLLISION_EVALUABLE:
        out["status_text"] = f"no collision among evaluable pairs, {n_not} not evaluable"
    if best is not None and status == UNSUPPORTED:
        out["unsupported_pair"] = {"pair": best["pair"], "classes": {str(x["track_id"]): x["dominant"] for x in best["pre"]}}
    if best is not None and status in (COLLISION, POSSIBLE):
        flags = list(best["flags"]) + ([ONE_SIDED] if status == POSSIBLE else [])
        out["event"] = {"pair": best["pair"], "post_bodies": best["post_bodies"], "evidence": status,
                        "t_range_s": best["impact_time_range_s"],
                        "contact_window_s": [best["contact_start"]["t"], best["contact_end"]["t"]],
                        "t_range_by_margin_s": best["impact_time_range_by_margin_s"],
                        "contact_rect_px": best["contact_rect_px"], "flags": flags,
                        "outputs": best["outputs"], "assignment": best["motion"]["assignment"],
                        "assignment_source": best["motion"].get("assignment_source"),
                        "z_scores": {str(t): v["z"] for t, v in zip(best["pair"], best["motion"]["vehicles"])},
                        "identity": {k: v for k, v in (best.get("identity") or {}).items() if k != "per_track"} or None}
    return out


def run_stage8(dets: Iterable[Detection], phys: dict[str, Any], vehicle_classes: set[str],
               hint: CrashHint | None = None, direction_tol_deg: float | None = None,
               frame_times: dict[int, float] | None = None, gmap: GroundMap | None = None,
               video_path: str | None = None) -> dict[str, Any]:
    """gmap: road-plane mapping (metric motion test); video_path: identity cues for every
    evaluable candidate (one video pass); decision O: when they resolve, H is applied under that assignment."""
    s8 = phys["stage8"]
    c, ccfg, m = s8["contact"], s8["classes"], s8["motion"]
    ix = TrackIndex.build(dets, vehicle_classes, frame_times)
    cands = []
    for a, b, f, why in find_candidates(ix, c, hint):
        cr = evaluate_pair(ix, a, b, f, why, c, ccfg, phys["mass_range_kg"])
        if cr["status"] == "pass":
            cr["motion"] = assess_motion(ix, cr, m, s8["ground_point"], direction_tol_deg, gmap)
        cands.append(cr)
    ev = [x for x in cands if x["status"] == "pass"]
    cache = compute_hists(ix, ev, video_path, s8["identity"]) if (video_path and ev) else None
    for x in ev:
        x["identity"] = identity_cues(ix, x, s8, video_path if cache is not None else None, cache)
        rp = x["identity"].get("resolved_perm")
        if rp is not None:
            x["motion"] = assess_motion(ix, x, m, s8["ground_point"], direction_tol_deg, gmap, tuple(rp))
    agg = aggregate(cands, hint is not None)
    for x, v in zip(cands, agg.pop("verdicts")):
        x["verdict"] = v
    return {"mode": "region_hint" if hint else "whole_clip", "units": "m" if gmap is not None else "px",
            "n_candidates": len(cands), **agg, "candidates": cands}


def strip_frames(res: dict[str, Any]) -> dict[str, Any]:
    """Drop per-frame lists before writing results (keeps outputs small)."""
    for x in res["candidates"]:
        for s in x.get("pre", []) + x.get("post", []):
            s.pop("frames", None)
    return res
