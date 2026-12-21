"""Motion change that the tracker
does not explain.

For a candidate whose contact window passed (contact.py), fit constant velocity (constant acceleration
when N >= ca_min_n, decision 8.1 step 5) on the clean frames before t_cs (pre bodies a, b) and after t_ce
(post bodies s1, s2). Pixel mode: speeds normalised by body length (BL = median box diagonal). Metric mode
(a GroundMap from Stage 1d-auto or a manual override): road-plane metres, thresholds in m/s.
1. Both assignments (a->s1, b->s2) and (a->s2, b->s1); keep the one with the SMALLEST total change
   (an ID swap alone then shows no change).
2. Change per vehicle: |dv| lower bound (|dv| - k sigma) > dv_min, or heading change lower bound > dtheta_min.
3. Persistence: post positions leave the pre-contact extrapolation (Mahalanobis > k) for >= k_persist
   consecutive clean frames.
4. Occlusion: if BOTH vehicles' first post positions continue the pre extrapolation (within k sigma and
   occlusion_tol BL) AND neither shows a significant change, the event is a pass-by: no collision.
5. Direction (amendment b): a changed vehicle's dv must point away from the other vehicle, within direction_tol.
6. Momentum: see momentum_consistency(). Applied under the identity-cue assignment when the cues
   resolve, else under the min-change assignment.
7. Step: a changed vehicle's |dv| lower bound must exceed the gradual velocity drift seen
   inside its own fit windows (|a_pre| x pre span + |a_post| x post span, constant-acceleration fits only), i.e. the
   change is a step inside the contact window, not a trend (hard braking, slow turn).
Collision only if 2+3 hold for at least one vehicle, 5, 6 and 7 hold for every changed vehicle, and 4 does not.
Decision P: if a changed vehicle's momentum counterpart is too noisy to test (expected change not above the other's
noise) and the other vehicle shows no significant change, the verdict is "possible collision (one-sided evidence)".
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.geometry.ground import GroundMap
from inertis.stage8.contact import TrackIndex, diag
from inertis.traj.build import ground_point

COLLISION = "collision detected"
NO_COLLISION = "no two-vehicle collision detected"
POSSIBLE = "possible collision (one-sided evidence)"


def fit_cv(t: np.ndarray, xy: np.ndarray, sig: np.ndarray, t_ref: float, order: int = 1) -> dict[str, Any]:
    """Weighted LS polynomial fit per axis in (t - t_ref): order 1 = constant velocity, 2 = constant
    acceleration (decision 8.1 step 5: only when N >= ca_min_n). Returns position and velocity at t_ref.
    Covariance scaled by max(1, reduced chi2) when there are spare degrees of freedom."""
    tt = np.asarray(t, float) - t_ref
    w = 1.0 / np.maximum(np.asarray(sig, float) ** 2, 1e-9)
    A = np.vander(tt, order + 1, increasing=True)
    cov0 = np.linalg.pinv((A.T * w) @ A)
    p, v, cp, cv = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2)
    acc, ca = np.zeros(2), np.zeros(2)
    for k in range(2):
        beta = cov0 @ ((A.T * w) @ xy[:, k])
        res = xy[:, k] - A @ beta
        dof = len(tt) - (order + 1)
        s2 = max(1.0, float(np.sum(w * res ** 2)) / dof) if dof > 0 else 1.0
        p[k], v[k] = beta[0], beta[1]
        cp[k], cv[k] = cov0[0, 0] * s2, cov0[1, 1] * s2
        if order >= 2:
            acc[k], ca[k] = 2.0 * beta[2], 4.0 * cov0[2, 2] * s2
    return {"p": p, "v": v, "var_p": cp, "var_v": cv, "a": acc, "var_a": ca, "t_ref": t_ref, "n": len(tt),
            "order": order, "span": float(np.ptp(tt)) if len(tt) else 0.0}


def _body(ix: TrackIndex, tid: int, frames: Sequence[int], t_ref: float, mcfg: dict[str, Any],
          mode: str, gmap: GroundMap | None = None) -> dict[str, Any]:
    dets: list[Detection] = [ix.by_t[tid][f] for f in frames]
    t = np.array([ix.times[f] for f in frames])
    xy = np.array([ground_point(d.box_xyxy, mode) for d in dets])
    h = np.array([d.box_xyxy[3] - d.box_xyxy[1] for d in dets])
    sig = float(mcfg["pos_sigma_frac_h"]) * h
    bl = np.array([diag(d.box_xyxy) for d in dets])
    if gmap is not None:                      # metres: sigma and body length through the local map scale
        sc = gmap.local_scale(xy)
        xy, sig, bl = gmap.project(xy), sig * sc, bl * sc
    order = 2 if len(frames) >= int(mcfg["ca_min_n"]) else 1
    fit = fit_cv(t, xy, sig, t_ref, order)
    fit.update(t=t, xy=xy, sig=sig, bl=float(np.median(bl)))
    return fit


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 180.0
    return float(np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0))))


def _vehicle(pre: dict[str, Any], post: dict[str, Any], m: dict[str, Any], metric: bool) -> dict[str, Any]:
    """Change of one vehicle. Pixel mode: thresholds in body lengths (BL/s); metric mode: m/s."""
    k = float(m["k_sigma"])
    bl = 0.5 * (pre["bl"] + post["bl"])
    norm = 1.0 if metric else bl
    dv_min = float(m["dv_min_mps"]) if metric else float(m["dv_min_bl_s"])
    vmin = float(m["heading_min_speed_mps"]) if metric else float(m["heading_min_speed_bl_s"]) * bl
    dv = post["v"] - pre["v"]
    var = pre["var_v"] + post["var_v"]
    mag = float(np.linalg.norm(dv))
    u = dv / mag if mag > 0 else np.array([1.0, 0.0])
    sd = float(np.sqrt(u ** 2 @ var))
    lower = (mag - k * sd) / norm
    dth_low, dth = None, None
    sp, sq = float(np.linalg.norm(pre["v"])), float(np.linalg.norm(post["v"]))
    sdp, sdq = float(np.sqrt(np.max(pre["var_v"]))), float(np.sqrt(np.max(post["var_v"])))
    if sp - k * sdp > vmin and sq - k * sdq > vmin:
        dth = _angle_deg(pre["v"], post["v"])
        sth = float(np.degrees(np.sqrt((sdp / sp) ** 2 + (sdq / sq) ** 2)))
        dth_low = dth - k * sth
    significant = lower > dv_min or (dth_low is not None and dth_low > float(m["dtheta_min_deg"]))
    dt = post["t"] - pre["t_ref"]
    pred = pre["p"][None, :] + dt[:, None] * pre["v"][None, :]
    s2 = pre["var_p"][None, :] + (dt ** 2)[:, None] * pre["var_v"][None, :] + (post["sig"] ** 2)[:, None]
    r = post["xy"] - pred
    maha = np.sqrt(np.sum(r ** 2 / s2, axis=1))
    run = best = 0
    for e in maha > k:
        run = run + 1 if e else 0
        best = max(best, run)
    continuous = bool(maha[0] <= k and np.linalg.norm(r[0]) / bl < float(m["occlusion_tol_bl"]))
    drift = float(np.linalg.norm(pre["a"])) * pre["span"] + float(np.linalg.norm(post["a"])) * post["span"]
    step_ok = (mag - k * sd) > drift
    return {"step_ok": bool(step_ok), "drift_in_fit_windows": drift, "dv": dv.tolist(), "dv_var": var.tolist(), "dv_abs": mag, "dv_lower_abs": mag - k * sd,
            "dv_norm": mag / norm, "dv_lower_norm": lower, "z": mag / sd if sd > 0 else float("inf"),
            "dheading_deg": dth, "dheading_lower_deg": dth_low, "significant": bool(significant),
            "persist_frames": int(best), "persistent": best >= int(m["k_persist"]), "continuous": continuous,
            "bl": bl}


def momentum_consistency(veh: list[dict[str, Any]], masses: list[Sequence[float] | None], k: float) -> None:
    """Decision H. For each changed vehicle i, m_i dv_i = -m_j dv_j gives the other vehicle's expected change:
    direction -dv_i, magnitude >= |dv_i|_lower * m_i_min / m_j_max over the mass ranges (8.2 rule; an uncertain
    class widens the range, which can only make rejection rarer). Reject (momentum_ok False) only if that expected
    change is clearly above the other's noise (expected_lower > k sd_j) AND absent (observed component along the
    expected direction + k sd_j < expected_lower). No tuned threshold: k = k_sigma.
    Pixel mode: px/s of the two vehicles near the contact (approximation: same image scale for both)."""
    for i, v in enumerate(veh):
        o = veh[1 - i]
        v["momentum_ok"] = True
        v["momentum_testable"] = None
        v["momentum"] = None
        if not v["significant"] or masses[i] is None or masses[1 - i] is None:
            continue
        ratio_lo = float(masses[i][0]) / float(masses[1 - i][1])
        exp_lo = max(0.0, v["dv_lower_abs"]) * ratio_lo
        dvi = np.asarray(v["dv"])
        u = -dvi / np.linalg.norm(dvi)
        sd_j = float(np.sqrt(max(u ** 2 @ np.asarray(o["dv_var"]), 0.0)))
        obs = float(np.asarray(o["dv"]) @ u)
        above_noise = exp_lo > k * sd_j
        absent = obs + k * sd_j < exp_lo
        v["momentum_testable"] = bool(above_noise)
        v["momentum"] = {"expected_other_lower": exp_lo, "observed_other_along": obs, "other_sd": sd_j,
                         "mass_ratio_min": ratio_lo, "expected_above_noise": bool(above_noise),
                         "other_absent": bool(absent)}
        v["momentum_ok"] = not (above_noise and absent)


def motion_verdict(veh: list[dict[str, Any]], tol: float) -> tuple[str, list[str]]:
    """See the module docstring (steps 2-7, decision P)."""
    changed = [v for v in veh if v["significant"]]
    evidence = [v for v in changed if v["persistent"]]
    direction_ok = bool(changed) and all(v["direction_angle_deg"] <= tol for v in changed)
    momentum_ok = all(v.get("momentum_ok", True) for v in changed)
    step_ok = all(v.get("step_ok", True) for v in changed)
    occlusion = all(v["continuous"] and not v["significant"] for v in veh)
    reasons = []
    if not evidence:
        reasons.append("no persistent significant motion change")
    if changed and not direction_ok:
        reasons.append("velocity change not along the line between the vehicles")
    if changed and not momentum_ok:
        reasons.append("expected momentum counterpart absent in the other vehicle")
    if changed and not step_ok:
        reasons.append("velocity change is a trend, not a step inside the contact window")
    if occlusion:
        reasons.append("both paths continue through the window (occlusion pass-by)")
    if not (bool(evidence) and direction_ok and momentum_ok and step_ok and not occlusion):
        return NO_COLLISION, reasons
    two_sided = len(changed) == 2
    one_sided_untested = (not two_sided) and any(v.get("momentum_testable") is False for v in changed)
    if one_sided_untested:
        reasons.append("one-sided evidence: momentum counterpart too noisy to test")
        return POSSIBLE, reasons
    return COLLISION, reasons


def assess_motion(ix: TrackIndex, cres: dict[str, Any], m: dict[str, Any], ground_mode: str,
                  direction_tol_deg: float | None = None, gmap: GroundMap | None = None,
                  force_perm: tuple[int, int] | None = None) -> dict[str, Any]:
    """Decision 12 + H verdict for a candidate whose contact window passed."""
    metric = gmap is not None
    tol = float(m["direction_tol_deg"] if direction_tol_deg is None else direction_tol_deg)
    t_cs, t_ce = cres["contact_start"]["t"], cres["contact_end"]["t"]
    pre = [_body(ix, s["track_id"], s["frames"], t_cs, m, ground_mode, gmap) for s in cres["pre"]]
    post = [_body(ix, s["track_id"], s["frames"], t_ce, m, ground_mode, gmap) for s in cres["post"]]
    options = []
    for perm in ((0, 1), (1, 0)):
        veh = [_vehicle(pre[i], post[perm[i]], m, metric) for i in range(2)]
        options.append((sum(v["dv_norm"] for v in veh), perm, veh))
    if force_perm is not None:                 # decision O: identity resolved by the cues
        total, perm, veh = next(o for o in options if o[1] == tuple(force_perm))
    else:
        total, perm, veh = min(options, key=lambda o: o[0])
    n_ab = pre[0]["p"] - pre[1]["p"]           # from b to a, at t_cs
    masses = [s.get("mass_range_kg") for s in cres["pre"]]

    def judge(vv: list[dict[str, Any]]) -> tuple[str, list[str]]:
        for i, v in enumerate(vv):
            away = n_ab if i == 0 else -n_ab      # an impulse pushes a vehicle away from the other one
            v["direction_angle_deg"] = _angle_deg(np.array(v["dv"]), away)
            v["direction_ok"] = v["direction_angle_deg"] <= tol
        momentum_consistency(vv, masses, float(m["k_sigma"]))
        return motion_verdict(vv, tol)
    status, reasons = judge(veh)
    source = "identity cues" if force_perm is not None else "min change"
    # decision U, config flag, default OFF: if H fails under the chosen (min-change) assignment,
    # evaluate the other assignment; the event is H-consistent if at least one assignment is.
    h_reason = "expected momentum counterpart absent in the other vehicle"
    if bool(m.get("h_both_assignments", False)) and force_perm is None and status == NO_COLLISION and h_reason in reasons:
        o_total, o_perm, o_veh = next(o for o in options if o[1] != perm)
        o_status, o_reasons = judge(o_veh)
        if o_status != NO_COLLISION:
            total, perm, veh, status, reasons = o_total, o_perm, o_veh, o_status, o_reasons
            source = "other assignment (decision U)"

    def fsum(tid: int, f: dict[str, Any]) -> dict[str, Any]:
        return {"track_id": tid, "p": f["p"].tolist(), "v": f["v"].tolist(), "var_p": f["var_p"].tolist(),
                "var_v": f["var_v"].tolist(), "t_ref": f["t_ref"], "n": f["n"], "order": f["order"], "bl": f["bl"]}
    fits = {"pre": [fsum(s["track_id"], f) for s, f in zip(cres["pre"], pre)],
            "post": [fsum(s["track_id"], f) for s, f in zip(cres["post"], post)]}
    return {"status": status, "units": "m" if metric else "px", "fits": fits,
            "assignment": {str(cres["pre"][i]["track_id"]): cres["post"][perm[i]]["track_id"] for i in range(2)},
            "assignment_source": source,
            "perm": list(perm), "total_change_norm": total, "vehicles": veh, "direction_tol_deg": tol, "reasons": reasons,
            "max_z": max(v["z"] for v in veh)}
