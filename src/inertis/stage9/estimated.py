"""Stage 9 v5 P2: physics that degrades gracefully. No fault or liability anywhere.

Used when Stage 8 reports an event but the contact window / motion test is untestable (no measured contact).
Per vehicle of the pair: pre-impact velocity from its ground track `pre_s` before the contact window, post-impact
velocity from `post_s` after it (least-squares line per axis; range = estimate +- k_sigma standard errors), widened by
the calibration scale range and by the largest frame interval in the window (relative error gap / span). Closing
speed (pre) and delta-v (post - pre) ranges follow from those. A side with < min_samples points is reported as
"insufficient input quality" instead of a number. Masses from physics.yaml mass_range_kg (van -> car upstream).
The momentum check is a FLAG only (it never hides a number). Every output: flag ESTIMATED, confidence 'low'.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Sequence

import numpy as np

FLAG = "ESTIMATED: contact not measured; ranges widened"
INSUFF = "insufficient input quality"


def _ground_points(ix: Any, tid: int, gmap: Any, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
    fr = [f for f in sorted(ix.by_t.get(tid, {})) if t0 <= ix.times[f] <= t1]
    if not fr:
        return np.zeros(0), np.zeros((0, 2))
    px = np.array([[(ix.by_t[tid][f].box_xyxy[0] + ix.by_t[tid][f].box_xyxy[2]) / 2, ix.by_t[tid][f].box_xyxy[3]] for f in fr])
    return np.array([ix.times[f] for f in fr]), np.asarray(gmap.project(px), float).reshape(-1, 2)


def fit_velocity(t: np.ndarray, xy: np.ndarray, min_samples: int) -> dict[str, Any] | None:
    """LS line per axis. Returns velocity (m/s), its standard error per axis, n, span, largest gap; None if too few."""
    if len(t) < min_samples or float(t.max() - t.min()) <= 0:
        return None
    A = np.vstack([t - t.mean(), np.ones_like(t)]).T
    v, se = np.zeros(2), np.zeros(2)
    for k in range(2):
        coef, *_ = np.linalg.lstsq(A, xy[:, k], rcond=None)
        r = xy[:, k] - A @ coef
        dof = max(1, len(t) - 2)
        s2 = float(r @ r) / dof
        v[k] = coef[0]
        se[k] = math.sqrt(s2 / float(((t - t.mean()) ** 2).sum()))
    gaps = np.diff(np.sort(t))
    return {"v": v, "se": se, "n": int(len(t)), "span_s": float(t.max() - t.min()), "max_gap_s": float(gaps.max()) if len(gaps) else 0.0}


def _range(nominal: float, sigma: float, k: float, scale: Sequence[float], gap_rel: float, nonneg: bool = True) -> list[float]:
    lo, hi = nominal - k * sigma, nominal + k * sigma
    lo, hi = lo * float(scale[0]) * (1 - gap_rel), hi * float(scale[1]) * (1 + gap_rel)
    if nonneg:
        lo = max(0.0, lo)
    return [round(lo, 2), round(hi, 2)]


def _norm_sigma(v: np.ndarray, se: np.ndarray) -> tuple[float, float]:
    n = float(np.hypot(*v))
    s = float(np.hypot(*se)) if n < 1e-9 else float(math.sqrt(((v[0] * se[0]) ** 2 + (v[1] * se[1]) ** 2)) / n)
    return n, s


def _kmh(r: list[float] | None) -> list[float] | None:
    return None if r is None else [round(r[0] * 3.6, 1), round(r[1] * 3.6, 1)]


def estimate_event(ix: Any, pair: Sequence[int], t_cs: float, t_ce: float, gmap: Any, phys: dict[str, Any],
                   post_ids: Sequence[int] | None = None) -> dict[str, Any]:
    est = phys["stage9"]["estimated"]
    k = float(phys["stage9"]["k_sigma"])
    lo_s, hi_s, nmin = float(est["side_min_s"]), float(est["side_max_s"]), int(est["min_samples"])
    scale = list(gmap.scale_range)
    post_ids = list(post_ids or pair)
    veh: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    for i, tid in enumerate(pair):
        dets = ix.by_t.get(tid, {})
        cls = Counter(d.cls_name for d in dets.values()).most_common(1)[0][0] if dets else None
        mr = phys["mass_range_kg"].get(cls)
        pre = fit_velocity(*_ground_points(ix, tid, gmap, t_cs - hi_s, t_cs - lo_s), nmin)
        pid = post_ids[i] if i < len(post_ids) else tid
        post = fit_velocity(*_ground_points(ix, pid, gmap, t_ce + lo_s, t_ce + hi_s), nmin)
        out: dict[str, Any] = {"track_id": int(tid), "post_track_id": int(pid), "class": cls, "mass_range_kg": mr}
        for side, f in (("pre", pre), ("post", post)):
            if f is None:
                out[f"{side}_speed_mps"] = INSUFF
                out[f"{side}_note"] = f"< {nmin} track samples {lo_s}-{hi_s} s {'before' if side == 'pre' else 'after'} the contact window"
            else:
                n, s = _norm_sigma(f["v"], f["se"])
                rel = f["max_gap_s"] / f["span_s"] if f["span_s"] > 0 else 0.0
                r = _range(n, s, k, scale, rel)
                out[f"{side}_speed_mps"] = r
                out[f"{side}_speed_kmh"] = _kmh(r)
                out[f"{side}_samples"] = f["n"]
                out[f"{side}_heading_deg"] = round(math.degrees(math.atan2(f["v"][1], f["v"][0])), 1)
        if pre is not None and post is not None:
            dv = post["v"] - pre["v"]
            n, s = _norm_sigma(dv, np.hypot(pre["se"], post["se"]))
            rel = max(pre["max_gap_s"] / pre["span_s"], post["max_gap_s"] / post["span_s"])
            out["delta_v_mps"] = _range(n, s, k, scale, rel)
            out["delta_v_kmh"] = _kmh(out["delta_v_mps"])
        else:
            out["delta_v_mps"] = INSUFF
        veh.append(out)
        fits.append({"pre": pre, "post": post, "mass": mr})
    res: dict[str, Any] = {"status": "estimated", "confidence": "low", "flags": [FLAG], "vehicles": veh,
                           "window_s": {"pre": [round(t_cs - hi_s, 3), round(t_cs - lo_s, 3)],
                                        "post": [round(t_ce + lo_s, 3), round(t_ce + hi_s, 3)]},
                           "calibration_scale_range": scale, "k_sigma": k}
    a, b = fits
    if a["pre"] is not None and b["pre"] is not None:
        d = a["pre"]["v"] - b["pre"]["v"]
        n, s = _norm_sigma(d, np.hypot(a["pre"]["se"], b["pre"]["se"]))
        rel = max(a["pre"]["max_gap_s"] / a["pre"]["span_s"], b["pre"]["max_gap_s"] / b["pre"]["span_s"])
        res["closing_speed_mps"] = _range(n, s, k, scale, rel)
        res["closing_speed_kmh"] = _kmh(res["closing_speed_mps"])
    else:
        res["closing_speed_mps"] = INSUFF
    res["momentum_check"] = momentum_flag(fits, phys)
    res["flags"].append(f"momentum check: {res['momentum_check']['result']} (flag only, numbers kept)")
    return res


def momentum_flag(fits: list[dict[str, Any]], phys: dict[str, Any]) -> dict[str, Any]:
    """Is m_a dv_a + m_b dv_b = 0 possible for some mass pair in the ranges (chi2 over the grid)? Flag only."""
    if any(f["pre"] is None or f["post"] is None or not f["mass"] for f in fits):
        return {"result": "untestable", "reason": "a side of a vehicle has too few samples or no mass range"}
    s9 = phys["stage9"]
    dv = [f["post"]["v"] - f["pre"]["v"] for f in fits]
    var = [np.hypot(f["pre"]["se"], f["post"]["se"]) ** 2 for f in fits]
    best = math.inf
    for ma in np.linspace(*fits[0]["mass"], int(s9["mass_ratio_grid_n"])):
        for mb in np.linspace(*fits[1]["mass"], 11):
            r = ma * dv[0] + mb * dv[1]
            v = ma ** 2 * var[0] + mb ** 2 * var[1]
            chi2 = float(np.sum(r ** 2 / np.maximum(v, 1e-9)))
            best = min(best, chi2)
    ok = best <= float(s9["momentum_chi2_max"])
    return {"result": "consistent" if ok else "inconsistent", "chi2_min": round(best, 2), "chi2_max": float(s9["momentum_chi2_max"])}
