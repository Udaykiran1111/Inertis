"""Stage 8 v2: rank candidate contact episodes with a small learned model instead of hard gates.

Candidates: every contact episode of every vehicle-track pair (step 1: touch criterion + all episodes).
Features (all normalised: speeds in body lengths per second, gaps by the smaller box diagonal, sizes by the frame
diagonal; no raw pixel thresholds) describe the pair around the episode start t0: gap/overlap, closing speed,
speed and heading change of each vehicle, persistence of contact, tracks starting or ending near t0, data coverage.
Model: L2 logistic regression (numpy/scipy), trained OFFLINE on the sim TRAIN split only (inertis_research.ranker.train_pair_ranker).
Clip verdict: top-scoring episode; score >= threshold -> event; the momentum / direction / step checks of the v1
motion test become flags and confidence ("collision detected" only if that test passes, else "possible collision").
"""
from __future__ import annotations

import json
import math
from collections import Counter
import pathlib
from typing import Any, Iterable, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.stage8.contact import INSUFFICIENT, TrackIndex, centre, diag, edge_gap, evaluate_pair, find_candidates, iou
from inertis.stage8.motion import COLLISION, NO_COLLISION, POSSIBLE, assess_motion

NO_COLLISION_EVALUABLE = "no collision among evaluable pairs"
UNSUPPORTED = "unsupported vehicle type"
FEATURES = ["gap_min", "iou_max", "contact_frac", "contact_frac_after", "closing_pre", "closing_post", "closing_drop",
            "dv_max", "dv_min", "speed_pre_max", "speed_pre_min", "speed_post_max", "speed_post_min", "rel_drop_max",
            "heading_chg_max", "born_near", "ends_near", "cover_pre_min", "cover_post_min", "log_size", "size_ratio",
            "missing_pre", "missing_post", "touched", "log_gap", "t_dv_max", "t_dv_min", "t_rel_drop", "t_closing_pre",
            "t_speed_post_max", "t_heading_chg",
            # v3: features that need no pre-contact coverage
            "pre_frames_min", "pre_frames_max", "born_at_contact", "post_heading_chg_max", "sep_post", "gap_post_end",
            "t_speed_post_min", "t_post_heading_chg", "t_sep_post", "t_born_at_contact", "t_pre_missing"]


def _fit_v(ts: np.ndarray, xy: np.ndarray, min_pts: int) -> np.ndarray | None:
    if len(ts) < min_pts or ts[-1] - ts[0] <= 0:
        return None
    tc = ts - ts.mean()
    return (tc[:, None] * (xy - xy.mean(0))).sum(0) / (tc ** 2).sum()


def _series(ix: TrackIndex, tid: int, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    fr = [f for f in ix.track_frames(tid) if lo <= ix.times[f] < hi]
    ts = np.array([ix.times[f] for f in fr])
    xy = np.array([centre(ix.by_t[tid][f].box_xyxy) for f in fr]).reshape(-1, 2)
    return ts, xy


def body_length(ix: TrackIndex, tid: int) -> float:
    return float(np.median([diag(d.box_xyxy) for d in ix.by_t[tid].values()]))


def pair_features(ix: TrackIndex, a: int, b: int, fcs: int, frame_diag: float, rc: dict[str, Any]) -> dict[str, float]:
    t0 = ix.times[fcs]
    pre_s, post_lo, post_hi, cw = float(rc["pre_s"]), float(rc["post_start_s"]), float(rc["post_end_s"]), float(rc["contact_s"])
    mp = int(rc["min_fit_points"])
    bl = {t: body_length(ix, t) for t in (a, b)}
    blp = 0.5 * (bl[a] + bl[b])
    fps = max(1.0, (len(ix.frames) - 1) / max(1e-6, ix.times[ix.frames[-1]] - ix.times[ix.frames[0]]))
    f: dict[str, float] = {}
    co = [g for g in ix.frames if t0 <= ix.times[g] < t0 + cw and g in ix.by_t[a] and g in ix.by_t[b]]
    gaps = [edge_gap(ix.by_t[a][g].box_xyxy, ix.by_t[b][g].box_xyxy) for g in co]
    f["gap_min"] = min(min(gaps), 3.0) if gaps else 3.0
    f["iou_max"] = max((iou(ix.by_t[a][g].box_xyxy, ix.by_t[b][g].box_xyxy) for g in co), default=0.0)
    touch = float(rc["touch_gap_frac"])
    f["contact_frac"] = (sum(x <= touch for x in gaps) / len(gaps)) if gaps else 0.0
    co2 = [g for g in ix.frames if t0 + cw <= ix.times[g] < t0 + 2 * cw and g in ix.by_t[a] and g in ix.by_t[b]]
    g2 = [edge_gap(ix.by_t[a][g].box_xyxy, ix.by_t[b][g].box_xyxy) for g in co2]
    f["contact_frac_after"] = (sum(x <= touch for x in g2) / len(g2)) if g2 else 0.0

    def dist_rate(lo: float, hi: float) -> float | None:
        fr = [g for g in ix.frames if lo <= ix.times[g] < hi and g in ix.by_t[a] and g in ix.by_t[b]]
        if len(fr) < mp:
            return None
        ts = np.array([ix.times[g] for g in fr])
        d = np.array([[np.linalg.norm(centre(ix.by_t[a][g].box_xyxy) - centre(ix.by_t[b][g].box_xyxy)), 0.0] for g in fr])
        v = _fit_v(ts, d, mp)
        return None if v is None else -float(v[0]) / blp
    cp, cq = dist_rate(t0 - pre_s, t0), dist_rate(t0 + post_lo, t0 + post_hi)
    f["closing_pre"] = cp if cp is not None else 0.0
    f["closing_post"] = cq if cq is not None else 0.0
    f["closing_drop"] = (cp - cq) if (cp is not None and cq is not None) else 0.0
    sp_pre, sp_post, dv, hc, cov_pre, cov_post = [], [], [], [], [], []
    miss_pre = miss_post = 0.0
    for t in (a, b):
        ts, xy = _series(ix, t, t0 - pre_s, t0)
        tq, xq = _series(ix, t, t0 + post_lo, t0 + post_hi)
        cov_pre.append(min(1.0, len(ts) / (pre_s * fps)))
        cov_post.append(min(1.0, len(tq) / ((post_hi - post_lo) * fps)))
        v0, v1 = _fit_v(ts, xy, mp), _fit_v(tq, xq, mp)
        if v0 is None:
            miss_pre = 1.0
        if v1 is None:
            miss_post = 1.0
        s0 = float(np.linalg.norm(v0)) / bl[t] if v0 is not None else 0.0
        s1 = float(np.linalg.norm(v1)) / bl[t] if v1 is not None else 0.0
        sp_pre.append(s0)
        sp_post.append(s1)
        if v0 is not None and v1 is not None:
            dv.append(float(np.linalg.norm(v1 - v0)) / bl[t])
            vmin = float(rc["heading_min_speed_bl"])
            if s0 > vmin and s1 > vmin:
                cosang = float(np.dot(v0, v1) / (np.linalg.norm(v0) * np.linalg.norm(v1)))
                hc.append(math.degrees(math.acos(max(-1.0, min(1.0, cosang)))) / 180.0)
        else:
            dv.append(0.0)
    f["dv_max"], f["dv_min"] = max(dv), min(dv)
    f["speed_pre_max"], f["speed_pre_min"] = max(sp_pre), min(sp_pre)
    f["speed_post_max"], f["speed_post_min"] = max(sp_post), min(sp_post)
    f["rel_drop_max"] = max((s0 - s1) / (s0 + float(rc["speed_eps_bl"])) for s0, s1 in zip(sp_pre, sp_post))
    f["heading_chg_max"] = max(hc, default=0.0)
    near = float(rc["birth_end_near_s"])
    f["born_near"] = float(any(abs(ix.times[ix.track_frames(t)[0]] - t0) <= near for t in (a, b)))
    f["ends_near"] = float(any(0.0 <= ix.times[ix.track_frames(t)[-1]] - t0 <= near for t in (a, b)))
    f["cover_pre_min"], f["cover_post_min"] = min(cov_pre), min(cov_post)
    f["log_size"] = math.log(max(1e-4, min(bl.values()) / frame_diag))
    f["size_ratio"] = min(bl.values()) / max(bl.values())
    f["missing_pre"], f["missing_post"] = miss_pre, miss_post
    # contact indicator and its interactions (TRAIN: 96 % of positive episodes touch, 24 % of negatives)
    tch = float(f["gap_min"] <= touch)
    f["touched"], f["log_gap"] = tch, math.log(f["gap_min"] + float(rc["log_gap_eps"]))
    f["t_dv_max"], f["t_dv_min"], f["t_rel_drop"] = tch * f["dv_max"], tch * f["dv_min"], tch * f["rel_drop_max"]
    f["t_closing_pre"], f["t_speed_post_max"] = tch * f["closing_pre"], tch * f["speed_post_max"]
    f["t_heading_chg"] = tch * f["heading_chg_max"]
    # post-contact-only features (one vehicle may appear only at / just before contact)
    f["pre_frames_min"], f["pre_frames_max"] = min(cov_pre), max(cov_pre)          # coverage fraction, 0 if missing
    bac = float(rc["born_at_contact_s"])
    f["born_at_contact"] = float(any(-bac <= ix.times[ix.track_frames(t)[0]] - t0 <= bac for t in (a, b)))
    ph = []
    for t in (a, b):
        mid = t0 + 0.5 * (post_lo + post_hi)
        ta, xa = _series(ix, t, t0 + post_lo, mid)
        tb, xb = _series(ix, t, mid, t0 + post_hi)
        va, vb = _fit_v(ta, xa, mp), _fit_v(tb, xb, mp)
        vmin = float(rc["heading_min_speed_bl"]) * bl[t]
        if va is not None and vb is not None and np.linalg.norm(va) > vmin and np.linalg.norm(vb) > vmin:
            ca = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)))
            ph.append(math.degrees(math.acos(max(-1.0, min(1.0, ca)))) / 180.0)
    f["post_heading_chg_max"] = max(ph, default=0.0)
    f["sep_post"] = -cq if cq is not None else 0.0                                   # separation speed after (BL/s)
    fe = [g for g in ix.frames if t0 + post_lo <= ix.times[g] < t0 + post_hi and g in ix.by_t[a] and g in ix.by_t[b]]
    f["gap_post_end"] = min(edge_gap(ix.by_t[a][fe[-1]].box_xyxy, ix.by_t[b][fe[-1]].box_xyxy), 3.0) if fe else 3.0
    f["t_speed_post_min"], f["t_post_heading_chg"] = tch * f["speed_post_min"], tch * f["post_heading_chg_max"]
    f["t_sep_post"], f["t_born_at_contact"] = tch * f["sep_post"], tch * f["born_at_contact"]
    f["t_pre_missing"] = tch * f["missing_pre"]
    return f


# ---------------------------------------------------------------- model (L2 logistic regression)
def fit_logreg(X: np.ndarray, y: np.ndarray, w: np.ndarray, l2: float) -> dict[str, Any]:
    from scipy.optimize import minimize
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    Z1 = np.hstack([Z, np.ones((len(Z), 1))])

    def loss(beta: np.ndarray) -> tuple[float, np.ndarray]:
        z = Z1 @ beta
        p = 1.0 / (1.0 + np.exp(-z))
        ll = (w * (y * np.logaddexp(0, -z) + (1 - y) * np.logaddexp(0, z))).sum()
        reg = 0.5 * l2 * (beta[:-1] ** 2).sum()
        g = Z1.T @ (w * (p - y)) + np.r_[l2 * beta[:-1], 0.0]
        return float(ll + reg), g
    r = minimize(loss, np.zeros(Z1.shape[1]), jac=True, method="L-BFGS-B")
    return {"mu": mu.tolist(), "sd": sd.tolist(), "beta": r.x.tolist(), "converged": bool(r.success)}


def predict(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    Z = (X - np.array(model["mu"])) / np.array(model["sd"])
    z = Z @ np.array(model["beta"][:-1]) + model["beta"][-1]
    return 1.0 / (1.0 + np.exp(-z))


def load_ranker(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_table(ix: TrackIndex, phys: dict[str, Any], frame_diag: float) -> list[dict[str, Any]]:
    c, rc = phys["stage8"]["contact"], phys["stage8"]["rank"]
    out = []
    for a, b, f, why in find_candidates(ix, c, None):
        out.append({"pair": [a, b], "frame": f, "t0": ix.times[f], "criterion": why,
                    "features": pair_features(ix, a, b, f, frame_diag, {**rc, "touch_gap_frac": c["touch_gap_frac"]})})
    return out


def rank_stage8(dets: Iterable[Detection], phys: dict[str, Any], vehicle_classes: set[str], frame_wh: Sequence[float],
                ranker: dict[str, Any], model_key: str = "full", video_path: str | None = None,
                frame_times: dict[int, float] | None = None, gmap: Any = None) -> dict[str, Any]:
    """v2 clip verdict. model_key selects the full model or an out-of-fold model (evaluation on TRAIN videos)."""
    s8 = phys["stage8"]
    ix = TrackIndex.build(dets, vehicle_classes, frame_times)
    fd = float(math.hypot(*frame_wh))
    cands = candidate_table(ix, phys, fd)
    res: dict[str, Any] = {"mode": "whole_clip", "units": "px (features normalised)", "stage8_version": "v2 ranker",
                           "n_candidates": len(cands), "model_key": model_key}
    if not cands:
        res.update(status=NO_COLLISION_EVALUABLE, status_text="no collision among evaluable pairs, 0 candidates",
                   n_evaluable=0, n_not_evaluable=0, candidates=[])
        return res
    X = np.array([[x["features"][k] for k in ranker["features"]] for x in cands])
    sc = predict(ranker["models"][model_key], X)
    for x, s in zip(cands, sc):
        x["score"] = float(s)
    cands.sort(key=lambda x: -x["score"])
    top = cands[0]
    thr = float(ranker["threshold"])
    res.update(n_evaluable=len(cands), n_not_evaluable=0, threshold=thr, top_score=top["score"])
    if top["score"] < thr:
        res.update(status=NO_COLLISION_EVALUABLE,
                   status_text=f"no collision among evaluable pairs (top score {top['score']:.3f} < {thr:.3f})")
        res["candidates"] = [{k: v for k, v in x.items() if k != "features"} for x in cands[:10]]
        return res
    a, b = top["pair"]
    cr = evaluate_pair(ix, a, b, top["frame"], top["criterion"], s8["contact"], s8["classes"], phys["mass_range_kg"])
    flags: list[str] = list(cr.get("flags", []))
    checks: dict[str, Any] = {"contact_window": cr["status"]}
    motion_status = None
    if cr["status"] == "pass":
        mot = assess_motion(ix, cr, s8["motion"], s8["ground_point"], None, gmap)
        cr["motion"] = mot
        motion_status = mot["status"]
        checks.update(motion_test=mot["status"], motion_reasons=mot["reasons"])
        rng = cr["impact_time_range_s"]
        if any(s["unsupported"] for s in cr["pre"]):
            res.update(status=UNSUPPORTED, unsupported_pair={"pair": [a, b]})
            res["candidates"] = [{k: v for k, v in x.items() if k != "features"} for x in cands[:10]]
            return res
    else:
        checks["contact_window_reasons"] = cr.get("fail_reasons")
        # contact window not testable: impact time from the episode (first frame of the closest approach)
        m = int(s8["contact"]["impact_margin_frames"])
        cw = float(s8["rank"]["contact_s"])
        fr = [g for g in ix.frames if top["t0"] <= ix.times[g] < top["t0"] + cw and g in ix.by_t[a] and g in ix.by_t[b]]
        gm = min(fr, key=lambda g: (edge_gap(ix.by_t[a][g].box_xyxy, ix.by_t[b][g].box_xyxy), g)) if fr else top["frame"]
        pos = {g: k for k, g in enumerate(ix.frames)}
        rng = [ix.times[ix.frames[max(0, pos[top["frame"]] - m)]], ix.times[ix.frames[min(len(ix.frames) - 1, pos[gm] + m)]]]
        flags.append("motion checks untestable (contact window insufficient)")
        two_wheel = set(s8["rank"]["two_wheeler_classes"])
        if any(Counter(d.cls_name for d in ix.by_t[t].values()).most_common(1)[0][0] in two_wheel for t in (a, b)):
            res.update(status=UNSUPPORTED, unsupported_pair={"pair": [a, b]})
            res["candidates"] = [{k: v for k, v in x.items() if k != "features"} for x in cands[:10]]
            return res
    # v3 step 2: the ranker never overrides the motion test. Motion test 'collision' -> collision (high);
    # 'possible' -> possible (medium); 'no collision' -> capped at possible (low); untestable -> possible (low)
    status = COLLISION if motion_status == COLLISION else POSSIBLE
    confidence = {COLLISION: "high", POSSIBLE: "medium"}.get(motion_status, "low")
    if motion_status not in (COLLISION, None):
        flags.append(f"motion test: {motion_status}")
    if motion_status == NO_COLLISION:
        flags.append("ranker accepted, motion test says no collision: capped at possible collision (low confidence)")
    if cr["status"] == "pass":
        cr["verdict"] = status
        res["event_candidate"] = cr
    zs = ({str(t): v["z"] for t, v in zip([a, b], cr["motion"]["vehicles"])} if cr["status"] == "pass" else {})
    res.update(status=status, event={"pair": [a, b], "evidence": status, "score": top["score"], "t_range_s": rng,
                                     "confidence": confidence, "z_scores": zs,
                                     "contact_start_s": top["t0"], "criterion": top["criterion"], "flags": flags,
                                     "checks": checks, "post_bodies": cr.get("post_bodies")})
    res["candidates"] = [{k: v for k, v in x.items() if k != "features"} for x in cands[:10]]
    return res
