"""Stage 8 v3. Code changes only: the v2 ranker weights are unchanged.

A1 graceful input quality: Stage 1f gate findings become flags and widen the time / speed ranges; the clip is
   rejected only when the contact window has < min_side_frames usable frames before or after the contact
   (old gate behind stage8.v3.legacy_gate).
A2 time-based: every window is given in seconds; the frame counts of the contact / motion tests (k_sep, guard,
   impact margin, k_persist) are derived per clip from the median frame interval, and the per-frame area check
   becomes a rate per second. At 20 fps the derived values equal the v2 frame values (sim is unchanged).
A3 every event carries an image contact point: the box-contact geometry of the pair at the contact time
   (midpoint of the overlap, or of the gap, on each image axis).
A4 two-level verdict on the v2 ranker score: score >= v2 threshold -> "collision detected" (confidence from the
   v1 motion test; capped to low-confidence possible if that test says no collision); threshold_low <= score <
   v2 threshold -> "possible collision (low confidence)". threshold_low: inertis_research.ranker.threshold_low (sim only).
A5 competing events (best episode per pair, score >= threshold_low): physical contact first, then the largest
   motion change (dv_max, body lengths / s); the top n_report are reported, rank 1 is the scored event.
No fault or liability is computed anywhere.
"""
from __future__ import annotations

import copy
import math
from collections import Counter
from typing import Any, Iterable, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.stage8.contact import INSUFFICIENT, TrackIndex, diag, evaluate_pair
from inertis.stage8.motion import COLLISION, NO_COLLISION, POSSIBLE, assess_motion
from inertis.stage8.rank import NO_COLLISION_EVALUABLE, UNSUPPORTED, candidate_table, predict

POSSIBLE_LOW = "possible collision (low confidence)"
EVENT_STATUSES = (COLLISION, POSSIBLE, POSSIBLE_LOW)
GATE_KINDS = ("resolution", "frame interval", "duplicated frames", "conf", "blur", "no tracked vehicles")


def median_dt(ix: TrackIndex, default: float = 0.05) -> float:
    t = np.array(sorted(ix.times[f] for f in ix.frames))
    d = np.diff(t)
    d = d[d > 0]
    return float(np.median(d)) if len(d) else default


def frame_params(v3: dict[str, Any], dt: float) -> dict[str, int]:
    """A2: frame counts from seconds for a clip with median frame interval dt."""
    return {"k_sep": max(2, int(round(float(v3["sep_s"]) / dt))),
            "guard_frames": max(0, int(round(float(v3["guard_s"]) / dt))),
            "impact_margin_frames": max(1, int(round(float(v3["impact_margin_s"]) / dt))),
            "k_persist": max(1, int(round(float(v3["persist_s"]) / dt)))}


def effective_phys(phys: dict[str, Any], dt: float) -> dict[str, Any]:
    """Copy of the physics config with the v3 contact / motion settings for this clip (config files untouched)."""
    p = copy.deepcopy(phys)
    s8 = p["stage8"]
    v3, c, m = s8["v3"], s8["contact"], s8["motion"]
    fp = frame_params(v3, dt)
    c.update(n_min=int(v3["contact_n_min"]), t_min_s=float(v3["contact_t_min_s"]), k_sep=fp["k_sep"],
             guard_frames=fp["guard_frames"], impact_margin_frames=fp["impact_margin_frames"],
             area_jump_rate_per_s=float(v3["area_jump_rate_per_s"]))
    m["k_persist"] = fp["k_persist"]
    return p


def box_contact_point(a: Sequence[float], b: Sequence[float]) -> list[float]:
    """A3: per image axis, midpoint of the overlap interval of the two boxes (or of the gap between them)."""
    def axis(a0: float, a1: float, b0: float, b1: float) -> float:
        return 0.5 * (max(a0, b0) + min(a1, b1))
    return [axis(a[0], a[2], b[0], b[2]), axis(a[1], a[3], b[1], b[3])]


def _box_near(ix: TrackIndex, tid: int, t: float) -> Sequence[float]:
    f = min(ix.by_t[tid], key=lambda g: (abs(ix.times[g] - t), g))
    return ix.by_t[tid][f].box_xyxy


def contact_point(ix: TrackIndex, a: int, b: int, t: float) -> list[float]:
    return [round(v, 2) for v in box_contact_point(_box_near(ix, a, t), _box_near(ix, b, t))]


def usable_side_frames(ix: TrackIndex, pre_ids: Sequence[int], post_ids: Sequence[int], t_cs: float, t_ce: float,
                       win: float, conf_min: float) -> tuple[int, int]:
    """A1: frames with a detection (conf >= conf_min) of either body of the side within win before t_cs / after t_ce."""
    def n(ids: Sequence[int], ok: Any) -> int:
        return len({f for t in ids for f, d in ix.by_t.get(t, {}).items() if d.conf >= conf_min and ok(ix.times[f])})
    return (n(pre_ids, lambda x: t_cs - win <= x < t_cs), n(post_ids, lambda x: t_ce < x <= t_ce + win))


def quality_flags(gate: dict[str, Any] | None) -> list[str]:
    """A1: the Stage 1f gate findings, kept as flags (graceful mode)."""
    if not gate:
        return []
    return [f"input quality: {r}" for r in gate.get("reasons", [])]


def widen_time(rng: Sequence[float], ix: TrackIndex, gate: dict[str, Any] | None, qcfg: dict[str, Any] | None,
               v3: dict[str, Any], dt: float) -> tuple[list[float], list[str]]:
    """A1: widen the impact-time range for frame gaps and duplicated frames near the contact (ASSUMPTION rule)."""
    lo, hi = float(rng[0]), float(rng[1])
    notes: list[str] = []
    if not gate or not qcfg:
        return [lo, hi], notes
    w, win = v3["widen"], float(v3["side_window_s"])
    ts = np.array(sorted(ix.times[f] for f in ix.frames))
    d = np.diff(ts)
    near = (ts[1:] >= lo - win) & (ts[:-1] <= hi + win)
    g = float(d[near].max()) if near.any() else 0.0
    if g > float(qcfg["max_gap_s"]):
        e = float(w["time_gap_factor"]) * g
        lo, hi = lo - e, hi + e
        notes.append(f"impact-time range widened by {e:.3f} s each end (frame interval {g:.3f} s near the contact)")
    m = gate.get("metrics") or {}
    if m.get("duplicate_share") is not None and m["duplicate_share"] > float(qcfg["max_duplicate_share"]):
        e = float(w["duplicate_frames"]) * dt
        lo, hi = lo - e, hi + e
        notes.append(f"impact-time range widened by {e:.3f} s each end (duplicated frames)")
    return [round(max(0.0, lo), 4), round(hi, 4)], notes


def widen_speeds(obj: Any, frac: float) -> Any:
    """A1: widen every '*_mps' [lo, hi] range by frac of its end values (lo >= 0 kept for speeds)."""
    if frac <= 0:
        return obj
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k.endswith("_mps") and isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                lo, hi = float(v[0]), float(v[1])
                out[k] = [max(0.0, lo * (1 - frac)) if lo >= 0 else lo * (1 + frac), hi * (1 + frac) if hi >= 0 else hi * (1 - frac)]
            else:
                out[k] = widen_speeds(v, frac)
        return out
    if isinstance(obj, list):
        return [widen_speeds(x, frac) for x in obj]
    return obj


def _episode_range(ix: TrackIndex, x: dict[str, Any], margin: int) -> list[float]:
    pos = {f: k for k, f in enumerate(ix.frames)}
    k = pos[x["frame"]]
    return [round(ix.times[ix.frames[max(0, k - margin)]], 4), round(ix.times[ix.frames[min(len(ix.frames) - 1, k + margin)]], 4)]


def rank_stage8_v3(dets: Iterable[Detection], phys: dict[str, Any], vehicle_classes: set[str], frame_wh: Sequence[float],
                   ranker: dict[str, Any], model_key: str = "full", frame_times: dict[int, float] | None = None,
                   gmap: Any = None, gate: dict[str, Any] | None = None,
                   qcfg: dict[str, Any] | None = None, peaks: list[dict[str, float]] | None = None,
                   time_hint_s: float | None = None, windows: Sequence[Sequence[float]] | None = None,
                   merge_fn: Any = None, order_fn: Any = None) -> dict[str, Any]:
    """v3 clip verdict (A1-A5). gate: Stage 1f result (graceful mode: flags only); qcfg: pipeline quality_gate.
    peaks: v5 P1 temporal-prior peaks (stage8.temporal_prior); None or weight 0 -> exactly the v3/v4 behaviour.
    time_hint_s: v6 A3, EVALUATION ONLY (time-oracle / ASSISTED analysis; the product pipeline never passes it): only
    events whose window overlaps [hint - half_window_s, hint + half_window_s] are considered.
    v6 A2: when the ranker accepts no event, merge / vanish contact evidence (stage8.merge_vanish) may give a
    'possible collision (low confidence)'.
    v7 ablation hooks: windows = Rule 2 candidate windows
    (events must overlap one); merge_fn(ix) = Rule 1 C merge events replacing merge_vanish_events; order_fn(items,
    key_t) = Rule 3 gate + ordering of the competing events."""
    ix = TrackIndex.build(dets, vehicle_classes, frame_times)
    dt = median_dt(ix)
    pe = effective_phys(phys, dt)
    s8 = pe["stage8"]
    v3, c = s8["v3"], s8["contact"]
    fd = float(math.hypot(*frame_wh))
    cands = candidate_table(ix, pe, fd)
    qf = quality_flags(gate)
    thr_hi, thr_lo = float(ranker["threshold"]), float(v3["threshold_low"])
    res: dict[str, Any] = {"mode": "whole_clip", "units": "px (features normalised)", "stage8_version": "v3",
                           "n_candidates": len(cands), "model_key": model_key, "median_dt_s": round(dt, 5),
                           "frame_params": frame_params(phys["stage8"]["v3"], dt), "quality_flags": qf,
                           "threshold": thr_hi, "threshold_low": thr_lo, "n_not_evaluable": 0}
    hint = _hint_window(s8, time_hint_s)
    if hint is not None:
        res["time_hint"] = {"hint_s": float(time_hint_s), "window_s": hint, "note": "EVALUATION ONLY (A3)"}
    if not cands:
        res.update(status=NO_COLLISION_EVALUABLE, status_text="no collision among evaluable pairs, 0 candidates",
                   n_evaluable=0, candidates=[])
        return _merge_fallback(res, ix, frame_wh, s8, hint, qf, windows, merge_fn, order_fn)
    X = np.array([[x["features"][k] for k in ranker["features"]] for x in cands])
    for x, s in zip(cands, predict(ranker["models"][model_key], X)):
        x["score"] = float(s)
    cands.sort(key=lambda x: -x["score"])
    res.update(n_evaluable=len(cands), top_score=cands[0]["score"])
    res["candidates"] = [{k: v for k, v in x.items() if k != "features"} for x in cands[:10]]
    if hint is not None:
        m = int(c["impact_margin_frames"])
        cands = [x for x in cands if _overlaps(_episode_range(ix, x, m), hint)]
        res["n_in_hint_window"] = len(cands)
        if not cands:
            res.update(status=NO_COLLISION_EVALUABLE, status_text="no candidate inside the time-hint window")
            return _merge_fallback(res, ix, frame_wh, s8, hint, qf, windows, merge_fn, order_fn)
    if windows is not None:                                  # v7 R2: only events inside the anomaly / merge windows
        m = int(c["impact_margin_frames"])
        cands = [x for x in cands if any(_overlaps(_episode_range(ix, x, m), w) for w in windows)]
        res["n_in_v7_windows"] = len(cands)
        if not cands:
            res.update(status=NO_COLLISION_EVALUABLE, status_text="no candidate inside the v7 anomaly windows")
            return _merge_fallback(res, ix, frame_wh, s8, hint, qf, windows, merge_fn, order_fn)
    tp = s8.get("temporal_prior") or {}
    w_p = float(tp.get("weight", 0.0)) if (tp.get("enabled") and peaks) else 0.0
    if w_p > 0:                                              # v5 P1: bounded prior, ordering only
        from inertis.stage8.temporal_prior import prior_at
        for x in cands:
            x["prior"] = prior_at(float(x["t0"]), peaks, float(tp["sigma_s"]))
        res["temporal_prior"] = {"weight": w_p, "sigma_s": float(tp["sigma_s"]), "peaks": peaks}
    best: dict[tuple[int, int], dict[str, Any]] = {}
    for x in cands:                                          # best episode per pair (v5: among accepted, + prior)
        k = tuple(sorted(x["pair"]))
        if k not in best:
            best[k] = x
        elif w_p > 0 and x["score"] >= thr_lo and (best[k]["score"] < thr_lo or
                                                  x["score"] + w_p * x["prior"] > best[k]["score"] + w_p * best[k]["prior"]):
            best[k] = x
    comp = [x for x in best.values() if x["score"] >= thr_lo]
    if not comp:
        res.update(status=NO_COLLISION_EVALUABLE, status_text=(
            f"no collision among evaluable pairs (top score {cands[0]['score']:.4f} < {thr_lo:.4f})"))
        return _merge_fallback(res, ix, frame_wh, s8, hint, qf, windows, merge_fn, order_fn)
    tg = float(c["touch_gap_frac"])
    for x in comp:                                           # A5 ordering keys (objective kinematics only)
        x["physical_contact"] = bool(x["features"]["gap_min"] <= tg)
        x["motion_change_bl_s"] = float(x["features"]["dv_max"])
    comp.sort(key=lambda x: (float(not x["physical_contact"]) - w_p * x.get("prior", 0.0), -x["motion_change_bl_s"], -x["score"]))
    if order_fn is not None:                                 # v7 R3: spatial gate, proximity-only rejection, order by S
        comp = order_fn(comp, "t0")
        if not comp:
            res.update(status=NO_COLLISION_EVALUABLE, status_text="no ranker event passes the v7 Rule 3 pair gate")
            return _merge_fallback(res, ix, frame_wh, s8, hint, qf, windows, merge_fn, order_fn)
    res["n_competing"] = len(comp)
    top = comp[0]
    a, b = top["pair"]
    cr = evaluate_pair(ix, a, b, top["frame"], top["criterion"], c, s8["classes"], pe["mass_range_kg"])
    flags: list[str] = list(cr.get("flags", [])) + list(qf)
    if len(comp) > 1:
        flags.append(f"{len(comp)} competing events; primary chosen by physical contact, then largest motion change")
    checks: dict[str, Any] = {"contact_window": cr["status"]}
    t_cs = float(top["t0"])
    t_ce = float(cr["contact_end"]["t"]) if cr.get("contact_end") else t_cs
    post_ids = cr.get("post_bodies") or [a, b]
    n_pre, n_post = usable_side_frames(ix, [a, b], post_ids, t_cs, t_ce, float(v3["side_window_s"]), float(c["conf_min"]))
    res["usable_frames"] = {"pre": n_pre, "post": n_post}
    k_min = int(v3["min_side_frames"])
    if n_pre < k_min or n_post < k_min:
        res.update(status=INSUFFICIENT, status_text=(
            f"insufficient input quality: contact window has {n_pre} usable frames before and {n_post} after "
            f"(< {k_min} on a side)"), insufficient_pair={"pair": [a, b], "score": top["score"]})
        return res
    two_wheel = set(s8["rank"]["two_wheeler_classes"])
    if any(Counter(d.cls_name for d in ix.by_t[t].values()).most_common(1)[0][0] in two_wheel for t in (a, b)):
        res.update(status=UNSUPPORTED, unsupported_pair={"pair": [a, b]})
        return res
    motion_status = None
    if cr["status"] == "pass":
        if any(s["unsupported"] for s in cr["pre"]):
            res.update(status=UNSUPPORTED, unsupported_pair={"pair": [a, b]})
            return res
        mot = assess_motion(ix, cr, s8["motion"], s8["ground_point"], None, gmap)
        cr["motion"] = mot
        motion_status = mot["status"]
        checks.update(motion_test=mot["status"], motion_reasons=mot["reasons"])
    else:
        checks["contact_window_reasons"] = cr.get("fail_reasons")
        flags.append("motion checks untestable (contact window insufficient)")
    rng = cr.get("impact_time_range_s") or _episode_range(ix, top, int(c["impact_margin_frames"]))
    rng, wnotes = widen_time(rng, ix, gate, qcfg, v3, dt)
    flags += wnotes
    if top["score"] >= thr_hi and motion_status != NO_COLLISION:
        status = COLLISION
        confidence = {COLLISION: "high", POSSIBLE: "medium"}.get(motion_status, "low")
        if motion_status != COLLISION:
            flags.append(f"motion test: {motion_status or 'untestable'}")
    else:
        status, confidence = POSSIBLE_LOW, "low"
        flags.append("ranker score below the v2 threshold" if top["score"] < thr_hi else
                     "ranker accepted, motion test says no collision: low-confidence possible collision")
    px = contact_point(ix, a, b, t_cs)
    tops = []
    for i, x in enumerate(comp[:int(v3["n_report"])]):
        lvl = status if i == 0 else (COLLISION if x["score"] >= thr_hi else POSSIBLE_LOW)
        tops.append({"rank": i + 1, "pair": [int(p) for p in x["pair"]], "evidence": lvl, "ranker_score": x["score"],
                     "t_range_s": rng if i == 0 else _episode_range(ix, x, int(c["impact_margin_frames"])),
                     "pixel_xy": px if i == 0 else contact_point(ix, x["pair"][0], x["pair"][1], float(x["t0"])),
                     "physical_contact": x["physical_contact"], "motion_change_bl_s": x["motion_change_bl_s"]})
    if w_p > 0:   # kept in stage8_result.json only (collision_event top_events schema unchanged)
        res["temporal_prior"]["top_event_priors"] = [round(x.get("prior", 0.0), 4) for x in comp[:int(v3["n_report"])]]
    if cr["status"] == "pass":
        cr["verdict"] = status
        res["event_candidate"] = cr
    zs = ({str(t): v["z"] for t, v in zip([a, b], cr["motion"]["vehicles"])} if cr["status"] == "pass" else {})
    res.update(status=status, event={
        "pair": [a, b], "evidence": status, "score": top["score"], "t_range_s": rng, "confidence": confidence,
        "z_scores": zs, "contact_start_s": t_cs, "criterion": top["criterion"], "flags": flags, "checks": checks,
        "post_bodies": cr.get("post_bodies"), "contact_point_px": px,
        "contact_point_source": "box-contact geometry at the contact time", "top_events": tops,
        "speed_widen_frac": float(v3["widen"]["speed_frac_per_flag"]) * len(qf)})
    return res


def _hint_window(s8: dict[str, Any], hint: float | None) -> list[float] | None:
    if hint is None:
        return None
    h = float((s8.get("time_hint") or {}).get("half_window_s", 1.5))
    return [float(hint) - h, float(hint) + h]


def _overlaps(r: Sequence[float], w: Sequence[float]) -> bool:
    return float(r[0]) <= float(w[1]) and float(r[1]) >= float(w[0])


def _merge_fallback(res: dict[str, Any], ix: TrackIndex, frame_wh: Sequence[float], s8: dict[str, Any],
                    hint: list[float] | None, qf: list[str], windows: Any = None, merge_fn: Any = None,
                    order_fn: Any = None) -> dict[str, Any]:
    """v6 A2: no ranker event -> merge / vanish contact evidence, 'possible collision (low confidence)'."""
    mv = s8.get("merge_vanish") or {}
    if not mv.get("enabled"):
        return res
    from inertis.stage8.merge_vanish import merge_vanish_events
    evs = merge_vanish_events(ix, frame_wh, mv) if merge_fn is None else merge_fn(ix)
    hw = float(mv["event_half_window_s"])
    if hint is not None:
        evs = [e for e in evs if _overlaps([e["t"] - hw, e["t"] + hw], hint)]
    if windows is not None:
        evs = [e for e in evs if any(_overlaps(e.get("t_range_s") or [e["t"] - hw, e["t"] + hw], w) for w in windows)]
    if order_fn is not None:
        evs = order_fn(evs, "t")
    res["merge_vanish_events"] = evs[:5]
    if not evs:
        return res
    e = evs[0]
    rng = e.get("t_range_s") or [round(max(0.0, e["t"] - hw), 4), round(e["t"] + hw, 4)]
    flags = [f"merge/vanish contact ({e['kind']}): no ranker event; contact point = {e['kind']} centre",
             "motion checks untestable (contact not measured)"] + list(qf)
    if len(evs) > 1:
        flags.append(f"{len(evs)} merge/vanish events; primary = fastest approach")
    top_score = float(res.get("top_score") or 0.0)
    tops = [{"rank": i + 1, "pair": x["pair"], "evidence": POSSIBLE_LOW, "ranker_score": top_score,
             "t_range_s": x.get("t_range_s") or [round(max(0.0, x["t"] - hw), 4), round(x["t"] + hw, 4)], "pixel_xy": x["point_px"],
             "physical_contact": x["kind"] == "merge", "motion_change_bl_s": x["approach_rate_h_per_s"]}
            for i, x in enumerate(evs[:int(s8["v3"]["n_report"])])]
    res.update(status=POSSIBLE_LOW, status_text=None, event={
        "pair": e["pair"], "evidence": POSSIBLE_LOW, "score": top_score, "t_range_s": rng,
        "confidence": "low", "z_scores": {}, "contact_start_s": float(e["t"]),
        "criterion": f"merge/vanish contact ({e['kind']})", "flags": flags,
        "checks": {"contact_window": "not measured"}, "post_bodies": None, "contact_point_px": e["point_px"],
        "contact_point_source": f"{e['kind']} centre (A2)", "top_events": tops,
        "speed_widen_frac": float(s8["v3"]["widen"]["speed_frac_per_flag"]) * len(qf)})
    return res


def collision_event_v3(clip: str, r8: dict[str, Any], gmap: Any, phys: dict[str, Any], ix_boxes: TrackIndex) -> dict[str, Any]:
    """collision_event.json for every v3 event (A3/A5). Metric fields from the motion fits when the contact window
    passed, else from the contact point projected through the ground map."""
    from inertis.stage8.collision_event import CEILING_REASON, TIEBREAK_REASON, build_collision_event, confidence_of
    ev = r8["event"]
    cand = r8.get("event_candidate")
    rank_c = {"high": 0, "medium": 1, "low": 2}
    if cand is not None and cand.get("motion", {}).get("units") == "m":
        ce = build_collision_event(clip, ev, cand, gmap, phys)
        ce["confidence"] = max(ce["confidence"], ev["confidence"], key=lambda k: rank_c[k])
    else:
        a, b = ev["pair"]
        pa, pb = _box_near(ix_boxes, a, ev["contact_start_s"]), _box_near(ix_boxes, b, ev["contact_start_s"])
        pt = np.array(ev["contact_point_px"], float)
        sc = float(gmap.local_scale(pt)[0])
        checks = {k: None for k in ("persistent_significant_change", "direction", "momentum", "step_inside_window",
                                    "two_sided_change", "identity_resolved", "ceiling_test")}
        ce = {"clip_id": clip, "pair": [int(a), int(b)], "t_range_s": [float(x) for x in ev["t_range_s"]],
              "location": {"road_xy_m": gmap.project(pt)[0].tolist(),
                           "region_radius_m": float(0.5 * max(diag(pa), diag(pb)) * sc * float(gmap.scale_range[1])),
                           "pixel_xy": [float(x) for x in ev["contact_point_px"]]},
              "z_scores": {}, "ceiling_test": None, "tiebreak_score": None,
              "confidence": max(confidence_of(checks, phys["stage9"]["confidence"]), ev["confidence"], key=lambda k: rank_c[k]),
              "evidence": ev["evidence"], "checks": checks,
              "null_reasons": {"ceiling_test": CEILING_REASON, "tiebreak_score": TIEBREAK_REASON},
              "flags": list(ev["flags"]) + list(gmap.flags)}
    ce["evidence"] = ev["evidence"]
    ce["t_range_s"] = [float(x) for x in ev["t_range_s"]]
    ce["location"]["pixel_xy"] = [float(x) for x in ev["contact_point_px"]]
    ce["top_events"] = ev["top_events"]
    return ce
