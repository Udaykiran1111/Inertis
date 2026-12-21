"""Contact-window rule.

Pixel space. Inputs are tracked detections (tracks.json records) with real timestamps.
- Candidate pairs: with a crash hint, only tracks whose box centre
  is inside the region at some frame in the time window, and contact must start inside the window.
  Without a hint (negative controls, whole-clip search), every pair of vehicle tracks is tested over the clip.
- Contact start (8.1 step 1): IoU > iou_contact, or a box lost while the other box is near its last box,
  or an area jump while the two boxes are near.
- Post-separation bodies (decision 11 + round-8 1, 2 + Batch-3 decision A): the two original tracks count when
  they continue after t_cs ("continuing"); any OTHER track must be born, or re-acquired after a dropout
  >= reacquire_min_dropout_s, within gap_px of the contact rectangle. All within separation_horizon_s of t_cs.
  Tie-break: closest first box to the contact rectangle, then earliest. Flag "ambiguous" if the runner-up's
  distance is within tiebreak_ambiguous_ratio of the chosen body's.
- Contact end (8.1 step 2): first frame from which the two bodies have separate boxes (IoU < iou_sep,
  area consistent) for k_sep consecutive processed frames. Batch-3 decision B: if they never separate, the
  pair still ends contact when both bodies are at rest (centre displacement < rest_disp_bl body lengths over
  rest_window_s, centres at least rest_min_centre_dist_bl apart); flag "rest overlapping". Post-impact speeds of
  such a pair are "insufficient input quality" (Stage 9), detection still runs.
- Clean frames: counted only inside T_fit before t_cs and after t_ce, outside the
  window + guard. Hard fails: n_clean < n_min or span < t_min_s on any of the four sides.
- Class : class share over ALL clean frames of the track outside the contact window;
  never a fail (unstable -> flag "class uncertain" + mass hull). Detection does not use class.
- Impact-time range: [t_cs, t_ce] widened by impact_margin_frames processed frames at each end.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.stage8.classes import assess_class

Box = Sequence[float]
INSUFFICIENT = "insufficient input quality"


def iou(a: Box, b: Box) -> float:
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def area(b: Box) -> float:
    return float((b[2] - b[0]) * (b[3] - b[1]))


def centre(b: Box) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def diag(b: Box) -> float:
    return float(np.hypot(b[2] - b[0], b[3] - b[1]))


def dist_to_rect(c: np.ndarray, r: Box) -> float:
    return float(np.hypot(max(r[0] - c[0], 0.0, c[0] - r[2]), max(r[1] - c[1], 0.0, c[1] - r[3])))


def in_rect(c: np.ndarray, r: Box) -> bool:
    return r[0] <= c[0] <= r[2] and r[1] <= c[1] <= r[3]


@dataclass
class CrashHint:
    """Optional hint: crash time and region box in pixels."""
    t_s: float
    region_xyxy: tuple[float, float, float, float]


@dataclass
class TrackIndex:
    """Detections indexed by frame and by track."""
    by_f: dict[int, list[Detection]]
    by_t: dict[int, dict[int, Detection]]
    times: dict[int, float]
    frames: list[int]
    _sorted: dict[int, list[int]] = field(default_factory=dict)

    @classmethod
    def build(cls, dets: Iterable[Detection], vehicle_classes: set[str],
              frame_times: dict[int, float] | None = None) -> "TrackIndex":
        by_f: dict[int, list[Detection]] = {}
        by_t: dict[int, dict[int, Detection]] = {}
        times: dict[int, float] = dict(frame_times or {})
        for d in dets:
            times.setdefault(d.frame, d.t)
            if d.cls_name not in vehicle_classes:
                continue
            by_f.setdefault(d.frame, []).append(d)
            by_t.setdefault(d.track_id, {})[d.frame] = d
        return cls(by_f, by_t, times, sorted(times))

    def track_frames(self, tid: int) -> list[int]:
        if tid not in self._sorted:
            self._sorted[tid] = sorted(self.by_t[tid])
        return self._sorted[tid]


def _area_ok(ix: TrackIndex, tid: int, f: int, after: bool, c: dict[str, Any]) -> bool:
    fs = ix.track_frames(tid)
    i = fs.index(f)
    if c.get("area_mode", "median_ref") == "per_frame":
        # frame-to-frame change against the adjacent track frame; smooth growth of an
        # approaching or entering vehicle passes, a sudden merge / partial box still fails
        j = i + 1 if after else i - 1
        if j < 0 or j >= len(fs):
            return True
        a_ref = area(ix.by_t[tid][fs[j]].box_xyxy)
        rate = c.get("area_jump_rate_per_s")     # v3 (A2): tolerance per second x the real interval between the frames
        tol = (float(rate) * abs(ix.times[f] - ix.times[fs[j]]) + 1e-9 if rate is not None
               else float(c["area_jump_per_frame"]))
        return a_ref > 0 and abs(area(ix.by_t[tid][f].box_xyxy) / a_ref - 1.0) <= tol
    n = int(c["area_ref_frames"])
    ref = fs[i + 1:i + 1 + n] if after else fs[max(0, i - n):i]
    if not ref:
        return True
    med = float(np.median([area(ix.by_t[tid][g].box_xyxy) for g in ref]))
    return med > 0 and abs(area(ix.by_t[tid][f].box_xyxy) / med - 1.0) <= float(c["area_jump"])


def _clean(ix: TrackIndex, tid: int, f: int, after: bool, c: dict[str, Any], ignore: frozenset[int] = frozenset()) -> bool:
    """ignore: tracks exempt from the duplicate check (the other post body of a "rest overlapping" pair)."""
    d = ix.by_t[tid].get(f)
    if d is None or d.conf < float(c["conf_min"]):
        return False
    if any(iou(d.box_xyxy, o.box_xyxy) >= float(c["iou_dup"]) for o in ix.by_f[f]
           if o.track_id != tid and o.track_id not in ignore):
        return False
    return _area_ok(ix, tid, f, after, c)


def edge_gap(a: Box, b: Box) -> float:
    """Distance between the two boxes' edges (0 if they touch or overlap) / the smaller box diagonal."""
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    m = min(diag(a), diag(b))
    return float(np.hypot(dx, dy) / m) if m > 0 else float("inf")


def contact_episodes(ix: TrackIndex, a: int, b: int, search: Sequence[int], c: dict[str, Any]) -> list[tuple[int, str]]:
    """every contact episode of the pair, not only the first. A frame is "in contact" when a
    decision 8.1 step-1 criterion holds or the boxes touch (edge_gap <= touch_gap_frac; tight boxes that touch have
    IoU near 0). An episode starts at the first contact frame after >= episode_merge_s without contact. Up to
    max_episodes_per_pair episodes, earliest first."""
    fa, fb = ix.by_t[a], ix.by_t[b]
    fl = ix.frames
    pos = {f: k for k, f in enumerate(fl)}
    touch, merge = float(c["touch_gap_frac"]), float(c["episode_merge_s"])
    out: list[tuple[int, str]] = []
    last_t: float | None = None
    for f in search:
        k = pos.get(f)
        if k is None or k == 0:
            continue
        hit = contact_start(ix, a, b, [f], c, pos)
        ra, rb = fa.get(f), fb.get(f)
        if hit is None and ra and rb and edge_gap(ra.box_xyxy, rb.box_xyxy) <= touch:
            hit = (f, "touch")
        if hit is None:
            continue
        t = ix.times[f]
        if last_t is None or t - last_t >= merge:
            out.append(hit)
            if len(out) >= int(c["max_episodes_per_pair"]):
                break
        last_t = t
    return out


def contact_start(ix: TrackIndex, a: int, b: int, search: Sequence[int], c: dict[str, Any],
                  pos: dict[int, int] | None = None) -> tuple[int, str] | None:
    """First frame in `search` meeting a decision 8.1 step-1 criterion for the pair (a, b)."""
    fa, fb = ix.by_t[a], ix.by_t[b]
    fl = ix.frames
    pos = pos if pos is not None else {f: k for k, f in enumerate(fl)}
    for f in search:
        k = pos.get(f)
        if k is None or k == 0:
            continue
        fp = fl[k - 1]
        ra, rb = fa.get(f), fb.get(f)
        if ra and rb:
            if iou(ra.box_xyxy, rb.box_xyxy) > float(c["iou_contact"]):
                return f, "iou"
            near = np.linalg.norm(centre(ra.box_xyxy) - centre(rb.box_xyxy)) < \
                float(c["gap_diag"]) * max(diag(ra.box_xyxy), diag(rb.box_xyxy))
            if near and fp in fa and fp in fb and (not _area_ok(ix, a, f, False, c) or not _area_ok(ix, b, f, False, c)):
                return f, "area_jump"
        for x, y, fx in ((ra, rb, fa), (rb, ra, fb)):
            if x is None and y is not None and fp in fx:
                last = fx[fp].box_xyxy
                if np.linalg.norm(centre(y.box_xyxy) - centre(last)) < float(c["gap_diag"]) * diag(last):
                    return f, "box_lost"
    return None


def eligible_bodies(ix: TrackIndex, fcs: int, rect: Box, gap: float, c: dict[str, Any],
                    originals: Sequence[int] = ()) -> list[dict[str, Any]]:
    """Post-separation body candidates ranked by (distance of the first post box to the rectangle, time).
    `originals` (the pre-contact pair) count when they continue after t_cs (decision A, no distance rule);
    other tracks must be born or re-acquired (dropout >= reacquire_min_dropout_s) within `gap` of the rectangle."""
    t_cs = ix.times[fcs]
    horizon = float(c["separation_horizon_s"])
    min_drop = float(c["reacquire_min_dropout_s"])
    out = []
    for tid in ix.by_t:
        fs = ix.track_frames(tid)
        for j, f in enumerate(fs):
            if f <= fcs:
                continue
            t = ix.times[f]
            if t - t_cs > horizon:
                break
            dist = dist_to_rect(centre(ix.by_t[tid][f].box_xyxy), rect)
            if tid in originals:
                out.append({"track_id": tid, "first_frame": f, "t": t, "dist_px": dist, "how": "continuing"})
                break
            born = j == 0
            reacq = j > 0 and (t - ix.times[fs[j - 1]]) >= min_drop
            if not (born or reacq):
                continue
            if dist <= gap:
                out.append({"track_id": tid, "first_frame": f, "t": t, "dist_px": dist,
                            "how": "born" if born else "re-acquired"})
                break
    out.sort(key=lambda e: (e["dist_px"], e["t"]))
    return out


def pick_bodies(elig: list[dict[str, Any]], ratio: float) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Round-8 decision 1: the two closest first boxes win (ties -> earliest; `elig` is pre-sorted).
    Ambiguous if the runner-up (third) is within `ratio` of the second body's distance."""
    s1, s2 = elig[0], elig[1]
    ambiguous = len(elig) >= 3 and elig[2]["dist_px"] <= ratio * s2["dist_px"]
    return s1, s2, bool(ambiguous)


def track_class(ix: TrackIndex, tid: int, lo: int, hi: int, c: dict[str, Any], ccfg: dict[str, Any],
                masses: dict[str, Sequence[float]], ignore: frozenset[int] = frozenset()) -> dict[str, Any]:
    """Class over ALL clean frames of the track outside the contact window + guard [lo, hi]."""
    fr = [f for f in ix.track_frames(tid) if (f < lo or f > hi) and _clean(ix, tid, f, f > hi, c, ignore)]
    out = assess_class([ix.by_t[tid][f] for f in fr], ccfg, masses)
    out["n_class_frames"] = len(fr)
    return out


def _side(ix: TrackIndex, tid: int, frames: list[int], t_ref: float, c: dict[str, Any],
          cls: dict[str, Any]) -> dict[str, Any]:
    span = (ix.times[frames[-1]] - ix.times[frames[0]]) if frames else 0.0
    fails = []
    if len(frames) < int(c["n_min"]):
        fails.append(f"{len(frames)} clean frames in T_fit < {c['n_min']}")
    if span < float(c["t_min_s"]):
        fails.append(f"clean span {span:.3f} s < {c['t_min_s']} s")
    return {"track_id": tid, "n_clean_within_T_fit": len(frames),
            "clean_frames": [frames[0], frames[-1]] if frames else None,
            "span_s": round(span, 4), "t_ref_s": round(t_ref, 4), "frames": frames, **cls, "fails": fails}


def _separation(ix: TrackIndex, t1: int, t2: int, start: int, c: dict[str, Any]) -> int | None:
    """8.1 step 2: first frame of k_sep consecutive frames with separate boxes for both bodies."""
    run = 0
    for f in (g for g in ix.frames if g >= start):
        d1, d2 = ix.by_t[t1].get(f), ix.by_t[t2].get(f)
        ok = (d1 is not None and d2 is not None and iou(d1.box_xyxy, d2.box_xyxy) < float(c["iou_sep"])
              and _area_ok(ix, t1, f, True, c) and _area_ok(ix, t2, f, True, c))
        run = run + 1 if ok else 0
        if run == int(c["k_sep"]):
            return [g for g in ix.frames if g <= f][-int(c["k_sep"])]
    return None


def _rest_overlapping(ix: TrackIndex, t1: int, t2: int, start: int, c: dict[str, Any]) -> int | None:
    """Decision B: first frame from which BOTH bodies stay at rest for rest_window_s (each centre within
    rest_disp_bl body lengths of its position at that frame, >= k_sep common frames) while their centres
    are at least rest_min_centre_dist_bl apart (two bodies, not a duplicate box)."""
    w, disp, sep = float(c["rest_window_s"]), float(c["rest_disp_bl"]), float(c["rest_min_centre_dist_bl"])
    common = [f for f in ix.frames if f >= start and f in ix.by_t[t1] and f in ix.by_t[t2]]
    for k, f in enumerate(common):
        t = ix.times[f]
        win = [g for g in common[k:] if ix.times[g] - t <= w]
        if len(win) < int(c["k_sep"]) or ix.times[win[-1]] - t < w - 1e-9:
            continue
        ok = True
        for g in win:
            b1, b2 = ix.by_t[t1][g].box_xyxy, ix.by_t[t2][g].box_xyxy
            bl = max(diag(b1), diag(b2))
            if (np.linalg.norm(centre(b1) - centre(ix.by_t[t1][f].box_xyxy)) > disp * bl
                    or np.linalg.norm(centre(b2) - centre(ix.by_t[t2][f].box_xyxy)) > disp * bl
                    or np.linalg.norm(centre(b1) - centre(b2)) < sep * bl):
                ok = False
                break
        if ok:
            return f
    return None


def evaluate_pair(ix: TrackIndex, a: int, b: int, fcs: int, criterion: str, c: dict[str, Any],
                  ccfg: dict[str, Any], masses: dict[str, Sequence[float]]) -> dict[str, Any]:
    """Contact window, post-separation bodies, clean-frame sides, classes and per-output sufficiency."""
    def last_box(tid: int) -> Box:
        fr = ix.by_t[tid]
        return (fr.get(fcs) or fr[max(g for g in fr if g < fcs)]).box_xyxy

    la, lb = last_box(a), last_box(b)
    rect = (min(la[0], lb[0]), min(la[1], lb[1]), max(la[2], lb[2]), max(la[3], lb[3]))
    gap = float(c["gap_diag"]) * max(diag(la), diag(lb))
    elig = eligible_bodies(ix, fcs, rect, gap, c, originals=(a, b))
    flags: list[str] = []
    res: dict[str, Any] = {"pair": [a, b], "criterion": criterion, "contact_rect_px": [round(v, 1) for v in rect],
                           "contact_start": {"frame": fcs, "t": round(ix.times[fcs], 4)},
                           "contact_end": None, "post_bodies": None, "eligible": elig[:5],
                           "pre": [], "post": [], "flags": flags, "rest_overlapping": False}
    if len(elig) < 2:
        res.update(status=INSUFFICIENT, fail_reasons=["fewer than 2 post-separation bodies near the contact"])
        return res
    # Pair choice (round-8 rule 1 under decision A): candidate body pairs in tie-break rank order; the first pair
    # that separates (8.1 step 2) wins, else the first pair at rest. This skips a continuing original
    # that is only the merged contact box and ends inside the contact.
    top = elig[:int(c["max_eligible_bodies"])]
    pairs = list(itertools.combinations(range(len(top)), 2))
    fce, rest, chosen = None, False, None
    for i, j in pairs:
        f = _separation(ix, top[i]["track_id"], top[j]["track_id"], max(top[i]["first_frame"], top[j]["first_frame"]), c)
        if f is not None:
            fce, chosen = f, (i, j)
            break
    if fce is None:
        for i, j in pairs:
            f = _rest_overlapping(ix, top[i]["track_id"], top[j]["track_id"],
                                  max(top[i]["first_frame"], top[j]["first_frame"]), c)
            if f is not None:
                fce, chosen, rest = f, (i, j), True
                flags.append("rest overlapping")
                break
    if fce is None:
        res["post_bodies"] = [top[0]["track_id"], top[1]["track_id"]]
        res.update(status=INSUFFICIENT, fail_reasons=["post bodies never separated for k_sep frames and not at rest"])
        return res
    s1, s2 = top[chosen[0]], top[chosen[1]]
    # ambiguous: another body still present after t_ce whose distance is within the ratio of the chosen second's
    others = [e for k, e in enumerate(elig) if k not in chosen and ix.track_frames(e["track_id"])[-1] >= fce]
    if others and others[0]["dist_px"] <= float(c["tiebreak_ambiguous_ratio"]) * s2["dist_px"]:
        flags.append("ambiguous")
    p1, p2 = s1["track_id"], s2["track_id"]
    res["post_bodies"] = [p1, p2]
    res["rest_overlapping"] = rest
    res["contact_end"] = {"frame": fce, "t": round(ix.times[fce], 4)}
    # decision N: contact is brief; the window (incl. detection dropout) is capped
    if ix.times[fce] - ix.times[fcs] > float(c["max_window_s"]):
        res.update(status=INSUFFICIENT, fail_reasons=[
            f"contact window {ix.times[fce] - ix.times[fcs]:.2f} s longer than max_window_s {c['max_window_s']} s"])
        return res
    g = int(c["guard_frames"])
    pos = {f: k for k, f in enumerate(ix.frames)}
    lo = ix.frames[max(0, pos[fcs] - g)]
    hi = ix.frames[min(len(ix.frames) - 1, pos[fce] + g)]
    t_cs, t_ce, tf = ix.times[fcs], ix.times[fce], float(c["t_fit_s"])
    pre_frames = [f for f in ix.frames if f < lo and ix.times[f] >= t_cs - tf]
    post_frames = [f for f in ix.frames if f > hi and ix.times[f] <= t_ce + tf]
    ign = {p1: frozenset([p2]), p2: frozenset([p1])} if rest else {}
    res["pre"] = [_side(ix, t, [f for f in pre_frames if _clean(ix, t, f, False, c)], t_cs, c,
                        track_class(ix, t, lo, hi, c, ccfg, masses)) for t in (a, b)]
    res["post"] = [_side(ix, t, [f for f in post_frames if _clean(ix, t, f, True, c, ign.get(t, frozenset()))],
                         t_ce, c, track_class(ix, t, lo, hi, c, ccfg, masses, ign.get(t, frozenset())))
                   for t in (p1, p2)]
    reasons = [f"{lab} track {s['track_id']}: {r}" for lab, ss in (("pre", res["pre"]), ("post", res["post"]))
               for s in ss for r in s["fails"]]
    for s in res["pre"] + res["post"]:
        for fl in s["flags"]:
            tag = f"{fl} (track {s['track_id']})"
            if tag not in flags:
                flags.append(tag)
    # impact-time range: window widened by impact_margin_frames processed frames each end (+ variants for the report)
    mopts = {}
    for mg in sorted({0, 1, 2, int(c["impact_margin_frames"])}):
        mopts[str(mg)] = [round(ix.times[ix.frames[max(0, pos[fcs] - mg)]], 4),
                          round(ix.times[ix.frames[min(len(ix.frames) - 1, pos[fce] + mg)]], 4)]
    res["impact_time_range_s"] = mopts[str(int(c["impact_margin_frames"]))]
    res["impact_time_range_by_margin_s"] = mopts
    ok = lambda s: INSUFFICIENT if s["fails"] else "ok"   # noqa: E731
    res["outputs"] = {
        "impact_time_range": "ok",
        "pre_velocity": {str(s["track_id"]): ok(s) for s in res["pre"]},
        "post_velocity": {str(s["track_id"]): (INSUFFICIENT if rest else ok(s)) for s in res["post"]},
        "mass_range": {str(s["track_id"]): ("ok" if s["mass_range_kg"] else INSUFFICIENT) for s in res["pre"]},
    }
    if rest:
        res["outputs"]["post_velocity_note"] = "rest overlapping (decision B): post-impact speeds not reported"
    res.update(status="pass" if not reasons else INSUFFICIENT, fail_reasons=reasons)
    return res


def find_candidates(ix: TrackIndex, c: dict[str, Any], hint: CrashHint | None) -> list[tuple[int, int, int, str]]:
    """(a, b, contact_start_frame, criterion) for every pair meeting a step-1 criterion."""
    if hint is not None:
        tol = float(c["crash_time_tolerance_s"])
        search = [f for f in ix.frames if abs(ix.times[f] - hint.t_s) <= tol]
        sset = set(search)
        tracks = sorted(t for t, fr in ix.by_t.items()
                        if any(f in sset and in_rect(centre(d.box_xyxy), hint.region_xyxy) for f, d in fr.items()))
    else:
        search = ix.frames
        tracks = sorted(ix.by_t)
    out = []
    pos = {f: k for k, f in enumerate(ix.frames)}
    for a, b in itertools.combinations(tracks, 2):
        fa, fb = ix.track_frames(a), ix.track_frames(b)
        # pairs that never coexist (allowing one processed frame of gap) cannot meet a criterion
        lo = max(pos[fa[0]], pos[fb[0]]) - 1
        hi = min(pos[fa[-1]], pos[fb[-1]]) + 1
        if lo > hi:
            continue
        s = [f for f in search if lo <= pos[f] <= hi + 1]
        for f, why in contact_episodes(ix, a, b, s, c):
            out.append((a, b, f, why))
    return out
