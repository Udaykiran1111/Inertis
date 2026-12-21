"""Identity across contact.

Two cues for the two pre->post assignments of a detected event (a->s1, b->s2) vs (a->s2, b->s1):
1. Colour: HSV histogram (8x4x4 bins) of the inner box (shrunk by inner_frac each side) on up to
   max_frames clean frames per body; cost of an assignment = sum of Bhattacharyya distances between the
   pre and post mean histograms. Decisive if the cost difference exceeds k * sqrt(sum of the four bodies'
   within-track spreads squared) (spread = std of per-frame distances to the body's own mean).
2. Path continuity: pre fit extrapolated to t_ce vs post fit position at t_ce; cost = sum of squared
   Mahalanobis distances; decisive if the cost difference exceeds k^2.
Identity is RESOLVED only if both cues are decisive and pick the same assignment; otherwise
"identity ambiguous across contact". k = k_sigma (no tuned threshold). A visual check is
evaluation truth only: it is never an input here.
"""
from __future__ import annotations

from typing import Any

import numpy as np

AMBIGUOUS_ID = "identity ambiguous across contact"
PERMS = ((0, 1), (1, 0))


def _assign(cand: dict[str, Any], perm: tuple[int, int]) -> dict[str, int]:
    return {str(cand["pre"][i]["track_id"]): cand["post"][perm[i]]["track_id"] for i in range(2)}


def path_cue(cand: dict[str, Any], k: float) -> dict[str, Any]:
    f = cand["motion"]["fits"]
    dt = cand["contact_end"]["t"] - cand["contact_start"]["t"]
    costs = []
    for perm in PERMS:
        c = 0.0
        for i in range(2):
            a, b = f["pre"][i], f["post"][perm[i]]
            pred = np.asarray(a["p"]) + dt * np.asarray(a["v"])
            var = np.asarray(a["var_p"]) + dt ** 2 * np.asarray(a["var_v"]) + np.asarray(b["var_p"])
            c += float(np.sum((pred - np.asarray(b["p"])) ** 2 / var))
        costs.append(c)
    best = int(np.argmin(costs))
    return {"costs": costs, "pick": _assign(cand, PERMS[best]), "pick_perm": list(PERMS[best]),
            "decisive": abs(costs[0] - costs[1]) > k * k}


def _hist(img: np.ndarray, box: list[float], inner: float) -> np.ndarray | None:
    import cv2
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * inner, (y2 - y1) * inner
    xa, ya, xb, yb = int(max(0, x1 + dx)), int(max(0, y1 + dy)), int(min(w, x2 - dx)), int(min(h, y2 - dy))
    if xb - xa < 2 or yb - ya < 2:
        return None
    hsv = cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).astype(np.float32)
    s = float(hist.sum())
    return hist / s if s > 0 else None


def _bhat(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))


def _picks(cand: dict[str, Any], nmax: int) -> list[tuple[str, int, int, list[int]]]:
    """(side, index, track_id, sampled frames) for the four bodies."""
    out = []
    for side in ("pre", "post"):
        for i, s in enumerate(cand[side]):
            fr = s["frames"]
            pick = sorted({fr[j] for j in np.linspace(0, len(fr) - 1, min(nmax, len(fr))).round().astype(int)}) if fr else []
            out.append((side, i, s["track_id"], pick))
    return out


def compute_hists(ix: Any, cands: list[dict[str, Any]], video_path: str, icfg: dict[str, Any]) -> dict[tuple[int, int], np.ndarray]:
    """One pass over the video: colour histograms for every (track, frame) any candidate needs."""
    from inertis.io.video import iter_frames
    nmax, inner = int(icfg["max_frames"]), float(icfg["inner_frac"])
    want: dict[int, set[int]] = {}
    for c in cands:
        for _, _, tid, pick in _picks(c, nmax):
            for f in pick:
                want.setdefault(f, set()).add(tid)
    cache: dict[tuple[int, int], np.ndarray] = {}
    if not want:
        return cache
    last = max(want)
    for f, _t, img in iter_frames(video_path):
        if f > last:
            break
        for tid in want.get(f, ()):
            hh = _hist(img, ix.by_t[tid][f].box_xyxy, inner)
            if hh is not None:
                cache[(tid, f)] = hh
    return cache


def colour_cue(cand: dict[str, Any], cache: dict[tuple[int, int], np.ndarray], k: float, icfg: dict[str, Any]) -> dict[str, Any]:
    per: dict[str, Any] = {}
    means: dict[tuple[str, int], np.ndarray] = {}
    spreads = []
    for side, i, tid, pick in _picks(cand, int(icfg["max_frames"])):
        hs = [cache[(tid, f)] for f in pick if (tid, f) in cache]
        if not hs:
            return {"status": "not available", "reason": f"no colour samples for {side} track {tid}"}
        mh = np.mean(hs, axis=0).astype(np.float32)
        d = [_bhat(x, mh) for x in hs]
        means[(side, i)] = mh
        spreads.append(float(np.std(d)))
        per[f"{side}_{tid}"] = {"n_frames": len(hs), "spread": spreads[-1]}
    costs = [sum(_bhat(means[("pre", i)], means[("post", perm[i])]) for i in range(2)) for perm in PERMS]
    noise = float(np.sqrt(np.sum(np.square(spreads))))
    best = int(np.argmin(costs))
    return {"status": "ok", "costs": costs, "noise": noise, "pick": _assign(cand, PERMS[best]),
            "pick_perm": list(PERMS[best]), "decisive": abs(costs[0] - costs[1]) > k * noise, "per_track": per}


def identity_cues(ix: Any, cand: dict[str, Any], s8: dict[str, Any], video_path: str | None,
                  cache: dict[tuple[int, int], np.ndarray] | None = None) -> dict[str, Any]:
    """Both cues for one candidate. `cache` (from compute_hists) avoids re-reading the video."""
    k = float(s8["motion"]["k_sigma"])
    path = path_cue(cand, k)
    if cache is None and video_path:
        cache = compute_hists(ix, [cand], video_path, s8["identity"])
    colour = colour_cue(cand, cache, k, s8["identity"]) if cache is not None else \
        {"status": "not available", "reason": "no video given"}
    agree = colour.get("status") == "ok" and colour["decisive"] and path["decisive"] and colour["pick"] == path["pick"]
    out = {"path": path, "colour": {kk: v for kk, v in colour.items() if kk != "per_track"},
           "resolved": path["pick"] if agree else None, "resolved_perm": colour.get("pick_perm") if agree else None,
           "status": "resolved" if agree else AMBIGUOUS_ID}
    if "per_track" in colour:
        out["per_track"] = colour["per_track"]
    return out
