"""Synthetic evaluation of Stage 8 (SIMULATED data; says nothing about real footage).

Tune/test split by seed: the direction tolerance (decision 12 amendment b) is chosen on the TUNE seeds only
(maximise collision recall minus mean false-accept rate over the negative types, with a hint), then
reported once on the TEST seeds. All other thresholds are config ASSUMPTIONS and are not tuned here.
Both modes are run per scene: with a hint (crash time jittered by +/- 0.5 s, region around
the event) and whole clip (no hint, as for negative controls).
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from inertis.stage8.contact import CrashHint
from inertis.stage8.detect import UNSUPPORTED, aggregate, run_stage8
from inertis.stage8.motion import COLLISION
from inertis_research.simulation.generator import CASES_NEG, generate

VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
MODES = ("hint", "whole")


def _scene_seed(base: int, case_i: int, i: int) -> int:
    return base * 100_000 + case_i * 10_000 + i


def run_scenes(phys: dict[str, Any], base_seed: int, n_pos: int, n_neg_per_type: int) -> list[dict[str, Any]]:
    """Run Stage 8 on every scene once (direction check disabled at 180 deg; tolerances re-applied later)."""
    scenes = []
    for ci, case in enumerate(("collision",) + CASES_NEG):
        n = n_pos if case == "collision" else n_neg_per_type
        for i in range(n):
            seed = _scene_seed(base_seed, ci, i)
            dets, ft, tr = generate(case, seed, phys)
            jit = float(np.random.default_rng(seed + 1).uniform(-0.5, 0.5))
            hint = CrashHint(tr["t0"] + jit if case == "collision" else tr.get("swap_t_s", tr["t0"]) + jit,
                             tuple(tr["region_px"]))
            res = {m: run_stage8(dets, phys, VEH, hint if m == "hint" else None, direction_tol_deg=180.0,
                                 frame_times=ft) for m in MODES}
            dt_med = float(np.median(np.diff(sorted(ft.values()))))
            scenes.append({"case": case, "seed": seed, "truth": tr, "res": res, "dt_med": dt_med})
    return scenes


def _miss_reason(cands: list[dict[str, Any]], hinted: bool, tol: float) -> str:
    """Why a synthetic collision was missed: reason of the true pair (1, 2) if it was a candidate."""
    from inertis.stage8.detect import candidate_verdict
    tp = [x for x in cands if sorted(x["pair"]) == [1, 2]]
    if not tp:
        return "true pair not a candidate"
    x = tp[0]
    if x["status"] != "pass":
        r = x["fail_reasons"][0]
        return r.split(": ", 1)[1].split(" in T_fit")[0].split(" s <")[0] if ": " in r else r
    if candidate_verdict(x, hinted, tol) != COLLISION:
        mot = x["motion"]
        if any(v["significant"] and v["direction_angle_deg"] > tol for v in mot["vehicles"]):
            return "direction"
        return mot["reasons"][0] if mot["reasons"] else "rejected"
    return "another pair won"


def score(scenes: list[dict[str, Any]], tol: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for m in MODES:
        per: dict[str, Any] = {}
        for case in ("collision",) + CASES_NEG:
            sc = [s for s in scenes if s["case"] == case]
            counts: dict[str, int] = {}
            pair_ok = n_coll = 0
            t_cov: dict[str, int] = {}
            miss: dict[str, int] = {}
            n_rest = 0
            for s in sc:
                agg = aggregate(s["res"][m]["candidates"], m == "hint", tol)
                counts[agg["status"]] = counts.get(agg["status"], 0) + 1
                if agg["status"] == COLLISION and case == "collision":
                    n_coll += 1
                    ev = agg["event"]
                    pair_ok += sorted(ev["pair"]) == [1, 2]
                    n_rest += "rest overlapping" in ev["flags"]
                    t0 = s["truth"]["t0"]
                    for mg, (lo, hi) in ev["t_range_by_margin_s"].items():
                        t_cov[mg] = t_cov.get(mg, 0) + int(lo <= t0 <= hi)
                elif case == "collision":
                    why = _miss_reason(s["res"][m]["candidates"], m == "hint", tol)
                    miss[why] = miss.get(why, 0) + 1
            # per-clip false accept (amendment a): a negative scene called "collision detected" (or unsupported)
            n_fa = counts.get(COLLISION, 0) + counts.get(UNSUPPORTED, 0)
            row: dict[str, Any] = {"n": len(sc), "status_counts": counts,
                                   "collision_rate": n_fa / len(sc) if sc else None}
            if case == "collision":
                row.update(correct_pair_share=pair_ok / n_coll if n_coll else None,
                           t0_in_range_share_by_margin_frames={k: v / n_coll for k, v in sorted(t_cov.items())} if n_coll else None,
                           n_rest_overlapping_hits=n_rest, miss_reasons=dict(sorted(miss.items(), key=lambda kv: -kv[1])))
            per[case] = row
        fa = [per[c]["collision_rate"] for c in CASES_NEG]
        per["summary"] = {"recall": per["collision"]["collision_rate"],
                          "mean_false_accept_rate_over_negative_types": float(np.mean(fa)),
                          "max_false_accept_rate": float(np.max(fa)),
                          "false_accept_rate_by_type": {c: per[c]["collision_rate"] for c in CASES_NEG},
                          "n_false_accept_clips": int(sum(per[c]["status_counts"].get(COLLISION, 0) for c in CASES_NEG))}
        out[m] = per
    return out


def choose_tolerance(sweep: dict[str, Any], cap: float) -> tuple[str, bool]:
    """Decision L: the product runs whole-clip, so select in whole-clip mode: highest
    recall among settings whose false-accept rate (per clip, over all negative clips) is <= cap; ties -> the
    smaller tolerance. Returns (setting, cap_met); if no setting meets the cap, the smallest tolerance."""
    ok = [k for k in sweep if sweep[k]["whole"]["summary"]["mean_false_accept_rate_over_negative_types"] <= cap]
    if not ok:
        return min(sweep, key=float), False
    return max(ok, key=lambda k: (sweep[k]["whole"]["summary"]["recall"], -float(k))), True


def evaluate(phys: dict[str, Any], n_pos: int | None = None, n_neg_per_type: int | None = None,
             tune_only: bool = False) -> dict[str, Any]:
    """tune_only: decision F: no further reported synthetic results; only the tune-seed
    sweep that sets the direction tolerance is run."""
    s = phys["synth"]
    n_pos = int(s["n_collisions"]) if n_pos is None else n_pos
    n_neg = int(s["n_negatives"]) // len(CASES_NEG) if n_neg_per_type is None else n_neg_per_type
    t = time.perf_counter()
    tune = run_scenes(phys, int(s["seed"]), n_pos, n_neg)
    sweep = {str(tol): score(tune, float(tol)) for tol in s["direction_tol_sweep"]}
    chosen, cap_met = choose_tolerance(sweep, float(s["direction_fa_cap"]))
    if tune_only:
        return {"label": "SIMULATED tune seeds only (sets the direction tolerance; not a result about real footage)",
                "n_collisions": n_pos, "n_negatives_per_type": n_neg, "negative_types": list(CASES_NEG),
                "tune_seed": int(s["seed"]),
                "direction_tol_sweep_on_tune": {k: {m: v[m]["summary"] for m in MODES} for k, v in sweep.items()},
                "direction_tol_chosen_deg": float(chosen), "fa_cap": float(s["direction_fa_cap"]), "cap_met": cap_met,
                "selection_rule": "max whole-clip recall with whole-clip false-accept rate <= cap, tune seeds",
                "wall_s": time.perf_counter() - t}
    test = run_scenes(phys, int(s["test_seed"]), n_pos, n_neg)
    return {"label": "SIMULATED held-out test (synthetic generator, not real footage)",
            "n_collisions": n_pos, "n_negatives_per_type": n_neg, "negative_types": list(CASES_NEG),
            "tune_seed": int(s["seed"]), "test_seed": int(s["test_seed"]),
            "direction_tol_sweep_on_tune": {k: {m: v[m]["summary"] for m in MODES} for k, v in sweep.items()},
            "direction_tol_chosen_deg": float(chosen), "cap_met": cap_met,
            "selection_rule": "max whole-clip recall with whole-clip false-accept rate <= cap, tune seeds",
            "impact_margin_frames_on_tune_at_chosen_tol": score(tune, float(chosen))["hint"]["collision"][
                "t0_in_range_share_by_margin_frames"],
            "impact_margin_note": "margin 1 frame chosen by hand; tune-seed coverage shown as the synthetic check",
            "test": score(test, float(chosen)), "wall_s": time.perf_counter() - t}
