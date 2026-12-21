"""Stage 9 rigid-body evaluation on seeded synthetic collisions (SIMULATED; says nothing about real footage).

Chain per scene: generator (held-out test seeds) -> Stage 8 -> Stage 9 on the detected event, with the synthetic top-down scale (1 / px_per_m) standing in for the
Stage 1d calibration. Nothing is tuned here: Stage 9 values are config ASSUMPTIONS. The normal-sweep
sensitivity is reported, not used to choose a value.
Caveat: the generator draws e, mu and car masses from the same ranges that Stage 9 sweeps, and places the two
cars along the impulse normal at t0, so coverage here is an upper bound for what real footage can give.
"""
from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np

from inertis.stage8.contact import CrashHint, TrackIndex
from inertis.stage8.detect import run_stage8
from inertis.stage8.motion import COLLISION
from inertis.stage9.adapter import inputs_from_stage8
from inertis.stage9.event import AMBIGUOUS_ID, rigid_event
from inertis.stage9.fuse import INCONSISTENT
from inertis_research.simulation.generator import generate

VEH = {"car", "truck", "bus", "motorcycle", "bicycle"}
LABEL = "SIMULATED held-out test (synthetic generator, not real footage)"


def _inside(r: list[float] | None, x: float) -> bool | None:
    return None if r is None else bool(r[0] - 1e-9 <= x <= r[1] + 1e-9)


def _ang(a: np.ndarray, b: np.ndarray) -> float:
    d = np.arctan2(a[1], a[0]) - np.arctan2(b[1], b[0])
    return float(np.degrees(abs((d + np.pi) % (2 * np.pi) - np.pi)))


def events(phys: dict[str, Any], base_seed: int, n: int) -> list[dict[str, Any]]:
    """Stage 8 on n synthetic collisions; keep detected events with the scene data Stage 9 needs."""
    out = []
    for i in range(n):
        seed = base_seed * 100_000 + i                       # same scene seeds as synth_eval (case index 0)
        dets, ft, tr = generate("collision", seed, phys)
        jit = float(np.random.default_rng(seed + 1).uniform(-0.5, 0.5))
        r = run_stage8(dets, phys, VEH, CrashHint(tr["t0"] + jit, tuple(tr["region_px"])), frame_times=ft)
        if r["status"] != COLLISION:
            continue
        cand = next(x for x in r["candidates"] if x.get("verdict") == COLLISION and x["pair"] == r["event"]["pair"])
        out.append({"seed": seed, "truth": tr, "ix": TrackIndex.build(dets, VEH, ft), "cand": cand})
    return out


def score(evs: list[dict[str, Any]], phys: dict[str, Any]) -> dict[str, Any]:
    m_per_px = 1.0 / float(phys["synth"]["px_per_m"])
    acc: dict[str, list[Any]] = {k: [] for k in (
        "pre_measured_in", "pre_measured_w", "pre_physics_in", "pre_physics_w", "pre_fused_in", "pre_fused_w",
        "post_in", "post_w", "closing_in", "closing_w", "angle_in", "angle_w")}
    status: dict[str, int] = {}
    flags: dict[str, int] = {}
    assign_ok = n_pair_ok = 0
    by_kind: dict[str, list[bool]] = {}
    for ev in evs:
        tr, cand = ev["truth"], ev["cand"]
        if sorted(cand["pair"]) != [1, 2]:
            continue
        n_pair_ok += 1
        s9 = rigid_event(inputs_from_stage8(ev["ix"], cand, phys, m_per_px), phys)
        for f in s9["flags"]:
            key = f.split(" (track")[0]
            flags[key] = flags.get(key, 0) + 1
        truth_assign = {"1": tr["post_ids"][0], "2": tr["post_ids"][1]}
        assign_ok += truth_assign in s9["kept_assignments"]
        for v in s9["vehicles"]:
            i = int(v["track_id"]) - 1
            sp_pre = float(np.linalg.norm(tr["v_pre"][i]))
            sp_post = float(np.linalg.norm(tr["v_post"][i]))
            status[v["physics_status"]] = status.get(v["physics_status"], 0) + 1
            for key, rng in (("pre_measured", v["pre_impact_speed_measured_mps"]),
                             ("pre_physics", v["pre_impact_speed_physics_mps"]),
                             ("pre_fused", v["pre_impact_speed_range_mps"])):
                if rng is not None:
                    acc[f"{key}_in"].append(_inside(rng, sp_pre))
                    acc[f"{key}_w"].append(rng[1] - rng[0])
            by_kind.setdefault(tr["kind"], []).append(bool(_inside(v["pre_impact_speed_range_mps"], sp_pre)))
            if v["post_impact_speed_range_mps"] is not None:
                acc["post_in"].append(_inside(v["post_impact_speed_range_mps"], sp_post))
                acc["post_w"].append(v["post_impact_speed_range_mps"][1] - v["post_impact_speed_range_mps"][0])
        cl_true = float(np.linalg.norm(np.subtract(tr["v_pre"][0], tr["v_pre"][1])))
        if s9["closing_speed_range_mps"] is not None:
            acc["closing_in"].append(_inside(s9["closing_speed_range_mps"], cl_true))
            acc["closing_w"].append(s9["closing_speed_range_mps"][1] - s9["closing_speed_range_mps"][0])
        if s9["impact_angle_range_deg"] is not None:
            a_true = _ang(np.array(tr["v_pre"][0]), np.array(tr["v_pre"][1]))
            acc["angle_in"].append(_inside(s9["impact_angle_range_deg"], a_true))
            acc["angle_w"].append(s9["impact_angle_range_deg"][1] - s9["impact_angle_range_deg"][0])

    def cov(k: str) -> dict[str, Any]:
        xs = acc[f"{k}_in"]
        ws = acc[f"{k}_w"]
        return {"n": len(xs), "truth_inside_share": float(np.mean(xs)) if xs else None,
                "width_median": float(np.median(ws)) if ws else None,
                "width_p90": float(np.percentile(ws, 90)) if ws else None}
    return {"n_events_correct_pair": n_pair_ok,
            "pre_impact_speed": {"measured": cov("pre_measured"), "physics": cov("pre_physics"), "fused": cov("pre_fused")},
            "post_impact_speed": cov("post"), "closing_speed": cov("closing"), "impact_angle_deg": cov("angle"),
            "physics_status_counts_per_vehicle": status, "flag_counts": flags,
            "true_assignment_kept_share": assign_ok / n_pair_ok if n_pair_ok else None,
            "fused_pre_inside_share_by_kind": {k: {"n": len(v), "share": float(np.mean(v))} for k, v in sorted(by_kind.items())},
            "n_inconsistent": flags.get(INCONSISTENT, 0), "n_identity_ambiguous": flags.get(AMBIGUOUS_ID, 0)}


def evaluate(phys: dict[str, Any], n: int | None = None) -> dict[str, Any]:
    s = phys["synth"]
    n = int(s["n_collisions"]) if n is None else n
    t = time.perf_counter()
    evs = events(phys, int(s["test_seed"]), n)
    main = score(evs, phys)
    sens = {}
    for deg in (0.0, 15.0, 30.0, 45.0):
        p2 = copy.deepcopy(phys)
        p2["stage9"]["normal_sweep_deg"] = deg
        r = score(evs, p2)["pre_impact_speed"]
        sens[str(deg)] = {"physics": r["physics"], "fused": r["fused"]}
    e_sens = {}
    for e_lo in (0.05, 0.1, 0.2):
        p2 = copy.deepcopy(phys)
        p2["restitution"]["sweep"] = [e_lo, float(phys["restitution"]["sweep"][1])]
        r = score(evs, p2)["pre_impact_speed"]
        e_sens[str(e_lo)] = {"physics": r["physics"], "fused": r["fused"]}
    return {"label": LABEL, "test_seed": int(s["test_seed"]), "n_collisions": n, "n_detected_stage8_hint": len(evs),
            "units": "m, m/s (synthetic top-down scale stands in for calibration)",
            "result": main, "normal_sweep_sensitivity_report_only": sens,
            "e_lower_end_sensitivity_report_only": e_sens,
            "caveat": "Generator draws e, mu and masses from the same ranges Stage 9 sweeps and places the cars along "
                      "the impulse normal at t0; coverage here is optimistic for real footage.",
            "wall_s": time.perf_counter() - t}
