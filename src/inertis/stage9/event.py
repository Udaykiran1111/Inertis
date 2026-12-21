"""Stage 9 rigid-body reconstruction for one detected collision (Batch 4).

Road-plane metres only: a pixel-mode Stage 8 event cannot enter Stage 9 (no calibration until Stage 1d).
Inputs come from the Stage 8 contact window: pre-contact fits of the pair P, Q at t_cs and
post-separation fits of the anonymous bodies S1, S2 at t_ce, each with a covariance; mass ranges from the
class rule (8.2); e and mu ranges from config.

Per vehicle:
1. Measured pre-impact speed: |v(t_cs)| +/- k sigma.
2. Measured post-impact speed: |v(t_ce)| +/- k sigma, widened upwards by mu_max g (t_ce - t_cs) because the
   impact lies somewhere in [t_cs, t_ce] and the slide only decelerates. Slide check (when the body comes to rest
   in view): v = sqrt(2 mu g d) over the mu range, with the same widening; fused with the measured value.
   "rest overlapping" pairs: post-impact speeds are "insufficient input quality".
3. Assignment (8.1 step 7): both P->S1/Q->S2 and P->S2/Q->S1. Momentum check: min over the mass ratio range of
   the chi2 of rho (vP - vS) + (vQ - vS'), with a friction allowance mu_max g (t_ce - t_cs) per vehicle. Keep the
   consistent ones; both -> union + "identity ambiguous across contact"; none -> union + "inconsistent: low trust".
4. Physics pre-impact speed (inverse): seeded sweep over masses, e, the line-of-impact normal (centre line of the
   pre-contact ground points +/- normal_sweep_deg) and the post velocities (k-sigma truncated Gaussian + impact-time
   widening); range = min..max of the sweep. "not identifiable" when the e range reaches 0 or most samples have
   non-separating post normal speeds.
5. Decision J: the physics inverse is a CONSISTENCY CHECK only. Reported ranges = measured
   (times the map scale range); no overlap with physics -> flag "inconsistent: low trust".
   Identity: a resolved identity from Stage 8 fixes the assignment; otherwise "identity ambiguous".
6. Closing speed |vP - vQ| (pre) and impact angle (between the pre-impact headings), measured, as ranges.
No fault, liability or blame output of any kind.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from inertis.stage8.contact import INSUFFICIENT
from inertis.stage9.fuse import INCONSISTENT, fuse, hull, intersect
from inertis.stage9.inverse import NOT_IDENTIFIABLE, identifiable, inverse_impact
from inertis.stage9.rigid import slide_speed, unit

from inertis.stage8.identity import AMBIGUOUS_ID  # noqa: E402,F401  (one definition)


def speed_interval(v: Sequence[float], cov: np.ndarray, k: float) -> list[float]:
    v = np.asarray(v, float)
    s = float(np.linalg.norm(v))
    u = v / s if s > 0 else np.array([1.0, 0.0])
    sd = float(np.sqrt(max(u @ cov @ u, 0.0)))
    return [max(0.0, s - k * sd), s + k * sd]


def _cov(b: dict[str, Any], key: str) -> np.ndarray:
    c = np.asarray(b[key], float)
    return np.diag(c) if c.ndim == 1 else c


def _rng_sample_v(rng: np.random.Generator, v: np.ndarray, cov: np.ndarray, k: float, n: int) -> np.ndarray:
    z = rng.standard_normal((n, 2))
    nz = np.linalg.norm(z, axis=1, keepdims=True)
    z = np.where(nz > k, z / nz * k, z)                     # truncate at k sigma (sweep stays inside the k-sigma ellipse)
    L = np.linalg.cholesky(cov + 1e-12 * np.eye(2))
    return v[None, :] + z @ L.T


def post_speed(b: dict[str, Any], dt_w: float, mu: Sequence[float], g: float, k: float) -> dict[str, Any]:
    """Measured and slide-based post-impact speed ranges for one post body."""
    allow = float(mu[1]) * g * dt_w
    lo, hi = speed_interval(b["v"], _cov(b, "cov_v"), k)
    meas = [lo, hi + allow]
    slide = None
    if b.get("rest_point") is not None:
        d = float(np.linalg.norm(np.asarray(b["rest_point"]) - np.asarray(b["p"])))
        sd = float(np.sqrt(np.trace(_cov(b, "cov_p")) + np.trace(_cov(b, "rest_cov"))))
        s = slide_speed(np.array([max(0.0, d - k * sd), d + k * sd]), np.array([mu[0], mu[1]]), g)
        slide = [float(s[0]), float(s[1]) + allow]
    rng, src, flags = fuse(meas, slide)
    return {"measured_mps": meas, "slide_mps": slide, "range_mps": rng, "source": src, "flags": flags}


def momentum_check(pre: list[dict[str, Any]], post_pair: list[dict[str, Any]], masses: list[Sequence[float]],
                   allow: float, cfg: dict[str, Any]) -> dict[str, Any]:
    """min over rho = mP/mQ in its range of chi2 of rho (vP - vS_P) + (vQ - vS_Q)."""
    dP = np.asarray(pre[0]["v"]) - np.asarray(post_pair[0]["v"])
    dQ = np.asarray(pre[1]["v"]) - np.asarray(post_pair[1]["v"])
    cP = _cov(pre[0], "cov_v") + _cov(post_pair[0], "cov_v") + allow ** 2 * np.eye(2)
    cQ = _cov(pre[1], "cov_v") + _cov(post_pair[1], "cov_v") + allow ** 2 * np.eye(2)
    r_lo, r_hi = masses[0][0] / masses[1][1], masses[0][1] / masses[1][0]
    best = (np.inf, None)
    for rho in np.geomspace(r_lo, r_hi, int(cfg["mass_ratio_grid_n"])):
        r = rho * dP + dQ
        c2 = float(r @ np.linalg.solve(rho ** 2 * cP + cQ, r))
        if c2 < best[0]:
            best = (c2, float(rho))
    return {"chi2_min": best[0], "mass_ratio_at_min": best[1], "consistent": best[0] <= float(cfg["momentum_chi2_max"])}


def physics_pre(pre: list[dict[str, Any]], post_pair: list[dict[str, Any]], masses: list[Sequence[float]],
                e_rng: Sequence[float], dt_w: float, mu: Sequence[float], g: float, cfg: dict[str, Any],
                rng: np.random.Generator) -> dict[str, Any]:
    """Inverse sweep for one assignment. Returns speed ranges for P and Q and the closing speed."""
    if not identifiable(tuple(e_rng), cfg):
        return {"status": NOT_IDENTIFIABLE, "reason": f"e range starts at {e_rng[0]} < e_identifiable_min"}
    n_s, k = int(cfg["n_samples"]), float(cfg["k_sigma"])
    m1 = rng.uniform(masses[0][0], masses[0][1], n_s)
    m2 = rng.uniform(masses[1][0], masses[1][1], n_s)
    e = rng.uniform(e_rng[0], e_rng[1], n_s)
    c = np.asarray(pre[1]["p"]) - np.asarray(pre[0]["p"])          # centre line P -> Q at t_cs
    th = np.arctan2(c[1], c[0]) + np.radians(rng.uniform(-1, 1, n_s) * float(cfg["normal_sweep_deg"]))
    n = unit(th)
    vs = []
    for b in post_pair:
        v = np.asarray(b["v"], float)
        x = _rng_sample_v(rng, v, _cov(b, "cov_v"), k, n_s)
        sp = np.linalg.norm(x, axis=1, keepdims=True)
        x = x + np.where(sp > 0, x / np.maximum(sp, 1e-12), 0.0) * rng.uniform(0, float(mu[1]) * g * dt_w, (n_s, 1))
        vs.append(x)
    v1, v2, ok = inverse_impact(vs[0], vs[1], m1, m2, e, n)
    share_bad = 1.0 - float(np.mean(ok))
    if share_bad > float(cfg["max_unphysical_share"]):
        return {"status": NOT_IDENTIFIABLE, "reason": f"{share_bad:.2f} of samples have non-separating post normal speeds"}
    s1, s2 = np.linalg.norm(v1[ok], axis=1), np.linalg.norm(v2[ok], axis=1)
    cl = np.linalg.norm(v1[ok] - v2[ok], axis=1)
    return {"status": "ok", "speed_mps": [[float(s1.min()), float(s1.max())], [float(s2.min()), float(s2.max())]],
            "closing_mps": [float(cl.min()), float(cl.max())], "unphysical_share": share_bad, "n_used": int(ok.sum())}


def _closing_measured(pre: list[dict[str, Any]], k: float) -> list[float]:
    d = np.asarray(pre[0]["v"]) - np.asarray(pre[1]["v"])
    return speed_interval(d, _cov(pre[0], "cov_v") + _cov(pre[1], "cov_v"), k)


def _impact_angle(pre: list[dict[str, Any]], k: float, vmin: float) -> list[float] | None:
    hs, sds = [], []
    for b in pre:
        v = np.asarray(b["v"], float)
        lo, _ = speed_interval(v, _cov(b, "cov_v"), k)
        if lo <= vmin:
            return None
        s = float(np.linalg.norm(v))
        hs.append(np.arctan2(v[1], v[0]))
        sds.append(float(np.sqrt(np.max(np.diag(_cov(b, "cov_v"))))) / s)
    a = float(np.degrees(abs((hs[0] - hs[1] + np.pi) % (2 * np.pi) - np.pi)))
    w = float(np.degrees(k * np.hypot(*sds)))
    return [max(0.0, a - w), min(180.0, a + w)]


def rigid_event(inp: dict[str, Any], phys: dict[str, Any]) -> dict[str, Any]:
    """Stage 9 rigid-body outputs for one event (metres). See the module docstring."""
    cfg = phys["stage9"]
    g, k = float(phys["g"]), float(cfg["k_sigma"])
    mu = phys["surface"][cfg["surface"]]["mu_range"]
    e_rng = inp.get("e_range") or phys["restitution"]["sweep"]
    dt_w = float(inp["t_ce"] - inp["t_cs"])
    allow = float(mu[1]) * g * dt_w
    pre, post, masses = inp["pre"], inp["post"], inp["mass_range_kg"]
    rng = np.random.default_rng(int(cfg["seed"]))
    flags: list[str] = list(inp.get("flags", []))
    post_ok = not inp.get("post_insufficient", False)

    pre_meas = [speed_interval(b["v"], _cov(b, "cov_v"), k) for b in pre]
    post_sp = [post_speed(b, dt_w, mu, g, k) for b in post] if post_ok else None
    if post_sp:
        for x in post_sp:
            for f in x["flags"]:
                if f not in flags:
                    flags.append(f)

    assigns = []
    for perm in ((0, 1), (1, 0)):
        pair = [post[perm[0]], post[perm[1]]]
        mc = momentum_check(pre, pair, masses, allow, cfg)
        ph = physics_pre(pre, pair, masses, e_rng, dt_w, mu, g, cfg, rng) if post_ok else \
            {"status": INSUFFICIENT, "reason": "post-impact speeds insufficient (rest overlapping)"}
        assigns.append({"assignment": {str(pre[i]["track_id"]): post[perm[i]]["track_id"] for i in range(2)},
                        "perm": perm, "momentum": mc, "physics": ph})
    kept = [a for a in assigns if a["momentum"]["consistent"]]
    resolved = inp.get("identity_resolved")
    if resolved is not None:
        # decision K: identity resolved by colour + path cues; momentum is reported, not used to override it
        kept = [a for a in assigns if a["assignment"] == {str(k2): int(v2) for k2, v2 in resolved.items()}]
        if not kept[0]["momentum"]["consistent"]:
            flags.append(INCONSISTENT)
    else:
        flags.append(AMBIGUOUS_ID)
        if not kept:
            flags.append(INCONSISTENT)
            kept = assigns
    s_lo, s_hi = (float(x) for x in inp.get("scale_range", (1.0, 1.0)))

    vmax_lo = float(cfg["max_plausible_speed_lower_mps"])

    def sc(r: list[float] | None, net: bool = True) -> list[float] | None:
        """Scale range applied; decision N plausibility net on REPORTED ranges: lower bound > vmax_lo ->
        no number + flag (not applied to the physics consistency-check range)."""
        if r is None:
            return None
        out = [r[0] * s_lo, r[1] * s_hi]
        if net and out[0] > vmax_lo:
            if INCONSISTENT not in flags:
                flags.append(INCONSISTENT)
            if "implausible speed (lower bound above max_plausible_speed_lower_mps)" not in flags:
                flags.append("implausible speed (lower bound above max_plausible_speed_lower_mps)")
            return None
        return out

    def check(meas: list[float] | None, ph: list[float] | None) -> str:
        """Decision J: physics inverse = consistency check only; the reported range is the measured one."""
        if ph is None or meas is None:
            return "not checked"
        if intersect(meas, ph) is None:
            if INCONSISTENT not in flags:
                flags.append(INCONSISTENT)
            return "inconsistent"
        return "consistent"

    vehicles = []
    for i in range(2):
        ph_ranges = [a["physics"]["speed_mps"][i] for a in kept if a["physics"]["status"] == "ok"]
        ph_status = "ok" if ph_ranges else (kept[0]["physics"]["status"])
        ph = hull(*ph_ranges) if ph_ranges else None
        if post_sp is None:
            post_rng, post_status = None, INSUFFICIENT
        else:
            post_rng = hull(*[post_sp[a["perm"][i]]["range_mps"] for a in kept])
            post_status = "ok"
        pre_rep, post_rep = sc(pre_meas[i]), sc(post_rng)
        vehicles.append({
            "track_id": pre[i]["track_id"], "class": inp.get("classes", [None, None])[i],
            "mass_range_kg": list(map(float, masses[i])), "stage9_path": "rigid_body",
            "pre_impact_speed_measured_mps": sc(pre_meas[i], net=False),
            "pre_impact_speed_physics_mps": sc(ph, net=False), "physics_status": ph_status,
            "physics_check": check(pre_meas[i], ph),
            "pre_impact_speed_range_mps": pre_rep, "pre_source": "measured" if pre_rep else INCONSISTENT,
            "post_bodies": sorted({post[a["perm"][i]]["track_id"] for a in kept}),
            "post_impact_speed_range_mps": post_rep,
            "post_status": post_status if (post_rep is not None or post_rng is None) else INCONSISTENT})
    cl_meas = _closing_measured(pre, k)
    cl_ph = hull(*[a["physics"]["closing_mps"] for a in kept if a["physics"]["status"] == "ok"]) \
        if any(a["physics"]["status"] == "ok" for a in kept) else None
    cl_check = check(cl_meas, cl_ph)
    ang = _impact_angle(pre, k, float(cfg["heading_min_speed_mps"]))
    return {"path": "rigid_body", "units": "m, m/s", "t_window_s": [inp["t_cs"], inp["t_ce"]],
            "scale_range": [s_lo, s_hi], "vehicles": vehicles, "post_bodies": [
                {"track_id": b["track_id"], **(post_sp[j] if post_sp else {"range_mps": None, "status": INSUFFICIENT})}
                for j, b in enumerate(post)],
            "assignments": [{k2: v for k2, v in a.items() if k2 != "perm"} for a in assigns],
            "kept_assignments": [a["assignment"] for a in kept],
            "identity": "resolved" if resolved is not None else AMBIGUOUS_ID,
            "closing_speed_range_mps": sc(cl_meas), "closing_source": "measured", "closing_physics_mps": sc(cl_ph, net=False),
            "closing_physics_check": cl_check,
            "impact_angle_range_deg": ang, "impact_angle_status": "ok" if ang else INSUFFICIENT,
            "flags": flags, "e_range": list(map(float, e_rng)), "mu_range": list(map(float, mu))}
