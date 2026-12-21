"""A2: post-impact motion for display, grounded in the job's own data, never in invented numbers.

For each of the two collision vehicles (Vehicle A / B):
  * the measured track is kept exactly as it is (the viewer draws it; this module never moves a measured pose);
  * if its measured track after the contact is shorter than postimpact.min_post_track_s AND it ends before the clip
    ends (the vehicle was lost, not the video), it is continued from its last measured pose (the viewer's own
    display-smoothed end pose, ported here) along its outgoing heading:
      - until the contact time at its tracked end speed (pre-contact continuation),
      - after the contact: speed blends (blend_s) to the Stage 9 post-impact speed (midpoint of the replay's
        post_impact_speed_mps range) or, where Stage 9 has no post-impact speed, stays at the tracked end speed
        (stated as the source), and decelerates with friction g * mu (midpoint of config/physics.yaml
        surface.<surface>.mu_range) until it stops;
      - yaw: direction from the off-centre contact (lever = contact point - vehicle centre, push = away from the
        other vehicle), amount yaw_max_deg x lever / half length (ASSUMPTION, display), spread over the post-contact
        travel, so it ends when the vehicle stops;
      - oriented-box separation: where the boxes of A and B would overlap during an extrapolated part, the
        extrapolated vehicle is moved apart by the minimum translation, ramped in smoothly (never a jump); measured
        poses never move;
  * the range of final stopping positions (Stage 9 speed range x friction range) is given as a fan.
Output: <job>/report_files/motion.json (schema inertis-motion-1). The viewer applies the relative samples to its own end
pose (so the join is exact); the report diagrams use the absolute samples.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import yaml

from inertis.report.common import ROOT, report_cfg

SCHEMA = "inertis-motion-1"


# ------------------------------------------------------------------------------------------------ display port
def _win(ts: list[float], i: int, half: float) -> tuple[int, int]:
    j0 = j1 = i
    while j0 > 0 and ts[i] - ts[j0 - 1] <= half:
        j0 -= 1
    while j1 < len(ts) - 1 and ts[j1 + 1] - ts[i] <= half:
        j1 += 1
    return j0, j1


def smooth_path(pts: list[dict[str, Any]], half: float) -> np.ndarray:
    ts = [p["t"] for p in pts]
    xy = np.array([[p["x_m"], p["y_m"]] for p in pts], float)
    out = np.empty_like(xy)
    for i in range(len(pts)):
        j0, j1 = _win(ts, i, half)
        out[i] = xy[j0:j1 + 1].mean(axis=0)
    return out


def _angdiff(a: float, b: float) -> float:
    d = b - a
    while d > math.pi:
        d -= 2 * math.pi
    while d < -math.pi:
        d += 2 * math.pi
    return d


def headings(pts: list[dict[str, Any]], S: np.ndarray, half: float, vmin: float, max_turn_deg_s: float) -> np.ndarray:
    """Port of the viewer's headings() (app/static/viewer/viewer.js): radians, atan2(dy, dx) of motion."""
    ts, n = [p["t"] for p in pts], len(pts)
    raw: list[float | None] = [None] * n
    last = None
    for i in range(n):
        j0, j1 = _win(ts, i, half)
        dx, dy, dt = S[j1, 0] - S[j0, 0], S[j1, 1] - S[j0, 1], ts[j1] - ts[j0]
        if dt > 0 and math.hypot(dx, dy) / dt >= vmin:
            last = math.atan2(dy, dx)
        raw[i] = last
    first = next((x for x in raw if x is not None), 0.0)
    un: list[float] = []
    for i in range(n):
        h = first if raw[i] is None else raw[i]
        un.append(h if i == 0 else un[i - 1] + _angdiff(un[i - 1], h))
    avg = []
    for i in range(n):
        j0, j1 = _win(ts, i, half)
        avg.append(sum(un[j0:j1 + 1]) / (j1 - j0 + 1))
    wmax = math.radians(max_turn_deg_s)
    for i in range(1, n):
        lim = wmax * max(0.0, ts[i] - ts[i - 1])
        avg[i] = avg[i - 1] + max(-lim, min(lim, avg[i] - avg[i - 1]))
    return np.array(avg)


# ------------------------------------------------------------------------------------------------ oriented boxes
def box_corners(x: float, y: float, h: float, L: float, W: float) -> np.ndarray:
    c, s = math.cos(h), math.sin(h)
    ax, ay = np.array([c, s]) * L / 2, np.array([-s, c]) * W / 2
    p = np.array([x, y])
    return np.array([p + ax + ay, p + ax - ay, p - ax - ay, p - ax + ay])


def overlap_mtv(b1: np.ndarray, b2: np.ndarray) -> tuple[float, np.ndarray]:
    """Separating-axis test for two rectangles. Returns (depth, unit axis pushing b1 away from b2); depth <= 0: apart."""
    best, axis = math.inf, np.zeros(2)
    for B in (b1, b2):
        for k in range(2):
            e = B[k + 1] - B[k]
            a = np.array([-e[1], e[0]]) / (np.linalg.norm(e) or 1.0)
            p1, p2 = b1 @ a, b2 @ a
            d = min(p1.max(), p2.max()) - max(p1.min(), p2.min())
            if d <= 0:
                return d, a
            if d < best:
                best, axis = d, a
    if (b1.mean(axis=0) - b2.mean(axis=0)) @ axis < 0:
        axis = -axis
    return best, axis


def _smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


# ------------------------------------------------------------------------------------------------ plan
def mu_range(surface: str | None = None) -> tuple[list[float], float]:
    phys = yaml.safe_load((ROOT / "config" / "physics.yaml").read_text(encoding="utf-8"))
    s = surface or report_cfg()["postimpact"]["surface"]
    return [float(x) for x in phys["surface"][s]["mu_range"]], float(phys["g"])


def _profile(tau_c: float, v0: float, v1: float, decel: float, blend: float, dt: float, tmax: float) -> tuple[list[float], list[float]]:
    """Distance s(tau) at the sample times; speed v0 until tau_c, then blends to v1 over blend while decelerating."""
    taus, ss, s, tau = [0.0], [0.0], 0.0, 0.0
    def speed(t: float) -> float:
        if t < tau_c:
            return v0
        u = t - tau_c
        return max(0.0, v0 + (v1 - v0) * min(1.0, u / blend if blend > 0 else 1.0) - decel * u)
    while tau < tmax:
        a = speed(tau)
        tau += dt
        b = speed(tau)
        s += 0.5 * (a + b) * dt
        taus.append(tau)
        ss.append(s)
        if tau > tau_c and b <= 0.0:
            break
    return taus, ss


def _stop_dist(tau_c: float, v0: float, v1: float, decel: float, blend: float, dt: float, tmax: float) -> float:
    taus, ss = _profile(tau_c, v0, v1, decel, blend, dt, tmax)
    return ss[-1]


def plan(rep: dict[str, Any], cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    pc = (cfg or report_cfg())["postimpact"]
    (mu_lo, mu_hi), g = mu_range(pc["surface"])
    mu_mid = (mu_lo + mu_hi) / 2
    cw = rep.get("contact_window") or {}
    tr = cw.get("t_range_s") or rep.get("impact_time_range_s")
    t_c = (float(tr[0]) + float(tr[1])) / 2 if tr else None
    region = (cw.get("region") or {}).get("road_xy_m")
    clip_end = float((rep.get("time_range_s") or [0, 0])[1])
    half = float(pc["smooth_window_s"]) / 2
    dt = 1.0 / float(pc["sample_hz"])
    out: dict[str, Any] = {"schema": SCHEMA, "t_contact": t_c, "contact_xy": region, "clip_end_s": clip_end,
                           "friction": {"surface": pc["surface"], "mu_range": [mu_lo, mu_hi], "mu_mid": mu_mid, "g": g,
                                        "source": "config/physics.yaml (ASSUMPTION values, as used by Stage 9)"},
                           "label": pc["label"], "vehicles": {}}
    pairs = [v for v in rep.get("vehicles", []) if v.get("points")][:2]
    base: dict[int, dict[str, Any]] = {}
    for v in pairs:
        pts = sorted(v["points"], key=lambda p: p["t"])
        S = smooth_path(pts, half)
        H = headings(pts, S, half, float(pc["heading_min_speed_mps"]), float(pc["max_turn_rate_deg_s"]))
        t_end = float(pts[-1]["t"])
        dims = v.get("display_dims_m") or {"L": 4.5, "W": 1.8}
        info: dict[str, Any] = {"track_id": v["id"], "t_track_end": t_end, "dims": {"L": float(dims["L"]), "W": float(dims["W"])},
                                "S": S, "H": H, "ts": [p["t"] for p in pts]}
        post_s = None if t_c is None else max(0.0, t_end - t_c)
        cut = t_end < clip_end - float(pc["end_margin_s"])
        if t_c is None:
            info["reason"] = "no contact time in the replay: nothing to continue"
        elif post_s >= float(pc["min_post_track_s"]):
            info["reason"] = f"measured track covers {post_s:.2f} s after the contact (>= {pc['min_post_track_s']} s): shown as measured"
        elif not cut:
            info["reason"] = "the track runs to the end of the video: shown as measured"
        else:
            info["extend"] = True
            rel = (f"{t_c - t_end:.2f} s before the contact time" if t_end < t_c
                   else f"{post_s:.2f} s after the contact time (< {pc['min_post_track_s']} s)")
            info["reason"] = f"measured track ends at {t_end:.2f} s, {rel}, before the end of the video: continued, drawn dashed"
        base[v["id"]] = info
        out["vehicles"][str(v["id"])] = {"track_id": v["id"], "extrapolated": bool(info.get("extend")), "reason": info["reason"],
                                         "t_track_end": t_end}
    # base (unseparated) extrapolations
    for v in pairs:
        b = base[v["id"]]
        if not b.get("extend"):
            continue
        S, H, ts = b["S"], b["H"], b["ts"]
        n = len(ts)
        t_end = ts[-1]
        j0 = next(j for j in range(n) if ts[j] >= t_end - float(pc["end_window_s"]))
        v_track = float(np.linalg.norm(S[-1] - S[j0]) / (t_end - ts[j0])) if t_end > ts[j0] else 0.0
        rng = (v.get("post_impact_speed_mps") or {}).get("range")
        if rng:
            v_lo, v_hi = float(rng[0]), float(rng[1])
            src = "Stage 9 post-impact speed range (midpoint used for the path)"
        else:
            v_lo = v_hi = v_track
            src = "tracked speed at the end of the track (Stage 9 post-impact speed not available)"
        v_mid = (v_lo + v_hi) / 2
        tau_c = max(0.0, t_c - t_end)
        decel = g * mu_mid
        taus, ss = _profile(tau_c, v_track, v_mid, decel, float(pc["blend_s"]), dt, float(pc["max_extrapolate_s"]))
        stops = [_stop_dist(tau_c, v_track, vv, g * mu, float(pc["blend_s"]), dt, float(pc["max_extrapolate_s"]))
                 for vv in (v_lo, v_hi) for mu in (mu_lo, mu_hi)]
        b.update(p0=S[-1].copy(), h0=float(H[-1]), taus=np.array(taus), s=np.array(ss), tau_c=tau_c, v_track=v_track,
                 v_lo=v_lo, v_hi=v_hi, v_mid=v_mid, speed_source=src, decel=decel, stop_range=[min(stops), max(stops)],
                 yaw=np.zeros(len(taus)), off=np.zeros((len(taus), 2)), comps=[])
    ids = [v["id"] for v in pairs]

    def pose(vid: int, t: float, with_off: bool = True) -> tuple[float, float, float] | None:
        b = base[vid]
        ts = b["ts"]
        if t < ts[0]:
            return None
        if t <= ts[-1]:
            i = int(np.searchsorted(ts, t, side="right")) - 1
            i = min(i, len(ts) - 2) if len(ts) > 1 else 0
            if len(ts) == 1:
                return float(b["S"][0, 0]), float(b["S"][0, 1]), float(b["H"][0])
            u = (t - ts[i]) / (ts[i + 1] - ts[i]) if ts[i + 1] > ts[i] else 0.0
            P = b["S"][i] + u * (b["S"][i + 1] - b["S"][i])
            return float(P[0]), float(P[1]), float(b["H"][i] + u * (b["H"][i + 1] - b["H"][i]))
        if not b.get("extend"):
            if t - ts[-1] <= float(pc["fade_after_track_end_s"]):
                return float(b["S"][-1, 0]), float(b["S"][-1, 1]), float(b["H"][-1])
            return None
        tau = t - ts[-1]
        k = int(np.argmin(np.abs(b["taus"] - tau)))         # nearest sample (the grid shares the sample times)
        s, yaw = b["s"][k], b["yaw"][k]
        d = np.array([math.cos(b["h0"]), math.sin(b["h0"])])
        P = b["p0"] + s * d + (b["off"][k] if with_off else 0)
        return float(P[0]), float(P[1]), b["h0"] + float(yaw)

    # yaw from the contact geometry
    if region is not None and len(ids) == 2:
        for vid, oid in ((ids[0], ids[1]), (ids[1], ids[0])):
            b = base[vid]
            if not b.get("extend"):
                continue
            me, other = pose(vid, t_c), pose(oid, t_c)
            if me is None or other is None:
                b["yaw_note"] = "no yaw: the other vehicle has no pose at the contact time"
                continue
            r = np.array(region) - np.array(me[:2])
            nvec = np.array(me[:2]) - np.array(other[:2])
            nn = np.linalg.norm(nvec)
            if nn < 1e-6:
                continue
            nvec /= nn
            cross = r[0] * nvec[1] - r[1] * nvec[0]
            lever = min(1.0, abs(cross) / (b["dims"]["L"] / 2))
            total = math.radians(float(pc["yaw_max_deg"])) * lever * (1 if cross > 0 else -1)
            k_c = int(np.searchsorted(b["taus"], b["tau_c"]))
            s_c, s_e = b["s"][min(k_c, len(b["s"]) - 1)], b["s"][-1]
            frac = np.clip((b["s"] - s_c) / (s_e - s_c), 0, 1) if s_e - s_c > 1e-6 else np.zeros(len(b["s"]))
            frac[: k_c] = 0.0
            b["yaw"] = total * frac
            b["yaw_total_deg"] = math.degrees(total)
            b["yaw_note"] = (f"direction from the off-centre contact (lever {abs(cross):.2f} m of half length "
                             f"{b['dims']['L'] / 2:.2f} m); amount = {pc['yaw_max_deg']} deg x lever share (ASSUMPTION, display)")

    # oriented-box separation (extrapolated parts only)
    remaining: list[dict[str, Any]] = []
    if len(ids) == 2 and any(base[i].get("extend") for i in ids):
        t_lo = min(base[i]["ts"][-1] for i in ids if base[i].get("extend"))
        t_hi = max(base[i]["ts"][-1] + base[i]["taus"][-1] for i in ids if base[i].get("extend"))
        grid = np.arange(t_lo, t_hi + 1e-9, dt)
        margin, ramp_min = float(pc["separation_margin_m"]), float(pc["min_ramp_s"])
        for _ in range(int(pc["separation_iter"])):
            worst = None
            for t in grid:
                pa, pb = pose(ids[0], t), pose(ids[1], t)
                if pa is None or pb is None:
                    continue
                movers = [i for i in ids if base[i].get("extend") and t > base[i]["ts"][-1]]
                if not movers:
                    continue
                ba = box_corners(*pa, base[ids[0]]["dims"]["L"], base[ids[0]]["dims"]["W"])
                bb = box_corners(*pb, base[ids[1]]["dims"]["L"], base[ids[1]]["dims"]["W"])
                depth, ax = overlap_mtv(ba, bb)
                if depth > 0 and (worst is None or depth > worst[1]):
                    worst = (t, depth, ax, movers)
            if worst is None:
                break
            t, depth, ax, movers = worst
            share = (depth + margin) / len(movers)
            for i in movers:
                b = base[i]
                sign = 1.0 if i == ids[0] else -1.0
                tau_k = t - b["ts"][-1]
                ramp = max(tau_k, ramp_min)
                prof = np.array([_smoothstep(tau / ramp) for tau in b["taus"]])
                b["off"] = b["off"] + np.outer(prof, sign * share * ax)
                b["comps"].append({"t": round(float(t), 3), "push_m": round(float(share), 3)})
        for t in grid:
            pa, pb = pose(ids[0], t), pose(ids[1], t)
            if pa is None or pb is None:
                continue
            depth, _ = overlap_mtv(box_corners(*pa, base[ids[0]]["dims"]["L"], base[ids[0]]["dims"]["W"]),
                                   box_corners(*pb, base[ids[1]]["dims"]["L"], base[ids[1]]["dims"]["W"]))
            if depth > 1e-3 and any(base[i].get("extend") and t > base[i]["ts"][-1] for i in ids):
                remaining.append({"t": round(float(t), 3), "depth_m": round(float(depth), 3)})
    out["separation"] = {"remaining_overlaps": remaining[:20], "n_remaining": len(remaining),
                         "note": "boxes = display dims at the display-smoothed pose; measured poses are never moved"}

    for v in pairs:
        b = base[v["id"]]
        e = out["vehicles"][str(v["id"])]
        if not b.get("extend"):
            continue
        d = np.array([math.cos(b["h0"]), math.sin(b["h0"])])
        absx = [[round(b["ts"][-1] + float(tau), 4), *(round(float(c), 4) for c in (b["p0"] + s * d + o)), round(b["h0"] + float(y), 5)]
                for tau, s, y, o in zip(b["taus"], b["s"], b["yaw"], b["off"])]
        lo, hi = b["stop_range"]
        o_end = b["off"][-1]
        fan = [list(map(float, b["p0"] + lo * d + o_end + sgn * np.array([-d[1], d[0]]) * b["dims"]["W"] / 2)) for sgn in (1, -1)] + \
              [list(map(float, b["p0"] + hi * d + o_end + sgn * np.array([-d[1], d[0]]) * b["dims"]["W"] / 2)) for sgn in (-1, 1)]
        e.update({
            "start_t": b["ts"][-1], "end_t": round(b["ts"][-1] + float(b["taus"][-1]), 4),
            "contact_offset_s": round(b["tau_c"], 4), "h0_rad": b["h0"], "start_xy": [float(b["p0"][0]), float(b["p0"][1])],
            "speed_source": b["speed_source"], "v_track_mps": round(b["v_track"], 3),
            "v_post_mps": {"lo": round(b["v_lo"], 3), "hi": round(b["v_hi"], 3), "mid": round(b["v_mid"], 3)},
            "decel_mps2": round(b["decel"], 3), "length_m": round(float(b["s"][-1]), 3),
            "stop_range_m": [round(lo, 3), round(hi, 3)], "fan_xy": [[round(x, 4) for x in p] for p in fan],
            "yaw_total_deg": round(b.get("yaw_total_deg", 0.0), 2), "yaw_note": b.get("yaw_note", "no contact point: no yaw"),
            "separation_pushes": b["comps"],
            "rel": [[round(float(tau), 4), round(float(s), 4), round(float(y), 5), round(float(o[0]), 4), round(float(o[1]), 4)]
                    for tau, s, y, o in zip(b["taus"], b["s"], b["yaw"], b["off"])],
            "abs": absx,
        })
    return out
