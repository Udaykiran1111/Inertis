"""Synthetic two-vehicle scenes rendered as tracker output (pixel boxes, track IDs, real timestamps).

Pure numpy, seeded. Top-down metres -> pixels (px_per_m); boxes are the axis-aligned bounds of the
vehicle footprint, extended upwards by persp_height_m to mimic an oblique camera (so side-by-side
vehicles overlap in the image, as on real CCTV). All parameters are in config/physics.yaml `synth`.

Cases
- collision: approach at constant velocity, impulse along the relative-velocity line with restitution e,
  then friction slide. During contact one box is lost and the other is a merged box; afterwards each body is
  either tracked continuously (same ID, p_continuous_track) or lost for post_dropout_s and re-born with a
  new ID; IDs may swap (p_id_swap).
- Hard negatives (no two-vehicle collision): pass_by (overtaking with occlusion), id_swap (IDs swap at the
  closest approach, no contact), single_vehicle (one vehicle hits a fixed object while another passes),
  hard_brake (braking up to 0.8 mu g beside another vehicle), lane_change (lane change next to another vehicle).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from inertis.detect.yolo_track import Detection

CASES_POS = ("collision",)
CASES_NEG = ("pass_by", "id_swap", "single_vehicle", "hard_brake", "lane_change")
State = Callable[[float], tuple[np.ndarray, float]]


@dataclass
class Vehicle:
    L: float
    W: float
    mass: float
    state: State          # t -> (position m, heading rad)


def _u(rng: np.random.Generator, r: Any) -> float:
    return float(rng.uniform(r[0], r[1]))


def piecewise(p0: np.ndarray, v_pre: np.ndarray, t0: float, after: State | None) -> State:
    """Constant velocity before t0 (p(t0) = p0), then `after` (defined for t >= t0)."""
    head = float(np.arctan2(v_pre[1], v_pre[0]))

    def f(t: float) -> tuple[np.ndarray, float]:
        if t < t0 or after is None:
            return p0 + v_pre * (t - t0), head
        return after(t)
    return f


def slide(p0: np.ndarray, v0: np.ndarray, t0: float, decel: float, heading: float) -> State:
    """Straight deceleration from velocity v0 at t0 until rest."""
    sp = float(np.linalg.norm(v0))
    d = v0 / sp if sp > 0 else np.zeros(2)

    def f(t: float) -> tuple[np.ndarray, float]:
        tau = min(max(t - t0, 0.0), sp / decel if decel > 0 else np.inf)
        return p0 + d * (sp * tau - 0.5 * decel * tau ** 2), heading
    return f


def render_box(v: Vehicle, t: float, s: dict[str, Any]) -> np.ndarray:
    p, h = v.state(t)
    c, sn = abs(np.cos(h)), abs(np.sin(h))
    hx, hy = 0.5 * (v.L * c + v.W * sn), 0.5 * (v.L * sn + v.W * c)
    k = float(s["px_per_m"])
    return np.array([(p[0] - hx) * k, (p[1] - hy - float(s["persp_height_m"])) * k, (p[0] + hx) * k, (p[1] + hy) * k])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def timestamps(rng: np.random.Generator, s: dict[str, Any]) -> np.ndarray:
    dts = rng.choice(np.array(s["dt_choices_s"], float), size=400, p=np.array(s["dt_probs"], float))
    t = np.concatenate([[0.0], np.cumsum(dts)])
    return t[t <= float(s["duration_s"])]


def _car(rng: np.random.Generator, s: dict[str, Any]) -> tuple[float, float, float]:
    return _u(rng, s["car_length_m"]), _u(rng, s["car_width_m"]), _u(rng, s["car_mass_kg"])


def _collision(rng: np.random.Generator, s: dict[str, Any], t0: float, g: float) -> tuple[list[Vehicle], dict[str, Any]]:
    kind = str(rng.choice(["rear_end", "crossing", "angled", "head_on"]))
    s1 = _u(rng, s["speed_mps"])
    th1 = float(rng.uniform(-0.3, 0.3))
    if kind == "rear_end":
        s1 = max(s1, float(s["speed_mps"][0]) + 3.0)
        s2, th2 = s1 - float(rng.uniform(3.0, s1 - 1.0)), th1
    else:
        s2 = _u(rng, s["speed_mps"])
        th2 = th1 + {"crossing": np.pi / 2 * rng.choice([-1, 1]), "angled": np.pi / 4 * rng.choice([-1, 1]),
                     "head_on": np.pi}[kind]
    v1 = s1 * np.array([np.cos(th1), np.sin(th1)])
    v2 = s2 * np.array([np.cos(th2), np.sin(th2)])
    (L1, W1, m1), (L2, W2, m2) = _car(rng, s), _car(rng, s)
    rel = v1 - v2
    n = rel / np.linalg.norm(rel)
    D = 0.5 * (L1 + L2) * 0.8 if kind in ("rear_end", "head_on") else 0.5 * (L1 + W2)
    c = np.array([25.0, 15.0])
    p1, p2 = c - n * D / 2, c + n * D / 2
    e, mu = _u(rng, s["restitution"]), _u(rng, s["mu"])
    vn = float(rel @ n)
    v1p = v1 - (1 + e) * m2 / (m1 + m2) * vn * n
    v2p = v2 + (1 + e) * m1 / (m1 + m2) * vn * n
    a = mu * g
    veh = [Vehicle(L1, W1, m1, piecewise(p1, v1, t0, slide(p1, v1p, t0, a, th1))),
           Vehicle(L2, W2, m2, piecewise(p2, v2, t0, slide(p2, v2p, t0, a, th2)))]
    truth = {"kind": kind, "e": e, "mu": mu, "masses": [m1, m2], "v_pre": [v1.tolist(), v2.tolist()],
             "v_post": [v1p.tolist(), v2p.tolist()], "contact_m": c.tolist()}
    return veh, truth


def _two_lane(rng: np.random.Generator, s: dict[str, Any], t0: float, g: float, case: str) -> tuple[list[Vehicle], dict[str, Any]]:
    off = _u(rng, s["lane_offset_m"])
    (L1, W1, m1), (L2, W2, m2) = _car(rng, s), _car(rng, s)
    sA = _u(rng, s["speed_mps"])
    yA, yB = 12.0, 12.0 + off
    xm = 25.0                                          # A's x at t0
    pA = np.array([xm, yA])
    vA = np.array([sA, 0.0])
    truth: dict[str, Any] = {"lane_offset_m": off}
    if case in ("pass_by", "id_swap"):
        sB = sA + float(rng.uniform(3.0, 6.0))
        dx = float(rng.uniform(-1.0, 1.0))
        A = Vehicle(L1, W1, m1, piecewise(pA, vA, t0, None))
        B = Vehicle(L2, W2, m2, piecewise(np.array([xm + dx, yB]), np.array([sB, 0.0]), t0, None))
    elif case == "single_vehicle":
        e, mu = _u(rng, s["restitution"]), _u(rng, s["mu"])
        A = Vehicle(L1, W1, m1, piecewise(pA, vA, t0, slide(pA, -e * vA, t0, mu * g, 0.0)))
        sB = _u(rng, s["speed_mps"])
        dx = float(rng.uniform(-2.0, 2.0))
        B = Vehicle(L2, W2, m2, piecewise(np.array([xm + dx, yB]), np.array([sB, 0.0]), t0, None))
        truth.update(e=e, mu=mu, dx_m=dx)
    elif case == "hard_brake":
        mu = _u(rng, s["mu"])
        dec = float(rng.uniform(0.5, 0.8)) * mu * g
        A = Vehicle(L1, W1, m1, piecewise(pA, vA, t0, slide(pA, vA, t0, dec, 0.0)))
        dx = float(rng.uniform(-3.0, 1.0))
        B = Vehicle(L2, W2, m2, piecewise(np.array([xm + dx, yB]), np.array([sA, 0.0]), t0, None))
        truth.update(decel_mps2=dec)
    elif case == "lane_change":
        T = float(rng.uniform(1.5, 3.0))
        sB = sA - float(rng.uniform(2.0, 5.0))
        dx = float(rng.uniform(0.0, 3.0))

        def stA(t: float, pA: np.ndarray = pA, sA: float = sA, T: float = T, off: float = off) -> tuple[np.ndarray, float]:
            x = (t - t0) / T + 0.5
            sm = 0.0 if x <= 0 else 1.0 if x >= 1 else x * x * (3 - 2 * x)
            dsm = 0.0 if x <= 0 or x >= 1 else 6 * x * (1 - x) / T
            p = np.array([pA[0] + sA * (t - t0), pA[1] + off * sm])
            return p, float(np.arctan2(off * dsm, sA))
        A = Vehicle(L1, W1, m1, stA)
        B = Vehicle(L2, W2, m2, piecewise(np.array([xm - dx, yB]), np.array([sB, 0.0]), t0, None))
        truth.update(duration_s=T)
    else:
        raise ValueError(case)
    return [A, B], truth


def generate(case: str, seed: int, phys: dict[str, Any]) -> tuple[list[Detection], dict[int, float], dict[str, Any]]:
    """One synthetic scene. Returns (detections, frame -> time, truth)."""
    s, g = phys["synth"], float(phys["g"])
    rng = np.random.default_rng(seed)
    ts = timestamps(rng, s)
    t0 = float(rng.uniform(2.5, 3.5))
    if case == "collision":
        veh, truth = _collision(rng, s, t0, g)
    else:
        veh, truth = _two_lane(rng, s, t0, g, case)
    boxes = np.array([[render_box(v, float(t), s) for v in veh] for t in ts])     # (T, 2, 4)
    vis = np.ones((len(ts), 2), bool)
    merged = np.zeros((len(ts), 2), bool)
    next_id = [3]

    def new_id() -> int:
        next_id[0] += 1
        return next_id[0]
    ids = np.zeros((len(ts), 2), int)
    ids[:, 0], ids[:, 1] = 1, 2
    if case == "collision":
        tau = _u(rng, s["contact_tau_s"])
        w = (ts >= t0 - 0.05) & (ts <= t0 + tau)
        vis[w, 1] = False
        merged[w, 0] = True
        post_ids = []
        for i in range(2):
            if rng.uniform() < float(s["p_continuous_track"]):
                post_ids.append(i + 1)
            else:
                d = _u(rng, s["post_dropout_s"])
                vis[(ts > t0 + tau) & (ts <= t0 + tau + d), i] = False
                post_ids.append(new_id())
        if rng.uniform() < float(s["p_id_swap"]):
            post_ids = post_ids[::-1]
        for i in range(2):
            ids[ts > t0 + tau, i] = post_ids[i]
        truth["contact_tau_s"] = tau
        truth["post_ids"] = [int(x) for x in post_ids]          # vehicle i (pre ID i + 1) -> post-contact ID
    elif case == "id_swap":
        ov = np.array([_iou(b[0], b[1]) for b in boxes])
        k = int(np.argmax(ov))
        tk = float(ts[k])
        w = (ts >= tk) & (ts <= tk + 0.3)
        vis[w, :] = False
        ids[ts > tk + 0.3, 0], ids[ts > tk + 0.3, 1] = 2, 1
        truth["swap_t_s"] = tk
    else:
        # generic occlusion: the farther vehicle (smaller bottom y) is lost while the boxes overlap > 0.2;
        # on re-appearance it gets a new ID with probability 0.5
        for k in range(len(ts)):
            if _iou(boxes[k, 0], boxes[k, 1]) > 0.2:
                far = 0 if boxes[k, 0, 3] < boxes[k, 1, 3] else 1
                vis[k, far] = False
        for i in range(2):
            cur = i + 1
            for k in range(len(ts)):
                if k > 0 and vis[k, i] and not vis[k - 1, i] and rng.uniform() < 0.5:
                    cur = new_id()
                ids[k, i] = cur
    noise = float(s["edge_noise_frac_h"])
    dets: list[Detection] = []
    for k, t in enumerate(ts):
        for i in range(2):
            if not vis[k, i]:
                continue
            b = boxes[k, i].copy()
            if merged[k, i]:
                o = boxes[k, 1 - i]
                b = np.array([min(b[0], o[0]), min(b[1], o[1]), max(b[2], o[2]), max(b[3], o[3])])
            b = b + rng.normal(0.0, noise * (b[3] - b[1]), 4)
            dets.append(Detection(frame=k, t=float(t), track_id=int(ids[k, i]), cls_id=2, cls_name="car",
                                  conf=float(rng.uniform(0.5, 0.95)), box_xyxy=[float(x) for x in b]))
    # event point (px) and hint region for decision 11 runs
    k0 = int(np.argmin(np.abs(ts - (truth.get("swap_t_s", t0)))))
    pts = [veh[i].state(float(ts[k0]))[0] for i in range(2)]
    ev = (pts[0] + pts[1]) / 2 * float(s["px_per_m"])
    half = 1.2 * max(v.L for v in veh) * float(s["px_per_m"])
    truth.update(case=case, is_collision=case == "collision", t0=t0, pre_ids=[1, 2],
                 event_px=ev.tolist(), region_px=[ev[0] - half, ev[1] - half, ev[0] + half, ev[1] + half])
    return dets, {k: float(t) for k, t in enumerate(ts)}, truth
