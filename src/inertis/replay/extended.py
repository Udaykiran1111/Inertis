"""replay builder: replay-0.1 (or Stage 9 estimated mode) -> replay-0.2. DISPLAY ONLY.

Reads the cached files of ONE coherent pipeline run (stage1 tracks/trajectory/calibration, stage8, stage9, optional
replay-0.1 + ground texture) and the clip video; writes <out_dir>/replay.json (schemas/replay_extended.json) and
<out_dir>/ground_texture.png. Physics numbers (speeds, masses, windows, flags) are copied unchanged.
  A1 estimated mode: a replay is also written when Stage 9 ran in ESTIMATED mode (mode "estimated" + banner).
  A2 colours: median colour of the centre region of each track's boxes over several frames (colour.source measured_crop).
  A3 context traffic: every other trajectory vehicle (four-wheeled), drawn translucent light grey by the viewer.
  A4 class: majority class over all detections of the track (display_class); size = class default of that class.
  A5 camera: pinhole pose from the calibration (K and the ground homography H = K [r1 r2 t]) for the Match CCTV preset.
No fault or liability field exists (additionalProperties false at every level, as in replay-0.1).
"""
from __future__ import annotations

import copy
import glob
import hashlib
import json
import pathlib
import shutil
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np
import yaml

FOUR_WHEEL = ("car", "truck", "bus")
SCHEMA_VERSION = "replay-0.2"


class NoReplay(RuntimeError):
    """No replay can be built for this run (no event, two-wheeler, incoherent cached files)."""


# ------------------------------------------------------------------ config / schema
def load_cfg(root: pathlib.Path) -> dict[str, Any]:
    return yaml.safe_load((root / "config" / "replay.yaml").read_text(encoding="utf-8"))


def make_schema(root: pathlib.Path) -> dict[str, Any]:
    """replay-0.1 schema + the optional additions (no field of 0.1 is changed or removed)."""
    s = copy.deepcopy(json.loads((root / "schemas" / "replay.json").read_text(encoding="utf-8")))
    s["title"] = "Replay v8 (replay-0.2)"
    s["description"] = ("replay-0.1 plus display additions: mode/banner (A1), "
                        "measured colours (A2), context traffic (A3), display_class (A4), camera pose (A5), provenance. "
                        + s["description"])
    s["properties"]["schema_version"] = {"const": SCHEMA_VERSION}
    s["required"] = s["required"] + ["mode", "provenance"]
    d = s["$defs"]
    d["vehicle"]["properties"]["display_class"] = {
        "description": "Majority class over all detections of the track (A4); sets the rendered body and size. "
                       "'class' stays the Stage 9 class used for the physics.", "enum": list(FOUR_WHEEL)}
    d["vehicle"]["properties"]["role"] = {"const": "pair"}
    dd = {"description": "Rendered body size (A4): class display size x display_scale, the per-track factor that makes the "
                         "body's projection through the calibration camera match the video boxes. Display only.",
          "type": "object", "additionalProperties": False, "required": ["L", "W", "H"],
          "properties": {k: {"type": "number", "exclusiveMinimum": 0} for k in ("L", "W", "H")}}
    d["vehicle"]["properties"]["display_dims_m"] = dd
    d["vehicle"]["properties"]["display_scale"] = {"type": "number", "exclusiveMinimum": 0}
    d["context_vehicle"] = {
        "description": "Another tracked vehicle (A3), display only: drawn translucent; never part of the physics.",
        "type": "object", "additionalProperties": False,
        "required": ["id", "display_class", "colour", "points"],
        "properties": {"id": {"type": "integer"}, "display_class": {"enum": list(FOUR_WHEEL)},
                       "display_dims_m": dd, "display_scale": {"type": "number", "exclusiveMinimum": 0},
                       "colour": d["vehicle"]["properties"]["colour"],
                       "points": {"type": "array", "minItems": 2, "items": {
                           "type": "object", "additionalProperties": False, "required": ["t", "x_m", "y_m"],
                           "properties": {"t": {"type": "number"}, "x_m": {"type": "number"}, "y_m": {"type": "number"}}}}}}
    s["properties"]["mode"] = {"description": "measured: contact window observed (replay-0.1 path). estimated: Stage 9 "
                               "ESTIMATED mode, contact not measured (A1).", "enum": ["measured", "estimated"]}
    s["properties"]["banner"] = {"oneOf": [{"type": "null"}, {"type": "string", "minLength": 1}]}
    s["properties"]["context_vehicles"] = {"type": "array", "items": {"$ref": "#/$defs/context_vehicle"}}
    s["properties"]["camera"] = {
        "description": "Pinhole camera of the calibration (A5): x_img ~ K (R [x_m, y_m, 0] + t). Derived from K_px and the "
                       "ground homography of the same calibration file.",
        "oneOf": [{"type": "null"}, {"type": "object", "additionalProperties": False,
                                     "required": ["image_wh", "K_px", "R", "t", "source"],
                                     "properties": {"image_wh": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                                                    "K_px": {"type": "array"}, "R": {"type": "array"}, "t": {"type": "array"},
                                                    "source": {"type": "string"},
                                                    "fit_residual": {"type": "number", "minimum": 0}}}]}
    s["properties"]["provenance"] = {
        "type": "object", "additionalProperties": False, "required": ["builder", "run_sources", "display_only"],
        "properties": {"builder": {"type": "string"}, "display_only": {"const": True},
                       "run_sources": {"type": "object", "additionalProperties": {"type": "string"}},
                       "base_replay": {"oneOf": [{"type": "null"}, {"type": "string"}]},
                       "notes": {"type": "array", "items": {"type": "string"}}}}
    return s


def validate(rep: dict[str, Any], root: pathlib.Path, cfg: dict[str, Any]) -> None:
    from jsonschema import Draft202012Validator
    Draft202012Validator(json.loads((root / cfg["schema"]).read_text(encoding="utf-8"))).validate(rep)
    for v in rep["vehicles"]:
        for k in ("pre_impact_speed_mps", "post_impact_speed_mps"):
            r = v[k]["range"]
            if r is not None and r[0] > r[1]:
                raise ValueError(f"vehicle {v['id']} {k} range not ordered")


# ------------------------------------------------------------------ pieces
def camera_from_calibration(calib: dict[str, Any], ref_xy: Sequence[float]) -> dict[str, Any]:
    """H maps image px -> road metres. inv(H) ~ K [r1 r2 t]; the sign is chosen so the reference road point lies in
    front of the camera; R is the nearest rotation (SVD) to [r1 r2 r1 x r2]."""
    K = np.asarray(calib["K_px"], float)
    G = np.linalg.inv(np.asarray(calib["homography"], float))
    M = np.linalg.inv(K) @ G
    lam = 2.0 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if (lam * (M[:, 0] * ref_xy[0] + M[:, 1] * ref_xy[1] + M[:, 2]))[2] < 0:
        lam = -lam
    r1, r2, t = lam * M[:, 0], lam * M[:, 1], lam * M[:, 2]
    R0 = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R0)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return {"image_wh": [float(x) for x in calib["image_size"]], "K_px": K.tolist(), "R": R.tolist(), "t": t.tolist(),
            "source": "calibration_auto K_px + homography (H = K [r1 r2 t])",
            "fit_residual": float(np.linalg.norm(R[:, :2] - R0[:, :2]))}


def majority_class(recs: Sequence[dict[str, Any]]) -> str | None:
    """Most frequent four-wheeled class over all detections of the track (ties: higher summed confidence)."""
    n, s = Counter(), Counter()
    for r in recs:
        if r["cls_name"] in FOUR_WHEEL:
            n[r["cls_name"]] += 1
            s[r["cls_name"]] += float(r.get("conf", 0.0))
    if not n:
        return None
    return max(n, key=lambda c: (n[c], s[c]))


def _overlap_frac(b: Sequence[float], others: Sequence[Sequence[float]]) -> float:
    a = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    best = 0.0
    for o in others:
        w = min(b[2], o[2]) - max(b[0], o[0])
        h = min(b[3], o[3]) - max(b[1], o[1])
        if w > 0 and h > 0:
            best = max(best, w * h / a)
    return best


def sample_colours(video: pathlib.Path, recs: Sequence[dict[str, Any]], track_ids: Sequence[int],
                   cfg: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """A2: per track, the median RGB of the centre region of its boxes over up to frames_per_track eligible frames."""
    import cv2
    c = cfg["colour"]
    by_frame: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_frame[int(r["frame"])].append(r)
    want: dict[int, list[tuple[int, list[float]]]] = defaultdict(list)
    for tid in track_ids:
        el = [r for r in recs if r["track_id"] == tid and r["box_xyxy"][3] - r["box_xyxy"][1] >= c["min_box_h_px"]
              and _overlap_frac(r["box_xyxy"], [o["box_xyxy"] for o in by_frame[int(r["frame"])] if o["track_id"] != tid])
              <= c["max_overlap_frac"]]
        el.sort(key=lambda r: r["frame"])
        if not el:
            continue
        idx = sorted(set(np.round(np.linspace(0, len(el) - 1, min(len(el), int(c["frames_per_track"])))).astype(int)))
        for i in idx:
            want[int(el[i]["frame"])].append((tid, el[i]["box_xyxy"]))
    samples: dict[int, list[np.ndarray]] = defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    k, last = 0, max(want) if want else -1
    while k <= last:
        ok = cap.grab()
        if not ok:
            break
        if k in want:
            ok, img = cap.retrieve()
            if ok:
                H, W = img.shape[:2]
                for tid, b in want[k]:
                    bw, bh = b[2] - b[0], b[3] - b[1]
                    x0, x1 = int(max(0, b[0] + bw * c["inner_x"][0])), int(min(W, b[0] + bw * c["inner_x"][1]))
                    y0, y1 = int(max(0, b[1] + bh * c["inner_y"][0])), int(min(H, b[1] + bh * c["inner_y"][1]))
                    if x1 > x0 and y1 > y0:
                        samples[tid].append(np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0)[::-1])   # BGR -> RGB
        k += 1
    cap.release()
    out = {}
    for tid, s in samples.items():
        a = np.array(s)
        med = np.median(a, axis=0)
        out[tid] = {"rgb": [float(x) for x in med], "n_frames": len(s),
                    "mad": float(np.median(np.abs(a - med).max(axis=1))),
                    "rgb_hex": "#" + "".join(f"{int(round(min(255, max(0, x)))):02x}" for x in med)}
    return out


def _project(cam: dict[str, Any], g: np.ndarray) -> np.ndarray:
    """Road points g (N, 3: x, y, z with z = -height) -> image px (N, 2)."""
    K, R, t = np.asarray(cam["K_px"]), np.asarray(cam["R"]), np.asarray(cam["t"])
    c = (R @ g.T).T + t
    q = (K @ c.T).T
    return q[:, :2] / q[:, 2:3]


def body_corners(cam: dict[str, Any], xy: Sequence[float], heading_deg: float, L: float, Wd: float, Hh: float) -> np.ndarray:
    """8 body corners in road coordinates with the viewer's near-edge placement: the tracked point is the body edge
    nearest the camera foot (viewer.js _place with anchor on)."""
    R, t = np.asarray(cam["R"]), np.asarray(cam["t"])
    foot = -(R.T @ t)[:2]
    h = np.radians(heading_deg)
    d = np.asarray(xy, float) - foot
    u = d / (np.linalg.norm(d) or 1.0)
    th = np.arctan2(u[1], u[0]) - h
    c = np.asarray(xy, float) + u * (abs(L / 2 * np.cos(th)) + abs(Wd / 2 * np.sin(th)))
    f, n = np.array([np.cos(h), np.sin(h)]), np.array([-np.sin(h), np.cos(h)])
    return np.array([[*(c + a * f + b * n), -z] for a in (-L / 2, L / 2) for b in (-Wd / 2, Wd / 2) for z in (0.0, Hh)])


def track_scale(cam: dict[str, Any], recs: Sequence[dict[str, Any]], pts_by_frame: dict[int, dict[str, Any]],
                dims: dict[str, float], cfg: dict[str, Any]) -> float | None:
    """A4: uniform factor s so that the projected body (near-edge placement) matches the boxes: median over sampled
    detections of sqrt(box_w / sil_w * box_h / sil_h), iterated (the placement depends on the size)."""
    c = cfg["size"]
    use = [r for r in recs if int(r["frame"]) in pts_by_frame and r["box_xyxy"][3] - r["box_xyxy"][1] >= cfg["colour"]["min_box_h_px"]]
    if not use:
        return None
    use.sort(key=lambda r: r["frame"])
    use = [use[i] for i in sorted(set(np.round(np.linspace(0, len(use) - 1, min(len(use), int(c["samples_per_track"])))).astype(int)))]
    s = 1.0
    for _ in range(int(c["iterations"])):
        f = []
        for r in use:
            p = pts_by_frame[int(r["frame"])]
            g = body_corners(cam, (p["x_m"], p["y_m"]), p["heading_deg"], dims["L"] * s, dims["W"] * s, dims["H"] * s)
            P = _project(cam, g)
            b = r["box_xyxy"]
            sw, sh = P[:, 0].max() - P[:, 0].min(), P[:, 1].max() - P[:, 1].min()
            if sw > 1 and sh > 1:
                f.append(np.sqrt((b[2] - b[0]) / sw * (b[3] - b[1]) / sh))
        if not f:
            return None
        s *= float(np.median(f))
    return float(min(max(s, c["clamp"][0]), c["clamp"][1]))


def find_video(clip: str, root: pathlib.Path, cfg: dict[str, Any]) -> pathlib.Path | None:
    for g in cfg["source_globs"]:
        hits = sorted(glob.glob(str(root / g.format(clip=clip))))
        if hits:
            return pathlib.Path(hits[0])
    return None


def _sha12(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def _estimate(rng: Any) -> dict[str, Any]:
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and all(isinstance(x, (int, float)) for x in rng):
        return {"range": [float(rng[0]), float(rng[1])], "status": "estimated"}
    return {"range": None, "status": "insufficient input quality"}


# ------------------------------------------------------------------ builder
def build_extended(clip: str, run_root: pathlib.Path, video: pathlib.Path, out_dir: pathlib.Path, root: pathlib.Path,
             pipeline_cfg: dict[str, Any], cfg: dict[str, Any] | None = None, rel_base: str | None = None) -> dict[str, Any]:
    """run_root holds results/{stage1,stage8,stage9,replay}/<clip>/ of ONE pipeline run (ROOT for uploads / cached
    runs). rel_base: path prefix written into the texture
    'path' field (defaults to out_dir relative to root)."""
    cfg = cfg or load_cfg(root)
    rr = run_root / "results"
    s1 = rr / "stage1" / clip
    files = {"tracks": s1 / "tracks.json", "trajectory": s1 / "trajectory.json", "calibration": s1 / "calibration_auto.json",
             "stage8": rr / "stage8" / clip / "stage8_result.json", "stage9": rr / "stage9" / clip / "stage9_result.json"}
    miss = [k for k, p in files.items() if not p.exists()]
    if miss:
        raise NoReplay(f"missing cached files: {miss}")
    tracks = json.loads(files["tracks"].read_text(encoding="utf-8"))
    traj = json.loads(files["trajectory"].read_text(encoding="utf-8"))
    calib = json.loads(files["calibration"].read_text(encoding="utf-8"))
    s8 = json.loads(files["stage8"].read_text(encoding="utf-8"))
    s9 = json.loads(files["stage9"].read_text(encoding="utf-8"))
    base_p = rr / "replay" / clip / "replay.json"
    recs = tracks["records"]
    by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_track[int(r["track_id"])].append(r)
    tv = {int(v["id"]): v for v in traj["vehicles"]}
    notes: list[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    rel = rel_base or out_dir.relative_to(root).as_posix()
    ev = s8.get("event") or {}
    if base_p.exists():                                                   # measured mode: replay-0.1 of the same run
        rep = json.loads(base_p.read_text(encoding="utf-8"))
        mode, banner = "measured", None
        for v in rep["vehicles"]:                                         # coherence: points come from this trajectory
            s9_v = next((q for q in s9.get("vehicles", []) if q.get("track_id") == v["id"]), {})
            ids = {int(v["id"])} | {int(x) for x in (s9_v.get("post_bodies") or [])}
            tpts = {round(p["t"], 6): (p["x_m"], p["y_m"]) for i in ids for p in tv.get(i, {"points": []})["points"]}
            bad = [p for p in v["points"] if round(p["t"], 6) not in tpts]
            if bad:
                raise NoReplay(f"replay-0.1 vehicle {v['id']}: {len(bad)} points not in this run's trajectory (incoherent files)")
        src_tex = base_p.parent / "ground_texture.png"
        if rep["scene"].get("ground_texture") and src_tex.exists():
            if src_tex.resolve() != (out_dir / "ground_texture.png").resolve():
                shutil.copy2(src_tex, out_dir / "ground_texture.png")
            rep["scene"]["ground_texture"]["path"] = f"{rel}/ground_texture.png"
        base_rel = base_p.relative_to(root).as_posix() if base_p.is_relative_to(root) else str(base_p)
    elif s9.get("status") == "estimated" and ev.get("pair"):              # A1: estimated mode
        rep, base_rel = _estimated_replay(clip, s8, s9, traj, tv, calib, video, out_dir, rel, run_root, pipeline_cfg, cfg), None
        mode, banner = "estimated", cfg["estimated"]["banner"]
    else:
        raise NoReplay(f"no event replay: Stage 8 {s8.get('status')!r}, Stage 9 {s9.get('status')!r}")
    pair_ids = [int(v["id"]) for v in rep["vehicles"] if isinstance(v["id"], int)]
    post_ids = {int(x) for q in s9.get("vehicles", []) for x in (q.get("post_bodies") or [q.get("post_track_id")] or []) if x is not None}
    ctx_ids = [i for i, v in tv.items() if i not in pair_ids and i not in post_ids and len(v["points"]) >= cfg["context"]["min_points"]]
    cols = sample_colours(video, recs, pair_ids + ctx_ids, cfg)
    rcfg = pipeline_cfg["replay"]
    for v in rep["vehicles"]:
        tid = int(v["id"]) if isinstance(v["id"], int) else None
        dc = majority_class(by_track.get(tid, [])) or v["class"]
        v["display_class"], v["role"] = dc, "pair"
        size = rcfg["class_size"][dc]
        v["size"] = {"length_m": size["length_m"], "width_m": size["width_m"], "height_m": size["height_m"], "source": "class_default"}
        if dc != v["class"]:
            v["flags"] = v["flags"] + [f"display class {dc} (majority of detections); physics used class {v['class']}"]
        if tid in cols:
            v["colour"] = {"rgb_hex": cols[tid]["rgb_hex"], "source": "measured_crop"}
    ctx, skipped = [], Counter()
    for i in ctx_ids:
        dc = majority_class(by_track.get(i, []))
        if dc is None:
            skipped["no four-wheeled class"] += 1
            continue
        pts = [{"t": round(float(p["t"]), 4), "x_m": round(float(p["x_m"]), 3), "y_m": round(float(p["y_m"]), 3)} for p in tv[i]["points"]]
        ctx.append({"id": i, "display_class": dc, "points": pts,
                    "colour": {"rgb_hex": cols[i]["rgb_hex"], "source": "measured_crop"} if i in cols
                    else {"rgb_hex": rcfg["class_colour"][dc], "source": "class_default"}})
    if skipped:
        notes.append(f"context vehicles skipped: {dict(skipped)}")
    all_t = [p["t"] for v in rep["vehicles"] for p in v["points"]] + [p["t"] for c in ctx for p in c["points"]]
    ref = rep["contact_window"]["region"]["road_xy_m"]
    rep.update(schema_version=SCHEMA_VERSION, mode=mode, banner=banner, context_vehicles=ctx,
               time_range_s=[float(min(all_t)), float(max(all_t))],
               camera=camera_from_calibration(calib, ref) if "K_px" in calib and "image_size" in calib else None,
               provenance={"builder": "inertis.replay.extended", "display_only": True,
                           "run_sources": {k: f"{p.relative_to(root).as_posix() if p.is_relative_to(root) else p} sha256:{_sha12(p)}"
                                           for k, p in files.items()},
                           "base_replay": base_rel, "notes": notes})
    if rep["camera"]:                                                    # A4: per-track body size from the boxes
        dimsc = cfg["size"]["display_dims"]
        lo, hi = cfg["size"]["flag_outside"]
        post_of = {int(q["track_id"]): [int(x) for x in (q.get("post_bodies") or [q.get("post_track_id")]) if x is not None]
                   for q in s9.get("vehicles", []) if q.get("track_id") is not None}
        for v in rep["vehicles"] + ctx:
            tid = int(v["id"])
            ids = [tid] + ([i for i in post_of.get(tid, []) if i != tid] if v in rep["vehicles"] else [])
            pbf = {int(p["frame"]): p for i in ids for p in tv.get(i, {"points": []})["points"] if "frame" in p}
            rs = [r for i in ids for r in by_track.get(i, [])]
            dc = v["display_class"]
            sc = track_scale(rep["camera"], rs, pbf, dimsc[dc], cfg)
            if sc is None:
                continue
            v["display_scale"] = round(sc, 4)
            v["display_dims_m"] = {k: round(dimsc[dc][k] * sc, 3) for k in ("L", "W", "H")}
            if v in rep["vehicles"] and not lo <= sc <= hi:
                v["flags"] = v["flags"] + [f"body drawn x{sc:.2f} of the {dc} size to match the video boxes "
                                           "(calibration scale disagreement; display only)"]
    validate(rep, root, cfg)
    (out_dir / "replay.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return {"clip": clip, "mode": mode, "n_pair": len(rep["vehicles"]), "n_context": len(ctx),
            "colours": {str(k): v["rgb_hex"] for k, v in cols.items() if k in pair_ids},
            "display_class": {str(v["id"]): v["display_class"] for v in rep["vehicles"]},
            "camera_fit_residual": (rep["camera"] or {}).get("fit_residual"), "notes": notes,
            "display_scale_pair": {str(v["id"]): v.get("display_scale") for v in rep["vehicles"]},
            "display_scale_context_median": float(np.median([c["display_scale"] for c in ctx if "display_scale" in c])) if any("display_scale" in c for c in ctx) else None}


def _estimated_replay(clip: str, s8: dict[str, Any], s9: dict[str, Any], traj: dict[str, Any], tv: dict[int, Any],
                      calib: dict[str, Any], video: pathlib.Path, out_dir: pathlib.Path, rel: str, run_root: pathlib.Path,
                      pipeline_cfg: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """A1: replay-0.1-shaped body for Stage 9 ESTIMATED mode. Trajectories as measured; nothing inside the Stage 8
    window is drawn or interpolated as measured (the viewer ghosts that span); speeds copied from stage9_result."""
    from inertis.geometry.auto_calib import load_ground_map, median_background
    from inertis.replay.writer import DISCLAIMER, RENDER_RULE, auto_scene, ground_texture
    ev = s8["event"]
    t0, t1 = (float(x) for x in ev["t_range_s"])
    pair = [int(x) for x in ev["pair"]]
    vs = {int(v["track_id"]): v for v in s9["vehicles"]}
    if sorted(vs) != sorted(pair):
        raise NoReplay(f"Stage 8 pair {pair} != Stage 9 vehicles {sorted(vs)} (incoherent files)")
    H = np.asarray(calib["homography"], float)
    vehicles = []
    for tid in pair:
        v9 = vs[tid]
        if v9.get("class") not in FOUR_WHEEL:
            raise NoReplay(f"vehicle {tid} class {v9.get('class')} outside four-wheeled scope")
        post = int(v9.get("post_track_id") if v9.get("post_track_id") is not None else tid)
        pts = []
        for tr, keep in ((tid, (lambda t: t < t0)), (post, (lambda t: t > t1))) if post != tid else ((tid, (lambda t: not t0 <= t <= t1)),):
            for p in tv.get(tr, {"points": []})["points"]:
                if keep(p["t"]):
                    pts.append({"t": float(p["t"]), "x_m": float(p["x_m"]), "y_m": float(p["y_m"]),
                                "var_pos_m2": float(p["var_pos_m2"]), "heading_deg": float(p["heading_deg"]),
                                "var_heading_deg2": float(p["var_heading_deg2"]), "source": "measured"})
        pts.sort(key=lambda p: p["t"])
        if len(pts) < 2:
            raise NoReplay(f"vehicle {tid}: fewer than 2 trajectory points outside the window")
        size = pipeline_cfg["replay"]["class_size"][v9["class"]]
        vehicles.append({"id": tid, "class": v9["class"], "class_share": {v9["class"]: 1.0},
                         "size": {"length_m": size["length_m"], "width_m": size["width_m"], "height_m": size["height_m"], "source": "class_default"},
                         "colour": {"rgb_hex": pipeline_cfg["replay"]["class_colour"][v9["class"]], "source": "class_default"},
                         "points": pts, "mass_range_kg": [float(x) for x in v9["mass_range_kg"]],
                         "pre_impact_speed_mps": _estimate(v9.get("pre_speed_mps")),
                         "post_impact_speed_mps": _estimate(v9.get("post_speed_mps")),
                         "flags": ["ESTIMATED mode: contact not measured"]})
    cp = ev.get("contact_point_px")
    if cp:
        q = H @ np.array([float(cp[0]), float(cp[1]), 1.0])
        centre = [float(q[0] / q[2]), float(q[1] / q[2])]
    else:
        last = [min(v["points"], key=lambda p: abs(p["t"] - t0)) for v in vehicles]
        centre = [float(np.mean([p["x_m"] for p in last])), float(np.mean([p["y_m"] for p in last]))]
    gmap, calib_file = load_ground_map(clip, run_root)
    calib_rel = pathlib.Path(calib_file).as_posix()
    try:
        bg = median_background(video, int(pipeline_cfg["calibration_auto"]["background_frames"]))
        allp = np.array([[p["x_m"], p["y_m"]] for v in traj["vehicles"] for p in v["points"]])
        tex = ground_texture(bg, gmap, allp, pipeline_cfg["replay"], out_dir / "ground_texture.png", f"{rel}/ground_texture.png")
    except Exception as e:  # display: grid only
        tex = None
    ts = [p["t"] for v in vehicles for p in v["points"]]
    return {"schema_version": SCHEMA_VERSION, "clip_id": clip, "time_range_s": [min(ts), max(ts)],
            "scene": auto_scene(gmap, calib_rel, tex), "vehicles": vehicles,
            "contact_window": {"t_range_s": [t0, t1], "region": {"road_xy_m": centre, "radius_m": float(cfg["estimated"]["region_radius_m"])}},
            "impact_time_range_s": [t0, t1], "flags": list(dict.fromkeys(list(s9.get("flags", [])) + list(ev.get("flags", [])))),
            "render_rule": RENDER_RULE, "disclaimer": DISCLAIMER}


def main() -> int:
    import argparse
    from inertis.config import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", action="store_true", help="(re)write schemas/replay_extended.json")
    a = ap.parse_args()
    if a.schema:
        (ROOT / "schemas" / "replay_extended.json").write_text(json.dumps(make_schema(ROOT), indent=2), encoding="utf-8")
        print("schemas/replay_extended.json written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
