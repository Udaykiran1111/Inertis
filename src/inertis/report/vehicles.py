"""Vehicle identity and model mapping. Display only.

Naming (deterministic): the two collision vehicles of the replay (role 'pair') are Vehicle A and Vehicle B, A = the
track that entered the frame first (first detection time in tracks.json; tie: lower track id). Other tracked traffic is
'Other vehicle 1..n' in the same entry order (grey in the viewer, never part of the physics).
Colour: the replay's measured crop colour (replay-0.2 builder) when present; otherwise a
k-means estimate from the same thumbnail crop of the user's video. Thumbnails are cut from the user's own upload.
"""
from __future__ import annotations

import colorsys
import pathlib
from typing import Any

import numpy as np

from inertis.report.common import ROOT, read_json, report_cfg


# ------------------------------------------------------------------------------------------------ naming
def first_seen(tracks_doc: dict[str, Any] | None, replay_vehicle: dict[str, Any]) -> float:
    tid = replay_vehicle.get("id")
    for t in (tracks_doc or {}).get("tracks") or []:
        if t.get("track_id") == tid and t.get("t_first") is not None:
            return float(t["t_first"])
    pts = replay_vehicle.get("points") or []
    return min((float(p["t"]) for p in pts), default=float("inf"))


def name_vehicles(replay: dict[str, Any], tracks_doc: dict[str, Any] | None) -> list[dict[str, Any]]:
    cfg = report_cfg()["vehicles"]
    pair = [v for v in replay.get("vehicles") or [] if v.get("role", "pair") == "pair"]
    pair.sort(key=lambda v: (first_seen(tracks_doc, v), int(v.get("id", 0))))
    out = []
    for k, v in enumerate(pair):
        letter = cfg["letters"][k] if k < len(cfg["letters"]) else str(k + 1)
        out.append({"track_id": v["id"], "letter": letter, "name": f"Vehicle {letter}", "role": "collision",
                    "identity_colour": cfg["identity_colours"][k % len(cfg["identity_colours"])],
                    "first_seen_s": first_seen(tracks_doc, v)})
    ctx = sorted(replay.get("context_vehicles") or [], key=lambda v: (first_seen(tracks_doc, v), int(v.get("id", 0))))
    for k, v in enumerate(ctx):
        out.append({"track_id": v["id"], "letter": None, "name": f"Other vehicle {k + 1}", "role": "other",
                    "identity_colour": "#9ca3af", "first_seen_s": first_seen(tracks_doc, v)})
    return out


# ------------------------------------------------------------------------------------------------ model mapping
CAR_STYLES = ("van", "suv", "hatchback", "sedan")


def load_manifest() -> dict[str, Any]:
    p = ROOT / report_cfg()["models"]["manifest"]
    return read_json(p) if p.is_file() else {"models": {}}


def model_for(cls: str | None, dims: dict[str, float] | None, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Detector class + display size (L, W, H in m) -> packed model name, or the procedural body when no model fits.
    Returns {model, source: 'class' | 'size' | 'procedural' | 'unsupported', procedural_class, reason}."""
    mc = report_cfg()["models"]
    have = set((manifest or load_manifest()).get("models", {}))
    cls = (cls or "car").lower()
    proc = cls if cls in ("car", "van", "truck", "bus") else "car"
    if cls in mc["unsupported_classes"]:
        return {"model": None, "source": "unsupported", "procedural_class": None,
                "reason": "two-wheelers are not supported"}
    L = float((dims or {}).get("L") or 0.0)
    H = float((dims or {}).get("H") or 0.0)
    pick, source, reason = mc["class_default"].get(cls), "class", f"class '{cls}'"
    sg = mc.get("size_guard") or {}
    if dims and cls in sg.get("classes", []) and (L > float(sg["max_length_m"]) or H > float(sg["max_height_m"])):
        pick = pick or mc["class_default"]["car"]
        reason = (f"size not reliable: estimated L={L:.2f} m H={H:.2f} m is implausible for a {cls} "
                  f"(> {sg['max_length_m']} m or > {sg['max_height_m']} m); class default model used")
        if pick not in have:
            return {"model": None, "source": "procedural", "procedural_class": proc, "size_reliable": False, "reason": reason}
        return {"model": pick, "source": "class (size not reliable)", "procedural_class": proc, "size_reliable": False, "reason": reason}
    if cls == "truck" and dims:                # a truck keeps a truck body: short -> pickup, else box truck
        if L < float(mc["truck_short_max_length_m"]):
            pick, source, reason = mc["truck_short_model"], "size", f"truck shorter than {mc['truck_short_max_length_m']} m"
    elif (cls == "car" or pick is None) and dims:
        allowed = CAR_STYLES if cls == "car" else None       # size only picks the car style; a car never becomes a bus
        for r in mc["size_rules"]:
            if allowed is not None and r["model"] not in allowed:
                continue
            if (L >= r.get("min_length_m", -1e9) and L <= r.get("max_length_m", 1e9) and H >= r.get("min_height_m", -1e9)):
                pick, source, reason = r["model"], "size", f"size rule {r} on L={L:.2f} m H={H:.2f} m"
                break
    if pick is None:
        pick = mc["class_default"]["car"]
    if pick not in have:
        return {"model": None, "source": "procedural", "procedural_class": proc,
                "reason": f"no packed model '{pick}' ({reason}); procedural body kept"}
    return {"model": pick, "source": source, "procedural_class": proc, "size_reliable": True, "reason": reason}


# ------------------------------------------------------------------------------------------------ thumbnails, colour
def pick_frames(records: list[dict[str, Any]], track_ids: list[int], wh: tuple[int, int],
                before_t: float | None) -> dict[int, dict[str, Any]]:
    """Per track: the record with the largest box that does not touch the frame edge, preferring times before
    `before_t` (the vehicle before the impact); falls back to any record of the track."""
    margin = float(report_cfg()["vehicles"]["thumb_edge_margin_px"])
    W, H = wh
    best: dict[int, tuple[tuple, dict[str, Any]]] = {}
    for r in records:
        tid = r.get("track_id")
        if tid not in track_ids:
            continue
        x0, y0, x1, y1 = r["box_xyxy"]
        inside = x0 > margin and y0 > margin and x1 < W - margin and y1 < H - margin
        pre = before_t is None or float(r["t"]) <= before_t
        key = (pre, inside, (x1 - x0) * (y1 - y0), -int(r["frame"]))
        if tid not in best or key > best[tid][0]:
            best[tid] = (key, r)
    return {k: v[1] for k, v in best.items()}


def crop_box(frame: np.ndarray, box: list[float]) -> np.ndarray:
    pad = float(report_cfg()["vehicles"]["thumb_pad_frac"])
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    a, b = max(0, int(x0 - px)), max(0, int(y0 - py))
    c, d = min(W, int(np.ceil(x1 + px))), min(H, int(np.ceil(y1 + py)))
    return frame[b:d, a:c]


def body_colour(crop_bgr: np.ndarray, box_in_crop: tuple[float, float, float, float] | None = None) -> str:
    """Dominant body colour of a vehicle crop: k-means (fixed seed) on the central share of the box, ignoring
    near-black clusters (tyres, windows, shadow) when a brighter cluster exists. Returns '#rrggbb'."""
    import cv2
    vc = report_cfg()["vehicles"]
    h, w = crop_bgr.shape[:2]
    f = float(vc["colour_core_frac"])
    x0, y0, x1, y1 = box_in_crop or (0, 0, w, h)
    cx, cy, bw, bh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * f, (y1 - y0) * f
    core = crop_bgr[max(0, int(cy - bh / 2)):int(cy + bh / 2) + 1, max(0, int(cx - bw / 2)):int(cx + bw / 2) + 1]
    px = core.reshape(-1, 3).astype(np.float32)
    if len(px) < 8:
        px = crop_bgr.reshape(-1, 3).astype(np.float32)
    k = int(min(vc["colour_kmeans_k"], max(1, len(px))))
    cv2.setRNGSeed(int(report_cfg()["seed"]))
    _, lab, cen = cv2.kmeans(px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3,
                             cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(lab.ravel(), minlength=k)
    order = np.argsort(-counts)
    vmin = float(vc["colour_min_value"])
    choice = next((i for i in order if colorsys.rgb_to_hsv(*(cen[i][::-1] / 255.0))[2] >= vmin), order[0])
    b, g, r = (int(round(x)) for x in np.clip(cen[choice], 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def thumbnails(video: pathlib.Path, records: list[dict[str, Any]], picks: dict[int, dict[str, Any]],
               out_dir: pathlib.Path) -> dict[int, dict[str, Any]]:
    """One sequential decode pass; writes <out_dir>/vehicle_<id>.png (longest side thumb_max_side_px)."""
    import cv2
    want = {int(r["frame"]): tid for tid, r in picks.items()}
    out: dict[int, dict[str, Any]] = {}
    if not want:
        return out
    out_dir.mkdir(parents=True, exist_ok=True)
    side = int(report_cfg()["vehicles"]["thumb_max_side_px"])
    cap = cv2.VideoCapture(str(video))
    i, last = 0, max(want)
    frames: dict[int, np.ndarray] = {}
    while i <= last and cap.grab():
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                frames[i] = fr
        i += 1
    cap.release()
    for fi, tid_ in sorted(want.items()):
        for tid, r in picks.items():
            if int(r["frame"]) != fi or fi not in frames:
                continue
            crop = crop_box(frames[fi], r["box_xyxy"])
            if crop.size == 0:
                continue
            pad = float(report_cfg()["vehicles"]["thumb_pad_frac"])
            x0, y0, x1, y1 = r["box_xyxy"]
            ox, oy = max(0, int(x0 - (x1 - x0) * pad)), max(0, int(y0 - (y1 - y0) * pad))
            colour = body_colour(crop, (x0 - ox, y0 - oy, x1 - ox, y1 - oy))
            s = side / max(crop.shape[:2])
            th = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))),
                            interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
            p = out_dir / f"vehicle_{tid}.png"
            cv2.imwrite(str(p), th)
            out[tid] = {"file": p.name, "frame": fi, "t": float(r["t"]), "box_xyxy": r["box_xyxy"],
                        "colour_estimate": colour}
    return out


def identity(replay: dict[str, Any], tracks_doc: dict[str, Any] | None, video: pathlib.Path | None,
             out_dir: pathlib.Path) -> dict[str, Any]:
    """Names + colours + thumbnails + model mapping for every replay vehicle (collision vehicles and other traffic)."""
    names = name_vehicles(replay, tracks_doc)
    manifest = load_manifest()
    by_id = {v["id"]: v for v in (replay.get("vehicles") or []) + (replay.get("context_vehicles") or [])}
    impact = replay.get("impact_time_range_s") or (replay.get("contact_window") or {}).get("t_range_s")
    pair_ids = [n["track_id"] for n in names if n["role"] == "collision"]
    thumbs: dict[int, dict[str, Any]] = {}
    if video is not None and video.is_file() and tracks_doc and pair_ids:
        cam = replay.get("camera") or {}
        wh = tuple(int(x) for x in cam.get("image_wh") or (0, 0))
        if not all(wh):
            import cv2
            cap = cv2.VideoCapture(str(video))
            wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        picks = pick_frames(tracks_doc.get("records") or [], pair_ids, wh, impact[0] if impact else None)
        thumbs = thumbnails(video, tracks_doc.get("records") or [], picks, out_dir)
    out = []
    for n in names:
        v = by_id.get(n["track_id"], {})
        col = v.get("colour") or {}
        th = thumbs.get(n["track_id"])
        if col.get("source") and col.get("source") != "class_default":
            body, src = col["rgb_hex"], f"replay ({col['source']})"
        elif th:
            body, src = th["colour_estimate"], "k-means on the thumbnail crop"
        else:
            body, src = None, "not measured (neutral grey)"
        dims = v.get("display_dims_m")
        cls = v.get("display_class") or v.get("class")
        out.append({**n, "class": cls, "body_colour": body, "body_colour_source": src,
                    "thumbnail": th, "display_dims_m": dims, "model": model_for(cls, dims, manifest)})
    return {"rule": "Vehicle A = collision vehicle that entered the frame first, B = second (tie: lower track id); "
                    "other traffic: 'Other vehicle n' in entry order",
            "vehicles": out}
