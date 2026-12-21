"""Stage 1d-auto: automatic road-plane calibration with no human measurement.

1. Median background frame of the clip (moving vehicles removed).
2. MoGe-2 (pretrained only, never trained on real footage) on that frame: camera intrinsics and a metric
   point map in camera coordinates.
3. Road plane: robust fit (seeded RANSAC + least squares) of the 3D points under tracked vehicle bottoms
   (bottom edge of clean vehicle boxes, sampled at 1/4, 1/2, 3/4 of the width).
4. Pixel -> ground mapping: ray-plane intersection, expressed as a homography to a 2D ground frame in metres
   (exact under the pinhole model). Plane-scale uncertainty: bootstrap over tracks (camera-height spread).
5. Scale cross-check: class-level vehicle size priors. For clean car boxes the ground extent of the box bottom
   edge is compared with the extent a car footprint (length L, width W from the priors) would have at the track's
   ground heading: extent = L |cos a| + W |sin a|. If the size scale differs from the MoGe scale by more than
   scale_disagree_frac (25 %), the range is widened to the hull of both and flagged "scale disagreement".
ASSUMPTIONS: the road is one plane over the used area; the box bottom edge lies on the road; MoGe metric scale
error on this footage is unknown (only the cross-check bounds it).
"""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection
from inertis.geometry.ground import GroundMap

SCALE_DISAGREE = "scale disagreement"


def median_background(video: str | pathlib.Path, n_frames: int) -> np.ndarray:
    import cv2
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = set(np.linspace(0, max(total - 1, 0), n_frames).round().astype(int).tolist())
    frames, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok:
                frames.append(fr)
        i += 1
    cap.release()
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


# The exact model version this project was tested with. The newest version of that Hugging Face repository no longer has the file.
MOGE_REVISION = "cb0e8bbd6b1e243589717c78e750b1ba4c093acf"


def run_moge(img_bgr: np.ndarray, model_id: str, cache: pathlib.Path | None = None, num_tokens: int | None = None) -> dict[str, np.ndarray]:
    """MoGe-2 inference (CPU). Returns points (H,W,3) metres in camera coords, mask (H,W), K (3x3, pixels)."""
    if cache is not None and cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    import torch
    from moge.model.v2 import MoGeModel
    model = MoGeModel.from_pretrained(model_id, revision=MOGE_REVISION).to("cpu").eval()
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    with torch.no_grad():
        out = model.infer(torch.from_numpy(rgb.copy()).permute(2, 0, 1), num_tokens=num_tokens, use_fp16=False)
    h, w = img_bgr.shape[:2]
    K = out["intrinsics"].cpu().numpy().astype(float).copy()
    K[0, :] *= w
    K[1, :] *= h
    res = {"points": out["points"].cpu().numpy().astype(np.float32), "mask": out["mask"].cpu().numpy().astype(bool),
           "K": K}
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **res)
    return res


def road_samples(dets: Sequence[Detection], shape: tuple[int, int], cfg: dict[str, Any]) -> list[tuple[int, int, int]]:
    """(track_id, u, v) pixels on the bottom edge of clean vehicle boxes (not touching the image border)."""
    h, w = shape
    m = float(cfg["border_px"])
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.box_xyxy
        if d.conf < float(cfg["conf_min"]) or x1 < m or y1 < m or x2 > w - m or y2 > h - m:
            continue
        v = int(min(h - 1, max(0, round(y2) - 1)))
        for f in (0.25, 0.5, 0.75):
            out.append((d.track_id, int(round(x1 + f * (x2 - x1))), v))
    return out


def fit_plane(P: np.ndarray, rng: np.random.Generator, iters: int, inlier_m: float,
              max_points: int = 3000) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC (hypotheses scored on a seeded subsample of at most max_points) + least squares on ALL inliers.
    Returns unit normal n (n.X = d with d > 0), d (camera height above the plane, metres) and the inlier mask."""
    S = P[rng.choice(len(P), max_points, replace=False)] if len(P) > max_points else P
    best_n, best_c, best_k = None, None, -1
    for _ in range(iters):
        s = S[rng.choice(len(S), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        k = int(np.count_nonzero(np.abs(S @ n - n @ s[0]) < inlier_m))
        if k > best_k:
            best_n, best_c, best_k = n, float(n @ s[0]), k
    best = np.abs(P @ best_n - best_c) < inlier_m
    Q = P[best]
    c = Q.mean(axis=0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][-1]
    d = float(n @ c)
    if d < 0:
        n, d = -n, -d
    return n, d, best


def plane_homography(K: np.ndarray, n: np.ndarray, d: float, pix: np.ndarray) -> np.ndarray:
    """Homography pixels -> 2D ground frame (metres): origin = foot of the camera centre on the plane,
    e1 = camera x axis projected on the plane, e2 = n x e1. Fitted exactly on `pix` (road pixels)."""
    import cv2
    e1 = np.array([1.0, 0.0, 0.0]) - n * n[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    o = n * d
    Ki = np.linalg.inv(K)
    r = (np.c_[pix, np.ones(len(pix))] @ Ki.T)
    t = d / (r @ n)
    X = r * t[:, None]
    g = np.stack([(X - o) @ e1, (X - o) @ e2], axis=1)
    Hm, _ = cv2.findHomography(pix.astype(np.float64), g.astype(np.float64), 0)
    return Hm


def size_scale(dets: Sequence[Detection], gmap: GroundMap, cfg: dict[str, Any], shape: tuple[int, int]) -> dict[str, Any]:
    """Scale factor s (true metres per map metre) implied by car size priors, with its prior-driven range."""
    h, w = shape
    m = float(cfg["border_px"])
    pri = cfg["size_priors"]["car"]
    Lr, Wr = pri["length_m"], pri["width_m"]
    by: dict[int, list[Detection]] = defaultdict(list)
    for d in dets:
        by[d.track_id].append(d)
    s_lo, s_mid, s_hi, used = [], [], [], 0
    for tid, ds in by.items():
        ds = sorted(ds, key=lambda d: d.frame)
        cls = max({d.cls_name for d in ds}, key=lambda c: sum(x.cls_name == c for x in ds))
        if cls != "car" or len(ds) < int(cfg["min_track_dets"]):
            continue
        gp = gmap.project(np.array([[(d.box_xyxy[0] + d.box_xyxy[2]) / 2, d.box_xyxy[3]] for d in ds]))
        mv = gp[-1] - gp[0]
        if np.linalg.norm(mv) < float(cfg["min_track_move_m"]):
            continue
        head = mv / np.linalg.norm(mv)
        r_lo, r_mid, r_hi = [], [], []
        for d in ds:
            x1, y1, x2, y2 = d.box_xyxy
            if d.conf < float(cfg["conf_min"]) or x1 < m or y1 < m or x2 > w - m or y2 > h - m:
                continue
            a, b = gmap.project(np.array([[x1, y2], [x2, y2]]))
            ext = float(np.linalg.norm(b - a))
            if ext <= 0:
                continue
            u = (b - a) / ext
            c, sn = abs(float(head @ u)), float(np.sqrt(max(0.0, 1 - (head @ u) ** 2)))
            pmin, pmax = Lr[0] * c + Wr[0] * sn, Lr[1] * c + Wr[1] * sn
            r_lo.append(pmin / ext)
            r_hi.append(pmax / ext)
            r_mid.append(0.5 * (pmin + pmax) / ext)
        if len(r_mid) >= int(cfg["min_track_dets"]):
            s_lo.append(np.median(r_lo))
            s_mid.append(np.median(r_mid))
            s_hi.append(np.median(r_hi))
            used += 1
    if not used:
        return {"status": "insufficient input quality", "n_tracks": 0}
    return {"status": "ok", "n_tracks": used, "scale_mid": float(np.median(s_mid)),
            "scale_range": [float(np.median(s_lo)), float(np.median(s_hi))],
            "track_scale_p10_p90": [float(np.percentile(s_mid, 10)), float(np.percentile(s_mid, 90))]}


def auto_calibrate(video: str | pathlib.Path, dets: Sequence[Detection], cfg: dict[str, Any],
                   moge_cache: pathlib.Path | None = None) -> tuple[GroundMap, dict[str, Any]]:
    """Full 1d-auto. Returns the GroundMap (scale range relative to the MoGe metric scale) and a report."""
    bg = median_background(video, int(cfg["background_frames"]))
    mo = run_moge(bg, cfg["moge_model"], moge_cache, int(cfg["moge_num_tokens"]))
    P3, mask, K = mo["points"], mo["mask"], mo["K"]
    h, w = bg.shape[:2]
    samp = road_samples(dets, (h, w), cfg)
    tids = np.array([s[0] for s in samp])
    uv = np.array([[s[1], s[2]] for s in samp], dtype=int).reshape(-1, 2)   # no samples -> (0, 2)
    if len(uv) < int(cfg["min_road_points"]):
        raise ValueError(f"insufficient input quality: {len(uv)} road points < {cfg['min_road_points']}")
    ok = mask[uv[:, 1], uv[:, 0]] & np.all(np.isfinite(P3[uv[:, 1], uv[:, 0]]), axis=1)
    tids, uv = tids[ok], uv[ok]
    P = P3[uv[:, 1], uv[:, 0]].astype(float)
    if len(P) < int(cfg["min_road_points"]):
        raise ValueError(f"insufficient input quality: {len(P)} road points < {cfg['min_road_points']}")
    rng = np.random.default_rng(int(cfg["seed"]))
    n, d, inl = fit_plane(P, rng, int(cfg["ransac_iters"]), float(cfg["ransac_inlier_m"]), int(cfg["ransac_max_points"]))
    # bootstrap over tracks: plane scale = camera height
    ut = np.unique(tids)
    ds = []
    for _ in range(int(cfg["bootstrap_n"])):
        pick = rng.choice(ut, len(ut), replace=True)
        sel = np.concatenate([np.flatnonzero(tids == t) for t in pick])
        if len(sel) < 10:
            continue
        _, db, _ = fit_plane(P[sel], rng, int(cfg["ransac_iters"]) // 4, float(cfg["ransac_inlier_m"]), int(cfg["ransac_max_points"]))
        ds.append(db / d)
    plane_range = [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))] if ds else [1.0, 1.0]
    Hm = plane_homography(K, n, d, uv[inl].astype(float))
    gmap = GroundMap(Hm, (plane_range[0], plane_range[1]), "1d-auto (MoGe-2)")
    sz = size_scale(dets, gmap, cfg, (h, w))
    flags: list[str] = []
    rng_final = list(plane_range)
    if sz["status"] == "ok":
        diff = abs(sz["scale_mid"] - 1.0)
        if diff > float(cfg["scale_disagree_frac"]):
            flags.append(SCALE_DISAGREE)
            rng_final = [min(plane_range[0], sz["scale_range"][0]), max(plane_range[1], sz["scale_range"][1])]
        else:
            rng_final = [min(plane_range[0], sz["scale_mid"]), max(plane_range[1], sz["scale_mid"])]
    else:
        flags.append("scale not cross-checked (no usable car tracks)")
    gmap = GroundMap(Hm, (rng_final[0], rng_final[1]), "1d-auto (MoGe-2)", flags)
    tilt = float(np.degrees(np.arccos(abs(n @ np.array([0.0, -1.0, 0.0])))))
    report = {"method": "1d-auto: median background + MoGe-2 point map + road-plane fit under vehicle bottoms",
              "moge_model": cfg["moge_model"], "image_size": [w, h], "K_px": K.tolist(),
              "plane_normal_cam": n.tolist(), "camera_height_m": d, "plane_tilt_from_cam_down_deg": tilt,
              "n_road_points": int(len(P)), "n_tracks_road": int(len(ut)), "ransac_inlier_share": float(inl.mean()),
              "plane_scale_range_bootstrap": plane_range, "size_check": sz,
              "scale_disagree_frac": float(cfg["scale_disagree_frac"]), "scale_range": rng_final, "flags": flags,
              "homography": Hm.tolist()}
    return gmap, report


def load_ground_map(clip: str, root: pathlib.Path) -> tuple[GroundMap | None, str]:
    """Manual override config/clips/<clip>.yaml (homography) wins; else results/stage1/<clip>/calibration_auto.json."""
    import yaml
    man = root / "config" / "clips" / f"{clip}.yaml"
    if man.exists():
        dd = yaml.safe_load(man.read_text(encoding="utf-8")) or {}
        if "homography" in dd:
            sr = dd.get("scale_range", [1.0, 1.0])
            return GroundMap(np.asarray(dd["homography"], float), (float(sr[0]), float(sr[1])), "manual override"), str(man)
    auto = root / "results" / "stage1" / clip / "calibration_auto.json"
    if auto.exists():
        r = json.loads(auto.read_text(encoding="utf-8"))
        return GroundMap(np.asarray(r["homography"], float), tuple(r["scale_range"]), "1d-auto (MoGe-2)",
                         list(r["flags"])), str(auto)
    return None, "none"
