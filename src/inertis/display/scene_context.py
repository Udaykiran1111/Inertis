"""estimated scene context (textured ground and a limited background mesh). Display only, NOT measured.

Source: the MoGe-2 point map the calibration already cached for the clip, and a median background of the same
video. never runs MoGe-2: without a cache there is no scene context. The points are put in the road frame with the
replay's own camera (x_cam = R g + t), so the context and the replay share one frame.
 * ground.png: the background warped onto the road plane with that camera, shown only where the estimated geometry is near
   the road plane (soft mask), so trees and walls are not smeared over the ground.
 * scene.bin + background.jpg: a mesh of everything that stands above the road, within a limited range; neighbouring points
   whose depths differ too much are not joined and small loose pieces are dropped.
Nothing is written back to the replay: files go to <case>/scene/ (inside app/cache, never in Git).

scene.bin = float32 [x, height, y, u, v, alpha] per vertex, then uint32 triangle indices.
"""
from __future__ import annotations

import pathlib
from typing import Any

import numpy as np

from inertis.report.common import read_json, write_json
from inertis.display.common import ROOT, display_cfg

VERSION = 3


def cache_path(clip_id: str) -> pathlib.Path:
    if not clip_id or pathlib.PurePath(clip_id).name != clip_id:
        raise ValueError("bad clip id")
    return ROOT / display_cfg()["scene_context"]["moge_cache"].format(clip_id=clip_id)


def focus(replay: dict[str, Any]) -> np.ndarray:
    reg = (replay.get("contact_window") or {}).get("region")
    if reg:
        return np.asarray(reg["road_xy_m"], float)
    return np.median([[p["x_m"], p["y_m"]] for v in replay["vehicles"] for p in v["points"]], axis=0)


def mesh(points: np.ndarray, mask: np.ndarray, camera: dict[str, Any], centre: np.ndarray,
         cfg: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """Grid mesh in the road frame from a camera-frame point map; None when too few points are usable."""
    h, w = mask.shape
    st = max(1, int(np.ceil(w / float(cfg["grid_cells_across"]))))
    vv, uu = np.meshgrid(np.arange(0, h, st), np.arange(0, w, st), indexing="ij")
    P = points[vv, uu].astype(float)
    ok = mask[vv, uu] & np.isfinite(P).all(axis=2)
    P = np.where(ok[..., None], P, 0.0)
    R, t = np.asarray(camera["R"], float), np.asarray(camera["t"], float).ravel()
    g = (P - t) @ R
    x, y, height, depth = g[..., 0], g[..., 1], -g[..., 2], P[..., 2]
    r = np.hypot(x - centre[0], y - centre[1])
    ok &= (r <= cfg["max_range_m"]) & (height <= cfg["max_height_m"]) & (depth > 0)
    if int(ok.sum()) < int(cfg["min_points"]):
        return None
    ground = ok & (np.abs(height) <= cfg["ground_band_m"])
    height = np.where(ground, 0.0, height)
    alpha = np.clip((cfg["max_range_m"] - r) / cfg["fade_m"], 0.0, 1.0)
    V = np.stack([x, height, y, (uu + 0.5) / w, (vv + 0.5) / h, alpha], axis=2).reshape(-1, 6).astype(np.float32)
    n = np.arange(ok.size).reshape(ok.shape)
    a, b, c, d = n[:-1, :-1].ravel(), n[:-1, 1:].ravel(), n[1:, :-1].ravel(), n[1:, 1:].ravel()
    T = np.concatenate([np.stack([a, c, b], 1), np.stack([b, c, d], 1)])
    T = T[ok.ravel()[T].all(axis=1)]
    flat = ground.ravel()[T].all(axis=1)
    z = depth.ravel()[T]
    joined = z.max(axis=1) <= z.min(axis=1) * float(cfg["max_edge_ratio"])
    M = _drop_small(T[~flat & joined], ok.size, int(cfg["min_piece_triangles"]))
    used = np.unique(M.ravel())
    remap = np.zeros(ok.size, np.uint32)
    remap[used] = np.arange(len(used))
    return {"vertices": V[used], "mesh": remap[M]}


def _drop_small(T: np.ndarray, n: int, min_tri: int) -> np.ndarray:
    """Remove connected pieces with fewer than min_tri triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(T):
        return T
    i, j = np.concatenate([T[:, 0], T[:, 1]]), np.concatenate([T[:, 1], T[:, 2]])
    _, lab = connected_components(coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)), directed=False)
    c = np.bincount(lab[T[:, 0]], minlength=lab.max() + 1)
    return T[c[lab[T[:, 0]]] >= min_tri]


def ground_image(bg: np.ndarray, points: np.ndarray, mask: np.ndarray, camera: dict[str, Any], centre: np.ndarray,
                 cfg: dict[str, Any]) -> np.ndarray:
    """RGBA ground image (BGRA order) over centre +/- max_range_m: row = y, column = x, both increasing."""
    import cv2
    K, R, t = (np.asarray(camera[k], float) for k in ("K_px", "R", "t"))
    res, rad = float(cfg["ground_m_per_px"]), float(cfg["max_range_m"])
    n = int(round(2 * rad / res))
    H = K @ np.column_stack([R[:, 0], R[:, 1], t.ravel()])                    # road (x, y, 1) -> pixel
    A = np.array([[res, 0, centre[0] - rad + res / 2], [0, res, centre[1] - rad + res / 2], [0, 0, 1]])
    height = -((points.astype(float) - t.ravel()) @ R)[..., 2]
    near = (mask & (np.abs(np.where(mask, height, 1e9)) <= cfg["ground_band_m"])).astype(np.uint8)
    k = int(cfg["ground_mask_open_px"])
    near = cv2.morphologyEx(near, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    k = int(cfg["ground_mask_grow_px"])
    near = cv2.dilate(near, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    soft = cv2.GaussianBlur(near * 255, (0, 0), float(cfg["ground_mask_blur_px"]))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    rgb = cv2.warpPerspective(bg, H @ A, (n, n), flags=flags)
    al = cv2.warpPerspective(soft, H @ A, (n, n), flags=flags).astype(float) / 255
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) * res - rad
    w = (H[2, 0] * (xx + centre[0]) + H[2, 1] * (yy + centre[1]) + H[2, 2]) > 0   # in front of the camera
    al = al * w * np.clip((rad - np.hypot(xx, yy)) / cfg["fade_m"], 0, 1)
    return np.dstack([rgb, np.round(al * 255).astype(np.uint8)])


def build(replay: dict[str, Any], video: pathlib.Path, out_dir: pathlib.Path) -> dict[str, Any] | None:
    """Write scene.json, scene.bin and background.jpg; None when there is no cache, no camera or too little geometry."""
    import cv2
    from inertis.geometry.auto_calib import median_background
    cfg = display_cfg()["scene_context"]
    p = cache_path(str(replay.get("clip_id") or ""))
    cam = replay.get("camera")
    if not p.is_file() or not cam:
        return None
    with np.load(p) as z:
        pts, mask = z["points"], z["mask"]
    if [mask.shape[1], mask.shape[0]] != [int(v) for v in cam["image_wh"]]:
        return None
    centre = focus(replay)
    m = mesh(pts, mask, cam, centre, cfg)
    if m is None:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    bg = median_background(video, int(cfg["background_frames"]))
    if bg.shape[:2] != mask.shape:
        return None
    cv2.imwrite(str(out_dir / "background.jpg"), bg, [cv2.IMWRITE_JPEG_QUALITY, int(cfg["jpeg_quality"])])
    cv2.imwrite(str(out_dir / "ground.png"), ground_image(bg, pts, mask, cam, centre, cfg))
    (out_dir / "scene.bin").write_bytes(m["vertices"].tobytes() + m["mesh"].tobytes())
    doc = {"version": VERSION, "label": cfg["label"], "source": f"MoGe-2 cache {p.name} (estimated geometry), median background of the same video",
           "measured": False, "n_vertices": len(m["vertices"]),
           "n_mesh_index": int(m["mesh"].size), "focus_xy_m": [float(v) for v in centre],
           **{k: cfg[k] for k in ("max_range_m", "orbit_azimuth_deg", "orbit_polar_deg", "hide_mesh_beyond_deg")}}
    write_json(out_dir / "scene.json", doc)
    return doc


def get_or_build(job_dir: pathlib.Path, replay: dict[str, Any]) -> dict[str, Any] | None:
    out = job_dir / "scene"
    if (out / "scene.json").is_file():
        doc = read_json(out / "scene.json")
        if doc.get("version") == VERSION:
            return doc
    video = next(job_dir.glob("upload_*.mp4"), None)
    return build(replay, video, out) if video else None
