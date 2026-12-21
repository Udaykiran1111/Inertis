"""report step, run automatically after the pipeline for every upload (app/run_job.py).

Reads only the job folder (result.json, preflight.json, case.json, replay.json, ground_texture.png, upload video) and
the tracks file the job recorded. Writes into the job folder:
  report_files/identity.json, report_files/motion.json (post-impact display motion, postimpact.py), report_files/thumbs/vehicle_<id>.png,
  report_files/img/*.png, report.html, report.pdf, report_result.json
Only Vehicle A and B are drawn in every image; other traffic appears only as a count in the appendix.
Never changes result.json, replay.json or any pipeline output."""
from __future__ import annotations

import datetime
import pathlib
from typing import Any

from inertis.report import case_meta, diagrams, postimpact, summary as summ, vehicles
from inertis.report.common import ROOT, config_hash, read_json, sha256_file, report_cfg, write_json


def _tracks(result: dict[str, Any]) -> dict[str, Any] | None:
    rel = ((result.get("case") or {}).get("artifacts") or {}).get("tracks")
    p = ROOT / rel if rel else None
    return read_json(p) if p and p.is_file() else None


def perspective_frames(job_dir: pathlib.Path, t: float, out_dir: pathlib.Path) -> tuple[list[dict[str, Any]], str]:
    """Headless renders of the viewer (CCTV view and a raised oblique view) at time t. Optional: any failure
    returns [] and the drawn diagrams are used alone."""
    from inertis.report import chrome
    if chrome.find_browser() is None:
        return [], "perspective frames: no local browser found; drawn diagrams only"
    rc = report_cfg()["report"]
    shots = []
    with chrome.local_server({"/static/": ROOT / "app" / "static", "/job/": job_dir}) as base:
        for preset, cap in (("cctv", "3D replay of Vehicle A and B seen from the video camera position"),
                            ("cinematic", "3D replay of Vehicle A and B, framed on both vehicles")):
            out = out_dir / f"render_{preset}.png"
            url = (f"{base}/static/render.html?replay=/job/replay.json&texture=/job/ground_texture.png"
                   f"&identity=/job/report_files/identity.json&motion=/job/report_files/motion.json&t={t:.4f}&preset={preset}")
            try:
                chrome.screenshot(url, out, tuple(rc["render_size_px"]), int(rc["render_virtual_time_ms"]))
                if _blank(out):
                    out.unlink(missing_ok=True)
                    continue
                shots.append({"path": out, "caption": f"{cap}, at t = {t:.2f} s (middle of the impact window). "
                              "Display models and colours are a visual aid only."})
            except Exception:  # noqa: BLE001
                continue
    note = f"perspective frames: {len(shots)} rendered by the local headless browser (offline)" if shots else \
        "perspective frames: headless render failed or was blank; drawn diagrams only"
    return shots, note


def _blank(p: pathlib.Path) -> bool:
    import numpy as np
    from PIL import Image
    rgb = np.asarray(Image.open(p).convert("RGB"), dtype=int)
    magenta = (rgb[..., 0] > 230) & (rgb[..., 1] < 30) & (rgb[..., 2] > 230)   # render.html before 'ready'
    return float(magenta.mean()) > 0.02 or float(rgb.mean(axis=2).std()) < 4.0


def run(job_dir: pathlib.Path, now: datetime.datetime | None = None) -> dict[str, Any]:
    d = pathlib.Path(job_dir)
    result = read_json(d / "result.json")
    pre = read_json(d / "preflight.json") if (d / "preflight.json").is_file() else {}
    case = case_meta.display(case_meta.load(d), d.name)
    video_p = next(d.glob("upload_*.mp4"), None)
    tri = result["triage"]
    replay = read_json(d / "replay.json") if (d / "replay.json").is_file() and int(tri["tier"]) < 3 else None
    tracks = _tracks(result)
    out = d / "report_files"
    from app.triage import load_app_config
    acfg = load_app_config()
    lim = float(acfg["triage"]["speed_plausibility_max_mps"])
    thresholds = {k: acfg["triage"][k] for k in ("fatal_gap_s", "min_blur_laplacian_var")}
    ident = vehicles.identity(replay, tracks, video_p, out / "thumbs") if replay else {"rule": None, "vehicles": []}
    write_json(out / "identity.json", ident)
    motion = postimpact.plan(replay) if replay else None
    if motion is not None:
        write_json(out / "motion.json", motion)
    sm = summ.build(result, replay, ident, lim)
    images: list[dict[str, Any]] = []
    notes = []
    tex = d / "ground_texture.png"
    if replay:
        ext = [v for v in (motion or {}).get("vehicles", {}).values() if v.get("extrapolated")]
        ext_txt = (" Dashed line and dashed outline: " + motion["label"] + " (the track ended before the vehicle stopped); "
                   "shaded band: the range of stopping positions." if ext else "")
        images.append({"path": diagrams.top_down(replay, ident, tex, out / "img" / "top_down.png", motion),
                       "caption": "Top-down diagram of Vehicle A and Vehicle B only. Solid coloured lines: the measured paths. "
                                  "Boxes: the vehicles at the middle of the impact window. Red cross and dashed circle: the "
                                  "estimated point of contact." + ext_txt})
        kf = diagrams.keyframes(replay, ident, tex, out / "img" / "keyframes.png", motion)
        if kf:
            images.append({"path": kf, "caption": "Key frames before, at and after the impact (top-down, Vehicle A and B only). "
                                                  "A dashed outline is an extrapolated position; a letter with * marks a vehicle "
                                                  "not tracked at that moment, drawn faded at its nearest tracked position."})
        tm = diagrams.t_mid(replay)
        if tm is not None and video_p is not None:
            vf = diagrams.video_frame(video_p, tracks, ident, tm, out / "img" / "video_frame.png")
            if vf:
                images.append({"path": vf, "caption": f"Frame of the original video nearest t = {tm:.2f} s, with the "
                                                      "collision vehicles named where they are tracked in this exact frame."})
            shots, note = perspective_frames(d, tm, out / "img")
            images.extend(shots)
            notes.append(note)
    else:
        notes.append("no replay images: not reconstructed")
    vsha = sha256_file(video_p) if video_p else None
    video = {"filename": pre.get("filename") or (video_p.name if video_p else "unknown"), "sha256": vsha or "not available",
             "desc": (f"{pre.get('duration_s')} s, {pre.get('width')}x{pre.get('height')} px, "
                      f"{pre.get('fps_effective')} frames/s (measured)") if pre else "not available"}
    from inertis.report import report
    cfg_h = config_hash()
    tech = report.tech_block(result, ident, replay, pre, thresholds, lim, "; ".join(notes), motion)
    thumbs = {v["track_id"]: out / "thumbs" / v["thumbnail"]["file"] for v in ident["vehicles"] if v.get("thumbnail")}
    ctx = report.context(d.name, case, sm, ident, video, images, tech, cfg_h, thumbs, now)
    rep = report.write(d, ctx, images)
    doc = {"schema": "inertis-report-1", "job_id": d.name, "case": case, "summary": sm, "identity": ident,
           "video": video, "software_version": report_cfg()["software_version"], "config_hash": cfg_h,
           "images": [{"file": pathlib.Path(im["path"]).relative_to(d).as_posix(), "caption": im["caption"]} for im in images],
           "report": rep, "notes": notes, "generated": ctx["generated"],
           "motion": {k: {kk: vv for kk, vv in v.items() if kk not in ("rel", "abs")} for k, v in (motion or {}).get("vehicles", {}).items()}}
    write_json(d / "report_result.json", doc)
    return {"report": rep, "n_images": len(images), "notes": notes}
