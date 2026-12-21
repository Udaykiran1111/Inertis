"""Speed validation on real footage with measured speeds. Usage: python -m inertis_research.speed.run_speed_validation [--summary-only]

Two public datasets, which you download yourself under their own terms (none is included):
  data/speed/utfpr_speed/subset01/<video>/   UTFPR vehicle speed dataset (Luvizon et al., IEEE T-ITS 2017); ground truth: inductive loops.
                                             The raw .h264 has no timestamps, so time = frame / 30 fps (ASSUMPTION).
  data/speed/vs13/<car>/*.MP4 + .txt         VS13 (Djukanovic et al. 2022); ground truth: cruise-control speed.
The datasets' own calibration files are not used. Motorcycles are skipped (four-wheeled vehicles only). Writes results/speed/.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np

import yaml

from inertis.config import ROOT
from inertis_research.speed.speed_val import run_frozen, summarise, vehicle_estimate

sys.path.insert(0, str(ROOT))

UTF = ROOT / "data/speed/utfpr_speed/subset01"
SEG = ROOT / "data/speed/utfpr_speed/segments"
VS13 = ROOT / "data/speed/vs13"
OUT = ROOT / "results/speed"
LOG = ROOT / "results/speed_validation.log"
UTFPR_FPS = 30.0


def speed_cfg() -> dict:
    return yaml.safe_load((ROOT / "config" / "research" / "speed_validation.yaml").read_text(encoding="utf-8"))


def write_json(rel: str, obj) -> None:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


def log(m: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {m}\n")
    print(m, flush=True)


# ---------------- UTFPR ----------------
def utfpr_gt(xml: pathlib.Path) -> list[dict]:
    out = []
    for v in ET.parse(xml).getroot().iter("vehicle"):
        r, reg = v.find("radar"), v.find("region")
        if r is None or reg is None:
            continue
        out.append({"iframe": int(v.get("iframe")), "lane": v.get("lane"), "moto": v.get("moto") == "True",
                    "plate_xy": [float(reg.get("x")) + float(reg.get("w")) / 2, float(reg.get("y")) + float(reg.get("h")) / 2],
                    "f0": int(r.get("frame_start")), "f1": int(r.get("frame_end")), "gt_kmh": float(r.get("speed"))})
    return out


def utfpr_segment(vdir: pathlib.Path, seg_frames: int, seed: int) -> tuple[pathlib.Path, int]:
    import av
    name = vdir.name
    meta = SEG / f"{name}_segment_ts.json"
    if meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if (SEG / m["file"]).exists():
            return SEG / m["file"], int(m["start_frame"])
    c = av.open(str(vdir / "video.h264"))
    n = sum(1 for p in c.demux(video=0) if p.size > 0)
    c.close()
    idx = int(re.sub(r"\D", "", name) or 0)
    start = int(np.random.default_rng([seed, idx]).integers(0, max(1, n - seg_frames)))
    SEG.mkdir(parents=True, exist_ok=True)
    out = SEG / f"utfpr_{name}_s{start}_ts.mp4"
    src = av.open(str(vdir / "video.h264"))
    dst = av.open(str(out), "w")
    st = dst.add_stream("libx264", rate=int(UTFPR_FPS))
    st.options = {"crf": "12", "preset": "veryfast"}
    k = w = 0
    for fr in src.decode(video=0):
        if k >= start + seg_frames:
            break
        if k >= start:
            if w == 0:
                st.width, st.height, st.pix_fmt = fr.width, fr.height, "yuv420p"
            nf = fr.reformat(format="yuv420p")
            nf.pts = w
            nf.time_base = Fraction(1, int(UTFPR_FPS))   # explicit pts (pts=None gave all-zero timestamps)
            for p in st.encode(nf):
                dst.mux(p)
            w += 1
        k += 1
    for p in st.encode():
        dst.mux(p)
    dst.close()
    src.close()
    from inertis.io.video import read_timestamps
    ts, _ = read_timestamps(out)
    d = np.diff(ts)
    if len(ts) != w or not np.allclose(d, 1 / UTFPR_FPS, atol=1e-3):
        raise RuntimeError(f"segment timestamps wrong: n={len(ts)} (wrote {w}), dt range {d.min()}-{d.max()}")
    meta.write_text(json.dumps({"file": out.name, "start_frame": start, "n_frames_written": w, "n_frames_video": n,
                                "fps_assumed": UTFPR_FPS, "seed": [seed, idx]}), encoding="utf-8")
    return out, start


def match_box(tr: dict, frame: int, pt: list[float], search: int = 3) -> int | None:
    best = None
    for tid, fb in tr["boxes"].items():
        for df in range(-search, search + 1):
            b = fb.get(str(frame + df))
            if b and b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]:
                a = (b[2] - b[0]) * (b[3] - b[1])
                if best is None or a < best[0]:
                    best = (a, int(tid))
                break
    return None if best is None else best[1]


def do_utfpr(vdir: pathlib.Path, cfg, phys, sc) -> None:
    seg_frames = int(round(float(sc["speed_validation"]["segment_s"]) * UTFPR_FPS))
    video, start = utfpr_segment(vdir, seg_frames, int(sc["seed"]))
    res = run_frozen(video, cfg, phys, OUT / "utfpr" / video.stem)
    rows = []
    for g in utfpr_gt(vdir / "vehicles.xml"):
        if not (start <= g["f0"] and g["f1"] < start + seg_frames and start <= g["iframe"] < start + seg_frames):
            continue
        row = {"dataset": "utfpr", "clip": video.stem, "gt_kmh": g["gt_kmh"], "moto": g["moto"], "lane": g["lane"],
               "gt_source": "inductive loop"}
        if g["moto"]:
            row["skip"] = "motorcycle (out of scope: four-wheeled only)"
            rows.append(row)
            continue
        if res.get("status") != "ok":
            row["fail"] = res.get("status")
            rows.append(row)
            continue
        tid = match_box(res, g["iframe"] - start, g["plate_xy"])
        veh = next((v for v in res["vehicles"] if v["id"] == tid), None) if tid is not None else None
        est = vehicle_estimate(veh, g["f0"] - start, g["f1"] - start, res["scale_range"], res["k_sigma"]) if veh else None
        row.update(track_id=tid, **(est or {"fail": "no matched track" if tid is None else "too few track points in the loop window"}))
        rows.append(row)
    write_json(f"results/speed/utfpr/{video.stem}/rows.json", {"start_frame": start, "rows": rows,
               "calibration": {k: res.get(k) for k in ("status", "scale_range", "calib_flags", "camera_height_m", "size_check")}})
    log(f"utfpr {video.stem}: {len(rows)} GT vehicles in segment, matched {sum(1 for r in rows if 'est_kmh' in r)}")


# ---------------- VS13 ----------------
def vs13_gt(txt: pathlib.Path) -> dict:
    nums = [float(x) for x in re.findall(r"[-+]?\d+(?:\.\d+)?", txt.read_text(encoding="utf-8", errors="replace"))]
    m = re.search(r"_(\d+)$", txt.stem)
    name_speed = float(m.group(1)) if m else None
    return {"raw_numbers": nums, "name_speed_kmh": name_speed}


def do_vs13(mp4: pathlib.Path, cfg, phys) -> None:
    txt = mp4.with_suffix(".txt")
    gt = vs13_gt(txt)
    nums = gt["raw_numbers"]
    # annotation file = "<speed km/h> <pass-by instant s>" (checked on the first downloaded files); file name repeats the speed
    speed = nums[0] if nums else gt["name_speed_kmh"]
    t_pass = nums[1] if len(nums) > 1 else None
    if gt["name_speed_kmh"] is not None and speed is not None and abs(speed - gt["name_speed_kmh"]) > 0.5:
        log(f"vs13 {mp4.stem}: annotation speed {speed} != file-name speed {gt['name_speed_kmh']}")
    res = run_frozen(mp4, cfg, phys, OUT / "vs13" / mp4.stem)
    row = {"dataset": "vs13", "clip": mp4.stem, "gt_kmh": speed, "t_pass_s": t_pass, "gt_source": "cruise control",
           "annotation_numbers": nums}
    if res.get("status") != "ok":
        row["fail"] = res.get("status")
    else:
        best = None
        for v in res["vehicles"]:
            t = np.asarray(v["t"])
            n = int(((t <= (t_pass if t_pass is not None else 1e9) + 0.5)).sum())
            if best is None or n > best[0]:
                best = (n, v)
        if best is None or best[0] < 3:
            row["fail"] = "no vehicle track before the pass-by instant"
        else:
            v = best[1]
            t = np.asarray(v["t"])
            fr = np.asarray(v["frame"])
            lim = (t_pass if t_pass is not None else 1e9) + 0.5
            f0, f1 = int(fr[t <= lim].min()), int(fr[t <= lim].max())
            est = vehicle_estimate(v, f0, f1, res["scale_range"], res["k_sigma"])
            row.update(track_id=v["id"], **(est or {"fail": "too few points"}))
    write_json(f"results/speed/vs13/{mp4.stem}/row.json", row)
    log(f"vs13 {mp4.stem}: gt {speed} est {row.get('est_kmh')} {row.get('fail', '')}")


# ---------------- driver ----------------
def utfpr_ready() -> list[pathlib.Path]:
    return [d for d in sorted(UTF.glob("video*")) if (d / "video.h264").exists() and (d / "vehicles.xml").exists()
            and not list(d.glob("*.part"))]


def vs13_ready() -> list[pathlib.Path]:
    return [p for p in sorted(VS13.glob("*/*.MP4")) if p.with_suffix(".txt").exists()]


def summary() -> dict:
    sc = speed_cfg()
    rows_u = []
    for p in sorted((OUT / "utfpr").glob("*_ts/rows.json")):   # old zero-timestamp segments ignored
        rows_u += json.loads(p.read_text(encoding="utf-8"))["rows"]
    rows_v = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "vs13").glob("*/row.json"))]
    u_cars = [r for r in rows_u if "skip" not in r]
    out = {"label": "REAL footage with measured speeds; frozen detector + ByteTrack + 1d-auto calibration + 1e trajectory",
           "datasets": {
               "utfpr_subset01": {"citation": "Luvizon, Nassu, Minetto, 'A Video-Based System for Vehicle Speed Measurement in "
                                              "Urban Roadways', IEEE T-ITS 2017", "ground_truth": "inductive loop",
                                  "fps": "30 fps (raw .h264 has no timestamps; frame rate per Luvizon et al. IEEE T-ITS 2017, arXiv:2104.09903, arXiv:2206.00343)",
                                  "segments": sorted({r["clip"] for r in rows_u}),
                                  "n_motorcycles_skipped": sum(1 for r in rows_u if "skip" in r),
                                  "summary": _utfpr_summary(u_cars),
                                  "fail_reasons": _count(r.get("fail") for r in u_cars if "est_kmh" not in r)},
               "vs13": {"citation": "Djukanovic et al., 'Acoustic vehicle speed estimation from single sensor measurements' "
                                    "/ VS13 dataset, 2022", "ground_truth": "cruise control (constant speed)",
                        "n_clips_processed": len(rows_v), "n_clips_sampled": int(sc["speed_validation"]["vs13_n_clips"]),
                        "summary": summarise(rows_v),
                        "fail_reasons": _count(r.get("fail") for r in rows_v if "est_kmh" not in r)}},
           "rows": {"utfpr": rows_u, "vs13": rows_v}}
    write_json("results/speed_validation.json", out)
    return out


def _utfpr_summary(rows: list[dict]) -> dict:
    """Fewer than 50 % of GT cars matched -> no numbers, 'matching not resolved'."""
    s = summarise(rows)
    if not rows or s.get("n_matched", 0) < 0.5 * len(rows):
        return {"status": "matching not resolved", "n_gt": len(rows), "n_matched": s.get("n_matched", 0)}
    return {"status": "ok", **s}


def _count(it) -> dict:
    d: dict = {}
    for x in it:
        d[str(x)] = d.get(str(x), 0) + 1
    return d


def main(argv: list[str]) -> int:
    if "--summary-only" not in argv:
        from app.pipeline_job import final_configs
        cfg, phys, _, src = final_configs()
        sc = speed_cfg()
        log(f"start; config {src}")
        for kind, item in [("utfpr", d) for d in utfpr_ready()] + [("vs13", p) for p in vs13_ready()]:
            try:
                do_vs13(item, cfg, phys) if kind == "vs13" else do_utfpr(item, cfg, phys, sc)
            except Exception as e:  # noqa: BLE001  recorded, never hidden
                log(f"ERROR {kind} {item}: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
    s = summary()
    print(json.dumps({k: v["summary"] for k, v in s["datasets"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
