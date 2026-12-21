"""Stage 1 runner. 1a probe, 1b detect+track, 1c annotated video + tracks.json (schema),
1e trajectories (only when config/clips/<clip>.yaml has a calibration, i.e. after 1d), 1f quality gate.

Usage: python -m inertis.run_stage1 [clip ...]   (default: every file in data/clips/)
"""
from __future__ import annotations

import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any

from inertis.config import ROOT, load_pipeline_config
from inertis.detect.annotate import write_annotated
from inertis.detect.tracks import build_tracks_doc, write_tracks_doc
from inertis.detect.yolo_track import load_or_run_cached, weights_sha256
from inertis.io.quality import frame_difference_stats, quality_gate
from inertis.io.video import probe_clip, read_timestamps
from inertis.traj.build import CalibrationMissing, build_trajectory, load_calibration, plot_speeds

CLIP_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def probe_table(info: dict[str, Any]) -> str:
    s = info["timestamp_stats"]
    rows = [
        ("clip", info["clip_id"]),
        ("resolution", f"{info['width']}x{info['height']}"),
        ("fps (container claim)", f"{info['fps_nominal']:.3f}"),
        ("fps (from median dt)", f"{s.get('fps_from_median_dt', float('nan')):.3f}"),
        ("frames (header / decoded / timestamps)",
         f"{info['frame_count_header']} / {info['frame_count_decoded']} / {s['n']}"),
        ("duration_s", f"{info['duration_s']:.3f}"),
        ("timestamp source", info["timestamp_source"]),
        ("dt min / median / max (s)",
         f"{s['dt_min_s']:.5f} / {s['dt_median_s']:.5f} / {s['dt_max_s']:.5f}"),
        ("jitter ratio max|dt-med|/med", f"{s['jitter_ratio']:.4f}"),
        ("non-monotonic / duplicate / irregular>25%",
         f"{s['n_nonmonotonic']} / {s['n_duplicate']} / {s['n_irregular_gt_25pct']}"),
        ("codec / size", f"{info['codec']} / {info['file_bytes'] / 1e6:.2f} MB"),
        ("blur (Laplacian var) median / p10 / min",
         f"{info['blur']['median']:.1f} / {info['blur']['p10']:.1f} / {info['blur']['min']:.1f}"),
    ]
    w = max(len(k) for k, _ in rows)
    out = [f"{k:<{w}} : {v}" for k, v in rows]
    out += [f"CAVEAT: {c}" for c in info["caveats"]]
    return "\n".join(out)


def process_clip(clip: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir = ROOT / cfg["paths"]["results_dir"] / "stage1" / clip.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    timing: dict[str, float] = {}

    t = time.perf_counter()
    info = probe_clip(clip, cfg).to_dict()
    timing["probe_s"] = time.perf_counter() - t
    (out_dir / "probe.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(probe_table(info))

    t = time.perf_counter()
    records, stats = load_or_run_cached(clip, cfg)
    timing["track_wall_s"] = time.perf_counter() - t  # includes model load; ~0 on cache hit

    t = time.perf_counter()
    ann = write_annotated(clip, records, out_dir / "annotated.mp4", cfg, info["fps_nominal"])
    tdoc = build_tracks_doc(records, clip.stem, cfg, stats)
    write_tracks_doc(tdoc, out_dir / "tracks.json")
    timing["annotate_s"] = time.perf_counter() - t

    # 1f quality gate
    t = time.perf_counter()
    ts, _ = read_timestamps(clip)
    q = cfg["quality_gate"]
    dup = frame_difference_stats(clip, ts, float(q["duplicate_diff_percentile"]),
                                 float(q["duplicate_max_abs_diff"]))
    vcls = set(cfg["detector"]["vehicle_classes"])
    frag = {f["track_id"] for f in tdoc["fragments"]}
    confs = [r.conf for r in records if r.cls_name in vcls and r.track_id not in frag]
    gate = quality_gate(info, ts, dup, float(sum(confs) / len(confs)) if confs else None, cfg)
    (out_dir / "quality_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    timing["quality_gate_s"] = time.perf_counter() - t

    # 1e trajectories: only with a calibration (1d)
    t = time.perf_counter()
    try:
        calib = load_calibration(clip.stem)
        traj = build_trajectory(clip.stem, tdoc, calib, ts, info["fps_nominal"], gate, cfg)
        (out_dir / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")
        plot_speeds(traj, out_dir / "speed_vs_time.png")
        traj_status = {"status": "written", "n_vehicles": len(traj["vehicles"])}
    except CalibrationMissing as e:
        traj_status = {"status": "skipped", "reason": f"calibration missing (Stage 1d not done): {e}"}
    timing["trajectory_s"] = time.perf_counter() - t

    n_tr = len(tdoc["tracks"])
    return {
        "clip_id": clip.stem,
        "probe": info,
        "tracking": stats,
        "tracks_summary": {"n_tracks": n_tr, "n_fragments": len(tdoc["fragments"]),
                           "n_trajectory_ready": n_tr - len(tdoc["fragments"])},
        "annotated": ann,
        "quality_gate": gate,
        "duplicate_frames": dup,
        "trajectory": traj_status,
        "outputs_dir": str(out_dir),
        "timing": timing,
        "timing_total_s": sum(timing.values()),
    }


def main(argv: list[str]) -> int:
    cfg = load_pipeline_config()
    clips = [pathlib.Path(a) for a in argv] or sorted(
        p for p in (ROOT / cfg["paths"]["clips_dir"]).iterdir() if p.suffix.lower() in CLIP_EXTS
    )
    runs = [process_clip(c, cfg) for c in clips]
    for r in runs:
        print(f"\n[{r['clip_id']}] tracks per class (counts only, no accuracy claim):")
        for name, c in sorted(r["tracking"]["per_class"].items()):
            print(f"  {name:<11} tracks={c['n_tracks']:<4} detections={c['n_detections']:<5} "
                  f"mean_conf={c['mean_conf']:.3f}")
        print(f"  frames processed={r['tracking']['frames_processed']}  "
              f"from_cache={r['tracking']['from_cache']}  "
              f"track_wall_s={r['timing']['track_wall_s']:.1f}  total_s={r['timing_total_s']:.1f}")
        print(f"  annotated: {r['annotated']['path']}  (h264, mean fps {r['annotated']['fps_out_mean']})")
        ts_ = r["tracks_summary"]
        print(f"  tracks={ts_['n_tracks']} fragments={ts_['n_fragments']} trajectory-ready={ts_['n_trajectory_ready']}")
        g = r["quality_gate"]
        print(f"  quality gate: {g['result']}  reasons={g['reasons']}  notes={g['notes']}")
        print(f"  trajectory: {r['trajectory']}")
    res = {
        "stage": "1_batch2",
        "date": dt.date.today().isoformat(),
        "steps_done": ["1a", "1b", "1c", "1e (code; runs only with calibration)", "1f"],
        "steps_not_done": ["1d manual calibration"],
        "n_clips": len(runs),
        "note": "No ground truth: no tracking accuracy or ID-switch claim. Counts only.",
        "detector": {"weights": cfg["detector"]["weights"],
                     "weights_sha256": weights_sha256(cfg["detector"]["weights"])},
        "runs": runs,
    }
    rp = ROOT / cfg["paths"]["results_dir"] / f"stage1_batch2_{res['date']}.json"
    rp.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nresults: {rp}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
