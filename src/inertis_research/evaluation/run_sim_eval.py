"""Labelled evaluation runner (labelled simulated crash videos). EVALUATION ONLY; label "SIMULATED held-out test".

Usage: python -m inertis_research.evaluation.run_sim_eval --mode oracle|detector --split val|test|all [--u on|off] [--workers N]

Protocol: Stage 8 whole clip, product mode (no hint), pixel units.
oracle = ground-truth boxes and ids (no detector); detector = detector tracks from the cache
(VAL and TEST only). Decision U flag (stage8.motion.h_both_assignments) is set per run with --u (default = yaml).
Writes results/eval/runs/<run>/per_video.csv, <run>/videos/<stem>.json (compact) and <run>/run.json.
"""
from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import yaml

from inertis.config import ROOT, apply_overrides, load_physics_config, load_pipeline_config
from inertis.detect.yolo_track import Detection, cache_path, weights_sha256
from inertis_research.ranker.sim_dataset import VideoLabel, gt_boxes, gt_pair, gt_records, load_annotation, load_labels
from inertis_research.evaluation.scoring import match_tracks_to_gt
from inertis.stage8.contact import INSUFFICIENT
from inertis.stage8.detect import NO_COLLISION_EVALUABLE, UNSUPPORTED, run_stage8
from inertis.stage8.motion import COLLISION, NO_COLLISION, POSSIBLE
from inertis.stage8.rank import load_ranker, rank_stage8
from inertis.stage8.v3 import POSSIBLE_LOW, rank_stage8_v3

VERDICT = {COLLISION: "collision", POSSIBLE: "possible collision", POSSIBLE_LOW: "possible collision", NO_COLLISION: "no collision",
           NO_COLLISION_EVALUABLE: "no collision", INSUFFICIENT: "insufficient", UNSUPPORTED: "unsupported vehicle type"}
FIELDS = ["video", "split", "type", "gt_pair", "pred_pair", "pred_pair_gt_ids", "pair_correct", "verdict",
          "stage8_status", "t_gt_s", "t_range_lo_s", "t_range_hi_s", "t_err_mid_s", "t_inside_range",
          "n_candidates", "n_evaluable", "n_not_evaluable", "gt_pair_candidate_verdict", "reason"]


def eval_cfg() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config" / "research" / "sim_eval.yaml").read_text(encoding="utf-8"))


def config_hash(phys: dict[str, Any], pipe: dict[str, Any], ecfg: dict[str, Any]) -> str:
    ev = {k: v for k, v in ecfg.items() if k not in ("version", "version_text", "report_dir")}  # labels only, not protocol
    phys = {k: v for k, v in phys.items() if k != "_v2_ranker"}
    blob = json.dumps({"physics": phys, "pipeline": pipe, "eval": ev}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _cand_summary(x: dict[str, Any], id_map: dict[int, int | None] | None) -> dict[str, Any]:
    mot = x.get("motion") or {}
    pair = [int(p) for p in x["pair"]]
    return {"pair": pair, "pair_gt_ids": [p if id_map is None else id_map.get(p) for p in pair],
            "verdict": x.get("verdict"), "fail_reasons": x.get("fail_reasons"), "motion_reasons": mot.get("reasons"),
            "max_z": mot.get("max_z"), "assignment_source": mot.get("assignment_source"),
            "contact_window_s": [x["contact_start"]["t"], x["contact_end"]["t"]] if x.get("contact_start") and x.get("contact_end") else None}


def _reason(row: dict[str, Any], gt_c: dict[str, Any] | None, two: bool, tracked: bool) -> str:
    v = row["verdict"]
    if not two:
        return f"false accept: pair {row['pred_pair']} ({v})" if v in ("collision", "possible collision") else f"ok ({v})"
    if row["pair_correct"]:
        return "ok" if v == "collision" else f"ok ({v})"
    pre = f"wrong pair chosen {row['pred_pair']}; " if row["pred_pair"] else ""
    if gt_c is None:
        return pre + ("GT pair not a Stage 8 candidate" if tracked else "a GT vehicle has no matched track")
    why = gt_c.get("motion_reasons") or gt_c.get("fail_reasons") or []
    return pre + f"GT pair candidate: {gt_c['verdict']}" + (f" ({'; '.join(why)})" if why else "")


def evaluate_video(lab: VideoLabel, mode: str, phys: dict[str, Any], pipe: dict[str, Any], ecfg: dict[str, Any],
                   out_dir: pathlib.Path) -> dict[str, Any]:
    ann = load_annotation(lab)
    gp = gt_pair(ann)
    two = lab.crash_type in ecfg["two_vehicle_types"]
    vcls = set(pipe["detector"]["vehicle_classes"])
    if mode == "oracle":
        recs = gt_records(ann, lab, {int(k): v for k, v in ecfg["tag_to_class"].items()}, float(ecfg["oracle_conf"]))
        id_map = None
    else:
        cp = cache_path(lab.video_path, pipe)
        if not cp.exists():
            raise FileNotFoundError(f"detector cache missing for {lab.stem}: run python -m inertis.run_eval_detect")
        recs = [Detection(**r) for r in json.loads(cp.read_text(encoding="utf-8"))["records"]]
        rcfg = pipe["detector"].get("rescue") or {}
        if rcfg.get("enabled") and phys.get("_v3"):   # v6 A1: rescue detection (no labels used)
            recs = _rescue_sim(lab, recs, phys, pipe, vcls)
        id_map = match_tracks_to_gt(((r.frame, r.track_id, r.box_xyxy) for r in recs), gt_boxes(ann, lab),
                                    float(ecfg["match_iou_min"]))
    if phys.get("_v2_ranker") is not None:
        rk = phys["_v2_ranker"]
        key = f"fold{rk['fold_of'][lab.stem]}" if lab.stem in rk["fold_of"] else "full"   # TRAIN videos: out-of-fold
        if phys.get("_v3"):
            tp = phys["stage8"].get("temporal_prior") or {}
            peaks = None
            if tp.get("enabled") and float(tp.get("weight", 0)) > 0:     # v5 P1: signal from the video (no labels)
                from inertis.io.video import read_timestamps
                from inertis.stage8.temporal_prior import clip_signal, peaks_for
                ts, _ = read_timestamps(lab.video_path)
                sig = clip_signal(lab.stem, lab.video_path, ts, recs, vcls, tp, None, (lab.width, lab.height),
                                  ROOT / "results" / "eval" / "signals" / "sim")
                peaks = peaks_for(sig, tp)
            r8 = rank_stage8_v3(recs, {k: v for k, v in phys.items() if not k.startswith("_")}, vcls,
                                (lab.width, lab.height), rk, key, peaks=peaks)
        else:
            r8 = rank_stage8(recs, phys, vcls, (lab.width, lab.height), rk, key)
        cands = [{"pair": [int(p) for p in x["pair"]],
                  "pair_gt_ids": [p if id_map is None else id_map.get(p) for p in x["pair"]],
                  "verdict": f"rank {i + 1} (score {x['score']:.4f})", "score": x["score"], "t0": x["t0"],
                  "criterion": x["criterion"]} for i, x in enumerate(r8["candidates"])]
        if lab.stem in rk["fold_of"]:
            r8["model_key"] = key
    else:
        r8 = run_stage8(recs, phys, vcls, None, gmap=None, video_path=str(lab.video_path))
        cands = [_cand_summary(x, id_map) for x in r8["candidates"]]
    ev = r8.get("event")
    up = r8.get("unsupported_pair")
    pred = [int(p) for p in ev["pair"]] if ev else ([int(p) for p in up["pair"]] if up else None)
    pred_gt = None if pred is None else [p if id_map is None else id_map.get(p) for p in pred]
    correct = bool(ev and two and gp is not None and pred_gt is not None and None not in pred_gt and sorted(pred_gt) == list(gp))
    rank = {COLLISION: 0, POSSIBLE: 1, POSSIBLE_LOW: 1, UNSUPPORTED: 2, NO_COLLISION: 3, INSUFFICIENT: 4}
    gt_cs = [c for c in cands if gp is not None and None not in c["pair_gt_ids"] and sorted(c["pair_gt_ids"]) == list(gp)]
    gt_c = (min(gt_cs, key=lambda c: (rank.get(c["verdict"], 5), -c.get("score", 0.0))) if gt_cs else None)  # best episode
    tracked = id_map is None or (gp is not None and all(g in id_map.values() for g in gp))
    lo, hi = (float(ev["t_range_s"][0]), float(ev["t_range_s"][1])) if ev else (None, None)
    row = {"video": lab.stem, "split": lab.split, "type": lab.crash_type, "gt_pair": list(gp) if gp else None,
           "pred_pair": pred, "pred_pair_gt_ids": pred_gt, "pair_correct": correct,
           "verdict": VERDICT.get(r8["status"], r8["status"]), "stage8_status": r8["status"],
           "t_gt_s": lab.accident_time_s, "t_range_lo_s": lo, "t_range_hi_s": hi,
           "t_err_mid_s": None if lo is None else abs((lo + hi) / 2 - lab.accident_time_s),
           "t_inside_range": None if lo is None else bool(lo <= lab.accident_time_s <= hi),
           "n_candidates": r8["n_candidates"], "n_evaluable": r8["n_evaluable"], "n_not_evaluable": r8["n_not_evaluable"],
           "gt_pair_candidate_verdict": None if gt_c is None else gt_c["verdict"]}
    row["reason"] = _reason(row, gt_c, two, tracked)
    vd = out_dir / "videos"
    vd.mkdir(parents=True, exist_ok=True)
    (vd / f"{lab.stem}.json").write_text(json.dumps({"row": row, "event": ev, "candidates": cands,
                                                     "id_map": None if id_map is None else {str(k): v for k, v in id_map.items()}},
                                                    indent=1, default=float), encoding="utf-8")
    return row


def _rescue_sim(lab: VideoLabel, recs: list[Detection], phys: dict[str, Any], pipe: dict[str, Any],
                vcls: set[str]) -> list[Detection]:
    from inertis.detect.rescue import merge_windows, rescue, window_centres
    from inertis.io.video import read_timestamps
    from inertis.stage8.temporal_prior import clip_signal, peaks_for
    ph = {k: v for k, v in phys.items() if not k.startswith("_")}
    tp = ph["stage8"]["temporal_prior"]
    ts, _ = read_timestamps(lab.video_path)
    r0 = rank_stage8_v3(recs, ph, vcls, (lab.width, lab.height), phys["_v2_ranker"], "full")
    sig = clip_signal(lab.stem, lab.video_path, ts, recs, vcls, tp, None, (lab.width, lab.height),
                      ROOT / "results" / "eval" / "signals" / "sim")
    rc = pipe["detector"]["rescue"]
    wins = merge_windows(window_centres(r0, peaks_for(sig, tp), int(rc["n_top"])), float(rc["half_window_s"]),
                         float(ts[-1]) if len(ts) else 0.0)
    merged, _ = rescue(lab.stem, lab.video_path, recs, wins, ts, pipe, ROOT / "results" / "eval" / "rescue" / "sim")
    return merged


def _job(args: tuple[str, str, str, dict[str, Any], dict[str, Any], dict[str, Any], str]) -> dict[str, Any]:
    root, stem, mode, phys, pipe, ecfg, out = args
    lab = load_labels(pathlib.Path(root))[stem]
    try:
        return evaluate_video(lab, mode, phys, pipe, ecfg, pathlib.Path(out))
    except Exception as e:  # reported, never hidden
        return {"video": stem, "split": lab.split, "type": lab.crash_type, "verdict": "error", "pair_correct": False,
                "reason": f"error: {type(e).__name__}: {e}"}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["oracle", "detector"], required=True)
    ap.add_argument("--split", choices=["val", "test", "all"], required=True)
    ap.add_argument("--u", choices=["on", "off"], default=None, help="decision U flag for this run (default: yaml)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--stage8", choices=["v1", "v2", "v3a", "v3"], default="v1",
                    help="v3a = abandoned 2026-11-29 retrained-ranker attempt; v3 = 2026-11-30 code-only v3 (v2 ranker)")
    ap.add_argument("--variant", choices=["step2", "nostep2"], default="step2", help="v2: with / without the step 2 gates")
    ap.add_argument("--split2", default=None, help="v2 final run: train_extra = TRAIN-split videos (oracle, out-of-fold)")
    ap.add_argument("--runs-dir", default="runs", help="sub-folder of results/eval")
    ap.add_argument("--tracker", choices=["bytetrack", "botsort_reid"], default=None, help="v4 candidate (Part 3)")
    ap.add_argument("--weights", default=None, help="detector weights override (Part 4)")
    ap.add_argument("--imgsz", type=int, default=None, help="detector imgsz override (Part 4)")
    ap.add_argument("--videos", default=None, help="JSON file with a list of video stems (subset of the split)")
    a = ap.parse_args(argv)
    ecfg, phys = eval_cfg(), copy.deepcopy(load_physics_config())
    pipe = apply_overrides(load_pipeline_config(), a.tracker, a.weights, a.imgsz)
    if a.stage8 in ("v2", "v3a", "v3"):
        if a.variant == "nostep2":
            from inertis_research.ranker.train_pair_ranker import STEP2_OFF
            phys["stage8"]["contact"].update(STEP2_OFF)
        rk_cfg = phys["stage8"]["rank"]
        mp = ROOT / (rk_cfg["v3"]["model_path"] if a.stage8 == "v3a" else rk_cfg["model_path"])
        if a.variant == "nostep2":
            mp = mp.with_name(mp.stem + "_nostep2.json")
        phys["_v2_ranker"] = load_ranker(mp)
        phys["_v3"] = a.stage8 == "v3"
    if a.u is not None:
        phys["stage8"]["motion"]["h_both_assignments"] = a.u == "on"
    u = bool(phys["stage8"]["motion"]["h_both_assignments"])
    if a.mode == "detector" and (a.split == "all" or a.split2):
        ap.error("detector mode: VAL and TEST only (the detector was trained on the other split videos)")
    root = ROOT / ecfg["data_root"]
    labs = load_labels(root)
    stems = sorted(s for s in labs if a.split == "all" or labs[s].split == a.split)
    if a.split2 == "train_extra":
        stems += sorted(s for s in labs if labs[s].split == "train")
    if a.videos:
        keep = set(json.loads(pathlib.Path(a.videos).read_text(encoding="utf-8")))
        stems = [s for s in stems if s in keep]
    run = f"{a.mode}_{a.split}{'+train' if a.split2 else ''}_U{'on' if u else 'off'}{a.tag}"
    if a.stage8 in ("v2", "v3a", "v3"):
        run = f"{a.stage8}_{a.variant}_{run}"
    out = ROOT / ecfg["out_dir"] / a.runs_dir / run
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(str(root), s, a.mode, phys, pipe, ecfg, str(out)) for s in stems]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(_job, jobs))
    with (out / "per_video.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    w_name = pipe["detector"]["weights"]
    label = ecfg["label"] if a.split == "test" else (
        "SIMULATED VAL (development split; not held out for v3: threshold_low used VAL singles)" if a.split == "val"
        else f"SIMULATED, split {a.split} (not held out)")
    meta = {"label": label, "run": run, "mode": a.mode, "split": a.split, "decision_U_h_both_assignments": u,
            "date": dt.date.today().isoformat(), "n_videos": len(rows), "videos_subset_file": a.videos,
            "n_errors": sum(r["verdict"] == "error" for r in rows), "wall_s": time.perf_counter() - t0,
            "detector_weights": w_name if a.mode == "detector" else None,
            "detector_weights_sha256": weights_sha256(w_name) if a.mode == "detector" else None,
            "detector_tracker": pipe["detector"]["tracker"] if a.mode == "detector" else None,
            "detector_imgsz": pipe["detector"]["imgsz"] if a.mode == "detector" else None,
            "config_sha256": config_hash(phys, pipe, ecfg),
            "stage8": f"{a.stage8} ranker" if a.stage8 in ("v2", "v3a", "v3") else "v1 gates (whole clip, product mode, pixel units)",
            "ranker_sha256": (hashlib.sha256(mp.read_bytes()).hexdigest() if a.stage8 in ("v2", "v3a", "v3") else None),
            "ranker_variant": a.variant if a.stage8 in ("v2", "v3a", "v3") else None,
            "seeds": {"physics.stage9.seed": phys.get("stage9", {}).get("seed"),
                      "calibration_auto.seed": pipe["calibration_auto"]["seed"],
                      "note": "Stage 8 is deterministic (no sampling); detection deterministic on CPU"}}
    (out / "run.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    nc = sum(bool(r.get("pair_correct")) for r in rows)
    print(f"[{run}] {label}: videos={len(rows)} errors={meta['n_errors']} pair_correct={nc} "
          f"wall={meta['wall_s']:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
