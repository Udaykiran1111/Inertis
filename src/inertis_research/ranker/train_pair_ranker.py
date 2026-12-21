"""Train the Stage 8 v2 pair ranker on the sim TRAIN split ONLY (project rule). CPU, seeded.

Usage: python -m inertis_research.ranker.train_pair_ranker [--variant step2|nostep2] [--workers N]
Data: split.json 'train' videos present on disk; oracle tracks (GT boxes + ids) + n_noisy_copies detector-like noisy
copies. Positives: episodes of the labelled pair with |t0 - accident time| <= pos_window_s; labelled-pair episodes
further away are excluded; all other episodes are negatives (singles: all episodes are negatives).
Out-of-fold (by video): each TRAIN video is scored by a model that never saw it; those scores set the threshold
(false accepts on TRAIN singles, clean + noisy copies, <= fa_cap) and give the TRAIN-video evaluation.
Writes models/<model_path> (private) and results/stage8_v2_train_<date>[_variant].json.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import pathlib
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import yaml

from inertis.config import ROOT, load_physics_config, load_pipeline_config
from inertis.detect.yolo_track import Detection
from inertis_research.ranker.sim_dataset import VideoLabel, gt_pair, gt_records, load_annotation, load_labels
from inertis.stage8.contact import TrackIndex, diag
from inertis.stage8.rank import FEATURES, candidate_table, fit_logreg, predict

STEP2_OFF = {"n_min": 5, "t_min_s": 0.3, "area_mode": "median_ref"}   # v1 values (step 2 reverted)


def physics_variant(variant: str) -> dict[str, Any]:
    phys = copy.deepcopy(load_physics_config())
    if variant == "nostep2":
        phys["stage8"]["contact"].update(STEP2_OFF)
    return phys


def add_noise(recs: list[Detection], frame_diag: float, nc: dict[str, Any], rng: np.random.Generator,
              contact: tuple[tuple[int, int], int] | None = None) -> tuple[list[Detection], dict[int, int]]:
    """Detector-like noise on oracle records. Returns (records, new id -> original id).
    contact = (labelled pair, accident frame): v3 augmentation, with contact_switch_prob one pair vehicle gets a new
    id from the accident frame on (the tracker re-identifies a vehicle at the contact)."""
    cswitch: dict[int, int] = {}
    if contact is not None and rng.random() < float(nc.get("contact_switch_prob", 0.0)):
        cswitch[int(contact[0][int(rng.integers(2))])] = int(contact[1])
    by_t: dict[int, list[Detection]] = {}
    for r in recs:
        by_t.setdefault(r.track_id, []).append(r)
    out, idmap = [], {}
    for tid in sorted(by_t):
        rs = sorted(by_t[tid], key=lambda r: r.frame)
        split = None
        if tid in cswitch:
            split = cswitch[tid]
        elif len(rs) > 10 and rng.random() < float(nc["id_switch_prob"]):
            split = rs[int(rng.integers(len(rs) // 10, len(rs) - len(rs) // 10))].frame
        idmap[tid] = tid
        for r in rs:
            b = r.box_xyxy
            d = diag(b)
            if d < float(nc["min_diag_frac"]) * frame_diag or rng.random() < float(nc["drop_prob"]):
                continue
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            s = rng.uniform(*nc["scale_range"])
            hw, hh = (b[2] - b[0]) / 2 * s, (b[3] - b[1]) / 2 * s
            j = rng.normal(0.0, float(nc["edge_sigma_frac"]) * d, 4)
            nb = [cx - hw + j[0], cy - hh + j[1], cx + hw + j[2], cy + hh + j[3]]
            if nb[2] <= nb[0] or nb[3] <= nb[1]:
                continue
            nid = tid if split is None or r.frame < split else tid + 1_000_000
            idmap[nid] = tid
            out.append(Detection(r.frame, r.t, nid, r.cls_id, r.cls_name, r.conf, [float(v) for v in nb]))
    return out, idmap


def video_rows(args: tuple[str, str, str, dict[str, Any], dict[str, Any], dict[str, Any], int]) -> list[dict[str, Any]]:
    root, stem, version, phys, pipe, ecfg, seed = args
    lab = load_labels(pathlib.Path(root))[stem]
    ann = load_annotation(lab)
    gp = gt_pair(ann)
    two = lab.crash_type in ecfg["two_vehicle_types"]
    vcls = set(pipe["detector"]["vehicle_classes"])
    rc = phys["stage8"]["rank"]
    feats = rc["v3"]["model_features"] if version == "v3" else rc["model_features"]
    fd = math.hypot(*frame_wh(ann, lab))
    base = gt_records(ann, lab, {int(k): v for k, v in ecfg["tag_to_class"].items()}, float(ecfg["oracle_conf"]))
    rng = np.random.default_rng([seed, zlib.crc32(stem.encode())])
    rows = []
    for copy_k in range(1 + int(rc["noise"]["n_noisy_copies"])):
        if copy_k == 0:
            recs, idmap = base, {r.track_id: r.track_id for r in base}
        else:
            ctc = (gp, lab.accident_frame) if (version == "v3" and two and gp is not None) else None
            recs, idmap = add_noise(base, fd, rc["noise"], rng, ctc)
        ix = TrackIndex.build(recs, vcls)
        for c in candidate_table(ix, phys, fd):
            orig = sorted(idmap.get(t, t) for t in c["pair"])
            is_gt = two and gp is not None and orig == list(gp)
            near = abs(c["t0"] - lab.accident_time_s) <= float(rc["pos_window_s"])
            if is_gt and not near:
                label = None
            else:
                label = int(is_gt and near)
            rows.append({"video": stem, "type": lab.crash_type, "copy": copy_k, "pair_orig": orig, "t0": c["t0"],
                         "label": label, "gt_pair_any_time": bool(is_gt),
                         "x": [c["features"][k] for k in feats]})
        if not any(r["copy"] == copy_k for r in rows):
            rows.append({"video": stem, "type": lab.crash_type, "copy": copy_k, "pair_orig": None, "t0": None,
                         "label": None, "gt_pair_any_time": False, "x": None})
    return rows


def frame_wh(ann: dict[str, Any], lab: VideoLabel) -> tuple[float, float]:
    """Frame size from labels.csv (width, height columns); sim videos are 1920x1080."""
    return float(lab.width), float(lab.height)


def threshold_from_singles(tops: list[float], cap: float) -> float:
    """Smallest threshold with (share of singles whose top score >= threshold) <= cap."""
    s = sorted(tops, reverse=True)
    k = int(math.floor(cap * len(s)))
    return float(s[k] + 1e-9) if k < len(s) else 0.0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["step2", "nostep2"], default="step2")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--version", choices=["v2", "v3"], default="v2")
    a = ap.parse_args(argv)
    ecfg = yaml.safe_load((ROOT / "config" / "research" / "sim_eval.yaml").read_text(encoding="utf-8"))
    pipe, phys = load_pipeline_config(), physics_variant(a.variant)
    rc = phys["stage8"]["rank"]
    feats = rc["v3"]["model_features"] if a.version == "v3" else rc["model_features"]
    root = ROOT / ecfg["data_root"]
    labs = load_labels(root)
    train = sorted(s for s in labs if labs[s].split == "train")      # TRAIN split ONLY
    seed = int(rc["seed"])
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        allrows = [r for rr in ex.map(video_rows, [(str(root), s, a.version, phys, pipe, ecfg, seed) for s in train]) for r in rr]
    cache = ROOT / pipe["paths"]["cache_dir"] / f"ranker_rows_{a.version}_{a.variant}.json"   # TRAIN feature rows (diagnostics)
    cache.write_text(json.dumps({"features": feats, "rows": allrows}), encoding="utf-8")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train))
    fold_of = {train[i]: int(k % int(rc["n_folds"])) for k, i in enumerate(perm)}
    lab_rows = [r for r in allrows if r["label"] is not None and r["x"] is not None]

    def fit(rows: list[dict[str, Any]]) -> dict[str, Any]:
        X = np.array([r["x"] for r in rows])
        y = np.array([r["label"] for r in rows], dtype=float)
        npos = max(1.0, y.sum())
        w = np.where(y == 1, (len(y) - npos) / npos, 1.0)
        return fit_logreg(X, y, w, float(rc["l2"]))
    models = {"full": fit(lab_rows)}
    for k in range(int(rc["n_folds"])):
        models[f"fold{k}"] = fit([r for r in lab_rows if fold_of[r["video"]] != k])
    # out-of-fold top episode per (video, copy)
    per: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in allrows:
        per.setdefault((r["video"], r["copy"]), []).append(r)
    oof: dict[tuple[str, int], dict[str, Any]] = {}
    for (v, ck), rs in per.items():
        rs = [r for r in rs if r["x"] is not None]
        if not rs:
            oof[(v, ck)] = {"top": 0.0, "pair": None, "t0": None, "type": labs[v].crash_type}
            continue
        sc = predict(models[f"fold{fold_of[v]}"], np.array([r["x"] for r in rs]))
        i = int(np.argmax(sc))
        oof[(v, ck)] = {"top": float(sc[i]), "pair": rs[i]["pair_orig"], "t0": rs[i]["t0"], "type": labs[v].crash_type,
                        "gt": rs[i]["gt_pair_any_time"]}
    singles = [o["top"] for (v, ck), o in oof.items() if o["type"] == ecfg["negative_type"]]
    thr = threshold_from_singles(singles, float(rc["fa_cap"]))
    two = [(v, ck, o) for (v, ck), o in oof.items() if o["type"] in ecfg["two_vehicle_types"]]
    met = {}
    for ck in sorted({ck for _, ck in oof}):
        tw = [o for v, c2, o in two if c2 == ck]
        sg = [o for (v, c2), o in oof.items() if c2 == ck and o["type"] == ecfg["negative_type"]]
        met[f"copy{ck}"] = {"two_vehicle_n": len(tw),
                            "correct_pair_top1_any_score": sum(bool(o.get("gt")) for o in tw),
                            "correct_pair_at_threshold": sum(bool(o.get("gt")) and o["top"] >= thr for o in tw),
                            "singles_n": len(sg), "singles_fa_at_threshold": sum(o["top"] >= thr for o in sg)}
    out = {"label": "SIMULATED sim TRAIN split, out-of-fold (training diagnostics, not a held-out result)",
           "date": dt.date.today().isoformat(), "variant": a.variant, "n_train_videos": len(train),
           "n_rows": len(allrows), "n_labelled": len(lab_rows), "n_pos": int(sum(r["label"] for r in lab_rows)),
           "threshold": thr, "fa_cap": rc["fa_cap"], "n_single_samples": len(singles), "oof_metrics": met,
           "copies": "copy0 = clean oracle tracks; copy1.. = detector-like noisy copies",
           "coef_standardised": dict(zip(feats, models["full"]["beta"][:-1])),
           "converged": {k: m["converged"] for k, m in models.items()}}
    mp = ROOT / (rc["v3"]["model_path"] if a.version == "v3" else rc["model_path"])
    if a.variant != "step2":
        mp = mp.with_name(mp.stem + f"_{a.variant}.json")
    mp.write_text(json.dumps({"features": feats, "models": models, "threshold": thr, "fold_of": fold_of,
                              "variant": a.variant, "version": a.version, "trained_on": "sim TRAIN split only", "seed": seed}), encoding="utf-8")
    out["version"] = a.version
    rp = ROOT / "results" / f"stage8_{a.version}_train_{out['date']}_{a.variant}.json"
    rp.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[{a.version} {a.variant}] train videos {len(train)} rows {len(allrows)} pos {out['n_pos']} thr {thr:.4f} "
          f"oof {json.dumps(met['copy0'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
