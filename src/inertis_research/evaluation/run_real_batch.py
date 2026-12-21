"""REAL held-out evaluation on a labelled set of real videos (evaluation only; config/research/real_eval.yaml).

For each clip of one set (dev | test) the PRODUCT pipeline runs unchanged: whole clip, no hint, automatic
calibration, Stage 8 v2. labels.csv is read only here, by the scorer, after the pipeline has returned.

Scoring:
  (a) detected   : verdict is "collision detected" or "possible collision"
  (b) time_ok    : |midpoint of the impact-time range - accident_time| <= time_tolerance_s
  (c) location_ok: contact point (normalised image coords) inside the labelled box expanded by box_expand_norm
  (d) single clips: any (a) verdict = false accept
Quality-gate rejections and crashes are kept as rows and counted separately (never dropped).

Usage: python -m inertis_research.evaluation.run_real_batch --set dev
       python -m inertis_research.evaluation.run_real_batch --set test --freeze     (writes the freeze file; then)
       python -m inertis_research.evaluation.run_real_batch --set test
Per-clip pipeline outputs are cached in results/real_eval/<set>/clips/<stem>.json (resume after a host stop).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import pathlib
import sys
import traceback
from typing import Any

import yaml

from inertis.config import ROOT, deep_merge, load_physics_config, load_pipeline_config
from inertis_research.evaluation.report import wilson
from inertis.stage8.motion import COLLISION, POSSIBLE
from inertis.stage8.v3 import POSSIBLE_LOW

GATE_REJECT = "insufficient input quality"


def load_cfg(name: str = "real_eval.yaml") -> dict[str, Any]:
    return yaml.safe_load((ROOT / "config" / "research" / name).read_text(encoding="utf-8"))


def wait_for_memory(min_gb: float, poll_s: float) -> None:
    """Pause while free RAM is below min_gb (overnight protocol); never restarts finished clips."""
    import time
    import psutil
    while psutil.virtual_memory().available / 1e9 < min_gb:
        print(f"  free RAM {psutil.virtual_memory().available / 1e9:.2f} GB < {min_gb} GB: waiting {poll_s:.0f} s", flush=True)
        time.sleep(poll_s)


def load_labels(ecfg: dict[str, Any]) -> list[dict[str, str]]:
    p = ROOT / ecfg["data_root"] / ecfg["labels_csv"]
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def video_path(ecfg: dict[str, Any], label_path: str) -> pathlib.Path:
    return ROOT / ecfg["data_root"] / ecfg["videos_dir"] / pathlib.PurePosixPath(label_path).name


def frame_size(video: pathlib.Path) -> tuple[float, float]:
    import cv2
    cap = cv2.VideoCapture(str(video))
    wh = (float(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return wh


def _contact_px(out: dict[str, Any]) -> tuple[list[float] | None, str]:
    ce = out.get("collision_event")
    if ce:
        return list(ce["location"]["pixel_xy"]), "collision_event.location.pixel_xy"
    ev = (out.get("stage8") or {}).get("event") or {}
    if ev.get("contact_point_px"):                       # v3 (A3): every event carries an image point
        return list(ev["contact_point_px"]), "stage8 event contact_point_px (box-contact geometry)"
    r = ev.get("contact_rect_px")
    if r:
        return [(r[0] + r[2]) / 2, (r[1] + r[3]) / 2], "stage8 event contact_rect_px centre"
    return None, "none"


def run_clip(video: pathlib.Path, cfg: dict[str, Any], phys: dict[str, Any], version: str,
             time_hint_s: float | None = None) -> dict[str, Any]:
    """Product pipeline only; NO label is passed in, except time_hint_s in the ASSISTED evaluation mode (v6 A3:
    the labelled accident time as an investigator's hint; never a product input). Returns a compact JSON-safe record."""
    from inertis.run_pipeline import run
    try:
        out = run(video.stem, cfg, phys, video=video, stage8_version=version, time_hint_s=time_hint_s)
    except Exception as e:  # kept as a row (never dropped)
        return {"status": "crash", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
    s8 = out.get("stage8") or {}
    ev = s8.get("event") or {}
    px, src = _contact_px(out)
    w, h = frame_size(video)
    return {"status": out["status"], "gate": out.get("stage1", {}).get("gate"),
            "gate_reasons": out.get("stage1", {}).get("reasons"), "stage8_version": out.get("stage8_version"),
            "n_candidates": s8.get("n_candidates"), "pair": ev.get("pair"), "t_range_s": ev.get("t_range_s"),
            "contact_px": px, "contact_source": src, "frame_wh": [w, h], "status_text": s8.get("status_text"),
            "stage9": (out.get("stage9") or {}).get("status"),
            "collision_event_written": "collision_event" in out, "replay": bool(out.get("replay")),
            "calib_flags": (out.get("calibration") or {}).get("flags"), "wall_s": out.get("wall_s"),
            "time_hint_s": time_hint_s, "rescue": out.get("rescue")}


def score_clip(lab: dict[str, str], rec: dict[str, Any], ecfg: dict[str, Any]) -> dict[str, Any]:
    """Labels are used here only."""
    st = rec["status"]
    single = lab["type"] == ecfg["negative_type"]
    detected = st in (COLLISION, POSSIBLE, POSSIBLE_LOW)   # (a) any collision / possible-collision level
    row: dict[str, Any] = {"clip": pathlib.PurePosixPath(lab["path"]).stem, "set": lab.get("set", "test"), "type": lab["type"],
                           "status": st, "gate_rejected": st == GATE_REJECT, "crash": st == "crash",
                           "old_gate_failed": rec.get("gate") not in (None, "passed"),
                           "detected": detected, "accident_time_s": float(lab["accident_time"])}
    tr = rec.get("t_range_s")
    mid = (float(tr[0]) + float(tr[1])) / 2 if (detected and tr) else None
    row.update(t_lo_s=tr[0] if tr else None, t_hi_s=tr[1] if tr else None, t_mid_s=mid,
               t_err_s=abs(mid - row["accident_time_s"]) if mid is not None else None)
    row["time_ok"] = bool(row["t_err_s"] is not None and row["t_err_s"] <= float(ecfg["time_tolerance_s"]))
    px = rec.get("contact_px")
    if detected and px:
        w, h = rec["frame_wh"]
        cx, cy = px[0] / w, px[1] / h
        e = float(ecfg["box_expand_norm"])
        x1, y1, x2, y2 = (float(lab[k]) for k in ("x1", "y1", "x2", "y2"))
        row.update(contact_x_norm=cx, contact_y_norm=cy,
                   location_ok=bool(x1 - e <= cx <= x2 + e and y1 - e <= cy <= y2 + e))
    else:
        row.update(contact_x_norm=None, contact_y_norm=None, location_ok=False)
    row["contact_source"] = rec.get("contact_source")
    row["all_ok"] = (not single) and detected and row["time_ok"] and row["location_ok"]
    row["false_accept"] = single and detected
    row["reason"] = failure_reason(row, rec, single)
    return row


def failure_reason(row: dict[str, Any], rec: dict[str, Any], single: bool) -> str:
    if row["crash"]:
        return "crash: " + rec.get("error", "")
    if row["gate_rejected"]:
        return "quality gate: " + ("; ".join(rec.get("gate_reasons") or []) if rec.get("gate") not in (None, "passed")
                                   and not rec.get("status_text") else (rec.get("status_text") or ""))
    if single:
        return f"false accept ({row['status']})" if row["detected"] else ""
    if not row["detected"]:
        return f"not detected: {row['status']}"
    bad = []
    if not row["time_ok"]:
        bad.append(f"time error {row['t_err_s']:.2f} s" if row["t_err_s"] is not None else "no time range")
    if not row["location_ok"]:
        bad.append("contact outside box" if row["contact_x_norm"] is not None else "no contact point")
    return "; ".join(bad)


def _rate(k: int, n: int, z: float) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "wilson95": [round(x, 3) for x in wilson(k, n, z)] if n else None}


def summarise(rows: list[dict[str, Any]], ecfg: dict[str, Any], label: str) -> dict[str, Any]:
    z = float(ecfg["wilson_z"])
    two = [r for r in rows if r["type"] != ecfg["negative_type"]]
    sing = [r for r in rows if r["type"] == ecfg["negative_type"]]

    def block(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        passed = [r for r in rs if not r["gate_rejected"] and not r["crash"]]
        flagged = [r for r in rs if r.get("old_gate_failed")]
        return {"n": n, "gate_rejected": sum(r["gate_rejected"] for r in rs), "crash": sum(r["crash"] for r in rs),
                "old_gate_failed": len(flagged),
                "old_gate_failed_detected": sum(r["detected"] for r in flagged),
                "old_gate_failed_all_ok": sum(r["all_ok"] for r in flagged),
                "a_detected": _rate(sum(r["detected"] for r in rs), n, z),
                "b_time_within_tol": _rate(sum(r["time_ok"] for r in rs), n, z),
                "c_location_in_box": _rate(sum(r["location_ok"] for r in rs), n, z),
                "a_and_b_and_c": _rate(sum(r["all_ok"] for r in rs), n, z),
                "gate_passed_only": {"n": len(passed),
                                     "a_detected": _rate(sum(r["detected"] for r in passed), len(passed), z),
                                     "a_and_b_and_c": _rate(sum(r["all_ok"] for r in passed), len(passed), z)}}

    types = sorted({r["type"] for r in two})
    return {"label": label, "date": dt.date.today().isoformat(), "n_clips": len(rows),
            "denominator_note": "rates over ALL clips of the group; gate rejections and crashes count as not detected "
                                "(also shown separately, and 'gate_passed_only' excludes them)",
            "two_vehicle": block(two), "by_type": {t: block([r for r in two if r["type"] == t]) for t in types},
            "single": {"n": len(sing), "gate_rejected": sum(r["gate_rejected"] for r in sing),
                       "crash": sum(r["crash"] for r in sing),
                       "d_false_accept": _rate(sum(r["false_accept"] for r in sing), len(sing), z)},
            "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})}}


def _hashes(ecfg: dict[str, Any]) -> dict[str, str]:
    fs = list(ecfg["frozen_config_files"]) + [str(p.relative_to(ROOT)).replace("\\", "/") for g in
                                              ecfg.get("frozen_code_globs", []) for p in sorted(ROOT.glob(g))]
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in fs}


def _write_csv(p: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0]) if rows else ["clip"]
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["dev", "test"], required=True)
    ap.add_argument("--freeze", action="store_true", help="write the frozen-config hashes and stop")
    ap.add_argument("--config", default="real_eval.yaml", help="config/<name>: real_eval.yaml")
    a = ap.parse_args(argv)
    ecfg = load_cfg(a.config)
    out_root = ROOT / ecfg["out_dir"]
    freeze = ROOT / ecfg["freeze_file"] if ecfg.get("freeze_file") else out_root / "frozen_config.json"
    if a.freeze:
        freeze.parent.mkdir(parents=True, exist_ok=True)
        freeze.write_text(json.dumps({"date": dt.datetime.now().isoformat(timespec="seconds"),
                                      "sha256": _hashes(ecfg)}, indent=1), encoding="utf-8")
        print(f"frozen: {freeze}")
        return 0
    if a.set == "test":
        if not freeze.exists():
            print("refusing: run --freeze first (config must be frozen before the test run)")
            return 2
        if json.loads(freeze.read_text(encoding="utf-8"))["sha256"] != _hashes(ecfg):
            print("refusing: config changed since the freeze")
            return 2
    cfg, phys = load_pipeline_config(), load_physics_config()
    if ecfg.get("pipeline_overrides"):        # evaluation-only candidates (v4 tracker / new detector): never the product yaml
        cfg = deep_merge(cfg, ecfg["pipeline_overrides"])
        from inertis.config import apply_tracker_flag
        cfg = apply_tracker_flag(cfg)
        print(f"pipeline_overrides: {ecfg['pipeline_overrides']} -> tracker {cfg['detector']['tracker']}, "
              f"weights {cfg['detector']['weights']}, imgsz {cfg['detector']['imgsz']}", flush=True)
    if ecfg.get("physics_overrides"):         # optional changes to the physics settings
        phys = deep_merge(phys, ecfg["physics_overrides"])
        print(f"physics_overrides: {ecfg['physics_overrides']}", flush=True)
    if a.set == "test" and ecfg.get("dev_only"):
        print("refusing: this config is dev-only; the test set must not be touched")
        return 2
    # 'all_rows: true' scores every row (for data without a 'set' column)
    labels = [r for r in load_labels(ecfg) if ecfg.get("all_rows") or r.get("set") == a.set]
    set_dir = out_root / a.set
    cdir = set_dir / "clips"
    cdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, lab in enumerate(labels):
        v = video_path(ecfg, lab["path"])
        cp = cdir / f"{v.stem}.json"
        if cp.exists():
            rec = json.loads(cp.read_text(encoding="utf-8"))
        else:
            if ecfg.get("min_free_ram_gb"):
                wait_for_memory(float(ecfg["min_free_ram_gb"]), float(ecfg.get("ram_poll_s", 60)))
            hint = float(lab["accident_time"]) if ecfg.get("assisted") else None   # ASSISTED only (v6 A3)
            rec = run_clip(v, cfg, phys, ecfg["stage8_version"], hint)   # label NOT passed (except the ASSISTED hint)
            cp.write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
        row = score_clip(lab, rec, ecfg)
        rows.append(row)
        print(f"[{i + 1}/{len(labels)}] {row['clip']} {row['type']}: {row['status']} | {row['reason'] or 'ok'}",
              flush=True)
    label = ecfg["label"] if a.set == "test" else ecfg.get("dev_label", "REAL dev clips (development set, not a result)")
    summ = summarise(rows, ecfg, label)
    summ["set"] = a.set
    dest = out_root if a.set == "test" else set_dir
    _write_csv(dest / "per_clip.csv", rows)
    _write_csv(dest / "failures.csv", [{"clip": r["clip"], "type": r["type"], "status": r["status"],
                                        "reason": r["reason"]} for r in rows if r["reason"]])
    (dest / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    t = summ["two_vehicle"]
    print(f"two-vehicle n={t['n']} detected {t['a_detected']['k']} time {t['b_time_within_tol']['k']} "
          f"loc {t['c_location_in_box']['k']} all {t['a_and_b_and_c']['k']} gate_rej {t['gate_rejected']} "
          f"crash {t['crash']} | singles FA {summ['single']['d_false_accept']['k']}/{summ['single']['n']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
