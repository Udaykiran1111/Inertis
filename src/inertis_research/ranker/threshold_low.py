"""Stage 8 v3: lower ranker threshold for 'possible collision (low confidence)'.

NO training: the frozen v2 ranker (models/stage8_ranker_v2.json) only scores. Single-vehicle samples:
  - sim TRAIN singles: out-of-fold top episode score per (video, copy), copies = clean oracle + detector-like noisy
    (same samples and method as the v2 threshold; cached TRAIN feature rows data/cache/ranker_rows_step2.json);
  - sim VAL singles: full-model top score from the frozen v2 VAL runs (oracle and detector).
Threshold = smallest value with share of singles whose top score >= threshold <= low_fa_cap (0.10).
Real clips are never used. Writes results/stage8_v3_threshold_<date>.json; the value is copied into physics.yaml.

Usage: python -m inertis_research.ranker.threshold_low
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import sys
from typing import Any

import numpy as np
import yaml

from inertis.config import ROOT, load_physics_config
from inertis.stage8.rank import load_ranker, predict
from inertis_research.ranker.train_pair_ranker import threshold_from_singles


def train_singles(rk: dict[str, Any], rows_path: str, neg: str) -> list[dict[str, Any]]:
    rows = json.loads((ROOT / rows_path).read_text(encoding="utf-8"))
    assert rows["features"] == rk["features"]
    per: dict[tuple[str, int], list[list[float]]] = {}
    for r in rows["rows"]:
        if r["type"] == neg:
            per.setdefault((r["video"], r["copy"]), []).append(r["x"])
    out = []
    for (v, ck), xs in sorted(per.items()):
        xs = [x for x in xs if x is not None]
        top = float(predict(rk["models"][f"fold{rk['fold_of'][v]}"], np.array(xs)).max()) if xs else 0.0
        out.append({"source": "TRAIN out-of-fold", "video": v, "copy": ck, "top": top})
    return out


def val_singles(run_dirs: list[str], neg: str) -> list[dict[str, Any]]:
    out = []
    for d in run_dirs:
        p = ROOT / d
        with (p / "per_video.csv").open(encoding="utf-8", newline="") as f:
            vids = [r["video"] for r in csv.DictReader(f) if r["type"] == neg]
        for v in vids:
            j = json.loads((p / "videos" / f"{v}.json").read_text(encoding="utf-8"))
            out.append({"source": f"VAL {d.split('/')[-1]}", "video": v,
                        "top": max((c.get("score", 0.0) for c in j["candidates"]), default=0.0)})
    return out


def main(argv: list[str]) -> int:
    phys = load_physics_config()
    v3 = phys["stage8"]["v3"]
    ecfg = yaml.safe_load((ROOT / "config" / "research" / "sim_eval.yaml").read_text(encoding="utf-8"))
    rk = load_ranker(ROOT / phys["stage8"]["rank"]["model_path"])
    s = train_singles(rk, v3["threshold_low_source"]["train_rows"], ecfg["negative_type"]) + \
        val_singles(v3["threshold_low_source"]["val_runs"], ecfg["negative_type"])
    cap = float(v3["low_fa_cap"])
    thr = threshold_from_singles([x["top"] for x in s], cap)
    fa = sum(x["top"] >= thr for x in s)
    res = {"stage": "stage8 v3 lower threshold (A4)", "date": dt.date.today().isoformat(),
           "label": "SIMULATED sim TRAIN (out-of-fold) + VAL singles; threshold setting, not a held-out result",
           "ranker": phys["stage8"]["rank"]["model_path"], "v2_threshold": rk["threshold"], "low_fa_cap": cap,
           "threshold_low": thr, "n_single_samples": len(s), "fa_at_threshold_low": fa,
           "fa_at_v2_threshold": sum(x["top"] >= rk["threshold"] for x in s),
           "note": "VAL singles were used to set this threshold: sim VAL is no longer held out for v3.",
           "samples": sorted(s, key=lambda x: -x["top"])}
    p = ROOT / "results" / f"stage8_v3_threshold_{res['date']}.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"threshold_low {thr:.6f}  FA {fa}/{len(s)}  (v2 thr {rk['threshold']:.4f})  -> {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
