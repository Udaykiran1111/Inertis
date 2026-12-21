"""Summary tables, figures and failure list for the labelled evaluation. Label: "SIMULATED held-out test".

Usage: python -m inertis_research.evaluation.report  (reads results/eval/runs/*, writes results/eval/*)
Rates carry Wilson 95 % intervals (n is small for singles). Impact-time error = |midpoint of the reported
impact-time range - labelled accident_time|, over clips with an event (collision or possible collision).
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
from collections import Counter
from typing import Any

import yaml

from inertis.config import ROOT

VERDICTS = ["collision", "possible collision", "no collision", "insufficient", "unsupported vehicle type", "error"]
# dataviz reference palette, categorical slots in fixed order (validated light mode; contrast WARN -> labels shown)
C_ORACLE, C_DET = "#257de0", "#f47230"
C_VERDICT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#666666"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def ecfg() -> dict[str, Any]:
    """eval.yaml with the version folded into the label used in every title and file."""
    c = yaml.safe_load((ROOT / "config" / "research" / "sim_eval.yaml").read_text(encoding="utf-8"))
    c["label"] = f"{c['label']}, {c['version_text']}"
    return c


def read_run(run_dir: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with (run_dir / "per_video.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            for k in ("gt_pair", "pred_pair", "pred_pair_gt_ids"):
                r[k] = json.loads(r[k]) if r.get(k) else None
            r["pair_correct"] = r["pair_correct"] == "True"
            for k in ("t_gt_s", "t_range_lo_s", "t_range_hi_s", "t_err_mid_s"):
                r[k] = float(r[k]) if r.get(k) not in (None, "") else None
            r["t_inside_range"] = None if r.get("t_inside_range") in (None, "") else r["t_inside_range"] == "True"
            rows.append(r)
    return rows


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "rate": (k / n) if n else None, "wilson95": wilson(k, n)}


def time_stats(errs: list[float], tols: list[float]) -> dict[str, Any]:
    if not errs:
        return {"n": 0}
    s = sorted(errs)
    m = len(s)
    med = s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2
    return {"n": m, "mean_s": sum(s) / m, "median_s": med,
            **{f"share_within_{t}s": sum(e <= t for e in s) / m for t in tols}}


def group_metrics(rows: list[dict[str, Any]], tols: list[float]) -> dict[str, Any]:
    n = len(rows)
    vc = Counter(r["verdict"] for r in rows)
    ev = [r for r in rows if r["t_err_mid_s"] is not None]
    cor = [r for r in ev if r["pair_correct"]]
    ins = [r["t_inside_range"] for r in ev]
    return {"n": n, "correct_pair": _rate(sum(r["pair_correct"] for r in rows), n),
            "correct_pair_strict_collision_verdict": _rate(sum(r["pair_correct"] and r["verdict"] == "collision" for r in rows), n),
            "verdicts": {v: vc.get(v, 0) for v in VERDICTS},
            "impact_time_all_events": time_stats([r["t_err_mid_s"] for r in ev], tols),
            "impact_time_correct_pair": time_stats([r["t_err_mid_s"] for r in cor], tols),
            "impact_time_inside_range": _rate(sum(bool(i) for i in ins), len(ins))}


def singles_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    vc = Counter(r["verdict"] for r in rows)
    return {"n": n, "false_accept_collision": _rate(vc.get("collision", 0), n),
            "false_accept_incl_possible": _rate(vc.get("collision", 0) + vc.get("possible collision", 0), n),
            "verdicts": {v: vc.get(v, 0) for v in VERDICTS}}


def summarise_run(rows: list[dict[str, Any]], cfg: dict[str, Any]) -> dict[str, Any]:
    tols = [float(t) for t in cfg["time_tolerances_s"]]
    two = [r for r in rows if r["type"] in cfg["two_vehicle_types"]]
    sing = [r for r in rows if r["type"] == cfg["negative_type"]]
    return {"two_vehicle": group_metrics(two, tols),
            "per_type": {t: group_metrics([r for r in two if r["type"] == t], tols) for t in cfg["two_vehicle_types"]},
            "singles": singles_metrics(sing)}


def decision(oracle: dict[str, Any], det: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    o = oracle["two_vehicle"]["correct_pair"]["rate"]
    d = det["two_vehicle"]["correct_pair"]["rate"]
    gap_pp = 100.0 * (o - d)
    dr = cfg["decision_rule"]
    det_b = gap_pp > float(dr["detector_gap_pp"])
    s8_b = o < float(dr["oracle_min_rate"])
    which = ("both" if det_b and s8_b else "detector" if det_b else "Stage 8 logic" if s8_b else "neither")
    return {"oracle_rate_test": o, "detector_rate_test": d, "gap_pp": gap_pp, "detector_bottleneck": det_b,
            "stage8_logic_bottleneck": s8_b, "applies": which,
            "rule": f"detector if gap > {dr['detector_gap_pp']} pp; Stage 8 logic if oracle < {dr['oracle_min_rate']}"
                    " (ASSUMPTION, fixed before results)"}


# ---------------------------------------------------------------- figures
def _style(ax: Any) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_pair_by_type(so: dict[str, Any], sd: dict[str, Any], cfg: dict[str, Any], path: pathlib.Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    types = list(cfg["two_vehicle_types"]) + ["all two-vehicle"]
    get = lambda s, t: s["two_vehicle"]["correct_pair"] if t == "all two-vehicle" else s["per_type"][t]["correct_pair"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.38
    for j, (s, c, lab) in enumerate(((so, C_ORACLE, "oracle (GT boxes + ids)"), (sd, C_DET, "detector (fine-tuned yolo26n)"))):
        for i, t in enumerate(types):
            r = get(s, t)
            v = r["rate"] or 0.0
            x = i + (j - 0.5) * w
            ax.bar(x, v, w - 0.04, color=c, label=lab if i == 0 else None)
            ax.text(x, v + 0.02, f"{r['k']}/{r['n']}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(types)), types)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("correct colliding pair (share of videos)", color=TEXT2, fontsize=9)
    ax.set_title(f"Correct colliding pair by crash type, TEST split ({cfg['label']})", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_time_hist(ro: list[dict[str, Any]], rd: list[dict[str, Any]], cfg: dict[str, Any], path: pathlib.Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    two = cfg["two_vehicle_types"]
    eo = [r["t_err_mid_s"] for r in ro if r["type"] in two and r["t_err_mid_s"] is not None]
    ed = [r["t_err_mid_s"] for r in rd if r["type"] in two and r["t_err_mid_s"] is not None]
    hi = max([1.0] + eo + ed)
    bins = [i * 0.25 for i in range(int(math.ceil(hi / 0.25)) + 1)]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, e, c, lab in ((axs[0], eo, C_ORACLE, "oracle"), (axs[1], ed, C_DET, "detector")):
        ax.hist(e, bins=bins, color=c, edgecolor="white", linewidth=1.5)
        for t in cfg["time_tolerances_s"]:
            ax.axvline(float(t), color=TEXT2, linewidth=1, linestyle="--")
        ax.set_title(f"{lab}: {len(e)} two-vehicle videos with an event", color=TEXT, fontsize=9, loc="left")
        ax.set_xlabel("|impact-time range midpoint - labelled time| (s)", color=TEXT2, fontsize=9)
        _style(ax)
    axs[0].set_ylabel("videos", color=TEXT2, fontsize=9)
    fig.suptitle(f"Impact-time error, TEST split ({cfg['label']}); dashed = 0.5 s and 1 s", color=TEXT, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_verdicts(groups: list[tuple[str, dict[str, int]]], cfg: dict[str, Any], path: pathlib.Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(groups) + 1.6))
    for i, (lab, vc) in enumerate(groups):
        n = sum(vc.values()) or 1
        left = 0.0
        for v, c in zip(VERDICTS, C_VERDICT):
            k = vc.get(v, 0)
            if not k:
                continue
            ax.barh(i, k / n, left=left, color=c, edgecolor="white", linewidth=2, label=v if v not in ax.get_legend_handles_labels()[1] else None)
            if k / n >= 0.06:
                ax.text(left + k / n / 2, i, str(k), ha="center", va="center", fontsize=8, color=TEXT)
            left += k / n
    ax.set_yticks(range(len(groups)), [g[0] for g in groups], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of videos (counts in the bars)", color=TEXT2, fontsize=9)
    ax.set_title(f"Clip verdict distribution, TEST split ({cfg['label']})", color=TEXT, fontsize=10, loc="left")
    _style(ax)
    ax.yaxis.grid(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def fig_singles(items: list[tuple[str, dict[str, Any], str]], cfg: dict[str, Any], path: pathlib.Path, dpi: int) -> None:
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, (lab, s, c) in enumerate(items):
        for j, key in enumerate(("false_accept_collision", "false_accept_incl_possible")):
            r = s[key]
            v = r["rate"] or 0.0
            x = i + (j - 0.5) * 0.38
            ax.bar(x, v, 0.34, color=c, alpha=1.0 if j == 0 else 0.55)
            ax.text(x, v + 0.02, f"{r['k']}/{r['n']}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(items)), [it[0] for it in items], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("false-accept rate on single-vehicle crashes", color=TEXT2, fontsize=9)
    ax.set_title(f"False accepts on singles ({cfg['label']})\nleft bar: 'collision'; right (light): incl. 'possible collision'",
                 color=TEXT, fontsize=9, loc="left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------- main
def _flat(prefix: dict[str, str], g: dict[str, Any]) -> dict[str, Any]:
    cp, it = g["correct_pair"], g["impact_time_all_events"]
    ic = g["impact_time_correct_pair"]
    return {**prefix, "n": g["n"], "correct_pair_k": cp["k"], "correct_pair_rate": cp["rate"],
            "correct_pair_wilson95": cp["wilson95"],
            "correct_pair_strict_k": g["correct_pair_strict_collision_verdict"]["k"],
            "t_err_n": it.get("n"), "t_err_mean_s": it.get("mean_s"), "t_err_median_s": it.get("median_s"),
            "t_within_0.5s": it.get("share_within_0.5s"), "t_within_1.0s": it.get("share_within_1.0s"),
            "t_err_correct_pair_median_s": ic.get("median_s"),
            "t_inside_range_rate": g["impact_time_inside_range"]["rate"],
            **{f"verdict_{v}": g["verdicts"][v] for v in VERDICTS}}


def main(argv: list[str]) -> int:
    cfg = ecfg()
    base = ROOT / cfg["out_dir"]
    runs_dir = base / "runs"
    frozen = json.loads((base / "frozen_config.json").read_text(encoding="utf-8"))
    out = ROOT / cfg["report_dir"]
    out.mkdir(parents=True, exist_ok=True)
    u = "Uon" if frozen["decision_U_h_both_assignments"] else "Uoff"
    names = {"oracle_test": f"oracle_test_{u}", "detector_test": f"detector_test_{u}", "oracle_all": f"oracle_all_{u}"}
    rows = {k: read_run(runs_dir / v) for k, v in names.items() if (runs_dir / v / "per_video.csv").exists()}
    meta = {k: json.loads((runs_dir / v / "run.json").read_text(encoding="utf-8")) for k, v in names.items() if k in rows}
    summ = {k: summarise_run(v, cfg) for k, v in rows.items()}
    val = {}
    for d in sorted(runs_dir.glob("*_val_*")):
        val[d.name] = summarise_run(read_run(d), cfg)
    res: dict[str, Any] = {"label": cfg["label"], "version": cfg["version"], "protocol": "fixed before results",
                           "frozen_config": frozen, "runs": meta, "test": summ, "val_tuning_runs": val,
                           "decision": decision(summ["oracle_test"], summ["detector_test"], cfg)}
    (out / "summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    # tables
    tab = []
    for k, s in summ.items():
        mode, split = k.split("_")
        tab.append(_flat({"version": cfg["version"], "table": "two_vehicle", "mode": mode, "split": split, "group": "all two-vehicle"}, s["two_vehicle"]))
        for t, g in s["per_type"].items():
            tab.append(_flat({"table": "per_type", "mode": mode, "split": split, "group": t}, g))
        sg = s["singles"]
        tab.append({"table": "singles", "mode": mode, "split": split, "group": "single", "n": sg["n"],
                    "fa_collision_k": sg["false_accept_collision"]["k"], "fa_collision_rate": sg["false_accept_collision"]["rate"],
                    "fa_collision_wilson95": sg["false_accept_collision"]["wilson95"],
                    "fa_incl_possible_k": sg["false_accept_incl_possible"]["k"],
                    "fa_incl_possible_rate": sg["false_accept_incl_possible"]["rate"],
                    **{f"verdict_{v}": sg["verdicts"][v] for v in VERDICTS}})
    for name, s in val.items():
        tab.append(_flat({"table": "val_tuning", "mode": name, "split": "val", "group": "all two-vehicle"}, s["two_vehicle"]))
        sg = s["singles"]
        tab.append({"table": "val_tuning", "mode": name, "split": "val", "group": "single", "n": sg["n"],
                    "fa_collision_k": sg["false_accept_collision"]["k"], "fa_incl_possible_k": sg["false_accept_incl_possible"]["k"]})
    tab = [{"version": cfg["version"], **{k: v for k, v in r.items() if k != "version"}} for r in tab]
    keys = list(dict.fromkeys(k for r in tab for k in r))
    with (out / "summary_tables.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in tab:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    # per-video copies
    for k, fn in (("oracle_test", "per_video_oracle.csv"), ("detector_test", "per_video_detector.csv"),
                  ("oracle_all", "per_video_oracle_all.csv")):
        if k in rows:
            (out / fn).write_bytes((runs_dir / names[k] / "per_video.csv").read_bytes())
    # failures
    with (out / "failures.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["version", "mode", "split", "video", "type", "verdict", "why"])
        for k in ("oracle_test", "detector_test"):
            for r in rows[k]:
                two = r["type"] in cfg["two_vehicle_types"]
                bad = (two and not r["pair_correct"]) or (not two and r["verdict"] in ("collision", "possible collision")) \
                    or r["verdict"] in ("insufficient", "error")
                if bad:
                    w.writerow([cfg["version"], k.split("_")[0], "test", r["video"], r["type"], r["verdict"], r["reason"]])
    # figures
    fd = out / "figures"
    fd.mkdir(exist_ok=True)
    dpi = int(cfg["figure_dpi"])
    so, sd = summ["oracle_test"], summ["detector_test"]
    fig_pair_by_type(so, sd, cfg, fd / "correct_pair_by_type.png", dpi)
    fig_time_hist(rows["oracle_test"], rows["detector_test"], cfg, fd / "impact_time_error_hist.png", dpi)
    fig_verdicts([("oracle, two-vehicle", so["two_vehicle"]["verdicts"]), ("detector, two-vehicle", sd["two_vehicle"]["verdicts"]),
                  ("oracle, singles", so["singles"]["verdicts"]), ("detector, singles", sd["singles"]["verdicts"])],
                 cfg, fd / "verdict_distribution.png", dpi)
    items = [("oracle TEST", so["singles"], C_ORACLE), ("detector TEST", sd["singles"], C_DET)]
    if "oracle_all" in summ:
        items.append(("oracle ALL videos", summ["oracle_all"]["singles"], C_ORACLE))
    fig_singles(items, cfg, fd / "false_accept_singles.png", dpi)
    dcs = res["decision"]
    print(f"{cfg['label']}: oracle {dcs['oracle_rate_test']:.3f} detector {dcs['detector_rate_test']:.3f} "
          f"gap {dcs['gap_pp']:.1f} pp -> bottleneck: {dcs['applies']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
