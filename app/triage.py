"""Deterministic three-tier display triage .

DISPLAY RULES ONLY: not validated, never used to filter
any benchmark table. Input = a normalised case dict (built by app.sources from cached files); thresholds from
config/app.yaml. No fault or liability is computed anywhere.

Normalised case dict (all keys optional except v4.status):
  stage0: {max_gap_s, blur_median, camera_motion_fail: bool}
  v4:     {status, pair, t_range_s, gate_reasons: [str], calib_flags: [str]}
  stage9: {status: 'run' | 'estimated' | 'not run' | None, flags: [str],
           speeds: [{vehicle, quantity, kind, lo, hi, implausible_hidden}]}
  v7:     {verdict, reason_codes: [str]}
Rule order: Tier 3 checks, then Tier 2 checks, else Tier 1.
"""
from __future__ import annotations

import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_app_config(path: pathlib.Path | None = None) -> dict[str, Any]:
    """config/app.yaml + the single review threshold from config/display.yaml (one source for app and reports)."""
    cfg = yaml.safe_load((path or ROOT / "config" / "app.yaml").read_text(encoding="utf-8"))
    disp = yaml.safe_load((ROOT / "config" / "display.yaml").read_text(encoding="utf-8"))
    cfg["triage"]["speed_plausibility_max_mps"] = float(disp["speed_plausibility_max_mps"])
    return cfg


def _codes_from_flags(flags: list[str], patterns: dict[str, list[str]]) -> list[str]:
    out: list[str] = []
    low = [f.lower() for f in flags]
    for code, pats in patterns.items():
        if any(p.lower() in f for p in pats for f in low):
            out.append(code)
    return out


def implausible_speeds(case: dict[str, Any], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Speed ranges whose upper bound exceeds the review threshold (or that Stage 9 / the renderer already hid as
    implausible). Raw values are never changed; this only selects them for display flagging."""
    t = cfg["triage"]
    lim = float(t["speed_plausibility_max_mps"])
    qs = set(t["speed_check_quantities"])
    out = []
    for s in (case.get("stage9") or {}).get("speeds") or []:
        if s.get("quantity") not in qs:
            continue
        if s.get("implausible_hidden") or (s.get("hi") is not None and float(s["hi"]) > lim):
            out.append(s)
    return out


def has_valid_pre_post(case: dict[str, Any], cfg: dict[str, Any]) -> bool:
    """At least one vehicle with a numeric pre AND post range whose upper bounds are within the threshold."""
    lim = float(cfg["triage"]["speed_plausibility_max_mps"])
    by_v: dict[Any, set[str]] = {}
    for s in (case.get("stage9") or {}).get("speeds") or []:
        if s.get("vehicle") is None or s.get("lo") is None or s.get("hi") is None or s.get("implausible_hidden"):
            continue
        if s["quantity"] in ("pre", "post") and float(s["hi"]) <= lim:
            by_v.setdefault(s["vehicle"], set()).add(s["quantity"])
    return any({"pre", "post"} <= q for q in by_v.values())


def triage(case: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    t = cfg["triage"]
    s0 = case.get("stage0") or {}
    v4 = case.get("v4") or {}
    s9 = case.get("stage9") or {}
    v7 = case.get("v7") or {}
    status = v4.get("status") or "unknown"
    flags = list(v4.get("gate_reasons") or []) + list(v4.get("calib_flags") or []) + list(s9.get("flags") or [])
    codes = _codes_from_flags(flags, t["flag_patterns"])
    if s0.get("camera_motion_fail") and "camera_motion_fail" not in codes:
        codes.append("camera_motion_fail")
    is_event = status in t["event_statuses"]
    reasons3: list[str] = []
    sub = None
    if not is_event:
        reasons3.append("v4_no_collision")
        sub = {"insufficient input quality": "input quality gate rejected the clip",
               "crash": "pipeline error"}.get(status, "no two-vehicle collision found")
        if "unsupported" in status:
            sub = "unsupported vehicle type"
    if "camera_motion_fail" in codes:
        reasons3.append("camera_motion_fail")
        sub = sub or "camera moving or scene cut"
    gap = s0.get("max_gap_s")
    if gap is not None and float(gap) > float(t["fatal_gap_s"]) and not is_event:
        reasons3.append("fatal_frame_gap")
    if v7.get("verdict") in t["v7_tier3_verdicts"]:
        reasons3.append(f"v7_audit_{v7['verdict']}")
        sub = sub or ("audit: single-vehicle event, no confirmed two-vehicle collision"
                      if v7["verdict"] == "single_vehicle_event" else
                      "audit: inconclusive, no confirmed two-vehicle collision")
    implaus = implausible_speeds(case, cfg)
    reasons2: list[str] = []
    if implaus:
        reasons2.append("speed_above_review_threshold")
    for c in ("scale_disagreement", "inconsistent_low_trust", "identity_ambiguous"):
        if c in codes:
            reasons2.append(c)
    blur = s0.get("blur_median")
    if blur is not None and float(blur) < float(t["min_blur_laplacian_var"]):
        reasons2.append("blur_below_threshold")
    if is_event and status != t["collision_status"]:
        reasons2.append("low_confidence_verdict")
    if is_event and not has_valid_pre_post(case, cfg):
        reasons2.append("no_valid_pre_post_speed_range")
    if reasons3:
        tier = 3
    elif reasons2:
        tier = 2
    else:
        tier = 1
    return {"tier": tier, "badge": t["labels"][tier], "sub_reason": sub if tier == 3 else None,
            "tier3_reasons": reasons3, "tier2_reasons": reasons2, "flag_codes": codes,
            "v7_reason_codes": list(v7.get("reason_codes") or []),
            "implausible": [{k: s.get(k) for k in ("vehicle", "quantity", "kind", "lo", "hi")} for s in implaus],
            "stage9_mode": s9.get("status"), "note": t["note"], "footer": t["footer"]}
