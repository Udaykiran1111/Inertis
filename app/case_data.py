"""Turn the pipeline's own output files into the case dictionary used by the triage step and the report."""
from __future__ import annotations

import json
import pathlib
from typing import Any

IMPLAUSIBLE_MPS = 55.0   # = config/physics.yaml stage9.max_plausible_speed_lower_mps


def _load(p: pathlib.Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def speeds_from_stage9(s9: dict[str, Any]) -> list[dict[str, Any]]:
    """Structured Stage 9 result -> speed rows (raw values, unchanged)."""
    out: list[dict[str, Any]] = []
    est = s9.get("status") == "estimated"

    def add(v, q, kind, r):
        if isinstance(r, (list, tuple)) and len(r) == 2 and all(isinstance(x, (int, float)) for x in r):
            out.append({"vehicle": v, "quantity": q, "kind": kind, "lo": float(r[0]), "hi": float(r[1]),
                        "implausible_hidden": False})
    for v in s9.get("vehicles", []):
        tid = v.get("track_id")
        if est:
            add(tid, "pre", "estimated", v.get("pre_speed_mps"))
            add(tid, "post", "estimated", v.get("post_speed_mps"))
            add(tid, "delta_v", "estimated", v.get("delta_v_mps"))
        else:
            add(tid, "pre", "measured", v.get("pre_impact_speed_measured_mps"))
            add(tid, "physics_pre", "physics inverse (model)", v.get("pre_impact_speed_physics_mps"))
            add(tid, "post", "measured", v.get("post_impact_speed_range_mps"))
    if est:
        add(None, "closing", "estimated", s9.get("closing_speed_mps"))
    else:
        add(None, "closing", "measured", s9.get("closing_speed_range_mps"))
        add(None, "physics_closing", "physics inverse (model)", s9.get("closing_physics_mps"))
    return out


def stage0_from_files(clip_dir: pathlib.Path) -> dict[str, Any]:
    probe = _load(clip_dir / "probe.json") or {}
    gate = _load(clip_dir / "quality_gate.json") or {}
    ts = probe.get("timestamp_stats") or {}
    return {"duration_s": probe.get("duration_s"), "width": probe.get("width"), "height": probe.get("height"),
            "fps_effective": ts.get("fps_from_median_dt"), "fps_nominal": probe.get("fps_nominal"),
            "max_gap_s": ts.get("dt_max_s", (gate.get("metrics") or {}).get("max_gap_s")),
            "blur_median": (probe.get("blur") or {}).get("median"),
            "camera_motion_fail": None, "camera_motion_note": "not measured"}


def fmt(r, nd=1):
    return f"{r[0]:.{nd}f}-{r[1]:.{nd}f}"


def rng(x, unit="m/s"):
    return f"{x[0]:.1f}-{x[1]:.1f} {unit}" if isinstance(x, list) else str(x)


def _r(x, unit="m/s") -> str:
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
        return f"{x[0]:.1f}-{x[1]:.1f} {unit} ({x[0] * 3.6:.0f}-{x[1] * 3.6:.0f} km/h)" if unit == "m/s" else f"{x[0]:.1f}-{x[1]:.1f} {unit}"
    return str(x) if x is not None else "n/a"


def _phys(x) -> str:
    """Physics-inverse range: hidden when implausible."""
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, (int, float)) for v in x):
        if max(x) > IMPLAUSIBLE_MPS:
            return "implausible (flagged), not shown"
        return _r(x)
    return str(x) if x is not None else "n/a"


def physics_lines(s9: dict | None) -> list[str]:
    if not s9:
        return []
    est = s9.get("status") == "estimated"
    L = [f"Stage 9: {'ESTIMATED (contact not measured; ranges widened), confidence low' if est else 'rigid-body path (measured contact)'}"]
    for v in s9.get("vehicles", []):
        head = f"vehicle {v.get('track_id')} ({v.get('class')}, mass {v.get('mass_range_kg')} kg, ASSUMPTION)"
        if est:
            L.append(f"{head}: pre {_r(v.get('pre_speed_mps'))}; post {_r(v.get('post_speed_mps'))}; delta-v {_r(v.get('delta_v_mps'))}")
        else:
            L.append(f"{head}: pre-impact measured {_r(v.get('pre_impact_speed_measured_mps'))}; "
                     f"physics inverse {_phys(v.get('pre_impact_speed_physics_mps'))}; "
                     f"post-impact {_r(v.get('post_impact_speed_range_mps'))}")
    if est:
        L.append(f"closing speed (pre): {_r(s9.get('closing_speed_mps'))}")
    else:
        L.append(f"closing speed: {_r(s9.get('closing_speed_range_mps'))} (source {s9.get('closing_source')}); "
                 f"physics inverse {_phys(s9.get('closing_physics_mps'))}")
        if s9.get("impact_angle_range_deg"):
            L.append(f"impact angle: {_r(s9.get('impact_angle_range_deg'), 'deg')} ({s9.get('impact_angle_status')})")
    mc = s9.get("momentum_check")
    if mc:
        L.append(f"momentum check (flag only): {mc.get('result')}")
    elif s9.get("kept_assignments") is not None:
        L.append(f"momentum-consistent identity assignments kept: {len(s9['kept_assignments'])}")
    return L
