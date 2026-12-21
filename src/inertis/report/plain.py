"""Plain-language names for the UI and the report (). The technical names are kept only in the appendix
and the Technical tab. Every sentence describes what the software measured or could not measure; none assigns fault."""
from __future__ import annotations

from typing import Any

TIERS = {
    1: {"label": "NO QUALITY FLAGS", "colour": "#15803d",
        "explain": "The automatic checks raised no quality warning. The figures are still estimates with ranges."},
    2: {"label": "FLAGGED", "colour": "#b45309",
        "explain": "A replay was produced, but at least one quality warning applies. Read the reasons before using any figure."},
    3: {"label": "NOT RECONSTRUCTED", "colour": "#b91c1c",
        "explain": "The software could not reconstruct a two-vehicle collision from this video, so no replay or speeds are given."},
}

REASONS = {
    # NOT RECONSTRUCTED (tier 3)
    "v4_no_collision": "No contact between two vehicles was found in the video.",
    "camera_motion_fail": "The camera moves or the video has a scene cut, so road distances cannot be measured.",
    "fatal_frame_gap": "Frames are missing for too long, and no usable vehicle pair was found.",
    "v7_audit_single_vehicle_event": "A second check found only a single-vehicle event.",
    "v7_audit_inconclusive": "A second check was inconclusive.",
    # FLAGGED (tier 2)
    "speed_above_review_threshold": "At least one speed range goes above the review limit, so the software hides it.",
    "scale_disagreement": "Two ways of measuring the road scale disagree, so distances and speeds are less certain.",
    "inconsistent_low_trust": "The measurements are not consistent with each other, so trust in them is low.",
    "identity_ambiguous": "At the moment of contact the software may have mixed up which vehicle is which.",
    "blur_below_threshold": "The video is blurry.",
    "low_confidence_verdict": "The contact was found with low confidence: it is a possible collision, not a confirmed one.",
    "no_valid_pre_post_speed_range": "No vehicle has a usable speed range both before and after the impact.",
}

SUB_REASONS = {
    "input quality gate rejected the clip": "The video quality is too low to measure.",
    "pipeline error": "The software stopped with an error on this video.",
    "no two-vehicle collision found": "No contact between two vehicles was found.",
    "unsupported vehicle type": "The vehicles involved are not supported (only cars, trucks and buses are supported).",
    "camera moving or scene cut": "The camera moves or the video has a scene cut.",
}

STATUS = {
    "collision detected": "Collision found",
    "possible collision": "Possible collision",
    "possible collision (low confidence)": "Possible collision (low confidence)",
    "no collision": "No collision found",
    "insufficient input quality": "Video quality too low",
}

FLAG_HINTS = [   # substring of a technical flag -> plain sentence (first match); unknown flags go to the appendix only
    ("resolution", "The video resolution is low."),
    ("frame interval", "Some frames are spaced far apart in time."),
    ("scale disagreement", REASONS["scale_disagreement"]),
    ("identity ambiguous", REASONS["identity_ambiguous"]),
    ("motion test says no collision", "The movement before and after the contact does not clearly show an impact."),
    ("widened", "Speed ranges were made wider because of the quality warnings."),
    ("estimated mode", "Speeds are estimated from the vehicle paths, not from a full physics solution."),
    ("blur", REASONS["blur_below_threshold"]),
]

QUANTITY = {"pre": "before impact", "post": "after impact", "delta_v": "change in speed", "closing": "closing speed",
            "physics_pre": "before impact (physics model)", "physics_closing": "closing speed (physics model)"}

KIND = {"measured": "measured from the video", "estimated": "ESTIMATED", "physics inverse (model)": "physics model"}


def tier(t: int) -> dict[str, Any]:
    return {"tier": t, **TIERS[t]}


def reasons(tri: dict[str, Any]) -> list[str]:
    codes = list(tri.get("tier3_reasons") or []) + list(tri.get("tier2_reasons") or [])
    out = [REASONS.get(c, c.replace("_", " ")) for c in codes]
    sub = tri.get("sub_reason")
    if sub and SUB_REASONS.get(sub) and SUB_REASONS[sub] not in out:
        out.insert(0, SUB_REASONS[sub])
    return out


def flag_sentences(flags: list[str]) -> list[str]:
    out: list[str] = []
    for f in flags:
        low = f.lower()
        for sub, txt in FLAG_HINTS:
            if sub in low and txt not in out:
                out.append(txt)
                break
    return out


def status(s: str | None) -> str:
    return STATUS.get(s or "", (s or "unknown").capitalize())


def kmh(mps: float) -> float:
    return mps * 3.6


def speed_range(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "not available"
    return f"{kmh(lo):.0f} to {kmh(hi):.0f} km/h"
