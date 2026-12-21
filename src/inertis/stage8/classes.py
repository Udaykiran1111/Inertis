"""Class shares, stability, small-box flag and mass range (decision 8.2, round-8 decision 3, decision 9).

Computed on a given set of detections (Stage 8 passes all clean frames of the track outside the contact
window). Class never fails a candidate and collision detection does not use it.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from inertis.detect.yolo_track import Detection


def class_shares(dets: Sequence[Detection]) -> dict[str, float]:
    """Confidence-weighted share of each class, sorted by share (largest first)."""
    acc: dict[str, float] = {}
    for d in dets:
        acc[d.cls_name] = acc.get(d.cls_name, 0.0) + float(d.conf)
    tot = sum(acc.values())
    if tot <= 0:
        return {}
    return dict(sorted(((k, v / tot) for k, v in acc.items()), key=lambda kv: -kv[1]))


def assess_class(
    dets: Sequence[Detection], ccfg: dict[str, Any], mass_ranges: dict[str, Sequence[float]]
) -> dict[str, Any]:
    """Class verdict for one body.

    stable: dominant share >= share_stable. Unstable -> FLAG "class uncertain" + mass hull (not a fail).
    small box: median box height < h_min_px -> FLAG only, and the mass range becomes the hull
    of classes with share >= share_keep.
    unsupported: dominant class in ccfg['unsupported'].
    """
    sh = class_shares(dets)
    flags: list[str] = []
    if not sh:
        return {"class_share": {}, "dominant": None, "dominant_share": 0.0, "stable": False,
                "median_box_h_px": None, "mass_range_kg": None, "unsupported": False,
                "flags": ["no clean frames"]}
    dom, dom_share = next(iter(sh.items()))
    h = float(np.median([d.box_xyxy[3] - d.box_xyxy[1] for d in dets]))
    stable = dom_share >= float(ccfg["share_stable"])
    small = h < float(ccfg["h_min_px"])
    if small:
        flags.append("small box")
    if not stable:
        flags.append("class uncertain")
    if stable and not small:
        keep = [dom]
    else:
        keep = [k for k, v in sh.items() if v >= float(ccfg["share_keep"])] or [dom]
    known = [k for k in keep if k in mass_ranges]
    mass = None
    if known:
        mass = [float(min(mass_ranges[k][0] for k in known)), float(max(mass_ranges[k][1] for k in known))]
    return {"class_share": {k: round(v, 4) for k, v in sh.items()}, "dominant": dom,
            "dominant_share": round(dom_share, 4), "stable": bool(stable),
            "median_box_h_px": round(h, 2), "mass_range_kg": mass,
            "unsupported": dom in set(ccfg["unsupported"]), "flags": flags}
