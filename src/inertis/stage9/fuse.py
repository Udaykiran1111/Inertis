"""Interval fusion: measured interval intersected with the physics interval.
Empty intersection -> flag "inconsistent: low trust" and WIDEN to the hull (never hide it)."""
from __future__ import annotations

from typing import Sequence

INCONSISTENT = "inconsistent: low trust"
Interval = Sequence[float] | None


def intersect(a: Interval, b: Interval) -> list[float] | None:
    if a is None or b is None:
        return None
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return [float(lo), float(hi)] if lo <= hi else None


def hull(*xs: Interval) -> list[float] | None:
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return [float(min(x[0] for x in xs)), float(max(x[1] for x in xs))]


def fuse(measured: Interval, physics: Interval) -> tuple[list[float] | None, str, list[str]]:
    """Returns (range, source, flags). Source: fused / measured only / physics only / none."""
    if measured is None and physics is None:
        return None, "none", []
    if physics is None:
        return list(map(float, measured)), "measured only", []   # type: ignore[arg-type]
    if measured is None:
        return list(map(float, physics)), "physics only", []
    x = intersect(measured, physics)
    if x is None:
        return hull(measured, physics), "hull (empty intersection)", [INCONSISTENT]
    return x, "fused", []
