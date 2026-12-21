"""Inverse problem: pre-impact velocities from post-impact velocities.

Along n: v1n - v2n = (v2n' - v1n') / e and momentum P = m1 v1n' + m2 v2n' = m1 v1n + m2 v2n fix v1n, v2n.
Tangential components are unchanged. If e is near 0 the approach speed is NOT identifiable from
post-impact data: the caller gets "not identifiable" instead of a number.
"""
from __future__ import annotations

from typing import Any

import numpy as np

NOT_IDENTIFIABLE = "not identifiable"


def inverse_impact(v1p: np.ndarray, v2p: np.ndarray, m1: np.ndarray, m2: np.ndarray, e: np.ndarray,
                   n: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised over samples. v1p, v2p, n: (N, 2); m1, m2, e: (N,). Returns (v1, v2, separating) where
    `separating` marks samples whose post normal speeds separate (v2n' - v1n' > 0); others are unphysical
    for a contact along n and must be discarded by the caller."""
    v1p, v2p, n = np.atleast_2d(v1p), np.atleast_2d(v2p), np.atleast_2d(n)
    n = n / np.linalg.norm(n, axis=1, keepdims=True)
    a1, a2 = np.sum(v1p * n, axis=1), np.sum(v2p * n, axis=1)
    sep = a2 - a1
    with np.errstate(divide="ignore", invalid="ignore"):
        closing = sep / e
    P = m1 * a1 + m2 * a2
    v1n = (P + m2 * closing) / (m1 + m2)
    v2n = (P - m1 * closing) / (m1 + m2)
    v1 = v1p + (v1n - a1)[:, None] * n
    v2 = v2p + (v2n - a2)[:, None] * n
    return v1, v2, sep > 0


def identifiable(e_range: tuple[float, float], cfg: dict[str, Any]) -> bool:
    """Approach speed is identifiable only if the e range stays away from 0."""
    return float(e_range[0]) >= float(cfg["e_identifiable_min"])
