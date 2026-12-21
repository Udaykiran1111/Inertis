"""Rigid-body impact model: 2D point masses, frictionless contact along the
line-of-impact normal n, tangential components unchanged, restitution e.

    v1n' = ( m1*v1n + m2*v2n - m2*e*(v1n - v2n) ) / (m1 + m2)
    v2n' = ( m1*v1n + m2*v2n + m1*e*(v1n - v2n) ) / (m1 + m2)

Post-impact speed from slide distance d: v = sqrt(2 mu g d).
Rigid-body path only: decision 9 defers two-wheelers; no separation-slide path.
"""
from __future__ import annotations

import numpy as np


def unit(angle_rad: float | np.ndarray) -> np.ndarray:
    a = np.asarray(angle_rad, float)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def impact(v1: np.ndarray, v2: np.ndarray, m1: float, m2: float, e: float, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward impact. v1, v2: pre-impact velocity vectors; n: unit normal. Returns (v1', v2')."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    v1, v2 = np.asarray(v1, float), np.asarray(v2, float)
    v1n, v2n = float(v1 @ n), float(v2 @ n)
    m = m1 + m2
    v1n_p = (m1 * v1n + m2 * v2n - m2 * e * (v1n - v2n)) / m
    v2n_p = (m1 * v1n + m2 * v2n + m1 * e * (v1n - v2n)) / m
    return v1 + (v1n_p - v1n) * n, v2 + (v2n_p - v2n) * n


def slide_speed(d_m: float | np.ndarray, mu: float | np.ndarray, g: float) -> np.ndarray:
    """Speed at the start of a straight friction slide of length d to rest."""
    return np.sqrt(2.0 * np.asarray(mu, float) * g * np.maximum(np.asarray(d_m, float), 0.0))
