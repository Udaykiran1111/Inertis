"""Pixel -> road-plane mapping (metres) with a relative scale uncertainty.

A homography H maps image pixels to 2D road-plane coordinates in metres. `scale_range` is the relative
range of the metric scale (e.g. [0.9, 1.15]): every length or speed derived through the map carries that
factor range. Produced by Stage 1d-auto (geometry/auto_calib.py) or a manual override (config/clips/<clip>.yaml).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class GroundMap:
    H: np.ndarray                                   # 3x3, pixels -> metres
    scale_range: tuple[float, float] = (1.0, 1.0)   # relative factor range on all metric lengths
    source: str = "unknown"
    flags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def linear(cls, m_per_px: float) -> "GroundMap":
        return cls(np.diag([m_per_px, m_per_px, 1.0]), (1.0, 1.0), "linear scale")

    def project(self, pts_px: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_px, dtype=float).reshape(-1, 2)
        hom = np.c_[pts, np.ones(len(pts))] @ self.H.T
        return hom[:, :2] / hom[:, 2:3]

    def jacobian(self, pt_px: np.ndarray) -> np.ndarray:
        """d(metres)/d(pixels) at one pixel (2x2)."""
        x, y = float(pt_px[0]), float(pt_px[1])
        H = self.H
        w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
        u = H[0, 0] * x + H[0, 1] * y + H[0, 2]
        v = H[1, 0] * x + H[1, 1] * y + H[1, 2]
        return np.array([[(H[0, 0] * w - u * H[2, 0]) / w ** 2, (H[0, 1] * w - u * H[2, 1]) / w ** 2],
                         [(H[1, 0] * w - v * H[2, 0]) / w ** 2, (H[1, 1] * w - v * H[2, 1]) / w ** 2]])

    def local_scale(self, pts_px: np.ndarray) -> np.ndarray:
        """Largest singular value of the Jacobian at each point (metres per pixel, conservative)."""
        pts = np.asarray(pts_px, dtype=float).reshape(-1, 2)
        return np.array([float(np.linalg.svd(self.jacobian(p), compute_uv=False)[0]) for p in pts])
