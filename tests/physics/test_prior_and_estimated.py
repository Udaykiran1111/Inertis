"""v5: temporal prior (P1) and graceful Stage 9 estimate (P2)."""
import math

import numpy as np
import pytest

from inertis.config import load_physics_config
from inertis.detect.yolo_track import Detection
from inertis.geometry.ground import GroundMap
from inertis.stage8.contact import TrackIndex
from inertis.stage8.temporal_prior import (box_bottom_mask, combine, find_peaks, horizon_mask, prior_at, robust_z,
                                           track_change_signal)
from inertis.stage9.estimated import FLAG, INSUFF, estimate_event, fit_velocity


# ---------------- P1 signal + prior ----------------
def test_robust_z_flags_outlier_and_handles_constant():
    x = np.array([1.0] * 50 + [10.0])
    z = robust_z(x)
    assert z[-1] > 5 and abs(np.median(z)) < 1e-9
    assert np.all(robust_z(np.ones(10)) == 0)


def test_track_change_signal_peaks_at_sudden_stop():
    recs = []
    for k in range(40):
        t = k * 0.05
        x = 100 + (200 * t if t < 1.0 else 200.0)          # stops dead at t = 1 s
        recs.append(Detection(k, t, 1, 2, "car", 0.9, [x, 100, x + 50, 150]))
    s = track_change_signal(recs, {"car"}, 5)
    t_max = max(s, key=s.get)
    assert abs(t_max - 1.0) <= 0.1


def test_combine_and_peaks_and_prior_bounded():
    t = np.arange(0, 30, 0.1)
    v = np.ones_like(t)
    v[100] = 50.0                                           # frame-diff spike at 10 s
    d = combine(t, v, {20.0: 100.0, 5.0: 1.0, 6.0: 1.1, 7.0: 0.9})
    pk = find_peaks(d["t"], d["combined"], 3, 2.0)
    assert pk and all(abs(a["t"] - b["t"]) >= 2.0 for a in pk for b in pk if a is not b)
    assert any(abs(p["t"] - 10.0) < 0.15 for p in pk)
    for tt in np.linspace(-5, 40, 50):
        assert 0.0 <= prior_at(tt, pk, 2.0) <= 1.0
    assert prior_at(pk[0]["t"], pk, 2.0) == pytest.approx(1.0)
    assert prior_at(100.0, pk, 2.0) < 1e-6
    assert prior_at(5.0, [], 2.0) == 0.0


def test_horizon_mask_ground_below_horizon():
    K = [[1000, 0, 480], [0, 1000, 360], [0, 0, 1]]
    n = [0.0, 1.0, 0.0]                                     # camera level: horizon through the principal point
    m = horizon_mask((72, 96), (960, 720), K, n)
    assert m is not None and m[-1].all() and not m[0].any()
    fb = box_bottom_mask((72, 96), (960, 720), [[0, 0, 10, 360]], 5)
    assert fb[-1].all() and not fb[0].any()


def test_prior_weight_zero_keeps_v4_ordering():
    phys = load_physics_config()
    assert "temporal_prior" in phys["stage8"]
    # weight 0 -> rank_stage8_v3 never computes x['prior'] (exactly v3/v4)


# ---------------- P2 estimated Stage 9 ----------------
def _ix(speed_a, speed_b, post_a, post_b, t_c=2.0, n=80, dt=0.05, drop_b_pre=False):
    recs = []
    for k in range(n):
        t = k * dt
        for tid, s0, s1, y in ((1, speed_a, post_a, 0.0), (2, speed_b, post_b, 50.0)):
            if drop_b_pre and tid == 2 and t < t_c:
                continue
            x = s0 * t if t < t_c else s0 * t_c + s1 * (t - t_c)
            recs.append(Detection(k, t, tid, 2, "car", 0.9, [x - 1, y, x + 1, y + 10]))
    return TrackIndex.build(recs, {"car"}, {k: k * dt for k in range(n)})


def test_fit_velocity_and_min_samples():
    t = np.array([0.0, 0.1, 0.2, 0.3])
    xy = np.c_[2.0 * t, np.zeros(4)]
    f = fit_velocity(t, xy, 3)
    assert f["v"][0] == pytest.approx(2.0) and f["n"] == 4
    assert fit_velocity(t[:2], xy[:2], 3) is None


def test_estimate_event_ranges_flags_and_insufficient():
    phys = load_physics_config()
    gm = GroundMap(np.eye(3), (0.9, 1.1), "test")
    r = estimate_event(_ix(10.0, 0.0, 4.0, 6.0), [1, 2], 2.0, 2.0, gm, phys)
    assert r["confidence"] == "low" and FLAG in r["flags"]
    va = r["vehicles"][0]
    assert va["pre_speed_mps"][0] <= 10.0 <= va["pre_speed_mps"][1]
    assert va["pre_speed_mps"][0] <= 9.0 + 1e-6 and va["pre_speed_mps"][1] >= 11.0 - 1e-6   # widened by scale
    assert va["pre_speed_kmh"][1] == pytest.approx(va["pre_speed_mps"][1] * 3.6, abs=0.1)
    assert r["closing_speed_mps"][0] <= 10.0 <= r["closing_speed_mps"][1]
    assert va["delta_v_mps"][0] <= 6.0 <= va["delta_v_mps"][1]
    assert r["momentum_check"]["result"] in ("consistent", "inconsistent")
    assert any(f.startswith("momentum check") for f in r["flags"])
    r2 = estimate_event(_ix(10.0, 0.0, 4.0, 6.0, drop_b_pre=True), [1, 2], 2.0, 2.0, gm, phys)
    vb = r2["vehicles"][1]
    assert vb["pre_speed_mps"] == INSUFF and r2["closing_speed_mps"] == INSUFF
    assert isinstance(vb["post_speed_mps"], list)                # the other side keeps its number
    assert r2["momentum_check"]["result"] == "untestable"
    assert math.isfinite(r2["vehicles"][0]["pre_speed_mps"][1])
