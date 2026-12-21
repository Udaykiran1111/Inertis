"""Labelled-evaluation helpers (format-free parts only; no data needed)."""
from __future__ import annotations

import pytest

from inertis_research.evaluation.scoring import (impact_time_error, match_tracks_to_gt,
                                        pair_correct, split_by_video, verdict_outcome)


def test_split_by_video_is_seeded_disjoint_and_order_free():
    ids = [f"v{i:03d}" for i in range(60)]
    a = split_by_video(ids, 42, 0.5)
    b = split_by_video(list(reversed(ids)), 42, 0.5)
    assert a == b and len(a[0]) == 30 and not set(a[0]) & set(a[1])
    assert split_by_video(ids, 7, 0.5) != a


def test_match_and_pair_correct():
    gt = [(f, 10, [0, 0, 10, 10]) for f in range(5)] + [(f, 20, [50, 0, 60, 10]) for f in range(5)]
    pred = [(f, 3, [1, 0, 11, 10]) for f in range(5)] + [(f, 4, [49, 1, 59, 11]) for f in range(5)]
    m = match_tracks_to_gt(pred, gt, 0.5)
    assert m == {3: 10, 4: 20}
    assert pair_correct([4, 3], [10, 20], m) and not pair_correct([3, 99], [10, 20], m)
    assert pair_correct([20, 10], [10, 20]) and not pair_correct(None, [10, 20])


def test_impact_time_error_and_verdicts():
    assert impact_time_error([1.0, 2.0], 1.5)["dist_to_range_s"] == 0.0
    assert impact_time_error([1.0, 2.0], 2.5)["dist_to_range_s"] == pytest.approx(0.5)
    assert verdict_outcome("collision detected", True) == "TP"
    assert verdict_outcome("no collision among evaluable pairs", False) == "TN"
    assert verdict_outcome("collision detected", False) == "FP"
    assert verdict_outcome("insufficient input quality", True) == "not evaluable"



