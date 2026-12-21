import cv2
import numpy as np

from conftest import H, W, decode_frame_index
from inertis.io.video import (
    blur_score, iter_frames, probe_clip, read_timestamps, timestamp_stats,
)


def test_probe_matches_known_clip(synth_clip, cfg):
    info = probe_clip(synth_clip, cfg)
    assert (info.width, info.height) == (W, H)
    assert abs(info.fps_nominal - 20.0) < 1e-6
    assert info.frame_count_decoded == 40
    assert info.timestamp_stats["n_nonmonotonic"] == 0
    assert info.timestamp_source in ("pyav", "opencv")
    assert abs(info.duration_s - 39 / 20.0) < 0.1


def test_timestamps_monotonic_and_count(synth_clip):
    ts, _ = read_timestamps(synth_clip)
    assert len(ts) == 40
    assert np.all(np.diff(ts) > 0)


def test_opencv_fallback_works(synth_clip):
    ts, src = read_timestamps(synth_clip, prefer_av=False)
    assert src == "opencv" and len(ts) == 40


def test_iter_frames_stride_and_timestamps(synth_clip):
    ts, _ = read_timestamps(synth_clip)
    got = list(iter_frames(synth_clip, stride=3, timestamps=ts))
    assert [g[0] for g in got] == list(range(0, 40, 3))
    for idx, t, frame in got:
        assert t == ts[idx]
        assert decode_frame_index(frame) == idx  # frame content matches index


def test_blur_sharp_beats_blurred():
    rng = np.random.default_rng(0)
    sharp = (rng.random((120, 160)) > 0.5).astype(np.uint8) * 255
    blurred = cv2.GaussianBlur(sharp, (15, 15), 5)
    assert blur_score(sharp) > 10 * blur_score(blurred)


def test_timestamp_stats_flags_irregular():
    ts = np.arange(30) / 20.0
    ok = timestamp_stats(ts, 20.0)
    assert ok["jitter_ratio"] < 1e-9 and ok["n_irregular_gt_25pct"] == 0
    assert ok["all_dt_equal_nominal"]
    bad = ts.copy()
    bad[15:] += 0.2  # one 0.25 s gap
    st = timestamp_stats(bad, 20.0)
    assert st["jitter_ratio"] > 1.0 and st["n_irregular_gt_25pct"] == 1
    assert st["first_irregular"][0]["index"] == 14
    dup = ts.copy()
    dup[10] = dup[9]
    assert timestamp_stats(dup, 20.0)["n_duplicate"] == 1
