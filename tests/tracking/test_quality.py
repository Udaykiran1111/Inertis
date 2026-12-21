import cv2
import numpy as np

from inertis.io.quality import INSUFFICIENT, frame_difference_stats, quality_gate, region_blur
from inertis.io.video import read_timestamps


def probe(w=1280, h=720, blur=300.0):
    return {"width": w, "height": h, "blur": {"median": blur}}


DUP0 = {"duplicate_share": 0.0, "n_duplicate": 0}


def test_gate_passes_vfr_with_small_gaps(cfg):
    ts = np.cumsum([0] + [1 / 24, 1 / 12] * 50)       # irregular but no long gap
    g = quality_gate(probe(), ts, DUP0, 0.6, cfg)
    assert g["passed"] and g["result"] == "passed"
    assert "crash-region blur not measured (no region given)" in g["notes"]


def test_gate_fails_on_largest_gap(cfg):
    ts = np.array([0.0, 0.04, 0.08, 0.6, 0.64])
    g = quality_gate(probe(), ts, DUP0, 0.6, cfg)
    assert not g["passed"] and g["result"] == INSUFFICIENT
    assert any("largest frame interval" in r for r in g["reasons"])


def test_gate_fails_on_duplicates_blur_conf_resolution(cfg):
    ts = np.arange(20) / 15
    g = quality_gate(probe(320, 240, 19.0), ts, {"duplicate_share": 0.2, "n_duplicate": 4}, 0.2, cfg,
                     crash_region_blur={"median": 10.0})
    joined = " | ".join(g["reasons"])
    for key in ("resolution", "duplicated", "conf", "whole-frame blur", "crash-region blur"):
        assert key in joined


def test_duplicate_detection_on_clip(tmp_path, cfg):
    p = tmp_path / "dup.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 120))
    for i in range(20):
        img = np.zeros((120, 160, 3), np.uint8)
        x = 10 + 4 * (i // 2)                         # every frame is shown twice
        img[40:60, x:x + 20] = 255
        w.write(img)
    w.release()
    ts, _ = read_timestamps(p)
    q = cfg["quality_gate"]
    d = frame_difference_stats(p, ts, float(q["duplicate_diff_percentile"]), float(q["duplicate_max_abs_diff"]))
    assert d["n_pairs"] == 19 and d["n_duplicate"] == 10


def test_region_blur_measures_crop(synth_clip):
    ts, _ = read_timestamps(synth_clip)
    r = region_blur(synth_clip, [0, 0, 320, 240], ts, (0.0, 0.5))
    assert r["n_frames"] > 0 and r["median"] > 0


def test_small_moving_object_on_static_background_is_not_duplicate(tmp_path, cfg):
    """Regression: a whole-frame mean diff called 75% of one clip's frames duplicates."""
    p = tmp_path / "static.mp4"
    rng = np.random.default_rng(0)
    bg = rng.integers(60, 200, (360, 640, 3), dtype=np.uint8)
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for i in range(15):
        img = bg.copy()
        img[100:115, 20 + 3 * i:35 + 3 * i] = 255      # 15x15 object, ~0.1% of the frame
        w.write(img)
    w.release()
    ts, _ = read_timestamps(p)
    q = cfg["quality_gate"]
    d = frame_difference_stats(p, ts, float(q["duplicate_diff_percentile"]), float(q["duplicate_max_abs_diff"]))
    assert d["n_duplicate"] == 0
