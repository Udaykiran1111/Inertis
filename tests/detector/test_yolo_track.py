import json

import numpy as np
import pytest

from conftest import SQ, decode_frame_index
from inertis.detect import yolo_track as yt
from inertis.detect.yolo_track import (
    config_hash, load_or_run_cached, results_to_records, run_tracking, summarise,
)
from inertis.io.video import iter_frames

NAMES = {2: "car", 0: "person"}


class FakeBoxes:
    def __init__(self, ids, cls, conf, xyxy):
        self.id = None if ids is None else np.array(ids, float)
        self.cls = np.array(cls, float)
        self.conf = np.array(conf, float)
        self.xyxy = np.array(xyxy, float).reshape(-1, 4)

    def __len__(self):
        return len(self.cls)


class FakeResults:
    def __init__(self, ids, cls, conf, xyxy):
        self.boxes = FakeBoxes(ids, cls, conf, xyxy)


def test_results_to_records_maps_class():
    r = FakeResults([5, 6], [2, 0], [0.9, 0.5], [[0, 0, 10, 10], [5, 5, 9, 9]])
    recs = results_to_records(r, frame=4, t=0.2, class_names=NAMES)
    assert [(x.track_id, x.cls_name, x.frame, x.t) for x in recs] == [
        (5, "car", 4, 0.2), (6, "person", 4, 0.2)]


def test_untracked_boxes_dropped():
    r = FakeResults(None, [2], [0.9], [[0, 0, 1, 1]])
    assert results_to_records(r, 0, 0.0, NAMES) == []


def test_unknown_class_becomes_other():
    r = FakeResults([1], [99], [0.5], [[0, 0, 1, 1]])
    assert results_to_records(r, 0, 0.0, NAMES)[0].cls_name == "other"


def test_cache_key_changes_with_config(cfg):
    c2 = json.loads(json.dumps(cfg))
    c2["detector"]["imgsz"] = 320
    assert config_hash(cfg) != config_hash(c2)
    c3 = json.loads(json.dumps(cfg))
    c3["detector"]["classes"] = [2]
    assert config_hash(cfg) != config_hash(c3)


def test_summarise_counts():
    r = FakeResults([1], [2], [0.8], [[0, 0, 1, 1]])
    recs = results_to_records(r, 0, 0.0, NAMES) + results_to_records(r, 2, 0.1, NAMES)
    s = summarise(recs)
    assert s["per_class"]["car"] == {
        "n_tracks": 1, "n_detections": 2, "mean_conf": pytest.approx(0.8)}


class SquareModel:
    """Stand-in for YOLO: mimics model.track(stream=True, vid_stride=s) and 'detects' the square."""

    def track(self, source, stream, vid_stride, **kw):
        assert stream is True
        for _idx, _t, frame in iter_frames(source, vid_stride):
            xs = np.flatnonzero((frame[..., 0] > 128).sum(axis=0) > SQ // 2)
            x1 = float(xs.min())
            yield FakeResults([1], [2], [0.9], [[x1, 100, x1 + SQ, 100 + SQ]])


def test_record_t_matches_real_timestamp_of_source_frame(synth_clip, cfg, monkeypatch):
    # Non-uniform timestamps so that t != frame/fps: the record must carry the real one.
    fake_ts = np.arange(40) / 20.0 + 0.001 * np.arange(40) ** 1.5
    monkeypatch.setattr(yt, "read_timestamps", lambda p: (fake_ts, "test"))
    recs, stats = run_tracking(synth_clip, cfg, model=SquareModel())
    stride = cfg["detector"]["vid_stride"]
    assert [r.frame for r in recs] == list(range(0, 40, stride))
    for r in recs:
        assert r.t == fake_ts[r.frame]
        assert int(round((r.box_xyxy[0] - 10) / 4)) == r.frame  # box came from that frame
    assert stats["frames_processed"] == len(range(0, 40, stride))


def test_cache_hit_on_second_run(synth_clip, cfg, tmp_path, monkeypatch):
    c = json.loads(json.dumps(cfg))
    monkeypatch.setattr(yt, "ROOT", tmp_path)
    r1, s1 = load_or_run_cached(synth_clip, c, model=SquareModel())
    r2, s2 = load_or_run_cached(synth_clip, c, model=None)  # would crash if it re-ran
    assert not s1["from_cache"] and s2["from_cache"]
    assert r1 == r2


@pytest.mark.slow
def test_real_ultralytics_frame_mapping(synth_clip, cfg):
    """k-th streamed result must be source frame k*vid_stride (checked from the image itself)."""
    stride = cfg["detector"]["vid_stride"]
    n = 0
    for frame_idx, res in yt.stream_tracking(synth_clip, cfg, np.zeros(40)):
        assert decode_frame_index(res.orig_img) == frame_idx
        assert frame_idx == n * stride
        n += 1
    assert n == len(range(0, 40, stride))
