import cv2
import numpy as np

from inertis.detect.annotate import (
    draw_frame, read_tracks_json, write_annotated, write_tracks_json,
)
from inertis.detect.yolo_track import Detection


def det(frame, tid=1, box=(20, 30, 80, 90)):
    return Detection(frame=frame, t=frame / 20.0, track_id=tid, cls_id=2,
                     cls_name="car", conf=0.9, box_xyxy=list(box))


def test_draw_frame_changes_pixels_and_keeps_input(cfg):
    blank = np.zeros((120, 160, 3), np.uint8)
    out = draw_frame(blank, [det(0)], {1: [(10, 10), (30, 40)]}, cfg)
    assert blank.sum() == 0                      # input untouched
    assert out[30, 20:80].sum() > 0              # top box edge drawn
    assert out[10:40, 10:30].sum() > 0           # trail drawn


def test_tracks_json_round_trip(tmp_path):
    recs = [det(0), det(2, tid=3)]
    write_tracks_json(recs, tmp_path / "tracks.json", "clipX")
    cid, back = read_tracks_json(tmp_path / "tracks.json")
    assert cid == "clipX" and back == recs


def test_write_annotated_h264_real_timestamps(synth_clip, cfg, tmp_path):
    import av
    from inertis.io.video import read_timestamps
    stride = cfg["detector"]["vid_stride"]
    frames = list(range(0, 40, stride))
    recs = [det(f) for f in frames]
    info = write_annotated(synth_clip, recs, tmp_path / "a.mp4", cfg, fps_nominal=20.0)
    assert info["frames_written"] == len(frames)
    ts, _ = read_timestamps(synth_clip)
    c = av.open(str(tmp_path / "a.mp4"))
    s = c.streams.video[0]
    assert s.codec_context.name == "h264"
    pts = [float(f.pts * s.time_base) for f in c.decode(video=0)]
    c.close()
    assert len(pts) == len(frames)
    # pts must equal the real source timestamps (relative to the first), within 1 ms
    want = [ts[f] - ts[frames[0]] for f in frames]
    assert max(abs(a - b) for a, b in zip(pts, want)) < 1.5e-3
