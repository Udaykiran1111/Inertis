import json
import pathlib

from jsonschema import Draft202012Validator

from inertis.detect.tracks import build_tracks_doc, records_from_doc, summarise_tracks
from inertis.detect.yolo_track import Detection

ROOT = pathlib.Path(__file__).resolve().parents[2]


def rec(frame, tid, t, cls="car", h=30.0):
    return Detection(frame=frame, t=t, track_id=tid, cls_id=2, cls_name=cls, conf=0.8,
                     box_xyxy=[0.0, 0.0, 40.0, h])


def test_fragment_rules():
    recs = [rec(i, 1, i * 0.1) for i in range(4)]            # 4 det -> too few
    recs += [rec(i, 2, i * 0.1) for i in range(6)]           # 6 det over 0.5 s -> ok
    recs += [rec(i, 3, i * 0.04) for i in range(6)]          # 6 det over 0.2 s -> too short
    tracks, frags = summarise_tracks(recs, min_detections=5, min_span_s=0.3)
    reasons = {f["track_id"]: f["reasons"] for f in frags}
    assert reasons[1] == ["too_few_detections"]
    assert 2 not in reasons
    assert reasons[3] == ["too_short_span"]
    assert {t["track_id"]: t["is_fragment"] for t in tracks} == {1: True, 2: False, 3: True}


def test_class_shares_and_majority():
    recs = [rec(i, 1, i * 0.1, "car") for i in range(8)] + [rec(8 + i, 1, 0.8 + i * 0.1, "truck") for i in range(2)]
    tracks, _ = summarise_tracks(recs, 5, 0.3)
    t = tracks[0]
    assert t["majority_class"] == "car" and abs(t["majority_share"] - 0.8) < 1e-9
    assert t["class_shares"] == {"car": 0.8, "truck": 0.2}


def test_doc_validates_and_round_trips(cfg):
    recs = [rec(i, 1, i * 0.1) for i in range(6)] + [rec(0, 2, 0.0)]
    doc = build_tracks_doc(recs, "clipX", cfg, {"timestamp_source": "test", "frames_processed": 6})
    schema = json.loads((ROOT / "schemas" / "tracks.json").read_text(encoding="utf-8"))
    Draft202012Validator(schema).validate(json.loads(json.dumps(doc)))
    assert records_from_doc(doc) == recs
    assert [f["track_id"] for f in doc["fragments"]] == [2]
