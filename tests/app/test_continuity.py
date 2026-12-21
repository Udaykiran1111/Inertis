"""B2 continuity timeline on synthetic track records only."""
import pytest

from app.continuity import build_timeline
from app.triage import load_app_config


@pytest.fixture(scope="module")
def cfg():
    return load_app_config()


def _rec(frame, t, tid, x, y=100.0, w=40.0, h=20.0):
    return {"frame": frame, "t": t, "track_id": tid, "box_xyxy": [x, y, x + w, y + h]}


def _approach(fps=10, t_end=6.0, stop_at=None):
    """Car 1 drives right from x=0, car 2 drives left from x=600; they meet near t=3 s."""
    out = []
    for f in range(int(t_end * fps)):
        t = f / fps
        x1 = min(100 * t, 280.0)
        x2 = max(600 - 100 * t, 310.0)
        out += [_rec(f, t, 1, x1), _rec(f, t, 2, x2)]
    return out


def test_bins_and_window(cfg):
    tl = build_timeline(_approach(), [1, 2], 3.0, cfg, [640, 360])
    assert tl["available"] and len(tl["bins"]) == 6
    assert tl["bins"][0]["rel_t0_s"] == -1.5 and tl["bins"][-1]["rel_t0_s"] == 1.0
    labels = [b["label"] for b in tl["bins"]]
    assert labels[0] == "CLOSING"
    assert "CONTACT / MERGED" in labels


def test_stopped_after_contact(cfg):
    tl = build_timeline(_approach(t_end=8.0), [1, 2], 3.0, cfg, [640, 360])
    assert tl["bins"][-1]["label"] in ("STOPPED", "CONTACT / MERGED")


def test_occluded_and_track_end(cfg):
    recs = [r for r in _approach() if not (r["track_id"] == 2 and r["t"] >= 3.0)]
    tl = build_timeline(recs, [1, 2], 3.0, cfg, [640, 360])
    last = tl["bins"][-1]
    assert last["label"] == "OCCLUDED" and last["B"]["state"] == "track ended"


def test_id_switch(cfg):
    recs = [r for r in _approach() if not (r["track_id"] == 2 and r["t"] >= 3.0)]
    recs += [_rec(f, f / 10, 9, 312.0) for f in range(30, 60)]
    tl = build_timeline(recs, [1, 2], 3.0, cfg, [640, 360])
    sw = [b for b in tl["bins"] if b["label"] == "ID SWITCH"]
    assert sw and sw[0]["id_switch"] == {"from": 2, "to": 9}


def test_frame_gap(cfg):
    recs = [r for r in _approach() if not (2.0 <= r["t"] < 2.9)]
    tl = build_timeline(recs, [1, 2], 3.0, cfg, [640, 360])
    assert any(b["label"] == "FRAME GAP" for b in tl["bins"])


def test_no_pair(cfg):
    tl = build_timeline(_approach(), None, None, cfg)
    assert not tl["available"] and tl["bins"] == []
