"""v6: merge/vanish contact (A2), time hint (A3, evaluation only), rescue stitching (A1)."""
import copy

from inertis.config import load_physics_config
from inertis.detect.rescue import merge_windows, stitch, window_centres
from inertis.detect.yolo_track import Detection
from inertis.stage8.contact import TrackIndex
from inertis.stage8.merge_vanish import merge_vanish_events
from inertis.stage8.v3 import _hint_window, _merge_fallback, _overlaps

WH = (1000.0, 600.0)


def _cfg():
    return load_physics_config()["stage8"]["merge_vanish"]


def _scene(kind: str, n: int = 60, dt: float = 0.05, t_c: float = 2.0):
    """Two cars approach head-on along y=300; at t_c they merge (one box over both) or both vanish."""
    recs = []
    for k in range(n):
        t = k * dt
        xa, xb = 300 + 80 * min(t, t_c), 700 - 80 * min(t, t_c)
        if t <= t_c:
            recs.append(Detection(k, t, 1, 2, "car", 0.9, [xa - 40, 280, xa + 40, 320]))
            recs.append(Detection(k, t, 2, 2, "car", 0.9, [xb - 40, 280, xb + 40, 320]))
        elif kind == "merge":
            recs.append(Detection(k, t, 3, 2, "car", 0.6, [xa - 40, 278, xb + 40, 322]))
        elif kind == "apart":                               # both keep going (no contact)
            pass
        recs.append(Detection(k, t, 9, 2, "car", 0.9, [100, 500, 160, 540]))   # bystander
    return TrackIndex.build(recs, {"car"}, {k: k * dt for k in range(n)})


def test_merge_detected_with_time_and_point():
    ev = merge_vanish_events(_scene("merge"), WH, _cfg())
    assert ev and ev[0]["kind"] == "merge" and sorted(ev[0]["pair"]) == [1, 2]
    assert abs(ev[0]["t"] - 2.0) <= 0.06
    assert abs(ev[0]["point_px"][0] - 500) < 5


def test_vanish_detected_and_border_exit_ignored():
    ev = merge_vanish_events(_scene("vanish"), WH, _cfg())
    assert ev and ev[0]["kind"] == "vanish"
    cfg = copy.deepcopy(_cfg())
    cfg["border_frac"] = 0.5                                # every end now counts as a border exit
    assert merge_vanish_events(_scene("vanish"), WH, cfg) == []


def test_no_event_when_not_approaching():
    recs = []
    for k in range(60):
        t = k * 0.05
        recs.append(Detection(k, t, 1, 2, "car", 0.9, [300, 280, 380, 320]))     # parked, ends at 2 s
        recs.append(Detection(k, t, 2, 2, "car", 0.9, [420, 280, 500, 320]))
        if t > 2.0:
            recs = [r for r in recs if not (r.t > 2.0 and r.track_id in (1, 2))]
    ix = TrackIndex.build(recs, {"car"}, {k: k * 0.05 for k in range(60)})
    assert merge_vanish_events(ix, WH, _cfg()) == []


def test_fallback_gives_possible_low_and_respects_hint_and_switch():
    phys = load_physics_config()
    s8 = copy.deepcopy(phys["stage8"])
    ix = _scene("merge")
    r = _merge_fallback({"top_score": 0.5}, ix, WH, s8, None, [])
    assert r["status"] == "possible collision (low confidence)" and r["event"]["confidence"] == "low"
    assert r["event"]["contact_point_px"] == r["merge_vanish_events"][0]["point_px"]
    r2 = _merge_fallback({"top_score": 0.5}, ix, WH, s8, _hint_window(s8, 10.0), [])
    assert "event" not in r2                                 # hint far away -> no event
    s8["merge_vanish"]["enabled"] = False
    assert "event" not in _merge_fallback({"top_score": 0.5}, ix, WH, s8, None, [])


def test_time_hint_window():
    s8 = load_physics_config()["stage8"]
    w = _hint_window(s8, 5.0)
    assert w == [3.5, 6.5] and _hint_window(s8, None) is None
    assert _overlaps([6.4, 7.0], w) and not _overlaps([6.6, 7.0], w)


def test_product_pipeline_never_reads_a_time_hint():
    import inspect
    from inertis import run_pipeline
    src = inspect.getsource(run_pipeline.main)
    assert "time_hint" not in src                            # the CLI never passes a hint (evaluation only)


def test_rescue_windows_and_stitch():
    r8 = {"candidates": [{"pair": [1, 2], "t0": 5.0}, {"pair": [2, 1], "t0": 5.2}, {"pair": [3, 4], "t0": 20.0}]}
    c = window_centres(r8, [{"t": 6.0, "strength": 3.0}, {"t": 30.0, "strength": 1.0}], 3)
    assert c == [5.0, 20.0, 6.0]
    assert merge_windows(c, 2.0, 25.0) == [[3.0, 8.0], [18.0, 22.0]]
    base = [Detection(k, k * 0.1, 1, 2, "car", 0.9, [10, 10, 50, 50]) for k in range(5)]
    win = [[Detection(k, k * 0.1, 77, 2, "car", 0.2, [11, 10, 51, 50]) for k in range(3, 8)]
           + [Detection(6, 0.6, 78, 2, "car", 0.2, [200, 200, 240, 240])]]
    cfg = {"stitch_iou": 0.5, "continue_iou": 0.3, "continue_s": 0.5, "dup_iou": 0.5}
    merged, st = stitch(base, win, cfg)
    ids = {(r.frame, r.track_id) for r in merged}
    assert (6, 1) in ids and (7, 1) in ids                   # window track stitched to base id 1, gap filled
    assert sum(r.frame == 3 for r in merged) == 1            # duplicate at frame 3 dropped
    assert any(r.track_id >= 10_000_000 for r in merged)     # unmatched box gets a new id
