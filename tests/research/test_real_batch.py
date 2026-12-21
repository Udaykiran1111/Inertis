from inertis_research.evaluation.run_real_batch import GATE_REJECT, load_cfg, score_clip, summarise
from inertis.stage8.motion import POSSIBLE

LAB = {"path": "videos/a_00.mp4", "type": "t-bone", "set": "dev", "accident_time": "2.0",
       "x1": "0.4", "y1": "0.4", "x2": "0.5", "y2": "0.5"}


def _rec(status, t=(1.5, 2.4), px=(560.0, 330.0)):
    return {"status": status, "t_range_s": list(t), "contact_px": list(px), "frame_wh": [1280.0, 720.0],
            "contact_source": "x", "gate_reasons": ["blur"]}


def test_hit_and_box_expansion():
    r = score_clip(LAB, _rec(POSSIBLE), load_cfg())          # x 0.4375, y 0.458; mid 1.95
    assert r["detected"] and r["time_ok"] and r["location_ok"] and r["all_ok"]
    r = score_clip(LAB, _rec(POSSIBLE, px=(0.54 * 1280, 330.0)), load_cfg())   # inside +0.05
    assert r["location_ok"]
    r = score_clip(LAB, _rec(POSSIBLE, px=(0.56 * 1280, 330.0), t=(3.5, 3.6)), load_cfg())
    assert not r["location_ok"] and not r["time_ok"] and not r["all_ok"]


def test_single_false_accept_and_gate_kept():
    cfg = load_cfg()
    s = score_clip({**LAB, "type": "single"}, _rec(POSSIBLE), cfg)
    g = score_clip(LAB, _rec(GATE_REJECT), cfg)
    assert s["false_accept"] and not s["all_ok"]
    assert g["gate_rejected"] and not g["detected"] and g["reason"].startswith("quality gate")
    sm = summarise([s, g], cfg, "x")
    assert sm["single"]["d_false_accept"]["k"] == 1 and sm["two_vehicle"]["gate_rejected"] == 1
    assert sm["two_vehicle"]["n"] == 1
