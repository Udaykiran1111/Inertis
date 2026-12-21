"""Labelled-evaluation loader and report helpers (synthetic fixtures; no dataset needed)."""
from __future__ import annotations

import json
import pathlib

from inertis_research.evaluation.report import decision, singles_metrics, time_stats, wilson
from inertis_research.ranker.sim_dataset import gt_pair, gt_records, load_labels

HDR = ("rgb_path,annotations_path,type,accident_time,accident_frame,center_x,center_y,x1,y1,x2,y2,map,weather,"
       "camera_position,no_frames,duration,height,width,annotations_start_offset\n")


def _fixture(tmp: pathlib.Path) -> pathlib.Path:
    (tmp / "videos" / "rear-end").mkdir(parents=True)
    (tmp / "videos" / "rear-end" / "A_rear-end_x_01.mp4").write_bytes(b"")
    ad = tmp / "video_annotations" / "A_rear-end_x_01.json"
    ad.mkdir(parents=True)
    ann = {"base": [{"iteration": 10 + k, "objects": [
        {"id": 5, "tag": 14, "2d_bbox": [[0, 0], [10, 10]]}, {"id": 7, "tag": 29, "2d_bbox": [[20, 0], [30, 10]]},
        {"id": 9, "tag": 3, "2d_bbox": [[0, 0], [5, 5]]}, {"id": 8, "tag": 15, "2d_bbox": [[5, 5], [5, 9]]}]} for k in range(4)],
        "collision": [{"iteration": 12, "ids": [7, 5], "collision_bbox": []}, {"iteration": 13, "ids": [5, 7]}],
        "sensor": {}}
    (ad / "A_rear-end_x_01.json").write_text(json.dumps(ann), encoding="utf-8")
    (tmp / "labels.csv").write_text(HDR + "videos/rear-end/A_rear-end_x_01.mp4,x.json.gz,rear-end,0.1,2,0,0,0,0,0,0,"
                                    "T,x,1,4,0.2,1080,1920,10\nvideos/x/missing.mp4,y,single,1,1,0,0,0,0,0,0,T,x,1,4,0.2,1,1,0\n",
                                    encoding="utf-8")
    (tmp / "split.json").write_text(json.dumps({"test": ["A_rear-end_x_01"], "val": [], "train": []}), encoding="utf-8")
    return tmp


def test_loader_and_oracle_records(tmp_path: pathlib.Path) -> None:
    labs = load_labels(_fixture(tmp_path))
    assert list(labs) == ["A_rear-end_x_01"]          # missing video skipped
    lab = labs["A_rear-end_x_01"]
    assert lab.split == "test" and lab.fps == 20.0 and lab.offset == 10
    ann = json.loads(lab.ann_path.read_text(encoding="utf-8"))
    assert gt_pair(ann) == (5, 7)
    recs = gt_records(ann, lab, {14: "car", 29: "car", 15: "truck"}, 1.0)
    assert {r.track_id for r in recs} == {5, 7}         # unmapped tag dropped, degenerate box dropped
    assert min(r.frame for r in recs) == 0 and abs(recs[-1].t - 3 / 20) < 1e-9


def test_metrics_helpers() -> None:
    assert wilson(0, 0) is None
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    ts = time_stats([0.2, 0.6, 1.4], [0.5, 1.0])
    assert ts["median_s"] == 0.6 and abs(ts["share_within_1.0s"] - 2 / 3) < 1e-9
    s = singles_metrics([{"verdict": "collision"}, {"verdict": "possible collision"}, {"verdict": "no collision"}])
    assert s["false_accept_collision"]["k"] == 1 and s["false_accept_incl_possible"]["k"] == 2
    cfg = {"decision_rule": {"detector_gap_pp": 15.0, "oracle_min_rate": 0.6}}
    mk = lambda r: {"two_vehicle": {"correct_pair": {"rate": r}}}
    assert decision(mk(0.8), mk(0.5), cfg)["applies"] == "detector"
    assert decision(mk(0.5), mk(0.45), cfg)["applies"] == "Stage 8 logic"
    assert decision(mk(0.5), mk(0.2), cfg)["applies"] == "both"


def test_match_tracks_accepts_generator() -> None:
    from inertis_research.evaluation.scoring import match_tracks_to_gt
    pred = ((f, 1, [0.0, 0.0, 10.0, 10.0]) for f in range(3))
    gt = [(f, 42, [0.0, 0.0, 10.0, 11.0]) for f in range(3)]
    assert match_tracks_to_gt(pred, gt, 0.5) == {1: 42}


def test_v2_features_normalised_and_logreg_separates() -> None:
    import numpy as np
    from inertis.config import load_physics_config
    from inertis.detect.yolo_track import Detection
    from inertis.stage8.contact import TrackIndex
    from inertis.stage8.rank import fit_logreg, pair_features, predict
    phys = load_physics_config()
    rc = {**phys["stage8"]["rank"], "touch_gap_frac": phys["stage8"]["contact"]["touch_gap_frac"]}

    def recs(scale: float) -> list[Detection]:   # car 1 drives into stationary car 2 and stops (rear-end)
        out = []
        for f in range(60):
            x = min(100 + 10 * f, 400) * scale
            out.append(Detection(f, f / 20, 1, 2, "car", 1.0, [x, 100 * scale, x + 100 * scale, 150 * scale]))
            out.append(Detection(f, f / 20, 2, 2, "car", 1.0, [500 * scale, 100 * scale, 600 * scale, 150 * scale]))
        return out
    fa = pair_features(TrackIndex.build(recs(1.0), {"car"}), 1, 2, 30, 2203.0, rc)
    fb = pair_features(TrackIndex.build(recs(2.0), {"car"}), 1, 2, 30, 2 * 2203.0, rc)
    for k in ("gap_min", "dv_max", "closing_pre", "log_size"):     # resolution-free
        assert abs(fa[k] - fb[k]) < 1e-6
    assert fa["touched"] == 1.0 and fa["dv_max"] > 1.0
    rng = np.random.default_rng(0)
    X = np.r_[rng.normal(1, 0.3, (50, 2)), rng.normal(-1, 0.3, (50, 2))]
    y = np.r_[np.ones(50), np.zeros(50)]
    m = fit_logreg(X, y, np.ones(100), 1.0)
    assert m["converged"] and predict(m, np.array([[1.0, 1.0]]))[0] > 0.9 > predict(m, np.array([[-1.0, -1.0]]))[0]
