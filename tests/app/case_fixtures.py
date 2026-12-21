"""Synthetic case files for the report and server tests: no real video, no pipeline run."""
from __future__ import annotations

import json
import pathlib

import numpy as np

from inertis.report import case_meta

FPS, N, W, H = 10, 30, 320, 240


def make_video(p: pathlib.Path) -> None:
    import cv2
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(N):
        fr = np.full((H, W, 3), 90, np.uint8)
        cv2.rectangle(fr, (20 + 4 * i, 100), (70 + 4 * i, 130), (40, 40, 200), -1)    # red car (BGR)
        cv2.rectangle(fr, (250 - 3 * i, 150), (300 - 3 * i, 180), (200, 120, 30), -1)  # blue car
        vw.write(fr)
    vw.release()


def boxes(i: int) -> dict[int, list[float]]:
    return {7: [20 + 4 * i, 100, 70 + 4 * i, 130], 3: [250 - 3 * i, 150, 300 - 3 * i, 180]}


def tracks_doc(first: dict[int, int] | None = None) -> dict:
    first = first or {7: 0, 3: 5}            # track 7 enters first -> Vehicle A
    recs = [{"frame": i, "t": i / FPS, "track_id": tid, "cls_name": "car", "conf": 0.9, "box_xyxy": b}
            for i in range(N) for tid, b in boxes(i).items() if i >= first[tid]]
    tr = [{"track_id": tid, "t_first": first[tid] / FPS, "t_last": (N - 1) / FPS} for tid in first]
    return {"records": recs, "tracks": tr}


def replay(order=(3, 7)) -> dict:
    def veh(tid, x0, dx, y):
        return {"id": tid, "class": "car", "display_class": "car", "role": "pair",
                "colour": {"rgb_hex": "#c03030" if tid == 7 else "#3070c0", "source": "measured_crop"},
                "display_dims_m": {"L": 4.4, "W": 1.8, "H": 1.45},
                "points": [{"t": i / FPS, "x_m": x0 + dx * i, "y_m": y, "source": "measured"} for i in range(N)]}
    vs = {7: veh(7, 0.0, 0.3, 0.0), 3: veh(3, 20.0, -0.25, 3.0)}
    return {"schema_version": "replay-0.2", "mode": "measured", "time_range_s": [0.0, (N - 1) / FPS],
            "vehicles": [vs[t] for t in order], "context_vehicles": [],
            "impact_time_range_s": [1.4, 1.7], "contact_window": {"t_range_s": [1.4, 1.7], "region": {"road_xy_m": [5.0, 1.5], "radius_m": 2.0}},
            "scene": {}, "camera": None, "provenance": {"builder": "synthetic test"}}


def _veh(tid, x0, dx, y, n, role="pair"):
    return {"id": tid, "class": "car", "display_class": "car", "role": role,
            "colour": {"rgb_hex": "#c03030" if tid == 7 else "#3070c0", "source": "measured_crop"},
            "display_dims_m": {"L": 4.4, "W": 1.8, "H": 1.45},
            "points": [{"t": i / FPS, "x_m": x0 + dx * i, "y_m": y, "source": "measured"} for i in range(n)]}


def replay_cut(head_on: bool = False) -> dict:
    """Vehicle 7 measured to the end of the clip; vehicle 3's track ends at 1.2 s, before the contact (1.4-1.7 s), well
    before the end of the clip (2.9 s): its post-impact motion must be continued and flagged. head_on puts 3 in 7's
    lane so the continued body would run into 7 (separation must resolve it). One context vehicle."""
    a = _veh(7, 0.0, 0.3, 0.0, N)
    b = _veh(3, 12.0, -0.3, 1.0, 13) if head_on else _veh(3, 20.0, -0.25, 3.0, 13)
    ctx = _veh(11, -10.0, 0.4, 8.0, N, role="context")
    return {"schema_version": "replay-0.2", "mode": "measured", "time_range_s": [0.0, (N - 1) / FPS],
            "vehicles": [b, a], "context_vehicles": [ctx],
            "impact_time_range_s": [1.4, 1.7], "contact_window": {"t_range_s": [1.4, 1.7], "region": {"road_xy_m": [5.0, 1.5], "radius_m": 2.0}},
            "scene": {}, "camera": None, "provenance": {"builder": "synthetic test"}}


def make_job(tmp: pathlib.Path) -> pathlib.Path:
    d = tmp / "20261212_000000_abcdef"
    d.mkdir()
    make_video(d / "upload_20261212_000000_abcdef.mp4")
    td = tracks_doc()
    td["records"] += [{"frame": i, "t": i / FPS, "track_id": 11, "cls_name": "car", "conf": 0.9, "box_xyxy": [5, 5, 30, 20]} for i in range(N)]
    td["tracks"].append({"track_id": 11, "t_first": 0.0, "t_last": (N - 1) / FPS})
    (d / "tracks.json").write_text(json.dumps(td), encoding="utf-8")
    case_meta.save(d, case_meta.normalise({"case_name": "Test Case", "case_number": "T-1", "investigator": "Unit test"}))
    (d / "preflight.json").write_text(json.dumps({"accepted": True, "filename": "synthetic.mp4", "duration_s": N / FPS,
                                                  "width": W, "height": H, "fps_effective": FPS}), encoding="utf-8")
    (d / "replay.json").write_text(json.dumps(replay_cut()), encoding="utf-8")
    speeds = [{"vehicle": 7, "quantity": "pre", "kind": "measured", "lo": 2.0, "hi": 4.0, "implausible_hidden": False},
              {"vehicle": 3, "quantity": "pre", "kind": "measured", "lo": 2.0, "hi": 3.0, "implausible_hidden": False}]
    res = {"case": {"v4": {"status": "collision detected", "pair": [7, 3], "t_range_s": [1.4, 1.7], "gate": "passed"},
                    "stage9": {"status": "run", "speeds": speeds, "flags": [], "lines": []},
                    "artifacts": {"tracks": str(d / "tracks.json")}},
           "triage": {"tier": 2, "badge": "FLAGGED", "tier3_reasons": [], "tier2_reasons": ["low_confidence_verdict"],
                      "flag_codes": [], "sub_reason": None},
           "stages": [{"name": "Stage 0: Audit", "elapsed_s": 0.1}], "pipeline_wall_s": 1.0}
    (d / "result.json").write_text(json.dumps(res), encoding="utf-8")
    return d
