"""Case form, vehicle names, display motion after the impact, size guard and the report, on synthetic cases."""
from __future__ import annotations

import json
import re

import numpy as np
import pytest

from case_fixtures import N, FPS, make_job, replay, replay_cut, tracks_doc
from inertis.config import ROOT
from inertis.report import case_meta, enrich, postimpact, vehicles
from inertis.report.common import report_cfg, sha256_file


def test_case_metadata_validation():
    c = case_meta.normalise({"case_name": "  Junction  A12 \x07", "case_number": "77", "incident_date": "2026-11-30",
                             "notes": "line 1\nline 2"})
    assert c["case_name"] == "Junction A12" and c["case_number"] == "77" and c["notes"] == "line 1\nline 2"
    assert c["investigator"] == "" and c["created"]
    with pytest.raises(case_meta.CaseError, match="required"):
        case_meta.normalise({"case_name": "   "})
    with pytest.raises(case_meta.CaseError, match="date"):
        case_meta.normalise({"case_name": "x", "incident_date": "30/11/2026"})
    with pytest.raises(case_meta.CaseError, match="too long"):
        case_meta.normalise({"case_name": "x" * 500})


def test_vehicle_naming_deterministic():
    td = tracks_doc()
    names = [vehicles.name_vehicles(replay(order), td) for order in ((3, 7), (7, 3))]
    for n in names:
        assert [(x["name"], x["track_id"]) for x in n] == [("Vehicle A", 7), ("Vehicle B", 3)]
    # same entry time -> lower track id first; repeated calls identical
    td2 = tracks_doc({7: 2, 3: 2})
    n1 = vehicles.name_vehicles(replay((7, 3)), td2)
    assert [x["track_id"] for x in n1] == [3, 7]
    assert n1 == vehicles.name_vehicles(replay((3, 7)), td2)
    # without tracks: first replay point time decides
    rep = replay()
    for v in rep["vehicles"]:
        if v["id"] == 3:
            v["points"] = v["points"][8:]
    assert vehicles.name_vehicles(rep, None)[0]["track_id"] == 7


def test_model_mapping_with_fallback():
    man = {"models": {k: {} for k in ("sedan", "hatchback", "suv", "pickup", "van", "truck", "bus")}}
    m = lambda c, L=4.5, Hh=1.45: vehicles.model_for(c, {"L": L, "W": 1.8, "H": Hh}, man)["model"]  # noqa: E731
    assert m("car") == "sedan" and m("car", 3.8) == "hatchback" and m("car", 4.7, 1.75) == "suv"
    assert m("car", 11.0) == "sedan"                 # size never turns a car into a bus
    assert m("truck", 7.5, 3.0) == "truck" and m("truck", 5.0, 1.8) == "pickup"
    assert m("bus", 11.0, 3.1) == "bus" and m("van", 5.0, 2.0) == "van"
    assert vehicles.model_for("car", None, man)["model"] == "sedan"
    u = vehicles.model_for("motorcycle", None, man)
    assert u["source"] == "unsupported" and u["model"] is None
    no_bus = {"models": {"sedan": {}}}
    fb = vehicles.model_for("bus", {"L": 11, "W": 2.5, "H": 3.1}, no_bus)
    assert fb["model"] is None and fb["source"] == "procedural" and fb["procedural_class"] == "bus"
    # the shipped manifest: every packed file exists, is small and has a CC0/CC-BY licence
    real = vehicles.load_manifest()["models"]
    for k, v in real.items():
        p = ROOT / "app/static/models/vehicles" / v["file"]
        assert p.is_file() and p.stat().st_size < 5 * 1024 * 1024
        assert v["licence"].startswith(("CC0", "CC-BY", "CC BY"))
    assert (ROOT / "app/static/models/vehicles/LICENSES.md").is_file()


def _ext_samples(m: dict, tid: int) -> np.ndarray:
    return np.array([r[1:3] for r in m["vehicles"][str(tid)]["abs"]], float)


def test_postimpact_flagged_and_labelled():
    m = postimpact.plan(replay_cut())
    assert m["label"] == "extrapolated, not measured"
    assert m["vehicles"]["7"]["extrapolated"] is False                          # measured to the end: never continued
    e = m["vehicles"]["3"]
    assert e["extrapolated"] is True and "before the contact" in e["reason"]
    assert e["start_t"] == pytest.approx(1.2) and e["end_t"] > e["start_t"]
    assert e["abs"][0][0] == pytest.approx(1.2) and all(r[0] > 1.2 for r in e["abs"][1:])   # joins the track end, then only AFTER it
    assert e["stop_range_m"][0] <= e["stop_range_m"][1] and len(e["fan_xy"]) >= 3
    assert e["decel_mps2"] == pytest.approx(9.81 * 0.8, abs=1e-6)               # config/physics.yaml dry mu mid x g
    v = e["v_post_mps"]
    assert v["lo"] <= v["mid"] <= v["hi"]


def test_postimpact_path_continuity():
    rep = replay_cut()
    m = postimpact.plan(rep)
    e = m["vehicles"]["3"]
    pts = rep["vehicles"][0]["points"]
    S = postimpact.smooth_path(pts, report_cfg()["postimpact"]["smooth_window_s"] / 2)
    xy = _ext_samples(m, 3)
    jmax = report_cfg()["postimpact"]["continuity_max_jump_m"]
    assert np.linalg.norm(xy[0] - S[-1]) <= jmax                                # starts where the measured path ends
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    assert steps.max() <= jmax                                                  # no jumps
    sp = steps * report_cfg()["postimpact"]["sample_hz"]
    assert sp[-1] <= sp[0] + 1e-6                                               # slows down (friction), never speeds away
    hd = np.array([r[3] for r in e["abs"]])
    assert np.abs(np.diff(hd)).max() < 0.1


def test_postimpact_no_interpenetration():
    rep = replay_cut(head_on=True)
    m = postimpact.plan(rep)
    assert m["vehicles"]["3"]["extrapolated"] is True
    assert m["separation"]["n_remaining"] == 0
    a = rep["vehicles"][1]                     # measured vehicle, as displayed (same smoothing as the viewer)
    SA = postimpact.smooth_path(a["points"], report_cfg()["postimpact"]["smooth_window_s"] / 2)
    ta = np.array([p["t"] for p in a["points"]])
    for t, x, y, h in m["vehicles"]["3"]["abs"]:
        if t > ta[-1]:
            continue
        ax, ay = np.interp(t, ta, SA[:, 0]), np.interp(t, ta, SA[:, 1])
        ba = postimpact.box_corners(ax, ay, 0.0, 4.4, 1.8)
        bb = postimpact.box_corners(x, y, h, 4.4, 1.8)
        depth, _ = postimpact.overlap_mtv(ba, bb)
        assert depth <= 1e-3, (t, depth)


def test_no_contact_no_extrapolation():
    rep = replay_cut()
    rep.pop("contact_window"), rep.pop("impact_time_range_s")
    m = postimpact.plan(rep)
    assert not any(v["extrapolated"] for v in m["vehicles"].values())


def test_size_guard():
    man = {"models": {k: {} for k in ("sedan", "suv", "hatchback", "van", "pickup", "box_truck", "bus")}}
    r = vehicles.model_for("car", {"L": 8.2, "W": 2.0, "H": 1.5}, man)
    assert r["size_reliable"] is False and "size not reliable" in r["reason"] and r["source"] == "class (size not reliable)"
    r = vehicles.model_for("van", {"L": 5.0, "W": 2.0, "H": 3.4}, man)
    assert r["size_reliable"] is False
    r = vehicles.model_for("car", {"L": 4.5, "W": 1.8, "H": 1.5}, man)
    assert r.get("size_reliable", True) is True
    assert vehicles.model_for("bus", {"L": 12.0, "W": 2.5, "H": 3.2}, man).get("size_reliable", True) is True


def test_report_generation(tmp_path, monkeypatch):
    from inertis.report import chrome
    d = make_job(tmp_path)
    monkeypatch.setattr(enrich, "perspective_frames", lambda *a, **k: ([], "skipped in test"))
    monkeypatch.setattr(chrome, "print_pdf", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no browser (test)")))
    enrich.run(d)
    pdf, html = d / "report.pdf", d / "report.html"
    assert pdf.read_bytes()[:5] == b"%PDF-"
    sha = sha256_file(next(d.glob("upload_*.mp4")))
    assert sha in html.read_text(encoding="utf-8")
    h = html.read_text(encoding="utf-8")
    assert 'class="cover' in h and "data:image/svg+xml;base64," in h                # logo embedded on the cover
    assert "Vehicle A" in h and "Vehicle B" in h and "Vehicle C" not in h        # appendix: the two collision vehicles only
    assert re.search(r"Other tracked vehicles[^<]*<b>1</b>", h)
    assert "extrapolated, not measured" in h and "A9. Post-impact display motion" in h
    assert not re.search(r"""(src|href)=["']https?://""", h)
    assert not re.search("fault score|liabilit(y|ies) (score|percentage)|at fault", h, re.I)
    m = json.loads((d / "report_files" / "motion.json").read_text(encoding="utf-8"))
    assert m["vehicles"]["3"]["extrapolated"] is True
    doc = json.loads((d / "report_result.json").read_text(encoding="utf-8"))
    assert doc["motion"]["3"]["extrapolated"] is True and "abs" not in doc["motion"]["3"]
