"""Overview page: rows, hidden and withheld numbers, no link or script in the exported file."""
from __future__ import annotations

import json
import re

import pytest

from inertis.display import overview as ov

LIM = 40.0


def make(root, jid, tier, speeds=(), name="Case <b>x</b>", video=b"v", flags=(), status="run"):
    d = root / jid
    d.mkdir()
    (d / f"upload_{jid}.mp4").write_bytes(video)
    tri = {"tier": tier, "tier3_reasons": ["v4_no_collision"] if tier == 3 else [], "tier2_reasons": ["blur_below_threshold"] if tier == 2 else [], "sub_reason": None}
    case = {"v4": {"status": "collision detected", "t_range_s": [1, 2], "crash_type": "SECRET-TYPE rear-end"}, "type": "SECRET-TYPE",
            "stage9": {"status": status, "flags": list(flags), "speeds": list(speeds)}}
    (d / "result.json").write_text(json.dumps({"triage": tri, "case": case}), encoding="utf-8")
    (d / "case.json").write_text(json.dumps({"case_name": name, "incident_date": "2026-11-02", "created": "2026-11-05T10:00:00"}), encoding="utf-8")
    if tier < 3:
        (d / "replay.json").write_text(json.dumps({"vehicles": [{"id": 5, "points": [{"t": 0.0}]}, {"id": 7, "points": [{"t": 1.0}]}],
                                                   "impact_time_range_s": [1, 2]}), encoding="utf-8")
    return d


def sp(v, q, lo, hi, **k):
    return {"vehicle": v, "quantity": q, "kind": "measured", "lo": lo, "hi": hi, "implausible_hidden": False, **k}


@pytest.fixture()
def uploads(tmp_path):
    make(tmp_path, "20261201_100000_aaaaaa", 1, [sp(5, "pre", 10, 12), sp(7, "pre", 5, 6), sp(None, "closing", 4, 7)])
    make(tmp_path, "20261202_100000_bbbbbb", 2, [sp(5, "pre", 10, 60), sp(7, "pre", None, None), sp(None, "closing", 30, 55)], status="estimated")
    make(tmp_path, "20261203_100000_cccccc", 3, [sp(5, "pre", 11, 13), sp(None, "closing", 1, 2)])
    (tmp_path / "20261205_100000_eeeeee").mkdir()                              # unfinished: not counted
    return tmp_path


def test_counts_and_ranges(uploads):
    d = ov.collect(uploads, LIM)
    assert d["n_cases"] == 3 and d["n_videos"] == 1       # one video, processed three times
    assert [t["n"] for t in d["tiers"]] == [1, 1, 1]
    a = next(r for r in d["cases"] if r["tier"] == 1)
    assert [(p["vehicle"], p["lo_kmh"], p["hi_kmh"]) for p in a["pre"]] == [("Vehicle A", 36.0, 43.2), ("Vehicle B", 18.0, 21.6)]
    assert (a["closing"]["lo_kmh"], a["closing"]["hi_kmh"]) == (14.4, 25.2)
    assert a["incident_date"] == "2026-11-02" and a["processed_date"] == "2026-11-05"


def test_hidden_missing_and_withheld_numbers(uploads):
    d = ov.collect(uploads, LIM)
    b, c = (next(r for r in d["cases"] if r["tier"] == t) for t in (2, 3))
    assert "hidden" in b["pre"][0]["text"] and b["pre"][1]["text"] == "not available" and b["closing"]["text"] == ov.HIDDEN
    assert c["pre"] == [] and c["closing"] is None                              # not reconstructed: no speed at all
    assert "The video is blurry." in b["flags"]


@pytest.mark.parametrize("export", [True, False])
def test_page_is_descriptive_safe_and_offline(uploads, export):
    h = ov.page(ov.collect(uploads, LIM), export=export, generated="2026-12-19 10:00")
    assert "Not a risk model, no fault assigned." in h and "Small sample: 3 case(s) from 1 different video(s)" in h
    assert "SECRET-TYPE" not in h and "rear-end" not in h
    assert "<img" not in h and "<video" not in h and "<script" not in h and "<iframe" not in h
    assert "Case &lt;b&gt;x&lt;/b&gt;" in h and "<b>x</b>" not in h             # user text is escaped
    links = re.findall(r'(?:href|src)="([^"]*)"|url\(', h)
    assert all(u.startswith(("data:", "/app", "/api/")) for u in links)
    if export:
        assert links == ["data:,"] and "20261201_100000_aaaaaa" not in h        # no link, no internal id



def test_server_page_and_export(uploads, monkeypatch):
    from fastapi.testclient import TestClient

    from app import server
    monkeypatch.setattr(server, "UPLOADS", uploads)
    c = TestClient(server.app)
    assert c.get("/overview").status_code == 200 and "Export as HTML file" in c.get("/overview").text
    r = c.get("/api/overview.html")
    assert "attachment" in r.headers["content-disposition"] and "Export as HTML file" not in r.text
