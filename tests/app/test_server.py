"""The local server: pages, case form, job flow with a stand-in worker, missing model files."""
from __future__ import annotations

import json
import re
import sys
import time

import pytest
from fastapi.testclient import TestClient

from app import model_files, server
from app.runner import JobManager
from case_fixtures import make_video

WORKER = """
import json, pathlib, sys
d = pathlib.Path(sys.argv[1])
(d / "status.json").write_text(json.dumps({"state": "done", "stages": [], "current": None}))
(d / "report_status.json").write_text(json.dumps({"state": "done"}))
"""
FORM = {"case_name": "Case <b>A</b>", "case_number": "N-9", "investigator": "Org", "location": "Main St", "incident_date": "2026-12-01", "notes": "n"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    up = tmp_path / "uploads"
    up.mkdir()
    w = tmp_path / "worker.py"
    w.write_text(WORKER, encoding="utf-8")
    monkeypatch.setattr(server, "UPLOADS", up)
    monkeypatch.setattr(server, "jobs", JobManager(up, command=lambda d: [sys.executable, str(w), str(d)]))
    return TestClient(server.app)


def upload(client, tmp_path, form=FORM, name="crash.mp4"):
    v = tmp_path / "in.mp4"
    make_video(v)
    return client.post("/api/preflight", files={"file": (name, v.read_bytes(), "video/mp4")}, data=form)


def test_pages_are_local(client):
    h = client.get("/").text                                   # the first page is the app
    assert "/static/app/app.js" in h
    refs = re.findall(r'(?:src|href)="([^"]+)"', h)
    assert refs and all(u.startswith(("/", "#", "data:")) for u in refs)
    for u in [r.split("?")[0] for r in refs if r.startswith("/static/")] + re.findall(r'"(/static/[^"]+\.js)"', h):
        assert client.get(u).status_code == 200, u
    assert client.get("/overview").status_code == 200
    assert "/api/cases/{jid}/display.json" in {getattr(r, "path", "") for r in server.app.router.routes}


def test_no_page_file_loads_anything_from_the_internet():
    load = re.compile(r"""(import\s[^;]*?from\s*|import\(\s*|fetch\(\s*|url\(\s*|src\s*=\s*)['"]https?://""")
    for p in server.STATIC.rglob("*"):
        if p.suffix in (".js", ".css", ".html"):
            assert not load.search(p.read_text(encoding="utf-8", errors="replace")), p


def test_case_form_is_stored(client, tmp_path):
    assert upload(client, tmp_path, {"case_name": ""}).status_code == 422
    r = upload(client, tmp_path)
    jid = r.json()["job_id"]
    stored = json.loads((server.UPLOADS / jid / "case.json").read_text(encoding="utf-8"))
    assert {k: stored[k] for k in FORM} == FORM
    assert client.get("/api/cases").json()["cases"][0]["case"]["case_name"] == FORM["case_name"]
    assert client.get(f"/api/cases/{jid}").json()["case"]["location"] == "Main St"


def test_only_mp4(client, tmp_path):
    assert upload(client, tmp_path, name="notes.txt").status_code == 415


def test_missing_model_files_stop_the_job_with_a_clear_message(client, tmp_path, monkeypatch):
    jid = upload(client, tmp_path).json()["job_id"]
    monkeypatch.setattr(model_files, "missing", lambda: ["models/x.pt is missing. Ask the Inertis team for it."])
    r = client.post("/api/reconstruct", json={"job_id": jid})
    assert r.status_code == 503 and "Ask the Inertis team" in r.json()["detail"]


def test_job_runs_to_the_end(client, tmp_path, monkeypatch):
    monkeypatch.setattr(model_files, "missing", lambda: [])
    r = upload(client, tmp_path)
    jid = r.json()["job_id"]
    if r.status_code != 200:                                    # the synthetic clip is shorter than the limit: mark it accepted
        p = server.UPLOADS / jid / "preflight.json"
        p.write_text(json.dumps({**json.loads(p.read_text(encoding="utf-8")), "accepted": True}), encoding="utf-8")
    assert client.post("/api/reconstruct", json={"job_id": jid}).status_code == 202
    for _ in range(100):
        if json.loads((server.UPLOADS / jid / "status.json").read_text(encoding="utf-8")).get("state") == "done" and server.jobs.running is None:
            break
        time.sleep(0.1)
    assert client.get(f"/api/jobs/{jid}/status").json()["state"] == "done"


def test_unknown_case_and_paths_outside_a_case(client):
    assert client.get("/api/cases/20200101_000000_aaaaaa/display.json").status_code == 404
    assert client.get("/api/cases/..%2F..%2Fconfig/report.html").status_code == 404
    assert client.get("/api/jobs/nope/status").status_code == 404


def test_model_files_names_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(model_files, "_moge_cached", lambda repo: False)
    out = model_files.missing(tmp_path)
    assert len(out) == 3 and any("best.pt" in x for x in out) and any("stage8_ranker" in x for x in out) and any("download_models" in x for x in out)
