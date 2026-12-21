"""Inertis local app server.

Run:  .venv\\Scripts\\python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
127.0.0.1 only, no outgoing calls, no CDN: every page asset is served from app/static. Uploads run the
pipeline through app/run_job.py (offline guard, pipeline, report step). No fault or liability is computed anywhere.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import shutil
import sys
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from app import model_files  # noqa: E402
from app.runner import Busy, JobManager, preflight  # noqa: E402
from app.triage import load_app_config  # noqa: E402
from inertis.display import fleet, overview, scene_context  # noqa: E402
from inertis.display.common import display_cfg  # noqa: E402
from inertis.report import case_meta, plain, progress  # noqa: E402
from inertis.report.common import report_cfg  # noqa: E402

STATIC = ROOT / "app" / "static"
CFG = load_app_config()
UPLOADS = ROOT / CFG["server"]["upload_dir"]


def job_command(job_dir: pathlib.Path) -> list[str]:
    return [sys.executable, "-m", "app.run_job", str(job_dir)]


app = FastAPI(title="Inertis", docs_url=None, redoc_url=None, openapi_url=None)
jobs = JobManager(UPLOADS, command=job_command)


def _job(jid: str) -> pathlib.Path:
    try:
        return jobs.job_dir(jid)
    except KeyError:
        raise HTTPException(404, "unknown case") from None


def _read(p: pathlib.Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def _inside(base: pathlib.Path, rel: str) -> pathlib.Path:
    p = (base / rel).resolve()
    if base.resolve() not in p.parents or not p.is_file():
        raise HTTPException(404, "file not found")
    return p


# ------------------------------------------------------------------------------------------------ pages
@app.get("/", include_in_schema=False)
def index() -> RedirectResponse:
    return RedirectResponse("/app")


@app.get("/app")
def app_page() -> FileResponse:
    """The case app (New case, Processing, Case result, Cases)."""
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    c = report_cfg()
    return {"software_version": display_cfg()["software_version"], "case_fields": c["case_fields"],
            "tiers": {str(k): v for k, v in plain.TIERS.items()}, "viewer": c["viewer"],
            "disclaimer": c["report"]["disclaimer"], "steps": [s["label"] for s in c["progress"]["steps"]],
            "max_upload_mb": CFG["server"]["max_upload_mb"], "max_duration_s": CFG["preflight"]["max_duration_s"],
            "footer": CFG["triage"]["footer"], "tier_note": CFG["triage"]["note"],
            "extrapolated_label": c["postimpact"]["label"]}


@app.get("/api/models")
def models_probe() -> dict[str, Any]:
    """The base viewer asks for /static/models/<class>.glb files; the bodies in use come from models/."""
    return {"available": []}



# ------------------------------------------------------------------------------------------------ new case
@app.post("/api/preflight")
async def api_preflight(file: UploadFile = File(...), case_name: str = Form(""), case_number: str = Form(""),
                        investigator: str = Form(""), location: str = Form(""), incident_date: str = Form(""),
                        notes: str = Form("")) -> JSONResponse:
    try:
        case = case_meta.normalise({"case_name": case_name, "case_number": case_number, "investigator": investigator,
                                    "location": location, "incident_date": incident_date, "notes": notes})
    except case_meta.CaseError as e:
        raise HTTPException(422, str(e)) from None
    name = (file.filename or "").lower()
    if not name.endswith(".mp4"):
        raise HTTPException(415, "Only .mp4 video files are accepted.")
    jid, d = jobs.new_job()
    dst = d / f"upload_{jid}.mp4"
    limit = int(CFG["server"]["max_upload_mb"]) * 1024 * 1024
    size = 0
    with dst.open("wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > limit:
                f.close()
                shutil.rmtree(d, ignore_errors=True)
                raise HTTPException(413, f"The file is larger than {CFG['server']['max_upload_mb']} MB.")
            f.write(chunk)
    case_meta.save(d, case)
    try:
        pf = preflight(dst, CFG)
    except Exception as e:  # noqa: BLE001  undecodable upload
        pf = {"accepted": False, "reason": f"could not read the video: {type(e).__name__}: {e}"}
    pf["filename"] = file.filename
    (d / "preflight.json").write_text(json.dumps(pf, indent=1), encoding="utf-8")
    return JSONResponse({"job_id": jid, "case": case, "preflight": pf}, status_code=200 if pf.get("accepted") else 422)


class StartBody(BaseModel):
    job_id: str


@app.post("/api/reconstruct", status_code=202)
def api_reconstruct(body: StartBody) -> dict[str, Any]:
    _job(body.job_id)
    lost = model_files.missing()
    if lost:
        raise HTTPException(503, "This video cannot be processed yet. " + " ".join(lost))
    try:
        return jobs.start(body.job_id)
    except Busy as b:
        raise HTTPException(409, f"Another case is being processed (job {b}). One case at a time on this computer.") from None
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


INTERRUPTED = ("Interrupted: processing stopped before it finished (the app was closed or the computer ran short of "
               "memory). Nothing was produced for this case. Upload the video again to reconstruct it.")


def _live(jid: str, st: dict[str, Any]) -> dict[str, Any]:
    """A job whose files say running/queued but that is not this server's current worker was interrupted: the worker
    is a child of this process (JobManager, one job at a time), so it cannot still be running."""
    if st.get("state") in ("running", "queued") and jobs.running != jid:
        st = dict(st, state="error", error=INTERRUPTED, interrupted=True)
        st["steps"] = [dict(x, state="error") if x.get("state") == "running" else x for x in st.get("steps", [])]
    return st


def _merged(d: pathlib.Path) -> dict[str, Any]:
    return _live(d.name, progress.merged(d, UPLOADS))


@app.get("/api/jobs/{jid}/status")
def api_status(jid: str) -> dict[str, Any]:
    return _merged(_job(jid))


# ------------------------------------------------------------------------------------------------ cases
def _summary_row(d: pathlib.Path) -> dict[str, Any] | None:
    pf = _read(d / "preflight.json")
    st = _read(d / "status.json")
    if pf is None or (st is None and not (d / "case.json").is_file()):
        return None
    case = case_meta.display(case_meta.load(d), d.name)
    res = _read(d / "result.json")
    tier = (res or {}).get("triage", {}).get("tier")
    state = "done" if res else ((st or {}).get("state") or ("rejected" if not pf.get("accepted") else "uploaded"))
    if not res:
        state = _live(d.name, {"state": state})["state"]
    return {"job_id": d.name, "case": case, "filename": pf.get("filename"), "state": state, "tier": tier,
            "tier_label": plain.TIERS[tier]["label"] if tier else None,
            "has_report": (d / "report.pdf").is_file(), "created": case.get("created") or d.name[:15]}


@app.get("/api/cases")
def api_cases() -> dict[str, Any]:
    rows = [r for d in sorted((p for p in UPLOADS.iterdir() if p.is_dir()), reverse=True) if (r := _summary_row(d))]
    return {"cases": rows}


@app.get("/api/cases/{jid}")
def api_case(jid: str) -> dict[str, Any]:
    d = _job(jid)
    res = _read(d / "result.json")
    report = _read(d / "report_result.json")
    case = case_meta.display(case_meta.load(d), jid)
    out: dict[str, Any] = {"job_id": jid, "case": case, "preflight": _read(d / "preflight.json"),
                           "status": _merged(d), "report": report, "footer": CFG["triage"]["footer"],
                           "tier_note": CFG["triage"]["note"], "video_url": f"/api/cases/{jid}/video"}
    if res:
        tri = res["triage"]
        out.update(tier=tri["tier"], triage=tri, technical={"case": res["case"], "stages": res.get("stages"),
                                                            "pipeline_wall_s": res.get("pipeline_wall_s")},
                   replay_url=f"/api/cases/{jid}/replay.json" if (d / "replay.json").is_file() and tri["tier"] < 3 else None,
                   replay_withheld=tri["tier"] == 3,
                   detections_url=f"/api/cases/{jid}/detections.mp4" if (d / "detections.mp4").is_file() else None,
                   report_pdf=f"/api/cases/{jid}/report.pdf" if (d / "report.pdf").is_file() else None,
                   report_html=f"/api/cases/{jid}/report.html" if (d / "report.html").is_file() else None)
    return out


@app.post("/api/cases/{jid}/report")
def api_make_report(jid: str) -> dict[str, Any]:
    """A case without a report: build it now from the job's own files."""
    d = _job(jid)
    if not (d / "result.json").is_file():
        raise HTTPException(409, "This case has no finished reconstruction.")
    from app.run_job import apply_offline_guard
    apply_offline_guard()
    from inertis.report.enrich import run
    return run(d)


@app.get("/api/cases/{jid}/video")
def api_video(jid: str) -> FileResponse:
    d = _job(jid)
    p = next(d.glob("upload_*.mp4"), None)
    if p is None:
        raise HTTPException(404, "no video")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/cases/{jid}/detections.mp4")
def api_det(jid: str) -> FileResponse:
    return FileResponse(_inside(_job(jid), "detections.mp4"), media_type="video/mp4")


@app.get("/api/cases/{jid}/replay.json")
def api_replay(jid: str) -> JSONResponse:
    d = _job(jid)
    res = _read(d / "result.json")
    if not res or res["triage"]["tier"] == 3:
        raise HTTPException(403, "3D reconstruction withheld (NOT RECONSTRUCTED)")
    rep = _read(_inside(d, "replay.json"))
    rep["_texture_url"] = f"/api/cases/{jid}/ground_texture.png"
    return JSONResponse(rep)


@app.get("/api/cases/{jid}/ground_texture.png")
def api_tex(jid: str) -> FileResponse:
    return FileResponse(_inside(_job(jid), "ground_texture.png"), media_type="image/png")


@app.get("/api/cases/{jid}/report_files/{rel:path}")
def api_report_file(jid: str, rel: str) -> FileResponse:
    return FileResponse(_inside(_job(jid) / "report_files", rel))


@app.get("/api/cases/{jid}/report.pdf")
def api_pdf(jid: str) -> FileResponse:
    d = _job(jid)
    case = case_meta.display(case_meta.load(d), jid)
    safe = "".join(c if c.isalnum() or c in "-_ " else "_" for c in case["case_name"]).strip() or jid
    return FileResponse(_inside(d, "report.pdf"), media_type="application/pdf",
                        headers={"Content-Disposition": f'inline; filename="{safe} report.pdf"'})


@app.get("/api/cases/{jid}/report.html")
def api_html(jid: str) -> FileResponse:
    return FileResponse(_inside(_job(jid), "report.html"), media_type="text/html")


# ------------------------------------------------------------------------------------------------ viewer extras and overview
def _replay(jid: str) -> dict[str, Any] | None:
    """The case's replay: nothing for a NOT RECONSTRUCTED case."""
    d = _job(jid)
    res = _read(d / "result.json")
    if not res or res["triage"]["tier"] == 3:
        return None
    return _read(d / "replay.json")


@app.get("/api/cases/{jid}/display.json")
def api_display(jid: str) -> dict[str, Any]:
    rep = _replay(jid)
    if rep is None:
        raise HTTPException(403, "3D reconstruction withheld (NOT RECONSTRUCTED)")
    sc = display_cfg()["scene_context"]
    has = bool(rep.get("camera")) and scene_context.cache_path(str(rep.get("clip_id") or "x")).is_file()
    return {"fleet": fleet.plan(rep, _read(_job(jid) / "report_files" / "identity.json")),
            "scene_context": {"available": has, "label": sc["label"], "default_on": sc["default_on"]}}


@app.get("/api/cases/{jid}/scene/{name}")
def api_scene(jid: str, name: str) -> Any:
    """scene.json builds the context once (cached MoGe-2 points only, no model run), the other names are its files."""
    if name not in ("scene.json", "scene.bin", "background.jpg", "ground.png"):
        raise HTTPException(404, "file not found")
    rep = _replay(jid)
    if rep is None:
        raise HTTPException(403, "3D reconstruction withheld (NOT RECONSTRUCTED)")
    d = _job(jid)
    if name == "scene.json":
        doc = scene_context.get_or_build(d, rep)
        if doc is None:
            raise HTTPException(404, "no scene context for this case")
        return doc
    return FileResponse(_inside(d / "scene", name))


def _overview(export: bool) -> str:
    doc = overview.collect(UPLOADS, float(CFG["triage"]["speed_plausibility_max_mps"]))
    return overview.page(doc, export=export, generated=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))


@app.get("/overview")
def overview_page() -> HTMLResponse:
    return HTMLResponse(_overview(False))


@app.get("/api/overview.html")
def overview_export() -> HTMLResponse:
    """The same page as one self-contained file: no link, no script, no picture, no request."""
    return HTMLResponse(_overview(True), headers={"Content-Disposition": f'attachment; filename="{overview.export_name()}"'})


STATIC.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
