"""child process for one upload job. Usage: python -m app.run_job <job_dir>

1. Offline guard: Hugging Face / transformers / ultralytics offline switches, and every proxy variable pointed at
   a closed local port, so any stray outgoing HTTP call by a library fails at once instead of leaving the computer.
   (Found: the pipeline's MoGe-2 load made an online check and the upstream repo had moved; with the
   guard the pinned, already cached weights are used.) Set before any pipeline import.
2. The upload job, unchanged: app.pipeline_job.main (the full-clip pipeline).
3. report step: inertis.report.enrich (vehicle names, thumbnails, colours, diagrams, HTML + PDF report). Its own
   progress file report_status.json; a failure here never changes the pipeline result.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time
import traceback

OFFLINE_ENV = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
               "HF_HUB_DISABLE_TELEMETRY": "1", "YOLO_OFFLINE": "1", "DO_NOT_TRACK": "1",
               "HTTP_PROXY": "http://127.0.0.1:9", "HTTPS_PROXY": "http://127.0.0.1:9", "ALL_PROXY": "http://127.0.0.1:9",
               "http_proxy": "http://127.0.0.1:9", "https_proxy": "http://127.0.0.1:9", "all_proxy": "http://127.0.0.1:9",
               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}


def apply_offline_guard() -> None:
    os.environ.update(OFFLINE_ENV)


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _write(d: pathlib.Path, doc: dict) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from inertis.report.common import write_json
    write_json(d / "report_status.json", doc)


def main(job_dir: str) -> int:
    apply_offline_guard()
    d = pathlib.Path(job_dir).resolve()
    sys.path.insert(0, str(ROOT / "src"))
    _write(d, {"state": "waiting", "offline_guard": sorted(OFFLINE_ENV)})
    from app.pipeline_job import main as pipeline_main
    rc = pipeline_main(str(d))
    if not (d / "result.json").is_file():
        _write(d, {"state": "skipped", "reason": "pipeline did not finish (see status.json)", "offline_guard": sorted(OFFLINE_ENV)})
        return rc
    t0 = time.time()
    _write(d, {"state": "running", "started_unix": t0, "offline_guard": sorted(OFFLINE_ENV)})
    try:
        from inertis.report.enrich import run as enrich
        info = enrich(d)
        _write(d, {"state": "done", "elapsed_s": round(time.time() - t0, 2), "started_unix": t0, **info,
                   "offline_guard": sorted(OFFLINE_ENV)})
    except Exception as e:  # noqa: BLE001  report step never fails the reconstruction
        _write(d, {"state": "error", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:],
                   "elapsed_s": round(time.time() - t0, 2), "offline_guard": sorted(OFFLINE_ENV)})
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
