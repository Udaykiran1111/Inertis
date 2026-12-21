"""Case details entered on upload (). Stored as <job>/case.json; shown on the report cover, the viewer header
and the case list. Values are plain text: validated and length-limited here, HTML-escaped wherever they are shown."""
from __future__ import annotations

import datetime
import pathlib
import re
from typing import Any

from inertis.report.common import read_json, report_cfg, write_json

CASE_FILE = "case.json"
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class CaseError(ValueError):
    pass


def normalise(form: dict[str, Any], now: datetime.datetime | None = None) -> dict[str, Any]:
    """Form fields -> case dict. Raises CaseError (message for the user) if a required field is missing or invalid."""
    fields = report_cfg()["case_fields"]
    out: dict[str, Any] = {}
    for key, spec in fields.items():
        raw = form.get(key)
        val = "" if raw is None else _CTRL.sub("", str(raw)).strip()
        if key != "notes":
            val = " ".join(val.split())
        if len(val) > int(spec["max_len"]):
            raise CaseError(f"{spec['label']} is too long (at most {spec['max_len']} characters).")
        if spec.get("required") and not val:
            raise CaseError(f"{spec['label']} is required.")
        out[key] = val
    if out.get("incident_date"):
        try:
            datetime.date.fromisoformat(out["incident_date"])
        except ValueError:
            raise CaseError("Incident date must be a date (YYYY-MM-DD).") from None
    out["created"] = (now or datetime.datetime.now()).isoformat(timespec="seconds")
    return out


def save(job_dir: pathlib.Path, case: dict[str, Any]) -> None:
    write_json(job_dir / CASE_FILE, case)


def load(job_dir: pathlib.Path) -> dict[str, Any] | None:
    p = job_dir / CASE_FILE
    return read_json(p) if p.is_file() else None


def display(case: dict[str, Any] | None, job_id: str) -> dict[str, Any]:
    """Case dict for display; uploads made before have no case.json and get a neutral title."""
    if case and case.get("case_name"):
        return {**case, "legacy": False}
    when = job_id[:8]
    date = f"{when[:4]}-{when[4:6]}-{when[6:]}" if when.isdigit() else job_id
    return {"case_name": f"Untitled upload ({date})", "case_number": "", "investigator": "", "location": "",
            "incident_date": "", "notes": "", "created": None, "legacy": True}
