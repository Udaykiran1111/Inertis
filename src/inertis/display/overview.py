"""descriptive overview of the finished cases on this computer, as one self-contained HTML page.

Read from each case folder: case name and date, quality tier, pre-impact speed range per vehicle, closing-speed range,
quality flags. Nothing is pooled into a rate, score, trend or prediction. Not shown, on purpose: the crash type (it is
unreliable), any picture or frame, any fault or liability. A case whose video cannot be read is left out. A NOT RECONSTRUCTED case shows no speed.
"""
from __future__ import annotations

import datetime
import html
import pathlib
from typing import Any

from inertis.report import case_meta, plain, summary, vehicles
from inertis.report.common import read_json, sha256_file
from inertis.display.common import display_cfg

HIDDEN = "hidden: the range goes above the review limit"
NA = "not available"


def _no_video(d: pathlib.Path) -> bool:
    """True when the case has no readable video file: it is left out of the page."""
    v = next(d.glob("upload_*.mp4"), None)
    try:
        return v is None or v.stat().st_size == 0
    except OSError:
        return True


def closing(case: dict[str, Any], lim_mps: float) -> dict[str, Any]:
    s9 = case.get("stage9") or {}
    s = next((s for s in s9.get("speeds") or [] if s.get("quantity") == "closing"), None)
    if s is not None and (s.get("implausible_hidden") or (s.get("hi") is not None and float(s["hi"]) > lim_mps)):
        return {"text": HIDDEN, "lo_kmh": None, "hi_kmh": None, "estimated": False}
    if s is None or s.get("lo") is None or s.get("hi") is None:
        return {"text": NA, "lo_kmh": None, "hi_kmh": None, "estimated": False}
    return {"text": plain.speed_range(s["lo"], s["hi"]), "lo_kmh": round(plain.kmh(s["lo"]), 1),
            "hi_kmh": round(plain.kmh(s["hi"]), 1), "estimated": s9.get("status") == "estimated" or s.get("kind") == "estimated"}


def row(d: pathlib.Path, lim_mps: float) -> dict[str, Any] | None:
    """One finished case, or None when it has no result."""
    if not (d / "result.json").is_file():
        return None
    res = read_json(d / "result.json")
    tri, case = res["triage"], case_meta.display(case_meta.load(d), d.name)
    tier = int(tri["tier"])
    rep = read_json(d / "replay.json") if (d / "replay.json").is_file() and tier < 3 else None
    ident = read_json(d / "report_files/identity.json") if (d / "report_files/identity.json").is_file() else {
        "vehicles": vehicles.name_vehicles(rep, None) if rep else []}
    s = summary.build(res, rep, ident, lim_mps)          # the same rules as the case page (withheld and hidden numbers)
    when = case.get("incident_date") or ""
    made = (case.get("created") or f"{d.name[:4]}-{d.name[4:6]}-{d.name[6:8]}")[:10]
    return {"job_id": d.name, "name": case["case_name"], "incident_date": when, "processed_date": made, "tier": tier,
            "tier_label": s["tier"]["label"],
            "pre": [{"vehicle": r["name"], **r["pre"]} for r in s["speeds"]],
            "closing": closing(res["case"], lim_mps) if s["reconstructed"] else None,
            "flags": list(dict.fromkeys([*s["reasons"], *s["flag_notes"]]))}


def collect(uploads: pathlib.Path, lim_mps: float) -> dict[str, Any]:
    cfg = display_cfg()["overview"]
    rows, left_out, videos = [], 0, set()
    for d in sorted((p for p in uploads.iterdir() if p.is_dir()), reverse=True) if uploads.is_dir() else []:
        if not (d / "result.json").is_file():
            continue
        if _no_video(d):
            left_out += 1
            continue
        rows.append(row(d, lim_mps))
        videos.add(sha256_file(next(d.glob("upload_*.mp4"))))        # the same video processed twice is not two events
    return {"title": cfg["title"], "statement": cfg["statement"], "n_cases": len(rows), "n_videos": len(videos), "n_left_out": left_out,
            "small_sample": cfg["small_sample"].format(n=len(rows), videos=len(videos)),
            "left_out_note": cfg["excluded_note"].format(n=left_out) if left_out else "",
            "tiers": [{"tier": t, "label": plain.TIERS[t]["label"], "n": sum(r["tier"] == t for r in rows)} for t in (1, 2, 3)],
            "cases": rows}


def export_name(today: datetime.date | None = None) -> str:
    return display_cfg()["overview"]["export_name"].format(date=(today or datetime.date.today()).isoformat())


CSS = """
:root{--bg:#121214;--card:#1b1b1f;--line:#34343b;--text:#f4f4f5;--muted:#a6a6b0;--t1:#4ade80;--t2:#fbbf24;--t3:#f87171}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 Inter,system-ui,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 48px}h1{font-size:30px;margin:0 0 4px}
.muted{color:var(--muted)}.statement{font-weight:600;margin:0 0 18px}a{color:inherit}
.bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:22px}
.btn{display:inline-block;padding:8px 16px;border:1px solid var(--line);border-radius:999px;text-decoration:none;font-weight:600}
.counts{display:flex;flex-wrap:wrap;gap:12px;margin:0 0 18px;padding:0;list-style:none}
.counts li{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:12px 18px;min-width:150px}
.counts b{display:block;font-size:26px;line-height:1.2}
.warn{background:#2a2212;border:1px solid #6b5316;border-radius:12px;padding:12px 16px;margin:0 0 18px}
.wrap{overflow-x:auto;border:1px solid var(--line);border-radius:14px}table{border-collapse:collapse;width:100%;background:var(--card)}
th,td{text-align:left;vertical-align:top;padding:11px 14px;border-bottom:1px solid var(--line)}tr:last-child td{border-bottom:0}
th{font-size:12px;color:var(--muted);font-weight:600}td.num{white-space:nowrap}ul{margin:0;padding-left:17px}
.t1{color:var(--t1)}.t2{color:var(--t2)}.t3{color:var(--t3)}.tier{font-weight:700;white-space:nowrap}
.est{font-size:11px;font-weight:700;color:var(--t2);margin-left:6px}
@media print{:root{--bg:#fff;--card:#fff;--line:#bbb;--text:#111;--muted:#555;--t1:#15803d;--t2:#92400e;--t3:#b91c1c}.warn{background:#fff}.btn{display:none}}
"""


def page(doc: dict[str, Any], *, export: bool, generated: str) -> str:
    """The same page for the app (export=False: links to the cases) and for the offline file (export=True: no link at all)."""
    e = html.escape

    def speed(s: dict[str, Any] | None) -> str:
        if s is None:
            return '<span class="muted">not given (not reconstructed)</span>'
        shown = e(s["text"]) if s["lo_kmh"] is not None else f'<span class="muted">{e(s["text"])}</span>'
        return shown + ('<span class="est">ESTIMATED</span>' if s["estimated"] and s["lo_kmh"] is not None else "")
    body = []
    for r in doc["cases"]:
        name = e(r["name"]) if export else f'<a href="/app#/case/{e(r["job_id"])}/summary">{e(r["name"])}</a>'
        date = (e(r["incident_date"]) if r["incident_date"] else '<span class="muted">not given</span>')
        pre = "<br>".join(f'{e(p["vehicle"])}: {speed(p)}' for p in r["pre"]) or speed(None)
        flags = "<ul>" + "".join(f"<li>{e(f)}</li>" for f in r["flags"]) + "</ul>" if r["flags"] else '<span class="muted">none</span>'
        body.append(f'<tr><td>{name}</td><td class="num">{date}<br><span class="muted">processed {e(r["processed_date"])}</span></td>'
                    f'<td class="tier t{r["tier"]}">{e(r["tier_label"])}</td><td class="num">{pre}</td><td class="num">{speed(r["closing"])}</td><td>{flags}</td></tr>')
    table = ('<div class="wrap"><table><thead><tr><th>Case</th><th>Incident date</th><th>Quality</th><th>Speed before impact (range)</th>'
             f'<th>Closing speed (range)</th><th>Flags</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>'
             if body else '<p class="muted">No finished cases yet.</p>')
    counts = f'<li><b>{doc["n_cases"]}</b>finished cases</li><li><b>{doc["n_videos"]}</b>different videos</li>' + "".join(
        f'<li><b class="t{t["tier"]}">{t["n"]}</b>{e(t["label"].capitalize())}</li>' for t in doc["tiers"])
    nav = "" if export else ('<div><a class="btn" href="/app#/cases">Back to cases</a> '
                             '<a class="btn" href="/api/overview.html" download>Export as HTML file</a></div>')
    left = f'<p class="muted">{e(doc["left_out_note"])}</p>' if doc["left_out_note"] else ""
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Inertis: {e(doc["title"].lower())}</title><link rel="icon" href="data:,"><style>{CSS}</style></head>
<body><main>
<div class="bar"><div><h1>{e(doc["title"])}</h1><p class="statement">{e(doc["statement"])}</p></div>{nav}</div>
<ul class="counts">{counts}</ul>
<p class="warn">{e(doc["small_sample"])}</p>
{table}
{left}<p class="muted">Every speed is a range estimated from one video. Generated {e(generated)} on this computer.</p>
</main></body></html>
"""
