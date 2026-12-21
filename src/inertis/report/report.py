"""Professional case report (), generated automatically for every finished job: report.html (self-contained:
fonts and images embedded) and report.pdf (printed by the local browser; matplotlib fallback when no browser exists).
All figures come from the job's own files; no number is typed here."""
from __future__ import annotations

import base64
import datetime
import pathlib
import textwrap
from typing import Any

from inertis.report import plain
from inertis.report.common import ROOT, report_cfg

FONTS = ROOT / "app" / "static" / "fonts"
BRAND = ROOT / "app" / "static" / "brand"
FONT_FILES = [("Inter", 400, "inter-latin-400-normal.woff2"), ("Inter", 600, "inter-latin-600-normal.woff2"),
              ("Inter", 700, "inter-latin-700-normal.woff2"), ("JetBrains Mono", 400, "jetbrains-mono-latin-400-normal.woff2")]


def data_uri(p: pathlib.Path | None, mime: str) -> str | None:
    if p is None or not p.is_file():
        return None
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


def font_css() -> str:
    out = []
    for fam, w, f in FONT_FILES:
        u = data_uri(FONTS / f, "font/woff2")
        if u:
            out.append(f"@font-face {{ font-family: '{fam}'; font-weight: {w}; font-style: normal; src: url({u}) format('woff2'); }}")
    return "\n".join(out)


def tech_block(result: dict[str, Any], identity: dict[str, Any], replay: dict[str, Any] | None, pre: dict[str, Any],
               thresholds: dict[str, Any], lim_mps: float, images_note: str, motion: dict[str, Any] | None = None) -> dict[str, Any]:
    case = result["case"]
    v4 = case.get("v4") or {}
    s9 = case.get("stage9") or {}
    names = {v["track_id"]: v["name"] for v in identity.get("vehicles", [])}
    speeds = []
    for s in s9.get("speeds") or []:
        hidden = s.get("implausible_hidden") or (s.get("hi") is not None and float(s["hi"]) > lim_mps)
        speeds.append({"name": names.get(s.get("vehicle"), "pair" if s.get("vehicle") is None else f"track {s.get('vehicle')}"),
                       "quantity": s.get("quantity"), "kind": s.get("kind"),
                       "lo": None if s.get("lo") is None else round(float(s["lo"]), 3),
                       "hi": None if s.get("hi") is None else round(float(s["hi"]), 3),
                       "shown": "no (above review limit)" if hidden else ("summary" if s.get("quantity") in ("pre", "post") else "appendix only")})
    from inertis.report.vehicles import load_manifest
    man = load_manifest().get("models", {})
    lic = "; ".join(sorted({f"{m['pack']} by {m['author']} ({m['licence']})" for m in man.values()})) or "procedural bodies only"
    pf = {k: v for k, v in pre.items() if k not in ("camera",)}
    if pre.get("camera"):
        pf["camera"] = pre["camera"].get("verdict")
    return {"v4": {k: v4.get(k) for k in ("status", "pair", "t_range_s", "gate")},
            "stage9_status": s9.get("status"), "triage": result["triage"],
            "flags": list(v4.get("gate_reasons") or []) + list(v4.get("calib_flags") or []) + list(s9.get("flags") or []),
            "speeds": speeds, "stage9_lines": s9.get("lines") or [], "thresholds": {**thresholds, "speed_review_limit_mps": lim_mps},
            "stages": result.get("stages") or [], "pipeline_wall_s": result.get("pipeline_wall_s"),
            "preflight": pf, "identity_rule": identity.get("rule"),
            "vehicles": [v for v in identity.get("vehicles", []) if v.get("role") == "collision"],
            "n_other_tracked": sum(1 for v in identity.get("vehicles", []) if v.get("role") != "collision"),
            "motion": [{"name": names.get(int(k), f"track {k}"), **{kk: vv for kk, vv in v.items() if kk not in ("rel", "abs", "fan_xy")}}
                       for k, v in ((motion or {}).get("vehicles") or {}).items()],
            "friction": (motion or {}).get("friction"), "separation": (motion or {}).get("separation"),
            "model_licences": lic + " (app/static/models/vehicles/LICENSES.md)",
            "config_source": (result.get("config") or "config/final_pipeline.yaml "),
            "replay_provenance": str((replay or {}).get("provenance") or "no replay (not reconstructed)")[:1500],
            "images_note": images_note}


def build_html(ctx: dict[str, Any]) -> str:
    import jinja2
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(pathlib.Path(__file__).parent / "templates")),
                             autoescape=jinja2.select_autoescape(["html", "j2"]), undefined=jinja2.ChainableUndefined)
    return env.get_template("report.html.j2").render(**ctx)


def context(job_id: str, case: dict[str, Any], summary: dict[str, Any], identity: dict[str, Any],
            video: dict[str, Any], images: list[dict[str, Any]], tech: dict[str, Any], cfg_hash: dict[str, Any],
            thumbs: dict[int, pathlib.Path], now: datetime.datetime | None = None) -> dict[str, Any]:
    cfg = report_cfg()
    return {"job_id": job_id, "case": case, "summary": summary, "identity": identity, "video": video,
            "images": [{"src": data_uri(im["path"], "image/png"), "caption": im["caption"]} for im in images
                       if im.get("path") and pathlib.Path(im["path"]).is_file()],
            "thumbs": {k: data_uri(p, "image/png") for k, p in thumbs.items()},
            "tech": tech, "config_hash": cfg_hash, "software_version": cfg["software_version"],
            "disclaimer": cfg["report"]["disclaimer"], "font_css": font_css(),
            "logo_white": data_uri(BRAND / "inertis-wordmark-white.svg", "image/svg+xml"),
            "logo_black": data_uri(BRAND / "inertis-wordmark-black.svg", "image/svg+xml"),
            "generated": (now or datetime.datetime.now()).strftime("%Y-%m-%d %H:%M:%S (local time)")}


def fallback_pdf(ctx: dict[str, Any], pdf: pathlib.Path) -> pathlib.Path:
    """Plain PDF without a browser: cover, summary, images, appendix extract (matplotlib PdfPages)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    def text_page(pp, title, lines):
        fig = plt.figure(figsize=(8.27, 11.69))
        y = 0.94
        fig.text(0.08, y, title, fontsize=16, weight="bold")
        y -= 0.05
        for ln in lines:
            for w in textwrap.wrap(str(ln), 95) or [""]:
                fig.text(0.08, y, w, fontsize=9, family="DejaVu Sans")
                y -= 0.021
                if y < 0.05:
                    pp.savefig(fig)
                    plt.close(fig)
                    fig = plt.figure(figsize=(8.27, 11.69))
                    y = 0.94
        pp.savefig(fig)
        plt.close(fig)
    c, s, v = ctx["case"], ctx["summary"], ctx["video"]
    with PdfPages(pdf, metadata={"Title": f"{c['case_name']}: collision reconstruction report",
                                 "Subject": f"video sha256 {v['sha256']}", "Creator": ctx["software_version"]}) as pp:
        text_page(pp, f"Collision reconstruction report: {c['case_name']}", [
            f"Case number: {c.get('case_number') or 'not given'}", f"Investigator / organisation: {c.get('investigator') or 'not given'}",
            f"Location: {c.get('location') or 'not given'}", f"Incident date: {c.get('incident_date') or 'not given'}",
            f"Report generated: {ctx['generated']}", f"Video file: {v['filename']}", f"Video SHA-256: {v['sha256']}",
            f"Software version: {ctx['software_version']}", f"Configuration hash: {ctx['config_hash']['sha256']}", "",
            f"Quality label: {s['tier']['label']}: {s['tier']['explain']}", *[f"- {r}" for r in s["reasons"]], "",
            f"Result: {s['status']}",
            f"Estimated impact time window: {(s.get('impact') or {}).get('text', 'not available')}",
            f"Point of contact: {(s.get('contact') or {}).get('text', 'not available')}",
            *[f"{r['name']}: before impact {r['pre']['text']}{' (ESTIMATED)' if r['pre']['estimated'] and not r['pre']['hidden'] else ''}; "
              f"after impact {r['post']['text']}{' (ESTIMATED)' if r['post']['estimated'] and not r['post']['hidden'] else ''}"
              for r in s.get("speeds", [])], "", ctx["disclaimer"]])
        for im in ctx.get("_image_paths", []):
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.06, 0.25, 0.88, 0.65])
            ax.imshow(mpimg.imread(str(im["path"])))
            ax.axis("off")
            fig.text(0.06, 0.2, im["caption"], fontsize=9, wrap=True)
            pp.savefig(fig)
            plt.close(fig)
        t = ctx["tech"]
        text_page(pp, "Appendix: technical detail", [f"Stage 8: {t['v4']}", f"Stage 9 mode: {t['stage9_status']}",
                                                     *[f"flag: {f}" for f in t["flags"]], *t["stage9_lines"],
                                                     f"thresholds: {t['thresholds']}", ctx["disclaimer"]])
    return pdf


def write(job_dir: pathlib.Path, ctx: dict[str, Any], image_paths: list[dict[str, Any]]) -> dict[str, Any]:
    html = job_dir / "report.html"
    html.write_text(build_html(ctx), encoding="utf-8")
    pdf = job_dir / "report.pdf"
    try:
        from inertis.report.chrome import print_pdf
        print_pdf(html, pdf)
        how = "browser (headless, offline)"
    except Exception as e:  # noqa: BLE001  no browser or print failed: plain PDF
        fallback_pdf({**ctx, "_image_paths": image_paths}, pdf)
        how = f"matplotlib fallback ({type(e).__name__}: {str(e)[:120]})"
    return {"html": html.name, "pdf": pdf.name, "pdf_method": how, "pdf_bytes": pdf.stat().st_size}


def tier_text(t: int) -> str:
    return plain.TIERS[t]["label"]
