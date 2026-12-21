"""Local headless Chrome/Edge: print the HTML report to PDF and take screenshots of the 3D viewer.
Offline: a throw-away profile, background networking/sync/updates disabled; pages are served by a temporary HTTP
server bound to 127.0.0.1 (ES modules cannot load from file://). If no browser is installed, callers fall back."""
from __future__ import annotations

import contextlib
import functools
import http.server
import pathlib
import shutil
import subprocess
import tempfile
import threading
from typing import Iterator

from inertis.report.common import ROOT, report_cfg

OFFLINE_FLAGS = ["--headless=new", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
                 "--disable-background-networking", "--disable-sync", "--disable-component-update",
                 "--disable-default-apps", "--disable-domain-reliability", "--metrics-recording-only",
                 "--disable-features=OptimizationHints,MediaRouter,Translate,AutofillServerCommunication",
                 "--no-pings", "--hide-scrollbars", "--mute-audio"]
GL_FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"]


def find_browser() -> str | None:
    for p in report_cfg()["report"]["chrome_paths"]:
        if pathlib.Path(p).is_file():
            return p
    return shutil.which("chrome") or shutil.which("msedge")


def run(args: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    exe = find_browser()
    if exe is None:
        raise FileNotFoundError("no Chrome/Edge found")
    with tempfile.TemporaryDirectory(prefix="inertis_chrome_") as prof:
        return subprocess.run([exe, *OFFLINE_FLAGS, f"--user-data-dir={prof}", *args], capture_output=True,
                              timeout=timeout or float(report_cfg()["report"]["chrome_timeout_s"]))


def print_pdf(html: pathlib.Path, pdf: pathlib.Path) -> pathlib.Path:
    pdf = pdf.resolve()                     # the browser resolves relative paths against its own folder
    pdf.unlink(missing_ok=True)
    run(["--no-pdf-header-footer", f"--print-to-pdf={pdf.as_posix()}", html.resolve().as_uri()])
    if not pdf.is_file() or pdf.stat().st_size < 1000 or not pdf.read_bytes()[:5] == b"%PDF-":
        raise RuntimeError("browser did not write a PDF")
    return pdf


class _Handler(http.server.SimpleHTTPRequestHandler):
    routes: dict[str, pathlib.Path] = {}

    def translate_path(self, path: str) -> str:
        path = path.split("?", 1)[0].split("#", 1)[0]
        for prefix, base in self.routes.items():
            if path.startswith(prefix):
                p = (base / path[len(prefix):]).resolve()
                if base.resolve() in p.parents or p == base.resolve():
                    return str(p)
        return str(ROOT / "__nothing__")

    def log_message(self, *a) -> None:  # quiet
        pass


@contextlib.contextmanager
def local_server(routes: dict[str, pathlib.Path]) -> Iterator[str]:
    """Serve {url prefix: folder} on 127.0.0.1:<free port>; yields the base URL."""
    handler = type("H", (_Handler,), {"routes": routes})
    handler.extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript",
                              ".mjs": "text/javascript", ".glb": "model/gltf-binary", ".json": "application/json"}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def screenshot(url: str, out: pathlib.Path, size: tuple[int, int], budget_ms: int) -> pathlib.Path:
    out = out.resolve()
    out.unlink(missing_ok=True)
    run([*GL_FLAGS, f"--window-size={size[0]},{size[1]}", f"--virtual-time-budget={budget_ms}",
         f"--screenshot={out.as_posix()}", url])
    if not out.is_file():
        raise RuntimeError("browser did not write a screenshot")
    return out
