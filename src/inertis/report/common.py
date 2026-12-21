"""Shared helpers: config, paths, hashing."""
from __future__ import annotations

import functools
import hashlib
import json
import pathlib
from typing import Any

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[3]
CFG_PATH = ROOT / "config" / "report.yaml"


@functools.lru_cache(maxsize=1)
def report_cfg() -> dict[str, Any]:
    return yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def config_hash(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """sha256 over the listed config files (path + bytes, in list order); per-file hashes for the appendix."""
    cfg = cfg or report_cfg()
    h = hashlib.sha256()
    files = []
    for rel in cfg["report"]["config_files"]:
        p = ROOT / rel
        b = p.read_bytes() if p.is_file() else b""
        h.update(rel.encode() + b"\0" + b)
        files.append({"path": rel, "sha256": hashlib.sha256(b).hexdigest() if b else None})
    return {"sha256": h.hexdigest(), "files": files}


def read_json(p: pathlib.Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: pathlib.Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    tmp.replace(p)
