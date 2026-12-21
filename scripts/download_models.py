"""Download the public MoGe-2 model once, before the first run. Usage: python scripts/download_models.py

The app blocks network access while it processes a video, so this model must already be on the computer. About 1.3 GB, saved in the
Hugging Face cache (the folder in HF_HOME if you set it). The detector weights and the ranker file come from the team instead.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from inertis.config import load_pipeline_config  # noqa: E402
from inertis.geometry.auto_calib import MOGE_REVISION  # noqa: E402

SHA256 = "280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01"      # the file this project was tested with


def main() -> int:
    from huggingface_hub import hf_hub_download
    repo = load_pipeline_config()["calibration_auto"]["moge_model"]
    print(f"Getting {repo} (about 1.3 GB on the first run)...", flush=True)
    p = hf_hub_download(repo_id=repo, repo_type="model", filename="model.pt", revision=MOGE_REVISION)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != SHA256:
        print(f"WARNING: {p}\nis not the version this project was tested with. Results may differ.")
        return 1
    print(f"OK: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
