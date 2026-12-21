"""Which private or downloaded model files are missing on this computer. None of them is part of the repository."""
from __future__ import annotations

import pathlib

from inertis.config import ROOT, load_physics_config, load_pipeline_config


def _moge_cached(repo_id: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    from inertis.geometry.auto_calib import MOGE_REVISION
    return isinstance(try_to_load_from_cache(repo_id, "model.pt", revision=MOGE_REVISION), str)


def missing(root: pathlib.Path = ROOT) -> list[str]:
    """One plain sentence per missing file; an empty list means a video can be processed."""
    cfg, phys = load_pipeline_config(), load_physics_config()
    out = [f"{rel} is missing. Ask the Inertis team for it."
           for rel in (cfg["detector"]["weights"], phys["stage8"]["rank"]["model_path"]) if not (root / rel).is_file()]
    if not _moge_cached(cfg["calibration_auto"]["moge_model"]):
        out.append("The MoGe-2 model is not downloaded. Run scripts\\download_models.py once.")
    return out
