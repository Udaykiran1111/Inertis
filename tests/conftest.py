"""Shared fixtures: a synthetic clip with a moving square whose x encodes the frame index."""
import pathlib

import cv2
import numpy as np
import pytest

W, H, SQ, STEP = 320, 240, 24, 4


def square_x(i: int) -> int:
    return 10 + STEP * i


def decode_frame_index(frame: np.ndarray) -> int:
    """Recover the frame index from the square's left edge."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    xs = np.flatnonzero((gray > 128).sum(axis=0) > SQ // 2)
    return int(round((xs.min() - 10) / STEP))


def make_clip(path: pathlib.Path, n: int = 40, fps: float = 20.0) -> pathlib.Path:
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    assert w.isOpened()
    for i in range(n):
        img = np.zeros((H, W, 3), np.uint8)
        x = square_x(i)
        img[100:100 + SQ, x:x + SQ] = 255
        w.write(img)
    w.release()
    return path


@pytest.fixture(scope="session")
def synth_clip(tmp_path_factory):
    return make_clip(tmp_path_factory.mktemp("clips") / "square.mp4")


@pytest.fixture(scope="session")
def cfg():
    from inertis.config import load_pipeline_config
    return load_pipeline_config()
