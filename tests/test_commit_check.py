"""The pre-commit check refuses videos, images, weights, archives and big files. Uses a throwaway Git repository."""
from __future__ import annotations

import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def git(d, *a):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=d, capture_output=True, text=True)


@pytest.fixture()
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    git(tmp_path, "init", "-q")
    (tmp_path / ".githooks").mkdir()
    shutil.copy(ROOT / ".githooks/pre-commit", tmp_path / ".githooks/pre-commit")
    git(tmp_path, "config", "core.hooksPath", ".githooks")
    return tmp_path


@pytest.mark.parametrize("name,size", [("a.mp4", 10), ("b.png", 10), ("c.JPG", 10), ("d.pt", 10), ("e.zip", 10), ("big.txt", 11 * 1024 * 1024)])
def test_refused(repo, name, size):
    (repo / name).write_bytes(b"x" * size)
    git(repo, "add", "-f", name)
    assert git(repo, "commit", "-m", "x").returncode != 0
    assert git(repo, "rev-parse", "HEAD").returncode != 0           # nothing was committed


def test_code_is_accepted(repo):
    (repo / "ok.py").write_text("x = 1\n", encoding="utf-8")
    git(repo, "add", "ok.py")
    r = git(repo, "commit", "-m", "x")
    assert r.returncode == 0, r.stderr
