"""Uploads-only detector runtime switch (app/run_job.upload_backend): off by default, refused unless the
comparison gate file chose exactly that backend, never touches the benchmark config files."""
import json

import pytest

from app import pipeline_job as run_job


def _setup(tmp_path, backend, gate):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "app.yaml").write_text(
        "upload_detector:\n  backend: %s\n  gate_file: gate.json\n  weights:\n    onnx: m.onnx\n    openvino: ov\n" % backend)
    (tmp_path / "m.onnx").write_bytes(b"x")
    (tmp_path / "ov").mkdir()
    (tmp_path / "ov" / "a.xml").write_text("<x/>")
    if gate is not None:
        (tmp_path / "gate.json").write_text(json.dumps(gate))


def test_default_pytorch_is_off(tmp_path, monkeypatch):
    _setup(tmp_path, "pytorch", None)
    monkeypatch.setattr(run_job, "ROOT", tmp_path)
    assert run_job.upload_backend() is None


@pytest.mark.parametrize("gate", [None, {"chosen_for_uploads": None, "pooled": {"onnx": {"gate_pass": False}}},
                                  {"chosen_for_uploads": "openvino", "pooled": {"onnx": {"gate_pass": True}}}])
def test_refused_without_gate_approval(tmp_path, monkeypatch, gate):
    _setup(tmp_path, "onnx", gate)
    monkeypatch.setattr(run_job, "ROOT", tmp_path)
    with pytest.raises(RuntimeError):
        run_job.upload_backend()


def test_applied_with_gate_approval(tmp_path, monkeypatch):
    _setup(tmp_path, "onnx", {"chosen_for_uploads": "onnx", "pooled": {"onnx": {"gate_pass": True}}})
    monkeypatch.setattr(run_job, "ROOT", tmp_path)
    assert run_job.upload_backend() == {"backend": "onnx", "weights": "m.onnx", "gate_file": "gate.json"}
