import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from polygen.training.device import select_device


def test_python_version():
    assert sys.version_info[:2] == (3, 11)


def test_prefers_mps(monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    device, reason = select_device()
    assert device.type == "mps"
    assert reason is None


@pytest.mark.parametrize("built", [False, True])
def test_cpu_fallback_records_reason(monkeypatch, built):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_built", lambda: built)
    device, reason = select_device()
    assert device.type == "cpu"
    assert reason
    with pytest.raises(RuntimeError, match="MPS"):
        select_device("mps")


def test_explicit_cpu():
    assert select_device("cpu")[0].type == "cpu"


def test_rejects_unsupported_device():
    with pytest.raises(ValueError, match="Unsupported device"):
        select_device("cuda")


def test_actual_device_backward():
    device, _ = select_device()
    x = torch.ones(4, 4, dtype=torch.float32, device=device, requires_grad=True)
    loss = (x @ x).sum()
    loss.backward()
    assert loss.item() == 64.0
    assert torch.allclose(x.grad.cpu(), torch.full((4, 4), 8.0))


def test_check_device_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    report = tmp_path / "environment.json"
    result = subprocess.run(
        [sys.executable, str(root / "scripts/check_device.py"), "--output", str(report)],
        check=True, capture_output=True, text=True, cwd=root, timeout=120,
    )
    data = json.loads(report.read_text())
    assert "imports ok" in result.stdout
    assert data["tensor_shape"] == [1000, 1000]
    assert data["tensor_finite"] is True
    assert data["tensor_dtype"] == "torch.float32"
    assert data["device"] == ("mps" if data["mps_available"] else "cpu")
    assert len(data["dependencies"]) == 10
    if data["device"] == "cpu":
        assert data["cpu_reason"]
