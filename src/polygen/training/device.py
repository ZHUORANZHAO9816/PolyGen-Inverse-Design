"""Explicit MPS/CPU selection and an executable environment diagnostic."""

from __future__ import annotations

import importlib
import importlib.metadata
import platform
import sys
from datetime import datetime, timezone

import torch


DEPENDENCIES = {
    "torch": "torch",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "matplotlib": "matplotlib",
    "PyYAML": "yaml",
    "tqdm": "tqdm",
    "rdkit": "rdkit",
    "xgboost": "xgboost",
    "pytest": "pytest",
}


def select_device(requested: str = "auto") -> tuple[torch.device, str | None]:
    """Prefer MPS; record why CPU is selected without hiding MPS errors."""
    if requested not in {"auto", "mps", "cpu"}:
        raise ValueError(f"Unsupported device: {requested}")
    if requested == "cpu":
        return torch.device("cpu"), "CPU explicitly requested."
    if torch.backends.mps.is_available():
        return torch.device("mps"), None
    reason = (
        "PyTorch was not built with MPS support."
        if not torch.backends.mps.is_built()
        else "PyTorch includes MPS, but the current process cannot access an MPS device. "
        "Check macOS, Apple GPU availability, and process sandbox restrictions."
    )
    if requested == "mps":
        raise RuntimeError(reason)
    return torch.device("cpu"), reason


def check_environment(requested: str = "auto") -> dict:
    """Import every Phase 0 dependency and exercise a float32 matrix multiply."""
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("DEVELOPMENT_M2.md requires Python 3.11.")
    versions = {}
    for distribution, module in DEPENDENCIES.items():
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)

    device, reason = select_device(requested)
    torch.manual_seed(42)
    with torch.no_grad():
        x = torch.randn(1000, 1000, dtype=torch.float32, device=device)
        y = x @ x
        if device.type == "mps":
            torch.mps.synchronize()
        if not torch.isfinite(y).all().item():
            raise RuntimeError("Device matrix multiplication returned non-finite values.")

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": versions,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "device": device.type,
        "cpu_reason": reason,
        "tensor_shape": list(y.shape),
        "tensor_dtype": str(y.dtype),
        "tensor_finite": True,
    }
