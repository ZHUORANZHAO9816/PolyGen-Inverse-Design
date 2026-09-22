"""Shared reproducibility and artifact helpers."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml

PROPERTIES = ["Tg", "FFV", "Tc", "Density", "Rg"]
TOLERANCES = {"Tg": 20.0, "FFV": 0.03, "Tc": 0.05, "Density": 0.10, "Rg": 2.0}


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
