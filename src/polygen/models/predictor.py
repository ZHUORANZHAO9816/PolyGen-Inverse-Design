"""Separate RandomForest oracles; per-property missing-label support."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from polygen.common import PROPERTIES, config, write_json, read_json, digest
from polygen.chemistry.features import features, canonical
from polygen.data.processing import read_frame


def train_predictors(config_path):
    cfg = config(config_path) if not isinstance(config_path, dict) else config_path
    frames = {s: read_frame(cfg["data"][s]) for s in ["train", "valid", "test"]}
    keys = {s: set(d.smiles.map(canonical)) for s, d in frames.items()}
    if keys["train"] & (keys["valid"] | keys["test"]) or keys["valid"] & keys["test"]:
        raise ValueError("Oracle train/valid/test structure leakage")
    xs = {s: np.stack([features(sm) for sm in df.smiles]) for s, df in frames.items()}
    output = Path(cfg.get("output", "checkpoints/property_predictors"))
    output.mkdir(parents=True, exist_ok=True)
    metrics, eligible = [], []
    for p in PROPERTIES:
        masks = {s: df[p].notna().to_numpy() for s, df in frames.items()}
        if masks["train"].sum() < 20 or masks["valid"].sum() < 5:
            continue
        model = RandomForestRegressor(n_estimators=cfg.get("n_estimators", 150),
            min_samples_leaf=1, max_features=1., n_jobs=4, random_state=cfg.get("seed", 42))
        model.fit(xs["train"][masks["train"]], frames["train"].loc[masks["train"], p])
        passes = False
        for s in ["valid", "test"]:
            y = frames[s].loc[masks[s], p].to_numpy()
            if not len(y):
                continue
            pred = model.predict(xs[s][masks[s]])
            r2 = float(r2_score(y, pred)) if len(y) > 1 else float("nan")
            metrics.append({"property": p, "split": s, "n": len(y),
                "MAE": float(mean_absolute_error(y, pred)), "RMSE": float(np.sqrt(mean_squared_error(y, pred))), "R2": r2})
            if s == "valid":
                passes = np.isfinite(r2) and r2 > 0
        joblib.dump(model, output / f"{p}.joblib")
        if passes:
            eligible.append(p)
    result = pd.DataFrame(metrics)
    table = Path(cfg.get("metrics", "results/tables/property_prediction.csv"))
    table.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(table, index=False)
    write_json(output / "manifest.json", {"eligible_properties": eligible,
        "seed": cfg.get("seed", 42), "train_sha256": digest(cfg["data"]["train"]),
        "train_smiles": sorted(keys["train"]), "test_smiles": sorted(keys["test"]),
        "features": "10 RDKit descriptors + 512-bit radius-2 Morgan; float32",
        "gate": "Validation R2 > 0 only. Test scores are descriptive."})
    print(result.to_string(index=False), flush=True)
    if not eligible:
        raise RuntimeError("Gate 5 failed: no independent oracle with R2 > 0")
    print("Gate 5 PASS; eligible properties:", eligible, flush=True)
    return result


class PropertyOracle:
    def __init__(self, directory="checkpoints/property_predictors"):
        self.directory = Path(directory)
        self.manifest = read_json(self.directory / "manifest.json")
        self.eligible = self.manifest["eligible_properties"]
        self.models = {}

    def predict(self, strings, properties):
        if set(properties) - set(self.eligible):
            raise ValueError(f"Oracle gate rejected properties: {set(properties)-set(self.eligible)}")
        if not strings:
            return {p: np.array([]) for p in properties}
        x = np.stack([features(s) for s in strings])
        result = {}
        for p in properties:
            if p not in self.models:
                self.models[p] = joblib.load(self.directory / f"{p}.joblib")
            result[p] = self.models[p].predict(x)
        return result
