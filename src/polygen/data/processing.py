"""Canonical-group splitting, missing-label masks, and train-only scaling."""
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit.Chem import Descriptors

from polygen.common import PROPERTIES, write_json, digest
from polygen.chemistry.features import canonical, polymer_mol


def read_frame(path, require_labels=False):
    df = pd.read_csv(path).rename(columns={"SMILES": "smiles"})
    if "smiles" not in df:
        raise ValueError("CSV must contain smiles or SMILES")
    if df.smiles.isna().any():
        raise ValueError("Missing SMILES")
    for p in PROPERTIES:
        if p not in df:
            if require_labels:
                raise ValueError(f"Missing required column: {p}")
            df[p] = np.nan
        df[p] = pd.to_numeric(df[p], errors="raise")
        if np.isinf(df[p].to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite label in {p}")
    return df[["smiles"] + PROPERTIES]


def split_frame(df, seed=42):
    keys = df.smiles.map(canonical)
    if keys.isna().any():
        raise ValueError("Dataset contains invalid polymer p-SMILES")
    groups = np.array(sorted(keys.unique()))
    if len(groups) < 10:
        raise ValueError("Need at least 10 unique polymers to split")
    np.random.default_rng(seed).shuffle(groups)
    ntrain, nvalid = int(len(groups) * .8), max(1, int(len(groups) * .1))
    sets = [groups[:ntrain], groups[ntrain:ntrain+nvalid], groups[ntrain+nvalid:]]
    return {name: df.loc[keys.isin(part)].reset_index(drop=True)
            for name, part in zip(["train", "valid", "test"], sets)}


def write_splits(df, output, seed=42, source=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    splits = split_frame(df, seed)
    for name, part in splits.items():
        part.to_csv(output / f"{name}.csv", index=False)
    write_json(output / "manifest.json", {
        "seed": seed, "source": str(source), "source_sha256": digest(source) if source else None,
        "split_strategy": "canonical SMILES groups 80/10/10",
        "rows": {k: len(v) for k, v in splits.items()},
        "note": "Canonical graph identity is not a full periodic repeat-unit equivalence test.",
    })
    return splits


def create_toy(output="data/toy/toy_polymers.csv", rows=800, seed=42):
    if rows < 500:
        raise ValueError("Gate 1 requires >=500 rows")
    rng = np.random.default_rng(seed)
    fragments = ["C", "CC", "CCC", "O", "CO", "CCO", "C(C)", "C(CC)",
                 "C(F)", "C(Cl)", "C(=O)O", "c1ccccc1", "NC(=O)"]
    candidates = {}
    for pieces in product(fragments, repeat=3):
        s = "[*]" + "".join(pieces) + "[*]"
        c = canonical(s)
        if c:
            candidates[c] = s
    if rows > len(candidates):
        raise ValueError(f"At most {len(candidates)} unique toy polymers available")
    chosen = rng.choice(sorted(candidates), rows, replace=False)
    records = []
    for c in chosen:
        mol = polymer_mol(c)
        mw = Descriptors.MolWt(mol)
        rings = Descriptors.NumAromaticRings(mol)
        hetero = Descriptors.NumHeteroatoms(mol)
        rot = Descriptors.NumRotatableBonds(mol)
        # Deliberately synthetic, learnable labels: never treat as measurements.
        records.append({"smiles": candidates[c],
            "Tg": 80 + 30*rings + .30*mw - 3*rot + rng.normal(0, 2),
            "FFV": .13 + .007*rot + .012*rings + rng.normal(0, .001),
            "Tc": .12 + .012*hetero + .006*rings + rng.normal(0, .001),
            "Density": .80 + .001*mw + .024*hetero - .007*rot + rng.normal(0, .003),
            "Rg": 4 + .045*mw + .3*rot + rng.normal(0, .08)})
    df = pd.DataFrame(records)
    # Realistic partial labels, with all properties retaining high coverage.
    for p in PROPERTIES:
        df.loc[rng.random(rows) < .04, p] = np.nan
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)
    write_json(Path(output).with_suffix(".metadata.json"), {
        "synthetic": True, "seed": seed, "rows": rows,
        "warning": "Descriptor-derived toy labels, not experimental or simulation properties."})
    write_splits(df, Path(output).parent, seed, output)
    assert len(df) >= 500 and list(df.columns) == ["smiles"] + PROPERTIES
    print(f"Gate 1 PASS: {len(df)} rows, {df.smiles.map(canonical).nunique()} unique polymers", flush=True)
    return df


def audit(path, output="results/tables", prefix="toy"):
    df = read_frame(path)
    keys = df.smiles.map(canonical)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = {"rows": len(df), "unique_smiles": int(df.smiles.nunique()),
        "canonical_unique": int(keys.nunique()), "duplicates": int(keys.duplicated().sum()),
        "invalid": int(keys.isna().sum())}
    records = []
    for p in PROPERTIES:
        values = df[p].dropna()
        records.append({"property": p, **summary, "missing": int(df[p].isna().sum()),
            "coverage": float(df[p].notna().mean()), "mean": values.mean(), "std": values.std(),
            "min": values.min(), "max": values.max()})
    pd.DataFrame(records).to_csv(output / f"{prefix}_audit.csv", index=False)
    mask = df[PROPERTIES].notna().astype(int)
    coverage = mask.T @ mask
    coverage.to_csv(output / "property_coverage.csv")
    pairs = list(combinations(PROPERTIES, 2))
    pair = max(pairs, key=lambda ps: (coverage.loc[ps[0], ps[1]], set(ps) == {"Tg", "Density"}))
    summary["selected_pair"] = list(pair)
    summary["joint_coverage"] = int(coverage.loc[pair[0], pair[1]])
    summary["character_length_percentiles"] = {
        str(q): float(df.smiles.str.len().quantile(q/100)) for q in [50, 90, 95, 99]}
    write_json(output / f"{prefix}_audit.json", summary)
    if summary["invalid"]:
        raise ValueError(f"Gate 2 failed: {summary['invalid']} invalid polymers")
    print("Gate 2 PASS:", summary, flush=True)
    return summary


class PropertyScaler:
    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)

    @classmethod
    def fit(cls, train):
        x = train[PROPERTIES].to_numpy(dtype=np.float32)
        mean = np.array([np.mean(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
        std = np.array([np.std(c[np.isfinite(c)]) if np.isfinite(c).any() else 1 for c in x.T])
        return cls(mean, np.maximum(std, 1e-6))

    def transform(self, values):
        x = np.asarray(values, dtype=np.float32)
        mask = np.isfinite(x)
        return np.where(mask, (x - self.mean)/self.std, 0).astype(np.float32), mask.astype(np.float32)

    def to_dict(self):
        return {"properties": PROPERTIES, "mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data):
        if data["properties"] != PROPERTIES:
            raise ValueError("Scaler property order mismatch")
        return cls(data["mean"], data["std"])
