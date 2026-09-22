"""Hold out one of nine property regions, excluding complete structure groups."""
from pathlib import Path
import numpy as np
import pandas as pd
from polygen.common import PROPERTIES, write_json, read_json, digest
from polygen.data.processing import read_frame, split_frame
from polygen.chemistry.features import canonical


def regions(frame, a, b, boundaries):
    result = []
    for p in [a, b]:
        low, high = boundaries[p]
        x = frame[p]
        result.append(pd.Series(np.where(x <= low, "low", np.where(x >= high, "high", "middle")), index=frame.index).where(x.notna(), "missing"))
    return result[0] + "-" + result[1]


def make_ood(input="data/toy/toy_polymers.csv", output="data/processed/ood", property_a="Tg", property_b="Density", holdout="high-low", seed=42):
    if property_a == property_b or set([property_a, property_b])-set(PROPERTIES):
        raise ValueError("Choose two different known properties")
    if holdout not in {f"{a}-{b}" for a in ["low", "middle", "high"] for b in ["low", "middle", "high"]}:
        raise ValueError("Holdout must be one of nine low/middle/high regions")
    df = read_frame(input)
    keys = df.smiles.map(canonical)
    if keys.isna().any():
        raise ValueError("Invalid structure in OOD source")
    boundaries = {p: df[p].quantile([1/3, 2/3]).tolist() for p in [property_a, property_b]}
    if any(not np.isfinite(v).all() or v[0] >= v[1] for v in boundaries.values()):
        raise ValueError("Insufficient variation for three regions")
    labels = regions(df, property_a, property_b, boundaries)
    held_keys = set(keys[labels == holdout])
    if len(held_keys) < 5:
        raise ValueError(f"Holdout has only {len(held_keys)} unique polymers; choose a populated region")
    # Remove all repeats of held-out structures, including rows with missing labels.
    held = df.loc[keys.isin(held_keys)].reset_index(drop=True)
    remaining = df.loc[~keys.isin(held_keys)].reset_index(drop=True)
    parts = split_frame(remaining, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, part in parts.items():
        part.to_csv(output / ("test_id.csv" if name == "test" else f"{name}.csv"), index=False)
    held.to_csv(output / "test_ood.csv", index=False)
    labels.value_counts().rename_axis("region").to_csv(output / "region_counts.csv")
    write_json(output / "ood_manifest.json", {"property_a": property_a, "property_b": property_b,
        "holdout": holdout, "boundaries": boundaries, "seed": seed, "source": str(input),
        "source_sha256": digest(input), "threshold_policy": "Dataset quantiles define the split only; scalers are fit on train only.",
        "counts": {**{k: len(v) for k, v in parts.items()}, "test_ood": len(held)}})
    return check_ood(output)


def check_ood(directory="data/processed/ood"):
    root = Path(directory)
    meta = read_json(root / "ood_manifest.json")
    frames = {n: read_frame(root / f"{n}.csv") for n in ["train", "valid", "test_id", "test_ood"]}
    keys = {n: set(f.smiles.map(canonical)) for n, f in frames.items()}
    if any(None in k for k in keys.values()):
        raise ValueError("Invalid polymer in split")
    overlap = sum(len(keys[a] & keys[b]) for i, a in enumerate(keys) for b in list(keys)[i+1:])
    forbidden_rows = sum(int((regions(frames[n], meta["property_a"], meta["property_b"], meta["boundaries"]) == meta["holdout"]).sum()) for n in ["train", "valid", "test_id"])
    if overlap or forbidden_rows:
        raise ValueError(f"OOD leakage: overlap={overlap}, forbidden region rows={forbidden_rows}")
    report = {"OOD_overlap": overlap, "forbidden_region_rows": forbidden_rows, "passed": True}
    write_json(root / "leakage_check.json", report)
    print("OOD overlap = 0; forbidden region rows = 0", flush=True)
    return report
