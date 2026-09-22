"""Public-data acquisition and provenance-preserving preparation."""
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from polygen.common import PROPERTIES, write_json, digest
from polygen.chemistry.features import canonical
from polygen.data.processing import read_frame, write_splits

PI1M_URL = "https://raw.githubusercontent.com/RUIMINMA1996/PI1M/master/PI1M.csv"
KAGGLE_URL = "https://www.kaggle.com/api/v1/competitions/data/download/neurips-open-polymer-prediction-2025/train.csv"
MIRROR_URL = "https://raw.githubusercontent.com/ShivanshHingve2804/Polymer-property-prediction-model/main/train.csv"


def download(url, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "PolyGen-research/0.1"})
    temporary = output.with_suffix(output.suffix + ".part")
    with urllib.request.urlopen(request, timeout=60) as response, open(temporary, "wb") as f:
        shutil.copyfileobj(response, f)
    temporary.replace(output)
    print(f"Downloaded {output.stat().st_size} bytes -> {output}", flush=True)
    return output


def fetch_public():
    root = Path("data/raw")
    root.mkdir(parents=True, exist_ok=True)
    records = []
    pi1m = root / "PI1M.csv"
    if not pi1m.exists():
        download(PI1M_URL, pi1m)
    records.append({"file": str(pi1m), "url": PI1M_URL, "sha256": digest(pi1m),
                    "source": "Author repository", "usage_note": "PI1M README: academic purpose only"})
    prop = root / "properties.csv"
    if not prop.exists() or not (root / "properties.source.json").exists():
        official_error = None
        try:
            payload = root / "kaggle_train.download"
            download(KAGGLE_URL, payload)
            if zipfile.is_zipfile(payload):
                with zipfile.ZipFile(payload) as z:
                    names = [n for n in z.namelist() if Path(n).name == "train.csv"]
                    if len(names) != 1:
                        raise ValueError("Official archive does not contain exactly one train.csv")
                    prop.write_bytes(z.read(names[0]))
            else:
                prop.write_bytes(payload.read_bytes())
            read_frame(prop, require_labels=True)
            source_url, mirror = KAGGLE_URL, False
        except Exception as exc:
            official_error = str(exc)
            print(f"Official Kaggle download unavailable: {official_error}; trying public competition-data mirror", flush=True)
            download(MIRROR_URL, prop)
            read_frame(prop, require_labels=True)
            source_url, mirror = MIRROR_URL, True
        write_json(root / "properties.source.json", {"url": source_url, "mirror": mirror,
            "official_download_error": official_error,
            "official_description": "https://www.kaggle.com/competitions/neurips-open-polymer-prediction-2025/data",
            "license_as_listed_by_kaggle": "MIT", "sha256": digest(prop),
            "provenance_limit": "Public mirror bytes are not independently authenticated against the official download" if mirror else None})
    from polygen.common import read_json
    records.append({"file": str(prop), **read_json(root / "properties.source.json")})
    write_json(root / "sources.json", records)


def prepare_properties(input="data/raw/properties.csv", output="data/processed/real", seed=42):
    df = read_frame(input, require_labels=True)
    before = len(df)
    df["canonical"] = df.smiles.map(canonical)
    bad = df.canonical.isna() | df[PROPERTIES].isna().all(axis=1)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    df.loc[bad].to_csv(root / "rejected.csv", index=False)
    good = df.loc[~bad]
    # Collapse duplicate structure measurements per property before splitting.
    merged = good.groupby("canonical", sort=True)[PROPERTIES].mean().reset_index().rename(columns={"canonical": "smiles"})
    processed = root / "properties.csv"
    merged.to_csv(processed, index=False)
    write_splits(merged, root, seed, input)
    write_json(root / "preparation.json", {"input_rows": before, "invalid_or_unlabeled": int(bad.sum()),
        "duplicate_rows_merged": len(good)-len(merged), "output_rows": len(merged),
        "aggregation": "Mean of available labels for identical canonical structures",
        "synthetic": False, "source_sha256": digest(input),
        "units": {"Tg": "deg C", "FFV": "dimensionless", "Tc": "W/(m K)", "Density": "g/cm^3", "Rg": "angstrom"}})
    print(f"Prepared property data: {before} -> {len(merged)}; rejected={bad.sum()}", flush=True)
    return merged


def prepare_pi1m(input="data/raw/PI1M.csv", output="data/processed/pi1m", samples=10000, seed=42, exclude=None):
    if samples < 100 or samples > 250000:
        raise ValueError("Use 100..250000 samples; start at 10000 on M2/16GB")
    df = pd.read_csv(input)
    column = next((c for c in df.columns if c.lower() in {"smiles", "psmiles", "p-smiles"}), None)
    if column is None:
        raise ValueError(f"No SMILES column in {list(df.columns)}")
    forbidden = set()
    for path in exclude or []:
        forbidden.update(read_frame(path).smiles.map(canonical))
    rng = np.random.default_rng(seed)
    seen, chosen = set(), []
    rejected, overlap, duplicate = 0, 0, 0
    for index in rng.permutation(len(df)):
        c = canonical(df.iloc[index][column])
        if c is None:
            rejected += 1
        elif c in forbidden:
            overlap += 1
        elif c in seen:
            duplicate += 1
        else:
            seen.add(c)
            chosen.append(c)
            if len(chosen) == samples:
                break
    if len(chosen) < samples:
        raise ValueError("Insufficient valid unique non-holdout PI1M rows")
    result = pd.DataFrame({"smiles": chosen, **{p: np.nan for p in PROPERTIES}})
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    result.to_csv(root / "pi1m.csv", index=False)
    write_splits(result, root, seed, input)
    write_json(root / "preparation.json", {"source_rows": len(df), "sampled": len(result),
        "seed": seed, "rejected": rejected, "excluded_holdout": overlap, "duplicate": duplicate,
        "excluded_files": list(exclude or []), "source_sha256": digest(input),
        "sampling": "Seeded random permutation; retain first N unique valid non-holdout structures"})
    print(f"Prepared PI1M stage: {len(result)} rows, holdout overlaps excluded={overlap}", flush=True)
    return result
