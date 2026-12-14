"""Summaries computed from saved draws alone, without a checkpoint or oracle."""
import numpy as np
import pandas as pd

from polygen.chemistry.features import canonical
from polygen.evaluation.repair import repair_one


def count_candidates(frame):
    """Deduplicate across all draws in this group, including different seeds."""
    successful = frame.success & frame.novel
    return {
        "draws": len(frame),
        "valid": int(frame.valid.sum()),
        "truncated": int((~frame.ended_with_eos).sum()),
        "distinct_valid": frame.loc[frame.valid, "identity"].nunique(),
        "joint_hits": int(frame.success.sum()),
        "novel_distinct_hits": frame.loc[successful, "identity"].nunique(),
    }


def target_matrix(cases, mode, tolerances):
    """Re-score each batch under every target. Invalids stay in the denominator."""
    matrix = pd.DataFrame(index=list(cases), columns=list(cases), dtype=float)
    for source, candidates in cases.items():
        frame = candidates.loc[candidates["mode"] == mode]
        if frame.empty:
            raise ValueError(f"Missing mode {mode} for {source}")
        for other, reference in cases.items():
            hit = frame.valid.copy()
            for prop, tolerance in tolerances.items():
                values = reference[f"target_{prop}"].unique()
                if len(values) != 1 or not np.isfinite(values[0]):
                    raise ValueError(f"Expected one finite target for {prop} in {other}")
                hit &= (frame[f"pred_{prop}"] - values[0]).abs() <= tolerance
            if source == other and not hit.eq(frame.success).all():
                raise ValueError(f"Recorded success flags disagree with the design for {source}")
            matrix.loc[source, other] = hit.mean()
    return matrix


def check_draws(frame, design):
    expected = pd.MultiIndex.from_product(
        [("raw", "constrained", "repair"), design["seeds"], range(design["n"])])
    indexed = frame.set_index(["mode", "seed", "draw"])
    if not indexed.index.is_unique or not indexed.index.sort_values().equals(expected.sort_values()):
        raise ValueError("Missing, duplicated or unexpected draws")
    if not frame.identity.notna().eq(frame.valid).all() or (frame.success & ~frame.valid).any():
        raise ValueError("Invalid candidates cannot have identities or hits")
    identities = frame.smiles.map(canonical).where(frame.ended_with_eos)
    if not identities.fillna("").eq(frame.identity.fillna("")).all():
        raise ValueError("Saved identities disagree with RDKit or sequence completion")
    for prop, value in design["targets"].items():
        if not np.isfinite(frame.loc[frame.valid, f"pred_{prop}"]).all():
            raise ValueError(f"Missing prediction for {prop}")
        if not frame[f"target_{prop}"].eq(value).all():
            raise ValueError(f"Target mismatch for {prop}")
    raw = indexed.loc["raw"].sort_index()
    repair = indexed.loc["repair"].sort_index()
    changed = repair.edit_status.eq("repaired")
    if not changed.eq(raw.smiles.fillna("") != repair.smiles.fillna("")).all():
        raise ValueError("Unrecorded postprocessing")
    if (changed & (raw.valid | ~raw.ended_with_eos | ~repair.valid)).any():
        raise ValueError("Repair must only change completed invalid draws into valid candidates")
    for key, row in raw.iterrows():
        expected = repair_one(row.smiles if pd.notna(row.smiles) else "", row.ended_with_eos)
        recorded = repair.loc[key]
        if expected != (recorded.smiles if pd.notna(recorded.smiles) else "", recorded.edit_status):
            raise ValueError(f"Cannot reproduce repair for {key}")
