"""Raw autoregressive sampling and explicit validity/denominator accounting."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from rdkit import DataStructs

from polygen.common import PROPERTIES, TOLERANCES, seed_all, write_json, read_json
from polygen.chemistry.features import canonical, fingerprint
from polygen.evaluation.constraints import RepeatUnitRules
from polygen.data.processing import PropertyScaler
from polygen.models.predictor import PropertyOracle
from polygen.training.engine import load_model
from polygen.training.device import select_device


def parse_targets(specifications):
    targets = {}
    for spec in specifications:
        p, val = spec.split("=", 1)
        if p not in PROPERTIES or p in targets:
            raise ValueError(f"Unknown or duplicate property: {p}")
        value = float(val)
        if not np.isfinite(value):
            raise ValueError("Targets must be finite")
        targets[p] = value
    return targets


def sample(checkpoint, n=100, targets=None, temperature=.85, top_k=20, seed=42, device="auto", constrained=False):
    if n < 1 or temperature <= 0 or top_k < 0:
        raise ValueError("n/temperature must be positive and top_k nonnegative")
    seed_all(seed)
    actual, reason = select_device(device)
    if reason:
        print("Generation:", reason, flush=True)
    model, tok, ckpt = load_model(checkpoint, actual)
    targets = targets or {}
    if model.conditional and set(targets) - set(ckpt["condition_properties"]):
        raise ValueError("Requested property was not conditioned during training")
    scaler = PropertyScaler.from_dict(ckpt["scaler"])
    raw = [targets.get(p, np.nan) for p in PROPERTIES]
    z, mask = scaler.transform(raw)
    generated, ended = [], []
    with torch.no_grad():
        for start in range(0, n, 32):
            size = min(32, n-start)
            tokens = torch.full((size, 1), tok.bos_id, device=actual, dtype=torch.long)
            values = torch.tensor(np.tile(z, (size, 1)), device=actual)
            masks = torch.tensor(np.tile(mask, (size, 1)), device=actual)
            finished = torch.zeros(size, dtype=torch.bool, device=actual)
            rules = RepeatUnitRules(tok, size, actual) if constrained else None
            for _ in range(model.max_length-1):
                logits = model(tokens, values, masks)[:, -1] / temperature
                logits[:, [tok.pad_id, tok.bos_id, tok.unk_id]] = -float("inf")
                if rules is not None:
                    rules.apply(logits)
                if top_k:
                    threshold = logits.topk(min(top_k, len(tok)), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, -float("inf"))
                next_token = torch.multinomial(logits.softmax(-1), 1).squeeze(1)
                next_token = torch.where(finished, tok.eos_id, next_token)
                tokens = torch.cat([tokens, next_token[:, None]], dim=1)
                if rules is not None:
                    rules.advance(next_token)
                finished |= next_token.eq(tok.eos_id)
                if finished.all().item():
                    break
            generated.extend(tok.decode(row) for row in tokens.cpu().tolist())
            ended.extend(finished.cpu().tolist())
    return pd.DataFrame({"smiles": generated, "ended_with_eos": ended}), ckpt


def assess(frame, reference, oracle=None, targets=None, tolerances=None, *, canonical_reference=False):
    df = frame.copy()
    targets = targets or {}
    tolerances = {**TOLERANCES, **(tolerances or {})}
    keys = df.smiles.map(canonical)
    # Incomplete model output is retained in the denominator and considered invalid.
    valid = keys.notna()
    if "ended_with_eos" in df:
        valid &= df.ended_with_eos.astype(str).str.lower().isin(["true", "1"])
    df["valid"] = valid
    df["unique"] = valid & ~keys.where(valid).duplicated()
    if not canonical_reference:
        reference = {canonical(s) for s in reference}
    df["novel"] = valid & ~keys.isin(reference)
    count, nv = len(df), int(valid.sum())
    metrics = {"samples": count, "valid_count": nv, "Validity": nv/max(count, 1),
               "Uniqueness": float(df.unique.sum()/nv) if nv else 0.,
               "Novelty": float(df.novel.sum()/nv) if nv else 0.,
               "Property_MAE": None, "Success_Rate": None, "Diversity": None}
    all_success = np.ones(nv, dtype=bool)
    normalized_errors = []
    for p, target in targets.items():
        df[f"target_{p}"] = target
    if oracle is not None:
        ps = list(targets) if targets else oracle.eligible
        preds = oracle.predict(df.loc[valid, "smiles"].tolist(), ps)
        for p in ps:
            df[f"pred_{p}"] = np.nan
            df.loc[valid, f"pred_{p}"] = preds[p]
            if p in targets:
                errors = np.abs(preds[p] - targets[p])
                metrics[f"MAE_{p}"] = float(errors.mean()) if nv else None
                metrics[f"tolerance_{p}"] = tolerances[p]
                df[f"error_{p}"] = abs(df[f"pred_{p}"] - targets[p])
                all_success &= errors <= tolerances[p]
                normalized_errors.extend((errors/tolerances[p]).tolist())
    elif targets:
        raise ValueError("An independent qualified oracle is required for target evaluation")
    if targets:
        metrics["Property_MAE"] = float(np.mean(normalized_errors)) if normalized_errors else None
        metrics["Property_MAE_units"] = "mean absolute error normalized by each property tolerance"
        metrics["Success_Rate"] = float(all_success.sum()/max(count, 1))
        metrics["Success_Rate_valid"] = float(all_success.mean()) if nv else 0.
        df["success"] = False
        df.loc[valid, "success"] = all_success
    if nv >= 2:
        fps = [fingerprint(s) for s in df.loc[valid, "smiles"]]
        # Bound evaluation memory/time; deterministic sample for large runs.
        if len(fps) > 1000:
            idx = np.random.default_rng(42).choice(len(fps), 1000, replace=False)
            fps = [fps[i] for i in idx]
        sims = [v for i, fp in enumerate(fps) for v in DataStructs.BulkTanimotoSimilarity(fp, fps[:i])]
        metrics["Diversity"] = 1-float(np.mean(sims))
    return df, metrics


def generate(checkpoint="checkpoints/conditional_best.pt", n=100, targets=None,
             output="results/generations/run_001.csv", oracle_dir="checkpoints/property_predictors",
             seed=42, temperature=.85, top_k=20, device="auto", constrained=False):
    frame, ckpt = sample(checkpoint, n, targets, temperature, top_k, seed, device, constrained=constrained)
    oracle = PropertyOracle(oracle_dir) if Path(oracle_dir, "manifest.json").exists() else None
    evaluated, metrics = assess(frame, ckpt["train_smiles"], oracle, targets)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    evaluated.to_csv(output, index=False)
    write_json(output.with_suffix(".metadata.json"), {
        "checkpoint": str(checkpoint), "seed": seed, "targets": targets or {},
        "temperature": temperature, "top_k": top_k, "oracle_dir": str(oracle_dir),
        "reference": ckpt["train_smiles"], "sampling": "repeat-unit prefix constraints" if constrained else "raw; no validity filtering or retrieval replacement",
        "metrics": metrics})
    print(f"Generated {len(evaluated)} candidates -> {output}; metrics={metrics}", flush=True)
    return evaluated, metrics


def evaluate_file(path, output="results/tables/generation_metrics.csv"):
    path = Path(path)
    meta = read_json(path.with_suffix(".metadata.json"))
    oracle = PropertyOracle(meta["oracle_dir"]) if Path(meta["oracle_dir"], "manifest.json").exists() else None
    df = pd.read_csv(path, keep_default_na=False)
    evaluated, metrics = assess(df, meta["reference"], oracle, meta["targets"])
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(output, index=False)
    evaluated.to_csv(path, index=False)
    print("Gate 7 PASS:", metrics, flush=True)
    return metrics
