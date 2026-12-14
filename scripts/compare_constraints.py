"""Compare three strategies at equal sample counts. See docs/decoding.md."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from rdkit import rdBase

from polygen.common import digest, write_json, TOLERANCES
from polygen.chemistry.features import canonical
from polygen.evaluation.generation import assess, parse_targets, sample
from polygen.evaluation.repair import repair_one
from polygen.models.predictor import PropertyOracle


def compare(checkpoint, oracle_dir, output, n, seeds, targets):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    oracle = PropertyOracle(oracle_dir)
    design = dict(oracle_gate=oracle.manifest["gate"], seeds=seeds, n=n, targets=targets, temperature=.85, top_k=20,
                  tolerances={p: TOLERANCES[p] for p in targets}, device="cpu",
                  checkpoint_sha256=digest(checkpoint), torch=str(torch.__version__),
                  rdkit=rdBase.rdkitVersion, oracle_manifest=digest(Path(oracle_dir) / "manifest.json"),
                  oracle_sha256={p: digest(Path(oracle_dir) / (p + ".joblib")) for p in targets})
    records = []
    reference = None
    for seed in seeds:
        frames = {}
        for mode in ("raw", "constrained"):
            frame, ckpt = sample(checkpoint, n, targets, .85, 20, seed,
                                 device="cpu", constrained=mode == "constrained")
            if reference is None:
                if not ckpt["model_config"]["conditional"]:
                    raise ValueError("A conditional checkpoint is required")
                if ckpt["train_sha256"] != oracle.manifest["train_sha256"]:
                    raise ValueError("Generator and oracle training data differ")
                design["training_seed"] = ckpt["seed"]
                reference = set(ckpt["train_smiles"]) | set(oracle.manifest["train_smiles"])
            frames[mode] = frame
        repaired = frames["raw"].copy()
        changes = [repair_one(row.smiles, row.ended_with_eos) for row in repaired.itertuples()]
        repaired["smiles"], repaired["edit_status"] = zip(*changes)
        frames["repair"] = repaired
        for mode, frame in frames.items():
            scored, _ = assess(frame, reference, oracle, targets, canonical_reference=True)
            scored["mode"], scored["seed"] = mode, seed
            scored["draw"] = range(n)
            scored["identity"] = scored.smiles.where(scored.valid).map(canonical)
            records.append(scored)
            print(mode, seed, "valid", scored.valid.sum(), "hits", scored.success.sum(), flush=True)
    write_json(output / "design.json", design)
    pd.concat(records, ignore_index=True).to_csv(output / "candidates.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/real_conditional_50k_best.pt")
    parser.add_argument("--oracle-dir", default="checkpoints/validation_only")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--grid", action="store_true", help="Run three fixed target pairs")
    parser.add_argument("--tg", type=float, default=150.)
    parser.add_argument("--density", type=float, default=1.10)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("sampling seeds must be distinct")
    if args.output is None:
        args.output = Path("results/experiments/decoding" if args.grid else "results/experiments/single_target")
    if args.grid:
        for label, tg, density in (("low", 20., .90), ("middle", 80., .95), ("high", 150., 1.10)):
            compare(args.checkpoint, args.oracle_dir, args.output / label, args.n, args.seeds,
                    {"Tg": tg, "Density": density})
        return
    compare(args.checkpoint, args.oracle_dir, args.output, args.n, args.seeds,
            parse_targets([f"Tg={args.tg}", f"Density={args.density}"]))


if __name__ == "__main__":
    main()
