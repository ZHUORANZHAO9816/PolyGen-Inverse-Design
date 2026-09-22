"""Reproducible multi-property baselines and leak-free OOD retraining."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

from polygen.common import config, write_json, PROPERTIES
from polygen.data.processing import read_frame
from polygen.data.ood import make_ood, check_ood
from polygen.chemistry.features import canonical
from polygen.training.engine import train
from polygen.models.predictor import PropertyOracle, train_predictors
from polygen.evaluation.generation import sample, assess, generate


def choose_pair(frame, eligible):
    pairs = list(combinations([p for p in PROPERTIES if p in eligible], 2))
    if not pairs:
        raise ValueError("Need two independently qualified properties")
    return list(max(pairs, key=lambda ps: (int(frame[list(ps)].notna().all(axis=1).sum()), set(ps) == {"Tg", "Density"})))


def baselines(config_path="configs/experiments.yaml"):
    cfg = config(config_path)
    root = Path(cfg.get("output", "results/experiments/baselines"))
    root.mkdir(parents=True, exist_ok=True)
    lm_cfg, cond_cfg = config(cfg["lm_config"]), config(cfg["conditional_config"])
    frame = read_frame(lm_cfg["data"]["train"])
    oracle = PropertyOracle(cfg.get("oracle_dir", "checkpoints/property_predictors"))
    pair = choose_pair(frame, oracle.eligible)
    if cfg.get("label_subset_only", False):
        subset = root / "paired_data"
        subset.mkdir(exist_ok=True)
        paths = {}
        for split, source in lm_cfg["data"].items():
            part = read_frame(source)
            part = part.loc[part[pair].notna().any(axis=1)].reset_index(drop=True)
            if len(part) < 5:
                raise ValueError(f"Too few paired-label rows in {split}")
            paths[split] = str(subset / f"{split}.csv")
            part.to_csv(paths[split], index=False)
        lm_cfg["data"] = paths
        cond_cfg["data"] = paths
        frame = read_frame(paths["train"])
    target_cases = [{p: float(frame[p].quantile(q)) for p in pair} for q in [.25, .5, .75]]
    write_json(root / "design.json", {"pair": pair, "targets": target_cases, "seeds": cfg["seeds"],
        "samples_per_target": cfg.get("num_samples", 100), "data": lm_cfg["data"],
        "label_subset_only": cfg.get("label_subset_only", False),
        "selection": "Maximum joint train coverage among properties passing independent oracle gate",
        "fairness": "Same split, target grid, sample budget, temperature; single and multi models trained separately"})
    reference = set(frame.smiles.map(canonical))
    if lm_cfg.get("pretrained"):
        from polygen.training.engine import load_model
        _, _, prior = load_model(lm_cfg["pretrained"])
        reference.update(prior["train_smiles"])
    results = []
    for seed in cfg["seeds"]:
        run = root / f"seed_{seed}"
        run.mkdir(exist_ok=True)
        lm = deepcopy(lm_cfg)
        lm.update(seed=seed, output=str(run / "lm_best.pt"), experiment_dir=str(run / "lm"))
        train(lm)
        paths = {"Unconditional LM": lm["output"]}
        for name, props in [("Single-property", pair[:1]), ("Multi-property", pair)]:
            cc = deepcopy(cond_cfg)
            tag = "single" if len(props) == 1 else "multi"
            cc.update(seed=seed, pretrained=lm["output"], condition_properties=props,
                      output=str(run / f"{tag}_best.pt"), experiment_dir=str(run / tag),
                      scaler_output=str(run / tag / "property_scaler.json"))
            train(cc, conditional=True)
            paths[name] = cc["output"]
        for case_id, targets in enumerate(target_cases):
            for name in ["Random Retrieval", "Unconditional LM", "Single-property", "Multi-property"]:
                n = cfg.get("num_samples", 100)
                sampling_seed = seed + case_id*100
                if name == "Random Retrieval":
                    samples = frame.sample(n, replace=True, random_state=sampling_seed)[["smiles"]].reset_index(drop=True)
                else:
                    conditions = {} if name == "Unconditional LM" else ({pair[0]: targets[pair[0]]} if name == "Single-property" else targets)
                    samples, _ = sample(paths[name], n, conditions, seed=sampling_seed)
                annotated, metrics = assess(samples, reference, oracle, targets)
                annotated.to_csv(run / f"{name.lower().replace(' ', '_')}_{case_id}.csv", index=False)
                results.append({"baseline": name, "seed": seed, "target_case": case_id, **metrics})
                print(f"Baseline {name} seed={seed} target={case_id}: validity={metrics['Validity']:.3f} success={metrics['Success_Rate']:.3f}", flush=True)
    raw = pd.DataFrame(results)
    raw.to_csv(root / "all_runs.csv", index=False)
    columns = ["Validity", "Uniqueness", "Novelty", "Property_MAE", "Success_Rate", "Diversity"]
    columns += [f"MAE_{p}" for p in pair]
    # First average target cases within seed, then report variability across independent training seeds.
    by_seed = raw.groupby(["baseline", "seed"])[columns].mean().reset_index()
    by_seed.to_csv(root / "per_seed.csv", index=False)
    summary = by_seed.groupby("baseline")[columns].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    output = Path(cfg.get("table", "results/tables/baseline_comparison.csv"))
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.reset_index().to_csv(output, index=False)
    print(summary.to_string(), flush=True)
    return summary


def ood_experiment(config_path="configs/ood.yaml"):
    cfg = config(config_path)
    split_dir = cfg.get("split_dir", "data/processed/ood")
    source = cfg["input"]
    if cfg.get("label_subset_only", False):
        relevant = read_frame(source)
        relevant = relevant.loc[relevant[[cfg["property_a"], cfg["property_b"]]].notna().any(axis=1)]
        Path(split_dir).mkdir(parents=True, exist_ok=True)
        source = str(Path(split_dir) / "relevant_properties.csv")
        relevant.to_csv(source, index=False)
    make_ood(source, split_dir, cfg["property_a"], cfg["property_b"], cfg["holdout"], cfg.get("split_seed", 42))
    check_ood(split_dir)
    root = Path(cfg.get("output", "results/experiments/ood"))
    root.mkdir(parents=True, exist_ok=True)
    data = {"train": f"{split_dir}/train.csv", "valid": f"{split_dir}/valid.csv", "test": f"{split_dir}/test_id.csv"}
    pred_cfg = {"data": data, "output": str(root / "oracle"), "metrics": str(root / "oracle_metrics.csv"), "seed": 42}
    train_predictors(pred_cfg)
    pair = [cfg["property_a"], cfg["property_b"]]
    oracle = PropertyOracle(root / "oracle")
    if set(pair) - set(oracle.eligible):
        raise RuntimeError("OOD oracle failed for chosen properties")
    # Targets use fixed region boundaries, never fit the model on OOD labels.
    from polygen.common import read_json
    meta = read_json(Path(split_dir) / "ood_manifest.json")
    id_train = read_frame(data["train"])
    targets = {}
    for p, region in zip(pair, cfg["holdout"].split("-")):
        lo, hi = meta["boundaries"][p]
        width = hi-lo
        targets[p] = float(hi + .1*width if region == "high" else lo-.1*width if region == "low" else (lo+hi)/2)
    records = []
    for seed in cfg.get("seeds", [42, 123, 2026]):
        run = root / f"seed_{seed}"
        lm = config(cfg.get("lm_config", "configs/lm_m2.yaml"))
        lm.update(data={**data, "test": f"{split_dir}/test_ood.csv"}, seed=seed,
                  output=str(run / "lm_best.pt"), experiment_dir=str(run / "lm"))
        # Train a fresh prior on ID train only: using the original toy prior would leak OOD structures.
        train(lm)
        cc = config(cfg.get("conditional_config", "configs/conditional_m2.yaml"))
        cc.update(data=lm["data"], seed=seed, pretrained=lm["output"], condition_properties=pair,
                  output=str(run / "conditional_best.pt"), experiment_dir=str(run / "conditional"),
                  scaler_output=str(run / "property_scaler.json"))
        train(cc, conditional=True)
        generated, metrics = generate(cc["output"], cfg.get("num_samples", 100), targets,
                                      run / "generations.csv", root / "oracle", seed)
        # Strict OOD success additionally requires predictions in the held-out region.
        from polygen.data.ood import regions
        predicted = pd.DataFrame({p: generated[f"pred_{p}"] for p in pair})
        in_region = regions(predicted, pair[0], pair[1], meta["boundaries"]) == cfg["holdout"]
        metrics["OOD_region_rate"] = float((in_region & generated.valid).mean())
        metrics["OOD_success_rate"] = float((in_region & generated.success).mean())
        records.append({"seed": seed, **metrics})
    result = pd.DataFrame(records)
    result.to_csv(root / "metrics.csv", index=False)
    result.select_dtypes("number").drop(columns="seed").agg(["mean", "std"]).to_csv(root / "summary.csv")
    write_json(root / "design.json", {"targets": targets, "pair": pair, "holdout": cfg["holdout"],
        "seeds": cfg.get("seeds", [42, 123, 2026]), "OOD_overlap": 0,
        "limitation": "OOD generated properties are oracle estimates outside its joint train domain."})
    return result
