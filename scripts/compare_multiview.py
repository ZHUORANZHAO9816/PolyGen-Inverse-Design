"""Compare graph/text alignment to a matched extra-LM-training control."""
from pathlib import Path
import pandas as pd
from train_multiview import run
from polygen.common import config, read_json, write_json
from polygen.training.engine import train
from polygen.evaluation.generation import generate
from polygen.data.ood import regions


def main():
    root = Path("results/experiments/multiview_comparison")
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for domain in ["ID", "OOD"]:
        source = "data/toy" if domain == "ID" else "data/processed/ood"
        oracle = "checkpoints/property_predictors" if domain == "ID" else "results/experiments/ood/oracle"
        targets = {"Tg": 150., "Density": 1.10} if domain == "ID" else read_json("results/experiments/ood/design.json")["targets"]
        for seed in [42, 123, 2026]:
            base = f"results/experiments/{'baselines' if domain == 'ID' else 'ood'}/seed_{seed}/lm_best.pt"
            for method, weight in [("Text-only control", 0.), ("Graph-text", .1)]:
                tag = "text" if weight == 0 else "graph"
                output = root / domain / f"seed_{seed}" / tag
                alignment = output / "alignment"
                run({"seed": seed, "checkpoint": base, "train": f"{source}/train.csv", "valid": f"{source}/valid.csv",
                     "epochs": 10, "contrastive_weight": weight, "output": str(alignment)})
                cc = config("configs/conditional_m2.yaml")
                cc.update(seed=seed, data={"train": f"{source}/train.csv", "valid": f"{source}/valid.csv",
                    "test": f"{source}/{'test.csv' if domain == 'ID' else 'test_ood.csv'}"},
                    pretrained=str(alignment / "lm_best.pt"), condition_properties=["Tg", "Density"],
                    output=str(output / "conditional_best.pt"), experiment_dir=str(output / "conditional"),
                    scaler_output=str(output / "property_scaler.json"))
                train(cc, conditional=True)
                frame, metrics = generate(cc["output"], 100, targets, output / "generations.csv", oracle, seed)
                if domain == "OOD":
                    meta = read_json("data/processed/ood/ood_manifest.json")
                    predictions = pd.DataFrame({p: frame[f"pred_{p}"] for p in targets})
                    in_region = regions(predictions, "Tg", "Density", meta["boundaries"]) == meta["holdout"]
                    metrics["OOD_success_rate"] = float((in_region & frame.success).mean())
                records.append({"domain": domain, "method": method, "seed": seed, **metrics})
                pd.DataFrame(records).to_csv(root / "metrics.csv", index=False)
    df = pd.DataFrame(records)
    columns = ["Validity", "Success_Rate", "Property_MAE", "Novelty", "Diversity", "OOD_success_rate"]
    summary = df.groupby(["domain", "method"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.reset_index().to_csv("results/tables/multiview_comparison.csv", index=False)
    write_json(root / "design.json", {"seeds": [42, 123, 2026], "samples_per_run": 100,
        "comparison": "Same prior, extra epochs, optimizer, LR, data and conditioning; only InfoNCE weight differs",
        "interpretation": "Pilot on synthetic toy labels. Does not establish benefit on real polymer physics."})
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
