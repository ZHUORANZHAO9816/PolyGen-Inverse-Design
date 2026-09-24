"""Compare the 10k and 50k priors after identical property fine-tuning."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from polygen.common import write_json
from polygen.evaluation.generation import generate


SEEDS = (42, 123, 2026)
TARGETS = {"Tg": 150.0, "Density": 1.10}
CHECKPOINTS = {
    "PI1M 10k": "checkpoints/real_conditional_best.pt",
    "PI1M 50k": "checkpoints/real_conditional_50k_best.pt",
}
ORACLE = "checkpoints/real_property_predictors"


def main():
    root = Path("results/experiments/pretraining_scale")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "design.json", {
        "seeds": SEEDS,
        "samples_per_seed": 100,
        "targets": TARGETS,
        "checkpoints": CHECKPOINTS,
        "oracle_dir": ORACLE,
        "temperature": 0.85,
        "top_k": 20,
        "note": "Same labeled data, oracle, target and sampling settings; three sampling seeds. Training data sizes and pretraining splits differ.",
    })
    records = []
    for label, checkpoint in CHECKPOINTS.items():
        for seed in SEEDS:
            output = root / f"{label.split()[-1]}_seed_{seed}.csv"
            _, metrics = generate(checkpoint, 100, TARGETS, output, ORACLE, seed, .85, 20)
            records.append({"model": label, "seed": seed, **metrics})
    per_seed = pd.DataFrame(records)
    per_seed.to_csv(root / "per_seed.csv", index=False)

    columns = ("Validity", "Success_Rate", "Novelty", "Uniqueness", "MAE_Tg", "MAE_Density")
    summary = per_seed.groupby("model", sort=False)[list(columns)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(root / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7), constrained_layout=True)
    labels = list(CHECKPOINTS)
    colors = ("#5271a2", "#20a39e")
    for ax, metric, title in zip(axes, ("Validity", "Success_Rate"),
                                 ("Valid structures", "Both targets met")):
        means = [per_seed.loc[per_seed.model.eq(label), metric].mean() for label in labels]
        stds = [per_seed.loc[per_seed.model.eq(label), metric].std(ddof=1) for label in labels]
        ax.bar(labels, means, yerr=stds, capsize=5, color=colors, width=.58)
        ax.set_ylim(0, max(.1, min(1, max(m + s for m, s in zip(means, stds)) * 1.25)))
        ax.set_ylabel("Fraction of all raw outputs")
        ax.set_title(title)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
        for i, (mean, std) in enumerate(zip(means, stds)):
            ax.text(i, min(ax.get_ylim()[1] * .95, mean + std + .012), f"{mean:.1%}",
                    ha="center", va="bottom", fontsize=10)
    figure = Path("results/figures/readme_pretraining_scale.png")
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(f"Saved {root / 'summary.csv'} and {figure}", flush=True)


if __name__ == "__main__":
    main()
