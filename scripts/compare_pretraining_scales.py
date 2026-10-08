"""Compare PI1M data size with a nearly matched optimizer-step control."""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from polygen.common import config, read_json, write_json
from polygen.evaluation.generation import generate


SEEDS = (42, 123, 2026)
TARGETS = {"Tg": 150.0, "Density": 1.10}
RUNS = (
    ("10k-10ep", "10k_10epoch", "checkpoints/real_conditional_best.pt", "configs/pi1m.yaml"),
    ("10k-50ep-best", "10k_50epoch_best", "checkpoints/real_conditional_10k_50epoch_bestprior.pt", "configs/pi1m_10k_50epoch.yaml"),
    ("10k-50ep-last", "10k_50epoch_last", "checkpoints/real_conditional_10k_50epoch_best.pt", "configs/pi1m_10k_50epoch.yaml"),
    ("50k-10ep", "50k_10epoch", "checkpoints/real_conditional_50k_best.pt", "configs/pi1m_50k.yaml"),
)
ORACLE = "checkpoints/real_property_predictors"


def describe_run(label, slug, checkpoint, prior_config):
    """Derive step counts from the actual selected checkpoint and training rows."""
    conditional = torch.load(checkpoint, map_location="cpu", weights_only=True)
    prior_path = conditional["pretrained"]
    prior = torch.load(prior_path, map_location="cpu", weights_only=True)
    cfg = config(prior_config)
    experiment = Path(cfg.get("experiment_dir", f"results/experiments/{Path(cfg['output']).stem}"))
    report = read_json(experiment / "training.json")
    tc = cfg["training"]
    steps_per_epoch = math.ceil(math.ceil(report["train_rows"] / tc["batch_size"]) /
                                tc.get("gradient_accumulation_steps", 1))
    return {"model": label, "slug": slug, "checkpoint": checkpoint,
            "prior_checkpoint": prior_path, "prior_config": prior_config,
            "selected_prior_epoch": prior["epoch"],
            "selected_prior_steps": prior["epoch"] * steps_per_epoch,
            "training_compute_steps": tc["epochs"] * steps_per_epoch}


def main():
    root = Path("results/experiments/pretraining_scale")
    root.mkdir(parents=True, exist_ok=True)
    runs = [describe_run(*run) for run in RUNS]
    write_json(root / "design.json", {
        "seeds": SEEDS,
        "samples_per_seed": 100,
        "targets": TARGETS,
        "runs": runs,
        "oracle_dir": ORACLE,
        "temperature": 0.85,
        "top_k": 20,
        "note": "Same labeled data, oracle, target and sampling settings; three sampling seeds. Selected checkpoint epochs and optimizer-step counts are derived from saved artifacts. The 10k/50-epoch last checkpoint and 50k/10-epoch final checkpoint have nearly equal optimizer steps. Vocabulary, context lengths and unsupervised splits still differ; training seed is fixed at 42. Equal steps do not imply equal tokens, FLOPs or wall time.",
    })
    records = []
    for run in runs:
        for seed in SEEDS:
            output = root / f"{run['slug']}_seed_{seed}.csv"
            _, metrics = generate(run["checkpoint"], 100, TARGETS, output, ORACLE, seed, .85, 20)
            records.append({"model": run["model"], "selected_prior_steps": run["selected_prior_steps"],
                            "training_compute_steps": run["training_compute_steps"], "seed": seed, **metrics})
    per_seed = pd.DataFrame(records)
    per_seed.to_csv(root / "per_seed.csv", index=False)

    columns = ("Validity", "Success_Rate", "Novelty", "Uniqueness", "MAE_Tg", "MAE_Density")
    summary = per_seed.groupby("model", sort=False)[list(columns)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(root / "summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)
    labels = [run[0] for run in RUNS]
    colors = ("#5271a2", "#b09855", "#ad7a39", "#20a39e")
    for ax, metric, title in zip(axes, ("Validity", "Success_Rate"),
                                 ("Valid structures", "Both targets met")):
        means = [per_seed.loc[per_seed.model.eq(label), metric].mean() for label in labels]
        stds = [per_seed.loc[per_seed.model.eq(label), metric].std(ddof=1) for label in labels]
        ax.bar(labels, means, yerr=stds, capsize=5, color=colors, width=.58)
        ax.tick_params(axis="x", labelrotation=15)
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
    loss = pd.read_csv("results/experiments/pi1m_10k_50epoch_best/loss.csv")
    best = loss.loc[loss.valid_loss.idxmin()]
    fig, ax = plt.subplots(figsize=(7.5, 3.7), constrained_layout=True)
    ax.plot(loss.epoch, loss.train_loss, label="Training", color="#20a39e")
    ax.plot(loss.epoch, loss.valid_loss, label="Validation", color="#ad7a39")
    ax.scatter([best.epoch], [best.valid_loss], color="#ad7a39", zorder=3)
    ax.axvline(best.epoch, color="#777777", linestyle="--", alpha=.65,
               label=f"Best validation: epoch {int(best.epoch)}")
    ax.set(xlabel="Epoch", ylabel="Token cross-entropy",
           title="10k structures: longer training reaches diminishing returns")
    ax.grid(alpha=.2)
    ax.legend()
    fig.savefig(figure.with_name("readme_pretraining_budget.png"), dpi=180)
    plt.close(fig)
    print(f"Saved {root / 'summary.csv'} and {figure}", flush=True)


if __name__ == "__main__":
    main()
