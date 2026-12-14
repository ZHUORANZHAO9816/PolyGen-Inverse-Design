"""Rebuild the paper-style decoding figure and tables from the tracked CSVs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from polygen.common import read_json
from polygen.evaluation.decoding import check_draws, count_candidates, target_matrix


def report(root, figure):
    cases, rows, seeds = {}, [], []
    common = None
    labels = []
    for name in ("low", "middle", "high"):
        design = read_json(root / name / "design.json")
        comparable = {k: v for k, v in design.items() if k != "targets"}
        if common is not None and common != comparable:
            raise ValueError("Incompatible experiment designs")
        common = comparable
        labels.append("{Tg:g} / {Density:.2f}".format(**design["targets"]))
        cases[name] = pd.read_csv(root / name / "candidates.csv", float_precision="round_trip")
        check_draws(cases[name], design)
        for mode, frame in cases[name].groupby("mode", sort=False):
            rows.append(dict(target=name, mode=mode, **count_candidates(frame)))
            for seed, part in frame.groupby("seed"):
                seeds.append(dict(target=name, mode=mode, seed=seed, **count_candidates(part)))
    summary = pd.DataFrame(rows)
    summary.to_csv(root / "summary.csv", index=False)
    pd.DataFrame(seeds).to_csv(root / "per_seed.csv", index=False)
    print(summary.to_string(index=False))
    matrices = {}
    for mode in ("raw", "constrained", "repair"):
        matrix = target_matrix(cases, mode, common["tolerances"])
        matrices[mode] = matrix
        print(mode, matrix.round(3), sep="\n")
    pd.concat(matrices, names=["mode", "generation_target"]).to_csv(root / "cross_target.csv")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    fig.subplots_adjust(top=.85, bottom=.12, hspace=.65, wspace=.35, left=.08, right=.98)
    fig.suptitle("PolyGen   /   How much does the requested target matter?", x=.04, ha="left",
                 y=.975, fontsize=17, weight="bold", color="#173555")
    fig.text(.04, .91, "Rows: generation targets     Columns: evaluation targets     "
             "Labels: Tg (°C) / density (g/cm³)     Cell: predicted joint hit rate", fontsize=10)
    vmax = max(m.to_numpy().max() for m in matrices.values())
    for ax, matrix, title in zip(axes[0], matrices.values(), ("Raw sampling", "Prefix rules", "One-edit repair")):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(.01, vmax), aspect="auto")
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(3), labels)
        for (i, j), v in np.ndenumerate(matrix.to_numpy()):
            ax.text(j, i, f"{v:.1%}", ha="center", va="center", weight="bold" if i == j else "normal",
                    color="white" if v > .58 * vmax else "#102c45")
    for ax, metric, title in zip(axes[1], ("valid", "truncated", "novel_distinct_hits"),
                                ("Valid structures", "Missing end token", "Distinct novel predicted hits")):
        for i, (mode, label, color) in enumerate(zip(matrices, ("Raw", "Prefix", "Repair"),
                                                     ("#325981", "#c26a32", "#147e73"))):
            values = summary.loc[summary["mode"] == mode, metric]
            bars = ax.bar(np.arange(3) + (i-1)*.25, values, .23, color=color, label=label)
            ax.bar_label(bars, padding=2, fontsize=8)
        ax.set_xticks(range(3), labels)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylim(0, max(1, summary[metric].max()) * 1.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1, 0].legend(loc="upper left", bbox_to_anchor=(-.17, -.19), ncol=3, frameon=False)
    fig.text(.40, .035, f'{common["n"] * len(common["seeds"])} draws per target and strategy. '
             'One checkpoint. Predictions only.', fontsize=10)
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/experiments/decoding"))
    parser.add_argument("--figure", type=Path, default=Path("results/figures/decoding.png"))
    args = parser.parse_args()
    report(args.root, args.figure)
