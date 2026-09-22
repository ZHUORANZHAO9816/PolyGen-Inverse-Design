"""Rebuild static README figures from saved experiments, without a web server."""
from pathlib import Path
import json

from polygen.evaluation.report import training_chart, property_chart, baseline_chart
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit.Chem import Draw
from polygen.chemistry.features import canonical, polymer_mol
from polygen.common import PROPERTIES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures"
TEAL, GOLD, BLUE = "#087e8b", "#d49036", "#477998"


def read_json(path):
    return json.loads((ROOT / path).read_text())


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def coverage():
    frame = pd.read_csv(ROOT / "data/processed/real/properties.csv")
    mask = frame[PROPERTIES].notna().astype(int)
    joint = mask.T @ mask
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    bars = axes[0].bar(PROPERTIES, mask.sum(), color=TEAL)
    axes[0].bar_label(bars, padding=4)
    axes[0].set(title=f"Available labels / {len(frame):,} structures", ylabel="Labeled rows", ylim=(0, len(frame)*1.1))
    axes[0].spines[["top", "right"]].set_visible(False)
    im = axes[1].imshow(joint, cmap="Blues", vmin=0)
    axes[1].set(xticks=range(5), yticks=range(5), xticklabels=PROPERTIES,
                yticklabels=PROPERTIES, title="Joint label coverage (all cleaned rows)")
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, str(joint.iloc[i, j]), ha="center", va="center",
                         color="white" if joint.iloc[i, j] > joint.to_numpy().max()*.5 else "#183c42")
    fig.colorbar(im, ax=axes[1], shrink=.8, label="Rows")
    save(fig, "readme_label_coverage")


def oracle():
    frame = pd.read_csv(ROOT / "results/tables/real_property_prediction.csv")
    fig, ax = plt.subplots(figsize=(9, 3.8), layout="constrained")
    x = np.arange(5)
    for offset, split, color in [(-.18, "valid", GOLD), (.18, "test", TEAL)]:
        data = frame.loc[frame.split.eq(split)].set_index("property").loc[PROPERTIES]
        bars = ax.bar(x+offset, data.R2, width=.34, color=color, label=split.capitalize())
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set(xticks=x, xticklabels=PROPERTIES, ylim=(0, 1), ylabel="R²", title="Independent property predictors · public data")
    ax.legend(frameon=False, loc="upper left", ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "readme_oracle")


def ood():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), layout="constrained")
    for ax, directory, label in zip(axes, ["ood", "real_ood"], ["Toy · Tg + Density", "Public data · Density + Rg"]):
        data = pd.read_csv(ROOT / f"results/experiments/{directory}/metrics.csv")
        keys = ["Success_Rate", "OOD_success_rate"]
        means, stds = data[keys].mean()*100, data[keys].std()*100
        bars = ax.bar([0, 1], means, yerr=stds, capsize=4, color=[BLUE, GOLD], width=.6)
        for i, bar in enumerate(bars):
            ax.text(bar.get_x()+bar.get_width()/2, means.iloc[i]+stds.iloc[i]+2,
                    f"{means.iloc[i]:.2f}% ± {stds.iloc[i]:.2f}%", ha="center", fontsize=9)
            ax.scatter(np.full(len(data), i)+np.linspace(-.07, .07, len(data)),
                       data[keys[i]]*100, s=25, color="#203e45", zorder=4)
        ax.set(xticks=[0, 1], xticklabels=["Within tolerance", "Tolerance + held-out region"],
               ylim=(0, 108), ylabel="Success / all attempts (%)", title=label)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("OOD evaluation · dots are 3 seeds; bars show mean ± sample SD", fontsize=12)
    save(fig, "readme_ood")


def multiview():
    frame = pd.read_csv(ROOT / "results/tables/multiview_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, domain, key, title in zip(axes, ["ID", "OOD", "OOD"],
            ["Success_Rate", "Success_Rate", "OOD_success_rate"],
            ["ID: tolerance success", "OOD: tolerance success", "OOD: strict region success"]):
        data = frame.loc[frame.domain.eq(domain)].set_index("method").loc[["Text-only control", "Graph-text"]]
        means, stds = data[key+"_mean"]*100, data[key+"_std"]*100
        bars = ax.bar([0, 1], means, yerr=stds, capsize=4, color=[BLUE, TEAL], width=.6)
        for i, bar in enumerate(bars):
            ax.text(i, means.iloc[i]+stds.iloc[i]+3, f"{means.iloc[i]:.1f}%", ha="center")
        ax.set(xticks=[0, 1], xticklabels=["Text-only", "Graph + text"], title=title,
               ylim=(0, 108), ylabel="Success / all attempts (%)")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Toy labels only · matched training epochs · mean ± SD, 3 seeds", fontsize=12)
    save(fig, "readme_multiview")


def candidates():
    frame = pd.read_csv(ROOT / "results/generations/real_001.csv")
    frame["raw_index"] = np.arange(len(frame))
    valid = frame.loc[frame.valid].copy()
    valid["canonical"] = valid.smiles.map(canonical)
    # Take early raw candidates: never rank this illustration by oracle performance.
    chosen = valid.drop_duplicates("canonical").head(6)
    legends = [f"Raw #{r.raw_index+1} | {'PASS' if r.success else 'MISS'} | {'novel' if r.novel else 'seen'}\n"
               f"Pred. Tg {r.pred_Tg:.1f} C; density {r.pred_Density:.3f} g/cm3"
               for r in chosen.itertuples()]
    image = Draw.MolsToGridImage([polymer_mol(s) for s in chosen.smiles], molsPerRow=2,
                                subImgSize=(650, 280), legends=legends)
    image.save(OUT / "readme_real_candidates.png")
    chosen.to_csv(ROOT / "results/tables/readme_candidate_selection.csv", index=False)


def main():
    import os
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.labelcolor": "#23494d", "font.size": 10})
    for kind, run, table in [("toy", "run_001", "baseline_comparison"),
                             ("real", "real_001", "real_baseline_comparison")]:
        training_chart(kind)
        property_chart(pd.read_csv(f"results/generations/{run}.csv"),
                       read_json(f"results/generations/{run}.metadata.json"), kind)
        baseline_chart(f"results/tables/{table}.csv", kind)
    coverage()
    oracle()
    ood()
    multiview()
    candidates()
    print(f"Static README figures written to {OUT}; no training or web server required.")


if __name__ == "__main__":
    main()
