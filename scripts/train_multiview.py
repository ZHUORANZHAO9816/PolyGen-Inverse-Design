"""A runnable second-version experiment; does not claim improved generation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from polygen.common import seed_all, write_json, config
from polygen.data.processing import read_frame
from polygen.data.dataset import collate
from polygen.models.multiview import GraphEncoder, graph_batch, contrastive_loss
from polygen.training.engine import load_model
from polygen.training.device import select_device
from polygen.chemistry.features import canonical


def run(cfg):
    seed_all(cfg.get("seed", 42))
    device, reason = select_device()
    if reason:
        print(reason)
    lm, tok, ckpt = load_model(cfg["checkpoint"], device)
    if lm.conditional:
        raise ValueError("Multiview alignment starts from an unconditional prior")
    train = read_frame(cfg["train"])
    valid = read_frame(cfg["valid"])
    if set(train.smiles.map(canonical)) & set(valid.smiles.map(canonical)):
        raise ValueError("Graph/text train/validation leakage")
    if set(valid.smiles.map(canonical)) & set(ckpt["train_smiles"]):
        raise ValueError("Prior contains validation structures")
    def usable(frame):
        result = []
        for s in frame.smiles:
            try:
                ids = tok.encode(s)
                if len(ids) <= lm.max_length:
                    result.append((s, ids))
            except ValueError:
                pass
        return result
    train_rows, valid_rows = usable(train), usable(valid)
    graph = GraphEncoder().to(device)
    projection = nn.Linear(ckpt["model_config"]["d_model"], 96).to(device)
    optimizer = torch.optim.AdamW(list(lm.parameters()) + list(graph.parameters()) + list(projection.parameters()), lr=.0001)
    def batch_loss(rows):
        zero = np.zeros(5, dtype=np.float32)
        x, y, _, _ = collate([(ids, zero, zero) for s, ids in rows])
        x, y = x.to(device), y.to(device)
        hidden = lm.encode(x)
        mask = x.ne(0).float()
        text = projection((hidden*mask[:, :, None]).sum(1)/mask.sum(1, keepdim=True))
        g = graph(*graph_batch([s for s, ids in rows], device))
        cl = contrastive_loss(g, text)
        ce = F.cross_entropy(lm.head(hidden).flatten(0, 1), y.flatten(), ignore_index=-100)
        return ce + cfg.get("contrastive_weight", .1)*cl, cl
    def evaluate(rows):
        lm.eval(); graph.eval(); projection.eval()
        losses, weights = [], []
        with torch.no_grad():
            for start in range(0, len(rows), 32):
                b = rows[start:start+32]
                loss, _ = batch_loss(b)
                losses.append(loss.item()); weights.append(len(b))
        return float(np.average(losses, weights=weights))
    initial = evaluate(train_rows)
    best = float("inf")
    root = Path(cfg.get("output", "results/experiments/multiview"))
    root.mkdir(parents=True, exist_ok=True)
    history = []
    rng = np.random.default_rng(cfg.get("seed", 42))
    for epoch in range(cfg.get("epochs", 10)):
        lm.train(); graph.train(); projection.train()
        indices = rng.permutation(len(train_rows))
        for start in range(0, len(indices), 32):
            rows = [train_rows[i] for i in indices[start:start+32]]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = batch_loss(rows)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(lm.parameters()) + list(graph.parameters()) + list(projection.parameters()), 1.)
            optimizer.step()
        current, validation = evaluate(train_rows), evaluate(valid_rows)
        history.append({"epoch": epoch+1, "train_loss": current, "valid_loss": validation})
        print(f"multiview epoch={epoch+1} train={current:.4f} valid={validation:.4f}", flush=True)
        aligned = {**ckpt, "state_dict": {k: v.detach().cpu() for k, v in lm.state_dict().items()},
                   "train_smiles": sorted(set(ckpt["train_smiles"]) | set(train.smiles.map(canonical))),
                   "multiview": cfg.get("contrastive_weight", .1) > 0, "seed": cfg.get("seed", 42)}
        torch.save(aligned, root / "lm_last.pt")
        if validation < best:
            best = validation
            torch.save(aligned, root / "lm_best.pt")
            torch.save({"graph": graph.state_dict(), "projection": projection.state_dict()}, root / "alignment_best.pt")
    pd.DataFrame(history).to_csv(root / "loss.csv", index=False)
    write_json(root / "training.json", {"initial_loss": initial, "final_loss": current,
        "best_valid_loss": best, "passed": current < initial, "train_rows": len(train_rows), "valid_rows": len(valid_rows),
        "graph": "2D repeat-unit graph with dummy endpoints, not a periodic-chain physical simulation",
        "objective": f"autoregressive CE + {cfg.get('contrastive_weight', .1)} * symmetric graph/text InfoNCE",
        "limitation": "Representation prototype. Improvement in conditional generation/OOD requires controlled downstream comparison."})
    if current >= initial:
        raise RuntimeError("Multiview training gate failed")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/multiview.yaml")
    run(config(p.parse_args().config))
