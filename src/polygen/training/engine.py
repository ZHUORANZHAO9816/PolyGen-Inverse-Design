import itertools
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from polygen.common import config, seed_all, write_json, digest, PROPERTIES
from polygen.chemistry.features import canonical
from polygen.data.processing import read_frame, PropertyScaler
from polygen.data.tokenizer import PolymerTokenizer
from polygen.data.dataset import PolymerDataset, collate
from polygen.models.transformer import PolymerLM
from polygen.training.device import select_device


def evaluate_loss(model, loader, device):
    model.eval()
    total, count = 0., 0
    with torch.no_grad():
        for batch in loader:
            x, y, v, m = [t.to(device) for t in batch]
            logits = model(x, v, m)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum")
            total += loss.item()
            count += y.ne(-100).sum().item()
    return total / max(count, 1)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    tokenizer = PolymerTokenizer(checkpoint["vocab"])
    model = PolymerLM(len(tokenizer), **checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), tokenizer, checkpoint


def train(config_path, conditional=False):
    cfg = config(config_path) if not isinstance(config_path, dict) else config_path
    seed = int(cfg.get("seed", 42))
    seed_all(seed)
    requested = cfg.get("device", "auto")
    # 'mps' in training configs means prefer MPS as documented, with logged CPU fallback.
    device, reason = select_device("auto" if requested == "mps" else requested)
    if reason:
        print("Device note:", reason, flush=True)
    train_path, valid_path = cfg["data"]["train"], cfg["data"]["valid"]
    frame, valid_frame = read_frame(train_path), read_frame(valid_path)
    if set(frame.smiles.map(canonical)) & set(valid_frame.smiles.map(canonical)):
        raise ValueError("Train/validation structure leakage")
    if cfg["data"].get("test"):
        test_keys = set(read_frame(cfg["data"]["test"]).smiles.map(canonical))
        if test_keys & (set(frame.smiles.map(canonical)) | set(valid_frame.smiles.map(canonical))):
            raise ValueError("Train/validation/test structure leakage")
    if cfg.get("max_samples"):
        frame = frame.sample(min(len(frame), cfg["max_samples"]), random_state=seed).reset_index(drop=True)
    scaler = PropertyScaler.fit(frame)
    pretrained = cfg.get("pretrained")
    if conditional and not pretrained:
        raise ValueError("Conditional training requires a pretrained LM checkpoint")
    if pretrained:
        _, tokenizer, prior = load_model(pretrained)
        if prior["model_config"]["conditional"]:
            raise ValueError("Use an unconditional LM as the pretrained prior")
        model_cfg = dict(prior["model_config"])
        if cfg.get("adapt_vocabulary", False):
            extra = set()
            for s in frame.smiles:
                extra.update(tokenizer.tokenize(s))
            tokenizer = PolymerTokenizer(tokenizer.vocab + sorted(extra - set(tokenizer.vocab)))
        if cfg.get("adapt_length", False):
            lengths = [len(tokenizer.encode(s)) for s in frame.smiles]
            model_cfg["max_length"] = min(160, max(model_cfg["max_length"], int(math.ceil(np.percentile(lengths, 95)))))
        # No overlapping holdouts may have appeared in unsupervised pretraining.
        forbidden = set(valid_frame.smiles.map(canonical))
        if cfg["data"].get("test"):
            forbidden |= set(read_frame(cfg["data"]["test"]).smiles.map(canonical))
        overlap = forbidden & set(prior["train_smiles"])
        if overlap:
            raise ValueError(f"Pretraining/holdout leakage: {len(overlap)} structures")
    else:
        tokenizer = PolymerTokenizer.fit(frame.smiles)
        model_cfg = dict(cfg["model"])
        lengths = [len(tokenizer.encode(s)) for s in frame.smiles]
        if cfg.get("auto_length", True):
            model_cfg["max_length"] = max(8, min(int(math.ceil(np.percentile(lengths, 95))), model_cfg.get("max_length", 160), 160))
    model_cfg["conditional"] = conditional
    model = PolymerLM(len(tokenizer), **model_cfg)
    if pretrained:
        transferred = dict(prior["state_dict"])
        destination = model.state_dict()
        for key, value in transferred.items():
            if value.shape != destination[key].shape:
                if key not in {"token_embedding.weight", "head.weight", "position_embedding.weight"} or value.shape[1:] != destination[key].shape[1:] or value.shape[0] > destination[key].shape[0]:
                    raise ValueError(f"Incompatible pretrained tensor: {key}")
                expanded = destination[key].clone()
                expanded[:len(value)] = value
                transferred[key] = expanded
        missing, unexpected = model.load_state_dict(transferred, strict=False)
        if unexpected or any(not k.startswith("property_encoder.") for k in missing):
            raise ValueError(f"Incompatible pretrained checkpoint: {missing}, {unexpected}")
    model.to(device)
    train_ds = PolymerDataset(frame, tokenizer, scaler, model_cfg["max_length"])
    valid_ds = PolymerDataset(valid_frame, tokenizer, scaler, model_cfg["max_length"])
    allowed = cfg.get("condition_properties", PROPERTIES)
    if not allowed or set(allowed) - set(PROPERTIES):
        raise ValueError("Invalid condition_properties")
    if conditional:
        keep = np.asarray([p in allowed for p in PROPERTIES], dtype=np.float32)
        for dataset in [train_ds, valid_ds]:
            dataset.rows = [(ids, v, m*keep) for ids, v, m in dataset.rows]
    tc = cfg["training"]
    batch_size = tc["batch_size"]
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))
    monitor = DataLoader(train_ds, batch_size=batch_size, num_workers=0, collate_fn=collate)
    validation = DataLoader(valid_ds, batch_size=batch_size, num_workers=0, collate_fn=collate)
    lr = tc.get("learning_rate", tc.get("lr", .0003))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    out = Path(cfg["output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    experiment = Path(cfg.get("experiment_dir", f"results/experiments/{out.stem}"))
    experiment.mkdir(parents=True, exist_ok=True)
    write_json(experiment / "resolved_config.json", cfg)
    tokenizer.save(experiment / "tokenizer.json")
    write_json(cfg.get("scaler_output", experiment / "property_scaler.json"), scaler.to_dict())
    initial = evaluate_loss(model, monitor, device)
    initial_valid = evaluate_loss(model, validation, device)
    best, step = float("inf"), 0
    history = []
    start = time.monotonic()
    print(f"initial_loss={initial:.4f} initial_valid={initial_valid:.4f} device={device} parameters={sum(p.numel() for p in model.parameters())} max_length={model_cfg['max_length']} dropped={train_ds.dropped}", flush=True)
    allowed_mask = torch.tensor([p in allowed for p in PROPERTIES], dtype=torch.float32, device=device)
    for epoch in range(tc["epochs"]):
        model.train()
        iterator = iter(loader)
        accum = int(tc.get("gradient_accumulation_steps", 1))
        if accum < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        seen = 0
        epoch_start = time.monotonic()
        while group := list(itertools.islice(iterator, accum)):
            optimizer.zero_grad(set_to_none=True)
            n_tokens = sum(int(b[1].ne(-100).sum()) for b in group)
            group_loss = 0.
            for batch in group:
                x, y, v, m = [t.to(device) for t in batch]
                if conditional:
                    m = m * allowed_mask
                    m = m * (torch.rand_like(m) >= tc.get("condition_dropout", .25))
                logits = model(x, v, m)
                loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="sum") / n_tokens
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; stopping gate")
                loss.backward()
                group_loss += loss.item()
                seen += len(x)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            step += 1
            if step % tc.get("log_every", 10) == 0:
                print(f"epoch={epoch+1} step={step} loss={group_loss:.4f} lr={lr} samples/sec={seen/max(time.monotonic()-epoch_start,.001):.1f} elapsed={time.monotonic()-start:.1f}s device={device}", flush=True)
        train_loss = evaluate_loss(model, monitor, device)
        val_loss = evaluate_loss(model, validation, device)
        history.append({"epoch": epoch+1, "train_loss": train_loss, "valid_loss": val_loss})
        print(f"epoch={epoch+1} train_loss={train_loss:.4f} valid_loss={val_loss:.4f}", flush=True)
        ckpt = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "model_config": model_cfg, "vocab": tokenizer.vocab, "scaler": scaler.to_dict(),
                "seed": seed, "epoch": epoch+1, "valid_loss": val_loss,
                "train_smiles": sorted(set(frame.smiles.map(canonical)) | (set(prior["train_smiles"]) if pretrained else set())),
                "train_source": str(train_path), "train_sha256": digest(train_path),
                "condition_properties": allowed if conditional else [],
                "pretrained": str(pretrained) if pretrained else None}
        torch.save(ckpt, out.with_name(out.stem + "_last.pt"))
        if val_loss < best:
            best = val_loss
            torch.save(ckpt, out)
    report = {"initial_loss": initial, "final_loss": train_loss,
              "initial_valid_loss": initial_valid, "final_valid_loss": val_loss, "best_valid_loss": best,
              "device": str(device), "cpu_reason": reason, "seed": seed,
              "parameters": sum(p.numel() for p in model.parameters()), "max_length": model_cfg["max_length"],
              "train_rows": len(train_ds), "valid_rows": len(valid_ds), "train_dropped": train_ds.dropped,
              "valid_dropped": valid_ds.dropped, "elapsed_seconds": time.monotonic()-start,
              "checkpoint": str(out), "passed": bool(train_loss < initial and math.isfinite(val_loss) and val_loss < initial_valid*1.2)}
    write_json(experiment / "training.json", report)
    pd.DataFrame(history).to_csv(experiment / "loss.csv", index=False)
    if not report["passed"]:
        raise RuntimeError(f"Training gate failed: {report}")
    print(f"Gate {'6' if conditional else '4'} training PASS: {out}", flush=True)
    return report
