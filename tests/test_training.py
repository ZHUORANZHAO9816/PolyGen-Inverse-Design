import numpy as np
import pandas as pd
import pytest

from polygen.common import PROPERTIES, read_json
from polygen.training.engine import train, load_model


def frames(tmp_path):
    for name, lo, hi in [("train", 2, 18), ("valid", 18, 22), ("test", 22, 26)]:
        df = pd.DataFrame({"smiles": ["*"+"C"*n+"*" for n in range(lo, hi)],
                           **{p: np.arange(lo, hi, dtype=float) for p in PROPERTIES}})
        df.to_csv(tmp_path / f"{name}.csv", index=False)
    return {n: str(tmp_path / f"{n}.csv") for n in ["train", "valid", "test"]}


def test_train_checkpoint_transfer_extends_vocab_and_positions(tmp_path):
    data = frames(tmp_path)
    cfg = {"seed": 42, "device": "cpu", "data": data, "auto_length": False,
           "model": {"d_model": 24, "n_layers": 1, "n_heads": 4, "d_ff": 48, "dropout": 0., "max_length": 30},
           "training": {"batch_size": 4, "epochs": 2, "learning_rate": .003, "gradient_accumulation_steps": 3},
           "output": str(tmp_path / "lm.pt"), "experiment_dir": str(tmp_path / "lm")}
    assert train(cfg)["passed"]
    _, old_tok, _ = load_model(cfg["output"])
    df = pd.read_csv(data["train"])
    df.loc[0, "smiles"] = "*[SiH2]" + "C"*40 + "*"
    df.loc[1, "smiles"] = "*[SiH2]" + "C"*41 + "*"
    df.to_csv(data["train"], index=False)
    cond = {**cfg, "pretrained": cfg["output"], "adapt_vocabulary": True, "adapt_length": True,
            "output": str(tmp_path / "conditional.pt"), "experiment_dir": str(tmp_path / "conditional")}
    assert train(cond, conditional=True)["passed"]
    model, tok, checkpoint = load_model(cond["output"])
    assert tok.vocab[:len(old_tok)] == old_tok.vocab
    assert "[SiH2]" in tok.lookup and model.max_length > 30
    assert checkpoint["model_config"]["conditional"]
    assert read_json(tmp_path / "conditional/training.json")["train_dropped"]["unknown_tokens"] == 0


def test_training_rejects_holdout_overlap(tmp_path):
    data = frames(tmp_path)
    pd.read_csv(data["train"]).iloc[:2].to_csv(data["test"], index=False)
    with pytest.raises(ValueError, match="leakage"):
        train({"data": data, "device": "cpu"})
