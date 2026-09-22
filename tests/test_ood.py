import numpy as np
import pandas as pd
import pytest
from polygen.common import PROPERTIES
from polygen.data.ood import make_ood, check_ood

def test_holdout_and_leak_detection(tmp_path):
    rng = np.random.default_rng(8)
    df = pd.DataFrame({"smiles": ["*"+"C"*n+"*" for n in range(2, 92)],
                       **{p: rng.normal(size=90) for p in PROPERTIES}})
    source = tmp_path / "source.csv"
    df.to_csv(source, index=False)
    root = tmp_path / "split"
    assert make_ood(source, root)["OOD_overlap"] == 0
    train = pd.read_csv(root / "train.csv")
    held = pd.read_csv(root / "test_ood.csv")
    pd.concat([train, held.iloc[:1]]).to_csv(root / "train.csv", index=False)
    with pytest.raises(ValueError, match="leakage"):
        check_ood(root)
