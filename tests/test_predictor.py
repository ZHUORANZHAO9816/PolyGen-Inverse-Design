import pytest
from polygen.common import write_json
from polygen.models.predictor import PropertyOracle
from polygen.chemistry.features import features

def test_features_and_rejected_oracle(tmp_path):
    assert features("*CC*").shape == (522,)
    write_json(tmp_path / "manifest.json", {"eligible_properties": []})
    oracle = PropertyOracle(tmp_path)
    with pytest.raises(ValueError, match="rejected"):
        oracle.predict(["*CC*"], ["Tg"])


def test_property_eligibility_is_independent_of_test_labels(tmp_path):
    import numpy as np
    import pandas as pd
    from polygen.models.predictor import train_predictors

    paths = {}
    for name, sizes in (("train", range(2, 42, 2)), ("valid", range(3, 32, 4)),
                        ("test", range(5, 34, 4))):
        paths[name] = tmp_path / f"{name}.csv"
        y = np.array(list(sizes), dtype=float)
        if name == "test":
            y = -y
        pd.DataFrame({"smiles": ["*" + "C" * i + "*" for i in sizes], "Tg": y}).to_csv(
            paths[name], index=False)
    metrics = train_predictors(dict(data=paths, output=tmp_path, metrics=tmp_path / "metrics.csv",
                                    n_estimators=12))
    assert metrics.loc[metrics.split == "test", "R2"].item() < 0
    assert PropertyOracle(tmp_path).eligible == ["Tg"]
