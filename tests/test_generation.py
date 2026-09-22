import numpy as np
import pandas as pd
import pytest
from polygen.evaluation.generation import assess, parse_targets

class Oracle:
    eligible = ["Tg", "Density"]
    def predict(self, strings, properties):
        return {p: np.array([150. if p == "Tg" else 1.1 for _ in strings]) for p in properties}

def test_metrics_and_canonical_novelty():
    frame = pd.DataFrame({"smiles": ["[*]CC[*]", "*CC*", "*CO*", "bad"], "ended_with_eos": [True]*4})
    df, m = assess(frame, ["*CC*"], Oracle(), {"Tg": 150, "Density": 1.1})
    assert m["Validity"] == .75 and m["Uniqueness"] == 2/3
    assert m["Novelty"] == 1/3 and m["Success_Rate"] == .75
    assert m["MAE_Tg"] == 0 and 0 <= m["Diversity"] <= 1

def test_all_invalid_reports_undefined_mae():
    _, m = assess(pd.DataFrame({"smiles": ["invalid"]}), [], Oracle(), {"Tg": 150})
    assert m["Validity"] == 0 and m["Property_MAE"] is None
    assert m["Success_Rate"] == 0 and m["Diversity"] is None

def test_truncated_output_is_invalid():
    df, m = assess(pd.DataFrame({"smiles": ["*CC*"], "ended_with_eos": [False]}), [])
    assert m["Validity"] == 0

def test_targets():
    assert parse_targets(["Tg=150", "Density=1.1"]) == {"Tg": 150., "Density": 1.1}
    with pytest.raises(ValueError):
        parse_targets(["Tg=nan"])
