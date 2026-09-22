import numpy as np
import pandas as pd
from polygen.common import PROPERTIES
from polygen.data.real import prepare_properties, prepare_pi1m
from polygen.chemistry.features import canonical

def test_real_cleaning_and_duplicate_aggregation(tmp_path):
    ss = ["*"+"C"*i+"O*" for i in range(2, 22)]
    df = pd.DataFrame({"SMILES": ss + ["*OCC*", "invalid"], **{p: np.arange(22, dtype=float) for p in PROPERTIES}})
    raw = tmp_path / "raw.csv"
    df.to_csv(raw, index=False)
    result = prepare_properties(raw, tmp_path / "prepared")
    assert len(result) == 20
    assert result.loc[result.smiles == canonical("*CCO*"), "Tg"].iloc[0] == 10

def test_pi1m_excludes_holdouts(tmp_path):
    raw = tmp_path / "pi1m.csv"
    pd.DataFrame({"SMILES": ["*"+"C"*i+"*" for i in range(2, 112)]}).to_csv(raw, index=False)
    exclude = tmp_path / "exclude.csv"
    pd.DataFrame({"smiles": ["*CC*"]}).to_csv(exclude, index=False)
    result = prepare_pi1m(raw, tmp_path / "prepared", samples=100, exclude=[str(exclude)])
    assert canonical("*CC*") not in set(result.smiles)
    assert len(result) == 100 and result[PROPERTIES].isna().all().all()
