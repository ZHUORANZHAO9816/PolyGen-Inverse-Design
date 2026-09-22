import numpy as np
import pandas as pd
from polygen.common import PROPERTIES
from polygen.chemistry.features import canonical, polymer_mol
from polygen.data.processing import split_frame, PropertyScaler, audit

def test_equivalent_smiles_cannot_cross_splits():
    ss = ["*" + "C"*n + "O*" for n in range(2, 25)]
    df = pd.DataFrame({"smiles": ss + ["*OC" + "C"*n + "*" for n in range(1, 24)]})
    parts = split_frame(df)
    keys = [set(x.smiles.map(canonical)) for x in parts.values()]
    assert not (keys[0] & keys[1] or keys[0] & keys[2] or keys[1] & keys[2])

def test_scaler_missing_values_and_train_only():
    train = pd.DataFrame({p: [1., 3., np.nan] for p in PROPERTIES})
    scaler = PropertyScaler.fit(train)
    z, mask = scaler.transform([[101, np.nan, 1, 3, np.nan]])
    np.testing.assert_allclose(scaler.mean, [2]*5)
    assert z[0, 0] == 99 and z[0, 1] == 0 and mask[0, 1] == 0
    assert np.isfinite(z).all()

def test_coverage_with_missing_labels(tmp_path):
    df = pd.DataFrame({"smiles": ["*CC*", "*CO*"], **{p: [1, np.nan] for p in PROPERTIES}})
    df.to_csv(tmp_path / "x.csv", index=False)
    result = audit(tmp_path / "x.csv", tmp_path)
    assert result["joint_coverage"] == 1
    assert (tmp_path / "property_coverage.csv").exists()

def test_polymer_validity():
    for bad in ["CC", "*CC", "*C(*)C*", "*CC*.*CC*", "", "C(*)C(*)C(*)"]:
        assert polymer_mol(bad) is None
    assert canonical("[*]CCO[*]") == canonical("*OCC*")
