import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from xgboost import XGBRegressor


def test_polymer_parse_and_features():
    mol = Chem.MolFromSmiles("[*]CC(C)O[*]")
    assert mol is not None
    assert sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()) == 2
    assert Descriptors.MolWt(mol) > 0
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprint = generator.GetFingerprint(mol)
    assert fingerprint.GetNumBits() == 2048
    assert fingerprint.GetNumOnBits() > 0


def test_xgboost_native_runtime():
    # Verify libomp/native loading with an actual fit, independent of polymer data.
    x = np.arange(24, dtype=np.float32).reshape(12, 2)
    y = x[:, 0] * 0.5
    model = XGBRegressor(n_estimators=2, max_depth=2, n_jobs=1, random_state=42)
    model.fit(x, y)
    predictions = model.predict(x)
    assert predictions.shape == (12,)
    assert np.isfinite(predictions).all()
