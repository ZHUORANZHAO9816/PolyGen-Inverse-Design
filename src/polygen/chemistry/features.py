"""RDKit validity, canonical identity and independent oracle features."""
import numpy as np
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator

DESCRIPTORS = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
               Descriptors.NumHDonors, Descriptors.NumHAcceptors,
               Descriptors.NumRotatableBonds, Descriptors.RingCount,
               Descriptors.FractionCSP3, Descriptors.HeavyAtomCount,
               Descriptors.NumAromaticRings]
GENERATOR = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)


def polymer_mol(smiles):
    if not isinstance(smiles, str) or not smiles:
        return None
    with rdBase.BlockLogs():
        mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    stars = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2 or any(a.GetDegree() != 1 for a in stars):
        return None
    if mol.GetNumHeavyAtoms() < 1:
        return None
    return mol


def canonical(smiles):
    mol = polymer_mol(smiles)
    if mol is None:
        return None
    # Atom maps do not define polymer identity.
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)


def fingerprint(smiles):
    mol = polymer_mol(smiles)
    if mol is None:
        raise ValueError(f"Invalid two-terminal polymer: {smiles}")
    return GENERATOR.GetFingerprint(mol)


def features(smiles):
    mol = polymer_mol(smiles)
    if mol is None:
        raise ValueError(f"Invalid two-terminal polymer: {smiles}")
    bits = np.zeros(512, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(GENERATOR.GetFingerprint(mol), bits)
    values = np.array([f(mol) for f in DESCRIPTORS], dtype=np.float32)
    result = np.concatenate([values, bits])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite molecular features")
    return result
