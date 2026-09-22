"""Optional V2: repeat-unit graph/text contrastive alignment with LM preservation."""
import torch
from torch import nn
from torch.nn import functional as F
from polygen.chemistry.features import polymer_mol


def graph_batch(strings, device="cpu"):
    mols = [polymer_mol(s) for s in strings]
    if any(m is None for m in mols):
        raise ValueError("Invalid polymer graph")
    n = max(m.GetNumAtoms() for m in mols)
    x = torch.zeros(len(mols), n, 8, dtype=torch.float32)
    adjacency = torch.zeros(len(mols), n, n, dtype=torch.float32)
    mask = torch.zeros(len(mols), n, dtype=torch.float32)
    for i, mol in enumerate(mols):
        for atom in mol.GetAtoms():
            j = atom.GetIdx()
            x[i, j] = torch.tensor([atom.GetAtomicNum()/100, atom.GetDegree()/4,
                atom.GetFormalCharge()/4, float(atom.GetIsAromatic()), atom.GetTotalNumHs()/4,
                atom.GetMass()/200, float(atom.IsInRing()), float(atom.GetAtomicNum() == 0)])
            mask[i, j] = 1
            adjacency[i, j, j] = 1
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adjacency[i, a, b] = adjacency[i, b, a] = bond.GetBondTypeAsDouble()
    degree = adjacency.sum(-1).clamp_min(1).rsqrt()
    adjacency = adjacency * degree[:, :, None] * degree[:, None, :]
    return x.to(device), adjacency.to(device), mask.to(device)


class GraphEncoder(nn.Module):
    def __init__(self, output_dim=96):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 64), nn.Linear(64, 64), nn.Linear(64, 64)])
        self.project = nn.Linear(64, output_dim)

    def forward(self, x, adjacency, mask):
        for layer in self.layers:
            x = F.gelu(layer(torch.bmm(adjacency, x)))
        pooled = (x*mask[:, :, None]).sum(1)/mask.sum(1, keepdim=True).clamp_min(1)
        return self.project(pooled)


def contrastive_loss(graph, text, temperature=.1):
    logits = F.normalize(graph, dim=-1) @ F.normalize(text, dim=-1).T / temperature
    target = torch.arange(len(graph), device=graph.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))/2
