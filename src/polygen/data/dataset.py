import numpy as np
import torch
from torch.utils.data import Dataset
from polygen.common import PROPERTIES


class PolymerDataset(Dataset):
    def __init__(self, frame, tokenizer, scaler, max_length):
        self.rows = []
        self.dropped = {"too_long": 0, "unknown_tokens": 0}
        for row in frame.to_dict("records"):
            try:
                ids = tokenizer.encode(row["smiles"])
            except ValueError:
                self.dropped["unknown_tokens"] += 1
                continue
            if len(ids) > max_length:
                self.dropped["too_long"] += 1
                continue
            values, mask = scaler.transform([row[p] for p in PROPERTIES])
            self.rows.append((ids, values, mask))
        if not self.rows:
            raise ValueError(f"No usable sequences: {self.dropped}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def collate(rows):
    width = max(len(r[0]) for r in rows)
    tokens = torch.zeros(len(rows), width, dtype=torch.long)
    for i, row in enumerate(rows):
        tokens[i, :len(row[0])] = torch.tensor(row[0])
    labels = tokens[:, 1:].clone()
    labels[labels == 0] = -100
    return tokens[:, :-1], labels, torch.from_numpy(np.stack([r[1] for r in rows])), torch.from_numpy(np.stack([r[2] for r in rows]))
