"""SMILES lexical tokens, with strict full-string coverage (not characters)."""
import re
from polygen.common import read_json, write_json

PATTERN = re.compile(r"\[[^\[\]]+\]|Br|Cl|Si|Se|Na|Li|Mg|Ca|Al|@@?|%\d{2}|[BCNOPSFIbcnops*().=#$:/\\+\-0-9]")
SPECIAL = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
BASE = ["[*]", "*", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B",
        "c", "n", "o", "s", "p", "(", ")", "=", "#", "-", "+", ".", "/", "\\", ":", "@", "@@"] + list("0123456789")


class PolymerTokenizer:
    pad_id, bos_id, eos_id, unk_id = range(4)

    def __init__(self, vocab=None):
        self.vocab = list(vocab) if vocab is not None else SPECIAL + sorted(set(BASE))
        if self.vocab[:4] != SPECIAL or len(set(self.vocab)) != len(self.vocab):
            raise ValueError("Invalid tokenizer vocabulary")
        self.lookup = {t: i for i, t in enumerate(self.vocab)}

    @staticmethod
    def tokenize(smiles):
        tokens = PATTERN.findall(smiles)
        if "".join(tokens) != smiles:
            raise ValueError(f"Unsupported SMILES syntax: {smiles}")
        return tokens

    @classmethod
    def fit(cls, strings):
        tokens = set(BASE)
        for s in strings:
            tokens.update(cls.tokenize(s))
        return cls(SPECIAL + sorted(tokens))

    def encode(self, smiles, strict=True):
        tokens = self.tokenize(smiles)
        unknown = set(tokens) - self.lookup.keys()
        if strict and unknown:
            raise ValueError(f"Unknown tokens: {sorted(unknown)}")
        return [self.bos_id] + [self.lookup.get(t, self.unk_id) for t in tokens] + [self.eos_id]

    def decode(self, ids):
        tokens = []
        for i in ids:
            i = int(i)
            if i == self.eos_id:
                break
            if i not in (self.pad_id, self.bos_id):
                tokens.append(self.vocab[i])
        return "".join(tokens)

    def save(self, path):
        write_json(path, {"vocab": self.vocab})

    @classmethod
    def load(cls, path):
        return cls(read_json(path)["vocab"])

    def __len__(self):
        return len(self.vocab)
