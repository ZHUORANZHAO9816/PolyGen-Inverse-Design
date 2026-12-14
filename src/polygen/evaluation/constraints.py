"""Prefix constraints for a single connected, two-ended p-SMILES repeat unit."""
import re

import torch


class RepeatUnitRules:
    """Track syntax per row. RDKit still decides valence and endpoint degree."""

    def __init__(self, tokenizer, batch_size, device):
        self.eos = tokenizer.eos_id
        self.ends = [i for i, t in enumerate(tokenizer.vocab)
                     if t == "*" or re.fullmatch(r"\[\d*\*(:\d+)?\]", t)]
        self.dot = tokenizer.lookup.get(".")
        self.left = tokenizer.lookup.get("(")
        self.right = tokenizer.lookup.get(")")
        self.rings = [i for i, t in enumerate(tokenizer.vocab)
                      if re.fullmatch(r"\d|%\d\d", t)]
        self.open_rings = torch.zeros(batch_size, len(self.rings), dtype=torch.bool, device=device)
        self.depth = torch.zeros(batch_size, dtype=torch.long, device=device)
        self.count = torch.zeros_like(self.depth)
        self.can_end = torch.zeros_like(self.depth, dtype=torch.bool)
        self.bonds = [i for i, t in enumerate(tokenizer.vocab) if t in ("=", "#", "-", ":", "/", "\\")]

    def apply(self, logits):
        """Block impossible next tokens before top-k, without inserting or retrying."""
        if self.dot is not None:
            logits[:, self.dot] = -torch.inf
        if self.right is not None:
            logits[:, self.right].masked_fill_((self.depth == 0) | ~self.can_end, -torch.inf)
        logits[:, self.ends] = logits[:, self.ends].masked_fill(self.count[:, None] >= 2, -torch.inf)
        stop = self.can_end & (self.depth == 0) & (self.count == 2) & ~self.open_rings.any(1)
        logits[:, self.eos].masked_fill_(~stop, -torch.inf)

    def advance(self, token):
        self.can_end.fill_(True)
        for i in self.ends:
            self.count += token.eq(i)
        if self.left is not None:
            self.depth += token.eq(self.left)
            self.can_end &= token.ne(self.left)
        if self.right is not None:
            self.depth -= token.eq(self.right).long()
        for i in self.bonds:
            self.can_end &= token.ne(i)
        for j, i in enumerate(self.rings):
            self.open_rings[:, j] ^= token.eq(i)
