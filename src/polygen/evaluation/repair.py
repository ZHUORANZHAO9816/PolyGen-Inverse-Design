"""One-edit structural hypotheses for invalid, completed repeat units."""
from collections import Counter
import re

from polygen.chemistry.features import canonical
from polygen.data.tokenizer import PolymerTokenizer


def edits(tokens):
    """Enumerate single-token edits that can restore ring/branch balance."""
    ring = Counter(t for t in tokens if re.fullmatch(r"\d|%\d\d", t))
    odd = {t for t, n in ring.items() if n % 2}
    depth = tokens.count("(") - tokens.count(")")
    if depth and not odd and abs(depth) == 1:
        remove, add = ({"("}, {")"}) if depth > 0 else ({")"}, {"("})
    elif not depth and len(odd) == 1:
        remove = add = odd
    elif not depth and len(odd) == 2:
        for i, t in enumerate(tokens):
            if t in odd:
                other, = odd - {t}
                yield "".join(tokens[:i] + [other] + tokens[i+1:])
        return
    else:
        return
    for i, t in enumerate(tokens):
        if t in remove:
            yield "".join(tokens[:i] + tokens[i+1:])
        for marker in add:
            yield "".join(tokens[:i+1] + [marker] + tokens[i+1:])


def repair_one(smiles, ended_with_eos):
    """Accept only a unique valid canonical graph. Never consult a property model."""
    if not ended_with_eos:
        return smiles, "truncated"
    if canonical(smiles) is not None:
        return smiles, "already_valid"
    try:
        tokens = PolymerTokenizer.tokenize(smiles)
    except ValueError:
        return smiles, "unsupported"
    candidates = set()
    for candidate in edits(tokens):
        key = canonical(candidate)
        if key is not None:
            candidates.add(key)
            if len(candidates) > 1:
                return smiles, "ambiguous"
    if not candidates:
        return smiles, "no_solution"
    return candidates.pop(), "repaired"
