import pandas as pd
import pytest
import torch

from polygen.data.tokenizer import PolymerTokenizer
from polygen.evaluation.constraints import RepeatUnitRules
from polygen.evaluation.decoding import count_candidates, target_matrix, check_draws
from polygen.evaluation.repair import repair_one


def test_mask_tracks_independent_rows_and_respects_bracket_tokens():
    tok = PolymerTokenizer.fit(["[*:1]C%12CCCCC%12[*:2]", "*C(*)"])
    rules = RepeatUnitRules(tok, 2, "cpu")
    for a, b in zip(["[*:1]", "C", "%12", "C", "[*:2]"], ["*", "C", "(", "*", ")"]):
        rules.advance(torch.tensor([tok.lookup[a], tok.lookup[b]]))
    logits = torch.zeros(2, len(tok))
    rules.apply(logits)
    assert torch.isneginf(logits[:, tok.lookup["."]]).all()
    assert torch.isneginf(logits[:, tok.lookup["*"]]).all()
    assert torch.isneginf(logits[:, tok.lookup[")"]]).all()
    assert torch.isneginf(logits[0, tok.eos_id]) and logits[1, tok.eos_id] == 0


def test_rules_do_not_block_valid_sequences():
    for s in ["*c1ccc(*)cc1", "*C(=O)N*", "*C%12CCCCC%12*", "[*:1]C=C[*:2]"]:
        tok = PolymerTokenizer.fit([s])
        rules = RepeatUnitRules(tok, 1, "cpu")
        for i in tok.encode(s)[1:]:
            logits = torch.zeros(1, len(tok))
            rules.apply(logits)
            assert torch.isfinite(logits[0, i])
            rules.advance(torch.tensor([i]))


def test_repair_preserves_ambiguous_and_incomplete_outputs():
    assert repair_one("*c1ccccc2*", True) == ("*c1ccccc1*", "repaired")
    assert repair_one("*C1CCCC*", True) == ("*C1CCCC*", "ambiguous")
    assert repair_one("*C1CCCC*", False) == ("*C1CCCC*", "truncated")
    assert repair_one("[*]CC[*]", True) == ("[*]CC[*]", "already_valid")


def test_cross_target_preserves_invalids_and_deduplicates_globally():
    a = pd.DataFrame(dict(mode=["raw"] * 3, valid=[True, True, False],
                          success=[True, True, False], novel=[True, True, False],
                          identity=["*CO*", "*CO*", None], ended_with_eos=[True, True, False],
                          target_Tg=[100] * 3, pred_Tg=[110, 110, None]))
    b = a.assign(target_Tg=150, success=False)
    assert count_candidates(a)["novel_distinct_hits"] == 1
    m = target_matrix({"a": a, "b": b}, "raw", {"Tg": 20})
    assert m.loc["a", "a"] == m.loc["b", "a"] == 2/3
    assert m.loc["a", "b"] == 0
    with pytest.raises(ValueError, match="success"):
        target_matrix({"a": a.assign(success=True)}, "raw", {"Tg": 20})
    with pytest.raises(ValueError, match="draws"):
        check_draws(a.assign(seed=1, draw=0), {"seeds": [1], "n": 1})
