import pytest
from polygen.data.tokenizer import PolymerTokenizer

@pytest.mark.parametrize("s", ["[*]CC(C)O[*]", "[*]C(Cl)C(Br)[*]", "[*]C[NH+]C[*]", "*C#CC=C*", "*c1ccccc1*", "*C%12CCCCC%12*"])
def test_round_trip(s, tmp_path):
    t = PolymerTokenizer.fit([s])
    t.save(tmp_path / "tokens.json")
    assert PolymerTokenizer.load(tmp_path / "tokens.json").decode(t.encode(s)) == s

def test_lexical_tokens():
    assert PolymerTokenizer.tokenize("[*]C(Cl)C(Br)[NH+][*]") == ["[*]", "C", "(", "Cl", ")", "C", "(", "Br", ")", "[NH+]", "[*]"]

def test_invalid_and_unknown_are_explicit():
    t = PolymerTokenizer()
    with pytest.raises(ValueError):
        t.encode("CC hello")
    with pytest.raises(ValueError, match="Unknown"):
        t.encode("[Xe]")
