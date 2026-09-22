import argparse
from polygen.data.processing import read_frame
from polygen.data.tokenizer import PolymerTokenizer

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/toy/train.csv")
    p.add_argument("--output", default="artifacts/tokenizer.json")
    a = p.parse_args()
    strings = read_frame(a.input).smiles
    t = PolymerTokenizer.fit(strings)
    assert all(t.decode(t.encode(s)) == s for s in strings)
    t.save(a.output)
    print(f"Gate 3 PASS: {len(t)} tokens, {len(strings)} exact round trips")
