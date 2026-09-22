import argparse
from polygen.data.processing import audit

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="results/tables")
    p.add_argument("--prefix", default="toy")
    a = p.parse_args()
    audit(a.input, a.output, a.prefix)
