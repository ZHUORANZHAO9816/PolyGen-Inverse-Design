import argparse
from polygen.data.real import prepare_pi1m
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/PI1M.csv")
    p.add_argument("--output", default="data/processed/pi1m")
    p.add_argument("--samples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude", action="append", default=[])
    prepare_pi1m(**vars(p.parse_args()))
