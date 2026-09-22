import argparse
from polygen.data.processing import create_toy

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/toy/toy_polymers.csv")
    p.add_argument("--rows", type=int, default=800)
    p.add_argument("--seed", type=int, default=42)
    create_toy(**vars(p.parse_args()))
