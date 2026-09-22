import argparse
from polygen.data.ood import make_ood
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/toy/toy_polymers.csv")
    p.add_argument("--output", default="data/processed/ood")
    p.add_argument("--property-a", default="Tg")
    p.add_argument("--property-b", default="Density")
    p.add_argument("--holdout", default="high-low")
    p.add_argument("--seed", type=int, default=42)
    make_ood(**vars(p.parse_args()))
