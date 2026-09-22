import argparse
from polygen.data.real import prepare_properties
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/properties.csv")
    p.add_argument("--output", default="data/processed/real")
    p.add_argument("--seed", type=int, default=42)
    prepare_properties(**vars(p.parse_args()))
