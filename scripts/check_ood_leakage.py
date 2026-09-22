import argparse
from polygen.data.ood import check_ood
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--directory", default="data/processed/ood")
    check_ood(p.parse_args().directory)
