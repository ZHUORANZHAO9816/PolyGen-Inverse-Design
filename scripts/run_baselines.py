import argparse
from polygen.evaluation.experiments import baselines
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/experiments.yaml")
    baselines(p.parse_args().config)
