import argparse
from polygen.evaluation.experiments import ood_experiment
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ood.yaml")
    ood_experiment(p.parse_args().config)
