import argparse
from polygen.models.predictor import train_predictors
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/predictor.yaml")
    train_predictors(p.parse_args().config)
