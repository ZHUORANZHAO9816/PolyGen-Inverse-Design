import argparse
from polygen.training.engine import train
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/conditional_m2.yaml")
    train(p.parse_args().config, conditional=True)
