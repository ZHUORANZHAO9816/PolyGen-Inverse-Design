import argparse
from polygen.evaluation.generation import evaluate_file
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/generations/run_001.csv")
    p.add_argument("--output", default="results/tables/generation_metrics.csv")
    a = p.parse_args()
    evaluate_file(a.input, a.output)
