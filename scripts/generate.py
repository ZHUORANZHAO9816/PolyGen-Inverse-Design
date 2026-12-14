import argparse
from polygen.evaluation.generation import generate, parse_targets

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/conditional_best.pt")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--target", action="append", default=[])
    p.add_argument("--output", default="results/generations/run_001.csv")
    p.add_argument("--oracle-dir", default="checkpoints/property_predictors")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=.85)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    p.add_argument("--constrained", action="store_true", help="Apply repeat-unit prefix rules before top-k")
    a = p.parse_args()
    generate(a.checkpoint, a.num_samples, parse_targets(a.target), a.output, a.oracle_dir,
             a.seed, a.temperature, a.top_k, a.device, constrained=a.constrained)
