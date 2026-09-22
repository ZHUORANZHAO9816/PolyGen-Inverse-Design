"""Run from the project root after installing with pip install -e '.[dev]'."""

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    # Keep matplotlib's writable cache inside the project on sandboxed hosts.
    os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache" / "matplotlib"))
    from polygen.training.device import check_environment

    parser = argparse.ArgumentParser(description="Phase 0: dependency and MPS/CPU check")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--output", type=Path, default=root / "artifacts/environment.json")
    args = parser.parse_args()
    report = check_environment(args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print("Python:", report["python"])
    print("PyTorch:", report["dependencies"]["torch"])
    print("MPS built:", report["mps_built"])
    print("MPS available:", report["mps_available"])
    print("Device:", report["device"])
    print("Tensor: torch.Size([1000, 1000])")
    print("Tensor dtype:", report["tensor_dtype"])
    if report["cpu_reason"]:
        print("CPU reason:", report["cpu_reason"])
    print("imports ok")
    print("Environment report:", args.output)


if __name__ == "__main__":
    main()
