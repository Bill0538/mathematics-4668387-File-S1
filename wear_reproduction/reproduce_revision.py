"""Regenerate public analyses; an optional custodian input enables soft-PINN fits."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import PACKAGE


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--private-forcing", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.private_forcing is not None and not args.private_forcing.is_file():
        parser.error("--private-forcing must name an existing custodian input")
    started = time.perf_counter()
    environment = os.environ.copy()
    environment.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    original_environment = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        original_environment.pop(name, None)
    worker_option = ["--workers", str(args.workers)]
    sensitivity = worker_option.copy()
    if args.private_forcing is not None:
        sensitivity += ["--private-forcing", str(args.private_forcing.resolve())]
    commands = [
        ("reproduce", []),
        ("exposure_sensitivity", []),
        ("restoration_sensitivity", []),
        ("margin_life", []),
        ("weight_recovery", []),
        ("design_recovery", []),
        ("shutdown_sensitivity", []),
        ("large_error_stress", []),
        ("max_wear_sensitivity", []),
        ("pinn_sensitivity", sensitivity),
        ("depth_sensitivity", worker_option),
        ("pinn_benchmark", []),
        ("compare_revision", []),
    ]
    for module, options in commands:
        subprocess.run(
            [sys.executable, "-B", "-m", f"wear_reproduction.{module}", *options],
            cwd=PACKAGE,
            env=original_environment if module == "reproduce" else environment,
            check=True,
        )
    subprocess.run([sys.executable, "-B", "-m", "pytest", "tests", "-q"],
                   cwd=PACKAGE, env=environment, check=True)
    print(f"FULL_REVISION_REPRODUCTION_PASS elapsed_seconds={time.perf_counter() - started:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
