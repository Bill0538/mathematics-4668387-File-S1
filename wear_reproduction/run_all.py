#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.1.3", "scipy==1.15.3", "pydantic==2.10.3", "torch==2.9.1"]
# [tool.uv.sources]
# torch = { index = "pytorch" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
"""Run with uv run --script wear_reproduction/run_all.py."""
import os
import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run([sys.executable, "-B", "-m", "wear_reproduction.reproduce"],
                   cwd=Path(__file__).resolve().parent.parent, check=True)
