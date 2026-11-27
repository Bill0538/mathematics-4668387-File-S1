# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.1.3", "scipy==1.15.3", "pydantic==2.10.3",
#   "torch==2.9.1", "pytest==8.3.5",
# ]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# ///
"""Build the public revision results in the pinned CPU environment."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    subprocess.run(
        [sys.executable, "-B", "-m", "wear_reproduction.reproduce_revision", *sys.argv[1:]],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
