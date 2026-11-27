"""Restore original manufactured pilot tensors without executing training."""
import json
from pathlib import Path

import torch

from .common import OUT
from .pinn_core import IntegralNet


def main() -> None:
    values = json.loads(Path(__file__).with_name("pilot_state.json").read_text())
    state = {key: torch.tensor(value, dtype=torch.float64) for key, value in values.items()}
    model = IntegralNet(__import__("numpy").full((3, 10), 5.))
    model.load_state_dict(state, strict=True)
    path = OUT / "results/pinn_pilot.pt"
    path.parent.mkdir(exist_ok=True, parents=True)
    torch.save(state, path)
    print("PILOT_CHECKPOINT_RESTORED", flush=True)


if __name__ == "__main__":
    main()
