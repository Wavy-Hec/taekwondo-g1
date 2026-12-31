"""Let a trained policy see three more numbers: how far it is from its place next to a partner.

It runs in Isaac Lab's folder, and the new file is the start for train.py --start-from:

    uv run python ~/taekwondo-g1/widen.py logs/rsl_rl/routine-finer/<run>/model_19499.pt wide/model_19499.pt

The new numbers count for nothing at first, so the policy does exactly what it did before. The training then finds out
what they are good for.
"""

import sys
from pathlib import Path

import torch

NEW = 3
FIRST_LAYER = "mlp.0.weight"  # a row for each of its neurons, and a column for each number that the policy sees


def widen(table):
    return torch.cat([table, torch.zeros(len(table), NEW)], dim=1)


old, new = map(Path, sys.argv[1:])
checkpoint = torch.load(old, map_location="cpu")
policy = checkpoint["actor_state_dict"]
size = policy[FIRST_LAYER].shape
policy[FIRST_LAYER] = widen(policy[FIRST_LAYER])
for memory in checkpoint["optimizer_state_dict"]["state"].values():  # it remembers how each weight changed
    for name, value in memory.items():
        if value.shape == size:
            memory[name] = widen(value)
new.parent.mkdir(parents=True, exist_ok=True)
torch.save(checkpoint, new)
print(f"{new}: sees {policy[FIRST_LAYER].shape[1]} numbers instead of {size[1]}")
