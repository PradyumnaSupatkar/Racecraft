"""Train the repeat runs (seeds 1 and 2) with solo3's settings, one after the other. Safe to stop at any
time, also by shutting down: run it again and it carries on from the last save (every 50 iterations)."""
import os
import subprocess
import sys

import torch

ITERS = 2500
for seed in (1, 2):
    out = f"checkpoints/solo3_s{seed}"
    state = os.path.join(out, "state.pt")
    if os.path.exists(state) and torch.load(state, map_location="cpu", weights_only=False)["iter"] >= ITERS:
        print(f"seed {seed}: already finished")
        continue
    print(f"seed {seed}: training", flush=True)
    r = subprocess.run([sys.executable, "train.py", "--iters", str(ITERS), "--seed", str(seed), "--out", out, "--resume"])
    if r.returncode:
        sys.exit(f"seed {seed} stopped early; run this again to carry on")
print("both finished")
