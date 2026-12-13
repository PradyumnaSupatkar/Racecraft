"""Record two-car races between planners for the viewer's race mode: one per circuit, a car 5% better
starting behind. Of several starts it keeps one with a pass, if there is one, so these are highlights,
not typical races; the counts over all starts are saved beside them.  python export_race.py"""
import json
import os

import torch

import tracks
from export import OUT, car_doc
from live import write
from planner import Planner, load_solo
from race import Race

PER, SECONDS, EDGE = 24, 75, 0.05


@torch.no_grad()
def main():
    names = tracks.TRAIN          # the test circuits stay out until the method is final
    sim = Race(names, PER * len(names), 2, "cuda", seed=2026, spread=0.0, alone=0.0)
    sim.pace[::2] = 1 + EDGE
    E = sim.E
    # keep only starts with the better car behind: swap the two cars where it is ahead
    ahead = sim.prg.view(E, 2)[:, 0] > sim.prg.view(E, 2)[:, 1]
    flip = torch.where(ahead.repeat_interleave(2), torch.arange(2 * E, device=sim.dev) ^ 1, torch.arange(2 * E, device=sim.dev))
    for k in ("p", "h", "v", "q", "s", "e", "dist", "last", "prg"):
        setattr(sim, k, getattr(sim, k)[flip])
    P = sim.prg.view(E, 2)
    sim.order = (P[:, None] > P[:, :, None]).float()
    plan, live = Planner(sim, load_solo(), (0, 1)), torch.ones(E, dtype=torch.bool, device=sim.dev)
    base = sim.s - sim.prg                              # so that distance reads as a place on the circuit
    rows, lasted, passed, touch = [], torch.zeros(E, device=sim.dev), torch.full((E,), 1e9, device=sim.dev), torch.zeros(E, device=sim.dev)
    close = torch.zeros(E, device=sim.dev)
    for t in range(int(SECONDS / sim.DT)):
        act = plan.act()
        rows.append(torch.stack([sim.p[:, 0], sim.p[:, 1], sim.h, sim.v, act[:, 1], sim.q, sim.prg + base], 1).cpu())
        _, off = sim.step(act)
        passed = torch.where(live & sim.passed[:, 0, 1] & (passed > 1e8), torch.full_like(passed, t * sim.DT), passed)
        touch = torch.maximum(touch, sim.hit.view(E, 2).amax(1) * live)
        close += live * ((sim.prg.view(E, 2)[:, 0] - sim.prg.view(E, 2)[:, 1]).abs() < 12)
        live = live & ~off.view(E, 2).any(1) & ~sim.crash
        lasted += live
    X = torch.stack(rows).numpy()
    os.makedirs(os.path.join(OUT, "race"), exist_ok=True)
    index = []
    for j, n in enumerate(names):
        mine = [r for r in range(E) if int(sim.track[2 * r]) == j]
        ok = [r for r in mine if bool(live[r])] or mine
        got = [r for r in ok if 8 < float(passed[r]) < SECONDS - 5]
        r = max(got or ok, key=lambda r: float(close[r]))        # the closest fight
        end = int(lasted[r]) + 1
        cars = [{**car_doc(0, {"rows": X[:, 2 * r + c], "cross": [], "off": False}, end, 0), "name": nm}
                for c, nm in ((1, "Car ahead"), (0, "Chasing car, 5% better"))]
        info = {"name": n, "passes": sum(float(passed[r]) < 1e8 for r in mine), "starts": len(mine),
                "passed_at": round(float(passed[r]), 1) if got else None, "touch": round(float(touch[r]), 1)}
        write(os.path.join("..", "race", n + ".json"), {**info, "cars": cars})
        index.append(info)
        print(info, flush=True)
    write(os.path.join("..", "race", "index.json"), index)


if __name__ == "__main__":
    main()
