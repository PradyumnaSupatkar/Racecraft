"""Record two-car races between planners for the viewer's race mode: one per circuit, a car 5% better
starting behind. Of several starts it keeps one with a pass, if there is one, so these are highlights,
not typical races; the counts over all starts are saved beside them.

  python export_race.py      two cars
  python export_race.py 6    six cars, one lap
  python export_race.py 6 laps=3    six cars, three laps (viewer/data/grid6_3)
  add "soft" for leaders that move out of the way (planner.py)"""
import json
import os
from collections import Counter

import numpy as np
import torch

import tracks
from export import OUT, car_doc
from live import write
from planner import Planner, field, load_solo
from race import SHOW, Race

PER, SECONDS, EDGE = 24, 75, 0.05
LAPS, LIGHTS = 1, 6.0      # laps from the grid; s of waiting for the lights in the recording


@torch.no_grad()
def main(firm=True):
    names = tracks.TRAIN          # the test circuits stay out until the method is final
    sim = Race(names, PER * len(names), 2, "cuda", seed=2026, spread=0.0, alone=0.0, air=SHOW)
    sim.pace[::2] = 1 + EDGE
    E = sim.E
    # keep only starts with the better car behind: swap the two cars where it is ahead
    ahead = sim.prg.view(E, 2)[:, 0] > sim.prg.view(E, 2)[:, 1]
    flip = torch.where(ahead.repeat_interleave(2), torch.arange(2 * E, device=sim.dev) ^ 1, torch.arange(2 * E, device=sim.dev))
    for k in ("p", "h", "v", "q", "s", "e", "dist", "last", "prg"):
        setattr(sim, k, getattr(sim, k)[flip])
    P = sim.prg.view(E, 2)
    sim.order = (P[:, None] > P[:, :, None]).float()
    plan, live = Planner(sim, load_solo(), (0, 1), firm=firm), torch.ones(E, dtype=torch.bool, device=sim.dev)
    base = (sim.s - sim.prg).view(E, 2)[:, :1].expand(E, 2).flatten()      # so that distance reads as a place on the circuit
    rows, lasted, passed, touch = [], torch.zeros(E, device=sim.dev), torch.full((E,), 1e9, device=sim.dev), torch.zeros(E, device=sim.dev)
    close = torch.zeros(E, device=sim.dev)
    for t in range(int(SECONDS / sim.DT)):
        act = plan.act()
        rows.append(torch.stack([sim.p[:, 0], sim.p[:, 1], sim.h, sim.v, act[:, 1], sim.q, sim.prg + base, sim.flap / sim.air.drs if t else sim.q * 0], 1).cpu())
        _, off = sim.step(act)
        passed = torch.where(live & sim.passed[:, 0, 1] & (passed > 1e8), torch.full_like(passed, t * sim.DT), passed)
        touch = torch.maximum(touch, sim.hit.view(E, 2).amax(1) * live)
        close += live * ((sim.prg.view(E, 2)[:, 0] - sim.prg.view(E, 2)[:, 1]).abs() < 12)
        live = live & ~off.view(E, 2).any(1) & ~sim.crash
        lasted += live
    X = torch.stack(rows).numpy()
    folder = "duel" if firm else "duel_soft"
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    index = []
    for j, n in enumerate(names):
        mine = [r for r in range(E) if int(sim.track[2 * r]) == j]
        ok = [r for r in mine if bool(live[r])] or mine
        got = [r for r in ok if 8 < float(passed[r]) < SECONDS - 5]
        r = max(got or ok, key=lambda r: float(close[r]))        # the closest fight
        end = int(lasted[r]) + 1
        cars = [{**car_doc(0, {"rows": X[:, 2 * r + c], "cross": [], "off": False}, end, 0), "name": nm, "w": X[:end, 2 * r + c, 7].astype(int).tolist()}
                for c, nm in ((1, "Car ahead"), (0, "Chasing car, 5% better"))]
        info = {"name": n, "passes": sum(float(passed[r]) < 1e8 for r in mine), "starts": len(mine),
                "passed_at": round(float(passed[r]), 1) if got else None, "touch": round(float(touch[r]), 1)}
        write(os.path.join("..", folder, n + ".json"), {**info, "cars": cars})
        index.append(info)
        print(info, flush=True)
    write(os.path.join("..", folder, "index.json"), index)


def group(cars=6, per=5, firm=True, laps=LAPS):
    """One race per circuit with more cars, over some laps from the grid: of several starts, the one with the most passes in which everybody finishes."""
    names = tracks.TRAIN
    out, events, sim, X = field(load_solo(), cars, names, per * len(names), laps=laps, seed=2026, record=True, firm=firm, air=SHOW, say=100,
                              save=f"runs/grid{cars}_{firm}" + ("" if laps == 1 else f"_{laps}laps") + ".pt")
    tag = "" if laps == 1 else f"_{laps}"            # one lap: grid6; three: grid6_3
    print(cars, "cars", out, flush=True)
    if firm:            # the numbers over all the races, not only the one shown
        by = lambda k: dict(sorted(Counter(e[k] for e in events).items(), key=lambda x: -x[1] if k == "track" else x[0]))  # noqa: E731
        json.dump({"races": per * len(names), "cars": cars, "laps": laps, **out, "passes_by_lap": by("lap"), "passes_by_circuit": by("track"),
                   "after_lap_1_by_circuit": dict(Counter(e["track"] for e in events if e["lap"] > 1).most_common()), "events": events},
                  open(f"reports/grid{cars}.json" if laps == 1 else f"reports/grid{cars}_{laps}laps_viewer.json", "w"))
    folder = f"grid{cars}{tag}" + ("" if firm else "_soft")
    os.makedirs(os.path.join(OUT, folder), exist_ok=True)
    gone, pace, index = (sim.out & sim.finish.isnan()).view(-1, cars).cpu().numpy(), sim.pace.mean(1).view(-1, cars).cpu().numpy(), []
    for j, n in enumerate(names):
        mine = range(j, per * len(names), len(names))
        count = {r: sum(e["race"] == r for e in events) for r in mine}
        r = max(mine, key=lambda r: (count[r] - 3 * gone[r].sum()))
        docs, last = [], int(max(sim.finish[cars * r:cars * (r + 1)].nan_to_num(0).tolist()) / sim.DT) + 25
        for c in range(cars):
            x = X[:last, cars * r + c]
            x = np.concatenate([np.repeat(x[:1], int(LIGHTS / sim.DT), 0), x])       # on the grid, waiting for the lights
            end = int((x[:, 7] == 0).sum())
            docs.append({**car_doc(0, {"rows": x[:end], "cross": [], "off": end < len(x)}, len(x), 0),
                         "w": x[:end, 8].astype(int).tolist(), "name": f"Car {c + 1}", "pace": round(float(pace[r, c] - 1) * 100, 1)})
        info = {"name": n, "passes": count[r], "starts": per, "all_passes": sum(count.values()), "out": int(gone[r].sum()), "field": cars, "laps": laps, "lights": LIGHTS}
        write(os.path.join("..", folder, n + ".json"), {**info, "cars": docs})
        index.append(info)
        print(info, flush=True)
    write(os.path.join("..", folder, "index.json"), index)


if __name__ == "__main__":
    import sys
    firm, n = "soft" not in sys.argv, [int(x) for x in sys.argv[1:] if x.isdigit()]
    laps = next((int(x[5:]) for x in sys.argv[1:] if x.startswith("laps=")), LAPS)
    group(n[0], firm=firm, laps=laps) if n else main(firm)
