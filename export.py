"""Write the 3D viewer's data: circuit shapes and runs by the driver at several points of its
training, all started together.   python export.py --ckpt checkpoints/solo"""
import argparse
import json
import os

import numpy as np
import torch

import tracks
from sim import Car, Sim, profile
from train import load_policy

OUT = os.path.join(tracks.ROOT, "viewer", "data")


@torch.no_grad()
def runs(ckpt, names, e0, seconds=240):
    """Per circuit: rows of x, y, heading, speed, pedal, steering share, distance every 0.1 s until
    the car leaves the track, and the times at which it crossed the line."""
    sim = Sim(names, len(names), "cpu")
    net = load_policy(ckpt["path"], "cpu")
    z = torch.zeros(len(names))
    sim.reset(torch.ones(len(names), dtype=torch.bool), s=z.clone(), v=z + 20, e=z + e0)
    L = (sim.len * sim.ds).numpy()
    rows, gone = [], np.full(len(names), -1)
    for t in range(int(seconds / Sim.DT)):
        rows.append(torch.stack([sim.p[:, 0], sim.p[:, 1], sim.h, sim.v, sim.last[:, 1].clamp(-1, 1), sim.q, sim.dist], 1).numpy().copy())
        _, off = sim.step(net.pi(sim.obs()))
        gone = np.where((gone < 0) & off.numpy(), t, gone)
    R = np.stack(rows, 1)
    out = {}
    for j, n in enumerate(names):
        r = R[j][:gone[j] + 1] if gone[j] >= 0 else R[j]
        d, tt = np.maximum.accumulate(r[:, 6]), np.arange(len(r)) * Sim.DT
        cross = [float(np.interp(L[j] * m, d, tt)) for m in (1, 2) if d[-1] >= L[j] * m]
        out[n] = {"rows": r, "cross": cross, "off": bool(gone[j] >= 0)}
    return out


def car_doc(it, r, end, per):
    """One car's recording for the viewer, cut after `end` time steps."""
    q = r["rows"][:end].astype(float)
    return {"iter": it, "msteps": round(it * per / 1e6, 1), "cross": [round(c, 2) for c in r["cross"] if c / Sim.DT < end],
            "off": r["off"] and len(r["rows"]) <= end,
            "x": q[:, 0].round(2).tolist(), "y": q[:, 1].round(2).tolist(), "h": q[:, 2].round(4).tolist(),
            "v": q[:, 3].round(1).tolist(), "a": q[:, 4].round(2).tolist(), "q": q[:, 5].round(2).tolist(),
            "d": q[:, 6].round(1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/solo")
    ap.add_argument("--stages", nargs="+", default=["iter30", "iter60", "iter120", "iter250", "best"])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    Sim.HILLS = False        # this driver learned on flat circuits, and its results are from them; the hills are drawn only
    stages = []
    for i, s in enumerate(a.stages):
        ck = torch.load(os.path.join(a.ckpt, s + ".pt"), map_location="cpu", weights_only=False)
        ck["path"] = os.path.join(a.ckpt, s + ".pt")
        stages.append({"ck": ck, "iter": ck["iter"], "runs": runs(ck, tracks.ALL, (-1) ** i * 1.2 * ((i + 1) // 2))})
    per = stages[0]["ck"]["args"]["envs"] * stages[0]["ck"]["args"]["horizon"]
    index = []
    for n in tracks.ALL:
        t = tracks.load(n)
        line = tracks.racing_line(n)
        ref = profile(line, Car())[1]
        cars = []
        # the replay ends when the final driver has done its flying lap
        last = stages[-1]["runs"][n]
        end = int((last["cross"][1] if len(last["cross"]) > 1 else 200) / Sim.DT) + 15
        for s in stages:
            r = s["runs"][n]
            cars.append(car_doc(s["iter"], r, end, per))
        doc = {"name": n, "held_out": n in tracks.HELD_OUT, "L": round(t["L"], 1), "dt": Sim.DT, "ref": round(ref, 2),
               "cx": t["xy"][:, 0].round(2).tolist(), "cy": t["xy"][:, 1].round(2).tolist(), "psi": t["psi"].round(4).tolist(),
               "k": t["k"].round(5).tolist(), "wl": t["wl"].round(2).tolist(), "wr": t["wr"].round(2).tolist(),
               "z": t["z"].round(2).tolist(), "zones": [[round(x, 1) for x in z] for z in t["zones"]],
               "line": line["xy"][::3].round(2).tolist(), "cars": cars}
        with open(os.path.join(OUT, n + ".json"), "w") as f:
            json.dump(doc, f, separators=(",", ":"))
        lap = cars[-1]["cross"]
        lap = round(lap[1] - lap[0], 2) if len(lap) > 1 else None
        index.append({"name": n, "held_out": n in tracks.HELD_OUT, "ref": round(ref, 2), "lap": lap})
        print(f"{n:12s} {'held out' if n in tracks.HELD_OUT else '        '} line {ref:6.2f}  driver {lap}  "
              + " ".join(f"{c['iter']}:{'off@%dm' % c['d'][-1] if c['off'] else 'ok'}" for c in cars))
    json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=0)


if __name__ == "__main__":
    main()
