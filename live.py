"""Follow a training run and hand each new version of the driver to the viewer's live mode.

  python live.py            then open http://localhost:8793/?live=1

Runs on the CPU at low priority and only reads the trainer's files, so it can run beside training.
The test circuits (tracks.HELD_OUT) are left out on purpose: a driver that is still training has not
been tested on them, and nobody should see how it does there first."""
import argparse
import glob
import io
import json
import os
import time

import numpy as np
import psutil
import torch

import tracks
from export import OUT, car_doc, runs
from sim import Sim

DIR = os.path.join(OUT, "live")
EARLY = ["iter10", "iter60", "iter250"]     # earlier versions that share the track with the newest


def write(name, doc):
    path = os.path.join(DIR, name)
    with open(path + ".tmp", "w") as f:
        json.dump(doc, f, separators=(",", ":"))
    for _ in range(50):                     # Windows refuses the swap while the web server has the file open
        try:
            return os.replace(path + ".tmp", path)
        except PermissionError:
            time.sleep(0.1)
    print("could not replace", name, flush=True)


def read(path):
    """A checkpoint, read in one go so the file is not held open while the trainer may want it."""
    with open(path, "rb") as f:
        return torch.load(io.BytesIO(f.read()), map_location="cpu", weights_only=False)


def newest_run():
    p = glob.glob(os.path.join(tracks.ROOT, "checkpoints", "*", "last.pt"))
    return os.path.dirname(max(p, key=os.path.getmtime)) if p else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="checkpoint folder; default: whichever was written last")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(2)
    me = psutil.Process()
    me.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    os.makedirs(DIR, exist_ok=True)
    names = [n for n in tracks.ALL if n not in tracks.HELD_OUT]
    seen, cache, prev, history = None, {}, None, {n: [] for n in names}
    while True:
        ck_dir = a.run or newest_run()
        last = os.path.join(ck_dir, "last.pt") if ck_dir else None
        stamp = (ck_dir, os.path.getmtime(last)) if last and os.path.exists(last) else None
        if stamp and stamp != seen and time.time() - stamp[1] > 3:      # 3 s: let the trainer finish writing
            if seen is None or seen[0] != ck_dir:
                cache, prev, history = {}, None, {n: [] for n in names}
            t0, ck = time.time(), read(last)
            for i, s in enumerate(EARLY):
                p = os.path.join(ck_dir, s + ".pt")
                if s not in cache and os.path.exists(p) and time.time() - os.path.getmtime(p) > 3:
                    e = read(p)
                    cache[s] = (e["iter"], runs(e, names, (-1) ** i * 1.2 * ((i + 1) // 2), 200))
            new = (ck["iter"], runs(ck, names, 1.2, 200))
            field = [v for v in cache.values() if v[0] < new[0]] + ([prev] if prev and prev[0] < new[0] else []) + [new]
            per = ck["args"]["envs"] * ck["args"]["horizon"]
            for n in names:
                r = new[1][n]
                lap = r["cross"][0] if r["cross"] else None
                history[n].append([new[0], None if lap is None else round(lap, 2)])
                end = int((lap + 1.5 if lap else 60) / Sim.DT)
                write(n + ".json", {"iter": new[0], "history": history[n],
                                    "cars": [car_doc(i, x[n], end, per) for i, x in field]})
            log = [json.loads(x) for x in open(os.path.join(ck_dir, "log.jsonl"))]
            row = next((x for x in log if x["iter"] == new[0]), log[-1])
            write("status.json", {"run": os.path.basename(ck_dir), "seed": ck["args"]["seed"], "iter": new[0],
                                  "iters": ck["args"]["iters"], "msteps": round(new[0] * per / 1e6, 1), "minutes": row["min"],
                                  "dev_laps": row["dev_laps"], "train_laps": row["train_laps"], "saved": stamp[1], "tracks": names,
                                  "practice": tracks.DEV})
            prev, seen = new, stamp
            print(f"{time.strftime('%H:%M:%S')} {os.path.basename(ck_dir)} iteration {new[0]} ready in {time.time() - t0:.0f} s", flush=True)
            if a.once:
                return
        time.sleep(2)


if __name__ == "__main__":
    main()
