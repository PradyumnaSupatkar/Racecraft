"""Fit the car's drag, slipstream and DRS to the real speed gains in reports/real_air.json.

  python fit_air.py      prints the fitted values; they are fixed in race.py

One car on one straight, full throttle: it starts at the speed real cars had there and follows another car
that has no one ahead of it, at the same time gap all the way. Fixed before any real overtake was looked at."""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import tracks
from real_air import straights
from real_tracks import OUT
from sim import G, RHO, Car

C = Car()


def top(v0, slope, ds, zone, cda, tow=0.0, reach=1.0, gap=None, drs=0.0):
    """Highest speed (m/s) on a straight entered at v0."""
    v = v0
    best = v
    for s, z in zip(slope, zone):
        pull = tow * np.exp(-max(gap * v - 5, 0) / reach) if gap else 0.0
        a = C.power / (C.mass * v) - 0.5 * RHO * cda * v * v / C.mass * (1 - pull) * (1 - drs * z) - G * s
        v = np.sqrt(max(v * v + 2 * a * ds, 1))
        best = max(best, v)
    return best


def main():
    R = pd.read_csv(os.path.join(OUT, "air.csv"))
    R = R[R.gap > 3]
    cases = []
    for name in R.race.unique():
        t = tracks.load(name)
        ds, n = t["ds"], len(t["xy"])
        for k, (s0, long) in enumerate(straights(t)):
            x = R[(R.race == name) & (R.straight == k) & (R.drs < 0.05)]
            x = x[x.top > x.top.median() - 15]
            if len(x) < 100 or x.top.median() < 260:
                continue
            i = (int(s0 / ds) + np.arange(int((long - 90) / ds))) % n       # cars brake about 90 m before it ends
            zone = np.zeros(len(i))
            for _, a, m in t["zones"]:
                zone[((i * ds - a) % (n * ds)) < m] = 1
            cases.append({"name": f"{name} {k}", "v0": x.entry.median() / 3.6, "top": x.top.median(), "slope": t["slope"][i], "ds": ds, "zone": zone, "long": long})
    for c in cases:
        print(f"{c['name']:13s} {c['long']:5.0f} m  entry {c['v0'] * 3.6:4.0f}  top {c['top']:4.0f} km/h  DRS on {c['zone'].mean():.0%}")
    real = json.load(open("reports/real_air.json"))
    gaps = {k: np.mean([float(x) for x in k[:-2].split("-")]) for k in real["no DRS"] if k != "3-60 s"}
    run = lambda c, cda, **kw: top(c["v0"] + kw.pop("slow", 0) / 3.6, c["slope"], c["ds"], c["zone"], cda, **kw) * 3.6  # noqa: E731
    fit = least_squares(lambda p: [run(c, p[0]) - c["top"] for c in cases], [1.5])
    cda = float(fit.x[0])
    print("drag area that fits these top speeds best:", round(cda, 2), "misses by", np.round(fit.fun, 0))
    # That also soaks up what the car model leaves out (electric power running out, a wing for every circuit).
    # The stage 1 car (1.35) was matched to qualifying, where DRS is open; with the wing shut it has 1.35 / (1 - drs).
    for _ in range(6):
        drs = solve(cases, real, gaps, run, cda)[2] if _ else 0.2
        cda = C.cda / (1 - drs)
    print("drag area used, wing shut: %.2f" % cda)
    p = solve(cases, real, gaps, run, cda, show=True)
    print("tow %.3f, fading over %.0f m, DRS takes off %.3f of the drag" % (p[0], p[1] * 100, p[2]))


def solve(cases, real, gaps, run, cda, show=False):
    D = [c for c in cases if c["zone"].mean() > 0.3]
    clean = {c["name"]: run(c, cda) for c in cases}

    def model(p, what, key):
        """Mean gain (km/h) over the straights this was measured on, with the speed lost or won before the straight."""
        tow, reach, drs = p
        r = real[what][key]
        use = cases if what == "no DRS" else D
        return np.mean([run(c, cda, tow=tow, reach=reach * 100, gap=gaps[key], drs=drs if what != "no DRS" else 0, slow=r["entry_kmh"]) - clean[c["name"]] for c in use])
    keys = [(w, k) for w in real for k in real[w] if k in gaps]
    f = least_squares(lambda p: [(model(p, w, k) - real[w][k]["gain_kmh"]) * min(1, real[w][k]["n"] / 100) ** 0.5 for w, k in keys], [0.25, 0.6, 0.2], bounds=([0, 0.1, 0], [0.6, 5, 0.5]))
    for w, k in keys if show else ():
        print(f"{w:9s} {k:10s} real {real[w][k]['gain_kmh']:5.1f}   fitted {model(f.x, w, k):5.1f}   " + (f"before {model((0.25, 0.35, 0), w, k):5.1f}" if w == "no DRS" else ""))
    return f.x


if __name__ == "__main__":
    main()
