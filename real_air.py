"""How much speed does a real car gain on a straight by following another one, with and without DRS?

  python real_air.py      writes reports/real_air.json

From four dry 2024 races: every car's top speed on every long straight of every lap, minus the same car's
usual top speed there with nobody within 3 s ahead. It uses speeds and gaps, and looks at no overtakes.
Lap data derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import openf1
import tracks
from real_tracks import NAME, OUT, align

RACES = ["Sakhir", "Catalunya", "Austin", "Monza"]


def straights(t, shortest=450):
    """(start, end) in m of the stretches without a real corner."""
    n, ds = len(t["k"]), t["ds"]
    bend = np.abs(t["k"]) > 1 / 500
    i0, out, i = int(np.flatnonzero(bend)[0]), [], 0
    while i < n:
        if bend[(i0 + i) % n]:
            i += 1
            continue
        m = i
        while m < n and not bend[(i0 + m) % n]:
            m += 1
        if (m - i) * ds > shortest:
            out.append(((i0 + i) % n * ds, (m - i) * ds))
        i = m
    return out


def race(name):
    t = tracks.load(name)
    n, ds = len(t["xy"]), t["ds"]
    L = n * ds
    s = next(x for x in openf1.get_json("sessions", year=2024, session_name="Race") if x["circuit_short_name"] == NAME.get(name, name))
    key = s["session_key"]
    laps = pd.DataFrame(openf1.get_json("laps", session_key=key))
    laps = laps[laps.date_start.notna()]
    a, b = pd.Timestamp(laps.date_start.min()), pd.Timestamp(laps.date_start.max()) + pd.Timedelta(minutes=2)
    S, f, tree, rows = straights(t), None, None, []
    for drv in sorted(laps.driver_number.unique()):
        loc, car = (openf1.stream(k, key, int(drv), a, b) for k in ("location", "car_data"))
        if len(loc) < 5000 or len(car) < 5000:
            continue
        sec = lambda d: (d.date - a).dt.total_seconds().to_numpy()  # noqa: E731
        p, tl = loc[["x", "y"]].to_numpy(float) / 10, sec(loc)
        if f is None:
            m = laps[(laps.driver_number == drv) & laps.lap_duration.notna()].sort_values("lap_duration").iloc[0]
            t0 = (pd.Timestamp(m.date_start) - a).total_seconds()
            f, tree = align(p[(tl >= t0) & (tl <= t0 + m.lap_duration)], t)
        d, j = tree.query(f(p))
        ok = d < 25                                             # on the circuit, not in the garage
        g = np.unwrap(j[ok] * 2 * np.pi / n) * L / 2 / np.pi
        tl, (tc, v, flap) = tl[ok], (sec(car), car.speed.to_numpy(float), car.drs.to_numpy() >= 10)
        at = np.interp(tc, tl, g)
        for k, (s0, long) in enumerate(S):
            for lap in range(int(np.floor(g[0] / L)), int(np.ceil(g[-1] / L)) + 1):
                x0 = lap * L + s0
                w = (at >= x0) & (at <= x0 + long + 60)
                if w.sum() < 10 or x0 < g[0] or x0 + long > g[-1]:
                    continue
                # time at the middle of the straight: the gap to the previous car through
                when = float(np.interp(x0 + long / 2, np.maximum.accumulate(g), tl))
                first = w & (at <= x0 + 100)
                rows.append((name, k, int(drv), when, v[w].max(), v[first].mean() if first.any() else np.nan, flap[w].mean()))
    R = pd.DataFrame(rows, columns=["race", "straight", "driver", "time", "top", "entry", "drs"])
    R = R.sort_values("time")
    R["gap"] = R.groupby("straight").time.diff()
    return R


def main():
    path = os.path.join(OUT, "air.csv")
    if not os.path.exists(path):
        pd.concat([race(n) for n in RACES]).to_csv(path, index=False)
    R = pd.read_csv(path)
    R = R[R.gap > 0.15]
    free = R[(R.gap > 3) & (R.drs < 0.05)]
    # the usual speed: the same car on the same straight, median of its clean laps within 10 minutes
    key = ["race", "straight", "driver"]
    out = []
    for k, x in R.groupby(key):
        c = free[(free.race == k[0]) & (free.straight == k[1]) & (free.driver == k[2])]
        for r in x.itertuples():
            m = c[(c.time - r.time).abs() < 600]
            m = m[m.time != r.time]
            if len(m) >= 3:
                out.append((*k, r.gap, r.drs, r.top - m.top.median(), r.entry - m.entry.median(), m.top.median()))
    D = pd.DataFrame(out, columns=key + ["gap", "drs", "gain", "entry", "usual"])
    D = D[(D.gain.abs() < 40) & (D.usual > 250)]                # leaves out safety-car and pit laps
    res, bins = {}, [(0.2, 0.5), (0.5, 0.8), (0.8, 1.1), (1.1, 1.5), (1.5, 2), (2, 3), (3, 60)]
    for what, m in (("no DRS", D.drs < 0.05), ("DRS open", D.drs > 0.3)):
        res[what] = {}
        for a, b in bins:
            x = D[m & (D.gap >= a) & (D.gap < b)]
            if len(x) >= 15:
                res[what][f"{a}-{b} s"] = {"n": len(x), "gain_kmh": round(float(x.gain.median()), 1), "quartiles": [round(float(q), 1) for q in x.gain.quantile([.25, .75])],
                                           "entry_kmh": round(float(x.entry.median()), 1), "usual_top": round(float(x.usual.median()))}
        print(what, json.dumps(res[what], indent=0))
    json.dump(res, open(os.path.join(tracks.ROOT, "reports", "real_air.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
