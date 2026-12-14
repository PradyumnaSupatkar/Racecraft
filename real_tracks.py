"""Heights, DRS zones and DRS speeds of the real circuits, measured from public qualifying data (OpenF1).

  python real_tracks.py      writes data/real/<circuit>.npz and reports/real_tracks.json

For each circuit the fastest laps of several drivers in the latest dry qualifying session of 2023 to 2025
are laid over our circuit map. That gives the height of the road and where DRS was open (in qualifying
everybody may open it in every zone). This uses circuit data only: it looks at no overtakes.
Lap data derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

import openf1
import tracks

NAME = {"Budapest": "Hungaroring", "Spa": "Spa-Francorchamps", "SaoPaulo": "Interlagos", "YasMarina": "Yas Marina Circuit", "MexicoCity": "Mexico City"}
DRIVERS = 6
OUT = os.path.join(tracks.ROOT, "data", "real")


def session(name):
    want = NAME.get(name, name)
    for y in (2025, 2024, 2023):
        for s in openf1.get_json("sessions", year=y, session_name="Qualifying"):
            if s["circuit_short_name"] == want and not s.get("is_cancelled"):
                w = openf1.get_json("weather", session_key=s["session_key"])
                if w and np.mean([x["rainfall"] > 0 for x in w]) < 0.05:
                    return s
    raise RuntimeError(f"no dry qualifying for {name}")


def laps(s):
    """(driver, start, lap time) of the fastest lap of the quickest drivers."""
    L = pd.DataFrame(openf1.get_json("laps", session_key=s["session_key"]))
    L = L[(L.lap_duration.notna()) & (L.is_pit_out_lap != True) & L.date_start.notna()]  # noqa: E712
    L = L.sort_values("lap_duration").drop_duplicates("driver_number")
    return [(int(r.driver_number), pd.Timestamp(r.date_start), float(r.lap_duration)) for r in L.itertuples()]


def fit(a, b):
    """Scale, rotation and shift that lay points a on points b."""
    ma, mb = a.mean(0), b.mean(0)
    U, S, Vt = np.linalg.svd((b - mb).T @ (a - ma))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))])
    R, c = U @ D @ Vt, (S * np.diag(D)).sum() / ((a - ma) ** 2).sum()
    return lambda p: (p - ma) @ R.T * c + mb


def align(p, t):
    """Lay a closed path p (m) on the circuit map; tries every starting point, then refines on nearest points."""
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = 400
    a = np.stack([np.interp(np.arange(n) / n * s[-1], s, q[:, k]) for k in (0, 1)], 1)
    b = t["xy"][(np.arange(n) / n * len(t["xy"])).astype(int)]
    best = min(((np.hypot(*(fit(a, np.roll(b, -k, 0))(a) - np.roll(b, -k, 0)).T).mean(), k) for k in range(0, n, 4)))
    f, tree = fit(a, np.roll(b, -best[1], 0)), cKDTree(t["xy"])
    for _ in range(40):
        d, j = tree.query(f(a))
        ok = d < max(12, np.quantile(d, 0.7))            # parts that were rebuilt since must not pull the rest
        f = fit(a[ok], t["xy"][j[ok]])
    return f, tree


def measure(name):
    t, s = tracks.load(name), session(name)
    n, ds, got = len(t["xy"]), t["ds"], []
    f = None
    for drv, t0, T in laps(s):
        if len(got) == DRIVERS:
            break
        pad = pd.Timedelta(seconds=2)
        loc, car = (openf1.stream(k, s["session_key"], drv, t0 - pad, t0 + pd.Timedelta(seconds=T) + pad) for k in ("location", "car_data"))
        if len(loc) < 150 or len(car) < 150:
            continue
        sec = lambda d: (d.date - t0).dt.total_seconds().to_numpy()  # noqa: B023, E731
        p = loc[["x", "y", "z"]].to_numpy(float) / 10
        on = (sec(loc) >= 0) & (sec(loc) <= T)
        if f is None:
            f, tree = align(p[on][:, :2], t)
        xy = f(p[:, :2])
        d, j = tree.query(xy)
        g = np.unwrap(j * 2 * np.pi / n) * n / 2 / np.pi * ds             # distance along our map, without the jump at the line
        tc = sec(car)
        at = np.interp(tc, sec(loc), g)
        got.append({"d": d[on], "j": j[on], "z": p[on][:, 2], "s": at, "speed": car.speed.to_numpy(float) / 3.6, "drs": car.drs.to_numpy() >= 10, "driver": drv})
    # height: median over the laps at each map point, smoothed over about 25 m
    z, w = np.full((len(got), n), np.nan), np.zeros(n)
    for k, x in enumerate(got):
        o = np.argsort(x["j"])
        z[k] = np.interp(np.arange(n), np.r_[x["j"][o] - n, x["j"][o], x["j"][o] + n], np.tile(x["z"][o], 3))
    z = gaussian_filter1d(np.median(z - np.median(z, 1, keepdims=True), 0), 25 / ds, mode="wrap")
    far = np.zeros(n)
    for x in got:
        np.maximum.at(far, x["j"], x["d"])
    # DRS: where at least half of the laps had it open
    op = np.zeros(n)
    for x in got:
        o = np.interp(np.arange(n) * ds, *[np.r_[v] for v in _wrap(x["s"], x["drs"].astype(float), n * ds)])
        op += o > 0.5
    on = op >= len(got) / 2
    edge = np.flatnonzero(on & ~np.roll(on, 1))
    zones = []
    for i in edge:
        m = 0
        while on[(i + m) % n] and m < n:
            m += 1
        if m * ds > 120:
            zones.append([round(float(i * ds)), round(float((i + m) % n * ds))])
    slope = (np.roll(z, -3) - np.roll(z, 3)) / (6 * ds)
    os.makedirs(OUT, exist_ok=True)
    vx = np.median([np.interp(np.arange(n) * ds, *_wrap(x["s"], x["speed"], n * ds)) for x in got], 0)
    np.savez(os.path.join(OUT, name + ".npz"), z=z - z.min(), zones=np.array(zones), speed=vx)
    off = np.median([np.median(x["d"]) for x in got])
    return {"session": s["session_key"], "year": s["year"], "laps": len(got), "height_m": round(float(np.ptp(z)), 1),
            "steepest_up_%": round(float(slope.max() * 100), 1), "steepest_down_%": round(float(slope.min() * 100), 1), "drs_zones_m": zones,
            "typical_distance_to_map_m": round(float(off), 1), "share_over_12m_off_map": round(float(np.mean(np.concatenate([x["d"] for x in got]) > 12)), 3),
            "top_speed_kmh": round(float(vx.max() * 3.6))}


def _wrap(s, v, L):
    """Samples along an unwrapped lap as a function that repeats every lap."""
    s = np.maximum.accumulate(s + np.arange(len(s)) * 1e-6)
    s = s - np.floor(s[0] / L) * L
    x, y = np.r_[s - L, s, s + L], np.r_[v, v, v]
    o = np.argsort(x, kind="stable")
    return x[o], y[o]


if __name__ == "__main__":
    out = {}
    for name in tracks.ALL:
        out[name] = measure(name)
        print(name, out[name], flush=True)
    json.dump(out, open(os.path.join(tracks.ROOT, "reports", "real_tracks.json"), "w"), indent=1)
