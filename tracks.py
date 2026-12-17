"""Circuits: smooth closed centrelines resampled to about 2 m, with widths and curvature, plus
the classic minimum-curvature racing line. Source: TUMFTM racetrack-database (LGPL-3.0)."""
from __future__ import annotations

import functools
import os

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import lsq_linear
from scipy.sparse import diags, vstack

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = 2.0
CAR_HALF_WIDTH = 1.0
ALL = ["Austin", "Budapest", "Catalunya", "Melbourne", "MexicoCity", "Montreal", "Monza", "Sakhir",
       "SaoPaulo", "Shanghai", "Silverstone", "Spa", "Spielberg", "Suzuka", "YasMarina", "Zandvoort"]
HELD_OUT = ["Silverstone", "SaoPaulo", "Suzuka"]   # never driven in training
TRAIN = [t for t in ALL if t not in HELD_OUT]
DEV = ["Montreal", "Shanghai", "Zandvoort"]        # run 2 on: kept out of training, used to pick the driver


def training_set(n_random: int = 400) -> list[str]:
    """Ten real circuits, each also mirrored and reversed, and random ones."""
    real = [t for t in TRAIN if t not in DEV]
    return [v + t for t in real for v in ("", "mirror:", "reverse:", "mirror:reverse:")] * 3 + \
           [f"random:{i}" for i in range(n_random)]


def closed_spline(p: np.ndarray, extra: np.ndarray | None = None, ds: float = DS):
    """Resample closed points evenly by arc length. Returns xy, heading, curvature, extra, length."""
    q = np.vstack([p, p[:1]])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    for _ in range(3):      # chord length -> arc length
        sp = CubicSpline(s, q, bc_type="periodic")
        f = np.linspace(0, s[-1], 40 * len(q))
        arc = np.r_[0, np.cumsum(np.hypot(*np.diff(sp(f), axis=0).T))]
        s = np.interp(s, f, arc)
    sp = CubicSpline(s, q, bc_type="periodic")
    n = int(round(s[-1] / ds))
    u = np.arange(n) * s[-1] / n
    d1, d2 = sp(u, 1), sp(u, 2)
    k = (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.hypot(*d1.T) ** 3
    ex = None if extra is None else np.stack([np.interp(u, s, np.r_[e, e[0]]) for e in extra.T], 1)
    return sp(u), np.arctan2(d1[:, 1], d1[:, 0]), k, ex, float(s[-1])


def random_circuit(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Straights joined by corner arcs: a star-shaped polygon with notches and chicanes, each vertex
    rounded with a random radius. Returns centreline points and (right, left) widths."""
    r = np.random.default_rng(10_000 + seed)
    n = int(r.integers(7, 18))
    ang = np.sort((np.arange(n) + r.uniform(-0.38, 0.38, n)) * 2 * np.pi / n)
    v = [np.array([np.cos(a) * r.uniform(1.0, 1.7), np.sin(a)]) * r.uniform(0.35, 1.0) for a in ang]
    v = np.array(v)
    v *= r.uniform(3200, 6800) / np.hypot(*(np.roll(v, -1, 0) - v).T).sum()
    p = []
    for a, b in zip(v, np.roll(v, -1, 0)):
        p.append(a)
        d = np.hypot(*(b - a))
        kind = r.random()
        if d > 260 and kind < 0.35:           # esses: a run of linked left-right bends
            u = (b - a) / d
            w = np.array([-u[1], u[0]])
            m = int(r.integers(2, max(3, min(7, int(d / r.uniform(70, 150)))) + 1))
            side = r.choice([-1, 1])
            p += [a + u * d * (i + 1) / (m + 1) + w * side * (-1) ** i * r.uniform(0.1, 0.4) * d / (m + 1) for i in range(m)]
        elif d > 320 and kind < 0.6:          # chicane: a short sideways jog
            u, w = (b - a) / d, np.array([-(b - a)[1], (b - a)[0]]) / d * r.choice([-1, 1])
            m, j, g = r.uniform(0.35, 0.65) * d, r.uniform(8, 28), r.uniform(28, 75)
            p += [a + u * (m - g), a + u * m + w * j, a + u * (m + g)] if r.random() < 0.5 else \
                 [a + u * (m - g / 2), a + u * (m + g / 2) + w * j, a + u * (m + 2 * g) + w * j * 0.5]
    p = np.array(p)
    pts = []
    for i in range(len(p)):
        a, b, c = p[i - 1], p[i], p[(i + 1) % len(p)]
        la, lc = np.hypot(*(a - b)), np.hypot(*(c - b))
        ua, uc = (a - b) / la, (c - b) / lc
        inner = np.arccos(np.clip(ua @ uc, -1, 1))
        turn = np.pi - inner
        if turn < 0.03:
            continue
        t = min(np.exp(r.uniform(np.log(8), np.log(380))) * np.tan(turn / 2), 0.47 * la, 0.47 * lc)
        rad = t / np.tan(turn / 2)
        mid = (ua + uc) / max(np.hypot(*(ua + uc)), 1e-9)
        o = b + mid * np.hypot(rad, t)
        s0 = b + ua * t - o
        sign = np.sign(np.cross(b - a, c - b))
        for q in np.linspace(0, turn, max(3, int(rad * turn / 6))) * sign:
            pts.append(o + np.array([s0[0] * np.cos(q) - s0[1] * np.sin(q), s0[0] * np.sin(q) + s0[1] * np.cos(q)]))
    pts = np.array(pts)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T))]
    m = int(s[-1] / 4)
    u = np.arange(m) * s[-1] / m
    xy = np.stack([np.interp(u, s, np.r_[pts[:, k], pts[0, k]]) for k in (0, 1)], 1)
    xy = gaussian_filter1d(xy, r.uniform(1.6, 3.2), axis=0, mode="wrap")       # corner entries ease in
    w = r.uniform(4.6, 7.2) + gaussian_filter1d(r.normal(0, 18, (m, 2)), 40, axis=0, mode="wrap")
    if r.random() < 0.5:
        xy, w = xy[::-1], w[::-1]
    return xy.copy(), np.clip(w, 3.8, 9.0)


def real(name: str, t: dict) -> dict:
    """Adds what real_tracks.py measured: height of the road z (m), and the DRS zones as (detection point,
    start, length) in m. Detection is put 50 m before the last corner that leads onto the straight: the
    rule of thumb F1 follows, not the official point, which is not in the data. Flat and no zones if not measured."""
    n, ds, path = len(t["xy"]), t["ds"], os.path.join(ROOT, "data", "real", name + ".npz")
    t["z"], t["zones"] = np.zeros(n), []
    if os.path.exists(path):
        f = np.load(path)
        t["z"] = f["z"]
        corner = np.abs(t["k"]) > 1 / 150
        for a, b in f["zones"]:
            i = int(a / ds)
            while not corner[i % n]:
                i -= 1
            while corner[i % n]:
                i -= 1
            t["zones"].append(((i * ds - 50) % (n * ds), float(a), float((b - a) % (n * ds))))
    elif name in ALL and not _flat_warned:
        _flat_warned.append(name)
        print("warning: no data/real/*.npz, so the real circuits are flat and have no DRS zones: run real_tracks.py first", flush=True)
    return hills(t)


_flat_warned: list = []


def random_hills(seed: int, n: int, ds: float) -> np.ndarray:
    """Made-up height for a random circuit, from flat to about as steep and bumpy as the real ones."""
    r = np.random.default_rng(50_000 + seed)
    z = sum(gaussian_filter1d(r.normal(size=n), s / ds, mode="wrap") * s ** 1.5 for s in (r.uniform(35, 70), r.uniform(90, 250)))
    h = hills({"xy": np.zeros((n, 2)), "ds": ds, "z": z})
    return z * min(r.uniform(0, 0.13) / np.abs(h["slope"]).max(), 0.0025 / np.abs(h["dip"]).max())


def hills(t: dict) -> dict:
    """Slope and how fast it changes (1/m, positive in a dip), over about 20 m."""
    z, h = t.setdefault("z", np.zeros(len(t["xy"]))), 5 * t["ds"]
    t["slope"], t["dip"] = (np.roll(z, -5) - np.roll(z, 5)) / (2 * h), (np.roll(z, -5) - 2 * z + np.roll(z, 5)) / h ** 2
    t.setdefault("zones", [])
    return t


@functools.lru_cache(None)
def load(name: str) -> dict:
    if ":" in name and not name.startswith("random:"):
        how, base = name.split(":", 1)
        t = load(base)
        xy, wr, wl, z = t["xy"], t["wr"], t["wl"], t["z"] if how == "mirror" else t["z"][::-1]
        xy, wr, wl = (xy * [1, -1], wl, wr) if how == "mirror" else (xy[::-1], wl[::-1], wr[::-1])
        xy, psi, k, w, L = closed_spline(xy, np.stack([wr, wl, z], 1))
        return hills({"name": name, "xy": xy, "psi": psi, "k": k, "wr": w[:, 0], "wl": w[:, 1], "z": w[:, 2], "L": L, "ds": L / len(xy)})
    if name.startswith("random:"):
        seed = int(name[7:])
        while True:       # skip shapes with a kink or a corner whose centre lies on the road
            xy, psi, k, w, L = closed_spline(*random_circuit(seed))
            if 1 / np.abs(k).max() > 5.5 and np.all(np.maximum(k * w[:, 1], -k * w[:, 0]) < 1.0):
                break
            seed += 100_000
        return hills({"name": name, "xy": xy, "psi": psi, "k": k, "wr": w[:, 0], "wl": w[:, 1],
                      "z": random_hills(int(name[7:]), len(xy), L / len(xy)), "L": L, "ds": L / len(xy)})
    raw = np.loadtxt(os.path.join(ROOT, "tracks", name + ".csv"), delimiter=",", comments="#")
    xy, psi, k, w, L = closed_spline(raw[:, :2], raw[:, 2:4])
    return real(name, {"name": name, "xy": xy, "psi": psi, "k": k, "wr": w[:, 0], "wl": w[:, 1], "L": L, "ds": L / len(xy)})


@functools.lru_cache(None)
def racing_line(name: str) -> dict:
    """Offsets (positive left) that minimise squared curvature inside the track: a bounded linear
    least-squares problem on the second difference of the path."""
    t = load(name)
    cache = os.path.join(ROOT, "data", f"line_{name}.npz")     # delete data/ if this function changes
    if os.path.exists(cache):
        z = np.load(cache)
        return {k: (z[k] if z[k].ndim else float(z[k])) for k in z.files}
    step = 3
    xy, psi = t["xy"][::step], t["psi"][::step]
    n = len(xy)
    h = t["L"] / n
    nrm = np.stack([-np.sin(psi), np.cos(psi)], 1)
    D = (diags([1.0, -2.0, 1.0], [-1, 0, 1], shape=(n, n)).tolil())
    D[0, n - 1] = D[n - 1, 0] = 1
    D = D.tocsr() / h ** 2
    A = vstack([D @ diags(nrm[:, 0]), D @ diags(nrm[:, 1])]).tocsr()
    b = -np.r_[D @ xy[:, 0], D @ xy[:, 1]]
    scale = 10.0
    r = lsq_linear(A * scale, b, bounds=(-(t["wr"][::step] - CAR_HALF_WIDTH) / scale,
                                         (t["wl"][::step] - CAR_HALF_WIDTH) / scale), max_iter=300, tol=1e-9)
    p = xy + (r.x * scale)[:, None] * nrm
    lxy, lpsi, lk, _, L = closed_spline(p)
    out = {"xy": lxy, "psi": lpsi, "k": lk, "L": L, "ds": L / len(lxy)}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, **out)
    return out
