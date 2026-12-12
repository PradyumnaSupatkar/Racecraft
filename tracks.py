"""Circuits: smooth closed centrelines resampled to about 2 m, with widths and curvature, plus
the classic minimum-curvature racing line. Source: TUMFTM racetrack-database (LGPL-3.0)."""
from __future__ import annotations

import functools
import os

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import lsq_linear
from scipy.sparse import diags, vstack

ROOT = os.path.dirname(os.path.abspath(__file__))
DS = 2.0
CAR_HALF_WIDTH = 1.0
ALL = ["Austin", "Budapest", "Catalunya", "Melbourne", "MexicoCity", "Montreal", "Monza", "Sakhir",
       "SaoPaulo", "Shanghai", "Silverstone", "Spa", "Spielberg", "Suzuka", "YasMarina", "Zandvoort"]
HELD_OUT = ["Silverstone", "SaoPaulo", "Suzuka"]   # never driven in training
TRAIN = [t for t in ALL if t not in HELD_OUT]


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


@functools.lru_cache(None)
def load(name: str) -> dict:
    raw = np.loadtxt(os.path.join(ROOT, "tracks", name + ".csv"), delimiter=",", comments="#")
    xy, psi, k, w, L = closed_spline(raw[:, :2], raw[:, 2:4])
    return {"name": name, "xy": xy, "psi": psi, "k": k, "wr": w[:, 0], "wl": w[:, 1], "L": L, "ds": L / len(xy)}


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
