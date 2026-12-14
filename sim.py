"""Batched car simulator on torch: every car is one row, every circuit lives in one lookup table.

Car: a point mass with a grip limit that grows with speed (downforce), a friction ellipse shared
by cornering and braking/traction, limited engine power and aerodynamic drag. Steering asks for a
share of the available cornering grip and cannot change instantly. Leaving the track ends the run.

Hills (real circuits): gravity pulls along the slope, and a dip presses the car down (more grip) while
a crest lifts it (less).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

import tracks

G = 9.81
RHO = 1.2


@dataclass(frozen=True)
class Car:
    mass: float = 800.0       # kg, car + driver, low fuel
    power: float = 740e3      # W at the wheels
    cda: float = 1.35         # m^2, sets the top speed
    cla: float = 5.5          # m^2, downforce (calibrated, physics_check.py)
    mu: float = 2.0           # tyre grip (calibrated)
    traction: float = 0.60    # share of the grip available to the driven wheels
    steer_time: float = 0.30  # s from straight to full cornering grip
    min_radius: float = 9.0   # m

    def grip(self, v, wash=0.0, lift=0.0):
        """wash: share of the downforce lost behind another car. lift: m/s^2 the road presses (+) or drops away (-)."""
        return self.mu * (G + lift + 0.5 * RHO * self.cla * v * v / self.mass * (1 - wash))

    def drag(self, v):
        return 0.5 * RHO * self.cda * v * v / self.mass


RACE_CAR = replace(Car(), cda=1.58)     # Car is matched to qualifying, where DRS is open all along the straights (fit_air.py)


def profile(line: dict, car: Car) -> tuple[np.ndarray, float]:
    """Fastest speed profile along a fixed path at the physics limit (forward-backward pass)."""
    k, ds, n = np.abs(line["k"]), line["ds"], len(line["k"])
    den = np.maximum(k / car.mu - 0.5 * RHO * car.cla / car.mass, 1e-9)
    v = np.minimum(np.sqrt(G / den), 110.0)

    def left(vi, ki):
        g = car.grip(vi)
        return g * np.sqrt(max(0.0, 1 - min(1.0, vi * vi * ki / g) ** 2))
    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            a = min(car.power / (car.mass * v[i]), car.traction * left(v[i], k[i])) - car.drag(v[i])
            v[j] = min(v[j], np.sqrt(max(1.0, v[i] ** 2 + 2 * a * ds)))
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            a = left(v[j], k[j]) + car.drag(v[j])
            v[i] = min(v[i], np.sqrt(v[j] ** 2 + 2 * a * ds))
    return v, float(np.sum(2 * ds / (v + np.roll(v, -1))))


def start_speed(line: dict, car: Car) -> np.ndarray:
    """Quick estimate of a speed from which the next 400 m can still be driven (for random starts)."""
    k, ds = np.abs(line["k"]), line["ds"]
    v2 = np.minimum(G / np.maximum(k / car.mu - 0.5 * RHO * car.cla / car.mass, 1e-9), 85.0 ** 2)
    return np.sqrt(np.min([np.roll(v2, -j) + 2 * 25.0 * j * ds for j in range(int(400 / ds))], axis=0))


LOOK = [0, 8, 16, 25, 35, 45, 57, 70, 85, 100, 120, 140, 165, 190, 220, 250, 290, 330, 380, 430]      # m ahead; the last stretch ends at 480


class Sim:
    DT, SUB = 0.1, 4
    HILLS = True
    EDGE = 0.0                     # m inside the edge where the track counts as left already (training)
    OBS = 7 + 6 * len(LOOK)
    ACT = 2                        # steering, throttle(+)/brake(-)

    def __init__(self, names: list[str], n: int, device="cuda", car: Car = Car(), seed: int = 0):
        self.names, self.n, self.dev, self.car = names, n, torch.device(device), car
        self.rng = torch.Generator(device=self.dev).manual_seed(seed)
        T = [tracks.load(x) for x in names]
        cat = lambda key: torch.tensor(np.concatenate([t[key] for t in T]), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.xy, self.psi, self.k, self.wl, self.wr = (cat(x) for x in ("xy", "psi", "k", "wl", "wr"))
        self.slope, self.dip = cat("slope") * self.HILLS, cat("dip") * self.HILLS
        self.len = torch.tensor([len(t["xy"]) for t in T], device=self.dev)
        self.off = torch.cumsum(self.len, 0) - self.len
        self.ds = torch.tensor([t["ds"] for t in T], dtype=torch.float32, device=self.dev)
        self.vref = torch.tensor(np.concatenate([start_speed(t, car) for t in T]), dtype=torch.float32, device=self.dev)
        # road ahead as stretches, not points: mean and sharpest curvature between one look-ahead distance
        # and the next, so that a short corner can't hide between two points (it could until run 2)
        mean, peak, up, lift = [], [], [], []
        for t in T:
            k, m = t["k"], len(t["k"])
            e = np.r_[LOOK, 480] / t["ds"]
            lo, hi = np.floor(e[:-1]).astype(int), np.maximum(np.ceil(e[1:]).astype(int), np.floor(e[:-1]).astype(int) + 1)
            kk = np.r_[k, k, k][:m + hi.max() + 1]
            i = np.arange(m)
            for x, to in ((k, mean), (t["slope"], up), (t["dip"], lift)):
                cs = np.r_[0, np.cumsum(np.r_[x, x, x][:len(kk)])]
                to.append(np.stack([(cs[i + b] - cs[i + a]) / (b - a) for a, b in zip(lo, hi)], 1))
            pk = []
            for a, b in zip(lo, hi):
                f = maximum_filter1d(np.abs(k), b - a, mode="wrap", origin=-((b - a) // 2))
                pk.append(np.roll(f, -a))
            peak.append(np.stack(pk, 1))
        self.kmean, self.kpeak, up, lift = (torch.tensor(np.concatenate(x), dtype=torch.float32, device=self.dev) for x in (mean, peak, up, lift))
        self.hill = torch.cat([up * 10, lift * 500], 1) * self.HILLS                # the same for slope and dips
        self.look = torch.tensor(LOOK, dtype=torch.float32, device=self.dev)
        self.win = torch.arange(-3, 9, device=self.dev)
        self.track = torch.arange(n, device=self.dev) % len(names)
        z = lambda: torch.zeros(n, device=self.dev)  # noqa: E731
        self.p = torch.zeros(n, 2, device=self.dev)
        self.h, self.v, self.q = z(), z(), z()       # heading, speed, share of cornering grip in use
        self.s, self.e, self.dist = z(), z(), z()    # along-track position, offset (left +), distance done
        self.last = torch.zeros(n, 2, device=self.dev)
        self.flap = 0.0                     # share of drag shed by an open rear wing (race.py)
        self.hold = z()                     # s until this car may move: the wait on the grid
        self.tow, self.wash = 0.0, 0.0      # shares of drag and downforce lost behind other cars (race.py)
        self.pace = torch.ones(n, 2, device=self.dev)      # this car's power and grip against the standard car
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    def at(self, s):
        """Flat table index of along-track position s (m)."""
        i = torch.floor(s / (self.ds[self.track] if s.dim() == 1 else self.ds[self.track][:, None])).long()
        n, o = self.len[self.track], self.off[self.track]
        return (i % n + o) if s.dim() == 1 else (i % n[:, None] + o[:, None])

    def reset(self, m, s=None, v=None, e=None):
        r = lambda: torch.rand(self.n, device=self.dev, generator=self.rng)  # noqa: E731
        s = r() * self.len[self.track] * self.ds[self.track] if s is None else s
        i = self.at(s)
        s = (i - self.off[self.track]) * self.ds[self.track]      # exactly on the map point it is placed at
        e = (r() * 1.4 - 0.7) * torch.minimum(self.wl[i], self.wr[i]) if e is None else e
        v = self.vref[i] * (0.3 + 0.65 * r()) if v is None else v
        nrm = torch.stack([-torch.sin(self.psi[i]), torch.cos(self.psi[i])], 1)
        w = lambda new, old: torch.where(m if old.dim() == 1 else m[:, None], new, old)  # noqa: E731
        self.s, self.e, self.v = w(s, self.s), w(e, self.e), w(v, self.v)
        self.p, self.h = w(self.xy[i] + e[:, None] * nrm, self.p), w(self.psi[i], self.h)
        self.q, self.dist = w(torch.zeros_like(self.q), self.q), w(torch.zeros_like(self.q), self.dist)
        self.last = w(torch.zeros_like(self.last), self.last)

    def obs(self):
        i = self.at(self.s)
        d = torch.remainder(self.h - self.psi[i] + torch.pi, 2 * torch.pi) - torch.pi
        a = self.at(self.s[:, None] + self.look)
        return torch.cat([torch.stack([self.v / 50 - 1, self.e / 6, torch.sin(d) * 3, torch.cos(d), self.q], 1),
                          self.last, self.kmean[i] * 40, self.kpeak[i] * 20, self.wl[a] / 6 - 1, self.wr[a] / 6 - 1, self.hill[i]], 1)

    def touch(self, t):
        """Contact between cars, t seconds into the step. A car on its own has none."""

    def step(self, act):
        """Returns progress along the centreline this step (m) and the off-track mask."""
        act = act.clamp(-1, 1)
        c, dt = self.car, self.DT / self.SUB
        i = self.at(self.s)
        slope, dip = self.slope[i], self.dip[i]
        self.hold = (self.hold - self.DT).clamp(min=0)
        go = self.hold <= 0
        for sub in range(self.SUB):
            g = c.grip(self.v, self.wash, (dip * self.v * self.v).clamp(min=-0.7 * G)) * self.pace[:, 1]
            self.q = self.q + (act[:, 0] - self.q).clamp(-dt / c.steer_time, dt / c.steer_time)
            v2 = self.v * self.v
            k = self.q * torch.minimum(g / v2.clamp(min=1.0), torch.full_like(g, 1 / c.min_radius))
            left = g * torch.sqrt((1 - (v2 * k / g) ** 2).clamp(min=0))
            push = torch.minimum(c.power * self.pace[:, 0] / (c.mass * self.v.clamp(min=5)), c.traction * left)
            a = torch.where(act[:, 1] > 0, act[:, 1] * push, act[:, 1] * left) - c.drag(self.v) * (1 - self.tow) * (1 - self.flap) - G * slope
            v0, self.v = self.v, torch.maximum(self.v + a * dt, self.v.clamp(max=3.0)) * go      # never below 3 m/s once it is moving
            vm = 0.5 * (v0 + self.v)
            hm = self.h + 0.5 * vm * k * dt
            self.h = self.h + vm * k * dt
            self.p = self.p + (vm * dt)[:, None] * torch.stack([torch.cos(hm), torch.sin(hm)], 1)
            self.touch((sub + 1) * dt)
        ds = self.ds[self.track]
        base = torch.floor(self.s / ds)
        cand = (base[:, None] + self.win) * ds[:, None]
        # at() floors s/ds: add half a cell so rounding never drops to the previous point
        d2 = ((self.xy[self.at(cand + 0.5 * ds[:, None])] - self.p[:, None]) ** 2).sum(-1)
        sn = cand.gather(1, d2.argmin(1, keepdim=True))[:, 0]
        i = self.at(sn + 0.5 * ds)
        r, psi = self.p - self.xy[i], self.psi[i]
        along = r[:, 0] * torch.cos(psi) + r[:, 1] * torch.sin(psi)
        self.e = -r[:, 0] * torch.sin(psi) + r[:, 1] * torch.cos(psi)
        prog = sn + along - self.s
        self.dist = self.dist + prog
        L = self.len[self.track] * ds
        self.s = torch.remainder(sn + along, L)
        self.last = act
        off = (self.e > self.wl[i] - self.EDGE) | (self.e < self.EDGE - self.wr[i])
        return prog, off
