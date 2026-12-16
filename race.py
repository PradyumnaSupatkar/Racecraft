"""Several cars on one circuit: slipstream, dirty air, contact, and who is at fault for it.

Cars are grouped in races of M; cars M*r .. M*r+M-1 share a circuit. The car model is sim.py's.

Air. A car loses drag (slipstream) and downforce (dirty air) behind another one, fading with the gap
along the track and with the sideways offset. Slipstream and DRS are fitted to the speed real cars gain on
straights (real_air.py, fit_air.py) and were fixed before any real overtake was looked at. Dirty air is
an assumption.

DRS, as in F1 from 2011 to 2025. A car that crosses a detection point within a second of the car ahead may
open its rear wing in the zone that follows, until it brakes. Not on the first lap of a race from the grid, unless the
race is only one lap long (the owner's choice: otherwise it would never be used).

Defending (the owner's rule). A car defending (another car less than a second behind it, or alongside but not yet ahead, and no car
less than a second ahead of it) may move across the
track at most twice on a straight, and not at all while braking. Moves are measured from the car's own
racing line (`line`, where the driver goes when alone; set by the planner), so following it is free: a move
is getting more than MOVE m further from it, or coming back towards it by that much. The planner keeps the
rule: a defender that has used its two moves, or is braking (`must`), keeps the part of the road it chose
and does not choose again until the next corner. The counts here measure how well that works. The count starts again in each corner. Once a car has used its moves, or brakes, its line is held
until the next corner or until nobody is close behind.

Contact. Cars are 5.4 x 2.0 m boxes. A touch is a mostly inelastic bump that changes speed and
direction; there is no damage, but a hit at more than CRASH m/s ends the race for both.

Fault (the owner's decision: only the car at fault is penalised).
  1. Less than half a car length alongside: the car behind is at fault.
  2. Otherwise the cars are side by side and owe each other room: the one that moved across towards
     the other, measured against the direction of the track, is at fault.
  3. Both moved across at about the same rate: half each.
A car that leaves the track within PUSHED seconds of being hit by a car at fault was pushed off: it
does not pay for leaving the track, the car that hit it does.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

import tracks
from sim import RACE_CAR, Sim

LENGTH, WIDTH = 5.4, 2.0      # m
BOUNCE = 0.2                  # share of the closing speed that comes back
MOVE = 1.0                    # m sideways that make a move
BEND = 1 / 400                # 1/m: tighter than this is a corner, where moves are free again
CRASH = 10.0                  # m/s of closing speed that ends the race
PUSHED = 1.5                  # s
SEE = 200.0                   # m, how far ahead and behind a driver sees other cars


@dataclass(frozen=True)
class Air:
    tow: float = 0.083        # drag lost right behind another car
    tow_len: float = 88.0     # m over which that fades to about a third
    wash: float = 0.30        # downforce lost right behind another car
    wash_len: float = 20.0    # m
    drs: float = 0.146        # drag lost with the rear wing open


# The values above were fitted to real 2024 speeds (fit_air.py) and are kept for the comparison with real overtakes.
# SHOW is the owner's choice for the races in the viewer: DRS and slipstream stronger than real, for more overtaking.
# Dirty air is unchanged.
MEASURED = Air()
SHOW = Air(tow=0.15, tow_len=120.0, drs=0.22)

DRS_GAP = 1.0                 # s


class Race(Sim):
    SLOT = 7
    OBS = Sim.OBS + 4 + 2 * SLOT

    def __init__(self, names, races, cars=2, device="cuda", car=RACE_CAR, air=Air(), seed=0, spread=0.03, alone=0.15):
        self.M, self.E, self.air, self.spread, self.alone = cars, races, air, spread, alone
        self.ready = False
        Z = [tracks.load(x)["zones"] for x in names]
        super().__init__(names, races * cars, device, car, seed)
        self.track = (torch.arange(self.n, device=self.dev) // cars) % len(names)
        z = lambda *s: torch.zeros(*s, device=self.dev)  # noqa: E731
        self.prg = z(self.n)                            # distance covered, counted from one point for the whole race
        self.order = z(races, cars, cars)               # 1 where the column car is clear ahead of the row car
        self.apart = z(races, cars, cars) + 9           # s since this pair last touched
        self.wrong = z(self.n)                          # s left in which leaving the track is another car's fault
        self.by = torch.arange(self.n, device=self.dev)
        self.pay, self.hit = z(self.n), z(self.n)
        self.out = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.anchor, self.mdir, self.moves = z(self.n), z(self.n), z(self.n)       # where the line was, last move's direction, moves so far
        self.lock = z(self.n) + float("nan")            # how far from its racing line a car must stay, or nan
        self.line = torch.zeros_like(self.wl)           # the racing line, m left of the centre line
        self.ldir = z(self.n)
        self.braking = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.must = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.strayed = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.weave = z(self.n)                          # moves the rule forbids: a third one on a straight, or one under braking
        self.rule = torch.ones(self.n, dtype=torch.bool, device=self.dev)     # False: count forbidden moves, but do not stop them
        # DRS zones per circuit: detection point, start, length (m); unused places never match
        k = max([len(x) for x in Z] + [1])
        self.zones = torch.tensor([[*x, *[(-1e9, -1e9, 0.0)] * (k - len(x))] for x in Z], dtype=torch.float32, device=self.dev)
        self.right = torch.zeros(self.n, k, dtype=torch.bool, device=self.dev)      # may this car open its wing in that zone?
        self.drs_from = z(self.n) - 1e9                 # distance at which DRS is switched on
        self.upper = torch.triu(torch.ones(cars, cars, dtype=torch.bool, device=self.dev), 1)
        # how much speed must come off in the next 200 m, to start more runs before heavy braking
        st = []
        for j in range(len(names)):
            v = self.vref[self.off[j]:self.off[j] + self.len[j]]
            st.append(v - torch.roll(v, -int(200 / float(self.ds[j]))))
        self.stop = torch.cat(st)
        self.ready = True
        self.start(torch.ones(races, dtype=torch.bool, device=self.dev))

    def start(self, m):
        """Put the races in mask m (one entry per race) on the track: cars nose to tail or side by side."""
        E, M = self.E, self.M
        r = lambda *s: torch.rand(*s, device=self.dev, generator=self.rng)  # noqa: E731
        L = (self.len * self.ds)[self.track].view(E, M)[:, 0]
        c = r(E, 8) * L[:, None]                        # the last car's place; 3 in 10 before a heavy stop
        t = self.track.view(E, M)[:, :1]
        hard = self.stop[(torch.floor(c / self.ds[t]).long() % self.len[t]) + self.off[t]].argmax(1)
        s0 = torch.where(r(E) < 0.3, c.gather(1, hard[:, None])[:, 0], c[:, 0])
        gap = torch.where(r(E, M) < 0.5, 4 + 11 * r(E, M), 15 + 45 * r(E, M))
        far = (r(E) < self.alone)[:, None]              # some races are spread out: driving alone still counts
        gap = torch.where(far, (L / M)[:, None].expand(E, M), gap)
        slot = r(E, M).argsort(1)                       # which car starts where
        place = torch.cat([torch.zeros(E, 1, device=self.dev), gap.cumsum(1)[:, :-1]], 1).gather(1, slot)
        s = (s0[:, None] + place).flatten()
        i = self.at(s)
        side = torch.where(slot % 2 == 0, 1.0, -1.0) * torch.where(r(E, 1) < 0.5, 1.0, -1.0)
        half = torch.minimum(self.wl[i], self.wr[i])
        e = side.flatten() * torch.maximum(torch.full_like(half, 1.3), (0.25 + 0.35 * r(self.n)) * half)
        v = self.vref[i] * (0.3 + 0.65 * r(E, 1).expand(E, M).flatten()) * (0.97 + 0.06 * r(self.n))
        mm = m[:, None].expand(E, M).flatten()
        self.reset(mm, s=torch.remainder(s, L[:, None].expand(E, M).flatten()), v=v, e=e)
        self.pace = torch.where(mm[:, None], 1 + self.spread * (2 * r(self.n, 2) - 1), self.pace)
        self.prg = torch.where(mm, place.flatten(), self.prg)
        self.wrong = torch.where(mm, torch.zeros_like(self.wrong), self.wrong)
        self.out = self.out & ~mm
        for k in ("moves", "mdir", "weave"):
            setattr(self, k, torch.where(mm, torch.zeros_like(self.moves), getattr(self, k)))
        self.anchor, self.lock = torch.where(mm, self.e - self.line[self.at(self.s)], self.anchor), torch.where(mm, torch.nan, self.lock)
        self.right, self.hold = self.right & ~mm[:, None], torch.where(mm, torch.zeros_like(self.hold), self.hold)
        self.drs_from = torch.where(mm, torch.full_like(self.drs_from, -1e9), self.drs_from)
        P = self.prg.view(E, M)
        self.order = torch.where(m[:, None, None], (P[:, None] > P[:, :, None]).float(), self.order)
        self.apart = torch.where(m[:, None, None], torch.full_like(self.apart, 9.0), self.apart)

    def grid(self, m=None, drs_lap=2):
        """Standing start: two staggered columns, 8 m between places, in random order, first place 8 m before the
        line. Every driver reacts to the lights in 0.15 to 0.35 s. DRS works from lap drs_lap on."""
        E, M = self.E, self.M
        m = torch.ones(E, dtype=torch.bool, device=self.dev) if m is None else m
        r = lambda *s: torch.rand(*s, device=self.dev, generator=self.rng)  # noqa: E731
        place = r(E, M).argsort(1)                      # 0 is pole
        back = -8.0 * (place + 1).flatten() - LENGTH / 2
        L = (self.len * self.ds)[self.track]
        i = self.at(torch.remainder(back, L))
        e = torch.where(place.flatten() % 2 == 0, 1.0, -1.0) * (0.5 * torch.minimum(self.wl[i], self.wr[i])).clamp(max=3.0)
        mm = m[:, None].expand(E, M).flatten()
        self.reset(mm, s=torch.remainder(back, L), v=torch.zeros_like(back), e=e)
        self.prg = torch.where(mm, back, self.prg)
        self.hold = torch.where(mm, 0.15 + 0.2 * r(self.n), self.hold)
        self.drs_from = torch.where(mm, L * (drs_lap - 1), self.drs_from)
        self.place = place
        for k in ("moves", "mdir", "weave"):
            setattr(self, k, torch.where(mm, torch.zeros_like(self.moves), getattr(self, k)))
        self.anchor, self.lock = torch.where(mm, self.e - self.line[self.at(self.s)], self.anchor), torch.where(mm, torch.nan, self.lock)
        P = self.prg.view(E, M)
        self.order = torch.where(m[:, None, None], (P[:, None] > P[:, :, None]).float(), self.order)

    def wing(self, act):
        """Who has the rear wing open now."""
        x, L = self.zones[self.track], (self.len * self.ds)[self.track][:, None]
        into = torch.remainder(self.s[:, None] - x[:, :, 1], L)
        inside = (into < x[:, :, 2]) & (x[:, :, 2] > 0)
        self.right = self.right & ~(inside & (act[:, 1:] < -0.05))                  # braking shuts it for that zone
        self.open = (inside & self.right & (act[:, 1:] > 0)).any(1)
        self.flap = self.air.drs * self.open.float()

    def detect(self, before):
        """Cars that crossed a detection point since they were at `before` (m along the lap)."""
        x, L = self.zones[self.track], (self.len * self.ds)[self.track][:, None]
        done = torch.remainder(self.s - before + L[:, 0] / 2, L[:, 0]) - L[:, 0] / 2
        past = torch.remainder(self.s[:, None] - x[:, :, 0], L)
        cross = (past < done[:, None]) & (x[:, :, 2] > 0)
        g = self.gaps()
        ahead = torch.where(g > 0, g, 1e6).amin(2).flatten()
        close = (ahead < DRS_GAP * self.v) & (self.prg >= self.drs_from)
        self.right = torch.where(cross, close[:, None], self.right)

    def defending(self, pedal):
        """Count moves on straights by cars with another car less than a second behind, and set who must hold its line."""
        g = self.gaps()
        second = self.v.view(self.E, self.M)[:, :, None].clamp(min=10)
        behind = ((g < -0.5) & (g > -second)).any(2).flatten()
        ahead = ((g > LENGTH) & (g < second)).any(2).flatten()             # attacking the car ahead: its moves are free
        behind = behind & ~ahead
        i = self.at(self.s)
        corner = self.kpeak[i, 0] > BEND
        x = self.e - self.line[i]                                            # from its racing line
        d = x - self.anchor
        turn = (d * self.mdir < -MOVE) | ((self.mdir == 0) & (d.abs() > MOVE))     # a new move: across, or the other way
        on = behind & ~corner & ~self.out
        self.on = on
        self.moves = torch.where(corner, 0.0, self.moves + (turn & on).float())
        self.weave = self.weave + (turn & on & (self.moves > 2)).float()
        self.mdir = torch.where(corner, 0.0, torch.where(turn, torch.sign(d), self.mdir))
        further = d * self.mdir > 0                                          # still going the same way
        self.anchor = torch.where(corner | turn | further | ~behind, x, self.anchor)
        self.braking = pedal < -0.05
        must = on & ((self.moves >= 2) | self.braking)
        self.must = must & self.rule
        held = ~self.lock.isnan()
        # after two moves it may finish the second, but not come back; while braking it may not move at all
        self.ldir = torch.where(self.braking, 0.0, self.mdir)
        on_way = held & ((x - self.lock) * self.ldir > 0)
        self.lock = torch.where(must, torch.where(held & ~on_way, self.lock, x), torch.nan)
        strayed = (x - self.lock).abs() > MOVE                          # nan compares False
        self.weave = self.weave + (strayed & ~self.strayed & self.braking).float()      # a move under braking, counted once
        self.strayed = strayed

    def gaps(self):
        """Metres along the track from the row car to the column car, the short way round."""
        S, L = self.s.view(self.E, self.M), (self.len * self.ds)[self.track].view(self.E, self.M)[:, :1, None]
        g = torch.remainder(S[:, None] - S[:, :, None] + L / 2, L) - L / 2
        o = self.out.view(self.E, self.M)
        return torch.where(o[:, None] | o[:, :, None], 1e6, g)      # a car that is out is nowhere near

    def wake(self):
        g, e = self.gaps(), self.e.view(self.E, self.M)
        de, a = e[:, None] - e[:, :, None], self.air
        near = (g > 3) & (g < 300)
        f = lambda top, length, w: (near * top * torch.exp(-(g - 5).clamp(min=0) / length - (de / w) ** 2)).amax(2).flatten()  # noqa: E731
        self.tow, self.wash = f(a.tow, a.tow_len, 1.5), f(a.wash, a.wash_len, 2.0)

    def obs(self):
        own = super().obs()
        if not self.ready:
            return own
        self.wake()
        E, M = self.E, self.M
        g = self.gaps()
        i = self.at(self.s)
        lean = torch.sin(self.h - self.psi[i])
        me = torch.eye(M, dtype=torch.bool, device=self.dev)[None]
        out = [own, torch.stack([self.tow * 4, self.wash * 4, (self.pace[:, 0] - 1) * 30, (self.pace[:, 1] - 1) * 30], 1)]
        V = lambda x: x.view(E, M)[:, None].expand(E, M, M)  # noqa: E731
        for ahead in (True, False):                     # the nearest car ahead and the nearest behind
            d = torch.where(me | ((g > 0) != ahead) | (g.abs() > SEE), torch.full_like(g, 1e6), g.abs())
            d, j = d.min(2)
            pick = lambda x: V(x).gather(2, j[:, :, None])[:, :, 0].flatten()  # noqa: B023, E731
            ds = g.gather(2, j[:, :, None])[:, :, 0].flatten()
            see = (d.flatten() < 1e5).float()
            out.append(torch.stack([see, ds / 50, (pick(self.e) - self.e) / 6, (pick(self.v) - self.v) / 10, pick(self.e) / 6,
                                    pick(lean) * 3, (ds.abs() < LENGTH).float()], 1) * see[:, None])
        return torch.cat(out, 1)

    def touch(self, t):
        if not self.ready:
            return
        P = self.p.view(self.E, self.M, 2)
        d2 = ((P[:, None] - P[:, :, None]) ** 2).sum(3)
        r, i, j = ((d2 < 34.0) & self.upper).nonzero(as_tuple=True)      # pairs near enough to touch
        if not len(r):
            return
        a, b = r * self.M + i, r * self.M + j
        fa, fb = (torch.stack([torch.cos(self.h[x]), torch.sin(self.h[x])], 1) for x in (a, b))
        na, nb = (torch.stack([-f[:, 1], f[:, 0]], 1) for f in (fa, fb))
        d, ax = self.p[b] - self.p[a], torch.stack([fa, na, fb, nb], 1)
        dot = lambda x: (ax * x[:, None]).sum(2)  # noqa: E731
        room = 0.5 * (LENGTH * (dot(fa).abs() + dot(fb).abs()) + WIDTH * (dot(na).abs() + dot(nb).abs())) - dot(d).abs()
        deep, k = room.min(1)
        hit = deep > 0                                  # boxes overlap when they do so along all four axes
        n = ax[torch.arange(len(a), device=self.dev), k]
        n = n * torch.where((n * d).sum(1) < 0, -1.0, 1.0)[:, None]              # points from a to b
        Va, Vb = self.v[a], self.v[b]
        va, vb = fa * Va[:, None], fb * Vb[:, None]
        close = ((va - vb) * n).sum(1).clamp(min=0) * hit
        # who is at fault, from the moment before the bump
        f = fa + fb
        f = f / f.norm(dim=1, keepdim=True).clamp(min=1e-6)
        along = (d * f).sum(1)
        left = torch.sign(d[:, 1] * f[:, 0] - d[:, 0] * f[:, 1])                 # +1: b is to the left of a
        psi = self.psi[self.at(self.s + self.v * t)]
        ca = Va * torch.sin(self.h[a] - psi[a]) * left                           # a's speed across the track towards b
        cb = -Vb * torch.sin(self.h[b] - psi[b]) * left
        beside = torch.where((ca - cb).abs() < 0.5, 0.5, (ca > cb).float())
        share = torch.where(along > LENGTH / 2, 1.0, torch.where(along < -LENGTH / 2, 0.0, beside))              # a's share
        cost = ((hit & (self.apart[r, i, j] > 0.5)).float() + 0.5 * close) * hit
        self.pay = self.pay.index_add(0, a, share * cost).index_add(0, b, (1 - share) * cost)
        self.hit = self.hit.scatter_reduce(0, torch.cat([a, b]), torch.cat([close, close]), "amax")
        wrong, by = self.wrong.clone(), self.by.clone()
        for x, y, sh in ((a, b, share), (b, a, 1 - share)):
            inno = hit & (sh < 0.25)
            wrong[x[inno]], by[x[inno]] = PUSHED, y[inno]
        self.wrong, self.by = wrong, by
        self.apart[r[hit], i[hit], j[hit]] = 0.0
        # equal masses: share the bump equally and move the boxes apart
        J, gap = (0.5 * (1 + BOUNCE) * close)[:, None] * n, 0.5 * (deep.clamp(min=0) * hit)[:, None] * n
        push = torch.zeros_like(self.p).index_add(0, a, -J).index_add(0, b, J)
        u = self.v[:, None] * torch.stack([torch.cos(self.h), torch.sin(self.h)], 1) + push
        moved = push.abs().sum(1) > 0
        self.v = torch.where(moved, u.norm(dim=1), self.v)
        self.h = torch.where(moved, torch.atan2(u[:, 1], u[:, 0]), self.h)
        self.p = self.p.index_add(0, a, -gap).index_add(0, b, gap)

    def retire(self, m):
        """Take the cars in mask m out of their races: off the map, where nobody sees or meets them."""
        self.out = self.out | m
        far = 1e5 + 100.0 * torch.arange(self.n, device=self.dev)
        self.p = torch.where(m[:, None], torch.stack([far, far], 1), self.p)

    def step(self, act):
        """Returns progress (m) and who left the track. Also sets, per car: pay (fault x size of the
        touches), hit (hardest closing speed, m/s), pushed (left the track because of car `by`);
        per race: crash; and per pair: passed[r, i, j] = 1 when car i got clear ahead of car j."""
        E, M = self.E, self.M
        self.pay, self.hit = torch.zeros_like(self.pay), torch.zeros_like(self.hit)
        self.apart = self.apart + self.DT
        self.wrong = (self.wrong - self.DT).clamp(min=0)
        self.wake()
        self.wing(act.clamp(-1, 1))
        before = self.s
        prog, off = super().step(act)
        prog, off = prog * ~self.out, off & ~self.out
        self.prg = self.prg + prog
        self.detect(before)
        self.defending(act.clamp(-1, 1)[:, 1])
        self.pushed = off & (self.wrong > 0)
        self.crash = (self.hit.view(E, M) > CRASH).any(1)
        P = self.prg.view(E, M)
        lead = P[:, None] - P[:, :, None]               # column car ahead of row car by
        now = torch.where(lead > LENGTH, 1.0, torch.where(lead < -LENGTH, 0.0, self.order))
        self.passed = (self.order > now)                # the column car was ahead, now the row car is
        self.order = now
        return prog, off
