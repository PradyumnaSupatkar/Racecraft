"""A racing driver that thinks ahead. It drives with the stage 1 driver, but several times a second it
tries a set of options in the simulator and takes the best one.

An option is a part of the road to stay in, and optionally easing off first. The solo driver is shown
only that part of the road, so it drives a sensible line inside it and leaves the rest to the other
car. Each option is played out for HORIZON seconds with the other cars carrying on as they are, and
scored by: progress, ground gained on the rivals, places, contact, leaving the track, and the speed it
ends with."""
from __future__ import annotations

import os

import torch

import tracks
from race import CRASH, LENGTH, Race
from sim import LOOK, Sim
from train import load_policy

HORIZON = 3.0       # s
EVERY = 2           # steps of 0.1 s between decisions; cars take turns
STATE = ("p", "h", "v", "q", "s", "e", "dist", "last", "pace", "prg", "order", "apart", "wrong", "out", "hold", "right", "drs_from", "anchor", "mdir", "moves", "lock", "ldir", "braking", "must", "strayed", "weave", "rule")
WIDE = 50.0         # m: no limit on that side

# (which part of the road, how long to keep to it in s, pedal limit, how long that lasts in s)
OPTIONS = [("all", 9, 1, 0), ("all", 9, 0, 0.5), ("all", 9, -0.5, 0.6), ("all", 9, -0.3, 1.2),
           ("left", 9, 1, 0), ("right", 9, 1, 0), ("ahead+", 9, 1, 0), ("ahead-", 9, 1, 0), ("ahead+", 1.5, 1, 0), ("ahead-", 1.5, 1, 0),
           ("behind+", 9, 1, 0), ("behind-", 9, 1, 0), ("ahead+", 9, 0, 0.4), ("ahead-", 9, 0, 0.4)]


def load_solo(path="checkpoints/solo5/last.pt", device="cuda"):
    return load_policy(path, device)


@torch.no_grad()
def racing_line(net, sim, cars=6, seconds=150):
    """Where the driver goes when it is alone: sim.line, m left of the centre line at every point of every circuit.
    Kept in data/lines, one file per circuit and driver."""
    os.makedirs("data/lines", exist_ok=True)
    tag = str(abs(hash(tuple(round(float(p.flatten()[0]), 6) for p in net.parameters()))) % 10 ** 8)
    for j, name in enumerate(sim.names):
        f = f"data/lines/{name}_{tag}_smooth.pt"
        if not os.path.exists(f):
            s = Sim([name], cars, sim.dev, sim.car, seed=3)
            n, add, cnt = int(s.len[0]), torch.zeros(int(s.len[0]), device=sim.dev), torch.zeros(int(s.len[0]), device=sim.dev)
            w = torch.full((cars,), WIDE, device=sim.dev)
            for t in range(int(seconds / s.DT)):
                _, off = s.step(drive(net, s, -w, w, torch.ones(cars, device=sim.dev)))
                s.reset(off)
                if t > 100:
                    i = s.at(s.s)
                    add.index_add_(0, i, s.e)
                    cnt.index_add_(0, i, torch.ones_like(s.e))
            line = (add / cnt.clamp(min=1)).cpu()
            seen = (cnt > 0).cpu()
            idx = torch.arange(n, dtype=torch.float)
            k = idx[seen]
            v = line[seen]
            # fill the gaps between points that were driven over, going round
            kk, vv = torch.cat([k - n, k, k + n]), torch.cat([v, v, v])
            pos = torch.searchsorted(kk, idx).clamp(1, len(kk) - 1)
            a, b = kk[pos - 1], kk[pos]
            line = vv[pos - 1] + (vv[pos] - vv[pos - 1]) * (idx - a) / (b - a)
            # smooth over about 40 m: single passes leave the average jagged from one map point to the next
            r = max(1, int(20 / float(s.ds[0])))
            line = torch.nn.functional.avg_pool1d(torch.cat([line[-r:], line, line[:r]])[None, None], 2 * r + 1, stride=1)[0, 0]
            torch.save(line, f)
        o, n = int(sim.off[j]), int(sim.len[j])
        sim.line[o:o + n] = torch.load(f, weights_only=True).to(sim.dev)


def drive(net, sim, lo, hi, cap, value=False):
    """The solo driver's action when it is told the road runs from lo to hi (m, left is positive) and
    may not press the pedal beyond cap."""
    o = Sim.obs(sim)
    i = sim.at(sim.s)
    # outside its part of the road: steer across to it at up to 4 m/s, on top of following the bend
    want = torch.minimum(torch.maximum(sim.e, lo + 0.2), hi - 0.2) - sim.e
    want = torch.minimum(torch.maximum(want, 0.6 - sim.wr[i] - sim.e), sim.wl[i] - 0.6 - sim.e) * ((sim.e < lo) | (sim.e > hi))
    across = sim.v * torch.sin(sim.h - sim.psi[i])
    move = ((1.2 * want).clamp(-4, 4) - across) / 0.4 / sim.car.grip(sim.v) * (want.abs() > 0.05)
    # never claim that the car is already outside its part of the road
    lo, hi = torch.minimum(lo, sim.e - 0.4), torch.maximum(hi, sim.e + 0.4)
    L, R = torch.minimum(hi, sim.wl[i]), torch.minimum(-lo, sim.wr[i])
    c = torch.where((lo > -WIDE / 2) | (hi < WIDE / 2), (L - R) / 2, torch.zeros_like(L))
    n = len(LOOK)
    a = sim.at(sim.s[:, None] + sim.look)
    wl = torch.minimum(sim.wl[a], hi[:, None]) - c[:, None]
    wr = torch.minimum(sim.wr[a], -lo[:, None]) + c[:, None]
    o = torch.cat([o[:, :1], ((sim.e - c) / 6)[:, None], o[:, 2:7 + 2 * n], wl.clamp(min=1) / 6 - 1, wr.clamp(min=1) / 6 - 1, o[:, 7 + 4 * n:]], 1)
    act = net.pi(o).clamp(-1, 1)
    return torch.stack([(act[:, 0] + move).clamp(-1, 1), torch.minimum(act[:, 1], cap)], 1)


class Planner:
    """Chooses for the cars in `seats` of every race; the other cars are the solo driver unless told otherwise."""

    def __init__(self, sim: Race, net, seats=(0,), rel=0.5, stick=0.05, margin=0.9, tail=1.5, horizon=HORIZON, close=0.6, defend=True, firm=True, care=3.0):
        self.sim, self.net, self.seats, self.rel, self.stick, self.margin = sim, net, seats, rel, stick, margin
        if not bool(sim.line.any()):
            racing_line(net, sim)                       # where each car's moves are measured from (the no-weaving rule)
        self.tail, self.horizon, self.close, self.defend, self.firm, self.care = tail, horizon, close, defend, firm, care
        E, M, K = sim.E, sim.M, len(OPTIONS)
        self.K, self.t = K, 0
        self.copies = {}                                # room to play out the options, by number of cars planning at once
        z = torch.zeros(sim.n, device=sim.dev)
        self.lo, self.hi, self.cap = z - WIDE, z + WIDE, z + 1          # what each car is doing now
        self.road_t, self.cap_t = z + 99, z.clone()                     # s left of it
        self.choice = torch.zeros(sim.n, dtype=torch.long, device=sim.dev)
        self.used = torch.zeros(K, device=sim.dev)
        if seats:
            order = torch.rand(E, len(seats), device=sim.dev, generator=torch.Generator(device=sim.dev).manual_seed(5)).argsort(1)
            self.turn = torch.tensor(seats, device=sim.dev)[order]

    def options(self, race, seat):
        """Limits for every race and option: lo, hi, time, cap, time."""
        s, E, M = self.sim, self.sim.E, self.sim.M
        e, g = s.e.view(E, M)[race], s.gaps()[race, seat]                        # metres to each car
        i = s.at(s.s).view(E, M)[race, seat]
        wl, wr = s.wl[i], s.wr[i]
        g = torch.where(torch.arange(M, device=s.dev) == seat[:, None], torch.full_like(g, 1e6), g)
        out = []
        for part, t, cap, ct in OPTIONS:
            lo, hi = torch.full_like(wl, -WIDE), torch.full_like(wl, WIDE)
            if part == "left":
                lo = (wl - wr) / 2
            elif part == "right":
                hi = (wl - wr) / 2
            elif part != "all":
                d = torch.where((g > -LENGTH) if part.startswith("ahead") else (g < LENGTH), g.abs(), 1e6)
                d, j = d.min(1)
                r, near = e.gather(1, j[:, None])[:, 0], d < 80
                if part.endswith("+"):                                  # to the left of that car
                    lo = torch.where(near, torch.minimum(r + 2.0 + self.margin, wl - 1.0), lo)
                else:
                    hi = torch.where(near, torch.maximum(r - 2.0 - self.margin, -wr + 1.0), hi)
            out.append(torch.stack([lo, hi, torch.full_like(lo, t), torch.full_like(lo, cap), torch.full_like(lo, ct)], 1))
        return torch.stack(out, 1)                                      # E, K, 5

    @torch.no_grad()
    def decide(self, race, seat):
        """Choose for some cars at once: car seat[n] of race race[n]. Each gets its own copies of its race."""
        s, M, K, E = self.sim, self.sim.M, self.K, len(race)
        if E not in self.copies:
            self.copies[E] = Race(s.names, E * K, M, s.dev, s.car, s.air, spread=0)
        c = self.copies[E]
        c.line = s.line
        row, rk, sk = torch.arange(E, device=s.dev), torch.arange(E * K, device=s.dev), seat.repeat_interleave(K)
        spread = lambda x: x.view(s.E, M, -1)[race][:, None].expand(E, K, M, x[0].numel()).reshape(E * K * M, *x.shape[1:]).clone()  # noqa: E731
        c.track = spread(s.track)
        for k in STATE:
            x = getattr(s, k)
            setattr(c, k, x[race][:, None].expand(E, K, M, M).flatten(0, 1).clone() if k in ("order", "apart") else spread(x))
        c.by = spread(s.by % M) + rk.repeat_interleave(M) * M
        g = s.gaps()[race, seat] + 1e6 * (torch.arange(M, device=s.dev) == seat[:, None])
        free = ~((g > -LENGTH / 2) & (g < 60)).any(1)
        # a firm driver does not look out for cars that are now behind it: contact with them is their fault. If it
        # minded being hit from behind, it would get out of the way of every car that comes close
        # Easing off is the exception: braking in front of a car that is close behind is brake testing
        slows = torch.tensor([o[2] < 1 for o in OPTIONS], device=s.dev).repeat(E)
        minds = ((g > -LENGTH / 2) | (not self.firm)).repeat_interleave(K, 0) | slows[:, None]
        opt = self.options(race, seat)
        now = torch.stack([self.lo, self.hi, self.road_t, self.cap, self.cap_t], 1).view(s.E, 1, M, 5)[race].expand(E, K, M, 5).clone()
        now[row, :, seat] = opt
        lo, hi, rt, cap, ct = now.reshape(-1, 5).unbind(1)
        me = rk * M + sk
        score, live, disc = torch.zeros(E * K, device=s.dev), torch.ones(E * K, device=s.dev), 1.0
        for t in range(int(self.horizon / s.DT)):
            on, ease = rt > t * s.DT, ct > t * s.DT
            act = drive(self.net, c, torch.where(on, lo, -WIDE), torch.where(on, hi, WIDE), torch.where(ease, cap, 1.0))
            prog, off = c.step(act)
            pv = prog.view(-1, M)
            # gain on the cars within 60 m
            P = c.prg.view(-1, M)
            near = ((P - P[rk, sk][:, None]).abs() < 60).float()
            others = near.sum(1) - 1
            gain = (near * (pv[rk, sk][:, None] - pv)).sum(1) / others.clamp(min=1)
            g, e = c.gaps()[rk, sk], c.e.view(-1, M)
            tight = (g.abs() < LENGTH + 0.6) & ((e - e[rk, sk][:, None]).abs() < 2.0 + self.margin * 0.6)
            tight[rk, sk] = False
            bump = (c.hit[me] > 0) & ((tight & minds).any(1) | (not self.firm))
            r = (pv[rk, sk] + self.rel * gain) / 10 - 3.0 * self.care * c.pay[me] - bump.float() * (1 + 2 * slows.float()) - self.close * (tight & minds).any(1).float()
            passed = c.passed[rk, sk].float().sum(1) - c.passed[rk, :, sk].float().sum(1)
            shove = (c.pushed & (c.by == me.repeat_interleave(M))).view(-1, M).any(1).float()
            # being hit is bad, but only a crash it would be blamed for ends the plan: otherwise the car in
            # front gives way to anyone who looks like running into it
            over = off[me] | ((c.hit[me] > CRASH) & (c.pay[me] > 1))
            r = r + passed - 10 * self.care * ((off[me] & ~c.pushed[me]).float() + shove)
            score += disc * live * r
            live = live * (~over).float()
            disc *= 0.99
        # the speed it carries on with is worth that many more seconds of progress
        score += disc * live * c.v[me] * self.tail / 10
        score = score.view(E, K)
        alone = (s.gaps()[race, seat].abs() + 1e6 * (torch.arange(M, device=s.dev) == seat[:, None])).amin(1) > 80
        score[alone, 0] += 1e3        # nobody near: just drive
        # easing off is for a car ahead or alongside, not for one behind: that one has to look out
        score[free[:, None] & torch.tensor([o[2] < 1 for o in OPTIONS], device=s.dev)] -= 1e3
        if not self.defend:             # for an experiment: ignore a car behind until it is alongside
            score[free, 0] += 1e3
        old = self.choice.view(s.E, M)[race, seat]
        score[torch.arange(E, device=s.dev), old] += self.stick
        best = score.argmax(1)
        self.used += torch.bincount(best, minlength=K)
        o = opt[torch.arange(E, device=s.dev), best]
        idx = race * M + seat
        for name, col in (("lo", 0), ("hi", 1), ("road_t", 2), ("cap", 3), ("cap_t", 4)):
            x = getattr(self, name).clone()
            x[idx] = o[:, col]
            setattr(self, name, x)
        self.choice[idx] = best
        return score

    @torch.no_grad()
    def act(self):
        """Actions for all cars now. Call once per simulator step."""
        m = len(self.seats)
        if m:                                           # half of the cars plan, then the other half, drawn for each race
            half = [x for x in (self.turn[:, :(m + 1) // 2], self.turn[:, (m + 1) // 2:]) if x.shape[1]]
            rounds = half * 2 if self.t == 0 and m > 1 else [x for n, x in enumerate(half) if self.t % EVERY == n * EVERY // 2]
            for x in rounds:                            # at the start twice: nobody plans without knowing the others' plans
                race, pos = torch.ones_like(x).nonzero(as_tuple=True)
                seat = x[race, pos]
                free = ~self.sim.must[race * self.sim.M + seat]        # a defender out of moves, or braking, keeps its line
                if bool(free.any()):
                    self.decide(race[free], seat[free])
            self.road_t = torch.where(self.sim.must, self.road_t.clamp(min=0.5), self.road_t)
        a = drive(self.net, self.sim, torch.where(self.road_t > 0, self.lo, -WIDE), torch.where(self.road_t > 0, self.hi, WIDE),
                  torch.where(self.cap_t > 0, self.cap, 1.0))
        self.road_t, self.cap_t, self.t = self.road_t - self.sim.DT, self.cap_t - self.sim.DT, self.t + 1
        return a


@torch.no_grad()
def duel(net, seats=(0,), names=None, races=520, seconds=60, edge=0.0, air=None, seed=77, **kw):
    """Two-car races on the training and practice circuits; car 0 is measured, half the time from behind.
    A race stops when a car leaves the track or crashes heavily."""
    names = names or tracks.TRAIN
    sim = Race(names, races, 2, "cuda", seed=seed, spread=0.0, alone=0.0, **({"air": air} if air else {}))
    E = races
    sim.pace[::2] = 1 + edge
    plan = Planner(sim, net, seats, **kw)
    behind = sim.prg.view(E, 2)[:, 0] < sim.prg.view(E, 2)[:, 1]
    gap0 = (sim.prg.view(E, 2)[:, 0] - sim.prg.view(E, 2)[:, 1]).abs()
    live = torch.ones(E, dtype=torch.bool, device=sim.dev)
    z = lambda: torch.zeros(E, device=sim.dev)  # noqa: E731
    c = {k: z() for k in ("won", "passes", "passed", "fault", "hurt", "off", "shoved", "crash", "km", "bump")}
    eased, events = torch.full((sim.n,), 99.0, device=sim.dev), []
    for step in range(int(seconds / sim.DT)):
        act = plan.act()
        eased = torch.where(plan.cap_t > -sim.DT / 2, 0.0, eased + sim.DT)      # s since this car chose to ease off
        prog, off = sim.step(act)
        for r, w, b in (sim.passed & live[:, None, None]).nonzero().tolist():    # car w got clear of car b in race r
            events.append({"track": names[int(sim.track[2 * r])], "s": round(float(sim.s[2 * r + w]), 1), "t": round(step * sim.DT, 1), "by": w, "seed": seed, "race": r,
                           "gap0": round(float(gap0[r]), 1), "eased": round(float(eased[2 * r + b]), 1), "v": round(float(sim.v[2 * r + w]), 1)})
        pay, off, pushed = sim.pay.view(E, 2), off.view(E, 2), sim.pushed.view(E, 2)
        lost = live & ((off[:, 0] & ~pushed[:, 0]) | pushed[:, 1] | (sim.crash & (pay[:, 0] >= pay[:, 1])))
        for k, x in (("passes", sim.passed[:, 0, 1]), ("passed", sim.passed[:, 1, 0]), ("fault", pay[:, 0] >= 1), ("hurt", pay[:, 1] >= 1),
                     ("off", off[:, 0] & ~pushed[:, 0]), ("shoved", pushed[:, 1]), ("crash", sim.crash)):
            c[k] += x.float() * live
        c["km"] += prog.view(E, 2)[:, 0] / 1000 * live
        c["bump"] = torch.maximum(c["bump"], sim.hit.view(E, 2)[:, 0] * live)
        P = sim.prg.view(E, 2)
        c["won"] = torch.where(live, (P[:, 0] > P[:, 1]).float(), c["won"])
        c["won"] = torch.where(lost, 0.0, c["won"])
        live = live & ~off.any(1) & ~sim.crash
    m = lambda x, w=None: round(float((x if w is None else x[w]).mean()), 3)  # noqa: E731
    return {"win": m(c["won"]), "win_from_behind": m(c["won"], behind), "win_from_ahead": m(c["won"], ~behind),
            "got_past": m((c["passes"] > 0).float(), behind), "was_passed": m((c["passed"] > 0).float(), ~behind),
            "fault": m(c["fault"]), "rival_fault": m(c["hurt"]), "off": m(c["off"]), "shoved_rival": m(c["shoved"]), "crash": m(c["crash"]),
            "finished": m(live.float()), "used": (plan.used / plan.used.sum().clamp(min=1)).cpu().numpy().round(2).tolist(), "events": events}


@torch.no_grad()
def field(net, cars=6, names=None, races=65, seconds=75, laps=0, spread=0.03, seed=77, planned=True, record=False, air=None, say=0, stop=0, save=None, weave_rule=True, **kw):
    """Races with more cars, each up to `spread` better or worse than standard, in random order.
    laps > 0: from a standing start on the grid, over that many laps. Otherwise `seconds` long from a random
    place on the circuit. A car that leaves the track or is in a heavy crash is out; the others carry on.
    Cars that have finished drive on, but nothing that happens to them counts any more.

    save: a file in which to keep the state now and then; if it is there already, the races carry on from it.

    Each pass is logged with where the two cars were last level (s) and where the pass was complete (clear),
    the lap, and whether the passing car had DRS open when they were level."""
    names = names or tracks.TRAIN
    sim = Race(names, races, cars, "cuda", seed=seed, spread=spread, alone=0.0, **({"air": air} if air else {}))
    E, M = races, cars
    L = (sim.len * sim.ds)[sim.track]
    half = weave_rule == "half"                     # the rule in even races only, to compare on the same circuits at once
    sim.rule[:] = (torch.arange(sim.n, device=sim.dev) // cars % 2 == 0) if half else bool(weave_rule)
    if laps:
        sim.grid(drs_lap=1 if laps == 1 else 2)
        seconds = stop or laps * 130
    plan = Planner(sim, net, tuple(range(M)) if planned else (), **kw)
    z = lambda: torch.zeros(E, device=sim.dev)  # noqa: E731
    c, rows, events = {k: z() for k in ("passes", "lap1_passes", "drs_passes", "touches", "off", "pushed_off", "crashed", "three_wide")}, [], []
    base = (sim.s - sim.prg).view(E, M)[:, :1].expand(E, M).flatten() if not laps else torch.zeros(E * M, device=sim.dev)
    finish = torch.full((sim.n,), float("nan"), device=sim.dev)
    lead = lambda: sim.prg.view(E, M)[:, :, None] - sim.prg.view(E, M)[:, None]      # row car ahead of column car by  # noqa: E731
    was_lead, level, wing = lead(), torch.zeros(E, M, M, device=sim.dev), torch.zeros(E, M, M, dtype=torch.bool, device=sim.dev)
    grid, first = sim.prg.clone(), 0
    parts = lambda x: {k: v for k, v in vars(x).items() if torch.is_tensor(v)}  # noqa: E731
    if save and os.path.exists(save):
        d = torch.load(save, map_location="cuda", weights_only=False)
        vars(sim).update(d["sim"])
        vars(plan).update(d["plan"])
        c, rows, events, finish, was_lead, level, wing, grid, first = d["rest"]
        rows = [x.cpu() for x in rows]
        print(f"carrying on from {first * sim.DT:.0f} s", flush=True)
    for step in range(first, int(seconds / sim.DT)):
        if save and step % 100 == 0 and step > first:
            torch.save({"sim": parts(sim), "plan": {**parts(plan), "t": plan.t}, "rest": (c, rows, events, finish, was_lead, level, wing, grid, step)}, save + ".tmp")
            os.replace(save + ".tmp", save)
        act = plan.act()
        if record:
            opened = sim.flap / max(sim.air.drs, 1e-6) if step else torch.zeros(sim.n, device=sim.dev)
            rows.append(torch.stack([sim.p[:, 0], sim.p[:, 1], sim.h, sim.v, act[:, 1] * (sim.hold <= sim.DT), sim.q, sim.prg + base, sim.out.float(), opened], 1).cpu())
        was, before = ~sim.out & finish.isnan(), sim.prg
        _, off = sim.step(act)
        both = was.view(E, M)[:, None] & was.view(E, M)[:, :, None]
        crash = (sim.hit > CRASH) & ~sim.out
        for k, x in (("touches", (sim.pay >= 1) & was), ("off", off & ~sim.pushed & was), ("pushed_off", off & sim.pushed & was), ("crashed", crash & ~off & was)):
            c[k] += x.view(E, M).sum(1)
        now = lead()
        drew = (now > 0) & (was_lead <= 0)                              # the row car has just drawn level with the column car
        level = torch.where(drew, sim.s.view(E, M)[:, :, None], level)
        wing = torch.where(drew, sim.open.view(E, M)[:, :, None], wing)
        was_lead = now
        p = sim.passed & both
        lap = torch.floor(sim.prg / L).clamp(min=0).view(E, M) + 1
        c["passes"] += p.sum((1, 2))
        c["lap1_passes"] += (p & (lap[:, :, None] == 1)).sum((1, 2)) * (laps > 0)
        c["drs_passes"] += (p & wing).sum((1, 2))
        for r, w, b in p.nonzero().tolist():
            events.append({"track": names[int(sim.track[M * r])], "race": r, "t": round(step * sim.DT, 1), "by": w, "of": b, "lap": int(lap[r, w]),
                           "s": round(float(level[r, w, b]), 1), "clear": round(float(sim.s[M * r + w]), 1), "drs": bool(wing[r, w, b])})
        c["three_wide"] += ((sim.gaps().abs() < LENGTH).sum(2) >= 3).any(1).float() * sim.DT
        sim.retire(off | crash)
        if laps:
            done = was & ~sim.out & (sim.prg >= laps * L)
            finish = torch.where(done, (step + (laps * L - before) / (sim.prg - before).clamp(min=1e-3)) * sim.DT, finish)
            if bool((sim.out | ~finish.isnan()).all()):
                break
        if say and step % say == 0:
            print(f"{step * sim.DT:.0f} s", {k: round(float(v.mean()), 2) for k, v in c.items()}, flush=True)
    if save and os.path.exists(save):
        os.remove(save)
    c["weaving"] = sim.weave.view(E, M).sum(1)
    c["cars_finishing"] = (~finish.isnan() if laps else ~sim.out).float().view(E, M).mean(1)
    if half:
        even = torch.arange(E, device=sim.dev) % 2 == 0
        out = {name: {k: round(float(v[m].mean()), 3) for k, v in c.items()} for name, m in (("rule", even), ("no_rule", ~even))}
    else:
        out = {k: round(float(v.mean()), 3) for k, v in c.items()}
    sim.finish, sim.grid_place = finish, grid
    return (out, events, sim, torch.stack(rows).numpy()) if record else (out, events)


if __name__ == "__main__":
    import json
    import os
    net, out = load_solo(), {}
    for name, seats, edge in (("planner v planner, car 0 5% better", (0, 1), 0.05), ("planner v planner, equal cars", (0, 1), 0.0)):
        out[name] = duel(net, seats, edge=edge)
        print(name, {k: v for k, v in out[name].items() if k != "events"}, flush=True)
        json.dump(out, open(os.path.join("runs", "planner_duels.json"), "w"))
