"""Does the car in front really defend? Nobody told it to cover the inside.

  python defend.py

Two-car races between planners, the chasing car 5% better. On straights 60 to 200 m before a corner,
where is the car in front, compared with where the same driver goes at that spot with nobody around?
Positive means closer to the inside of the coming corner. The comparison is made with the chasing car
close (6 to 25 m behind) and, as a check, far away (over 80 m), where the answer should be zero.
The second part swaps the car in front for the solo driver, which cannot see the car behind."""
import json

import numpy as np
import torch

import tracks
from planner import Planner, duel, load_solo
from race import Race
from sim import Sim

BIN = 10.0      # m


@torch.no_grad()
def own_line(net, names, per=40):
    """Where the solo driver runs on each circuit, by 10 m, from many cars on an empty track."""
    sim = Sim(names, per * len(names), "cuda", seed=4)
    tot = [np.zeros((int(float(n * d) / BIN) + 2, 2)) for n, d in zip(sim.len, sim.ds)]
    for t in range(1100):
        _, off = sim.step(net.pi(sim.obs()))
        sim.reset(off)
        if t > 200:             # after the first 20 s a random start no longer shows
            s, e, k = (x.cpu().numpy() for x in (sim.s, sim.e, sim.track))
            for j in range(len(names)):
                m = k == j
                np.add.at(tot[j], (s[m] / BIN).astype(int), np.stack([e[m], np.ones(m.sum())], 1))
    return [np.where(x[:, 1] > 20, x[:, 0] / np.maximum(x[:, 1], 1), np.nan) for x in tot]


def approach(t):
    """Sign of the coming corner at each map point on a straight 60 to 200 m before it, else 0."""
    k, ds, n = t["k"], t["ds"], len(t["k"])
    out = np.zeros(n)
    for i in range(n):
        a = k[(i + np.arange(int(200 / ds))) % n]
        if np.abs(a[:int(60 / ds)]).max() < 1 / 400 and np.abs(a).max() > 1 / 150:
            out[i] = np.sign(a[np.argmax(np.abs(a) > 1 / 150)])
    return out


@torch.no_grad()
def main(races=520, seconds=60):
    net, names = load_solo(), tracks.TRAIN
    line, T = own_line(net, names), [tracks.load(n) for n in names]
    turn = [approach(t) for t in T]
    sim = Race(names, races, 2, "cuda", seed=31, spread=0.0, alone=0.0)
    P = sim.prg.view(-1, 2)
    sim.pace = torch.where((P < P.flip(1)).flatten()[:, None], 1.05, 1.0).expand(-1, 2).clone()      # the car behind is better
    plan, rows = Planner(sim, net, (0, 1), firm=False), []
    live = torch.ones(races, dtype=torch.bool, device=sim.dev)
    for step in range(int(seconds / sim.DT)):
        if step % 5 == 0 and step > 50:
            g = (sim.prg.view(-1, 2)[:, 0] - sim.prg.view(-1, 2)[:, 1]).cpu().numpy()
            S, off_line, on = sim.s.cpu().numpy(), sim.e.cpu().numpy(), live.cpu().numpy()
            for r in np.flatnonzero(on):
                i = 2 * r + int(g[r] < 0)                            # the car in front
                rows.append((r, abs(g[r]), r % len(names), S[i], off_line[i]))
        _, off = sim.step(plan.act())
        live = live & ~off.view(-1, 2).any(1) & ~sim.crash
    res = {"close": {}, "far": {}}
    for r, gap, j, s, e in rows:
        sg = turn[j][int(s / T[j]["ds"]) % len(turn[j])]
        ref = line[j][int(s / BIN)]
        key = "close" if 6 < gap < 25 else "far" if gap > 80 else None
        if key and sg and np.isfinite(ref):
            res[key].setdefault(r, []).append(sg * (e - ref))        # left is positive, and so is a left-hand corner
    out, rng = {}, np.random.default_rng(0)
    for k, v in res.items():
        m = np.array([np.mean(x) for x in v.values()])               # one number per race: moments in a race go together
        b = [rng.choice(m, len(m)).mean() for _ in range(2000)] if len(m) else [np.nan]
        out[k] = {"races": len(m), "towards_inside_m": round(float(m.mean()), 2), "95%": [round(float(x), 2) for x in np.percentile(b, [2.5, 97.5])],
                  "share_over_1m_inside": round(float((m > 1).mean()), 2), "share_over_1m_outside": round(float((m < -1).mean()), 2)}
        print(k, out[k], flush=True)
    for name, seats in (("leader_plans", (0, 1)), ("leader_blind", (0,))):
        r = duel(net, seats, edge=0.05, seed=31, firm=False)
        out[name] = {k: r[k] for k in ("got_past", "win_from_behind", "fault", "rival_fault", "crash")}
        print(name, out[name], flush=True)
    json.dump(out, open("reports/defend.json", "w"), indent=1)


if __name__ == "__main__":
    main()
