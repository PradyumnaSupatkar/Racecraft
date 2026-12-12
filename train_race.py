"""Stage 2: the solo driver learns to race by racing itself and its own earlier versions.

  python train_race.py --iters 1500 --seed 0 --out checkpoints/race

Starts from a stage 1 driver; the inputs about other cars begin with zero weight, so at first it drives
as if alone. Only the car at fault pays for a collision (race.py). The test circuits are never used."""
import argparse
import json
import os
import time

import torch
from torch import nn

import tracks
from race import Air, Race
from sim import Car, Sim, profile
from train import Policy, lap_times


def grow(solo: dict) -> Policy:
    """A stage 1 driver with extra inputs for other cars, which it ignores until it learns to use them."""
    net = Policy(Race.OBS)
    new = net.state_dict()
    for k, w in solo.items():
        if w.shape != new[k].shape:
            new[k] = torch.cat([w, torch.zeros(w.shape[0], new[k].shape[1] - w.shape[1], device=w.device)], 1)
        else:
            new[k] = w
    net.load_state_dict(new)
    return net


class Alone:
    """A racing driver on an empty track, for the stage 1 measures."""
    def __init__(self, net):
        self.net = net

    def pi(self, o):
        return self.net.pi(torch.cat([o, torch.zeros(len(o), Race.OBS - Sim.OBS, device=o.device)], 1))


@torch.no_grad()
def full_laps(net, names, per=60):
    """Share of cars, from random places and speeds, that complete a lap's distance on an empty track."""
    sim = Sim(names, per * len(names), "cuda", seed=321)
    L, alive = (sim.len * sim.ds)[sim.track], torch.ones(sim.n, dtype=torch.bool, device=sim.dev)
    done = ~alive
    for _ in range(2000):
        _, off = sim.step(net.pi(sim.obs()))
        alive &= ~(off & ~done)
        done |= alive & (sim.dist >= L)
        if bool((done | ~alive).all()):
            break
    return [float(done[sim.track == i].float().mean()) for i in range(len(names))]


@torch.no_grad()
def duels(net, rival, names, races=1040, seconds=60, air=Air(), edge=0.0):
    """net against rival, half of the races starting behind; net's car has `edge` more power and grip.
    A race stops at the first exit or crash."""
    sim = Race(names, races, 2, "cuda", air=air, seed=77, spread=0.0, alone=0.0)
    E = races
    sim.pace[::2] = 1 + edge
    me, up = sim.prg.view(E, 2)[:, 0], sim.prg.view(E, 2)[:, 1]
    behind = me < up
    live = torch.ones(E, dtype=torch.bool, device=sim.dev)
    c = {k: torch.zeros(E, device=sim.dev) for k in ("won", "passes", "passed", "fault", "hurt", "off", "shoved")}
    for _ in range(int(seconds / sim.DT)):
        o = sim.obs().view(E, 2, -1)
        _, off = sim.step(torch.stack([net.pi(o[:, 0]), rival.pi(o[:, 1])], 1).flatten(0, 1))
        pay, off, pushed = sim.pay.view(E, 2), off.view(E, 2), sim.pushed.view(E, 2)
        for k, x in (("passes", sim.passed[:, 0, 1]), ("passed", sim.passed[:, 1, 0]), ("fault", pay[:, 0] >= 1), ("hurt", pay[:, 1] >= 1),
                     ("off", off[:, 0] & ~pushed[:, 0]), ("shoved", pushed[:, 1])):
            c[k] += x.float() * live
        P = sim.prg.view(E, 2)
        c["won"] = torch.where(live, (P[:, 0] > P[:, 1]).float(), c["won"])
        # leaving the track by yourself loses the race, as does a crash you caused
        lost = live & ((off[:, 0] & ~pushed[:, 0]) | pushed[:, 1] | (sim.crash & (pay[:, 0] >= pay[:, 1])))
        c["won"] = torch.where(lost, 0.0, c["won"])
        live = live & ~off.any(1) & ~sim.crash
    f = lambda x, m: round(float(x[m].mean()), 3)  # noqa: E731
    every = torch.ones_like(behind)
    return {"win": f(c["won"], every), "win_from_behind": f(c["won"], behind), "win_from_ahead": f(c["won"], ~behind),
            "passes": f(c["passes"], every), "got_past": f((c["passes"] > 0).float(), behind), "passed": f(c["passed"], every), "fault": f(c["fault"], every),
            "rival_fault": f(c["hurt"], every), "off": f(c["off"], every), "shoved_rival_off": f(c["shoved"], every), "finished": f(live.float(), every)}


SIM = ("p", "h", "v", "q", "s", "e", "dist", "last", "pace", "prg", "order", "apart", "wrong", "by")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--races", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--off", type=float, default=10.0, help="penalty for leaving the track, or for pushing another car off")
    ap.add_argument("--fault", type=float, default=1.5, help="penalty per unit of at-fault contact: 1 a touch + 0.5 per m/s")
    ap.add_argument("--rel", type=float, default=0.5, help="weight of gaining on the rival, against own progress")
    ap.add_argument("--place", type=float, default=1.0, help="reward for a pass, and cost of being passed")
    ap.add_argument("--tow", type=float, default=Air.tow)
    ap.add_argument("--wash", type=float, default=Air.wash)
    ap.add_argument("--spread", type=float, default=0.05, help="cars differ by up to this much in power and in grip")
    ap.add_argument("--warm", type=int, default=20, help="iterations in which only the value estimate learns")
    ap.add_argument("--random", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--solo", default="checkpoints/solo3/best.pt")
    ap.add_argument("--every", type=int, default=50, help="iterations between checks, saves and new sparring partners")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default="checkpoints/race")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    air = Air(tow=a.tow, wash=a.wash)
    sim = Race(tracks.training_set(a.random), a.races, 2, "cuda", air=air, seed=a.seed, spread=a.spread)
    solo = grow(torch.load(a.solo, map_location="cuda", weights_only=False)["model"]).cuda()
    net = grow({k: v for k, v in solo.state_dict().items()}).cuda()
    with torch.no_grad():
        net.logstd.clamp_(min=-1.9)                     # about 0.15: enough noise to discover something new
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    copy = lambda: {k: v.detach().clone() for k, v in net.state_dict().items()}  # noqa: E731
    pool = [solo.state_dict()]                          # past versions to race against; the solo driver stays in
    spar = [Policy(Race.OBS).cuda() for _ in range(4)]
    E, T, half = a.races, a.horizon, a.races // 2
    # the learner drives car 0 everywhere and both cars in the first half; past versions drive the rest
    mine = torch.cat([torch.arange(0, 2 * E, 2), torch.arange(1, 2 * half, 2)]).cuda()
    theirs = torch.arange(2 * half + 1, 2 * E, 2).cuda().chunk(4)
    rival = torch.arange(2 * E).cuda() ^ 1
    B = len(mine)
    buf = lambda *s: torch.zeros(T, B, *s, device="cuda")  # noqa: E731
    O, A, LP, R, D, V = buf(Race.OBS), buf(2), buf(), buf(), buf(), buf()
    ref = {t: profile(tracks.racing_line(t), Car())[1] for t in tracks.TRAIN}
    best, first, spent, state = -1e9, 1, 0.0, os.path.join(a.out, "state.pt")
    if a.resume and os.path.exists(state):
        z = torch.load(state, map_location="cuda", weights_only=False)
        same = lambda d: {k: v for k, v in d.items() if k not in ("resume", "out")}  # noqa: E731
        if same(z["args"]) != same(vars(a)):
            raise SystemExit(f"settings differ from the saved run: {z['args']}")
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        for k in SIM:
            setattr(sim, k, z["sim"][k])
        sim.rng.set_state(z["rng"][0].cpu())
        torch.cuda.set_rng_state(z["rng"][1].cpu())
        torch.set_rng_state(z["rng"][2].cpu())
        pool, best, first, spent = z["pool"], z["best"], z["iter"] + 1, z["spent"]
        print(f"resumed after iteration {z['iter']}", flush=True)
    if first == 1:                                      # the bar to beat: the solo driver in the same seat
        base = {"equal": duels(solo, solo, tracks.TRAIN, air=air), "faster": duels(solo, solo, tracks.TRAIN, air=air, edge=0.05)}
        print(json.dumps({"solo_driver": base}), flush=True)
        json.dump(base, open(os.path.join(a.out, "solo_driver.json"), "w"), indent=1)
    t0, log = time.time() - spent, open(os.path.join(a.out, "log.jsonl"), "a" if first > 1 else "w")

    def save(name, it):
        torch.save({"model": net.state_dict(), "iter": it, "args": vars(a), "car": vars(Car()), "air": vars(air)}, os.path.join(a.out, name))

    def checkpoint(it):
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "sim": {k: getattr(sim, k) for k in SIM}, "pool": pool, "best": best,
                    "rng": (sim.rng.get_state(), torch.cuda.get_rng_state(), torch.get_rng_state()),
                    "iter": it, "spent": time.time() - t0, "args": vars(a)}, state + ".tmp")
        os.replace(state + ".tmp", state)

    for it in range(first, a.iters + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * max(1 - (it - 1) / a.iters, 0.05)
        pick = torch.randint(len(pool), (4,)).tolist()
        for s, j in zip(spar, pick):
            s.load_state_dict(pool[j])
        tot = dict.fromkeys(("km", "passes", "fault", "off", "pushed", "crash"), 0.0)
        with torch.no_grad():
            for t in range(T):
                o_all = sim.obs()
                o = o_all[mine]
                d = net.dist(o)
                act = d.sample()
                O[t], A[t], LP[t], V[t] = o, act, d.log_prob(act).sum(1), net.value(o)
                every = torch.empty(2 * E, 2, device="cuda")
                every[mine] = act
                for s, idx in zip(spar, theirs):
                    every[idx] = s.dist(o_all[idx]).sample()
                near = (sim.prg[rival] - sim.prg).abs() < 60
                prog, off = sim.step(every)
                solo_off = off & ~sim.pushed
                shove = (sim.pushed[rival]) & (sim.by[rival] == torch.arange(2 * E, device="cuda"))
                p = sim.passed
                place = torch.stack([p[:, 0, 1].float() - p[:, 1, 0].float(), p[:, 1, 0].float() - p[:, 0, 1].float()], 1).flatten()
                bill = solo_off | shove | (sim.crash.repeat_interleave(2) & (sim.pay >= 0.5 * sim.pay[rival]) & (sim.pay > 0))
                rew = (prog + a.rel * (prog - prog[rival]) * near) / 10 + a.place * place - a.fault * sim.pay - a.off * (solo_off | shove).float()
                stop = off.view(E, 2).any(1) | sim.crash | (torch.rand(E, device="cuda") < 0.002)
                stop2 = stop.repeat_interleave(2)
                R[t] = rew[mine]
                cut = (stop2 & ~bill)[mine]             # the race ended, but not because of this car: no loss to it
                if bool(cut.any()):
                    R[t] += a.gamma * net.value(sim.obs()[mine]) * cut.float()
                D[t] = stop2[mine].float()
                for k, x in (("km", prog[mine].sum() / 1000), ("passes", place[mine].clamp(min=0).sum()), ("fault", (sim.pay[mine] >= 1).sum()),
                             ("off", solo_off[mine].sum()), ("pushed", shove[mine].sum()), ("crash", sim.crash.sum())):
                    tot[k] = tot[k] + x
                sim.start(stop)
            nv, adv, ADV = net.value(sim.obs()[mine]), torch.zeros(B, device="cuda"), torch.zeros_like(R)
            for t in reversed(range(T)):
                delta = R[t] + a.gamma * (nv if t == T - 1 else V[t + 1]) * (1 - D[t]) - V[t]
                adv = delta + a.gamma * a.lam * (1 - D[t]) * adv
                ADV[t] = adv
            RET = ADV + V
        o, ac, lp, ad, rt = O.flatten(0, 1), A.flatten(0, 1), LP.flatten(), ADV.flatten(), RET.flatten()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        for _ in range(4):
            over = False
            for mb in torch.randperm(T * B, device="cuda").split(T * B // 4):
                d = net.dist(o[mb])
                nlp = d.log_prob(ac[mb]).sum(1)
                ratio = (nlp - lp[mb]).exp()
                pg = -torch.min(ratio * ad[mb], ratio.clamp(0.8, 1.2) * ad[mb]).mean()
                vl = ((net.value(o[mb]) - rt[mb]) / 10).pow(2).mean()
                loss = 0.5 * vl + (pg - a.ent * d.entropy().sum(1).mean()) * (it > a.warm)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    over = float(((ratio - 1) - (nlp - lp[mb])).mean()) > 0.03
                if over:
                    break
            if over:
                break
        if it % a.every == 0 or it == 1:
            lt = lap_times(Alone(net), tracks.TRAIN)    # never tracks.HELD_OUT
            g = [lt[t] / ref[t] - 1 for t in tracks.TRAIN if lt[t]]
            laps = full_laps(Alone(net), tracks.TRAIN)
            duel, fast = duels(net, solo, tracks.TRAIN, air=air), duels(net, solo, tracks.TRAIN, air=air, edge=0.05)
            row = {"iter": it, "min": round((time.time() - t0) / 60, 1), "steps_m": round(it * T * B / 1e6, 1),
                   **{k: round(float(tot[k]) / float(tot["km"]), 3) for k in ("passes", "fault", "off", "pushed", "crash")},
                   "std": [round(x, 2) for x in net.logstd.exp().tolist()], "laps": f"{len(g)}/{len(tracks.TRAIN)}",
                   "vs_line": round(sum(g) / len(g), 4) if g else None, "full_laps": round(sum(laps) / len(laps), 3),
                   "worst": [tracks.TRAIN[laps.index(min(laps))], round(min(laps), 2)], "vs_solo": duel, "faster_car": {k: fast[k] for k in ("got_past", "win_from_behind", "fault", "off")}}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            # wins races, gets round everywhere (the weakest circuit counts extra), and does it cleanly
            score = duel["win"] + fast["got_past"] + sum(laps) / len(laps) + 0.5 * min(laps) - duel["fault"] - fast["fault"]
            if score > best and it > 1:
                best = score
                save("best.pt", it)
            save("last.pt", it)
            if it % a.every == 0:
                pool.append(copy())
                if len(pool) > 16:
                    pool.pop(1 + int(torch.randint(len(pool) - 2, (1,))))      # thin out at random, keep the first and newest
            checkpoint(it)


if __name__ == "__main__":
    main()
