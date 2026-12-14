"""Stage 1: one policy learns to drive from scratch (PPO on the GPU) on random circuits and on real
ones, mirrored and reversed too. The best version is picked on three real circuits it never drives.

  python train.py --iters 1500 --seed 0
"""
import argparse
import json
import os
import time

import torch
from torch import nn

import tracks
from sim import RACE_CAR, Car, Sim, profile


class Policy(nn.Module):
    def __init__(self, obs=Sim.OBS, act=Sim.ACT, width=256):
        super().__init__()
        mlp = lambda out: nn.Sequential(nn.Linear(obs, width), nn.ELU(), nn.Linear(width, width), nn.ELU(),  # noqa: E731
                                        nn.Linear(width, width), nn.ELU(), nn.Linear(width, out))
        self.pi, self.vf = mlp(act), mlp(1)
        self.logstd = nn.Parameter(torch.full((act,), -0.5))
        with torch.no_grad():
            self.pi[-1].weight.mul_(0.01)
            self.pi[-1].bias.zero_()

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.logstd.clamp(-3.5, 0.5).exp(), validate_args=False)

    def value(self, o):
        return self.vf(o)[:, 0] * 10


def load_policy(path, device="cuda"):
    """A saved driver (a file, or one already read). One from before the hills gets inputs for them that do nothing yet."""
    z = path if isinstance(path, dict) else torch.load(path, map_location=device, weights_only=False)
    net, z = Policy().to(device), dict(z["model"])
    for k in ("pi.0.weight", "vf.0.weight"):
        z[k] = nn.functional.pad(z[k], (0, Sim.OBS - z[k].shape[1]))
    net.load_state_dict(z)
    return net.eval()


@torch.no_grad()
def lap_times(net, names, device="cuda", car=Car(), record=False, max_s=200):
    """Flying laps with no exploration noise: start on the centreline, drive one lap to get up to
    speed, time the second. Returns {track: seconds or None if it left the track}."""
    sim = Sim(names, len(names), device, car)
    n = len(names)
    on = torch.ones(n, dtype=torch.bool, device=sim.dev)
    zero = torch.zeros(n, device=sim.dev)
    sim.reset(on, s=zero.clone(), v=zero + 30, e=zero.clone())
    L = sim.len * sim.ds
    t = torch.zeros(n, device=sim.dev)
    cross = torch.full((n, 2), float("nan"), device=sim.dev)
    alive, path = on.clone(), []
    for _ in range(int(2 * max_s / Sim.DT)):
        if record:
            path.append(torch.cat([sim.p, sim.h[:, None], sim.v[:, None], sim.last, sim.q[:, None], sim.dist[:, None]], 1).cpu())
        before = sim.dist.clone()
        prog, off = sim.step(net.pi(sim.obs()))
        alive &= ~off
        for j in (0, 1):
            hit = (before < L * (j + 1)) & (sim.dist >= L * (j + 1)) & alive
            cross[:, j] = torch.where(hit, t + Sim.DT * (L * (j + 1) - before) / prog.clamp(min=1e-3), cross[:, j])
        t += Sim.DT
        if bool((~alive | ~cross[:, 1].isnan()).all()):
            break
    lap = (cross[:, 1] - cross[:, 0]).tolist()
    res = {a: (None if x != x else x) for a, x in zip(names, lap)}
    return (res, torch.stack(path, 1).numpy(), cross.cpu().numpy()) if record else res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--envs", type=int, default=4096)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--off", type=float, default=10.0, help="penalty for leaving the track")
    ap.add_argument("--random", type=int, default=400, help="number of random circuits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="carry on from <out>/state.pt if it exists")
    ap.add_argument("--start", help="begin from this saved driver instead of from nothing")
    ap.add_argument("--race", action="store_true", help="train the race driver: hills, the race car, standing starts, the speed of DRS, and varying grip")
    ap.add_argument("--edge", type=float, default=0.0, help="keep this far (m) inside the track while training")
    ap.add_argument("--out", default="checkpoints/solo")
    ap.add_argument("--snap", type=int, nargs="*", default=[10, 30, 60, 120, 250, 500], help="keep these stages of learning")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    names = tracks.training_set(a.random)
    car = RACE_CAR if a.race else Car()
    Sim.HILLS = a.race                     # stage 1 is on flat roads
    sim = Sim(names, a.envs, "cuda", car, seed=a.seed)
    sim.EDGE = a.edge
    net = load_policy(a.start).train() if a.start else Policy().cuda()
    if a.start:
        with torch.no_grad():
            net.logstd.clamp_(min=-2.0)
    if a.race:
        sim.flap = torch.zeros(a.envs, device="cuda")

    def fresh(m):
        """New places for the cars in m. With --race, one in ten from standstill and half of them with less drag."""
        sim.reset(m)
        if a.race:
            u = torch.rand(a.envs, 3, device="cuda")
            sim.v = torch.where(m & (u[:, 0] < 0.1), torch.zeros_like(sim.v), sim.v)
            sim.flap = torch.where(m, (u[:, 1] < 0.5) * 0.25 * u[:, 2], sim.flap)
            sim.pace = torch.where(m[:, None], 0.93 + 0.11 * torch.rand(a.envs, 2, device="cuda"), sim.pace)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    ref = {t: profile(tracks.racing_line(t), car)[1] for t in tracks.TRAIN}
    T, B = a.horizon, a.envs
    buf = lambda *s: torch.zeros(T, B, *s, device="cuda")  # noqa: E731
    O, A, LP, R, D, V = buf(Sim.OBS), buf(2), buf(), buf(), buf(), buf()
    OFF, PROG = buf(), buf()
    best, first, spent = 1e9, 1, 0.0
    state = os.path.join(a.out, "state.pt")
    # everything that changes during training, so a resumed run carries on exactly where it stopped
    cars = ("p", "h", "v", "q", "s", "e", "dist", "last") + (("flap", "pace") if a.race else ())
    if a.resume and os.path.exists(state):
        z = torch.load(state, map_location="cuda", weights_only=False)
        same = lambda d: {k: v for k, v in d.items() if k not in ("resume", "out")}  # noqa: E731
        if same(z["args"]) != same(vars(a)):
            raise SystemExit(f"settings differ from the saved run: {z['args']}")
        net.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        for k in cars:
            setattr(sim, k, z["cars"][k])
        sim.rng.set_state(z["rng"][0].cpu())
        torch.cuda.set_rng_state(z["rng"][1].cpu())
        torch.set_rng_state(z["rng"][2].cpu())
        best, first, spent = z["best"], z["iter"] + 1, z["spent"]
        print(f"resumed after iteration {z['iter']}", flush=True)
    t0, log = time.time() - spent, open(os.path.join(a.out, "log.jsonl"), "a" if first > 1 else "w")

    def checkpoint(it):
        tmp = state + ".tmp"        # written aside first: a power cut can't leave a broken file
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "cars": {k: getattr(sim, k) for k in cars},
                    "rng": (sim.rng.get_state(), torch.cuda.get_rng_state(), torch.get_rng_state()), "best": best,
                    "iter": it, "spent": time.time() - t0, "args": vars(a)}, tmp)
        os.replace(tmp, state)

    def save(name, it):
        torch.save({"model": net.state_dict(), "iter": it, "args": vars(a), "car": vars(car)}, os.path.join(a.out, name))
    if first == 1:
        save("iter0.pt", 0)
    for it in range(first, a.iters + 1):
        frac = 1 - (it - 1) / a.iters
        for g in opt.param_groups:
            g["lr"] = a.lr * max(frac, 0.05)
        with torch.no_grad():
            for t in range(T):
                o = sim.obs()
                d = net.dist(o)
                act = d.sample()
                O[t], A[t], LP[t], V[t] = o, act, d.log_prob(act).sum(1), net.value(o)
                prog, off = sim.step(act)
                OFF[t], PROG[t] = off.float(), prog
                R[t] = prog / 10 - a.off * off.float()
                cut = (torch.rand(B, device="cuda") < 0.002) & ~off    # fresh start now and then
                if cut.any():
                    R[t] += a.gamma * net.value(sim.obs()) * cut.float()
                D[t] = (off | cut).float()
                fresh(off | cut)
            nv, adv, ADV = net.value(sim.obs()), torch.zeros(B, device="cuda"), torch.zeros_like(R)
            for t in reversed(range(T)):
                nxt = nv if t == T - 1 else V[t + 1]
                delta = R[t] + a.gamma * nxt * (1 - D[t]) - V[t]
                adv = delta + a.gamma * a.lam * (1 - D[t]) * adv
                ADV[t] = adv
            RET = ADV + V
        o, ac, lp, ad, rt = O.flatten(0, 1), A.flatten(0, 1), LP.flatten(), ADV.flatten(), RET.flatten()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        for _ in range(4):
            stop = False
            for mb in torch.randperm(T * B, device="cuda").split(T * B // 4):
                d = net.dist(o[mb])
                nlp = d.log_prob(ac[mb]).sum(1)
                ratio = (nlp - lp[mb]).exp()
                pg = -torch.min(ratio * ad[mb], ratio.clamp(0.8, 1.2) * ad[mb]).mean()
                vl = ((net.value(o[mb]) - rt[mb]) / 10).pow(2).mean()
                loss = pg + 0.5 * vl - a.ent * d.entropy().sum(1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    stop = float(((ratio - 1) - (nlp - lp[mb])).mean()) > 0.03
                if stop:
                    break
            if stop:
                break
        if it in a.snap:
            save(f"iter{it}.pt", it)
        if it % 50 == 0 or it == 1:
            lt = lap_times(net, tracks.TRAIN, car=car)     # never tracks.HELD_OUT: those are for the final check
            part = {}
            for key, sub in (("train", [t for t in tracks.TRAIN if t not in tracks.DEV]), ("dev", tracks.DEV)):
                g = [lt[t] / ref[t] - 1 for t in sub if lt[t]]
                part[key] = (len(g), len(sub), round(sum(g) / len(g), 4) if g else None)
            row = {"iter": it, "min": round((time.time() - t0) / 60, 1), "steps_m": round(it * T * B / 1e6, 1),
                   "v_kmh": round(float(sim.v.mean()) * 3.6), "off_per_km": round(float(OFF.sum() / (PROG.sum().clamp(min=1) / 1000)), 3),
                   "std": [round(x, 2) for x in net.logstd.exp().tolist()], 
                   **{f"{k}_laps": f"{v[0]}/{v[1]}" for k, v in part.items()}, **{f"{k}_vs_line": v[2] for k, v in part.items()}}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            score = sum(v[1] - v[0] + (v[2] if v[2] is not None else 1) * w for v, w in ((part["dev"], 1), (part["train"], 0.01)))
            if score < best:
                best = score
                save("best.pt", it)
            save("last.pt", it)
            checkpoint(it)


if __name__ == "__main__":
    main()
