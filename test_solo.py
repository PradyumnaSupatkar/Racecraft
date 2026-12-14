"""Stage 1 test: does the driver cope with circuits it never trained on?

Fixed before the final driver was run on them:
  circuits   Silverstone, SaoPaulo, Suzuka (tracks.HELD_OUT)
  driver     checkpoints/<run>/best.pt, chosen on the training circuits only
  measures   1. flying lap with no exploration noise, against the computed racing line driven at the
                limit of the same physics (the same measure on training circuits for comparison)
             2. reliability: 200 cars per circuit from random places and speeds, share that cover one
                full lap's distance without leaving the track
  passes if  every unseen circuit gets a clean flying lap, and the mean gap to the line there is
             within 2 percentage points of the training circuits' gap
Disclosure: an early 4-minute test driver was shown on these circuits while building the viewer.
Nothing was changed because of it.

Run 1 (reports/test_solo_run1.txt) failed: 0 of 3. That driver trained on 13 real circuits only.
Run 2, written down before its driver finished training: 400 random circuits added, ten real ones
also mirrored and reversed, and three real circuits (tracks.DEV) held back to pick the driver. Same
circuits, measures and pass mark; the trained gap is over the ten real training circuits. Because
run 1 was seen first, run 2 is a second look at the same three circuits, not a fresh test.
That driver (solo2) was never run on the unseen circuits: it finished only 1 of 3 DEV circuits, because
it saw the road ahead as points up to 50 m apart and short corners fell between them. Run 2 is
therefore made with solo3, which sees the road ahead without gaps and also trains on tighter random
corners. Both changes came from the training and DEV circuits only. Written before solo3 finished.

Repeats, written down before they were trained: seeds 1 and 2 (solo3_s1, solo3_s2) with solo3's exact
settings. Each is tested once with best.pt and reported whatever it shows; no seed is dropped.
Change: seed 1 was stopped at iteration 1000 to free the laptop, before it was tested, and seed 2 had
not started. Both run again from the start with repeats.py; the rule above is unchanged.

Hills, written down before solo4 was trained: the simulator now has the real heights, and solo4 is solo3
trained further on hilly circuits in the race car (train.py --start ... --race). It gets the same test, once, with the
same pass mark (the race driver was then trained further with a margin to the edge, as solo5, because
solo4 ran off on training and DEV circuits; solo5 takes the test, solo4 never did); the line times stay those of a flat road. The unseen circuits have been looked at with
earlier drivers, so this is a check that nothing broke, not a fresh test.

  python test_solo.py --run solo
"""
import argparse

import torch

import tracks
from sim import Car, Sim, profile
from train import lap_times, load_policy


@torch.no_grad()
def reliability(net, names, car=Car(), per=200):
    sim = Sim(names, per * len(names), "cuda", car, seed=123)
    L = (sim.len * sim.ds)[sim.track]
    alive = torch.ones(sim.n, dtype=torch.bool, device=sim.dev)
    done = ~alive
    for _ in range(2500):
        _, off = sim.step(net.pi(sim.obs()))
        alive &= ~(off & ~done)
        done |= alive & (sim.dist >= L)
        if bool((done | ~alive).all()):
            break
    return {n: float(done[sim.track == i].float().mean()) for i, n in enumerate(names)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="solo")
    ap.add_argument("--file", default="best.pt", help="solo5: last.pt, the most reliable over three laps on training and DEV circuits")
    a = ap.parse_args()
    ck = torch.load(f"checkpoints/{a.run}/{a.file}", map_location="cuda", weights_only=False)
    net = load_policy(f"checkpoints/{a.run}/{a.file}")
    car, Sim.HILLS = Car(**ck["car"]), ck["args"].get("race", False)
    laps, rel = lap_times(net, tracks.ALL, car=car), reliability(net, tracks.ALL, car)
    out, gaps = [f"driver: {a.run}, iteration {ck['iter']}, seed {ck['args']['seed']}", "",
                 f"{'circuit':12s} {'':8s} {'line':>7s} {'driver':>7s} {'gap':>7s}  full laps"], {True: [], False: []}
    dev = tracks.DEV if "random" in ck["args"] else []
    for n in [t for t in tracks.TRAIN if t not in dev] + dev + tracks.HELD_OUT:
        ref, lap, h = profile(tracks.racing_line(n), car)[1], laps[n], n in tracks.HELD_OUT
        gap = lap / ref - 1 if lap else None
        if n not in dev:
            gaps[h].append(gap)
        out.append(f"{n:12s} {'unseen' if h else 'picked' if n in dev else 'trained':8s} {ref:7.2f} {lap or float('nan'):7.2f} "
                   f"{'  off' if gap is None else f'{gap:+7.1%}'}  {rel[n]:.0%}")
    mean = {h: sum(g for g in v if g is not None) / max(1, sum(g is not None for g in v)) for h, v in gaps.items()}
    clean = sum(g is not None for g in gaps[True])
    ok = clean == len(gaps[True]) and mean[True] - mean[False] <= 0.02
    out += ["", f"mean gap to the line: trained {mean[False]:+.1%}, unseen {mean[True]:+.1%}; "
            f"clean flying laps on unseen circuits {clean}/{len(gaps[True])}", "PASS" if ok else "FAIL"]
    print("\n".join(out))
    open(f"reports/test_{a.run}.txt", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
