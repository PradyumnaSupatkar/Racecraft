"""Where the simulated drivers overtake, against where real drivers do. The method is fixed in reports/compare_method.md.

  python compare.py corners      the corners of each circuit (from our maps only)
  python compare.py sim          the simulated races: runs/compare_sim.json (about 35 minutes on the GPU)
  python compare.py              the comparison: reports/compare.json
  python compare.py export       files for the viewer's Overtakes mode: viewer/data/compare/
  python compare.py sim no_tow   the same races with slipstream off (also no_wash, neither); method in reports/air_method.md
  python compare.py air          slipstream and dirty air on and off: reports/air.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

import tracks

MAIN = ["Austin", "Budapest", "MexicoCity", "Montreal", "Monza", "Sakhir", "Shanghai", "Spa", "Spielberg", "Zandvoort"]
CHANGED = ["Melbourne", "YasMarina", "Catalunya"]
RADIUS, JOIN, REACH, FEWEST = 150.0, 100.0, 400.0, 15
SIM = "runs/compare_sim.json"


def corners(name):
    """Places (m) of the corners of a circuit, their start and end, and the straight before each."""
    t = tracks.load(name)
    k, ds = np.abs(np.asarray(t["k"])), float(t["ds"])
    n = len(k)
    tight = k > 1 / RADIUS
    runs, i = [], 0
    start = int(np.argmin(tight)) if tight.any() else 0          # begin on a straight so that no run is cut at the line
    idx = (np.arange(n) + start) % n
    while i < n:
        if tight[idx[i]]:
            j = i
            while j < n and tight[idx[j]]:
                j += 1
            runs.append([i, j - 1])
            i = j
        else:
            i += 1
    joined = []
    for a, b in runs:
        if joined and (a - joined[-1][1]) * ds < JOIN:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    out = []
    for a, b in joined:
        seg = idx[a:b + 1]
        apex = int(seg[np.argmax(k[seg])])
        out.append({"apex": apex * ds, "start": int(idx[a]) * ds, "end": int(idx[b]) * ds})
    out.sort(key=lambda c: c["apex"])
    L = n * ds
    for m, c in enumerate(out):
        prev = out[m - 1]
        c["straight"] = (c["start"] - prev["end"]) % L
    return out, L


def share(places, cs, L):
    """Share of passes at each corner (the next corner after the place), and the last bucket for passes on a straight."""
    apex = np.array([c["apex"] for c in cs])
    h = np.zeros(len(cs) + 1)
    for s in places:
        d = (apex - s) % L
        j = int(np.argmin(d))
        h[j if d[j] <= REACH else len(cs)] += 1
    return h / max(h.sum(), 1)


def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def rules(cs):
    even = np.r_[np.ones(len(cs)) / len(cs), 0.0]
    st = np.array([c["straight"] for c in cs])
    return even, np.r_[st / st.sum(), 0.0]


VARIANTS = {"full": {}, "no_tow": {"tow": 0.0}, "no_wash": {"wash": 0.0}, "neither": {"tow": 0.0, "wash": 0.0}}
sim_file = lambda v: SIM if v == "full" else f"runs/compare_sim_{v}.json"  # noqa: E731


def run_sim(v="full"):
    from dataclasses import replace

    from planner import field, load_solo
    from race import MEASURED
    names = MAIN + CHANGED
    net = load_solo()
    out, ev = field(net, 6, names=names, races=20 * len(names), laps=0, seconds=120, seed=4242, air=replace(MEASURED, **VARIANTS[v]),
                    weave_rule=True, say=200, save="runs/compare_sim.pt" if v == "full" else f"runs/compare_sim_{v}.pt")
    with open(sim_file(v), "w") as f:
        json.dump({"totals": out, "events": ev}, f)


def main():
    real = json.load(open("reports/real_passes.json"))
    sim = json.load(open(SIM))
    rng = np.random.default_rng(0)
    res, per = {}, {}
    for name in MAIN + CHANGED:
        cs, L = corners(name)
        races = [[p["s"] for p in v["passes"] if p["lap"] > 1 and not p.get("wet") and p.get("s") is not None]
                 for v in real.values() if v["circuit"] == name]
        rp = [s for r in races for s in r]
        sp = [e["s"] for e in sim["events"] if e["track"] == name and e["t"] >= 10]
        R, S = share(rp, cs, L), share(sp, cs, L)
        even, straight = rules(cs)
        top = int(np.argmax(R))
        per[name] = {"corners": len(cs), "real_passes": len(rp), "real_races": len(races), "sim_passes": len(sp),
                     "dist_sim": round(tvd(S, R), 3), "dist_even": round(tvd(even, R), 3), "dist_straights": round(tvd(straight, R), 3),
                     "real_top_in_sim_top2": bool(top in np.argsort(-S)[:2]), "real_share": R.round(3).tolist(), "sim_share": S.round(3).tolist(),
                     "apex_m": [round(c["apex"]) for c in cs], "main": name in MAIN and len(rp) >= FEWEST}
        res[name] = (races, cs, L, S, even, straight)
    main_set = [n for n in MAIN if per[n]["main"]]

    def score(sample):
        a, b, c = [], [], []
        for n in main_set:
            races, cs, L, S, even, straight = res[n]
            R = share([s for r in sample[n] for s in r], cs, L)
            a.append(tvd(S, R)); b.append(tvd(even, R)); c.append(tvd(straight, R))
        return np.mean(a), np.mean(b), np.mean(c)

    base = score({n: res[n][0] for n in main_set})
    diffs = []
    for _ in range(2000):
        sample = {n: [res[n][0][i] for i in rng.integers(0, len(res[n][0]), len(res[n][0]))] for n in main_set}
        a, b, c = score(sample)
        diffs.append(a - min(b, c))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    from scipy.stats import spearmanr
    minutes = 20 * (120 - 10) / 60
    rate_sim = [per[n]["sim_passes"] / minutes for n in MAIN]
    rate_real = [per[n]["real_passes"] / max(per[n]["real_races"], 1) for n in MAIN]
    rho = spearmanr(rate_sim, rate_real)
    lap1 = {}
    for v in real.values():
        x = lap1.setdefault(v["circuit"], [])
        x.append(sum(1 for p in v["passes"] if p["lap"] <= 1 and not p.get("wet")))
    out = {"main_circuits": main_set,
           "mean_distance": {"simulator": round(base[0], 3), "even": round(base[1], 3), "straights": round(base[2], 3)},
           "simulator_minus_better_rule": round(base[0] - min(base[1], base[2]), 3), "interval_95": [round(lo, 3), round(hi, 3)],
           "simulator_better": bool(hi < 0),
           "real_top_corner_in_sim_top2": sum(per[n]["real_top_in_sim_top2"] for n in main_set),
           "spearman_rate_across_main_circuits": [round(float(rho.statistic), 3), round(float(rho.pvalue), 3)],
           "first_lap_real_passes_per_race": {k: round(float(np.mean(v)), 1) for k, v in lap1.items()},
           "per_circuit": per, "sim_totals": sim["totals"]}
    with open("reports/compare.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "per_circuit"}, indent=1))
    for n in MAIN + CHANGED:
        p = per[n]
        print(f"{n:11s} corners {p['corners']:2d} real {p['real_passes']:3d} sim {p['sim_passes']:4d}  dist sim {p['dist_sim']:.2f} "
              f"even {p['dist_even']:.2f} straights {p['dist_straights']:.2f}  top in sim top 2: {p['real_top_in_sim_top2']}")


def export():
    """For each circuit: its corners with the real and simulated shares, and the place of every pass."""
    real, sim, rep = json.load(open("reports/real_passes.json")), json.load(open(SIM)), json.load(open("reports/compare.json"))
    out = "viewer/data/compare"
    os.makedirs(out, exist_ok=True)
    index = []
    for n in MAIN + CHANGED:
        cs, L = corners(n)
        p = rep["per_circuit"][n]
        rp = [x["s"] for v in real.values() if v["circuit"] == n for x in v["passes"] if x["lap"] > 1 and not x.get("wet") and x.get("s") is not None]
        sp = [e["s"] for e in sim["events"] if e["track"] == n and e["t"] >= 10]
        doc = {"name": n, "main": p["main"], "changed": n in CHANGED, "races": p["real_races"], "L": L,
               "dist": {"sim": p["dist_sim"], "even": p["dist_even"], "straights": p["dist_straights"]},
               "corners": [{"apex": c["apex"], "real": p["real_share"][i], "sim": p["sim_share"][i]} for i, c in enumerate(cs)],
               "straight": {"real": p["real_share"][-1], "sim": p["sim_share"][-1]},
               "real": [round(x, 1) for x in rp], "sim": [round(x, 1) for x in sp]}
        with open(f"{out}/{n}.json", "w") as f:
            json.dump(doc, f, separators=(",", ":"))
        index.append({"name": n, "main": p["main"]})
    with open(f"{out}/index.json", "w") as f:
        json.dump({"circuits": index, "mean": rep["mean_distance"], "interval": rep["interval_95"], "top2": rep["real_top_corner_in_sim_top2"]}, f)


def air():
    """Slipstream and dirty air on and off (reports/air_method.md): paired bootstrap over races."""
    real = json.load(open("reports/real_passes.json"))
    names, R = MAIN + CHANGED, 20
    sims = {v: json.load(open(sim_file(v))) for v in VARIANTS}
    main_set = json.load(open("reports/compare.json"))["main_circuits"]
    geo = {n: corners(n) for n in names}
    reals = {n: [[p["s"] for p in v["passes"] if p["lap"] > 1 and not p.get("wet") and p.get("s") is not None]
                 for v in real.values() if v["circuit"] == n] for n in main_set}
    # per variant and race: the places of its passes; races are numbered the same way in every variant
    E = R * len(names)
    track = {}
    for v, d in sims.items():
        for e in d["events"]:
            track[e["race"]] = e["track"]
    races = {v: [[] for _ in range(E)] for v in VARIANTS}
    for v, d in sims.items():
        for e in d["events"]:
            if e["t"] >= 10:
                races[v][e["race"]].append(e["s"])
    of = {n: [r for r in range(E) if r % len(names) == names.index(n)] for n in names}      # race r runs circuit r mod 13 (as in field)
    assert all(track[r] == n for n in names for r in of[n] if r in track), "race numbering"

    def measures(v, pick, rpick):
        passes = sum(len(races[v][r]) for n in names for r in pick[n]) / E
        straight = [s for n in names for r in pick[n] for s in races[v][r]]
        on_straight = []
        for n in names:
            cs, L = geo[n]
            sp = [s for r in pick[n] for s in races[v][r]]
            if sp:
                on_straight.append(share(sp, cs, L)[-1] * len(sp))
        dist = np.mean([tvd(share([s for r in pick[n] for s in races[v][r]], *geo[n]), share([s for x in rpick[n] for s in x], *geo[n]))
                        for n in main_set])
        return passes, sum(on_straight) / max(len(straight), 1), dist

    full_pick = {n: of[n] for n in names}
    base = {v: measures(v, full_pick, reals) for v in VARIANTS}
    rng = np.random.default_rng(0)
    diffs = {v: [] for v in VARIANTS if v != "full"}
    for _ in range(2000):
        pick = {n: [of[n][i] for i in rng.integers(0, R, R)] for n in names}
        rpick = {n: [reals[n][i] for i in rng.integers(0, len(reals[n]), len(reals[n]))] for n in main_set}
        m = {v: measures(v, pick, rpick) for v in VARIANTS}
        for v in diffs:
            diffs[v].append(np.subtract(m[v], m["full"]))
    out = {}
    for v in VARIANTS:
        t = sims[v]["totals"]
        out[v] = {"air": VARIANTS[v], "passes_per_race": round(base[v][0], 2), "share_on_long_straights": round(base[v][1], 3),
                  "distance_from_real": round(base[v][2], 3), "touches_per_race": t["touches"], "crashed_per_race": t["crashed"],
                  "drs_passes_per_race": t["drs_passes"], "cars_finishing": t["cars_finishing"]}
        if v in diffs:
            lo, hi = np.percentile(np.array(diffs[v]), [2.5, 97.5], axis=0)
            out[v]["minus_full_95"] = {k: [round(a, 4), round(b, 4)] for k, a, b in zip(("passes_per_race", "share_on_long_straights", "distance_from_real"), lo, hi)}
    with open("reports/air.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["corners"]:
        for n in MAIN + CHANGED:
            cs, L = corners(n)
            print(f"{n:11s} {len(cs):2d} corners, lap {L:.0f} m: " + " ".join(f"{c['apex']:.0f}({c['straight']:.0f})" for c in cs))
    elif sys.argv[1:] == ["export"]:
        export()
    elif sys.argv[1:2] == ["sim"]:
        run_sim(*sys.argv[2:3])
    elif sys.argv[1:] == ["air"]:
        air()
    else:
        main()
