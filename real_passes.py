"""Real overtakes in races of 2023 to 2025 on our circuits, from public timing data (OpenF1).

  python real_passes.py              finds the passes and where on our map each one happened: reports/real_passes.json

What counts as an overtake (the owner's definition, fixed before looking at any results):
car A was behind car B at one timing point and ahead of it at the next, with both cars still running.
Not counted: a pass where either car is in or near the pit lane (from its pit entry until the end of its
out lap), passes while the safety car or the virtual safety car is out, passes on a lapped car and
places gained because a car retired. Passes on the first lap are kept apart. Passes where either car is on
intermediate or wet tyres are marked "wet": our simulator knows only dry roads.

Every pass found in the timing feed after the first lap is then checked on track: from the positions of both
cars (OpenF1 location, about 4 a second) laid over our circuit map, A must really come from behind B to ahead
of it within 25 s before the change in the feed. Where they drew level is the place of the pass (m along our
map from its start line). A pass that does not show on track is left out ("not seen on track").

Lap data derived from OpenF1 (openf1.org), CC BY-NC-SA 4.0."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

import openf1
import tracks
from real_tracks import NAME, align

YEARS = (2023, 2024, 2025)
PAIR = pd.Timedelta(seconds=4)       # A's gain and B's loss must show within this of each other


def races(name):
    want = NAME.get(name, name)
    out = []
    for y in YEARS:
        for s in openf1.get_json("sessions", year=y, session_name="Race"):
            if s["circuit_short_name"] == want and not s.get("is_cancelled"):
                out.append(s)
    return out


def neutral(rc):
    """Times when the safety car, the virtual safety car or a red flag was out: list of (start, end)."""
    if rc.empty:
        return []
    rc = rc.sort_values("date")
    spans, start = [], None
    for r in rc.itertuples():
        m = str(r.message).upper()
        flag = str(getattr(r, "flag", "")).upper()
        if start is None and ("SAFETY CAR DEPLOYED" in m or "VIRTUAL SAFETY CAR DEPLOYED" in m or flag == "RED"):
            start = r.date
        elif start is not None and ("SAFETY CAR IN THIS LAP" in m or "VIRTUAL SAFETY CAR ENDING" in m or flag == "GREEN"):
            # the field may still be bunched and not racing until the restart line: keep 20 s more
            spans.append((start, r.date + pd.Timedelta(seconds=20)))
            start = None
    if start is not None:
        spans.append((start, rc.date.max() + pd.Timedelta(hours=1)))
    return spans


def frame(endpoint, s, **kw):
    d = pd.DataFrame(openf1.get_json(endpoint, session_key=s["session_key"], **kw))
    for c in ("date", "date_start"):
        if c in d:
            d[c] = pd.to_datetime(d[c], utc=True, format="ISO8601")
    return d


def passes(s):
    """Overtakes in one race, with the reasons the others were left out."""
    pos, laps, pit, rc = frame("position", s), frame("laps", s), frame("pit", s), frame("race_control", s)
    if pos.empty or laps.empty:
        return [], {"no data": 1}
    pos = pos.sort_values("date")
    start = laps.date_start.min()
    grid = pos[pos.date < start].groupby("driver_number").position.last()
    pos = pos[pos.date >= start]                          # the grid order is set before the start
    span = neutral(rc)
    # lap of each car at any time; pit spans: from the end of the in-lap's last sector to the end of the out lap
    lapt = {d: g.sort_values("lap_number") for d, g in laps.groupby("driver_number")}
    lapt = {d: g[g.date_start.notna()] for d, g in lapt.items()}
    def lap_at(d, t):
        g = lapt.get(d)
        if g is None or g.empty:
            return np.nan
        k = np.searchsorted(g.date_start.values, np.datetime64(t.tz_convert(None)))
        return float(g.lap_number.iloc[k - 1]) if k else 0.0
    def laps_done(d, t):
        """Laps covered, with the fraction of the current one: two cars side by side at the line are about level."""
        g = lapt.get(d)
        if g is None or g.empty:
            return np.nan
        k = np.searchsorted(g.date_start.values, np.datetime64(t.tz_convert(None)))
        if not k:
            return 0.0
        r = g.iloc[k - 1]
        dur = r.lap_duration if pd.notna(r.lap_duration) else 100.0
        return float(r.lap_number) - 1 + min(max((t - r.date_start).total_seconds() / dur, 0.0), 1.0)
    tyres = frame("stints", s)
    def wet(d, lap):
        g = tyres[(tyres.driver_number == d) & (tyres.lap_start <= lap) & (tyres.lap_end >= lap)] if not tyres.empty else tyres
        return bool(len(g)) and str(g.compound.iloc[0]).upper() in ("INTERMEDIATE", "WET")
    pits = []
    for r in pit.itertuples():
        g = lapt.get(r.driver_number)
        if g is None:
            continue
        out = g[g.lap_number == r.lap_number + 1]
        end = out.date_start.iloc[0] + pd.Timedelta(seconds=float(out.lap_duration.iloc[0]) if out.lap_duration.notna().all() else 120) if len(out) else r.date + pd.Timedelta(seconds=120)
        pits.append((r.driver_number, r.date - pd.Timedelta(seconds=25), end))
    # the pit list is empty for some races: out-laps tell the same
    for d, g in lapt.items():
        st = g.set_index("lap_number").date_start
        for n in g[g.is_pit_out_lap == True].lap_number:  # noqa: E712
            if n <= 1 or n not in st or pd.isna(st[n]):
                continue
            a = st[n] - pd.Timedelta(seconds=30)
            e = st[n + 1] if (n + 1) in st and pd.notna(st[n + 1]) else st[n] + pd.Timedelta(seconds=150)
            pits.append((d, a, e))
    last = {d: g.date.max() for d, g in pos.groupby("driver_number")}
    finish = laps.groupby("driver_number").lap_number.max()
    most = finish.max()
    # order changes: each record says a car now holds a place
    now, found, why = {}, [], {}
    holder = {}
    for r in pos.itertuples():
        d, p, t = int(r.driver_number), int(r.position), r.date
        old = now.get(d)
        now[d] = p
        if old is None or p >= old or lap_at(d, t) <= 1:
            continue
        # d gained: every car that held one of the places from p to old-1 and dropped one place within PAIR was passed
        for q in range(p, old):
            for b, qq in list(now.items()):
                if b == d or qq != q:
                    continue
                lost = pos[(pos.driver_number == b) & (pos.date >= t - PAIR) & (pos.date <= t + PAIR) & (pos.position == q + 1)]
                if lost.empty:
                    continue
                rec = {"race": s["session_key"], "year": s["year"], "date": str(t), "by": d, "of": b, "lap": lap_at(d, t)}
                rec["wet"] = wet(d, rec["lap"]) or wet(b, rec["lap"])
                reason = None
                if any(a <= t <= e for a, e in span):
                    reason = "safety car or red flag"
                elif any(x in (d, b) and a <= t <= e for x, a, e in pits):
                    reason = "pit lane"
                elif abs(laps_done(d, t) - laps_done(b, t)) > 0.5:
                    reason = "lapped car"
                elif finish.get(b, most) < most - 1 and last.get(b, t) - t < pd.Timedelta(seconds=150):
                    reason = "retiring car"
                if reason:
                    why[reason] = why.get(reason, 0) + 1
                else:
                    found.append(rec)
                now[b] = q + 1
                break
    # a pass undone within 2 s is a glitch of the timing feed, not two overtakes
    t = [pd.Timestamp(x["date"]) for x in found]
    bad = set()
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            if t[j] - t[i] > pd.Timedelta(seconds=2):
                break
            if (found[i]["by"], found[i]["of"]) == (found[j]["of"], found[j]["by"]):
                bad |= {i, j}
    if bad:
        why["undone within 2 s (timing glitch)"] = len(bad)
    found = [x for k, x in enumerate(found) if k not in bad]
    # the first lap: the feed shuffles places at every timing loop while the field is bunched, so the first lap's
    # passes are the pairs whose order changed between the grid and the line at the end of the lap
    two = {d: g[g.lap_number == 2] for d, g in lapt.items()}
    cross = {d: x.date_start.iloc[0] for d, x in two.items() if len(x) and pd.notna(x.date_start.iloc[0]) and not bool(x.is_pit_out_lap.iloc[0])}
    first = []
    for a in cross:
        for b in cross:
            if a != b and a in grid and b in grid and grid[a] > grid[b] and cross[a] < cross[b]:
                first.append({"race": s["session_key"], "year": s["year"], "date": str(cross[a]), "by": int(a), "of": int(b), "lap": 1.0, "grid": [int(grid[a]), int(grid[b])], "wet": wet(a, 1) or wet(b, 1)})
    why["first lap: cars that did not finish it, or pitted"] = len(grid) - len(cross)
    found = first + found
    return found, why


def lay(s, t):
    """Fit our map to this race: the winner's locations over a lap in the middle of the race."""
    laps = frame("laps", s)
    win = laps.groupby("driver_number").lap_number.max().idxmax()
    g = laps[(laps.driver_number == win) & laps.lap_duration.notna() & (laps.is_pit_out_lap != True)].sort_values("lap_number")  # noqa: E712
    r = g.iloc[len(g) // 2]
    loc = openf1.stream("location", s["session_key"], int(win), r.date_start, r.date_start + pd.Timedelta(seconds=float(r.lap_duration)))
    p = loc[["x", "y"]].to_numpy(float) / 10
    return align(p, t)


def where(s, x, f, tree, t):
    """Where on our map car x['by'] drew level with car x['of'] before the feed said so; None if it never did."""
    T = pd.Timestamp(x["date"])
    n, L = len(t["xy"]), len(t["xy"]) * t["ds"]
    got = []
    for d in (x["by"], x["of"]):
        loc = openf1.stream("location", s["session_key"], int(d), T - pd.Timedelta(seconds=25), T + pd.Timedelta(seconds=3))
        if len(loc) < 20:
            return None, "no positions"
        _, j = tree.query(f(loc[["x", "y"]].to_numpy(float) / 10))
        u = np.unwrap(j * 2 * np.pi / n) * n / 2 / np.pi * t["ds"]
        got.append(((loc.date - T).dt.total_seconds().to_numpy(), u))
    (ta, ua), (tb, ub) = got
    ub = ub + np.round((np.interp(ta[0], tb, ub) - ua[0]) / L) * -L          # the same lap count for both
    gap = ua - np.interp(ta, tb, ub)                                          # m that A is ahead of B
    if not ((gap < -1).any() and gap[-1] > 1):
        return None, "not seen on track"
    k = np.flatnonzero((gap[:-1] <= 0) & (gap[1:] > 0))
    if not len(k):
        return None, "not seen on track"
    k = k[-1]
    return round(float(ua[k] % L), 1), None


def main(names):
    out = {}
    for n in names:
        t = tracks.load(n)
        for s in races(n):
            got, why = passes(s)
            try:
                f, tree = lay(s, t)
            except Exception as e:                                           # noqa: BLE001
                print(n, s["year"], "map fit failed:", e)
                continue
            kept = []
            for x in got:
                if x["lap"] <= 1:
                    kept.append(x)
                    continue
                x["s"], bad = where(s, x, f, tree, t)
                if bad:
                    why[bad] = why.get(bad, 0) + 1
                else:
                    kept.append(x)
            got = kept
            first = sum(1 for x in got if x["lap"] <= 1)
            print(n, s["year"], s["session_key"], "passes", len(got), "of them lap 1:", first, "left out:", why, flush=True)
            out[f"{n} {s['year']}"] = {"circuit": n, "session": s["session_key"], "year": s["year"], "passes": got, "left_out": why}
    os.makedirs("reports", exist_ok=True)
    with open("reports/real_passes.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:] or tracks.TRAIN)
