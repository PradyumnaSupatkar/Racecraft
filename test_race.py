"""Checks of contact, fault, slipstream and dirty air. Run: python test_race.py"""
import math

import torch

import tracks
from race import CRASH, LENGTH, Air, Race
from sim import Sim

COAST = [0.0, 0.0]


def duel(a, b, air=Air(tow=0, wash=0), track="Monza", s=60.0):
    """One race of two cars on Monza's start straight. a, b: (metres along, offset left, speed, heading to the left in degrees)."""
    r = Race([track], 1, 2, "cpu", air=air, spread=0)
    on = torch.ones(2, dtype=torch.bool)
    T = lambda k: torch.tensor([float(a[k]), float(b[k])])  # noqa: E731
    r.reset(on, s=s + T(0), v=T(2), e=T(1))
    r.h = r.h + T(3) * math.pi / 180
    r.prg = T(0)
    r.order = (r.prg[None] > r.prg[:, None]).float()[None]
    return r


def run(r, n, act=(COAST, COAST)):
    pay, hit, off = torch.zeros(2), torch.zeros(2), torch.zeros(2, dtype=torch.bool)
    for _ in range(n):
        _, o = r.step(torch.tensor(act))
        pay, hit, off = pay + r.pay, torch.maximum(hit, r.hit), off | o
    return pay, hit, off


def both_ways(a, b, n, act=(COAST, COAST)):
    """The answer must not depend on which car is listed first."""
    p, h, _ = run(duel(a, b), n, act)
    q, g, _ = run(duel(b, a), n, act[::-1])
    assert torch.allclose(p, q.flip(0), atol=2e-2) and torch.allclose(h, g.flip(0), atol=2e-2), (p, q, h, g)
    return p, h


def test_a_pair_far_apart_drives_like_two_solo_cars():
    r = duel((0, 1, 60, 0), (900, -1, 50, 0), air=Air())
    s = Sim(["Monza"], 2, "cpu")
    s.reset(torch.ones(2, dtype=torch.bool), s=torch.tensor([60.0, 960.0]), v=torch.tensor([60.0, 50.0]), e=torch.tensor([1.0, -1.0]))
    for _ in range(30):
        a = torch.tensor([[0.1, 1.0], [-0.1, -0.3]])
        r.step(a)
        s.step(a)
    assert torch.allclose(r.p, s.p, atol=1e-2) and torch.allclose(r.v, s.v, atol=1e-3)


def test_hit_from_behind_is_the_followers_fault():
    pay, hit = both_ways((0, 0, 62, 0), (9, 0.3, 55, 0), 15)
    assert pay[0] > 1 and pay[1] == 0, pay
    assert 4 < hit[0] < CRASH, hit


def test_swerving_into_the_car_alongside_is_the_swervers_fault():
    pay, _ = both_ways((0, 2.0, 60, 0), (1, -1.0, 60, 2.5), 10)
    assert pay[1] > 0.5 and pay[0] == 0, pay


def test_moving_in_on_each_other_is_shared():
    pay, _ = both_ways((0, 1.6, 60, -2), (0, -1.6, 60, 2), 8)
    assert pay[0] > 0.2 and abs(pay[0] - pay[1]) < 0.02, pay


def test_side_by_side_without_moving_is_no_contact():
    pay, hit = both_ways((0, 1.2, 60, 0), (0, -1.2, 60, 0), 5)
    assert pay.sum() == 0 and hit.sum() == 0


def test_bump_keeps_momentum_and_separates():
    r = duel((0, 0, 60, 0), (5.0, 0, 52, 0))
    r.p[1] = r.p[0] + 5.0 * torch.stack([torch.cos(r.h[0]), torch.sin(r.h[0])])      # starts snap to map points
    r.h[1] = r.h[0]
    before = r.v.sum()
    r.touch(0.0)
    assert abs(float(r.v.sum() - before)) < 1e-2
    assert float(r.v[1] - r.v[0]) > 1.5 and abs(float((r.p[1] - r.p[0]).norm()) - LENGTH) < 1e-2, (r.v, r.p)


def test_cars_never_pass_through_each_other():
    r = duel((0, 0, 75, 0), (14, 0, 30, 0))
    crash = False
    for _ in range(12):
        r.step(torch.tensor([COAST, COAST]))
        crash |= bool(r.crash[0])
        assert float(r.prg[1] - r.prg[0]) > LENGTH - 0.6
    assert crash


def test_pushed_off_is_the_pushers_bill():
    r = duel((0, 2.0, 60, 0), (0.5, -0.6, 60, 6))      # b drives a off to the left
    seen = False
    for _ in range(25):
        _, off = r.step(torch.tensor([COAST, COAST]))
        if off[0]:
            seen = True
            assert bool(r.pushed[0]) and int(r.by[0]) == 1
            break
    assert seen
    r = duel((0, 2.0, 60, 8), (300, 0, 60, 0))         # leaving the track alone is nobody else's fault
    for _ in range(25):
        _, off = r.step(torch.tensor([COAST, COAST]))
        assert not bool(r.pushed.any())
        if off[0]:
            return
    raise AssertionError("never left the track")


def test_slipstream_and_dirty_air():
    full = ([0.0, 1.0], [0.0, 1.0])
    gain = {}
    for name, air in (("none", Air(0, 35, 0, 20)), ("tow", Air(wash=0))):
        r = duel((0, 0, 78, 0), (20, 0, 78, 0), air=air)
        run(r, 30, full)
        gain[name] = float(r.prg[1] - r.prg[0])
    assert gain["none"] > 19.5 and 1 < gain["none"] - gain["tow"] < 6, gain
    r = duel((0, 0, 60, 0), (10, 0, 60, 0), air=Air())
    r.wake()
    assert r.tow[0] > 0.15 and r.wash[0] > 0.15 and r.tow[1] == 0 and r.wash[1] == 0
    near = float(r.wash[0])
    r = duel((0, 3, 60, 0), (10, -3, 60, 0), air=Air())
    r.wake()
    assert r.wash[0] < 0.1 * near                       # out of line: clean air


def test_pass_is_counted_once():
    r = duel((0, 1.6, 66, 0), (12, -1.6, 55, 0))
    n = torch.zeros(2, 2)
    for _ in range(30):
        r.step(torch.tensor([COAST, COAST]))
        n += r.passed[0].float()
    assert n.tolist() == [[0, 1], [0, 0]], n


def test_starts_are_clean_and_on_track():
    r = Race(tracks.TRAIN + ["random:1", "random:2"], 3000, 4, "cpu", seed=3)
    i = r.at(r.s)
    assert bool(((r.e < r.wl[i]) & (r.e > -r.wr[i])).all())
    r.touch(0.0)
    share = float((r.hit > 0).float().mean())
    assert share < 0.005, share
    o = r.obs()
    assert o.shape == (12000, Race.OBS) and bool(torch.isfinite(o).all()) and float(o.abs().max()) < 60, float(o.abs().max())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok ", k)
