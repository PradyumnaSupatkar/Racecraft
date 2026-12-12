"""Checks of the simulator. Run: python test_sim.py"""
import numpy as np
import torch

import tracks
from sim import LOOK, Car, Sim


def test_road_ahead_hides_nothing():
    s, t = Sim(["YasMarina"], 4, "cpu"), tracks.load("YasMarina")
    n, e = len(t["k"]), np.r_[LOOK, 480] / t["ds"]
    for i in np.random.default_rng(0).integers(0, n, 200):
        for j in range(len(LOOK)):
            a, b = int(np.floor(e[j])), int(np.ceil(e[j + 1]))
            seg = t["k"][(i + np.arange(a, b)) % n]
            assert abs(float(s.kmean[i, j]) - seg.mean()) < 1e-5, (i, j)
            assert abs(float(s.kpeak[i, j]) - np.abs(seg).max()) < 1e-5, (i, j)


def test_straight_line_physics():
    s = Sim(["Monza"], 1, "cpu", Car())
    z = torch.zeros(1)
    s.reset(torch.ones(1, dtype=torch.bool), s=z + 100, v=z + 60, e=z)
    v0, d0 = float(s.v), float(s.s)
    s.step(torch.tensor([[0.0, -1.0]]))
    c = Car()
    want = -(c.grip(v0) + c.drag(v0)) * s.DT
    assert abs((float(s.v) - v0) / want - 1) < 0.08
    assert abs(float(s.s) - d0 - 0.5 * (v0 + float(s.v)) * s.DT) < 0.1


def test_position_matches_track():
    s = Sim(["Suzuka", "Spa"], 64, "cpu", seed=1)
    for _ in range(30):
        _, off = s.step(torch.zeros(64, 2))
        i = s.at(s.s)
        on = s.xy[i] + s.e[:, None] * torch.stack([-torch.sin(s.psi[i]), torch.cos(s.psi[i])], 1)
        assert float((on - s.p).norm(dim=1).max()) < 3.0
        s.reset(off)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            print("ok ", k)
