"""Set the car's grip and downforce from real pole times, then check it on circuits not used.

Pole = fastest 2023-2025 qualifying lap (seconds, public results). Only circuits whose layout
matches the map are used. The car follows the minimum-curvature line at the physics limit."""
import itertools
import json
from dataclasses import replace

import numpy as np

import tracks
from sim import Car, profile

POLE = {"Austin": 92.330, "Budapest": 74.890, "MexicoCity": 75.586, "Montreal": 70.899, "Monza": 78.792,
        "Sakhir": 89.165, "SaoPaulo": 69.511, "Shanghai": 90.641, "Silverstone": 84.892, "Spa": 100.562,
        "Spielberg": 63.971, "Suzuka": 86.983}
FIT = ["Austin", "Budapest", "Monza", "Sakhir", "Spa", "Spielberg"]

if __name__ == "__main__":
    best = None
    for mu, cla in itertools.product(np.arange(1.3, 2.3, 0.1), np.arange(2.5, 7.1, 0.5)):
        c = replace(Car(), mu=round(float(mu), 2), cla=float(cla))
        err = np.mean([abs(profile(tracks.racing_line(t), c)[1] / POLE[t] - 1) for t in FIT])
        if best is None or err < best[0]:
            best = (err, c)
    c = best[1]
    out = [f"fitted on {len(FIT)} circuits: mu {c.mu}, cla {c.cla}; mean error {best[0]:.1%}", ""]
    for t in POLE:
        s = profile(tracks.racing_line(t), c)[1]
        v = profile(tracks.racing_line(t), c)[0]
        out.append(f"{t:12s} {'fit  ' if t in FIT else 'check'} sim {s:6.2f}  real pole {POLE[t]:6.2f}  {s / POLE[t] - 1:+.1%}"
                   f"  top {v.max() * 3.6:.0f} km/h  slowest {v.min() * 3.6:.0f}")
    chk = [abs(profile(tracks.racing_line(t), c)[1] / POLE[t] - 1) for t in POLE if t not in FIT]
    out.append(f"\nmean error on the {len(chk)} circuits not used for fitting: {np.mean(chk):.1%}")
    print("\n".join(out))
    open("reports/physics_check.txt", "w").write("\n".join(out) + "\n")
    print(json.dumps({"mu": c.mu, "cla": c.cla}))
