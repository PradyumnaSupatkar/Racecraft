# Racecraft

AI drivers that teach themselves to race, on maps of real circuits. Work in progress.

**The question:** if AI drivers learn racing only by racing each other, do they overtake at the same
corners as real F1 drivers? And what happens to overtaking without slipstream or dirty air?

**Simplifications:** flat circuits, a point-mass car with a grip limit, no tyre wear or fuel burn,
and some circuit maps that predate layout changes.

Circuit maps in `tracks/` come from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0, licence included). Unofficial project, not affiliated with Formula 1, the FIA or any team.

**Physics check** (`physics_check.py`): two numbers (tyre grip and downforce) are fitted to pole times
on six circuits. On six other circuits the simulated lap is within 2.9% of the real pole on average
(worst: Montreal, +5.5%).
