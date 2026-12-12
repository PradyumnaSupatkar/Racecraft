# Racecraft

AI drivers that teach themselves to race, on maps of real circuits. Work in progress; see
[PLAN.md](PLAN.md) for the question, the stages and the known simplifications.

Circuit maps in `tracks/` come from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0, licence included). Unofficial project, not affiliated with Formula 1, the FIA or any team.

**Physics check** (`physics_check.py`): two numbers (tyre grip and downforce) are fitted to pole times
on six circuits. On six other circuits the simulated lap is within 2.9% of the real pole on average
(worst: Montreal, +5.5%).
