# Slipstream and dirty air switched off: method (written before the runs)

Committed before any of the runs below. Each runs once, and the results are reported whatever they show.

**Question.** What do slipstream and dirty air do to overtaking: how much of it there is, how much contact comes with
it, and whether the passes still happen where real drivers pass?

**Variants.** Only the air physics changes; DRS stays as measured in all four.

| Variant | Slipstream (`tow`) | Dirty air (`wash`) |
|---|---|---|
| full | measured (0.083) | measured (0.30) |
| no slipstream | 0 | measured |
| no dirty air | measured | 0 |
| neither | 0 | 0 |

"full" is the stage 4 comparison run (`runs/compare_sim.json`); it is not run again. The other three use the same
setup: the same driver and planner, 6 cars, the 13 circuits of stage 4, 20 races per circuit of 120 s, seed 4242
(so the same starting places as "full"), the no-weaving rule on, and passes before 10 s not counted.

The drivers were trained with both effects on, and they are not retrained. They feel the air through their
sensors (which then read zero), so this measures trained drivers in changed physics, not drivers raised without
slipstream.

**Measures**, per variant:
1. Overtakes per race (after 10 s).
2. At-fault touches per race, and cars in a heavy crash per race.
3. Share of passes counted to the "long straight" bucket (no corner within 400 m ahead).
4. Distance from real overtaking places: the stage 4 measure (mean TVD of corner shares) on the same main circuits.

**Uncertainty.** A paired bootstrap, 2000 resamples. The races are paired across variants because they start
the same way, so each resample draws the same race numbers for all four, and real races for measure 4. 95%
intervals are given for each variant minus "full". A difference whose interval leaves out zero is called a
difference; otherwise, "no clear difference".

**Expectations, written down beforehand.**
- No slipstream: fewer overtakes, fewer of them on long straights.
- No dirty air: more overtakes, as the follower keeps its grip through corners and can stay close.
- Neither: in between.
- Place match: no firm expectation. Switching slipstream off may move passes away from the ends of long
  straights, which would make the match worse.
