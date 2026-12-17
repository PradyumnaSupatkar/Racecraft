<div align="center">

# Racecraft

**An AI that taught itself to drive, and a planner that makes it race, on maps of real circuits,
compared with where real F1 drivers overtake.**

[![Open the live viewer](https://img.shields.io/badge/Live_viewer-open_in_your_browser-e0701a?style=for-the-badge)](https://pradyumnasupatkar.github.io/Racecraft/)

![PyTorch](https://img.shields.io/badge/PyTorch-simulator_%2B_PPO-ee4c2c?style=flat-square&logo=pytorch&logoColor=white) ![three.js](https://img.shields.io/badge/three.js-3D_viewer-222222?style=flat-square&logo=threedotjs&logoColor=white) ![Tests written down first](https://img.shields.io/badge/tests-written_down_before_running-2f6fd0?style=flat-square) ![Data licence](https://img.shields.io/badge/data-CC_BY--NC--SA_4.0-777777?style=flat-square)

<img src="docs/img/chase.jpg" alt="Chase view of a six-car AI race at Sakhir, turn 1 on the first lap" width="100%">

[In Short](#in-short) · [Learning to Drive](#stage-1-learning-to-drive) · [Racing](#stage-2-racing) · [Hills and DRS](#stage-3-hills-drs-and-races-from-the-grid) · [Real Overtakes](#stage-4-do-they-overtake-where-real-drivers-do) · [Slipstream and Dirty Air](#stage-5-slipstream-and-dirty-air-switched-off) · [Run It](#run-it)

</div>

**See it:** [pradyumnasupatkar.github.io/Racecraft](https://pradyumnasupatkar.github.io/Racecraft/), a 3D viewer
that runs in the browser: the driver learning, duels, six-car races from the grid, and real against simulated
overtaking places on every circuit.

## In Short

- **It learned to drive by itself.** One driver (PPO, about 118 million practice steps, about 20 minutes on a laptop
  RTX 3050) laps 13 real circuits and was never shown a racing line. On three circuits it never saw in training it
  drove 3 clean laps out of 3, 1.6% faster than a computed reference line in the same physics. (A first version
had memorised its circuits and failed there, so this is a second look at the same three, not a fresh test.)
- **Racing is planned, not learned.** Every 0.2 s each car plays out 14 options (stay left, brake early, ...) for
  3 seconds in the simulator and takes the best. Against the same driver racing blind to its rivals, that cut
  at-fault touches from 3.0 per race to 0.002.
- **It overtakes where real drivers do, better than rules of thumb.** 38 real races (2023 to 2025, public
  timing data) give the places of real overtakes, with pit stops, safety cars and lapped cars removed. The test was
  written down and committed before it was run, and run once. Simulated and real shares of overtakes per corner
  differ by 0.35 (0 = the same, 1 = no overlap), against 0.49 for the better rule of thumb (95% interval for
  the difference: 0.11 to 0.19).
- **What it does not get right:** how many overtakes each circuit has (rank correlation with real rates 0.16).
- **Dirty air, more than slipstream, limits overtaking here.** With slipstream switched off, overtakes fell by 39%;
  with dirty air switched off they doubled, and with both off they rose by 41%. Where the passes happen hardly
  changed. (A second test, also written down before it was run.)

<table>
<tr>
<td width="33%"><img src="docs/img/grid.jpg" alt="The viewer: six cars on the grid at Sakhir"></td>
<td width="33%"><img src="docs/img/pack.jpg" alt="Six cars into turn 1 at Sakhir on lap 3"></td>
<td width="33%"><img src="docs/img/bahrain_wide.jpg" alt="Overtakes mode at Bahrain: real against AI overtaking shares at each corner"></td>
</tr>
<tr>
<td align="center"><sub>Six cars from a standing start</sub></td>
<td align="center"><sub>Lap 3, turn 1 at Sakhir</sub></td>
<td align="center"><sub>Where they overtake: real (orange) against AI (blue)</sub></td>
</tr>
</table>

## How It Is Built

**Built with:** a physics simulator written in PyTorch that runs thousands of cars at once on the GPU (hills, grip,
slipstream, dirty air and DRS fitted to real 2024 speeds), PPO for driving, a planner for racing, and three.js
for the viewer.

**The question:** if AI drivers are told only the rules of racing, and never shown a real race, do they
overtake at the same corners as real F1 drivers? And what happens to overtaking without slipstream or dirty air?

**Simplifications:** a point-mass car with a grip limit, no tyre wear or fuel burn, and some circuit maps
that predate layout changes (Melbourne, Yas Marina and the last corners of Catalunya).

**Physics check** (`physics_check.py`): two numbers (tyre grip and downforce) are fitted to pole times
on six circuits. On six other circuits the simulated lap is within 2.9% of the real pole on average
(worst: Montreal, +5.5%).

---

## Stage 1: Learning to Drive

On flat roads, with the car as it is in qualifying. One policy (PPO, about 118 million practice steps, roughly 20 minutes on a laptop RTX 3050) learns from reward
alone: progress along the track, minus a penalty for leaving it. It is never shown a racing line.

**Does it drive, or did it memorise?** Silverstone, Sao Paulo and Suzuka are kept out of training.
The rules were written down before each run (`test_solo.py`). The gap is the flying lap against a
computed minimum-curvature line driven at the limit of the same physics; negative means faster.

| | Trained circuits | Unseen circuits: clean laps | Unseen: gap | Unseen: full laps from random starts |
|---|---|---|---|---|
| Run 1: 13 real circuits only | -1.9% | **0 of 3** | - | 0-1% |
| Run 2: random circuits added, view fixed | -0.5% | **3 of 3** | -1.6% | 99-100% |

- **Run 1 memorised.** It was faster on its own circuits and useless on new ones.
- **What changed for run 2:** 400 random circuits, plus real ones mirrored and reversed; a view of the
  road without gaps (short corners used to fall between two sample points); and three more circuits
  held back to pick the driver. Training longer brought the memorising back: the last version finishes
  33% of laps on those three circuits, the picked one 99%.
- **Limits:** run 2 is a second look at the same three circuits, not a fresh test.
  The computed line is a common shortcut, not the fastest possible lap, so beating it is expected of
  a good driver. Lap times are the simulator's, not comparable with real drivers.

**Was run 2 luck?** Two repeats with the same settings and other random seeds, written down before they
were trained and each tested once:

| Seed | Silverstone | Sao Paulo | Suzuka | Mean gap, unseen | Result |
|---|---|---|---|---|---|
| 0 (run 2) | -4.4% | -0.5% | +0.1% | -1.6% | pass |
| 1 | -2.4% | +2.0% | +1.8% | +0.4% | pass |
| 2 | -5.6% | -1.8% | **went off** | -3.7% (two circuits) | **fail** |

Two of three seeds pass, with 8 of 9 clean laps on unseen circuits. The method usually carries over to new
circuits, but not every time: seed 2 is the fastest driver and the one that never gets round Suzuka. Both
repeats are also shaky at Monza, which they train on (65% and 41% full laps). Picking the driver on one lap
of three circuits does not see that, so the next stage needs a stricter pick.

Reports: `reports/test_solo_run1.txt`, `reports/test_solo_run2.txt`, `reports/test_solo3_s1.txt`,
`reports/test_solo3_s2.txt`.

---

## Stage 2: Racing

**How it works.** The driving is learned (stage 1); the racing is planned. Every 0.2 seconds each car tries
14 options in the simulator, such as keeping left of the rival or braking early, plays each out for
3 seconds and takes the best (`planner.py`). It is scored on progress, places, contact and staying on track.

**Rules** (`race.py`). Cars get a slipstream and lose downforce in dirty air. In a collision only the car at
fault pays: the one behind, unless it was half a car length alongside; side by side, the one that moved across.

The tables down to "Firm is now the standard" come from the first version: flat circuits, a guessed slipstream,
no DRS, and a decision every 0.4 seconds. Stage 3 has what is used now.

**Result.** Two cars, 60 seconds, 520 starts on 13 circuits; the measured car starts behind in half of them.

| Measured car 5% better than its rival | Solo driver (cannot see rivals) | Planner against planner |
|---|---|---|
| Gets past when starting behind | 11% | **33%** |
| At-fault touches per race | 3.0 | **0.002** |
| Heavy crashes | 6.5% of races | **0%** |
| Races that run the full 60 s | 71% | **99%** |

With equal cars the planner gets past 7-9% of the time from behind.

**Much of that overtaking is the leader's doing.** The car in front looked as if it was defending, so we
tested it (`defend.py`), on the same 520 starts with the chasing car 5% better:

| Car in front | Gets passed |
|---|---|
| As above ("soft") | 38% |
| May not react to a car behind until it is alongside | 6% |
| "Firm": may react, but ignores contact it would not be blamed for | 7% |

It does drift to the inside with a car close behind, by 0.14 m on average (95% interval 0.08 to 0.21, and
nothing with no car near), but on balance its moves help the car behind: it gets out of the way of a car
that looks about to hit it. Both kinds are kept (`firm=True` or `False`).

**More cars.** 130 starts, 60 seconds, cars up to 3% better or worse, soft leaders:

| | 4 cars, blind | 4 cars, planner | 6 cars, blind | 6 cars, planner |
|---|---|---|---|---|
| Cars still running at the end | 54% | **97%** | 51% | **94%** |
| At-fault touches per race | 6.9 | **0.2** | 12.6 | **0.7** |
| Overtakes per race | 0.1 | 0.6 | 0.2 | 1.4 |

**Firm is now the standard**, and is what the comparison with real F1 will use: a driver that moves aside
for a car behind says little about where a circuit allows overtaking. In a group, every driver is firm
towards the cars behind it. On the same 130 six-car starts that gives 0.8 overtakes per race instead of
1.4, with 94% of cars still finishing, but also more contact: 1.1 at-fault touches per race instead of
0.7, and 0.26 cars per race in a heavy crash instead of 0.14.

**What went wrong on the way.**
- Learning to race by trial and error (`train_race.py`) was stopped after 100 of 1,500 rounds. It had become
  timid and stopped overtaking. That is too early to say it would not work.
- The first planner also gave way: in 46% of passes the car in front had just eased off. A leader may now
  ease off only for a car alongside or ahead.
- A fixed turn order for planning skewed the races: with equal cars one was passed twice as often as the
  other. The order is now drawn at random for each race. On the same starts the 33% above read 45% before.

**Limits.** Dirty air is an assumption, not a measurement. The planner knows what
the other car is currently doing, which a real driver has to guess. Settings were tuned on these 13 circuits;
Silverstone, Sao Paulo and Suzuka have not been raced. The races in the viewer are picked highlights.

Numbers: `reports/duels.json`, `reports/field.json`, `reports/defend.json`.

---

## Stage 3: Hills, DRS and Races from the Grid

**Measured on real cars** (`real_tracks.py`, `real_air.py`, `fit_air.py`, from OpenF1 position and speed data).
No overtakes were looked at for this, and the values were fixed before any will be.
- **Height** of all 16 circuits (Spa: 102 m from lowest to highest) and the **DRS zones**. In the simulator gravity
  pulls along slopes, dips add grip and crests take it away. The detection points are a rule of thumb: 50 m
  before the last corner that leads onto the straight.
- **Slipstream and DRS**: how much faster a car is at the end of a straight than usual, from about 8,000
  straights in four 2024 races.

| Gap to the car ahead | Real gain, no DRS | Simulator | Real gain, DRS open | Simulator |
|---|---|---|---|---|
| 0.2-0.5 s | +4 km/h | +5 | +20 km/h | +18 |
| 0.8-1.1 s | +3 km/h | +3 | +15 km/h | +16 |
| 2-3 s | +1 km/h | +1 | - | - |

The first version had guessed +11 km/h right behind another car and almost nothing beyond 1.5 s.

**The driver was trained further** on hilly circuits, with standing starts and cars with more or less grip. Without
that, every car left the road where it falls away at Austin, Catalunya, Shanghai or Spielberg. A first try drove too
close to the edge (88% of cars finished three laps); training with a 40 cm margin gives 99.5%. It passes the same
test on the three unseen circuits (3 of 3 clean laps, `reports/test_solo5.txt`).

**Rules added:** DRS for a car within a second at the detection point, not on the first lap; a standing start from a
two-column grid in random order; no brake testing. The last one fixed most of the heavy crashes in packs: cars
in front had been braking on the straight with another car 10 m behind.

**No weaving** (added after watching a race at Spa, where the leader weaved down the straight). A car defending
its place, with another car less than a second behind and none less than a second ahead, may move across the
track at most twice on a straight and not at all under braking; the count starts again at the next corner. Moves
are measured from the car's own racing line, so following it is free. The rule is kept where cars choose their
line: once a defender has used its moves, or brakes, it keeps the part of the road it chose. A first try that
held the car in place by force made things worse (more moves under braking, more crashes), because the trained
driver fights it. Measured on 260 races, the first 40 s, half with the rule:

| Per race | Without | With the rule |
|---|---|---|
| Third moves on a straight (all races) | 268 | 47 |
| Overtakes | 2.8 | 3.0 |
| At-fault touches | 1.38 | 1.26 |
| Cars in a heavy crash | 0.08 | 0.05 |

`reports/weaving_check.txt`.

**Stronger DRS and slipstream for the races in the viewer** (the owner's choice, for more overtaking). The measured
values above stay for the comparison with real overtakes; the viewer's races use `SHOW` in `race.py`: DRS cuts
22% of the drag instead of 14.6% (about +28 km/h instead of +18 at the end of a straight), and the slipstream
is nearly twice as strong and reaches further (about +11 km/h right behind instead of +5). Dirty air is unchanged.
Two cars, one 5% better, 520 one-minute races (`reports/duel_show.json`):

| | Got past | Passed back | At-fault touches | Heavy crashes |
|---|---|---|---|---|
| Measured, before the no-weaving rule | 28% | 1.5% | 1.2% | 0.2% |
| Measured, with the rule | 54% | 3.3% | 1.3% | 0% |
| Stronger, with the rule | 68% | 11% | 1.2% | 0% |

Most of the gain comes from the no-weaving rule: a defender that may not block freely is passed far more often.

**Races in the viewer** (with the no-weaving rule): 65 races, five per circuit, from the grid. In one-lap races DRS
works from the first detection point; over three laps, from lap 2. The viewer shows the liveliest race of the five
on each circuit and lets you pick one lap or three.

| Per race | 1 lap, measured DRS and slipstream | 1 lap, stronger (viewer) | 3 laps, stronger (viewer) |
|---|---|---|---|
| Overtakes | 3.6 | 4.2 | 6.6 |
| At-fault touches | 1.6 | 2.2 | 3.1 |
| Cars in a heavy crash | 0.06 | 0.12 | 0.22 |
| Cars that finish | 94% | 90% | 87% |

More overtaking comes with more contact, and longer races give more chances for both. Over three laps, 3.7 of the
6.6 overtakes still come on the first lap. `reports/grid6.json`, `reports/grid6_3laps_viewer.json` (stronger).

**Races** (before the no-weaving rule): 130 races of six equal drivers, cars up to 3% better or worse, three laps from the grid.

| Per race | |
|---|---|
| Overtakes | 4.0 (3.1 on the first lap, 0.9 in the next two) |
| At-fault touches | 1.8 |
| Cars in a heavy crash | 0.06 |
| Cars that finish | 91% |

After the first lap the most overtakes are at Austin, Sakhir and Montreal (22, 19 and 18 in ten races each) and the fewest at
Zandvoort, Budapest (none) and Catalunya (2). That is ten races per circuit, so small differences mean little.
A two-car check (520 one-minute races): a 5% better car gets past a firm rival in 28% of them, against 7% before DRS.

**Known weak spot:** Monza's first chicane. Cars ran off in every one of the ten races there. The cause: a car
told to keep to one half of the road shows the driver a road 4.3 m wide, narrower than any it learned on, and
at the chicane it runs off. Giving every car the whole road into tight corners halved the run-offs at Monza, but
made every other circuit worse (fewer overtakes, three times the crashes), so it was not kept.

Numbers: `reports/grid6_3laps.json`, `reports/duel_firm_drs.json`, `reports/real_tracks.json`, `reports/real_air.json`.

---

## Stage 4: Do They Overtake Where Real Drivers Do?

**Real overtakes** (`real_passes.py`): 38 races of 2023 to 2025 on the 13 circuits, from public timing data. An
overtake: car A behind car B at one timing point and ahead at the next, both still running; not counted when either car
is in or near the pit lane, under the safety car or virtual safety car, on a lapped car, or when a car retires. Every
pass after the first lap is checked on track from the cars' positions, and placed where the cars drew level. Passes
on wet-weather tyres are left out (our roads are dry).

**The method was fixed and committed before running** (`reports/compare_method.md`): each pass is given to the next
corner of our map; for each circuit the share of passes at each corner, real against simulated (measured DRS and
slipstream, 20 two-minute races of six cars per circuit), scored by the total variation distance (0 = the same,
1 = no overlap). Two rules of thumb are scored the same way: every corner the same, and shares in proportion to
the straight before each corner. Run once:

| Mean distance from the real shares, 10 circuits | |
|---|---|
| Simulator | **0.35** |
| Rule: in proportion to the straight before the corner | 0.49 |
| Rule: every corner the same | 0.58 |

The simulator is closer than the better rule by 0.14 (95% interval 0.11 to 0.19, from resampling the real races),
so it passes the test that was set. The corner with the most real overtakes is among the simulator's top two at
6 of the 10 circuits.

What it does **not** get right, and the limits of the test:
- **How many** overtakes a circuit has: across circuits, simulated and real rates hardly agree (rank correlation 0.16).
- Some circuits have very few simulated passes (Budapest 5, Zandvoort 6), so their shares are rough; the interval
  above covers the spread of the real races only, not that of the simulated ones.
- Six cars against twenty, one setting of tyres and fuel, and a map that is a few metres off the real track.

`reports/compare.json`, `reports/real_passes.json` (derived from OpenF1, CC BY-NC-SA 4.0).

**In the viewer:** the Overtakes mode shows each circuit from above, with two columns at every corner (orange: share
of real overtakes, blue: the AI drivers') and a dot for every single pass beside the road. It shows where the
simulator is right (turn 1 at Bahrain, Les Combes at Spa) and where it is not (at Spa the AI does more than half of
its passing into the last chicane; real drivers only 5%).

<table>
<tr>
<td width="50%"><img src="docs/img/bahrain.jpg" alt="Overtakes mode at Bahrain"></td>
<td width="50%"><img src="docs/img/spa.jpg" alt="Overtakes mode at Spa"></td>
</tr>
<tr>
<td align="center"><sub>Bahrain: turn 1 real 27%, AI 21%; turn 2 real 20%, AI 17%</sub></td>
<td align="center"><sub>Spa: Les Combes real 37%, AI 30%; last chicane real 5%, AI 56%</sub></td>
</tr>
</table>

---

## Stage 5: Slipstream and Dirty Air Switched Off

**The question:** what do slipstream (a car close behind gains speed on the straights) and dirty air (it loses grip
in the corners) do to overtaking? **The method was committed before running** (`reports/air_method.md`): the stage 4
races again, with the same starting places (seed 4242), once without slipstream, once without dirty air and once
without both. DRS stays as measured. The drivers are not retrained, so these are drivers trained with both effects
racing in changed physics. Each variant was run once.

| Per race (120 s, 6 cars, 260 races) | Both on | No slipstream | No dirty air | Neither |
|---|---|---|---|---|
| Overtakes (after 10 s) | 1.34 | **0.82** | **2.80** | **1.89** |
| ... difference, 95% interval | | -0.69 to -0.37 | +1.25 to +1.67 | +0.36 to +0.73 |
| Share of passes on long straights | 26% | 25% | 25% | 23% |
| Distance from real places (stage 4 measure) | 0.35 | 0.42 | 0.34 | 0.34 |
| ... difference, 95% interval | | -0.00005 to +0.16 | -0.10 to +0.03 | -0.08 to +0.05 |
| Passes with DRS open | 0.24 | 0.10 | 0.68 | 0.37 |
| At-fault touches | 0.94 | 0.68 | 1.47 | 0.94 |
| Cars in a heavy crash | 0.05 | 0.05 | 0.10 | 0.06 |

Against what was written down beforehand:
- **No slipstream: fewer overtakes.** Yes, 39% fewer, and fewer with DRS open too, as slipstream helps a car into
  DRS range. **Fewer on long straights:** no clear difference (the share hardly moved).
- **No dirty air: more overtakes.** Yes, about twice as many, with more contact (touches 0.94 to 1.47 per race).
- **Neither: in between.** Yes, but nearer to "no dirty air": with both off there are more passes than with both
  on. In this simulator dirty air holds back overtaking more than slipstream helps it.
- **Place match:** no clear difference for any variant. Without slipstream the match got worse (0.35 to 0.42), but
  the interval only just reaches zero, so by the rule set beforehand this is not called a difference.

Limits: the intervals cover overtakes, share and distance only; touches and crashes are plain totals. One seed and
one run per variant. `reports/air.json`.

---

## Run It

```
python physics_check.py          # grip and downforce against real pole times
python test_sim.py               # simulator checks
python train.py --iters 2500 --out checkpoints/solo3
python test_solo.py --run solo3
python export.py --ckpt checkpoints/solo3 --stages iter10 iter30 iter60 iter250 best
python real_tracks.py            # heights and DRS zones from OpenF1 (a few minutes, polite delays; the results are in data/real already)
python real_air.py               # real slipstream and DRS gains; then python fit_air.py
python train.py --start checkpoints/solo3/best.pt --race --lr 2e-4 --iters 1200 --out checkpoints/solo4   # ours was stopped at 950
python train.py --start checkpoints/solo4/last.pt --race --edge 0.4 --off 15 --lr 2e-4 --iters 1000 --out checkpoints/solo5
python test_race.py              # contact, fault, slipstream, DRS, grid, hill and weaving checks
python real_passes.py            # real overtakes from OpenF1 (a few hours the first time, polite delays)
python compare.py sim && python compare.py   # the comparison (about 35 minutes on the GPU)
python planner.py                # two-car races, with statistics
python defend.py                 # does the car in front defend?
python export_race.py            # duels for the viewer; add 6 for six cars from the grid (one lap, under half an hour; carries on after a crash)
python export_race.py 6 laps=3   # six cars over three laps (about 1.5 hours)
python compare.py export         # the Overtakes mode's files
python compare.py sim no_tow && python compare.py sim no_wash && python compare.py sim neither && python compare.py air   # stage 5 (about 35 minutes each)
python record_demo.py           # the demo video, from the viewer's recorded races (headless Chrome; needs websockets)
python -m http.server 8793 --directory viewer
```

**Watch it learn.** While `train.py` runs, start `python live.py` and open `http://localhost:8793/?live=1`.
Each version the trainer saves is driven on the CPU and joins the next start, beside earlier versions of
itself. The three test circuits are left out until a driver has had its test. `record_clip.py` films it.

Needs Python 3.12, PyTorch, NumPy and SciPy. The trained drivers (`checkpoints/`) are not in the repository: the `train.py` lines above make them, and
`test_race.py`, `planner.py`, `defend.py`, `compare.py sim` and `export_race.py` need `checkpoints/solo5/last.pt`.

---

## Data, Credits and Licences

- **Circuit maps** in `tracks/` come from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
  (LGPL-3.0, licence included).
- **Heights, DRS zones, slipstream and real overtakes** are derived from [OpenF1](https://openf1.org) data
  (`data/real/`, `reports/`, `viewer/data/`), licensed CC BY-NC-SA 4.0. This data is shared under the same licence,
  for non-commercial use. No raw OpenF1 downloads are in the repository.
- **The code** is separate from the data and is not covered by the data licence.

<sub>Unofficial project, not affiliated with Formula 1, the FIA or any team. F1 trademarks belong to Formula One
Licensing B.V. No logos, liveries or team branding are used.</sub>
