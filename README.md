# Racecraft

An AI that taught itself to drive, and a planner that makes it race, on maps of real circuits. Work in progress.

**The question:** if AI drivers are told only the rules of racing, and never shown a real race, do they
overtake at the same corners as real F1 drivers? And what happens to overtaking without slipstream or dirty air?

**Simplifications:** a point-mass car with a grip limit, no tyre wear or fuel burn, and some circuit maps
that predate layout changes (Melbourne, Yas Marina and the last corners of Catalunya).

Circuit maps in `tracks/` come from the [TUMFTM racetrack-database](https://github.com/TUMFTM/racetrack-database)
(LGPL-3.0, licence included). Heights, DRS zones and slipstream are derived from
[OpenF1](https://openf1.org) data, CC BY-NC-SA 4.0, for non-commercial use. Unofficial project, not affiliated with Formula 1, the FIA or any team.

**Physics check** (`physics_check.py`): two numbers (tyre grip and downforce) are fitted to pole times
on six circuits. On six other circuits the simulated lap is within 2.9% of the real pole on average
(worst: Montreal, +5.5%).

## Stage 1: learning to drive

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

## Stage 2: racing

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

**Limits.** The slipstream and dirty air strengths are assumptions, not measurements. The planner knows what
the other car is currently doing, which a real driver has to guess. Settings were tuned on these 13 circuits;
Silverstone, Sao Paulo and Suzuka have not been raced. The races in the viewer are picked highlights.

Numbers: `reports/duels.json`, `reports/field.json`, `reports/defend.json`.

## Run it

```
python physics_check.py          # grip and downforce against real pole times
python test_sim.py               # simulator checks
python train.py --iters 2500 --out checkpoints/solo3
python test_solo.py --run solo3
python export.py --ckpt checkpoints/solo3 --stages iter10 iter30 iter60 iter250 best
python test_race.py              # contact, fault and slipstream checks
python planner.py                # two-car races, with statistics
python defend.py                 # does the car in front defend?
python export_race.py            # two-car races for the viewer; add 6 for six cars, soft for soft leaders
python -m http.server 8793 --directory viewer
```

**Watch it learn.** While `train.py` runs, start `python live.py` and open `http://localhost:8793/?live=1`.
Each version the trainer saves is driven on the CPU and joins the next start, beside earlier versions of
itself. The three test circuits are left out until a driver has had its test. `record_clip.py` films it.

Needs Python 3.12, PyTorch, NumPy and SciPy.
