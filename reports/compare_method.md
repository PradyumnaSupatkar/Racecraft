# Comparison with real overtakes: the method, fixed before it is run

Written on 16 December 2026, before any simulated race for this comparison was run and before the real passes were
laid against the simulator. It is run once; whatever it shows is reported. Any change after that is reported as a change.

## Question

Do the simulated drivers overtake **where** real Formula 1 drivers overtake, better than a simple rule of thumb does?

## Real overtakes

`reports/real_passes.json` (from `real_passes.py`): races of 2023 to 2025 on our 13 training circuits, the owner's
definition of an overtake (see that file). Used here:

- passes after the first lap (lap 2 on), where neither car is on intermediate or wet tyres;
- the place of each pass: where the passing car drew level, in metres along our map.

The **main result** uses the 10 circuits whose layout matches our map: Austin, Budapest, Mexico City, Montreal,
Monza, Sakhir, Shanghai, Spa, Spielberg, Zandvoort. Melbourne, Yas Marina and Catalunya were changed after our maps
were drawn (5 to 8% of the real track lies over 12 m from our map) and are reported apart. A circuit with fewer than
15 such passes is reported but left out of the main result.

## Simulated overtakes

Six cars, the drivers used everywhere (`checkpoints/solo5/last.pt` with `planner.py`), cars up to 3% better or worse,
firm drivers, the no-weaving rule, the **measured** DRS and slipstream (`MEASURED` in `race.py`, not the stronger
setting used for the races in the viewer). 20 races per circuit, 120 s each, starting from a random place on the
circuit (no grid start, as the real passes are after the first lap), seed 4242. Passes in the first 10 s are not
counted. The place of a pass is where the cars were last level, as in the real data.

## Corners

Each pass is given to the **next corner** after the place where the cars drew level. Corners come from our map
only: stretches where the radius is under 150 m, joined when less than 100 m apart; a corner's place is its
sharpest point. A pass more than 400 m before the next corner goes to an extra "straight" bucket.

## Measures

For each circuit, the share of passes at each corner (plus the straight bucket), real and simulated. Distance between
two such shares: the total variation distance (half the sum of absolute differences; 0 = the same, 1 = no overlap).

Two rules of thumb are scored the same way:

1. **Even:** every corner gets the same share.
2. **Straights:** each corner's share is the length of straight before it (from the end of the previous corner).
   This is the usual expectation: overtakes happen at the end of long straights.

**Main result:** the mean distance over the main circuits, simulator against real, compared with the better of the two
rules. The 95% interval of the difference comes from 2000 resamples of the real races (races are resampled within
each circuit). The simulator does better than the rules of thumb if the whole interval lies below zero.

**Also reported** (not part of the main result):
- per circuit: the three distances, and whether the corner with the most real passes is among the simulator's top two;
- the three circuits with changed layouts, the same way;
- across circuits, the rank correlation (Spearman) between passes per minute in the simulator and real dry passes
  per race after the first lap;
- the first lap: real passes per race and circuit (grid to the end of lap 1). Not compared, as the simulated races
  have 6 cars and the real ones 20.
