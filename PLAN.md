# Racecraft: AI drivers that teach themselves to race

**Question.** If AI drivers learn racing only by racing each other, do they overtake at the same
corners as real F1 drivers? And what happens to overtaking when slipstream or dirty air is
switched off?

Independent project. Not affiliated with Formula 1, the FIA or any team; no logos or liveries.

## Stages (each one stands alone)

1. **One car laps well.** GPU simulator, physics checked against real pole times, one PPO policy
   for every circuit. Benchmark: a computed racing line driven at the limit of the same physics.
   Circuits held out of training show whether it learned to drive or memorised tracks.
2. **Cars race each other.** Two cars, then more: contact, slipstream, dirty air, self-play
   against past versions. Measure against the stage 1 driver (which ignores rivals).
3. **Compare with real overtakes.** Real passes from OpenF1 placed on track, with pit-stop and
   first-lap position changes removed. Baselines that must be beaten: longest straight before a
   slow corner, and passes spread evenly. Metric, circuits and baselines are written down and
   committed before the comparison is run.
4. **Experiments and write-up.** Slipstream and dirty air on/off; 3D viewer as the front page.

## Rules

- Commit locally only; the owner pushes.
- Report results whatever they show. A held-out comparison is run once with fixed settings.
- One GPU job at a time; stop at a sustained 90 C.
- No raw OpenF1 downloads in git. Generic User-Agent, no personal details in requests.
- Seeds and settings saved with every checkpoint; at least 3 seeds for any claim about learning.

## Known simplifications

Flat tracks (no elevation or banking), point-mass car with a grip limit (no tyre wear,
temperature or fuel burn), and circuit maps that predate some layout changes.
