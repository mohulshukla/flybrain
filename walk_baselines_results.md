# Walk story: fly brain vs standard baselines (walk_baselines.py)

Generated 2026-12-05 13:44 on git HEAD `8725441 Selectable object descriptor (--desc cnn|hybrid|color) in webcam and robot paths; photo_sim work in progress` with uncommitted changes in baselines.py, roam_sim.py. Hackathon scale: few seeds (N is given in every column header); read differences of 1 seed as noise.

**Task (same for every learner):** demo_live.py's walk story, natural variant (eating fruit gives sugar; bowls/mats/cups never do), reward training on apple photos, four rooms, then 7 tests in the patio with learning off. **Measure:** which object the dog walks to first within 150 ticks (target / other / neither). Headline = bowl with an orange vs a cup. Controls are reported apart: apple_vs_cup (positive: the trained fruit), box_vs_cup (negative: reaching either object is a false approach).

**Learners.** fly = mushroom-body model; its MBON->DAN feedback makes dopamine from its own predictions, i.e. the fly circuit implements TD-like bootstrapping with its own wiring and no backprop. cut = the same brain with that feedback removed (no bootstrapping). lineartd = baselines.LinearTD on the same 12-bin colour features (TD bootstrapping is itself self-generated reward, so this is the textbook version of what the fly does). mlp = baselines.MLPTD, online semi-gradient TD, hidden size matched to the fly's learnable KC->MBON synapse count, output layer zero-initialised (an untrained input reads 0). Learning rates used: LinearTD 0.3, MLPTD 0.001 (checked on the walk story, see the LR section); gamma 0.7. Baseline values are scaled so their post-training apple value equals the fly's (steering thresholds are in those units).

**Mode.** Lockstep = what the live page shows: the comparison learner sees the fly's views, glance order and sugar (it learns from the FLY's walk; it never chooses what to look at), then walks every test itself. So this measures what each learner extracts from identical experience, not how well it explores. (walk_baselines.py --own-body runs each learner on its own body for the whole story; not run for this file.)


### Wiring: real (FlyWire v783)  (seeds 0..2)

Cell = reached target first / N seeds (other = reached the other object first; the rest reached neither in 150 ticks).

**Lockstep (as on the live page): comparison learner learns from the FLY's walk, then walks each test on its own twin body (copy of the fly's body at the put-down, own value peak for the steering floor).**  

| test | fly (N=3) | cut (N=3) | mlp (N=3) | lineartd (N=3) |
|---|---|---|---|---|
| headline (HEADLINE) | 3/3 (other 0) | 1/3 (other 0) | 3/3 (other 0) | 3/3 (other 0) |
| orange_vs_cup | 3/3 (other 0) | 1/3 (other 0) | 3/3 (other 0) | 3/3 (other 0) |
| bowl_vs_cup | 2/3 (other 0) | 0/3 (other 0) | 0/3 (other 0) | 0/3 (other 0) |
| mat_vs_cup | 3/3 (other 0) | 0/3 (other 0) | 0/3 (other 0) | 0/3 (other 0) |
| orange_in_bowl_vs_orange_in_cup | 2/3 (other 1) | 0/3 (other 1) | 2/3 (other 1) | 2/3 (other 1) |
| apple_vs_cup (positive control) | 3/3 (other 0) | 3/3 (other 0) | 3/3 (other 0) | 3/3 (other 0) |
| box_vs_cup (negative control): false approaches, lower is better | box 0, cup 0 -> 0/3 | box 0, cup 0 -> 0/3 | box 0, cup 0 -> 0/3 | box 0, cup 0 -> 0/3 |
| mean non-control tests passed | 4.33 / 5 | 0.67 / 5 | 2.67 / 5 | 2.67 / 5 |
| fruit eaten while walking (mean) | 13.7 | = fly's | = fly's | = fly's |
| share of dopamine from itself (mean) | 0.96 | 0.00 | n/a | n/a |

Final values (mean over seeds; object seen alone at 0.5 m; fly units, baselines scaled so post-training apple = fly's):

| learner | apple | bowl | mat | orange | cup | box |
|---|---|---|---|---|---|---|
| fly | 0.268 | 0.082 | 0.072 | 0.166 | 0.000 | -0.003 |
| cut | 0.075 | 0.003 | 0.002 | 0.036 | 0.006 | 0.003 |
| mlp | 0.148 | 0.009 | 0.015 | 0.138 | 0.008 | 0.001 |
| lineartd | 0.184 | 0.000 | 0.000 | 0.252 | 0.002 | 0.000 |

Fly determinism check: fly results compared across the 3 lockstep comparison runs per seed: identical for every seed.
Runs: 9, 10 s per run on average (1 min total).

**Reading (written for the real-wiring, 3-seed, lockstep table; re-check if the numbers change).**
- Headline (bowl with an orange vs a cup): fly 3/3, tuned linear TD 3/3, matched MLP-TD 3/3, loop-cut fly 1/3.
  The headline does NOT separate the fly from standard TD learners: linear TD matches it. It does separate
  the fly from its own loop-cut version (no bootstrapping).
- What separates them: bowl_vs_cup (empty bowl) and mat_vs_cup (the mat the bowl stood on). These objects
  were never paired with sugar; their value can only come from being seen together with / just before
  valued things. Fly 2/3 and 3/3; linear TD, MLP-TD and the loop-cut fly 0/3 on both. Final values agree:
  fly bowl 0.08 / mat 0.07, baselines <= 0.015.
- Orange (never in reward training, eaten in the rooms) is learned by every TD learner; linear TD ends
  with orange above apple.
- Controls: everyone reaches the apple (positive control 3/3) and nobody approaches box or cup (0/3).
- Honest framing: the fly circuit implements TD-like bootstrapping with its own wiring (MBON->DAN feedback)
  and no backprop; tuned linear TD on these colour features does as well on the headline but does not
  carry value to the bowl and mat; a size-matched MLP with online TD behaves like linear TD here.
- Caveats: 3 seeds; lockstep mode (baselines learn from the fly's walk); gamma not swept (0.7, the fly's
  real-wiring beta is 1.5); LR check used 3 values x 4 seeds with ties (MLP 1e-4 and 1e-3 both 3.25).


## Learning-rate check on the walk story (lockstep, seeds disjoint from the table's)

Score per run = non-control tests passed + positive control passed - negative-control false approaches (max 6). Gamma fixed at baselines.GAMMA = 0.7 (not swept).

| wiring | learner | lr | seeds | score per seed | mean | headline | final apple / orange / bowl / cup |
|---|---|---|---|---|---|---|---|
| real (FlyWire v783) | lineartd | 0.03 | [100, 101, 102, 103] | [3, 2, 3, 4] | 3.0 | 4/4 | 0.22 / 0.15 / 0.01 / 0.02 |
| real (FlyWire v783) | lineartd | 0.1 | [100, 101, 102, 103] | [3, 2, 3, 4] | 3.0 | 4/4 | 0.14 / 0.12 / 0.00 / 0.01 |
| real (FlyWire v783) | lineartd | 0.3 | [100, 101, 102, 103] | [3, 3, 3, 4] | 3.2 | 4/4 | 0.21 / 0.19 / 0.00 / 0.00 |
| real (FlyWire v783) | mlp | 0.0001 | [100, 101, 102, 103] | [6, 2, 1, 4] | 3.2 | 3/4 | 0.42 / 0.20 / 0.04 / 0.07 |
| real (FlyWire v783) | mlp | 0.001 | [100, 101, 102, 103] | [3, 3, 3, 4] | 3.2 | 4/4 | 0.15 / 0.12 / 0.01 / 0.01 |
| real (FlyWire v783) | mlp | 0.01 | [100, 101, 102, 103] | [2, 1, 5, 4] | 3.0 | 3/4 | 0.71 / 0.63 / -0.06 / 0.04 |
