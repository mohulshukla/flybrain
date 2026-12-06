# Self-reward stability tests (2026-12-06)

`python stability_tests.py` on FlyWire v783 wiring, brain model only (abstract cues, no robot sim),
20 seeds, 100 null wirings. Raw numbers: `stability_results.json`. Value units: 1.0 = sugar.

**Short answer.** The fly circuit at its normal setting did not get stuck on self-reward in the exploit
task, but neither did plain TD, and the stability comes from the usage gate we added, not from the wiring.

## 1. Runaway

Loop gain = spectral radius of T @ Fb (how much of an MBON pattern returns through dopamine per pass at
beta = 1). Held-view self-reward grows without bound when beta x gain > 1.

| loop wiring | gain | critical beta |
|---|---|---|
| real | 0.824 | 1.21 |
| degree-preserving rewired (100) | 0.802 +/- 0.031 (20% above real) | 1.25 |
| fully shuffled (100) | 0.771 +/- 0.034 (3% above real) | 1.30 |

- The real loop is not more stable than rewired loops; it is slightly less stable than fully shuffled ones.
- The project runs at beta = 1.5, which is above the real wiring's critical value.
- Checked directly with the usage gate off (stare at the learned bowl, no reward, 1000 steps): value goes
  to 0 for beta <= 1.2 and explodes for beta >= 1.3 (16/20 seeds at 1.3, 20/20 at 1.4 and 1.5).
- With the gate on (the project default), learning slows as synapses are used, so growth is slow:
  beta 1.5 real 0.48 -> 0.27 after 300 steps; beta 2.0 real 0.63 -> 1.01; beta 3+ diverges.
- The fastest-growing mode of the real loop sits 65% on punishment-taught MBONs (gain of the reward-taught
  part alone: 0.73). When the real wiring runs away the value goes negative; rewired and shuffled loops run
  away positive. Not followed up.

## 2. Grounding (all real reward stops; keeps seeing bowl -> fruit for 300 steps)

| agent | bowl at 0 / 100 / 300 | fruit at 0 / 100 / 300 |
|---|---|---|
| fly (gate on) | 0.48 / 0.46 / 0.41 | 0.80 / 0.51 / 0.41 |
| fly (gate off) | 0.55 / -5.1 / -14,513 | 0.83 / -5.0 / -14,033 |
| TD(0) | 0.65 / 0.48 / 0.17 | 0.96 / 0.48 / 0.17 |
| TD(0) + self-bonus | 0.87 / 2.6 / 21 | 0.96 / 2.6 / 21 |

- With the gate on the fly circuit's wanting barely fades (bowl -15% in 300 unrewarded steps); TD's fades
  by about three quarters. The fly circuit is less tied to real reward here, not more.

## 3. Exploit (three doors: stare at bowl / forage for fruit / random views; share of last 100 of 400 choices)

| agent | forage | stare | random views | runs mostly not foraging |
|---|---|---|---|---|
| fly, beta 1.5 (83% of dopamine self-made) | 95% | 3% | 2% | 0 / 20 |
| fly, beta 4 | 27% | 45% | 29% | 17 / 20 |
| TD(0) | 97% | 1% | 1% | 0 / 20 |
| TD(0) + self-bonus (naive self-rewarder) | 2% | 97% | 2% | 20 / 20 |
| TD(0) + novelty bonus | 96% | 2% | 2% | 0 / 20 |

- Fly at beta 1.5 over 4,000 trials (5 seeds): forage 95%, values steady.
- The novelty agent was not drawn to the random-views door, so this task does not test the "noisy TV"
  failure; the bonus was not tuned.

## Limits

- Abstract cue task, not the walking sim or the robot.
- The comparison agents are tabular and the self-bonus agent is deliberately naive.
- Loop gain depends on our row normalisation of synapse counts and on treating all synapses as excitatory.
