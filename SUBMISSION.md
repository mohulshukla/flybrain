# Submission draft

Updated 2026-12-05 for the final "walk story". Items marked TODO do not exist yet and must be filled or cut before 4:00 PM.

## Title options

1. Self-rewarding fly brain: a robot dog that teaches itself what food is found in
2. Apples Only: Self-Reward on the FlyWire Mushroom Body
3. Teach It One Thing, It Teaches Itself the Rest

## Description (one paragraph)

We run the Drosophila mushroom body from the FlyWire v783 connectome (685 projection neurons, 5,177 Kenyon cells, 96 output neurons, 323 dopamine neurons) as the learning circuit of a camera-driven robot dog. We reward it only for food: first on apple pictures, later only when it walks to a fruit and eats it. Through the circuit's own MBON-to-DAN feedback loop it then rewards itself for whatever it sees with food. Walking through four rooms it comes to value the bowl that fruit sits in and an orange it has not yet tasted, and in a new room it walks to an empty bowl that never gave it any reward. Every step is steered by the brain's own values of what the camera sees. It learns online with no backprop and no replay. With the feedback loop cut, the same brain still finds fruit it has eaten but never values the bowl.

## How the connectome is used, and why it matters

The real PN-to-KC synapse counts give the sparse expansion that turns the camera's description of an object into a 5,177-cell code (top 5% active). The KC-to-MBON synapses are the only learned part (21,438 real connections), updated by a local dopamine-gated rule. The real MBON-to-DAN connections feed the learned value back into dopamine, so something the circuit already values can teach whatever appears with it. That loop is the experiment: remove that one connection set and the self-teaching stops (0/15 tests passed vs 13/15). After reward training, 96% of the brain's dopamine comes from this loop, not from us.

Caveats we state: all synapses are treated as excitatory. A degree-preserving rewiring of the circuit worked about as well in an earlier test, so we claim that a real fly circuit does this and drives a robot, not that these exact synapses are uniquely good. The feedback gain is a hand-set constant.

## Baseline and numbers

**Task (same for every learner).** Reward training on 20 apple views. Then four rooms, walking under the learner's own control: an apple in a bowl, an apple next to an orange, an orange in a bowl, an empty bowl on a mat. Eating a fruit gives sugar; bowls, mats, cups and boxes never do. Then tests in a new room with learning off and no sugar: two things are placed, and the score is which one the dog reaches first within 150 ticks. Reaching neither is a fail.

**Measure.** Tests passed out of 5 (bowl with an orange vs cup; orange vs cup; empty bowl vs cup; mat vs cup; orange in a bowl vs orange in a cup). Two controls are reported separately: apple vs cup (everyone should pass) and box vs cup (nobody should approach either).

**Result 1: fly brain vs the same brain with the loop cut.** Real FlyWire wiring, 3 seeds, `python3 roam_sim.py --real` (turn search):

| Test | Fly brain | Feedback cut |
|---|---|---|
| Bowl with an orange vs cup | 3/3 | 0/3 |
| Orange vs cup | 3/3 | 0/3 |
| Empty bowl vs cup | 3/3 | 0/3 |
| Mat vs cup | 2/3 | 0/3 |
| Orange in bowl vs orange in cup | 2/3 | 0/3 |
| **Tests passed** | **13/15** | **0/15** |
| Apple vs cup (positive control) | 3/3 | 3/3 |
| Box vs cup (negative control, approaches) | 0/3 | 0/3 |

The bowl's value: 0.19 after the first room with the loop, 0.003 with it cut. The orange's value before its first bite: 0.15 to 0.24 with the loop, about 0 with it cut.

**Result 2: against standard baselines.** Real wiring, 3 seeds, `python3 walk_baselines.py --real --seeds 3` (full table in `walk_baselines_results.md`). Each baseline gets the same views, sugar and tests as the fly brain, then walks the tests on its own.

| Test | Fly brain | Feedback cut | MLP, online TD (matched size) | Linear TD |
|---|---|---|---|---|
| Bowl with an orange vs cup | 3/3 | 1/3 | 3/3 | 3/3 |
| Orange vs cup | 3/3 | 1/3 | 3/3 | 3/3 |
| Empty bowl vs cup | 2/3 | 0/3 | 0/3 | 0/3 |
| Mat vs cup | 3/3 | 0/3 | 0/3 | 0/3 |
| Orange in bowl vs orange in cup | 2/3 | 0/3 | 2/3 | 2/3 |
| **Mean tests passed, of 5** | **4.33** | **0.67** | **2.67** | **2.67** |

What to say: the standard learners also walk to the fruit, including the bowl with an orange in it, because fruit gave them sugar. What separates the fly circuit is the non-food objects. Only it carried value from food to the things food is found in (empty bowl, mat). Three seeds, so a one-seed difference is noise. The baselines learn from the fly brain's walk; they do not choose their own views while learning.

**With the wandering search (the live demo's default)**, real wiring, 5 seeds: fly brain 17/25 tests, feedback cut 0/25; the fly brain walked to the box once in 5. With the plain turn search on the same seeds: 22/25 vs 3/25.

**Earlier flashcard task** (apple, then bowl shown with apple, then card shown with bowl): real wiring reaches the never-rewarded card 10/10, feedback cut 0/10 (`python3 sim_arena.py --real`).

TODO: any number from the real robot (reach rate over N physical trials).
TODO: any number from a live camera with the pretrained eyes.

## What runs on the device

- Brain: numpy-only mushroom-body model (`self_reward.py`), about 0.5 ms per step on a laptop CPU; no GPU.
- Robot: Petoi Bittle driven by `real_body.py` over serial, same brain loop as the sim. Laptop in the loop: camera stream in, walk commands out. Passes its self-test against the kit's firmware simulator. TODO: confirm what actually ran on the dog, and the camera used.
- Eyes for a real camera: object masks from the image plus a frozen MobileNetV3-Small (0.93 M parameters, about 9 ms per frame), `live_demo.py` and `real_body.py --eyes pretrained`. On composed real photos it links orange, muffin and croissant by self-reward (croissant chosen over a never-seen cup 17/20, 11/20 with the loop cut). TODO: live-camera result.

## Video script (target 2:50)

| Time | On screen | Narration |
|---|---|---|
| 0:00-0:12 | Live page, title, the dog in the kitchen | "This robot dog's learning circuit is a fruit fly's mushroom body, wired from the FlyWire connectome. We reward it for one thing only: food." |
| 0:12-0:28 | Circuit diagram from the README, feedback arrow highlighted | "Kenyon cells make a sparse code of what it sees. Output neurons predict value. Dopamine teaches the synapses. And the output neurons feed back to dopamine, so the brain can reward itself." |
| 0:28-0:42 | Reward-training grid filling with apple views | "First, twenty pictures of apples, each with a reward. After this, the only reward it ever gets is from eating fruit it walks to." |
| 0:42-1:25 | Live page: kitchen, apple in a bowl, climb, eat, backflip; then living room and workshop. Value graph: bowl line rising, then orange | "Now it walks by itself. Every step is chosen by the brain from what the camera sees. It finds the apple in a bowl and eats it. Watch the bowl's line: we never reward bowls, but it sees the bowl with the apple, and its own dopamine teaches it. In the next room there is an orange next to an apple. The orange gains value before it has ever tasted one." |
| 1:25-1:45 | Test: new room, bowl with an orange and a cup; then the empty bowl test | "The test. A new room, learning switched off. It walks to the bowl with the orange. And the proof: an empty bowl. It never got a reward for a bowl, and it walks to it." |
| 1:45-2:05 | Compare with: loop-cut copy. Dashed lines flat; test results side by side | "Same brain with the feedback connections cut. It still finds apples. It never values the bowl. Thirteen of fifteen tests against zero of fifteen." |
| 2:05-2:25 | Baseline table | "Against standard learners on the same story: a neural network and linear TD also find the fruit, and we say so. Neither carries value to the empty bowl or the mat. The fly circuit does, online, with no backprop." |
| 2:25-2:45 | Real robot dog clip. TODO not recorded yet | "The same loop on the real robot: camera in, walk commands out." |
| 2:45-2:55 | End card | "A real fly circuit, rewarding itself, driving a robot." |

Narration is about 290 words. Record the live page with `python3 demo_live.py --real` at `http://localhost:8792/`; add `?record=1` for a clean view without controls. For the cleanest test results on camera use `--search turn`; the default wandering search looks more natural but fails more tests. If the robot clip is not ready, cut 2:25-2:45 and say plainly that the demo is simulation.
