# Self-rewarding fly brain

We run the Drosophila mushroom body (real FlyWire v783 wiring) as the learning circuit of a camera-driven robot dog. We reward it only for food: first on apple pictures, later only when it walks to a fruit and eats it. Through the circuit's own MBON-to-DAN feedback loop it then rewards itself for what it sees with food: the bowl fruit sits in, an orange it has not yet tasted, the mat the bowl stands on. It learns online, with no backprop and no replay, and every step it takes is steered by its own values of what the camera sees.

The test: in a new room, with learning off, it walks to an empty bowl that never gave it any reward. With the MBON-to-DAN feedback cut, the same brain still finds fruit it has eaten but never values the bowl (13/15 tests passed vs 0/15, real wiring, 3 seeds).

Watch it live: `python3 demo_live.py --real`, then open http://localhost:8792/. Submission text and video script: `SUBMISSION.md`.

## The circuit

```
 camera frame
     |  12-bin hue histogram of the saturated blob(s) in view   (x, 12 numbers)
     v
 685 PN  (projection neurons)
     |  real PN->KC synapse counts (FlyWire v783), sparse expansion, top-k active
     v
 5,177 Kenyon cells (KC)  -- sparse code of "what is this thing"
     |  KC->MBON weights (the learned part, local plasticity)
     v
 96 MBON  --- sum = predicted value V of what is in view
     |                                  |
     |                                  +--> steering: turn/walk toward the view with highest V
     |  real MBON->DAN feedback (FlyWire)
     v
 323 DAN (dopamine neurons)  <-- innate sugar signal (the only reward from us, apples only)
     |  dopamine = sugar + own MBON feedback
     +--> modulates KC->MBON synapses of KCs that were just active (local rule, no backprop)
```

Self-reward chain: apple + sugar teaches KC->MBON for apple. Bowl is seen with apple, so the apple's MBON output feeds DANs, which teach the bowl. Card is seen with the bowl, so the bowl teaches the card. Cut the MBON->DAN loop and only the apple is learned.

All synapses are treated as excitatory (sign is not extracted). Details are in the docstring of `self_reward.py`.

## Run it

Everything below runs with system `python3` and numpy, no robot needed. Use `kit/.venv/bin/python` if system python lacks a dependency.

| Command | What it does |
|---|---|
| `python3 self_reward.py` | Built-in check of the brain (add `--real` for FlyWire wiring) |
| `python3 sim_arena.py` | Flashcard protocol in a 2D arena, brain vs feedback-cut, 10 seeds (`--real` for real wiring) |
| `python3 together.py` | Objects seen together in one frame, no trial markers (`--real` available) |
| `python3 baselines.py` | Fly vs standard baselines, 20 seeds, about 30 s (`--seeds N`, `--real`, `--sweep`) |
| `python3 learn_actions.py` | Robot learns which unlabelled command does what, from self-reward only |
| `python3 demo_live.py --real` | **The demo.** Brain and sim run live and stream to a 3D page at http://localhost:8792/ (`--compare cut\|mlp\|lineartd`, `--search turn\|explore`, `--eyes photo`) |
| `python3 roam_sim.py --real` | The walk story headless: reward training, four rooms, tests, with the feedback-cut twin (`--seeds N`) |
| `python3 walk_baselines.py --real --seeds 3` | Walk story: fly brain vs feedback cut vs MLP TD vs linear TD; writes `walk_baselines_results.md` |
| `python3 photo_sim.py --seeds 2` | Walk story with a photo-based camera, image-derived masks and pretrained eyes |
| `python3 real_body.py --selftest` | The same brain loop for the real Petoi Bittle; hardware checklist at the end of the file |
| `python3 sim_rooms.py` | Same demo with furnished rooms (floor, walls, furniture) and three feature extractors |
| `python3 demo_show.py` | Writes `demo_show.html`, a 3D replay with graphs (`--real` writes `demo_show_real.html`); open in a browser |
| `python3 live_demo.py --real` | Live webcam version with pretrained eyes (object masks + frozen MobileNetV3-Small); `--teach DIR` trains the reward from photos |

## Results

### Walk story (the demo)

Reward training on 20 apple views; then four rooms walked under the learner's own control (apple in a bowl, apple next to an orange, orange in a bowl, empty bowl on a mat). Eating a fruit gives sugar; bowls, mats, cups and boxes never do. Tests are in a new room with learning off and no sugar: two things are placed and the score is which one the dog reaches first. Reaching neither is a fail.

Real FlyWire wiring, 3 seeds, turn search (`python3 roam_sim.py --real`):

| Test | Fly brain | MBON->DAN feedback cut |
|---|---|---|
| Bowl with an orange vs cup | 3/3 | 0/3 |
| Orange vs cup | 3/3 | 0/3 |
| Empty bowl vs cup | 3/3 | 0/3 |
| Mat vs cup | 2/3 | 0/3 |
| Orange in bowl vs orange in cup | 2/3 | 0/3 |
| **Tests passed** | **13/15** | **0/15** |
| Apple vs cup (positive control) | 3/3 | 3/3 |
| Box vs cup (negative control, approaches) | 0/3 | 0/3 |

Bowl value after the first room: 0.19 with the loop, 0.003 cut. Orange value before its first bite: 0.15 to 0.24 with the loop, about 0 cut. After training, 96% of the brain's dopamine comes from its own feedback.

Against standard baselines on the same story (real wiring, 3 seeds, `walk_baselines_results.md`; baselines get the fly brain's views and sugar, then walk the tests themselves):

| Test | Fly brain | Feedback cut | MLP online TD | Linear TD |
|---|---|---|---|---|
| Bowl with an orange vs cup | 3/3 | 1/3 | 3/3 | 3/3 |
| Orange vs cup | 3/3 | 1/3 | 3/3 | 3/3 |
| Empty bowl vs cup | 2/3 | 0/3 | 0/3 | 0/3 |
| Mat vs cup | 3/3 | 0/3 | 0/3 | 0/3 |
| Orange in bowl vs orange in cup | 2/3 | 0/3 | 2/3 | 2/3 |
| Mean tests passed, of 5 | 4.33 | 0.67 | 2.67 | 2.67 |

The standard learners also find the fruit. What separates the fly circuit is the non-food objects: only it carried value to the empty bowl and the mat.

Search behaviour (real wiring, 5 seeds): with the wandering search that the live demo uses by default, fly brain 17/25 and feedback cut 0/25, and the fly brain walked to the box once; with the plain turn search, 22/25 and 3/25.

### Flashcard task (earlier, simpler protocol)


Task: flashcard protocol. Five sugar trials on the apple, then bowl-with-apple and card-with-bowl pairings with no sugar, then a box control, then a test where the dog chooses between the card and a never-seen cup by predicted value. Measure: card-reach rate (out of N runs), and false approaches to objects never paired with anything.

Real FlyWire wiring (`python3 sim_arena.py --real`, 10 seeds):

| Model | Reaches never-rewarded card | Mean value: apple / bowl / card / box / cup |
|---|---|---|
| Fly brain, real wiring | 10/10 | 0.163 / 0.075 / 0.088 / 0.007 / 0.006 |
| Same, MBON->DAN feedback cut | 0/10 | 0.163 / 0.005 / 0.003 / 0.004 / 0.003 |

Synthetic wiring with matched degrees, standard baselines on the same task (`python3 baselines.py`, 20 seeds, online, no replay, learning rates tuned on disjoint seeds):

| Model | Params | Reaches card | False approaches to never-paired object |
|---|---|---|---|
| Fly brain (self-reward on) | 17,929 | 20/20 | 0/20 |
| Fly, feedback cut (ablation) | 17,929 | 0/20 | 0/20 |
| Fly, degree-preserving rewired (ablation) | 17,929 | 20/20 | 0/20 |
| Linear TD(0) on the hue features | 12 | 20/20 | 0/20 |
| Linear TD with count gate | 12 | 20/20 | 0/20 |
| MLP, online TD, matched size | 17,935 | 5/20 | 17/20 |
| MLP, online supervised, matched size | 17,935 | 13/20 | 11/20 |

Wiring controls (from earlier runs, not re-run for this README): scrambling only the MBON->DAN feedback flips learning negative (0/50 reach). A fully degree-preserving rewiring of everything works about as well as the real wiring (50/50).

`python3 together.py` (synthetic wiring, 10 runs): feedback on reaches the card 10/10 and goes to the never-seen cup 0/10; feedback cut reaches 0/10.

## What this does and does not show

- It shows that a real fly circuit does self-reward (value passed along by MBON->DAN feedback) and can steer a robot, learning online with no backprop.
- It does not show that the exact fly wiring beats alternatives. A degree-preserving rewiring did equally well on the flashcard task, so what matters in our measurements is the circuit's structure class (sparse expansion plus MBON->DAN feedback), not the specific synapses.
- It does not show that we beat standard methods at finding food. TD learners find the fruit too; TD bootstrapping is itself a form of self-generated reward. The difference we measured is on never-rewarded objects, on 3 seeds.
- In the default sim each object has its own colour, so colour stands in for recognising objects. The brain's camera sees a flat floor with coloured objects; the furniture is scenery on the page.
- Touching, eating, climbing into a bowl, turning away after arrival and the bump turn are fixed reflexes. Where to walk is the brain's choice. The experimenter chooses room contents and where the dog is put down.
- Hand-set constants matter: feedback gain (1.5 for the real wiring), sparsity 5%, learning rate, steering floors, eat and climb radii. They were set on this story.
- With realistic images (`photo_sim.py`, `--eyes photo`) the result is weaker: the eyes already see an orange as apple-like, the feedback-cut twin also passes the bowl-with-orange test, and the box control fails (2 seeds). On composed real photos the pretrained eyes link orange, muffin and croissant by self-reward modestly (croissant over a never-seen cup 17/20 vs 11/20 with the loop cut).
- All synapses are treated as excitatory.
- Everything here is simulation or offline photos. `real_body.py` passes its self-test on the kit's firmware simulator; it had not been run on the real robot when this was written.

## File map

- `self_reward.py` - the brain: wiring loaders, `SelfRewardBrain`, `control()` ablations, `real_wiring()`
- `mb_wiring_flywire783.npz` - extracted real mushroom-body wiring (685 PN, 5,177 KC, 96 MBON, 323 DAN)
- `sim_arena.py` - 2D arena, camera, hue features, steering, flashcard protocol
- `together.py` - seen-together learning
- `baselines.py` - LinearTD, MLPTD, MLPSupervised, comparison table
- `learn_actions.py` - learning the body's commands from self-reward
- `roam_sim.py` - the walk story: `Body` interface, `brain_loop`, rooms, tests
- `demo_live.py` - live server (SSE) running the walk story; `demo_show_live.html` is its page
- `walk_baselines.py`, `walk_baselines_results.md` - baselines on the walk story
- `eyes.py`, `photo_sim.py`, `assets/sprites/` - pretrained eyes and the photo-based sim camera
- `real_body.py` - the brain loop on the real Bittle
- `sim_rooms.py`, `rooms.json` - furnished-room simulation
- `demo_show.py`, `demo_show*.html`, `demo_replay*.html`, `roam_replay.html` - 3D replays
- `live_demo.py` - real camera and robot front end
- `demo_sim.py` - earlier demo simulator
- `kit/` - hackathon starter kit; `vendor/` - three.js for the replays
- `PLAN.md` - original plan; `memory/` - project notes
