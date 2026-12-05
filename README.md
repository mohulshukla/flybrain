# FlyBrain: a robot dog that rewards itself with a fly's mushroom body

We run the Drosophila mushroom body (real FlyWire v783 wiring) as the learning circuit of a camera-driven robot. We give it sugar only for apples. Through the circuit's own MBON-to-DAN feedback loop it then rewards itself for things it saw next to apples (a bowl) and things seen next to those (a card), and walks toward them. It learns online from 5 sugar rewards, with no backprop and no replay.

The test is the "flashcard protocol": after training, the never-rewarded card sits next to a never-seen cup, and the dog steers by the brain's predicted value. With the real wiring it reaches the card 10/10 times. With the MBON-to-DAN feedback cut, the same brain reaches it 0/10.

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
| `python3 roam_sim.py` | Free-roaming dog across rearranged rooms, continuous learning, strict and natural reward variants |
| `python3 sim_rooms.py` | Same demo with furnished rooms (floor, walls, furniture) and three feature extractors |
| `python3 demo_show.py` | Writes `demo_show.html`, a 3D replay with graphs (`--real` writes `demo_show_real.html`); open in a browser |
| `python3 live_demo.py` | Live webcam / MJPEG / video version with a mock robot; `--robot bittle --port PORT` for the real Petoi Bittle |

## Results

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

- It shows that a real fly circuit does self-reward (second-order chains from MBON->DAN feedback) and can drive a robot, learning online from 5 rewards with no backprop.
- It does not show that the exact fly wiring beats alternatives. A degree-preserving rewiring does equally well, so what matters in our measurements is the circuit's structure class (sparse expansion plus MBON->DAN feedback), not the specific synapses.
- It does not show that we beat standard methods. A 12-parameter linear TD learner matches the fly on this task. The matched-size MLPs mostly fail, but they were trained online with no replay, which is the fair comparison for this setting and also the harshest one for them.
- All synapses are treated as excitatory, sign information is not used.
- The input is a 12-bin hue histogram of saturated colours, not a general vision model. Objects are distinct saturated colours. Furnished rooms need a segmentation step (`sim_rooms.py` extractors b and c), and extractor c is an upper bound.
- Most numbers come from simulation. Real-camera and real-robot runs are described in SUBMISSION.md with TODO markers where results are not in yet.
- The 10/10 real-wiring figure is 10 seeds; the 20-seed baseline table uses synthetic wiring.

## File map

- `self_reward.py` - the brain: wiring loaders, `SelfRewardBrain`, `control()` ablations, `real_wiring()`
- `mb_wiring_flywire783.npz` - extracted real mushroom-body wiring (685 PN, 5,177 KC, 96 MBON, 323 DAN)
- `sim_arena.py` - 2D arena, camera, hue features, steering, flashcard protocol
- `together.py` - seen-together learning
- `baselines.py` - LinearTD, MLPTD, MLPSupervised, comparison table
- `learn_actions.py` - learning the body's commands from self-reward
- `roam_sim.py` - free-roaming continuous learning, Bittle-ready `Body` interface
- `sim_rooms.py`, `rooms.json` - furnished-room simulation
- `demo_show.py`, `demo_show*.html`, `demo_replay*.html`, `roam_replay.html` - 3D replays
- `live_demo.py` - real camera and robot front end
- `demo_sim.py` - earlier demo simulator
- `kit/` - hackathon starter kit; `vendor/` - three.js for the replays
- `PLAN.md` - original plan; `memory/` - project notes
