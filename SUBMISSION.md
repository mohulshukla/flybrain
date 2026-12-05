# Submission draft

Items marked TODO do not exist yet and must be filled or cut before 4:00 PM.

## Title options

1. A Robot Dog That Rewards Itself: the Fly Mushroom Body as a Learning Circuit
2. Apples Only: Self-Reward on the FlyWire Mushroom Body
3. FlyBrain: Teach It One Thing, It Teaches Itself the Rest

## Description (one paragraph)

We run the Drosophila mushroom body from the FlyWire v783 connectome (685 projection neurons, 5,177 Kenyon cells, 96 output neurons, 323 dopamine neurons) as the learning circuit of a camera-driven robot dog. We give it sugar only for apples. Through the circuit's own MBON-to-DAN feedback loop, it then rewards itself for things it saw next to apples (a bowl) and things seen next to those (a card), and walks to them. It learns online from 5 rewards, with no backprop and no replay. With the feedback loop cut, the same brain never reaches the card.

## How the connectome is used, and why it matters

The PN-to-KC synapse counts give the sparse expansion that turns a 12-number colour histogram into a 5,177-cell code. KC-to-MBON weights are the only learned part, updated by a local dopamine-gated rule. The real MBON-to-DAN connections feed a learned value back into dopamine, so a cue the circuit already values can teach whatever appears with it. Remove that one connection set and the self-teaching stops (0/10 real wiring, 0/20 synthetic). The circuit itself, not an external reward model, is the critic. Honest caveat: a fully degree-preserving rewiring works about as well (50/50 in an earlier run), so we claim that a real fly circuit does this and drives a robot, not that the exact synapses are uniquely better. All synapses are treated as excitatory.

## Baseline and numbers

Task: flashcard protocol. 5 sugar trials on the apple only; bowl shown with apple and card shown with bowl, no sugar; box control; then a test where the dog picks between the card and a never-seen cup by predicted value.

Measure: card-reach rate (runs reaching the never-rewarded card), plus false approaches to a never-paired object.

| Model | Card reach | False approaches |
|---|---|---|
| Fly brain, real FlyWire wiring (10 seeds) | 10/10 | not measured in this run (box test 0/10) |
| Fly brain, real wiring, feedback cut (10 seeds) | 0/10 | not measured in this run |
| Fly brain, synthetic wiring (20 seeds) | 20/20 | 0/20 |
| Fly, feedback cut | 0/20 | 0/20 |
| Standard baseline: linear TD (12 params) | 20/20 | 0/20 |
| Standard baseline: linear TD with count gate | 20/20 | 0/20 |
| Standard baseline: matched-size MLP (17,935 params), online TD | 5/20 | 17/20 |
| Standard baseline: matched-size MLP, online supervised | 13/20 | 11/20 |

Reproduce: `python3 sim_arena.py --real`, `python3 baselines.py` (about 30 s). Be upfront in the video and form: linear TD matches the fly on this task; the MLPs mostly fail under online learning with no replay. The advantage claimed is a biological circuit doing self-reward online, not beating all standard methods.

TODO: walk-through-rooms result with the orange test (roam_sim), number and baseline on that task.
TODO: any number from the real camera with pretrained visual features.
TODO: any number from the real robot (reach rate over N physical trials).

## What runs on the device

- Brain: numpy-only mushroom-body model (`self_reward.py`), about 18k learnable synapses, runs on the laptop in real time; no GPU.
- Camera: webcam or the robot's MJPEG stream through `live_demo.py`; hue histogram features.
- Robot: Petoi Bittle X driven by `live_demo.py --robot bittle` and the `Body` interface in `roam_sim.py`.
- TODO: confirm what actually ran on the Bittle at the hackathon (laptop-in-the-loop over serial/wifi, or on-board), and the camera used.
- TODO: pretrained-eyes-on-webcam variant, not built yet.

## Video script (target 2:50)

Narration is about 370 words in total.

| Time | On screen | Narration |
|---|---|---|
| 0:00-0:12 | Title card, then robot dog and an apple on a table | "This dog has a fruit fly's learning circuit for a brain: the mushroom body, wired from the FlyWire connectome. I will reward it for one thing only: apples." |
| 0:12-0:30 | Diagram from README: PN, Kenyon cells, MBON, DAN, with the feedback arrow highlighted | "Colour goes in, the Kenyon cells make a sparse code, output neurons predict value, and dopamine neurons teach the synapses. The important part is the feedback from output neurons back to dopamine. The brain can reward itself." |
| 0:30-0:50 | Clip: hand shows the apple, sugar tap, five times. Value bar for apple rises | "Five apples, five rewards. That is all the teaching I do. No backprop, no replay, no reward model." |
| 0:50-1:25 | Walk-through-rooms replay (3D replay or roam clip). Value bars for bowl, then orange. TODO clip not built | "Now I leave it alone. It walks through rooms. It sees a bowl next to the apple and starts to value the bowl. Its own dopamine did that, I gave no reward. Then it sees an orange next to the bowl, and the orange gains value too." |
| 1:25-1:50 | Final test: card and a never-seen cup side by side, dog walks to the card. Text: "never rewarded, 10/10 (real FlyWire wiring)". TODO orange version of the test | "Final test. Two objects it has never been rewarded for. One was seen with things it likes, the other is new. It walks to the right one. Ten out of ten runs on the real wiring." |
| 1:50-2:10 | Split screen: the twin with MBON-to-DAN feedback cut, standing still or wandering. Text: "feedback cut: 0/10" | "Same brain, same five apples, but I cut the feedback connections. It learns the apple and nothing else. Zero out of ten. The self-rewarding loop is the thing doing the work." |
| 2:10-2:35 | Results table (card reach: fly 20/20, feedback cut 0/20, linear TD 20/20, MLP online TD 5/20, MLP supervised 13/20) | "Against standard learners on the same task: a tiny linear TD model matches the fly, and I will say so plainly. Matched-size neural networks trained online mostly fail, five and thirteen out of twenty, and they approach objects that were never paired with anything. The fly circuit learns online from five rewards with no backprop, and its loop is a real biological one." |
| 2:35-2:50 | Real robot dog clip walking to the target. TODO real robot run not recorded yet | "Here it is on the real robot, camera on its head, same circuit." |
| 2:50-3:00 | End card: repo, "real fly circuit, self-reward, online, no backprop" | "Real connectome, self-reward, running a robot." |

Fallback if the real robot or room clip is not ready: use `demo_show.html` (3D replay, `?record=1` for a clean autoplay) for the walk-through shots, and say plainly that it is simulation. Narration on the table totals about 370 words; trim the 1:50 or 2:10 lines first if timing runs over.
