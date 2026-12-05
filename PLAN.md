# FlyBrain — Self-Rewarding Food-Hunting Robot (Neuraffica BioCompute Hackathon)

**Repo:** `https://github.com/mohulshukla/flybrain.git`  
**Hacking Window:** 11:00 AM – 4:00 PM (5 hours)  
**Submission:** ≤3-minute YouTube video by **4:00 PM sharp** (no exceptions)

---

## 1. Core Idea

Build a **two-part fruit-fly-connectome system** running on a **Petoi Bittle X** + **Seeed camera** where the fly:
1. Learns what **food** looks like (anchored to an innate sugar-reward pathway from the connectome),
2. Uses its own **Mushroom Body feedback loop (`MBON → DAN` dopamine)** to **predict its own reward**, and
3. Is **entirely driven by maximizing that reward signal**—taking whatever physical action is necessary to hunt and reach it.

**Why this is genuinely interesting (including reward hacking):**
- **No external LLM / VLM reward model:** The fly's own sparse wiring *is* the reward predictor and critic.
- **Second-order conditioning (self-reward chains):** Once the fly learns Food = reward, any cue paired with Food (e.g., a blue card) starts triggering dopamine *by itself*, which can then teach a 2nd/3rd cue with zero real reward.
- **Emergent reward hacking / wireheading:** Because predicted value feeds back into dopamine (`d = r_innate + β·V - V_prev`), turning up `β` or disabling usage-aware gating lets us test *when the robot starts hacking its own reward* (e.g., staring at a proxy cue or looping to pump `V` instead of actually hunting food) vs. staying grounded.

---

## 2. The 3 Hackathon Rules (Non-Negotiable)

1. **The brain has to matter:** Real *Drosophila* Mushroom Body connectome wiring (`PN → Kenyon Cells (KC) → MBON`, plus `MBON → DAN` feedback) extracted from the FlyWire dataset must structurally shape the model.
2. **Compare against baselines & show real numbers:** Benchmark **Real Fly Wiring** against:
   - **Shuffled / Rewired Connectome** (same parameter count & degree distribution, scrambled edges)
   - **Feedback-Cut Control** (no `MBON → DAN` self-reward loop)
   - **No Usage Gate / High-`β` Control** (demonstrates forgetting or reward hacking)
   - **Standard Dense MLP Baseline** (online SGD, matched size)
3. **Run it on real hardware:** Closed-loop on **Petoi Bittle X** + **Seeed camera** (fallback: laptop webcam if camera streaming stalls), with a **≤3-minute YouTube video** submitted by 4:00 PM.

---

## 3. System Architecture (Two-Part Loop)

### Part 1: Innate Reward Anchor (Fixed Connectome Pathway)
- **Food / Sugar signal (`r_innate = +1.0`):** Triggered when the camera sees the target "food" (e.g., yellow banana / green patch) up close, or via manual/IMU reward tap during initial conditioning.
- **Optional Punishment (`r_innate = -1.0`):** Bump / hard IMU tap fires the pain (`PPL1`) pathway.
- Nothing in Part 1 is learned—it is the biological anchor so pure self-reward doesn't immediately collapse into calling everything rewarding.

### Part 2: Self-Rewarding Mushroom Body Critic (Local Plasticity, Zero Backprop)
- **Visual input (`x`):** Lightweight color/patch histogram from the Seeed camera (11–12 FPS, distinct colors so no heavy vision backbone is needed).
- **Sparse expansion + APL inhibition:**
  ```python
  k = topk(W_pn_kc @ x, frac=0.05)          # Real PN -> KC connectome matrix, top 5% active
  V = w @ k                                 # MBON predicted value
  d = r_innate + beta * V - V_prev          # DAN dopamine TD prediction error (self-reward!)
  w += lr * d * k_prev * gate(usage)        # Local update only on active cells, protected by usage gate
  ```
- **Usage-aware gate (`gate(usage)`):** Tracks per-Kenyon-cell usage so consolidated memories resist overwriting while novel cues stay plastic.

### Part 3: Goal-Driven Action Policy ("Whatever Action Necessary")
- **Active hunting (gradient climbing, no slow RL needed):**
  - Compare predicted value `V` across left / center / right visual fields (or glance left/right).
  - Turn and walk toward the highest `V`; accelerate/approach when `V` rises; wander/search when `V ≈ 0`.
  - *(Stretch)* If an obstacle blocks the food, explore alternate headings until `V` increases again.

---

## 4. Experiments & Numbers to Capture

### Experiment A: Food-Hunting & Multi-Hop Self-Reward Chain
1. **Condition Food:** Show the dog the food target (e.g., green/yellow object) with innate reward → dog hunts it.
2. **1st-Order Cue:** Place **Blue card** next to Food → Blue acquires self-reward value.
3. **Remove Food:** Verify the dog still hunts **Blue** on its own.
4. **2nd-Order Cue (Pure Self-Reward):** Place **Red card** next to Blue *with zero innate reward* → test if Red gains value purely from the fly's own `MBON → DAN` feedback.
5. **Repeat** on **Shuffled Wiring**, **Feedback-Cut**, and **Dense MLP**.

### Experiment B: Reward Hacking / Wireheading Test
- Sweep feedback gain `β` (e.g., `0.5 → 0.9 → 1.1`) and toggle `gate(usage)` ON/OFF.
- Observe & film whether the robot:
  - **Stays grounded** (hunts real food & valid cues),
  - **Forgets** earlier cues (usage gate off), or
  - **Reward-hacks / wireheads** (locks onto a proxy or oscillates to keep triggering its own dopamine loop).

### Metrics Table (For the Video & Slides)
- Value retention across chain depth (**Food → Cue 1 → Cue 2 → Unseen**)
- Physical hunt success rate on Bittle X
- Inference latency (`ms/frame`) & weights touched per step
- Reward-hacking / collapse rate under high `β` or missing gate

---

## 5. 5-Hour Execution Schedule (11:00 AM – 4:00 PM)

- **11:00 – 11:45 | Setup & Hardware Hello-World**
  - Grab **Petoi Bittle X** + **Seeed camera** + power bank.
  - Get the **852 MB FlyWire data file** from organizers' USB stick (kit only ships compass/escape/pursuit, not Mushroom Body).
  - Verify Python serial control (`kbalance`, forward/left/right walk) and camera frame streaming.
- **11:45 – 1:00 | Real Connectome Extraction + Offline Verification**
  - Extract real `PN → KC → MBON → DAN` connectivity from FlyWire.
  - Sanity-check neuron counts and run the offline benchmark (`Real` vs. `Shuffled` vs. `Feedback-Cut` vs. `No-Gate` vs. `MLP`).
- **1:00 – 2:15 | Closed-Loop Food Hunting on Real Bittle X**
  - Hook camera frames → Mushroom Body critic → Bittle steering.
  - Run the live Food → Blue → Red hunting sequence on the floor.
- **2:15 – 3:00 | Controls, Reward-Hacking Test & Plots**
  - Run live comparison trials (Real vs. Shuffled vs. MLP) + high-`β` reward-hacking test.
  - Generate clean bar charts + live dopamine/value plot.
- **3:00 – 3:45 | Film & Edit ≤3-Min YouTube Video**
  - Show: (1) 20s problem + fly circuit diagram, (2) live robot hunting food & chained cues, (3) reward-hacking clip, (4) benchmark numbers.
- **3:45 – 4:00 | Upload & Submit**
  - Upload to YouTube and submit link before **4:00 PM**.
