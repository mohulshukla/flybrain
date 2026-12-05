---
name: eyes-descriptor-sim-vs-real
description: Open issue to watch on the robot — object descriptor (cnn vs colour hybrid) behaves differently in sim and on real photos
metadata:
  node_type: memory
  type: project
  originSessionId: a51894ee-467e-4a45-b38e-2d9aa5ee6dd1
  modified: 2026-12-05T21:45:29.636Z
---

Open issue flagged 2026-12-05 (hackathon day), to focus on when testing on the real robot/camera.

The fly brain needs a description of each object mask. Three options exist behind `--desc cnn|hybrid|color` (live_demo.py, real_body.py, photo_sim.py):
- In the photo-sprite sim, the colour/texture hybrid keeps never-rewarded objects low after apple training (cup ~0.04 vs apple ~0.54); pure CNN (MobileNetV3) leaks (cup ~0.30).
- On composed real photos (orange/muffin/croissant) it is the opposite: hybrid gives value to everything (cup ~0.62 after orange reward); pure CNN keeps them low (~0.10) and links orange→muffin→croissant modestly.
- So sim and real camera currently prefer different descriptors; nothing had been tested on a live camera at the time.

**Why:** the user wants the same eyes in sim and on the robot to shrink the sim-to-real gap. User's view (2026-12-05): thinks it should work, will judge when tested on the robot.

**How to apply:** when doing robot/webcam tests, compare `--desc cnn` and `--desc hybrid` early, check never-paired objects stay low after reward, and report which one holds up before relying on either. Related: [[hackathon-baseline-requirement]].
