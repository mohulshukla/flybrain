---
name: hackathon-baseline-requirement
description: "Neuraffica hackathon submission requires a measure, our model's result, and a standard baseline's result on the same task"
metadata:
  node_type: memory
  type: project
  originSessionId: a51894ee-467e-4a45-b38e-2d9aa5ee6dd1
  modified: 2026-12-05T19:39:51.565Z
---

The Neuraffica hackathon submission form has a required field, "Baseline and numbers": "Your measure, your model's result and a standard baseline's result, on the same task." (User quoted this on 2026-12-05, the hackathon day; submission due 4:00 PM.)

**Why:** It is a required part of the submission, so the self-reward fly-brain project is incomplete without it.

**How to apply:** Every experiment for this project should produce three things on one task: a named measure (e.g. card-reach rate out of N, or value on the second-order cue), the fly-wiring model's number, and a *standard* baseline's number. My interpretation: the feedback-cut and rewired controls are ablations, not a standard baseline; a standard baseline means something like a matched-size dense MLP with online SGD or plain TD learning on the same features (PLAN.md lists the dense MLP).
