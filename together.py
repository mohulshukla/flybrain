"""Learning from things seen TOGETHER, automatically (no trial markers, no ordering).

The earlier protocol showed objects one after another ("bowl, then apple"). Here two objects
simply sit in the same camera frame, like a banana in a fruit basket, and the brain watches
frame after frame via SelfRewardBrain.see(): it glances between the things in view, so
whatever is seen alongside something it likes gains value.

Stages (the dog is picked up and put down between stages):
  1. apple alone, with sugar           -- the only reward from us
  2. apple and bowl in the same frame  -- no reward
  3. bowl and card in the same frame   -- no apple, no reward
  4. box alone                         -- control
  5. test: card vs a never-seen cup, dog steers by value (sim_arena.steer)

    python3 together.py                      # synthetic wiring
    kit/.venv/bin/python together.py --real  # real FlyWire wiring
"""
from __future__ import annotations

import argparse

import numpy as np

import sim_arena as sa
from self_reward import SelfRewardBrain, control, real_wiring, synthetic_wiring


def scene(arena, names, rng, dist=0.6, spread=0.25):
    """Put 1 or 2 objects in front of the dog (random sides, small jitter) and render."""
    arena.objects = []
    arena.pose(0.0, 0.0, np.pi / 2)
    xs = [0.0] if len(names) == 1 else list(rng.permutation([-spread, spread]))
    for n, x in zip(names, xs):
        arena.add(n, x + rng.uniform(-0.04, 0.04), dist + rng.uniform(-0.08, 0.08))
    return arena.render()


def run_together(wiring=None, seed=0, frames=12, sugar_frames=5, make_brain=None, on_event=None):
    rng = np.random.default_rng(seed)
    arena = sa.Arena(seed=seed)
    brain = make_brain(sa.N_BINS, seed) if make_brain else SelfRewardBrain(wiring, sa.N_BINS, seed=seed)
    emit = on_event or (lambda e: None)
    trace = []

    def values():
        return {n: float(brain.value(sa.features_lcr_centre(arena, n))) for n in sa.COLOURS}

    def stage(name, names, n, sugar=0.0):
        for _ in range(n):
            img = scene(arena, names, rng)
            outs = brain.see(sa.features_lcr(img), sugar=sugar, rng=rng)
            trace.extend((name, o["dopamine_innate"], o["dopamine_self"]) for o in outs)
            emit({"kind": "frame", "stage": name, "names": names, "sugar": sugar, "img": img,
                  "objects": [(o.name, o.x, o.y) for o in arena.objects], "outs": outs})
        brain.end_episode()  # dog is picked up: nothing follows
        v = values()
        emit({"kind": "stage_end", "stage": name, "values": v})
        return v

    hist = {"before": values()}
    hist["apple+sugar"] = stage("apple+sugar", ["apple"], sugar_frames, sugar=1.0)
    hist["apple+bowl"] = stage("apple+bowl", ["apple", "bowl"], frames)
    hist["bowl+card"] = stage("bowl+card", ["bowl", "card"], frames)
    hist["box"] = stage("box", ["box"], frames)
    side = 1 if seed % 2 == 0 else -1
    return {"values": hist["box"], "history": hist, "trace": trace,
            "card_test": sa._test(brain, arena, "card", "cup", side, emit=emit, label="card_vs_cup"),
            "box_test": sa._test(brain, arena, "box", "cup", -side, emit=emit, label="box_vs_cup")}


def summarise(label, wiring, seeds):
    rs = [run_together(wiring, seed=s) for s in range(seeds)]
    names = list(sa.COLOURS)
    for st in ["apple+sugar", "apple+bowl", "bowl+card", "box"]:
        v = {n: np.mean([r["history"][st][n] for r in rs]) for n in names}
        print(f"{label:<14}{'after ' + st:<20}" + "".join(f"{v[n]:>8.3f}" for n in names))
    reach = sum(r["card_test"]["reached"] for r in rs)
    wrong = sum(r["card_test"]["approached_other"] for r in rs)
    fa = sum(r["box_test"]["reached"] or r["box_test"]["approached_other"] for r in rs)
    print(f"{label:<14}card reached {reach}/{seeds}, went to cup {wrong}/{seeds}, "
          f"box-test approaches {fa}/{seeds}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    w = real_wiring() if a.real else synthetic_wiring()
    print(f"wiring: {w.source}; objects seen TOGETHER in one frame, automatic glances\n")
    print(f"{'':<34}" + "".join(f"{n:>8}" for n in sa.COLOURS))
    summarise("self-reward", w, a.seeds)
    summarise("feedback cut", control(w, "no_feedback"), a.seeds)
