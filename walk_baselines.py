"""Headless multi-seed benchmark of the walk story: the fly brain vs the comparison learners.

It runs demo_live.py's own story engine (demo_live.Engine: same training, rooms, layouts, put-down
poses, test order, scoring radius and comparison handling) with no HTTP server and no pacing, so every
number here is what the live page would show for that seed. Nothing in demo_live.py / roam_sim.py is
changed; this file only subclasses Engine (no sim thread, no streaming, no PNG encoding).

    python3 walk_baselines.py                          # synthetic wiring, 10 seeds, cut,mlp,lineartd, lockstep
    python3 walk_baselines.py --real --seeds 5         # FlyWire v783 wiring
    python3 walk_baselines.py --own-body               # also: each learner walks the WHOLE story on its own body
    python3 walk_baselines.py --kinds mlp,lineartd --seeds 3
    python3 walk_baselines.py --report-only            # rebuild the table from the saved runs

TWO MODES
  lockstep  (= demo_live --compare <kind>): one run per (seed, kind). The fly walks; the comparison
            learner gets the SAME views, glance order and sugar (it learns from the FLY's walk), its
            baseline value scale is frozen at the end of reward training so its apple value equals the
            fly's, then in each test it walks the same layout on its own twin body with learning off.
            The fly's results must be identical across kinds for the same seed (checked and reported).
  own-body  each learner drives its OWN body through the whole story after reward training: its own
            walking decides what it sees and eats. Reward training is behaviour-independent (fixed
            photos), so it is still run in lockstep with the fly (needed for the baselines' value
            calibration); right after it, the learner becomes the brain that steers and the fly is
            dropped. "cut" is the steering brain from the start. Same seed = same experimenter
            (layouts, put-down poses, test order, sides); the loop's own randomness then diverges
            with behaviour, as it must.

MEASURE (per test): did the dog reach the target group first, the other group first, or neither
within 150 ticks (demo_live's hit test). Headline = bowl with an orange vs a cup. Control box_vs_cup:
the box was seen unrewarded, so reaching either object is a false approach.

Raw per-run records are appended to walk_baselines_runs.jsonl (resumable: finished runs are skipped);
the tables go to walk_baselines_results.md.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

import demo_live as D
import roam_sim as R

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "walk_baselines_runs.jsonl")
OUT_MD = os.path.join(HERE, "walk_baselines_results.md")
TEST_ORDER = ["headline", "orange_vs_cup", "bowl_vs_cup", "mat_vs_cup", "apple_vs_cup",
              "orange_in_bowl_vs_orange_in_cup", "box_vs_cup"]
LEARNERS = ["fly", "cut", "mlp", "lineartd"]

# Frames are never sent anywhere here: skip the PNG encoding (it does not touch the simulation).
D.png_b64 = lambda img: ""


class HeadlessEngine(D.Engine):
    """demo_live.Engine without its sim thread, streaming or pacing. run() plays one whole story."""

    def __init__(self, wiring, seed, compare=None, own_body=False):
        self.own_body = own_body
        super().__init__(wiring, tps=0, seed=seed, compare=compare)   # its thread runs the no-op below

    def _thread(self):
        return

    def _send(self, kind, data):
        return

    def _new_run(self):
        super()._new_run()
        self.cmp_dop = [0.0, 0.0]
        self.train_sugar = None
        self.steering = "fly"
        if self.own_body and self.cmp_kind == "cut":       # the loop-cut brain steers from the start
            self.brain = self.twin.b
            self.twin = D.Twin(self.brain, None)
            self.steering = "cut"

    def _frame(self, *a):
        super()._frame(*a)
        c = self.last.get("cmp") if self.last else None
        if c and c.get("di") is not None:
            self.cmp_dop[0] += c["di"]
            self.cmp_dop[1] += c["ds"]

    def _end_values(self, stage):
        super()._end_values(stage)
        if stage != "train":
            return
        self.train_sugar = self.stats.sugar
        if self.own_body and isinstance(self.twin.b, D.NetLearner):
            b = self.twin.b                    # calibrated by _story just before this call
            step = b.step

            def step_with_dop(x, sugar=0.0, pain=0.0, learn=True):
                # brain_loop reads dopamine fields; a TD learner has only the innate reward
                return {**step(x, sugar=sugar, pain=pain, learn=learn),
                        "dopamine_innate": float(sugar), "dopamine_self": 0.0}
            b.step = step_with_dop
            self.brain = b
            self.twin = D.Twin(b, None)
            self.steering = self.cmp_kind
            self.cmp_kind = None

    def run(self):
        self._new_run()
        self._story()
        done = next(m for m in reversed(self.marks) if m["kind"] == "done")
        return done


def one_run(wiring, seed, kind, own_body):
    t0 = time.time()
    eng = HeadlessEngine(wiring, seed, compare=kind, own_body=own_body)
    done = eng.run()
    st = eng.stats
    walk_sugar = st.sugar - (eng.train_sugar or 0)
    fly_like = {"tests": done["tests"], "v": dict(zip(eng.names, eng._values(eng.brain))),
                "walk_sugar": int(walk_sugar), "self_frac": done["self_frac"], "check_reached": done["check_reached"]}
    import baselines as B
    rec = {"wiring": wiring.source, "seed": seed, "kind": kind, "mode": "own" if own_body else "lockstep",
           "lr": {"mlp": B.CHOSEN_LR["MLPTD"], "lineartd": B.CHOSEN_LR["LinearTD"]}.get(kind),
           "control_kinds": getattr(eng, "control_kinds", {"box_vs_cup": "negative"}),
           "ticks": eng.tick, "secs": round(time.time() - t0, 1), "route": eng.route,
           "test_order": [t[0] for t in eng.tests]}
    if own_body:
        rec["learner"] = {eng.steering: fly_like}
        if eng.steering in ("mlp", "lineartd"):
            rec["learner"][eng.steering]["self_frac"] = None
    else:
        cd = done["cmp"]
        tot = sum(eng.cmp_dop)
        rec["learner"] = {
            "fly": fly_like,
            kind: {"tests": cd["tests"], "v": dict(zip(eng.names, cd["v"])),
                   "walk_sugar": None,                      # it ate what the fly ate (fly's walk)
                   "self_frac": (round(eng.cmp_dop[1] / tot, 4) if tot > 0 else 0.0) if kind == "cut" else None,
                   "check_reached": None}}
        cal = next((m for m in eng.marks if m["kind"] == "calibrate"), None)
        if cal:
            rec["calibrate"] = {k: cal[k] for k in ("fly_apple", "raw_apple", "scale")}
    return rec


# ------------------------------------------------------------------------------------- reporting
def load(path=RAW):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def wiring_label(src):
    return "real (FlyWire v783)" if "FlyWire" in src or "783" in src else f"synthetic ({src})"


def table(recs, src, seeds):
    """Markdown for one wiring. seeds: the seed list asked for (rows show how many are present)."""
    out = []
    R_ = [r for r in recs if r["wiring"] == src and r["seed"] in seeds]
    lock = [r for r in R_ if r["mode"] == "lockstep"]
    own = [r for r in R_ if r["mode"] == "own"]

    # fly: one result per seed (identical across kinds -- checked)
    fly, mism = {}, []
    for r in lock:
        f = r["learner"]["fly"]
        if r["seed"] in fly and fly[r["seed"]]["tests"] != f["tests"]:
            mism.append((r["seed"], r["kind"]))
        fly.setdefault(r["seed"], f)
    per = {"fly": list(fly.values())}
    for k in LEARNERS[1:]:
        per[k] = [r["learner"][k] for r in lock if r["kind"] == k]
    perown = {k: [r["learner"][k] for r in own if k in r["learner"]] for k in LEARNERS}
    perown["fly"] = per["fly"]       # the fly always walks its own body

    def block(title, groups, note):
        cols = [k for k in LEARNERS if groups.get(k)]
        if not cols or not any(groups[k] for k in cols[1:]):
            return
        out.append(f"\n**{title}**  {note}\n")
        out.append("| test | " + " | ".join(f"{k} (N={len(groups[k])})" for k in cols) + " |")
        out.append("|---|" + "---|" * len(cols))
        ck = next((r["control_kinds"] for r in R_ if "control_kinds" in r), {"box_vs_cup": "negative"})
        main = [t for t in TEST_ORDER if t not in ck]
        for t in main + [t for t in TEST_ORDER if ck.get(t) == "positive"]:
            cells = []
            for k in cols:
                rs = [g["tests"].get(t) for g in groups[k]]
                cells.append(f"{sum(x == 'target' for x in rs)}/{len(rs)} (other {sum(x == 'other' for x in rs)})")
            lab = " (HEADLINE)" if t == "headline" else (" (positive control)" if ck.get(t) == "positive" else "")
            out.append(f"| {t}{lab} | " + " | ".join(cells) + " |")
        for t in [t for t in TEST_ORDER if ck.get(t) == "negative"]:
            cells = []
            for k in cols:
                rs = [g["tests"].get(t) for g in groups[k]]
                cells.append(f"box {sum(x == 'target' for x in rs)}, cup {sum(x == 'other' for x in rs)} "
                             f"-> {sum(x is not None for x in rs)}/{len(rs)}")
            out.append(f"| {t} (negative control): false approaches, lower is better | " + " | ".join(cells) + " |")
        cells = []
        for k in cols:
            p = [sum(g["tests"].get(t) == "target" for t in main) for g in groups[k]]
            cells.append(f"{np.mean(p):.2f} / {len(main)}")
        out.append("| mean non-control tests passed | " + " | ".join(cells) + " |")
        cells = []
        for k in cols:
            s = [g["walk_sugar"] for g in groups[k] if g["walk_sugar"] is not None]
            cells.append(f"{np.mean(s):.1f}" if s else "= fly's")
        out.append("| fruit eaten while walking (mean) | " + " | ".join(cells) + " |")
        cells = []
        for k in cols:
            s = [g["self_frac"] for g in groups[k] if g["self_frac"] is not None]
            cells.append(f"{np.mean(s):.2f}" if s else "n/a")
        out.append("| share of dopamine from itself (mean) | " + " | ".join(cells) + " |")
        out.append("\nFinal values (mean over seeds; object seen alone at 0.5 m; fly units, baselines scaled so "
                   "post-training apple = fly's):\n")
        names = list(groups[cols[0]][0]["v"])
        out.append("| learner | " + " | ".join(names) + " |")
        out.append("|---|" + "---|" * len(names))
        for k in cols:
            out.append(f"| {k} | " + " | ".join(f"{np.mean([g['v'][n] for g in groups[k]]):.3f}" for n in names) + " |")

    out.append(f"\n### Wiring: {wiring_label(src)}  (seeds {min(seeds)}..{max(seeds)})\n")
    out.append("Cell = reached target first / N seeds (other = reached the other object first; the rest reached "
               "neither in 150 ticks).")
    block("Lockstep (as on the live page): comparison learner learns from the FLY's walk, then walks each test "
          "on its own twin body (copy of the fly's body at the put-down, own value peak for the steering floor).",
          per, "")
    block("Own body: each learner walks the whole story itself (after the shared reward training).", perown,
          "fly column = the fly's own run (same seeds).")
    seeds_by_kind = {k: sorted(r["seed"] for r in lock if r["kind"] == k) for k in LEARNERS[1:]}
    n_k = sum(1 for k in seeds_by_kind if seeds_by_kind[k])
    out.append(f"\nFly determinism check: fly results compared across the {n_k} lockstep comparison runs per seed: "
               + ("identical for every seed." if not mism else f"MISMATCH at {mism}."))
    secs = [r["secs"] for r in R_]
    if secs:
        out.append(f"Runs: {len(R_)}, {np.mean(secs):.0f} s per run on average ({sum(secs) / 60:.0f} min total).")
    return "\n".join(out), mism


LR_RAW = os.path.join(HERE, "walk_baselines_lrcheck.jsonl")
LR_GRID = {"lineartd": [0.03, 0.1, 0.3], "mlp": [1e-4, 1e-3, 1e-2]}
B_NAME = {"lineartd": "LinearTD", "mlp": "MLPTD"}


def lr_score(t, ck):
    """non-control passes + positive control - negative-control false approaches"""
    main = [x for x in TEST_ORDER if x not in ck]
    return (sum(t.get(x) == "target" for x in main) + sum(t.get(x) == "target" for x in ck if ck[x] == "positive")
            - sum(t.get(x) is not None for x in ck if ck[x] == "negative"))


def lr_md(recs):
    if not recs:
        return ""
    out = ["\n## Learning-rate check on the walk story (lockstep, seeds disjoint from the table's)\n",
           "Score per run = non-control tests passed + positive control passed - negative-control false approaches "
           "(max 6). Gamma fixed at baselines.GAMMA = 0.7 (not swept).\n",
           "| wiring | learner | lr | seeds | score per seed | mean | headline | final apple / orange / bowl / cup |",
           "|---|---|---|---|---|---|---|---|"]
    for r0 in sorted({(r["wiring"], r["kind"], r["lr"]) for r in recs}):
        rs = [r for r in recs if (r["wiring"], r["kind"], r["lr"]) == r0]
        sc = [lr_score(r["learner"][r0[1]]["tests"], r["control_kinds"]) for r in rs]
        v = [r["learner"][r0[1]]["v"] for r in rs]
        vv = " / ".join(f"{np.mean([x[n] for x in v]):.2f}" for n in ("apple", "orange", "bowl", "cup"))
        hl = sum(r["learner"][r0[1]]["tests"].get("headline") == "target" for r in rs)
        out.append(f"| {wiring_label(r0[0])} | {r0[1]} | {r0[2]:g} | {sorted(r['seed'] for r in rs)} | {sc} | "
                   f"{np.mean(sc):.1f} | {hl}/{len(rs)} | {vv} |")
    return "\n".join(out)


def git_state():
    import subprocess
    try:
        head = subprocess.run(["git", "-C", HERE, "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", HERE, "status", "--short", "--", "demo_live.py", "roam_sim.py",
                                "baselines.py", "self_reward.py", "sim_arena.py"], capture_output=True, text=True).stdout.split()
        return head, [d for d in dirty if d.endswith(".py")]
    except Exception:
        return "?", []


READING = """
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
"""


def write_md(recs, want):
    """want: {wiring source: seed list}"""
    import baselines as B
    head, dirty = git_state()
    parts = ["# Walk story: fly brain vs standard baselines (walk_baselines.py)\n",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} on git HEAD `{head}`"
             + (f" with uncommitted changes in {', '.join(dirty)}" if dirty else "") + ". "
             "Hackathon scale: few seeds (N is given in every column header); read differences of 1 seed as noise.\n",
             "**Task (same for every learner):** demo_live.py's walk story, natural variant (eating fruit gives sugar; "
             "bowls/mats/cups never do), reward training on apple photos, four rooms, then 7 tests in the patio with "
             "learning off. **Measure:** which object the dog walks to first within 150 ticks (target / other / neither). "
             "Headline = bowl with an orange vs a cup. Controls are reported apart: apple_vs_cup (positive: the trained "
             "fruit), box_vs_cup (negative: reaching either object is a false approach).\n",
             "**Learners.** fly = mushroom-body model; its MBON->DAN feedback makes dopamine from its own predictions, "
             "i.e. the fly circuit implements TD-like bootstrapping with its own wiring and no backprop. "
             "cut = the same brain with that feedback removed (no bootstrapping). "
             "lineartd = baselines.LinearTD on the same 12-bin colour features (TD bootstrapping is itself "
             "self-generated reward, so this is the textbook version of what the fly does). "
             "mlp = baselines.MLPTD, online semi-gradient TD, hidden size matched to the fly's learnable KC->MBON "
             "synapse count, output layer zero-initialised (an untrained input reads 0). "
             f"Learning rates used: LinearTD {B.CHOSEN_LR['LinearTD']:g}, MLPTD {B.CHOSEN_LR['MLPTD']:g} "
             f"(checked on the walk story, see the LR section); gamma {B.GAMMA}. Baseline values are scaled so "
             "their post-training apple value equals the fly's (steering thresholds are in those units).\n",
             "**Mode.** Lockstep = what the live page shows: the comparison learner sees the fly's views, glance order "
             "and sugar (it learns from the FLY's walk; it never chooses what to look at), then walks every test itself. "
             "So this measures what each learner extracts from identical experience, not how well it explores. "
             "(walk_baselines.py --own-body runs each learner on its own body for the whole story; not run for this "
             "file.)\n"]
    for src, seeds in want.items():
        md, _ = table(recs, src, seeds)
        parts.append(md)
    parts.append(READING)
    parts.append(lr_md(load(LR_RAW)))
    with open(OUT_MD, "w") as f:
        f.write("\n".join(parts) + "\n")
    return "\n".join(parts)


def lr_check(wiring, seeds, kinds):
    import baselines as B
    done = {(r["wiring"], r["kind"], r["lr"], r["seed"]) for r in load(LR_RAW)}
    keep = dict(B.CHOSEN_LR)
    try:
        for k in kinds:
            for lr in LR_GRID.get(k, []):
                for seed in seeds:
                    if (wiring.source, k, lr, seed) in done:
                        continue
                    B.CHOSEN_LR[B_NAME[k]] = lr
                    rec = one_run(wiring, seed, k, False)
                    with open(LR_RAW, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(f"lr-check {k} lr={lr:g} seed {seed}: score "
                          f"{lr_score(rec['learner'][k]['tests'], rec['control_kinds'])} ({rec['secs']} s)", flush=True)
    finally:
        B.CHOSEN_LR.update(keep)
    print(lr_md(load(LR_RAW)))


# ------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--kinds", default="cut,mlp,lineartd")
    ap.add_argument("--own-body", action="store_true", help="also run the own-body mode")
    ap.add_argument("--own-only", action="store_true", help="only the own-body mode")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--lr-check", action="store_true", help="3 learning rates per baseline on the walk story, then exit")
    ap.add_argument("--lr-seeds", default="100,101")
    a = ap.parse_args()
    kinds = [k for k in a.kinds.split(",") if k]
    for k in kinds:
        D.cmp_kind(k)
    wiring = D.load_wiring(a.real)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    if a.lr_check:
        return lr_check(wiring, [int(x) for x in a.lr_seeds.split(",")], [k for k in kinds if k in LR_GRID])
    modes = (["lockstep"] if not a.own_only else []) + (["own"] if a.own_body or a.own_only else [])
    if not a.report_only:
        done_keys = {(r["wiring"], r["mode"], r["kind"], r["seed"]) for r in load()}
        t_all = time.time()
        for seed in seeds:
            for mode in modes:
                for k in kinds:
                    key = (wiring.source, mode, k, seed)
                    if key in done_keys:
                        continue
                    rec = one_run(wiring, seed, k, mode == "own")
                    with open(RAW, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    summ = {n: {t: (v["tests"].get(t) or "-")[:3] for t in TEST_ORDER} for n, v in rec["learner"].items()}
                    print(f"[{time.time() - t_all:7.0f}s] {wiring.source} seed {seed} {mode} {k}: "
                          f"{rec['ticks']} ticks {rec['secs']} s  {json.dumps(summ)}", flush=True)
    recs = load()
    want = {}
    for r in recs:
        want.setdefault(r["wiring"], set()).add(r["seed"])
    want = {s: sorted(v) for s, v in want.items()}
    print(write_md(recs, want))


if __name__ == "__main__":
    sys.exit(main())
