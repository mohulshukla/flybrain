"""Standard ML baselines for the self-rewarding fly-brain task (numpy only, online, no replay).

    python3 baselines.py                 # 20 seeds, fly vs LinearTD / MLPTD / MLPSupervised
    python3 baselines.py --seeds 10
    python3 baselines.py --sweep         # re-run the learning-rate sweep (seeds 100+, disjoint)
    python3 baselines.py --real          # fly rows use self_reward.real_wiring()

Value scale (scale-free, same rule for every baseline): the Probe wrapper notes the learner's raw
prediction on the sugar-paired views at the first no-sugar step (= right after the 5 sugar trials),
freezes scale = FLY_POST / max(raw_apple, MIN_DIV), and displays scale * raw from then on. FLY_POST
is the fly model's measured post-teach apple value (not hard-coded). Fly rows are unscaled.
Learning rates are the only thing tuned (per learner, on seeds disjoint from the reported ones).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import sim_arena
from self_reward import SelfRewardBrain, control, synthetic_wiring

GAMMA = 0.7          # TD discount. Not the fly's beta: the synthetic wiring has beta 0.7 but the real
                     # (FlyWire) wiring uses beta 1.5 (about half the value kept per hop). Kept at 0.7 (not swept).
MIN_DIV = 0.01      # divisor clip for the calibration (raw prediction units, reward = 1.0)
SWEEP_SEEDS = list(range(100, 110))  # disjoint from reporting seeds 0..N-1 (N<=100)

# chosen by the sweep below (see `sweep()`); re-run `--sweep` to regenerate
# swept on the OLD flashcard arena task (sim_arena.run_protocol); baselines.py's own CLI uses these
FLASHCARD_LR = {"LinearTD": 0.1, "LinearTDCount": 0.5, "MLPTD": 0.0001, "MLPSupervised": 0.02}
# used by demo_live.NetLearner (the walk story). Picked by walk_baselines.py --real --lr-check (3 values each,
# seeds 100-103, disjoint from the reported seeds): LinearTD 0.03/0.1/0.3 -> mean score 3.0/3.0/3.25;
# MLPTD 1e-4/1e-3/1e-2 -> 3.25/3.25/3.0 (tie broken by headline 4/4 vs 3/4 and lower seed variance -> 1e-3).
CHOSEN_LR = {**FLASHCARD_LR, "LinearTD": 0.3, "MLPTD": 0.001}
SWEEP_GRID = {
    "LinearTD": [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0],
    "LinearTDCount": [0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1.0],
    "MLPTD": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05],
    "MLPSupervised": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05],
}


# ------------------------------------------------------------------------------ learners
class LinearTD:
    """V(x) = w.x, TD(0): w += lr * (r + gamma V(x') - V(x)) x  (semi-gradient)."""
    pending_attr = "prev"

    def __init__(self, n_bins, seed=0, lr=0.3, gamma=GAMMA):
        self.w = np.zeros(n_bins)
        self.lr, self.gamma = lr, gamma
        self.prev = None  # (x, sugar) of the previous view

    def params(self):
        return [self.w]

    def _pred(self, x):
        return float(self.w @ np.asarray(x, float))

    def value(self, x):
        return self._pred(x)  # raw; the Probe wrapper calibrates

    def _update(self, x, r, nxt):
        target = r + (self.gamma * self._pred(nxt) if nxt is not None else 0.0)
        self.w += self.lr * (target - self._pred(x)) * x

    def step(self, x, sugar=0.0):
        x = np.asarray(x, float)
        if self.prev is not None:
            self._update(self.prev[0], self.prev[1], x)
        self.prev = (x, float(sugar))
        return {}

    def end_episode(self):
        if self.prev is not None:
            self._update(self.prev[0], self.prev[1], None)
        self.prev = None


class LinearTDCount(LinearTD):
    """LinearTD with a per-feature decaying step: lr / (1 + visits of that feature)."""

    def __init__(self, n_bins, seed=0, lr=0.3, gamma=GAMMA):
        super().__init__(n_bins, seed, lr, gamma)
        self.n = np.zeros(n_bins)

    def _update(self, x, r, nxt):
        target = r + (self.gamma * self._pred(nxt) if nxt is not None else 0.0)
        self.w += self.lr / (1.0 + self.n) * (target - self._pred(x)) * x
        self.n += (x > 0)


class MLPTD:
    """x -> ReLU(W1 x + b1) -> w2.h + b2, trained by online semi-gradient TD(0) SGD."""
    pending_attr = "prev"

    def __init__(self, n_bins, seed=0, lr=0.003, hidden=1285, gamma=GAMMA):
        g = np.random.default_rng(10_000 + seed)
        self.W1 = g.normal(0, np.sqrt(2.0 / n_bins), (hidden, n_bins))
        self.b1 = np.zeros(hidden)
        self.w2 = np.zeros(hidden)   # zero output layer: an untrained input reads exactly 0, so the value
                                     # calibration never scales random-init outputs into fake values
        self.b2 = np.zeros(1)
        self.lr, self.gamma = lr, gamma
        self.prev = None

    def params(self):
        return [self.W1, self.b1, self.w2, self.b2]

    def _fwd(self, x):
        a = self.W1 @ x + self.b1
        h = np.maximum(a, 0.0)
        return float(self.w2 @ h + self.b2[0]), a, h

    def _pred(self, x):
        return self._fwd(np.asarray(x, float))[0]

    def value(self, x):
        return self._pred(x)  # raw; the Probe wrapper calibrates

    def _sgd(self, x, target):
        v, a, h = self._fwd(x)
        err = target - v  # semi-gradient: target treated as constant
        ga = (a > 0) * self.w2
        self.W1 += self.lr * err * np.outer(ga, x)
        self.b1 += self.lr * err * ga
        self.w2 += self.lr * err * h
        self.b2 += self.lr * err

    def _update(self, x, r, nxt):
        target = r + (self.gamma * self._pred(nxt) if nxt is not None else 0.0)
        self._sgd(x, target)

    def step(self, x, sugar=0.0):
        x = np.asarray(x, float)
        if self.prev is not None:
            self._update(self.prev[0], self.prev[1], x)
        self.prev = (x, float(sugar))
        return {}

    def end_episode(self):
        if self.prev is not None:
            self._update(self.prev[0], self.prev[1], None)
        self.prev = None


class MLPSupervised(MLPTD):
    """Same MLP, trained only to predict the immediate sugar (no bootstrapping)."""
    pending_attr = None  # updates on every view

    def step(self, x, sugar=0.0):
        self._sgd(np.asarray(x, float), float(sugar))
        return {}

    def end_episode(self):
        pass


def n_params(obj):
    return int(sum(p.size for p in obj.params()))


def fly_params(wiring, n_bins=sim_arena.N_BINS):
    """Learnable synapses of the fly model = real KC->MBON synapses (the mask)."""
    return int((wiring.mbon_kc > 0).sum())


def match_hidden(target, n_bins=sim_arena.N_BINS):
    """Hidden size H so that (n_bins+1)*H + H + 1 ~= target."""
    return max(1, int(round((target - 1) / (n_bins + 2))))


# ------------------------------------------------------------------------------ probes
class Probe:
    """Wraps a learner; counts how many weight entries each learning update really modifies
    (diff of the parameter arrays before/after), and exposes end events' values."""

    def __init__(self, brain, kind, fly_post=None):
        self.b, self.kind = brain, kind
        self.changes = []
        self.fly_post = fly_post  # None -> no calibration (fly rows)
        self.scale, self.sugar_xs, self.raw_apple = 1.0, [], None

    def _snap(self):
        return [p.copy() for p in (self.b.params() if self.kind != "fly" else [self.b.G])]

    def _cur(self):
        return self.b.params() if self.kind != "fly" else [self.b.G]

    def _pending(self):
        if self.kind == "sup":
            return True
        return self.b.prev is not None

    def _wrap(self, fn, *a, **k):
        pend = self._pending()
        before = self._snap()
        out = fn(*a, **k)
        if pend:
            self.changes.append(sum(int((p != q).sum()) for p, q in zip(before, self._cur())))
        return out

    def _calibrate(self, x, sugar):
        if self.fly_post is None or self.raw_apple is not None:
            return
        if sugar > 0:
            self.sugar_xs.append(np.asarray(x, float).copy())
        elif self.sugar_xs:  # first no-sugar step: the 5 sugar trials are done
            self.raw_apple = float(np.mean([self.b.value(v) for v in self.sugar_xs]))
            self.scale = self.fly_post / max(self.raw_apple, MIN_DIV)

    def step(self, x, sugar=0.0):
        self._calibrate(x, sugar)
        if self.kind == "sup":  # supervised: every step is an update
            return self._wrap(self.b.step, x, sugar=sugar)
        pend = self._pending()
        before = self._snap()
        out = self.b.step(x, sugar=sugar)
        if pend:
            self.changes.append(sum(int((p != q).sum()) for p, q in zip(before, self._cur())))
        return out

    def end_episode(self):
        if self.kind == "sup":
            return self.b.end_episode()
        return self._wrap(self.b.end_episode)

    def value(self, x):
        return self.scale * self.b.value(x)


# ------------------------------------------------------------------------------ runner
def run_one(learner, wiring, seed, lr=None, hidden=None, fly_post=None):
    """Run the protocol for one learner; returns result + extras."""
    holder = {}
    kind = "fly" if learner == "fly" else ("sup" if learner == "MLPSupervised" else "td")

    def make(n_bins, s):
        if kind == "fly":
            b = SelfRewardBrain(wiring, n_bins, seed=s)
        elif learner == "LinearTD":
            b = LinearTD(n_bins, s, lr=lr)
        elif learner == "LinearTDCount":
            b = LinearTDCount(n_bins, s, lr=lr)
        else:
            b = (MLPSupervised if kind == "sup" else MLPTD)(n_bins, s, lr=lr, hidden=hidden)
        holder["probe"] = Probe(b, kind, None if kind == "fly" else fly_post)
        holder["brain"] = b
        return holder["probe"]

    teach_apple = []  # raw (uncalibrated) apple value after each sugar trial

    def on_event(e):
        if e["kind"] == "end" and e["phase"] == "teach":
            teach_apple.append(e["values"]["apple"])

    res = sim_arena.run_protocol(None, seed=seed, make_brain=make, on_event=on_event)
    res["apple_after_teach"] = teach_apple[-1]  # raw: calibration starts after this
    res["apple_end_raw"] = res["values"]["apple"] / holder["probe"].scale
    res["changes"] = holder["probe"].changes
    res["n_params"] = fly_params(wiring) if kind == "fly" else n_params(holder["brain"])
    return res


def _summ(res, n):
    names = list(sim_arena.COLOURS)
    v = {k: float(np.mean([r["values"][k] for r in res])) for k in names}
    ap = max(v["apple"], 1e-9)
    return {
        "values": v,
        "card_reach": int(sum(r["card_test"]["reached"] for r in res)),
        "false_approach": int(sum(r["box_test"]["reached"] or r["box_test"]["approached_other"]
                                  for r in res)),
        "steps": float(np.mean([r["card_test"]["steps"] for r in res])),
        "n_params": res[0]["n_params"],
        "changed_per_step": float(np.mean([np.mean(r["changes"]) for r in res])),
        "apple_after_teach": float(np.mean([r["apple_after_teach"] for r in res])),  # raw
        "apple_end": float(np.mean([r["apple_end_raw"] for r in res])),              # raw
        "card_over_apple": v["card"] / ap,
        "margin_over_apple": (v["card"] - max(v["cup"], v["box"])) / ap,
    }


def measure_fly_post(wiring, seeds):
    """Fly model's mean apple value right after the 5 sugar trials (the calibration target)."""
    return float(np.mean([run_one("fly", wiring, s)["apple_after_teach"] for s in seeds]))


def sweep(fly_post, seeds=SWEEP_SEEDS, hidden=None, verbose=True):
    """Pick lr per learner: max card-vs-cup successes, tie-break fewest box-vs-cup false approaches,
    then largest mean (card - cup) value (last one only matters for all-zero ties)."""
    hidden = hidden or match_hidden(fly_params(synthetic_wiring()))
    chosen = {}
    for name, grid in SWEEP_GRID.items():
        best = None
        for lr in grid:
            res = [run_one(name, None, s, lr=lr, hidden=hidden, fly_post=fly_post) for s in seeds]
            ok = sum(r["card_test"]["reached"] for r in res)
            fa = sum(r["box_test"]["reached"] or r["box_test"]["approached_other"] for r in res)
            gap = float(np.mean([r["values"]["card"] - r["values"]["cup"] for r in res]))
            if verbose:
                print(f"  sweep {name:<14} lr={lr:<7} card {ok}/{len(seeds)}  false-approach "
                      f"{fa}/{len(seeds)}  card-cup={gap:+.3f}")
            key = (ok, -fa, gap)
            if best is None or key > best[0]:
                best = (key, lr)
        chosen[name] = best[1]
        if verbose:
            print(f"  -> {name}: lr={best[1]}")
    return chosen


def compare(wiring, seeds=20, lrs=None, hidden=None, fly_post=None):
    """Return table rows (list of dicts), one per learner. Baselines are calibrated to the fly's
    measured post-teach apple value (fly_post; measured on these seeds if not given)."""
    lrs = lrs or FLASHCARD_LR
    hidden = hidden or match_hidden(fly_params(wiring))
    ss = range(seeds)
    rows = []
    for label, w in [("fly (wiring)", wiring), ("fly no_feedback", control(wiring, "no_feedback")),
                     ("fly rewired", control(wiring, "rewired"))]:
        res = [run_one("fly", w, s) for s in ss]
        if fly_post is None:
            fly_post = float(np.mean([r["apple_after_teach"] for r in res]))
        rows.append({"learner": label, **_summ(res, seeds), "n_seeds": seeds})
    for name in ("LinearTD", "LinearTDCount", "MLPTD", "MLPSupervised"):
        res = [run_one(name, None, s, lr=lrs[name], hidden=hidden, fly_post=fly_post) for s in ss]
        rows.append({"learner": name, **_summ(res, seeds), "n_seeds": seeds, "lr": lrs[name],
                     "hidden": hidden if name.startswith("MLP") else None, "fly_post": fly_post})
    return rows


def print_table(rows):
    n = rows[0]["n_seeds"]
    names = list(sim_arena.COLOURS)
    print(f"{'learner':<16}" + "".join(f"{k:>7}" for k in names)
          + f"{'card':>8}{'falseApp':>9}{'steps':>7}{'params':>8}{'chg/step':>9}{'retain':>8}"
          + f"{'card/app':>9}{'margin/app':>11}")
    for r in rows:
        ret = r["apple_end"] / r["apple_after_teach"] if abs(r["apple_after_teach"]) > 1e-9 else float("nan")
        print(f"{r['learner']:<16}" + "".join(f"{r['values'][k]:>7.3f}" for k in names)
              + f"{r['card_reach']:>5}/{n}{r['false_approach']:>6}/{n}{r['steps']:>7.1f}"
              + f"{r['n_params']:>8d}{r['changed_per_step']:>9.1f}{ret:>8.2f}"
              + f"{r['card_over_apple']:>9.2f}{r['margin_over_apple']:>11.2f}")
    print("retain = apple value at end / right after the 5 sugar trials (raw, uncalibrated, mean over seeds)")
    print("card/app = card value / apple value at end; margin/app = (card - max(cup, box)) / apple at end")
    for r in rows:
        print(f"  {r['learner']:<16} raw apple after teach {r['apple_after_teach']:.3f} -> end {r['apple_end']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--real", action="store_true", help="fly rows use self_reward.real_wiring()")
    ap.add_argument("--sweep", action="store_true", help="re-run lr sweep and use its choices")
    a = ap.parse_args()
    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
        except Exception as e:
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}")
    else:
        wiring = synthetic_wiring()
    t0 = time.time()
    fp = fly_params(wiring)
    H = match_hidden(fp)
    probe = MLPTD(sim_arena.N_BINS, 0, hidden=H)
    print(f"wiring: {wiring.source}; fly learnable synapses = {fp}; MLP hidden={H} -> "
          f"{n_params(probe)} params; LinearTD params = {sim_arena.N_BINS}; gamma={GAMMA}")
    lrs = FLASHCARD_LR
    if a.sweep:
        post = measure_fly_post(wiring, SWEEP_SEEDS)
        print(f"calibration target (fly post-teach apple, sweep seeds) = {post:.3f}")
        print(f"lr sweep on seeds {SWEEP_SEEDS[0]}..{SWEEP_SEEDS[-1]}")
        lrs = sweep(post, hidden=H)
    print(f"learning rates: {lrs}")
    rows = compare(wiring, a.seeds, lrs=lrs, hidden=H)
    print(f"calibration: displayed apple after teach = fly's measured {rows[-1]['fly_post']:.3f} "
          f"for every baseline (divisor clipped at {MIN_DIV})")
    print_table(rows)
    print(f"({time.time() - t0:.0f}s)")
