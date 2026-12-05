"""'It learns its own body': learn which unlabelled command does what, from self-reward only.

The brain (trained with the standard protocol) already values apple / bowl / card. Here the robot
is handed N UNLABELLED commands (the arena's forward/left/right/stop plus distractors, shuffled by
a hidden permutation) and a table of preferences [context x command]. It issues commands near a
valued object (the card) and updates the table with the brain's OWN change in predicted value.
No external reward and no arena positions/distances are used for learning (the arena's true
geometry is only used to place the card at the start of a practice episode and, in evaluation, to
score reaching).

    python3 learn_actions.py                 # synthetic wiring, 10 seeds
    python3 learn_actions.py --seeds 4 --real

Reusable: learn_policy(brain, arena_seed, n_moves, ...), run_policy_test(brain, policy, seed, ...),
train_brain(wiring, seed).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from self_reward import MBWiring, control, synthetic_wiring
from sim_arena import COLOURS, N_BINS, Arena, features_lcr, object_mask, run_protocol, steer

CONTEXTS = ("none", "left", "centre", "right")
BASE_ACTIONS = ("forward", "left", "right", "stop")
DISTRACTORS = ("back", "big_left", "big_right")  # extra commands the robot has no idea about
IDEAL = {"left": ("left", "big_left"), "centre": ("forward",), "right": ("right", "big_right")}
CENTRE_W = np.array([0.5, 1.0, 0.5])  # views are scored toward the centre third


# ------------------------------------------------------------------------------ the body
class Body:
    """N unlabelled commands. Command id i does the hidden action actions[perm[i]] on the Arena.
    Distractors are implemented here by wrapping Arena.move (sim_arena.py is untouched)."""

    def __init__(self, n_distract=2, seed=0):
        self.actions = BASE_ACTIONS + DISTRACTORS[:n_distract]
        self.perm = np.random.default_rng(1000 + seed).permutation(len(self.actions))
        self.n = len(self.actions)

    def true_action(self, cid):
        return self.actions[self.perm[cid]]

    def execute(self, arena: Arena, cid):
        a = self.true_action(cid)
        if a in BASE_ACTIONS:
            arena.move(a)
        elif a == "back":
            old = arena.fwd_step
            arena.fwd_step = -old
            arena.move("forward")
            arena.fwd_step = old
        else:  # big_left / big_right: a 3x turn
            old = arena.turn_step
            arena.turn_step = 3 * old
            arena.move("left" if a == "big_left" else "right")
            arena.turn_step = old


# ----------------------------------------------------------------------- internal signals
def view(brain, img, floor=0.02):
    """What the brain 'sees': per third (value, coverage). Only brain.value + image statistics."""
    feats = features_lcr(img)
    w = img.shape[1]
    v = np.zeros(3)
    cov = np.zeros(3)
    for i, f in enumerate(feats):
        if f.sum() > 0:
            v[i] = max(brain.value(f) - floor, 0.0)
            cov[i] = object_mask(img[:, i * w // 3:(i + 1) * w // 3]).mean() * f.max()
    return v, cov


def context(v):
    """Discrete summary: which third has the highest brain value (above the floor)."""
    return 0 if v.max() <= 0 else 1 + int(np.argmax(v))


def self_score(v, cov):
    """The brain's own score of a view: value of each third x how much of it the valued thing
    fills, weighted toward the centre. Rises when the valued thing is centred and gets bigger,
    falls when it slips out of view. Zero when nothing valued is seen."""
    return float(np.sum(CENTRE_W * v * np.sqrt(cov)))


# ------------------------------------------------------------------------------ learner
class Policy:
    """Preference table Q[context, command], epsilon-greedy, running-average updates."""

    def __init__(self, brain, body, seed=0, alpha_min=0.05, gamma=0.0, floor=0.02):
        self.brain, self.body, self.floor = brain, body, floor
        self.Q = np.zeros((len(CONTEXTS), body.n))
        self.N = np.zeros_like(self.Q)
        self.alpha_min, self.gamma = alpha_min, gamma
        self.rng = np.random.default_rng(seed + 77)
        self.eps = 0.0  # exploration used by act()

    def sense(self, img):
        v, cov = view(self.brain, img, self.floor)
        return context(v), self_score(v, cov)

    def act(self, img, brain=None):
        c, _ = self.sense(img)
        if self.rng.random() < self.eps:
            return int(self.rng.integers(self.body.n))
        q = self.Q[c]
        best = np.flatnonzero(q >= q.max() - 1e-12)  # exact ties (e.g. untrained) -> random
        return int(self.rng.choice(best))

    def update(self, c, a, r, c_next):
        self.N[c, a] += 1
        alpha = max(1.0 / self.N[c, a], self.alpha_min)
        target = r + self.gamma * self.Q[c_next].max()
        self.Q[c, a] += alpha * (target - self.Q[c, a])

    def decode(self):
        rows = []
        for i, name in enumerate(CONTEXTS):
            a = int(np.argmax(self.Q[i]))
            rows.append((name, a, self.body.true_action(a), self.Q[i].copy(), self.N[i].copy()))
        return rows


class SteerPolicy:
    """The hand-written rule, in the same interface (body = the 4 labelled commands)."""

    def __init__(self, brain):
        self.brain = brain
        self.body = Body(0, 0)
        self.body.perm = np.arange(4)

    def act(self, img, brain=None):
        return BASE_ACTIONS.index(steer(self.brain, img))


class RandomPolicy:
    def __init__(self, body, seed=0):
        self.body, self.rng = body, np.random.default_rng(seed + 5)

    def act(self, img, brain=None):
        return int(self.rng.integers(self.body.n))


# ------------------------------------------------------------------------------ discovery
def learn_policy(brain, arena_seed, n_moves, n_distract=2, eps0=0.6, eps_min=0.1,
                 halflife=250, ep_len=12, lost_limit=2, alpha_min=0.05, gamma=0.0,
                 floor=0.02, bearing_deg=55.0, checkpoints=(), on_checkpoint=None, policy=None,
                 body=None):
    """Body discovery. Card placed at random bearing (+-bearing_deg) and 0.6-1.4 m; practice
    episodes of up to ep_len moves; an episode ends (and the dog is re-placed) when the valued
    thing has been out of view for lost_limit moves or fills the view (both judged internally).
    Learning signal = change in self_score() after the move. Returns the Policy.
    on_checkpoint(n_done, policy) is called at each n in `checkpoints`."""
    arena = Arena(seed=arena_seed)
    rng = np.random.default_rng(arena_seed + 31)
    body = body or Body(n_distract, arena_seed)
    pol = policy or Policy(brain, body, arena_seed, alpha_min, gamma, floor)
    cps = set(checkpoints)
    if 0 in cps and on_checkpoint:
        on_checkpoint(0, pol)

    def reset():
        arena.objects = []
        d = rng.uniform(0.6, 1.4)
        b = np.deg2rad(rng.uniform(-bearing_deg, bearing_deg))
        a = np.pi / 2 + b  # heading stays +y; bearing is where the card sits
        arena.add("card", d * np.cos(a), d * np.sin(a))
        arena.pose(0.0, 0.0, np.pi / 2)

    reset()
    steps_in_ep = lost = 0
    img = arena.render()
    for t in range(1, n_moves + 1):
        pol.eps = max(eps_min, eps0 * 0.5 ** (t / halflife))
        v0, cov0 = view(brain, img, floor)
        c0, s0 = context(v0), self_score(v0, cov0)
        a = pol.act(img)
        body.execute(arena, a)
        img = arena.render()
        v1, cov1 = view(brain, img, floor)
        c1, s1 = context(v1), self_score(v1, cov1)
        pol.update(c0, a, s1 - s0, c1)  # the brain's own change in predicted value
        steps_in_ep += 1
        lost = lost + 1 if c1 == 0 else 0
        if steps_in_ep >= ep_len or lost >= lost_limit or cov1.max() > 0.7:
            reset()
            steps_in_ep = lost = 0
            img = arena.render()
        if t in cps and on_checkpoint:
            on_checkpoint(t, pol)
    pol.eps = 0.0
    return pol


# ------------------------------------------------------------------------------ evaluation
def run_policy_test(brain, policy, seed, target="card", other="cup", max_steps=80, reach=0.6,
                    eps=None):
    """Card-vs-cup approach test (same layout as sim_arena._test). The episode ends when the dog
    is within `reach` of an object (success only if it is the target), when a hand-written policy
    stops, or after max_steps. No learning during the test. eps overrides exploration."""
    arena = Arena(seed=1000 + seed)
    side = 1 if seed % 2 == 0 else -1
    arena.add(target, 0.4 * side, 1.0)
    arena.add(other, -0.4 * side, 1.0)
    arena.pose(0.0, 0.0, np.pi / 2 + arena.rng.normal(0, 0.05))
    old_eps = getattr(policy, "eps", None)
    if eps is not None:
        policy.eps = eps
    steps, reached, wrong = max_steps, False, False
    for t in range(1, max_steps + 1):
        a = policy.act(arena.render())
        if isinstance(policy, SteerPolicy) and policy.body.true_action(a) == "stop":
            steps = t
            break
        policy.body.execute(arena, a)
        dt, do = arena.dist(target), arena.dist(other)
        if dt < reach or do < reach:
            reached, wrong, steps = dt < reach, dt >= reach, t
            break
    if eps is not None and old_eps is not None:
        policy.eps = old_eps
    return {"reached": reached, "wrong": wrong, "steps": steps}


def eval_policy(brain, policy, seeds, **kw):
    rs = [run_policy_test(brain, policy, s, **kw) for s in seeds]
    ok = [r["steps"] for r in rs if r["reached"]]
    return {"reach": float(np.mean([r["reached"] for r in rs])),
            "wrong": float(np.mean([r["wrong"] for r in rs])),
            "steps": float(np.mean(ok)) if ok else float("nan")}


def train_brain(wiring: MBWiring, seed):
    """Standard protocol training via run_protocol; returns the trained SelfRewardBrain."""
    from self_reward import SelfRewardBrain
    box = {}

    def make(n_bins, s):
        box["b"] = SelfRewardBrain(wiring, n_bins, seed=s)
        return box["b"]

    out = run_protocol(wiring, seed=seed, make_brain=make)
    return box["b"], out


# ------------------------------------------------------------------------------ main
def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--moves", type=int, default=800)
    ap.add_argument("--distract", type=int, default=2, help="number of distractor commands (0-3)")
    ap.add_argument("--trials", type=int, default=10, help="test trials per seed per condition")
    ap.add_argument("--sec-per-move", type=float, default=0.75)
    a = ap.parse_args()
    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}")
    else:
        wiring = synthetic_wiring()
    t0 = time.time()
    cps = [0, 10, 25, 50, 100, 200, 400, 800]
    cps = [c for c in cps if c <= a.moves] + ([a.moves] if a.moves not in cps else [])
    tests = list(range(a.trials))
    rows = {k: [] for k in ("learned", "steer", "random", "nofb")}
    curve = {c: [] for c in cps}
    curve_nofb = {c: [] for c in cps}
    pols = []
    for s in range(a.seeds):
        brain, _ = train_brain(wiring, s)
        res = {}
        pol = learn_policy(brain, s, a.moves, a.distract, checkpoints=cps,
                           on_checkpoint=lambda n, p, b=brain: curve[n].append(
                               eval_policy(b, p, tests, eps=0.0)))
        pols.append(pol)
        rows["learned"].append(eval_policy(brain, pol, tests, eps=0.0))
        rows["steer"].append(eval_policy(brain, SteerPolicy(brain), tests))
        rows["random"].append(eval_policy(brain, RandomPolicy(pol.body, s), tests))
        nb, _ = train_brain(control(wiring, "no_feedback"), s)
        npol = learn_policy(nb, s, a.moves, a.distract, checkpoints=cps,
                            on_checkpoint=lambda n, p, b=nb: curve_nofb[n].append(
                                eval_policy(b, p, tests, eps=0.0)))
        rows["nofb"].append(eval_policy(nb, npol, tests, eps=0.0))
        print(f"  seed {s} done ({time.time() - t0:.0f}s)", flush=True)

    def agg(lst):
        return (np.mean([r["reach"] for r in lst]), np.mean([r["wrong"] for r in lst]),
                np.nanmean([r["steps"] for r in lst]) if any(
                    np.isfinite(r["steps"]) for r in lst) else float("nan"))

    print(f"\nwiring: {wiring.source} | seeds={a.seeds} x {a.trials} trials | "
          f"{a.moves} discovery moves | {a.distract + 4} unlabelled commands")
    print(f"{'card-vs-cup test':<44}{'reach':>8}{'wrong':>8}{'steps':>8}")
    names = {"learned": f"learned policy ({a.moves} moves, self-reward)",
             "steer": "hand-written steer rule",
             "random": "random command",
             "nofb": "learner, brain feedback cut (no_feedback)"}
    for k, label in names.items():
        r, w, st = agg(rows[k])
        print(f"{label:<44}{pct(r):>8}{pct(w):>8}{st:>8.1f}")

    print(f"\nlearning curve (frozen greedy policy; seconds at {a.sec_per_move}s/move)")
    print(f"{'moves':>6}{'time':>8}{'reach':>9}{'wrong':>8}{'steps':>7}{'| no_feedback reach':>22}"
          f"{'| seeds>=90%':>14}")
    for c in cps:
        r, w, st = agg(curve[c])
        rn, _, _ = agg(curve_nofb[c])
        good = sum(x["reach"] >= 0.9 for x in curve[c])
        print(f"{c:>6}{c * a.sec_per_move:>7.0f}s{pct(r):>9}{pct(w):>8}{st:>7.1f}"
              f"{pct(rn):>22}{good:>11}/{a.seeds}")

    # decoded table: how often each context found the ideal command, over all seeds
    print("\ndecoded policy, seed 0 (hidden command -> what it actually does):")
    print(f"{'context':<9}{'chosen id':>10}  {'actually':<11}{'ideal':<16}Q per command id")
    p0 = pols[0]
    print(f"  hidden map: " + ", ".join(f"id{i}={p0.body.true_action(i)}" for i in range(p0.body.n)))
    for name, cid, act, q, n in p0.decode():
        ideal = "/".join(IDEAL.get(name, ("(any)",)))
        print(f"{name:<9}{cid:>10}  {act:<11}{ideal:<16}" + " ".join(f"{x:+.3f}" for x in q))
    print("\nover all seeds, learned argmax is the ideal command in:")
    for name in CONTEXTS[1:]:
        k = sum(p.decode()[CONTEXTS.index(name)][2] in IDEAL[name] for p in pols)
        print(f"  {name:<7} {k}/{a.seeds}")
    print(f"(total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
