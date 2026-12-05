"""Free-roaming, continuously-learning robot dog driven by the self-rewarding fly brain.

ONE control loop (`brain_loop`) drives the dog the whole time and learns from what it sees as it moves.
The loop only talks to an abstract `Body` (frame / send / ate) and takes the feature extractor as a
parameter, so the same loop can run on the real Bittle (see "Running on the real dog" at the end).

Stages. The "rooms" are one 2.5 m arena that people rearrange; the dog is picked up and put back down
(= brain.end_episode()) 3 times per stage, at fixed spots, facing a little right of the objects:
  1-2 food   apple moved to 3 spots; dog put down nose-to-apple; touching it = sugar (the only innate reward)
  3   room A red bowl and the apple side by side (apple LEFT of the bowl, so left search turns see bowl->apple)
  4   room B blue card right of the (empty) bowl; green box alone in a corner (control)
  5   tests  card vs never-seen yellow cup; box vs cup (learning stays ON: it is continuous)
Reward variants: strict  = sugar only in stages 1-2 (afterwards touching the apple gives nothing)
                 natural = touching the apple always gives sugar (room B has no apple: pure self-reward)
Every run is repeated with control(w, "no_feedback") (self-reward loop cut), same seed.

Design choices (numbers in the sweep notes of the hand-off report):
  learning view   centre third (where the dog is heading). Empty centre -> no step.
  learning tick   on view CHANGE (centre histogram moved > change_thr), not every frame: every-frame
                  learning makes thousands of X->X self-transitions with no reward, which extinguish
                  everything (bowl 0.02, card 0.006, 0/10 card tests). --learn-every k is the alternative.
  episodes        end_episode() after lost_ticks=10 empty centre frames (1 search-turn of ~100 deg) and at
                  every pick-up. Shorter (4-6) cuts the bowl->apple links -> chain fails; never ending
                  links everything in the room incl. the control box (box test fails 10/10).
  steering        sim_arena.steer logic per third + floor = max(0.015, 5% of the largest value seen so far),
                  arrival = best third filled OR the view stops growing while walking (vision-only bump),
                  then inhibition of return on that view (40 ticks) and a turn away; after eating also walk off.

    python3 roam_sim.py                      # strict + natural, normal + no_feedback, 10 seeds, replay
    python3 roam_sim.py --seeds 3 --no-replay
    python3 roam_sim.py --noisy              # pessimistic realism knobs (see NOISY)
    python3 roam_sim.py --learn-every 3      # learn on every 3rd non-empty frame instead of on change
    python3 roam_sim.py --wander             # random short walks while searching (optional)
    python3 roam_sim.py --real               # FlyWire wiring via self_reward.real_wiring()
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace

import numpy as np

from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring
from sim_arena import COLOURS, N_BINS, OBJ_R, Arena, features_lcr_centre, object_mask

NAMES = list(COLOURS)
CMDS = ("forward", "left", "right", "stop")


# =============================================================================== body interface
class Body:
    """What the control loop is allowed to know about the robot. Nothing else.

    frame() -> (H, W, 3) float RGB in 0..1 from the forward camera
    send(cmd)   cmd in forward / left / right / stop (same names as live_demo.Robot.send)
    ate() -> bool   innate sugar event ("it ate"): sim = touching the apple; robot = key press
                    or a "the food fills the view" check."""

    def frame(self) -> np.ndarray: raise NotImplementedError
    def send(self, cmd: str) -> None: raise NotImplementedError
    def ate(self) -> bool: raise NotImplementedError


def _hue_hist(px, n_bins=N_BINS):
    """Hue histogram of (N, 3) pixels, bins centred on pure hues (same convention as sim_arena.features)."""
    out = np.zeros(n_bins)
    r, g, b = px.T
    mx, mn = px.max(-1), px.min(-1)
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    np.add.at(out, np.round(h * n_bins).astype(int) % n_bins, 1.0)
    return out / out.sum()


def sim_features(img, min_px=6):
    """Default features_fn: ([L, C, R] hue histograms, [L, C, R] object-pixel fill fractions).

    Same as sim_arena.features_lcr, plus a 3x3 erosion of the object mask so isolated noisy background
    pixels (which pass the saturation test at high camera noise) cannot form a fake object; the real
    camera extractor (live_demo.extract) does the equivalent with an opening + largest blob.
    For the real camera: lambda f: (lambda ex: (ex["feats"], ex["fill"]))(live_demo.extract(f, params))."""
    m = object_mask(img)
    e = m.copy()
    e[1:-1, 1:-1] = (m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                     & m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:])
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    w = img.shape[1]
    feats, fills = [], []
    for i in range(3):
        sl = slice(i * w // 3, (i + 1) * w // 3)
        mm = e[:, sl]
        fills.append(float(m[:, sl].mean()) if mm.sum() >= min_px else 0.0)
        feats.append(_hue_hist(img[:, sl][mm]) if mm.sum() >= min_px else np.zeros(N_BINS))
    return feats, fills


# =============================================================================== the loop
@dataclass
class LoopParams:
    learn_on: str = "change"    # "change": learn only when the centre view changes; "every": every k-th frame
    learn_every: int = 1        # k for learn_on="every" (eating always learns)
    change_thr: float = 0.3     # "change": L1 distance between centre histograms that counts as a new view
    lost_ticks: int = 10        # centre empty this many frames in a row -> end_episode()
    floor: float = 0.015        # values below this count as "nothing valuable"
    rel_floor: float = 0.05     # ... and below this fraction of the largest value it has ever seen
    margin: float = 1.15        # go forward if centre value * margin >= best side
    stop_frac: float = 0.8      # best third filled by its dominant colour -> "arrived"
    touch_ticks: int = 3        # after arriving keep nosing forward this many ticks (touch it)
    hold_ticks: int = 2         # then stand still
    ior_ticks: int = 40         # inhibition of return: a view just arrived at is ignored this long
    ior_thr: float = 0.5        # ... "same view" = L1 histogram distance below this
    turn_away: tuple = (6, 12)  # after arriving: turn away this many ticks (interrupted by anything valued)
    eat_fwd: tuple = (6, 12)    # after eating: also walk away this many ticks (not interruptible)
    search_dir: str = "left"    # search turns always go this way (a habit, like the flashcard steer)
    leave_dir: str = "left"     # turn-away direction: "left" / "right" / "random"
    stall_ticks: int = 8        # walking forward this long with the view not growing -> treat as a bump
    stall_rel: float = 0.04     # "not growing": every third's fill changed by less than this (relative)
    wander: bool = False        # optional: random short walks instead of pure search turns
    wander_p: float = 0.15      # per search tick, chance to start a short random walk


@dataclass
class LoopStats:
    ticks: int = 0
    steps: int = 0              # brain.step calls (learning events)
    sugar: int = 0              # sugar deliveries
    touches: int = 0            # ate() events (with or without sugar)
    arrivals: int = 0
    episodes: int = 0
    dop_innate: float = 0.0     # sum of positive "from us" dopamine
    dop_self: float = 0.0       # sum of positive "from itself" dopamine
    vmax: float = 0.0           # largest value the brain has predicted for any view so far (loop memory)


def brain_loop(body: Body, brain, features_fn, n_ticks: int, on_event=None, learn=True, sugar=1.0,
               params: LoopParams = None, rng=None, stats: LoopStats = None, stop_when=None):
    """Run the dog for n_ticks: frame -> features -> brain.step (learning) -> command -> body.send.

    Learning: the CENTRE third (what the dog is heading at) is fed to brain.step (every k-th
    non-empty frame, or only when it changes); empty frames are skipped, and after `lost_ticks` empty
    frames in a row the episode ends (nothing follows). ate() delivers `sugar` with the current view.
    Steering: value of each third (brain.value, no learning), turn to the best, forward if the centre
    is (nearly) best, search-turn when nothing is valued. Arrival (best third filled, or walking with a
    view that stopped growing = pushing against it): nose forward, stand, then ignore that view for a
    while (inhibition of return) and turn away; after eating also walk away.
    Must not touch any simulator object: only body.frame / body.send / body.ate."""
    p = params or LoopParams()
    rng = rng or np.random.default_rng(0)
    st = stats if stats is not None else LoopStats()
    emit = on_event or (lambda e: None)
    bout, hard = [], False       # queued commands; hard = not interruptible by valued views
    empty, seen_n, last_x = 0, 0, None
    fwd_fills = []               # fills while walking toward something (vision-only stall check)
    ior = []                     # [(histogram, expiry tick)] views recently arrived at

    def turn_cmd():
        return p.leave_dir if p.leave_dir != "random" else ("left" if rng.random() < 0.5 else "right")

    def arrive(t, x, eaten):
        st.arrivals += 1
        ior.append((x.copy(), t + p.ior_ticks))
        tc = turn_cmd()
        seq = ["stop"] * p.hold_ticks + [tc] * int(rng.integers(*p.turn_away, endpoint=True))
        if eaten:
            seq += ["forward"] * int(rng.integers(*p.eat_fwd, endpoint=True))
        return seq

    for t in range(n_ticks):
        img = body.frame()
        feats, fills = features_fn(img)
        ate = bool(body.ate())
        su = sugar if ate else 0.0
        st.ticks += 1
        st.touches += int(ate)
        st.sugar += int(su > 0)

        # ---- learning: continuous, on the centre view
        r, x = None, feats[1]
        if x.sum() == 0 and ate:  # ate with nothing in the centre: use the fullest third
            x = feats[int(np.argmax(fills))]
        if learn:
            if x.sum() > 0:
                empty = 0
                seen_n += 1
                if p.learn_on == "change":
                    due = last_x is None or np.abs(x - last_x).sum() > p.change_thr
                else:
                    due = (seen_n - 1) % p.learn_every == 0
                if su > 0 or due:
                    last_x = x
                    r = brain.step(x, sugar=su)
                    st.steps += 1
                    st.dop_innate += max(r["dopamine_innate"], 0.0)
                    st.dop_self += max(r["dopamine_self"], 0.0)
            else:
                empty += 1
                if empty == p.lost_ticks:
                    brain.end_episode()
                    last_x = None
                    st.episodes += 1

        # ---- steering
        ior = [(h, e) for h, e in ior if e > t]
        seen = [f.sum() > 0 and not any(np.abs(f - h).sum() < p.ior_thr for h, _ in ior) for f in feats]
        vals = [float(brain.value(f)) if s else -1.0 for f, s in zip(feats, seen)]
        best = int(np.argmax(vals))
        st.vmax = max(st.vmax, vals[best])
        valued = vals[best] >= max(p.floor, p.rel_floor * st.vmax)
        if ate:
            bout, hard = arrive(t, x, True), True
        elif bout and not hard and valued:
            bout = []  # a turn-away or random walk is interrupted by anything valued
        if bout:
            cmd = bout.pop(0)
            if not bout:
                hard = False
        elif valued:
            if fills[best] * feats[best].max() > p.stop_frac:
                bout, hard = ["forward"] * p.touch_ticks + arrive(t, feats[best], False), True
                cmd = bout.pop(0)
            elif vals[1] * p.margin >= vals[best]:
                cmd = "forward"
                fwd_fills.append(np.asarray(fills, float))
                if len(fwd_fills) > p.stall_ticks:
                    a0, a1 = fwd_fills[-p.stall_ticks - 1], fwd_fills[-1]
                    if np.all(np.abs(a1 - a0) <= p.stall_rel * np.maximum(a0, 0.02)):
                        bout, hard = arrive(t, feats[best], False), True  # pushing against something
                        cmd = bout.pop(0)
            else:
                cmd = "left" if best == 0 else "right"
        else:
            cmd = p.search_dir
            if p.wander and rng.random() < p.wander_p:
                bout, hard = ["forward"] * int(rng.integers(4, 15)), False
                cmd = bout.pop(0)
        if cmd != "forward":
            fwd_fills = []
        body.send(cmd)
        emit({"kind": "tick", "img": img, "cmd": cmd, "vals": vals, "ate": ate, "sugar": su,
              "step": r, "learned": r is not None})
        if stop_when is not None and stop_when():
            break
    return st


# =============================================================================== sim body
@dataclass
class Realism:
    """Simulator timing / realism knobs. NOISY is the pessimistic setting."""
    cam_noise: float = 0.03       # per-pixel gaussian noise
    jitter: float = 0.05          # global brightness jitter (+-)
    motion_noise: float = 0.1     # relative std of step / turn size (and heading drift)
    p_drop: float = 0.0           # chance a command is dropped (robot does nothing this tick)
    p_repeat: float = 0.0         # chance a command is executed twice (gait overshoot)
    latency: int = 0              # frames of camera delay


DEFAULT = Realism()
NOISY = Realism(cam_noise=0.08, jitter=0.15, motion_noise=0.3, p_drop=0.15, p_repeat=0.15, latency=1)


class SimBody(Body):
    """The arena seen through the Body interface. Ground truth stays in here (ate, walls, contact)."""
    DOG_R = 0.06       # dog body radius: it cannot get closer than OBJ_R + DOG_R to an object centre
    EAT_DIST = 0.24    # touching the apple (centre distance)
    REARM_DIST = 0.30  # a new bite needs the dog to have backed off this far

    def __init__(self, seed=0, realism: Realism = DEFAULT, half=1.25):
        self.arena = Arena(seed=seed, noise=realism.cam_noise, jitter=realism.jitter,
                           motion_noise=realism.motion_noise)
        self.rz = realism
        self.rng = np.random.default_rng(seed + 7919)
        self.half = half
        self.buf, self.armed = [], True

    # ---- the experimenter (not the loop): rearrange the arena and put the dog down
    def setup(self, objects, pose, pose_noise=(0.05, 0.15)):
        a = self.arena
        a.objects = []
        for n, x, y in objects:
            a.add(n, x, y)
        x, y, h = pose
        a.pose(x + self.rng.normal(0, pose_noise[0]), y + self.rng.normal(0, pose_noise[0]),
               h + self.rng.normal(0, pose_noise[1]))
        self.buf, self.armed = [], True

    # ---- Body
    def frame(self):
        self.buf.append(self.arena.render())
        self.buf = self.buf[-(self.rz.latency + 1):]
        return self.buf[0]

    def send(self, cmd):
        if cmd not in CMDS:
            raise ValueError(cmd)
        u = self.rng.random()
        n = 0 if u < self.rz.p_drop else (2 if u > 1 - self.rz.p_repeat else 1)
        for _ in range(n):
            self._move(cmd)

    def ate(self):
        d = self.dist("apple")
        if d is None:
            return False
        if self.armed and d < self.EAT_DIST:
            self.armed = False
            return True
        if d > self.REARM_DIST:
            self.armed = True
        return False

    # ---- physics / ground truth
    def _move(self, cmd):
        a = self.arena
        x0, y0 = a.x, a.y
        a.move(cmd)
        lim = self.half - self.DOG_R
        blocked = abs(a.x) > lim or abs(a.y) > lim or any(
            np.hypot(o.x - a.x, o.y - a.y) < o.r + self.DOG_R for o in a.objects)
        if blocked:
            a.x, a.y = x0, y0

    def dist(self, name):
        o = next((o for o in self.arena.objects if o.name == name), None)
        return None if o is None else float(np.hypot(o.x - self.arena.x, o.y - self.arena.y))

    def truth(self):
        a = self.arena
        return (a.x, a.y, a.heading), [(o.name, o.x, o.y) for o in a.objects]


# =============================================================================== stages
# One 2.5 m x 2.5 m arena, rearranged between stages. y is "away from where the dog is put down".
def _aim(pos, target, offset):
    """Heading that points `offset` rad to the RIGHT of `target` (so a left search turn sweeps onto it)."""
    return (pos[0], pos[1], float(np.arctan2(target[1] - pos[1], target[0] - pos[0]) - offset))


def make_stages(n_feed=3, feed_ticks=200, n_A=3, A_ticks=400, n_B=3, B_ticks=400, sep=0.22, wall_y=0.95,
                box=(-0.85, -0.6), aim_offset=0.6):
    """The arena rearrangements, in order. Each entry is one put-down: (key, objects, dog pose, ticks).

    food: the apple is moved to a new spot each time and the dog is put down nose-to-apple (0.18 m).
    A:    bowl and apple side by side (0.44 m apart) near the far wall; the apple is LEFT of the bowl,
          so the dog's left search turn sweeps bowl -> apple. The dog is put down at one of three spots,
          facing a little to the right of the bowl.
    B:    the same spot now holds card (right) and bowl (left): left sweeps go card -> bowl.
          The green box stands alone in a corner (control)."""
    P = np.pi / 2
    spots = ((0.0, -0.4), (0.55, -0.1), (-0.5, -0.2))
    apple_spots = ((0.0, 0.6, P), (0.6, -0.3, P + 0.6), (-0.3, 0.3, -0.4))
    st = []
    for i in range(n_feed):
        ax, ay, h = apple_spots[i % 3]
        st.append(("food", [("apple", ax, ay)], (ax - 0.18 * np.cos(h), ay - 0.18 * np.sin(h), h), feed_ticks))
    for i in range(n_A):
        st.append(("A", [("bowl", sep, wall_y), ("apple", -sep, wall_y)],
                   _aim(spots[i % 3], (sep, wall_y), aim_offset), A_ticks))
    for i in range(n_B):
        st.append(("B", [("card", sep, wall_y), ("bowl", -sep, wall_y), ("box", *box)],
                   _aim(spots[i % 3], (sep, wall_y), aim_offset), B_ticks))
    return st


TITLES = {"food": "Stages 1-2: finding food", "A": "Stage 3: room A (bowl + apple)",
          "B": "Stage 4: room B (card + bowl, box alone)", "card_test": "Stage 5: test, card vs cup",
          "box_test": "Stage 5: test, box vs cup"}
BRAIN_KW = dict(usage_rate=0.5)  # SelfRewardBrain overrides (tuned); beta, lr, sparsity stay default
TEST_TICKS = 150
REACH = 0.32  # scoring only: dog centre within this of an object centre = "went to it"


def value_readout(brain, ro_arena):
    """Value of each object alone at 0.5 m, centre third (same as sim_arena.features_lcr_centre)."""
    return {n: float(brain.value(features_lcr_centre(ro_arena, n))) for n in NAMES}


def run_roam(wiring: MBWiring, seed=0, variant="strict", on_event=None, realism: Realism = DEFAULT,
             params: LoopParams = None, brain_kw=None, stages=None, ticks_scale=1.0):
    """Run the whole continuous protocol once. Returns a results dict (values per stage, sugar,
    tests, dopamine split, ticks). on_event(dict) gets every tick (with ground truth for replays)."""
    assert variant in ("strict", "natural")
    p = params or LoopParams()
    kw = dict(BRAIN_KW if brain_kw is None else brain_kw)
    usage_rate = kw.pop("usage_rate", None)
    brain = SelfRewardBrain(wiring, N_BINS, seed=seed, **kw)
    if usage_rate is not None:
        brain.usage_rate = usage_rate
    body = SimBody(seed=seed, realism=realism)
    ro = Arena(seed=10_000 + seed)                 # separate camera for value readouts
    rng = np.random.default_rng(seed + 31)          # the loop's own randomness (leave direction)
    stats = LoopStats()
    emit = on_event or (lambda e: None)
    out = {"variant": variant, "seed": seed, "values": {"start": value_readout(brain, ro)}, "sugar": {}}
    stage_id = {"cur": None}

    def ev(e):
        if on_event:
            pose, objs = body.truth()
            e.update(stage=stage_id["cur"], pose=pose, objects=objs, sugar_total=stats.sugar)
            emit(e)

    def pick_up(name, objects, pose):
        brain.end_episode()  # the dog is lifted: nothing follows
        stage_id["cur"] = name
        body.setup(objects, pose)
        emit({"kind": "stage", "stage": name, "brain": brain})

    for name, objs, pose, ticks in (stages or make_stages()):
        pick_up(name, objs, pose)
        s0 = stats.sugar
        give = 1.0 if (variant == "natural" or name == "food") else 0.0
        brain_loop(body, brain, sim_features, int(ticks * ticks_scale), on_event=ev, sugar=give,
                   params=p, rng=rng, stats=stats)
        out["values"][name] = value_readout(brain, ro)
        out["sugar"][name] = out["sugar"].get(name, 0) + stats.sugar - s0
        if name == "food":
            d0 = (stats.dop_innate, stats.dop_self)
        emit({"kind": "values", "stage": name, "values": out["values"][name]})

    side = 1 if seed % 2 == 0 else -1
    tests = {}
    for tname, target, other, tside in (("card_test", "card", "cup", side), ("box_test", "box", "cup", -side)):
        pick_up(tname, [(target, 0.4 * tside, 1.0), (other, -0.4 * tside, 1.0)], (0.0, 0.0, np.pi / 2))
        first = {"hit": None, "t": 0}

        def check():
            first["t"] += 1
            for n in (target, other):
                if body.dist(n) < REACH and first["hit"] is None:
                    first["hit"] = n
            return first["hit"] is not None

        brain_loop(body, brain, sim_features, TEST_TICKS, on_event=ev, sugar=0.0, params=p, rng=rng,
                   stats=stats, stop_when=check)
        tests[tname] = {"first": first["hit"], "ticks": first["t"],
                        "reached": first["hit"] == target, "wrong": first["hit"] == other}
        out["values"][tname] = value_readout(brain, ro)
    out["tests"] = tests
    out["ticks"] = stats.ticks
    out["steps"] = stats.steps
    out["touches"] = stats.touches
    out["sugar_total"] = stats.sugar
    di, ds = stats.dop_innate - d0[0], stats.dop_self - d0[1]
    out["dop_after_food"] = {"innate": di, "self": ds, "self_frac": ds / max(di + ds, 1e-12)}
    return out


# =============================================================================== summary table
COLS = ["food", "A", "B", "card_test"]


def summarise(label, runs, show_head=False):
    n = len(runs)
    if show_head:
        print(f"{'':<22}{'stage':<7}" + "".join(f"{x:>7}" for x in NAMES))
    for c in COLS:
        v = {k: np.mean([r["values"][c][k] for r in runs]) for k in NAMES}
        print(f"{label if c == 'food' else '':<22}{c[:6]:<7}" + "".join(f"{v[k]:>7.3f}" for k in NAMES))
    sug = np.mean([r["sugar_total"] for r in runs])
    sA = np.mean([r["sugar"]["A"] for r in runs])
    card = sum(r["tests"]["card_test"]["reached"] for r in runs)
    wrong = sum(r["tests"]["card_test"]["wrong"] for r in runs)
    box = sum(r["tests"]["box_test"]["first"] is not None for r in runs)
    fr = np.mean([r["dop_after_food"]["self_frac"] for r in runs])
    ticks = np.mean([r["ticks"] for r in runs])
    print(f"{'':<22}sugar/run {sug:.1f} (room A {sA:.1f}) | card reached {card}/{n}, cup instead "
          f"{wrong}/{n} | box test: approached box or cup {box}/{n} | after stage 2 dopamine "
          f"{100 * fr:.0f}% from itself, {100 * (1 - fr):.0f}% from us | ticks {ticks:.0f}")


# =============================================================================== replay
REPLAY_EVERY = 2        # keep every 2nd tick
MAX_FRAMES = 2600       # per panel, hard cap


def rle_labels(img):
    """Camera frame -> run-length string of colour labels (0 = background, 1.. = object colours).
    Pixel noise is dropped (the replay shows what the features see), size ~ a few hundred bytes."""
    m = object_mask(img)
    cols = np.array([COLOURS[n] for n in NAMES])
    lab = np.zeros(img.shape[:2], np.int8)
    if m.any():
        d = ((img[m][:, None, :] - cols[None]) ** 2).sum(-1)
        lab[m] = np.argmin(d, 1) + 1
    f = lab.ravel()
    idx = np.flatnonzero(np.diff(f)) + 1
    starts = np.r_[0, idx]
    lens = np.diff(np.r_[starts, len(f)])
    return "".join(f"{f[s]}{np.base_repr(L, 36)}." for s, L in zip(starts, lens))


def record(wiring, seed, variant, realism, params, brain_kw):
    """Run once and keep a subsampled, JSON-friendly frame list (ground truth used for drawing only)."""
    frames, ro = [], Arena(seed=99)
    cur = {"brain": None, "pl": -1, "i": 0, "di": 0.0, "ds": 0.0, "ate": 0, "v": None, "vt": -999}

    def on_event(e):
        if e["kind"] == "stage":
            cur["brain"] = e["brain"]
            cur["pl"] += 1
            return
        if e["kind"] != "tick":
            return
        r = e["step"]
        if r:
            cur["di"] = max(cur["di"], r["dopamine_innate"])
            cur["ds"] = max(cur["ds"], r["dopamine_self"])
        cur["ate"] |= int(e["ate"])
        cur["i"] += 1
        if cur["i"] % REPLAY_EVERY:
            return
        if cur["i"] - cur["vt"] >= 6:  # value bars: refreshed every 6 ticks (readout is not free)
            cur["v"] = [round(float(cur["brain"].value(features_lcr_centre(ro, n))), 4) for n in NAMES]
            cur["vt"] = cur["i"]
        x, y, h = e["pose"]
        frames.append({"st": e["stage"], "pl": cur["pl"], "p": [round(x, 3), round(y, 3), round(h, 3)],
                       "ob": [[NAMES.index(n), round(ox, 3), round(oy, 3)] for n, ox, oy in e["objects"]],
                       "c": e["cmd"][0], "im": rle_labels(e["img"]),
                       "d": [round(cur["di"], 4), round(cur["ds"], 4)], "v": cur["v"],
                       "su": e["sugar_total"], "a": cur["ate"]})
        cur.update(di=0.0, ds=0.0, ate=0)

    res = run_roam(wiring, seed, variant, on_event=on_event, realism=realism, params=params, brain_kw=brain_kw)
    return frames, res


def write_replay(path, wiring, seed, variant, realism, params, brain_kw):
    runs = []
    for lab, w in (("Self-reward ON", wiring), ("Feedback cut", control(wiring, "no_feedback"))):
        fr, res = record(w, seed, variant, realism, params, brain_kw)
        runs.append({"label": lab, "frames": fr, "res": {
            "card": res["tests"]["card_test"], "box": res["tests"]["box_test"],
            "values": res["values"]}})
    # align: both runs have the same stage budgets, only the test lengths differ -> pad per stage
    stages = []
    for f in runs[0]["frames"] + runs[1]["frames"]:
        if f["st"] not in stages:
            stages.append(f["st"])
    aligned = [[], []]
    for s in stages:
        segs = [[f for f in r["frames"] if f["st"] == s] for r in runs]
        L = max(len(x) for x in segs)
        for k, seg in enumerate(segs):
            if not seg:
                continue
            aligned[k] += seg + [dict(seg[-1], hold=1) for _ in range(L - len(seg))]
    step = max(1, int(np.ceil(len(aligned[0]) / MAX_FRAMES)))
    for k, r in enumerate(runs):
        r["frames"] = aligned[k][::step]
    allv = [x for r in runs for f in r["frames"] for x in f["v"]]
    alld = [x for r in runs for f in r["frames"] for x in f["d"]]
    data = {"names": NAMES, "colours": [[int(round(c * 255)) for c in COLOURS[n]] for n in NAMES],
            "W": 96, "H": 24, "seed": seed, "variant": variant, "wiring": wiring.source,
            "half": 1.25, "objR": OBJ_R, "vmax": round(max(allv) * 1.1 + 1e-6, 4),
            "dmax": round(max(alld) * 1.1 + 1e-6, 4), "thr": round(0.25 * max(max(allv), 1e-6), 4),
            "titles": TITLES,
            "runs": runs}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return len(html), len(runs[0]["frames"])


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Free-roaming self-rewarding fly brain: replay</title>
<style>
:root { --bg:#f6f6f4; --panel:#fff; --panel2:#ececE8; --text:#1d1d1b; --muted:#66665f; --line:#cfcfc8;
  --innate:#d55e00; --self:#0072b2; --accent:#0072b2; --floor:#e4e2da; }
:root.dark { --bg:#16171a; --panel:#202226; --panel2:#2a2d32; --text:#ececea; --muted:#a0a09a; --line:#40434a;
  --innate:#ff9a3d; --self:#56b4e9; --accent:#56b4e9; --floor:#2b2d31; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font:15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1240px; margin:0 auto; padding:16px; }
h1 { font-size:20px; margin:0 0 2px; }
.sub { color:var(--muted); margin:0 0 12px; font-size:13px; }
#caption { min-height:3.2em; font-size:16.5px; margin:0 0 12px; padding:10px 14px; background:var(--panel);
  border:1px solid var(--line); border-radius:8px; }
#caption b { display:block; font-size:13px; color:var(--accent); }
#panels { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
@media (max-width:820px) { #panels { grid-template-columns:1fr; } }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px; min-width:0; }
.panel h2 { font-size:17px; margin:0 0 8px; }
.counters { display:flex; gap:10px; margin-bottom:8px; }
.counter { flex:1; background:var(--panel2); border-radius:8px; padding:6px 10px; }
.counter b { font-size:24px; display:block; line-height:1.1; }
.counter span { font-size:12px; color:var(--muted); }
.lbl { font-size:12px; color:var(--muted); margin:8px 0 2px; }
canvas { display:block; width:100%; border-radius:6px; background:var(--panel2); }
canvas.cam { image-rendering:pixelated; image-rendering:crisp-edges; }
.result { margin-top:8px; font-weight:600; min-height:1.4em; }
#controls { position:sticky; bottom:0; display:flex; align-items:center; gap:12px; flex-wrap:wrap;
  margin-top:14px; padding:10px 12px; background:var(--panel); border:1px solid var(--line); border-radius:10px; }
button, select { font:inherit; color:var(--text); background:var(--panel2); border:1px solid var(--line);
  border-radius:6px; padding:5px 12px; cursor:pointer; }
button:focus-visible, select:focus-visible, input:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
#scrub { flex:1; min-width:160px; accent-color:var(--accent); }
.note { color:var(--muted); font-size:12.5px; margin-top:10px; }
</style>
</head>
<body>
<main>
<h1>A free-roaming robot dog that rewards itself</h1>
<p class="sub">Simulated replay. One continuous loop: the fly-brain model drives the dog AND learns from every frame it sees
 (<span id="meta"></span>). Both panels: same seed, same arena changes; on the right the brain's feedback connections are cut.</p>
<div id="caption" aria-live="polite"></div>
<div id="panels"></div>
<div id="controls">
  <button id="play" aria-label="Play or pause">Play</button>
  <button id="restart" aria-label="Restart">Restart</button>
  <input id="scrub" type="range" min="0" value="0" aria-label="Timeline">
  <label>Speed <select id="speed">
    <option value="10">0.5x</option><option value="20" selected>1x</option>
    <option value="40">2x</option><option value="80">4x</option><option value="160">8x</option></select></label>
  <label>Theme <select id="theme"><option value="auto">auto</option><option value="light">light</option>
    <option value="dark">dark</option></select></label>
  <span class="sub" style="margin:0">Space: play / pause</span>
</div>
<p class="note" id="note"></p>
</main>
<script>
"use strict";
const D = /*__DATA__*/null;
const NF = D.runs[0].frames.length;
const rgb = i => "rgb(" + D.colours[i].join(",") + ")";
const CAPTION = {
  food: "Stages 1-2. We put the dog down with its nose at the apple. Touching the apple gives sugar: the only reward we give. From then on it drives itself: it searches, walks to whatever it values, touches it, turns away, and learns from every frame.",
  A: "Stage 3, room A. People put a red bowl right next to the apple. When the dog turns to look for food it sweeps past the bowl just before it finds the apple, so the brain's own dopamine for the apple can teach it that the bowl is good." +
     (D.variant === "strict" ? " Strict version: the apple no longer gives sugar." : " Natural version: eating the apple still gives sugar."),
  B: "Stage 4, room B. No apple anywhere. A blue card next to the bowl, a green box alone in the corner. Any value the card gains comes from the brain's own dopamine. The box is the control.",
  card_test: "Stage 5, test. The blue card on one side, a yellow cup it has never seen on the other. Learning stays on. Does it walk to the card?",
  box_test: "Stage 5, second test. The green box against the yellow cup. Neither was ever valued, so it should keep searching and approach neither."
};
document.getElementById("meta").textContent = D.wiring + " wiring, seed " + D.seed + ", " + D.variant + " reward variant";
document.getElementById("note").textContent =
  "Top-down view: the arena is 2.5 m square; the dog is the triangle, its recent trail the line. The camera strip is what the features see (pixel noise removed). " +
  "Dopamine bars: orange = given by us (sugar), blue = made by the brain itself, same scale in both panels. " +
  "Value bars: each object seen alone at 0.5 m. \"Things it values\" counts objects above " + D.thr.toFixed(3) +
  " (dashed line; 25% of the largest value in the replay). Every " + "2nd tick is shown; time is subsampled further if long.";

// ---- camera frames: RLE label strings -> canvases (cached)
const PAL = [null].concat(D.colours);
function decode(s) {
  const out = new Uint8Array(D.W * D.H); let p = 0;
  s.split(".").forEach(tok => { if (!tok) return; const v = +tok[0], n = parseInt(tok.slice(1), 36); out.fill(v, p, p + n); p += n; });
  return out;
}
function camCanvas(f) {
  if (f._cv) return f._cv;
  const c = document.createElement("canvas"); c.width = D.W; c.height = D.H;
  const g = c.getContext("2d"), id = g.createImageData(D.W, D.H), lab = decode(f.im);
  for (let y = 0; y < D.H; y++) for (let x = 0; x < D.W; x++) {
    const i = y * D.W + x, q = i * 4, v = lab[i];
    if (v) { const c3 = PAL[v]; id.data[q] = c3[0]; id.data[q+1] = c3[1]; id.data[q+2] = c3[2]; }
    else { const gr = Math.round(255 * (0.60 - 0.10 * y / D.H)); id.data[q] = id.data[q+1] = id.data[q+2] = gr; }
    id.data[q+3] = 255;
  }
  g.putImageData(id, 0, 0);
  return (f._cv = c);
}

// ---- panels
const panelsEl = document.getElementById("panels");
const panels = D.runs.map(run => {
  const el = document.createElement("section"); el.className = "panel";
  el.innerHTML = '<h2></h2>' +
    '<div class="counters"><div class="counter"><b class="su">0</b><span>Sugar deliveries (from us)</span></div>' +
    '<div class="counter"><b class="tv">0</b><span>Things it values</span></div></div>' +
    '<div class="lbl stagelbl"></div><canvas class="room" style="aspect-ratio:1/0.82"></canvas>' +
    '<div class="lbl">What the dog sees (camera)</div><canvas class="cam" width="' + D.W + '" height="' + D.H + '" style="aspect-ratio:' + D.W + '/' + D.H + '"></canvas>' +
    '<div class="lbl">Dopamine over time</div><canvas class="dop" style="aspect-ratio:16/5"></canvas>' +
    '<div class="lbl">How much it values each object</div><canvas class="bars" style="aspect-ratio:16/6"></canvas>' +
    '<div class="result"></div>';
  el.querySelector("h2").textContent = run.label;
  panelsEl.appendChild(el);
  const q = s => el.querySelector(s);
  // trails per frame: positions since the last stage change
  let tr = [], cur = null;
  run.frames.forEach((f, i) => { if (f.pl !== cur) { tr = []; cur = f.pl; } tr.push(f.p); f._t0 = i - tr.length + 1; });
  return {run, room:q(".room"), cam:q(".cam"), dop:q(".dop"), bars:q(".bars"), su:q(".su"), tv:q(".tv"),
          res:q(".result"), stagelbl:q(".stagelbl")};
});

let C = {};
function readColours() {
  const s = getComputedStyle(document.documentElement);
  ["text","muted","line","panel","panel2","innate","self","accent","floor"].forEach(k => C[k] = s.getPropertyValue("--" + k).trim());
}
function fit(cv) {
  const dpr = window.devicePixelRatio || 1, w = Math.max(50, cv.clientWidth), h = Math.max(30, cv.clientHeight);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return {g, w, h};
}
function txt(g, s, x, y, col, align, size, bold) {
  g.fillStyle = col || C.text; g.textAlign = align || "left"; g.textBaseline = "middle";
  g.font = (bold ? "600 " : "") + (size || 12) + "px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
  g.fillText(s, x, y);
}
function drawRoom(p, fi) {
  const f = p.run.frames[fi], {g, w, h} = fit(p.room);
  g.clearRect(0, 0, w, h);
  p.stagelbl.textContent = (D.titles[f.st] || f.st) + " (top-down)";
  const H = D.half, sc = Math.min(w, h) / (2 * H + 0.1), ox = w / 2, oy = h / 2;
  const mx = x => ox + x * sc, my = y => oy - y * sc;
  g.fillStyle = C.floor; g.fillRect(mx(-H), my(H), 2 * H * sc, 2 * H * sc);
  g.strokeStyle = C.muted; g.lineWidth = 2; g.strokeRect(mx(-H), my(H), 2 * H * sc, 2 * H * sc);
  f.ob.forEach(o => {
    g.beginPath(); g.arc(mx(o[1]), my(o[2]), D.objR * sc, 0, 7); g.fillStyle = rgb(o[0]); g.fill();
    g.lineWidth = 1.5; g.strokeStyle = C.text; g.stroke();
    txt(g, D.names[o[0]], mx(o[1]), my(o[2]) - D.objR * sc - 9, C.text, "center", 12, true);
  });
  const fr = p.run.frames, t0 = Math.max(f._t0, fi - 400);
  g.beginPath();
  for (let i = t0; i <= fi; i++) { const q = fr[i].p; i === t0 ? g.moveTo(mx(q[0]), my(q[1])) : g.lineTo(mx(q[0]), my(q[1])); }
  g.strokeStyle = C.accent; g.globalAlpha = 0.55; g.lineWidth = 1.5; g.stroke(); g.globalAlpha = 1;
  const [x, y, th] = f.p, s = 0.06 * sc;
  // field of view
  g.beginPath(); g.moveTo(mx(x), my(y));
  g.arc(mx(x), my(y), 0.6 * sc, -th - 0.61, -th + 0.61); g.closePath();
  g.fillStyle = C.accent; g.globalAlpha = 0.12; g.fill(); g.globalAlpha = 1;
  g.save(); g.translate(mx(x), my(y)); g.rotate(-th);
  g.beginPath(); g.moveTo(s * 1.5, 0); g.lineTo(-s, s * 0.9); g.lineTo(-s * 0.4, 0); g.lineTo(-s, -s * 0.9); g.closePath();
  g.fillStyle = C.text; g.fill(); g.restore();
  if (f.a) { txt(g, "touched the apple" + (f.d[0] > 0 ? ": SUGAR" : " (no sugar)"), w / 2, 14, f.d[0] > 0 ? C.innate : C.muted, "center", 14, true); }
  const cmd = {f:"forward", l:"turn left", r:"turn right", s:"stop"}[f.c];
  txt(g, "command: " + cmd, 8, h - 10, C.muted, "left", 12);
}
function drawCam(p, fi) { const g = p.cam.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(camCanvas(p.run.frames[fi]), 0, 0); }
function drawDop(p, fi) {
  const {g, w, h} = fit(p.dop); g.clearRect(0, 0, w, h);
  const N = 300, L = 4, R = 4, T = 18, B = 4, pw = w - L - R, ph = h - T - B, y0 = T + ph, fr = p.run.frames;
  const a = Math.max(0, fi - N + 1), bw = pw / N;
  let last = null;
  for (let i = a; i <= fi; i++) {
    const f = fr[i], x = L + (i - a) * bw;
    if (f.st !== last && i > a) { g.strokeStyle = C.line; g.beginPath(); g.moveTo(x, T); g.lineTo(x, y0); g.stroke(); txt(g, f.st, x + 2, T + 6, C.muted, "left", 10); }
    last = f.st;
    const hi = ph * Math.min(1, f.d[0] / D.dmax), hs = ph * Math.min(1, Math.max(0, f.d[1]) / D.dmax);
    if (hs > 0) { g.fillStyle = C.self; g.fillRect(x, y0 - hs, Math.max(1, bw), hs); }
    if (hi > 0) { g.fillStyle = C.innate; g.fillRect(x, y0 - hi, Math.max(1.5, bw * 1.5), hi); }
  }
  g.strokeStyle = C.muted; g.beginPath(); g.moveTo(L, y0 + 0.5); g.lineTo(w - R, y0 + 0.5); g.stroke();
  txt(g, "from us (sugar)", L, 8, C.innate, "left", 12, true);
  txt(g, "from itself", w - R, 8, C.self, "right", 12, true);
}
function drawBars(p, fi) {
  const f = p.run.frames[fi], {g, w, h} = fit(p.bars); g.clearRect(0, 0, w, h);
  const n = D.names.length, rowH = h / n, labW = 50, valW = 46, bx = labW + 6, bw = w - bx - valW - 6;
  D.names.forEach((nm, i) => {
    const cy = rowH * (i + 0.5), v = f.v[i], bl = Math.max(0, bw * v / D.vmax);
    g.fillStyle = C.line; g.globalAlpha = 0.35; g.fillRect(bx, cy - rowH * 0.3, bw, rowH * 0.6); g.globalAlpha = 1;
    g.fillStyle = rgb(i); g.fillRect(bx, cy - rowH * 0.3, bl, rowH * 0.6);
    g.strokeStyle = C.text; g.lineWidth = 1; g.strokeRect(bx + 0.5, cy - rowH * 0.3 + 0.5, bl, rowH * 0.6);
    txt(g, nm, labW, cy, C.text, "right", 13, true);
    txt(g, v.toFixed(3), w - 4, cy, C.muted, "right", 12);
  });
  const tx = bx + bw * D.thr / D.vmax;
  g.strokeStyle = C.text; g.setLineDash([4, 3]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(tx, 0); g.lineTo(tx, h); g.stroke(); g.setLineDash([]);
}
function resultText(p, st) {
  const r = p.run.res, t = st === "card_test" ? r.card : r.box;
  if (st === "card_test") return t.first ? (t.reached ? "Went to the card." : "Went to the " + t.first + " (the wrong one).") : "Approached neither within the time limit.";
  return t.first ? ("Approached the " + t.first + ".") : "Approached neither (kept searching).";
}
function render(i) {
  readColours();
  const fi = Math.min(NF - 1, Math.max(0, Math.floor(i)));
  panels.forEach(p => {
    drawRoom(p, fi); drawCam(p, fi); drawDop(p, fi); drawBars(p, fi);
    const f = p.run.frames[fi];
    p.su.textContent = f.su; p.tv.textContent = f.v.filter(x => x > D.thr).length;
    const end = fi === NF - 1 || p.run.frames[fi + 1].st !== f.st || f.hold;
    p.res.textContent = (f.st.endsWith("_test") && end) ? resultText(p, f.st) : "";
  });
  const st = panels[0].run.frames[fi].st;
  const cap = document.getElementById("caption");
  cap.innerHTML = ""; const b = document.createElement("b"); b.textContent = D.titles[st] || st; cap.appendChild(b);
  cap.appendChild(document.createTextNode(CAPTION[st] || ""));
  scrub.value = fi;
}

const scrub = document.getElementById("scrub"), playBtn = document.getElementById("play"), speedSel = document.getElementById("speed");
scrub.max = NF - 1;
let pos = 0, playing = false, last = 0;
function setPlaying(v) {
  playing = v; playBtn.textContent = v ? "Pause" : "Play";
  if (v) { if (pos >= NF - 1) pos = 0; last = performance.now(); requestAnimationFrame(tick); }
}
function tick(now) {
  if (!playing) return;
  pos += (now - last) / 1000 * parseFloat(speedSel.value); last = now;
  if (pos >= NF - 1) { pos = NF - 1; render(pos); setPlaying(false); return; }
  render(pos); requestAnimationFrame(tick);
}
playBtn.onclick = () => setPlaying(!playing);
document.getElementById("restart").onclick = () => { pos = 0; render(pos); };
scrub.oninput = () => { pos = +scrub.value; render(pos); };
const themeSel = document.getElementById("theme");
function applyTheme() {
  const v = themeSel.value, dark = v === "dark" || (v === "auto" && window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark); render(pos);
}
themeSel.onchange = applyTheme;
document.addEventListener("keydown", e => {
  if (e.code === "Space" && !/^(BUTTON|SELECT|INPUT)$/.test(document.activeElement.tagName)) { e.preventDefault(); setPlaying(!playing); }
});
window.addEventListener("resize", () => render(pos));
if (window.matchMedia) matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
applyTheme();
</script>
</body>
</html>
"""


# =============================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring()")
    ap.add_argument("--noisy", action="store_true", help="pessimistic realism knobs (NOISY)")
    ap.add_argument("--learn-every", type=int, default=None,
                    help="learn on every k-th non-empty frame (default: learn when the centre view changes)")
    ap.add_argument("--wander", action="store_true", help="random short walks while searching")
    ap.add_argument("--variants", default="strict,natural")
    ap.add_argument("--replay", dest="replay", action="store_true", default=True)
    ap.add_argument("--no-replay", dest="replay", action="store_false")
    ap.add_argument("--replay-variant", default=None, help="default: the better-working variant")
    ap.add_argument("--out", default="roam_replay.html")
    a = ap.parse_args()

    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}\n"
                             "(flybrain_data lives in kit/.venv and needs the downloaded FlyWire data). "
                             "Run without --real to use the synthetic wiring.")
    else:
        wiring = synthetic_wiring()
    realism = NOISY if a.noisy else DEFAULT
    params = LoopParams()
    if a.learn_every:  # learn on every k-th non-empty frame instead of on view changes
        params = replace(params, learn_on="every", learn_every=a.learn_every)
    if a.wander:
        params = replace(params, wander=True)

    t0 = time.time()
    print(f"wiring: {wiring.source}; realism: {'NOISY' if a.noisy else 'default'} {realism}")
    print(f"loop: {params}")
    print("mean value of each object seen alone at 0.5 m (centre third), at the end of each stage")
    results = {}
    first = True
    for variant in a.variants.split(","):
        for lab, w in (("self-reward", wiring), ("no_feedback", control(wiring, "no_feedback"))):
            runs = [run_roam(w, s, variant, realism=realism, params=params, brain_kw=BRAIN_KW)
                    for s in range(a.seeds)]
            results[(variant, lab)] = runs
            summarise(f"{variant} {lab}", runs, show_head=first)
            first = False
    print(f"({time.time() - t0:.0f} s)")

    if a.replay:
        def score(v):
            rs = results.get((v, "self-reward"))
            return -1 if rs is None else sum(r["tests"]["card_test"]["reached"] for r in rs)
        v = a.replay_variant or max(a.variants.split(","), key=score)
        size, nf = write_replay(a.out, wiring, 0, v, realism, params, BRAIN_KW)
        print(f"wrote {a.out} ({size / 1e6:.2f} MB, {nf} frames per panel, variant {v}, seed 0)")




if __name__ == "__main__":
    main()


# =============================================================================== real dog
# Running on the real dog: brain_loop(body, brain, features_fn, n_ticks, sugar=...) is unchanged.
#   class RealBody(Body):
#       frame()   grab a camera frame (live_demo.make_source(...).read()), BGR -> RGB float 0..1
#       send(cmd) live_demo.BittleRobot(port=...).send(cmd)   (forward / left / right / stop)
#       ate()     True once per key press (the human gives sugar), or once when the apple's colour
#                 fills the centre third (live_demo extract()["fill"][1] > ~0.8 with an apple-hue max)
#   features_fn = lambda f: (lambda ex: (ex["feats"], ex["fill"]))(live_demo.extract(bgr(f), FeatureParams()))
# Between stages: rearrange the objects, pick the dog up, call brain.end_episode(), put it down, rerun.
# Timing: one loop tick = one command; with gaits that keep running (Bittle skills), keep the tick at the
# turn granularity used here (~10 deg per "left", ~6 cm per "forward") or rescale lost_ticks/ior_ticks.
