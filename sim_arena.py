"""Robot-dog arena simulator for the self-rewarding fly-brain demo.

A 2D floor, a forward camera rendered from simple bearing math, ready-made motion
skills (forward/left/right/stop), a background-immune colour-histogram feature
extractor, a value-comparing steering rule, and the full demo protocol.

    python3 sim_arena.py            # synthetic wiring vs no_feedback control, 10 seeds each
    python3 sim_arena.py --real     # use self_reward.real_wiring()
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np

from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring

N_BINS = 12  # hue bins = brain input size
COLOURS = {  # distinct, strongly saturated hues (the apple is a pink-magenta one)
    "apple": (0.90, 0.10, 0.90), "bowl": (0.90, 0.10, 0.10), "card": (0.10, 0.10, 0.90),
    "box": (0.10, 0.90, 0.10), "cup": (0.90, 0.90, 0.10),
}
OBJ_R = 0.10  # object radius in metres
CMDS = ("forward", "left", "right", "stop")


# ---------------------------------------------------------------------------- arena
@dataclass
class Obj:
    name: str
    rgb: tuple
    x: float
    y: float
    r: float = OBJ_R


@dataclass
class Arena:
    objects: list = field(default_factory=list)
    x: float = 0.0
    y: float = 0.0
    heading: float = np.pi / 2  # radians, CCW from +x; the dog starts facing +y
    seed: int = 0
    noise: float = 0.03         # per-pixel gaussian noise
    jitter: float = 0.05        # global brightness jitter (+-)
    bg: float = 0.55            # plain grey background
    fwd_step: float = 0.06      # metres per `forward`
    turn_step: float = np.deg2rad(10)  # radians per `left` / `right`
    motion_noise: float = 0.1   # relative std of step size / extra heading error

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)

    def add(self, name, x, y, rgb=None):
        self.objects.append(Obj(name, rgb or COLOURS[name], x, y))

    def pose(self, x, y, heading):
        self.x, self.y, self.heading = x, y, heading

    def dist(self, name):
        o = next(o for o in self.objects if o.name == name)
        return float(np.hypot(o.x - self.x, o.y - self.y))

    # ---- camera
    def render(self, width=96, height=24, fov_deg=70.0):
        """(H, W, 3) float image in 0..1. Nearer objects are bigger and occlude farther ones."""
        fov = np.deg2rad(fov_deg)
        ppr = width / fov                                    # pixels per radian
        img = np.empty((height, width, 3))
        img[:] = (self.bg + 0.05 * np.linspace(-1, 1, height))[:, None, None]  # mild floor shade
        yy, xx = np.mgrid[0:height, 0:width] + 0.5
        draw = []
        for o in self.objects:
            dx, dy = o.x - self.x, o.y - self.y
            d = max(np.hypot(dx, dy), o.r * 1.05)
            b = (np.arctan2(dy, dx) - self.heading + np.pi) % (2 * np.pi) - np.pi  # + = left
            draw.append((d, b, np.arcsin(min(o.r / d, 1.0)), o.rgb))
        for d, b, ang, rgb in sorted(draw, key=lambda t: -t[0]):  # far first, near paints over
            if abs(b) - ang > fov / 2:
                continue
            col = (fov / 2 - b) * ppr                        # left of image = positive bearing
            m = (xx - col) ** 2 + (yy - height / 2) ** 2 <= (ang * ppr) ** 2
            img[m] = rgb
        img = img * (1 + self.rng.uniform(-self.jitter, self.jitter))
        img += self.rng.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 1)

    # ---- motion skills (the brain only ever picks one of these)
    def move(self, cmd):
        n = 1 + self.motion_noise * self.rng.normal()
        if cmd == "forward":
            self.x += self.fwd_step * n * np.cos(self.heading)
            self.y += self.fwd_step * n * np.sin(self.heading)
            self.heading += self.rng.normal(0, self.motion_noise * 0.1)
        elif cmd in ("left", "right"):
            self.heading += (1 if cmd == "left" else -1) * self.turn_step * n
        elif cmd != "stop":
            raise ValueError(cmd)


# ------------------------------------------------------------------------- features
def object_mask(img, sat_min=0.3):
    """Object pixels = strongly saturated ones. The grey background (and noise) has ~0 saturation,
    so a shared background contributes nothing to the features."""
    return (img.max(-1) - img.min(-1)) > sat_min


def features(img, n_bins=N_BINS, min_px=4):
    """Hue histogram of object pixels, summing to 1 (so ~independent of distance). Zeros if empty."""
    m = object_mask(img)
    out = np.zeros(n_bins)
    if m.sum() < min_px:
        return out
    r, g, b = img[m].T
    mx, mn = img[m].max(-1), img[m].min(-1)
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    np.add.at(out, np.round(h * n_bins).astype(int) % n_bins, 1.0)  # bins centred on pure hues
    return out / out.sum()


def features_lcr(img, n_bins=N_BINS):
    """Feature vectors for the left / centre / right thirds of the image."""
    w = img.shape[1]
    return [features(img[:, i * w // 3:(i + 1) * w // 3], n_bins) for i in range(3)]


# --------------------------------------------------------------------------- steering
def steer(brain, img, learn=False, floor=0.02, stop_frac=0.8, margin=1.15, rel_floor=0.06):
    """Pick a motion command from the brain's predicted value of what is on each side.

    Values are small, so: ignore anything under `floor`, then compare sides relatively.
    No learning unless learn=True (then the centre view is fed to brain.step, no reward)."""
    feats = features_lcr(img)
    # "worth walking to" is judged relative to the best thing it has ever known
    floor = max(floor, rel_floor * getattr(brain, "v_peak", 0.0))
    if learn:
        brain.step(feats[1])
    seen = [f.sum() > 0 for f in feats]
    if not any(seen):
        return "left"  # nothing coloured in view: slow search turn
    v = np.array([brain.value(f) if s else -np.inf for f, s in zip(feats, seen)])
    best = int(np.argmax(v))
    if v[best] < floor:
        return "left"  # nothing valuable in view: keep searching
    w = img.shape[1]
    third = img[:, best * w // 3:(best + 1) * w // 3]
    # fill of the best third by its dominant colour only (a second object must not trigger a stop)
    if object_mask(third).mean() * feats[best].max() > stop_frac:
        return "stop"  # we are on top of it
    if v[1] * margin >= v[best]:  # centre is (nearly) best -> go
        return "forward"
    return "left" if best == 0 else "right"


# --------------------------------------------------------------------------- protocol
def _look(arena, obj_name, dist=0.5, rng=None):
    """Put one object in front of the dog (small distance/bearing jitter), render, extract features."""
    arena.objects = []
    arena.pose(0.0, 0.0, np.pi / 2)
    d = dist + (rng.uniform(-0.1, 0.1) if rng is not None else 0)
    a = np.pi / 2 + (rng.uniform(-0.08, 0.08) if rng is not None else 0)
    arena.add(obj_name, d * np.cos(a), d * np.sin(a))
    img = arena.render()
    return features(img), img


def _test(brain, arena, target, other, side, max_steps=80, reach=0.6, emit=None, label=""):
    """Dog starts 1 m from two objects at +-0.4 m, facing between them; steer without learning."""
    arena.objects = []
    arena.add(target, 0.4 * side, 1.0)
    arena.add(other, -0.4 * side, 1.0)
    arena.pose(0.0, 0.0, np.pi / 2 + arena.rng.normal(0, 0.05))
    steps = 0
    for steps in range(1, max_steps + 1):
        img = arena.render()
        cmd = steer(brain, img)
        if emit:
            emit({"kind": "move", "test": label, "cmd": cmd, "img": img,
                  "pose": (arena.x, arena.y, arena.heading),
                  "objects": [(o.name, o.x, o.y) for o in arena.objects]})
        if cmd == "stop":
            break
        arena.move(cmd)
    dt, do = arena.dist(target), arena.dist(other)
    return {"reached": bool(dt < reach), "approached_other": bool(do < reach),
            "steps": steps, "d_target": dt, "d_other": do}


def run_protocol(wiring: MBWiring = None, seed=0, verbose=False, n_bins=N_BINS,
                 make_brain=None, on_event=None, reps=12, sugar_reps=5):
    """The six demo steps: values before -> teach apple -> room A -> room B -> control -> tests.

    Works for any MBWiring, or for any learner via make_brain(n_bins, seed) -> object with
    step(x, sugar=0.0) -> dict (may be empty), end_episode() and value(x).
    on_event(dict) receives every look / episode end / value readout / test move (for replays)."""
    rng = np.random.default_rng(seed)
    arena = Arena(seed=seed)
    brain = make_brain(n_bins, seed) if make_brain else SelfRewardBrain(wiring, n_bins, seed=seed)
    emit = on_event or (lambda e: None)
    trace = []  # (phase, dopamine_innate, dopamine_self) per training step

    def readout(when):
        v = {n: float(brain.value(features_lcr_centre(arena, n))) for n in COLOURS}
        emit({"kind": "values", "when": when, "values": v})
        return v

    def step(phase, name, sugar=0.0):
        x, img = _look(arena, name, rng=rng)
        r = brain.step(x, sugar=sugar) or {}
        trace.append((phase, r.get("dopamine_innate", 0.0), r.get("dopamine_self", 0.0)))
        emit({"kind": "look", "phase": phase, "name": name, "sugar": sugar, "img": img,
              "result": r})

    def end(phase):
        brain.end_episode()
        emit({"kind": "end", "phase": phase,
              "values": {n: float(brain.value(features_lcr_centre(arena, n))) for n in COLOURS}})

    before = readout("before")  # step 1: it starts knowing nothing
    for _ in range(sugar_reps):  # step 2: apple + sugar, the only human reward
        step("teach", "apple", 1.0)
        end("teach")
    for _ in range(reps):  # step 3, room A: red bowl, then apple (no sugar)
        step("A", "bowl")
        step("A", "apple")
        end("A")
    for _ in range(reps):  # step 4, room B: blue card, then the empty bowl
        step("B", "card")
        step("B", "bowl")
        end("B")
    for _ in range(reps):  # control: green box alone
        step("ctrl", "box")
        end("ctrl")

    values = readout("after")
    side = 1 if seed % 2 == 0 else -1  # alternate which side the target is on
    out = {"values": values, "values_before": before, "trace": trace,  # step 5: behaviour
           "card_test": _test(brain, arena, "card", "cup", side, emit=emit, label="card_vs_cup"),
           "box_test": _test(brain, arena, "box", "cup", -side, emit=emit, label="box_vs_cup")}
    if verbose:
        print(f"seed {seed}: " + " ".join(f"{k}={v:.3f}" for k, v in values.items())
              + f" | card_test={out['card_test']} | box_test={out['box_test']}")
    return out


def features_lcr_centre(arena, name):
    """Centre-third features of `name` alone at 0.5 m straight ahead."""
    arena.objects = []
    arena.pose(0.0, 0.0, np.pi / 2)
    arena.add(name, 0.0, 0.5)
    return features_lcr(arena.render())[1]


# -------------------------------------------------------------------------------- main
def summarise(label, wiring, seeds):
    res = [run_protocol(wiring, seed=s) for s in range(seeds)]
    names = list(COLOURS)
    vals = {n: np.mean([r["values"][n] for r in res]) for n in names}
    card = sum(r["card_test"]["reached"] for r in res)
    box = sum(r["box_test"]["reached"] or r["box_test"]["approached_other"] for r in res)
    steps = np.mean([r["card_test"]["steps"] for r in res])
    dc = np.mean([r["card_test"]["d_target"] for r in res])
    print(f"{label:<14}" + "".join(f"{vals[n]:>8.3f}" for n in names)
          + f"{card:>6}/{seeds}{box:>7}/{seeds}{steps:>8.1f}{dc:>8.2f}")
    return res


def save_picture(path="arena.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = Arena(seed=1)
    a.add("card", -0.4, 1.0)
    a.add("cup", 0.4, 1.0)
    plt.imshow(a.render())
    plt.axis("off")
    plt.savefig(path, bbox_inches="tight")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring()")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--png", action="store_true", help="save a sample camera image (needs matplotlib)")
    a = ap.parse_args()
    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:  # data may be missing / loaders untested
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}")
    else:
        wiring = synthetic_wiring()
    if a.png:
        save_picture()
    print(f"wiring: {wiring.source}; mean value of each object seen alone at 0.5 m")
    print(f"{'':<14}" + "".join(f"{n:>8}" for n in COLOURS)
          + f"{'card→card':>10}{'box→any':>10}{'steps':>8}{'d_card':>8}")
    summarise("self-reward", wiring, a.seeds)
    summarise("no_feedback", control(wiring, "no_feedback"), a.seeds)
