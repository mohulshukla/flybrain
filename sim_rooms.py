"""Furnished-room version of the robot-dog arena: can the self-reward demo still work when the dog's
camera sees floors, walls and furniture instead of coloured balls on plain grey?

    python3 sim_rooms.py                       # extractors a,b,c x {self-reward, no_feedback}, 10 seeds
    kit/.venv/bin/python sim_rooms.py --real   # real FlyWire wiring (run from the repo root)
    python3 sim_rooms.py --room workshop       # force every stage into one room
    python3 sim_rooms.py --detail              # also print the value of every object/furniture piece

Extractors (all end in the same 12-bin hue histogram, so the brain's input format never changes):
  a  sim_arena.features untouched: hue histogram of ALL saturated pixels.
  b  segmentation: drop pixels matching the floor/wall colour (estimated from the frame edges), label
     connected components of saturated pixels, drop components touching the left/right image border,
     spanning > 60% of the width or covering > 60% of the frame, histogram the largest survivor.
  c  empty-room background subtraction (the room rendered without the small objects from the SAME pose).
     Only realistic for a stationary dog with a stored map/photo of the empty room; it gets the dog's
     pose for free, so treat it as an upper bound.
No extractor uses ground_truth_in_view() or object positions; those are used only to *score* them.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

import sim_arena as sa
from sim_arena import COLOURS, N_BINS, Arena, features, object_mask
from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring

ROOMS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rooms.json")
OBJECTS = list(COLOURS)
PHASES = ("teach", "A", "B", "ctrl", "test")


def load_rooms(path=ROOMS_PATH):
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------ arena
@dataclass
class RoomArena(Arena):
    """Arena + a furnished room. Camera at dog height; furniture = axis-aligned boxes from rooms.json."""
    room: str = "kitchen"
    rooms_path: str = ROOMS_PATH
    cam_h: float = 0.25        # camera height (m)
    dog_r: float = 0.12        # collision radius around the dog
    wall_margin: float = 0.10
    furniture: list = field(default_factory=list)

    def __post_init__(self):
        super().__post_init__()
        self.data = load_rooms(self.rooms_path)
        self.bounds = self.data["bounds"]
        self.set_room(self.room)

    def set_room(self, name):
        r = self.data["rooms"][name]
        self.room, self.label = name, r.get("label", name)
        self.floor_rgb = np.array(r["floor"]["rgb"], float)
        self.floor_kind = r["floor"].get("kind", "")
        self.wall_rgb = np.array(r["wall_rgb"], float)
        self.furniture = [dict(f) for f in r["furniture"]]
        self._labels, self._label_names = None, []

    def room_info(self):
        return {"room": self.room, "label": self.label, "floor_rgb": self.floor_rgb.tolist(),
                "floor_kind": self.floor_kind, "wall_rgb": self.wall_rgb.tolist(),
                "bounds": dict(self.bounds), "furniture": [dict(f) for f in self.furniture]}

    # ---- rendering
    def _compose(self, width, height, fov_deg, with_objects):
        W, H = width, height
        fov = np.deg2rad(fov_deg)
        ppr = W / fov
        fv = W / (2 * np.tan(fov / 2))                       # focal length in pixels (perpendicular depth)
        cols = np.arange(W) + 0.5
        boff = fov / 2 - cols / ppr                          # + = left of the optical axis
        ang = self.heading + boff
        dx, dy = np.cos(ang), np.sin(ang)
        cosb = np.cos(boff)
        yy = (np.arange(H) + 0.5)[:, None]
        horizon = H / 2
        names = ["floor", "wall"]
        img = np.empty((H, W, 3))
        shade = 1.0 + 0.04 * np.linspace(1, -1, H)           # mild: lighter far (horizon), darker near
        img[:] = self.floor_rgb[None, None, :] * shade[:, None, None]
        labels = np.zeros((H, W), int)
        zbuf = np.full((H, W), np.inf)

        def paint(rows_mask, depth_cols, rgb, label):
            m = rows_mask & (depth_cols[None, :] < zbuf)
            img[m] = rgb if np.ndim(rgb) == 1 else np.broadcast_to(rgb, img.shape)[m]
            labels[m] = label
            zbuf[m] = np.broadcast_to(depth_cols[None, :], zbuf.shape)[m]

        # walls: ray to the bounds rectangle
        b = self.bounds
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = np.where(dx > 0, (b["x_max"] - self.x) / dx, (b["x_min"] - self.x) / dx)
            ty = np.where(dy > 0, (b["y_max"] - self.y) / dy, (b["y_min"] - self.y) / dy)
        tx = np.where(np.isfinite(tx) & (tx > 0), tx, np.inf)
        ty = np.where(np.isfinite(ty) & (ty > 0), ty, np.inf)
        tw = np.minimum(tx, ty)
        wall_col = np.where((tx <= ty)[:, None], self.wall_rgb * 0.92, self.wall_rgb)  # x-walls a bit darker
        base = horizon + fv * self.cam_h / np.maximum(tw * cosb, 1e-3)
        m = yy <= base[None, :]
        img_wall = np.broadcast_to(wall_col[None, :, :], img.shape)
        img[m] = img_wall[m]
        labels[m] = 1
        zbuf[m] = np.broadcast_to(tw[None, :], zbuf.shape)[m]

        # furniture boxes
        for f in self.furniture:
            names.append(f["name"])
            lab = len(names) - 1
            hx, hy = f["w"] / 2, f["d"] / 2
            ox, oy = f["x"] - self.x, f["y"] - self.y
            if abs(ox) < hx and abs(oy) < hy:
                continue                                    # camera inside the box
            with np.errstate(divide="ignore", invalid="ignore"):
                t1x, t2x = (ox - hx) / dx, (ox + hx) / dx
                t1y, t2y = (oy - hy) / dy, (oy + hy) / dy
            t1x, t2x = np.minimum(t1x, t2x), np.maximum(t1x, t2x)
            t1y, t2y = np.minimum(t1y, t2y), np.maximum(t1y, t2y)
            # a ray parallel to a slab: inside -> (-inf, inf), outside -> miss
            par_x, par_y = np.abs(dx) < 1e-12, np.abs(dy) < 1e-12
            t1x = np.where(par_x, np.where(abs(ox) < hx, -np.inf, np.inf), t1x)
            t2x = np.where(par_x, np.where(abs(ox) < hx, np.inf, -np.inf), t2x)
            t1y = np.where(par_y, np.where(abs(oy) < hy, -np.inf, np.inf), t1y)
            t2y = np.where(par_y, np.where(abs(oy) < hy, np.inf, -np.inf), t2y)
            tn, tf = np.maximum(t1x, t1y), np.minimum(t2x, t2y)
            hit = (tn > 0) & (tn < tf) & np.isfinite(tn)
            if not hit.any():
                continue
            t = np.where(hit, tn, np.inf)
            dp = np.maximum(t * cosb, 1e-3)
            top = horizon - fv * (f["h"] - self.cam_h) / dp
            bot = horizon + fv * self.cam_h / dp
            rows = (yy >= top[None, :]) & (yy <= bot[None, :]) & hit[None, :]
            face = np.where((t1x >= t1y)[:, None], 0.9, 1.0)           # x-facing faces a bit darker
            colr = np.array(f["rgb"], float)[None, :] * face
            paint(rows, t, np.broadcast_to(colr[None, :, :], img.shape), lab)

        # small objects (discs like sim_arena)
        if with_objects:
            for o in self.objects:
                names.append(o.name)
                lab = len(names) - 1
                ox, oy = o.x - self.x, o.y - self.y
                d = max(np.hypot(ox, oy), o.r * 1.05)
                bb = (np.arctan2(oy, ox) - self.heading + np.pi) % (2 * np.pi) - np.pi
                a = np.arcsin(min(o.r / d, 1.0))
                if abs(bb) - a > fov / 2:
                    continue
                col = (fov / 2 - bb) * ppr
                xx = cols[None, :]
                disc = (xx - col) ** 2 + (yy - H / 2) ** 2 <= (a * ppr) ** 2
                paint(disc, np.full(W, d), np.array(o.rgb, float), lab)
        return img, labels, names

    def render(self, width=96, height=24, fov_deg=70.0):
        img, self._labels, self._label_names = self._compose(width, height, fov_deg, True)
        img = img * (1 + self.rng.uniform(-self.jitter, self.jitter))
        img += self.rng.normal(0, self.noise, img.shape)
        return np.clip(img, 0, 1)

    def render_empty(self, width=96, height=24, fov_deg=70.0):
        """The room without the small objects, noise-free, from the current pose (for extractor c)."""
        return np.clip(self._compose(width, height, fov_deg, False)[0], 0, 1)

    def ground_truth_in_view(self):
        """EVALUATION ONLY. {name: bool mask} of everything visible in the last render() (objects,
        furniture, plus 'floor' and 'wall')."""
        if self._labels is None:
            return {}
        out = {}
        for i, n in enumerate(self._label_names):
            m = self._labels == i
            if m.any():
                out[n] = m
        return out

    # ---- collision
    def blocked(self, x, y):
        b, mg = self.bounds, self.wall_margin
        if not (b["x_min"] + mg < x < b["x_max"] - mg and b["y_min"] + mg < y < b["y_max"] - mg):
            return True
        for f in self.furniture:
            if abs(x - f["x"]) < f["w"] / 2 + self.dog_r and abs(y - f["y"]) < f["d"] / 2 + self.dog_r:
                return True
        return False

    def move(self, cmd):
        x0, y0 = self.x, self.y
        super().move(cmd)
        if (self.x, self.y) != (x0, y0) and self.blocked(self.x, self.y):
            self.x, self.y = x0, y0                           # bump: heading change kept, position not

    def dist_to(self, thing):
        """Distance from the dog to a named object (centre) or furniture piece (box edge); None if unknown."""
        for o in self.objects:
            if o.name == thing:
                return float(np.hypot(o.x - self.x, o.y - self.y))
        for f in self.furniture:
            if f["name"] == thing:
                return float(np.hypot(max(abs(self.x - f["x"]) - f["w"] / 2, 0),
                                      max(abs(self.y - f["y"]) - f["d"] / 2, 0)))
        return None


# ------------------------------------------------------------------------------- extractors
def components(mask):
    """4-connected components of a bool image -> list of (ys, xs). Pure numpy/python."""
    H, W = mask.shape
    flat = mask.ravel().copy()
    out = []
    for s in np.flatnonzero(flat):
        if not flat[s]:
            continue
        flat[s] = False
        stack, comp = [s], []
        while stack:
            p = stack.pop()
            comp.append(p)
            r, c = divmod(p, W)
            if c > 0 and flat[p - 1]:
                flat[p - 1] = False; stack.append(p - 1)
            if c < W - 1 and flat[p + 1]:
                flat[p + 1] = False; stack.append(p + 1)
            if r > 0 and flat[p - W]:
                flat[p - W] = False; stack.append(p - W)
            if r < H - 1 and flat[p + W]:
                flat[p + W] = False; stack.append(p + W)
        comp = np.array(comp)
        out.append((comp // W, comp % W))
    return out


def _chroma(c):
    return c / np.maximum(c.sum(-1, keepdims=True), 1e-6)


def colour_match(img, est, chroma_tol=0.08, lum_tol=0.2):
    """Pixels whose colour matches `est` (a dominant surface colour): similar chromaticity AND brightness."""
    dc = np.abs(_chroma(img) - _chroma(est)).max(-1)
    dl = np.abs(img.mean(-1) - est.mean())
    return (dc < chroma_tol) & (dl < lum_tol)


class Extractor:
    """thirds(img) -> [(vec, mask|None, fill)] x3 ; full(img) -> (vec, mask|None). `mask` is the pixel
    set the vector was computed from (kept for scoring only). steer_info -> (cmd, mask of the chosen third)."""
    name = "?"
    n_bins = N_BINS

    def bind(self, arena):
        self.arena = arena
        return self

    def __call__(self, img):
        return self.full(img)[0]

    def lcr(self, img):
        return [t[0] for t in self.thirds(img)]

    def steer_info(self, brain, img, floor=0.02, stop_frac=0.8, margin=1.15):
        """Same rule as sim_arena.steer, on this extractor's thirds."""
        T = self.thirds(img)
        seen = [t[0].sum() > 0 for t in T]
        if not any(seen):
            return "left", None
        v = np.array([brain.value(t[0]) if s else -np.inf for t, s in zip(T, seen)])
        best = int(np.argmax(v))
        mask = T[best][1]
        if v[best] < floor:
            return "left", mask
        if T[best][2] > stop_frac:
            return "stop", mask
        if v[1] * margin >= v[best]:
            return "forward", mask
        return ("left" if best == 0 else "right"), mask

    def steer(self, brain, img):
        return self.steer_info(brain, img)[0]


class RawFeatures(Extractor):
    """(a) sim_arena.features exactly as it is."""
    name = "a:raw"

    def thirds(self, img):
        H, W = img.shape[:2]
        out = []
        for i in range(3):
            a, b = i * W // 3, (i + 1) * W // 3
            vec = features(img[:, a:b], self.n_bins)
            m = np.zeros((H, W), bool)
            m[:, a:b] = object_mask(img[:, a:b])
            seen = vec.sum() > 0
            out.append((vec, m if seen else None, float(m[:, a:b].mean() * vec.max()) if seen else 0.0))
        return out

    def full(self, img):
        vec = features(img, self.n_bins)
        return vec, (object_mask(img) if vec.sum() > 0 else None)


class BlobExtractor(Extractor):
    min_px = 8

    def candidates(self, img):  # -> list of (ys, xs)
        raise NotImplementedError

    def _vec(self, img, mask):
        return features(np.where(mask[..., None], img, 0.55), self.n_bins)  # same hist/normalisation

    def _mask(self, shape, blob):
        m = np.zeros(shape, bool)
        m[blob[0], blob[1]] = True
        return m

    def thirds(self, img):
        H, W = img.shape[:2]
        blobs = self.candidates(img)
        out = []
        for i in range(3):
            a, b = i * W // 3, (i + 1) * W // 3
            inside = [bl for bl in blobs if a <= bl[1].mean() < b]
            if not inside:
                out.append((np.zeros(self.n_bins), None, 0.0))
                continue
            bl = max(inside, key=lambda t: len(t[0]))
            m = self._mask((H, W), bl)
            vec = self._vec(img, m)
            out.append((vec, m, float(m[:, a:b].mean() * vec.max())))
        return out

    def full(self, img):
        blobs = self.candidates(img)
        if not blobs:
            return np.zeros(self.n_bins), None
        m = self._mask(img.shape[:2], max(blobs, key=lambda t: len(t[0])))
        return self._vec(img, m), m


class SegmentFeatures(BlobExtractor):
    """(b) segmentation without ground truth. Steps: saturated pixels (as sim_arena) minus pixels that
    match the dominant floor colour (median of the bottom 2 rows) or wall colour (median of the top 2
    rows); connected components; reject components touching the left/right border, wider than 60% of
    the image, or covering more than 60% of it, or smaller than min_px; the largest survivor is 'the
    thing in front of me'."""
    name = "b:segment"

    def __init__(self, max_width=0.6, max_area=0.6):
        self.max_width, self.max_area = max_width, max_area

    def candidates(self, img):
        H, W = img.shape[:2]
        floor = np.median(img[-2:].reshape(-1, 3), axis=0)
        wall = np.median(img[:2].reshape(-1, 3), axis=0)
        m = object_mask(img) & ~colour_match(img, floor) & ~colour_match(img, wall)
        out = []
        for ys, xs in components(m):
            if len(ys) < self.min_px or xs.min() == 0 or xs.max() == W - 1:
                continue
            if xs.max() - xs.min() + 1 > self.max_width * W or len(ys) > self.max_area * H * W:
                continue
            out.append((ys, xs))
        return out


class BackgroundSubtract(BlobExtractor):
    """(c) |frame - empty room from the same pose| > 0.2 on saturated pixels, largest component."""
    name = "c:bgsub"

    def candidates(self, img):
        bg = self.arena.render_empty(img.shape[1], img.shape[0])
        m = (np.abs(img - bg).max(-1) > 0.2) & object_mask(img)
        return [(ys, xs) for ys, xs in components(m) if len(ys) >= self.min_px]


class FnExtractor(Extractor):
    """Wrap user-supplied features_fn / features_lcr_fn / steer_fn (no pixel masks, so no lock-on scoring)."""
    name = "fn"

    def __init__(self, features_fn, features_lcr_fn=None, steer_fn=None):
        self.f, self.l, self.s = features_fn, features_lcr_fn or sa.features_lcr, steer_fn

    def full(self, img):
        return self.f(img), None

    def thirds(self, img):
        return [(v, None, 0.0) for v in self.l(img)]

    def steer_info(self, brain, img, **kw):
        return (self.s(brain, img) if self.s else sa.steer(brain, img)), None


EXTRACTORS = {"a": RawFeatures, "b": SegmentFeatures, "c": BackgroundSubtract}


# ---------------------------------------------------------------------- scoring (evaluation)
def lock_of(arena, mask, intended=None):
    """Which ground-truth thing owns the majority of the extractor's chosen pixels (evaluation only)."""
    if mask is None or arena._labels is None or not mask.any():
        return {"name": None, "purity": 0.0, "intended": False, "n_px": 0}
    ids = arena._labels[mask]
    cnt = np.bincount(ids, minlength=len(arena._label_names))
    name = arena._label_names[int(cnt.argmax())]
    pur = float(cnt[arena._label_names.index(intended)] / cnt.sum()) if intended in arena._label_names else 0.0
    return {"name": name, "purity": pur, "intended": name == intended, "n_px": int(mask.sum())}


def lock_kind(lock, arena):
    n = lock["name"]
    if n is None:
        return "none"
    if n in OBJECTS:
        return "object"
    return "surface" if n in ("floor", "wall") else "furniture"


# --------------------------------------------------------------------------- readouts
def _view_objects(arena, name, dist=0.5):
    arena.objects = []
    arena.pose(0.0, 0.0, np.pi / 2)
    arena.add(name, 0.0, dist)


def val(brain, vec):
    """Brain value of a view; 0.0 if the extractor reported nothing (an all-zero vector is NOT 'valueless'
    to the brain, steer ignores such views, so we do too)."""
    return float(brain.value(vec)) if vec.sum() > 0 else 0.0


def object_values(arena, brain, ext):
    """Value of each object seen alone 0.5 m ahead (centre third), with this room's furniture present."""
    v = {}
    for n in OBJECTS:
        _view_objects(arena, n)
        v[n] = val(brain, ext.thirds(arena.render())[1][0])
    arena.objects = []
    return v


def furniture_viewpoint(arena, f):
    c = np.array([f["x"], f["y"]])
    u = -c / np.linalg.norm(c) if np.linalg.norm(c) > 0.3 else np.array([0.0, -1.0])
    p = c + u * (0.9 + 0.5 * max(f["w"], f["d"]))
    b = arena.bounds
    p = np.array([np.clip(p[0], b["x_min"] + 0.2, b["x_max"] - 0.2), np.clip(p[1], b["y_min"] + 0.2, b["y_max"] - 0.2)])
    return p[0], p[1], float(np.arctan2(c[1] - p[1], c[0] - p[0]))


def furniture_values(arena, brain, ext):
    """Value of each furniture piece of the current room seen ALONE (other furniture removed; walls/floor
    stay) from a viewpoint ~0.9 m in front of it, facing it. Value = max over the three view thirds."""
    full = arena.furniture
    out = {}
    arena.objects = []
    for f in full:
        arena.furniture = [f]
        arena.pose(*furniture_viewpoint(arena, f))
        T = ext.thirds(arena.render())
        out[f["name"]] = max(val(brain, t[0]) for t in T)
    arena.furniture = full
    arena.pose(0.0, 0.0, np.pi / 2)
    return out


def empty_value(arena, brain, ext):
    arena.objects = []
    arena.pose(0.0, 0.0, np.pi / 2)
    full = arena.furniture
    arena.furniture = []
    T = ext.thirds(arena.render())
    arena.furniture = full
    return max(val(brain, t[0]) for t in T)


# --------------------------------------------------------------------------- protocol
def _test_rooms(brain, arena, ext, target, other, side, emit, label, max_steps=80, reach=0.6):
    """Like sim_arena._test (dog 1 m from two objects at +-0.4 m, steer without learning) in a furnished room."""
    arena.objects = []
    arena.add(target, 0.4 * side, 1.0)
    arena.add(other, -0.4 * side, 1.0)
    arena.pose(0.0, 0.0, np.pi / 2 + arena.rng.normal(0, 0.05))
    locks, cmd, steps = Counter(), "?", 0
    for steps in range(1, max_steps + 1):
        img = arena.render()
        cmd, mask = ext.steer_info(brain, img)
        lk = lock_of(arena, mask, target)
        locks[lk["name"] or "none"] += 1
        emit({"kind": "move", "room": arena.room, "test": label, "cmd": cmd, "img": img, "lock": lk,
              "pose": (arena.x, arena.y, arena.heading),
              "objects": [(o.name, o.x, o.y) for o in arena.objects]})
        if cmd == "stop":
            break
        arena.move(cmd)
    dt, do = arena.dist_to(target), arena.dist_to(other)
    near = {o.name: arena.dist_to(o.name) for o in arena.objects}
    near.update({f["name"]: arena.dist_to(f["name"]) for f in arena.furniture})
    near = sorted([(n, d) for n, d in near.items() if d < (reach if n in OBJECTS else 0.3)], key=lambda t: t[1])
    last = lk["name"]
    others = [n for n, _ in near if n != target]
    # where the dog ended up: something within reach, else what it had locked onto when it stopped
    dest = (target if dt < reach else others[0] if others else
            (last + " (stopped, not within reach)" if cmd == "stop" and last else
             "nowhere (stopped)" if cmd == "stop" else "nowhere (timeout)"))
    res = {"reached": bool(dt < reach), "approached_other": bool(do < reach), "steps": steps,
           "d_target": dt, "d_other": do, "stopped": cmd == "stop", "near": near,
           "ended_near": others, "destination": dest, "lock_counts": dict(locks)}
    emit({"kind": "test_end", "room": arena.room, "test": label, **res})
    return res


def run_protocol_rooms(wiring: MBWiring = None, seed=0, make_brain=None, on_event=None, features_fn=None,
                       features_lcr_fn=None, steer_fn=None, rooms=None, reps=12, sugar_reps=5,
                       extractor=None, n_bins=N_BINS, rooms_path=ROOMS_PATH):
    """sim_arena.run_protocol, step for step, in furnished rooms.

    rooms: None -> rooms.json stage_rooms; a room name -> every stage there; or {phase: room} overrides.
    Vision: pass `extractor` (an Extractor) or features_fn/features_lcr_fn/steer_fn (functions; then no
    lock-on scoring); default is extractor (a), sim_arena's own features.
    Events (all carry "room"): "room" (on every room change: floor_rgb, wall_rgb, bounds, furniture list),
    "values" (when=before/after, 5 objects), "look" (phase, name, sugar, img, result, lock), "end"
    (phase, values), "values_all" (objects per room + furniture + empty views), "move" (test, cmd, img,
    pose, objects, lock) and "test_end"."""
    rng = np.random.default_rng(seed)
    arena = RoomArena(seed=seed, rooms_path=rooms_path)
    stage = dict(arena.data["stage_rooms"])
    if isinstance(rooms, str):
        stage = {p: rooms for p in PHASES}
    elif rooms:
        stage.update(rooms)
    if extractor is None:
        extractor = FnExtractor(features_fn, features_lcr_fn, steer_fn) if features_fn else RawFeatures()
    extractor.n_bins = n_bins
    ext = extractor.bind(arena)
    brain = make_brain(n_bins, seed) if make_brain else SelfRewardBrain(wiring, n_bins, seed=seed)
    emit = on_event or (lambda e: None)
    trace, train_locks = [], []

    def enter(phase):
        if arena.room != stage[phase] or not getattr(arena, "_announced", False):
            arena.set_room(stage[phase])
            arena._announced = True
            emit({"kind": "room", "phase": phase, **arena.room_info()})

    def step(phase, name, sugar=0.0):
        arena.objects = []
        arena.pose(0.0, 0.0, np.pi / 2)
        d, a = 0.5 + rng.uniform(-0.1, 0.1), np.pi / 2 + rng.uniform(-0.08, 0.08)
        arena.add(name, d * np.cos(a), d * np.sin(a))
        img = arena.render()
        x, mask = ext.full(img)
        lk = lock_of(arena, mask, name)
        train_locks.append((phase, name, lk, lock_kind(lk, arena)))
        r = brain.step(x, sugar=sugar) or {}
        trace.append((phase, r.get("dopamine_innate", 0.0), r.get("dopamine_self", 0.0)))
        emit({"kind": "look", "room": arena.room, "phase": phase, "name": name, "sugar": sugar, "img": img,
              "result": r, "lock": lk})

    def end(phase):
        brain.end_episode()
        if on_event:  # (costly: 5 renders) only when someone is listening; own rng so runs are identical
            keep, arena.rng = arena.rng, np.random.default_rng(0)
            emit({"kind": "end", "room": arena.room, "phase": phase, "values": object_values(arena, brain, ext)})
            arena.rng = keep

    def readout(when):
        v = object_values(arena, brain, ext)
        emit({"kind": "values", "room": arena.room, "when": when, "values": v})
        return v

    enter("teach")
    before = readout("before")
    for _ in range(sugar_reps):
        step("teach", "apple", 1.0)
        end("teach")
    enter("A")
    for _ in range(reps):
        step("A", "bowl")
        step("A", "apple")
        end("A")
    enter("B")
    for _ in range(reps):
        step("B", "card")
        step("B", "bowl")
        end("B")
    enter("ctrl")
    for _ in range(reps):
        step("ctrl", "box")
        end("ctrl")

    # everything-in-every-room readout (extractor + brain only)
    by_room, furn, empty = {}, {}, {}
    for rn in dict.fromkeys(arena.data["rooms"]):
        arena.set_room(rn)
        by_room[rn] = object_values(arena, brain, ext)
        furn.update(furniture_values(arena, brain, ext))
        empty[rn] = empty_value(arena, brain, ext)
    emit({"kind": "values_all", "room": arena.room, "objects_by_room": by_room, "furniture": furn, "empty": empty})
    arena._announced = False
    enter("test")
    values = readout("after")
    side = 1 if seed % 2 == 0 else -1
    card = _test_rooms(brain, arena, ext, "card", "cup", side, emit, "card_vs_cup")
    box = _test_rooms(brain, arena, ext, "box", "cup", -side, emit, "box_vs_cup")
    return {"values": values, "values_before": before, "trace": trace,
            "values_by_room": by_room,
            "values_mean": {n: float(np.mean([by_room[r][n] for r in by_room])) for n in OBJECTS},
            "furniture_values": furn, "empty_values": empty,
            "train_locks": train_locks, "card_test": card, "box_test": box}


# -------------------------------------------------------------------------------- report
def run_many(wiring, ext_key, seeds, rooms=None):
    res = []
    for s in range(seeds):
        res.append(run_protocol_rooms(wiring, seed=s, extractor=EXTRACTORS[ext_key](), rooms=rooms))
    return res


def summarise(res, N):
    vals = {n: np.mean([r["values_mean"][n] for r in res]) for n in OBJECTS}
    fv = {k: np.mean([r["furniture_values"][k] for r in res]) for k in res[0]["furniture_values"]}
    top = max(fv, key=fv.get)
    kinds = Counter(k for r in res for (_, _, _, k) in r["train_locks"])
    nl = sum(kinds.values())
    intended = np.mean([lk["intended"] for r in res for (_, _, lk, _) in r["train_locks"]])
    purity = np.mean([lk["purity"] for r in res for (_, _, lk, _) in r["train_locks"]])
    card = sum(r["card_test"]["reached"] for r in res)
    else_ = Counter()
    for r in res:
        t = r["card_test"]
        if not t["reached"]:
            else_[t["destination"]] += 1
    box_f = Counter()
    for r in res:
        t = r["box_test"]
        if not t["destination"].startswith("nowhere (timeout"):
            box_f[t["destination"]] += 1
    box_any = sum(1 for r in res if not r["box_test"]["destination"].startswith("nowhere (timeout"))
    tl = Counter()
    for r in res:
        for t in ("card_test", "box_test"):
            for k, c in r[t]["lock_counts"].items():
                tl["object" if k in OBJECTS else "none" if k == "none" else "surface" if k in ("floor", "wall") else "furniture"] += c
    return {"vals": vals, "fv": fv, "top": top, "topv": fv[top], "intended": intended, "purity": purity,
            "kinds": {k: v / nl for k, v in kinds.items()}, "card": card, "else": else_, "box_any": box_any,
            "box_f": box_f, "test_lock": {k: v / max(sum(tl.values()), 1) for k, v in tl.items()},
            "empty": np.mean([np.mean(list(r["empty_values"].values())) for r in res])}


def print_table(rows, N):
    hdr = (f"{'extractor / wiring':<22}" + "".join(f"{n:>7}" for n in OBJECTS)
           + f"  {'top furniture (mean value)':<27}{'lock=obj':>9}{'on furn':>8}{'on floor/wall':>14}"
           + f"{'card->card':>11}{'box->any':>9}")
    print(hdr)
    print("-" * len(hdr))
    for label, s in rows:
        k = s["kinds"]
        print(f"{label:<22}" + "".join(f"{s['vals'][n]:>7.3f}" for n in OBJECTS)
              + f"  {s['top'] + ' ' + format(s['topv'], '.3f'):<27}{s['intended'] * 100:>8.0f}%"
              + f"{k.get('furniture', 0) * 100:>7.0f}%{k.get('surface', 0) * 100:>13.0f}%"
              + f"{s['card']:>8}/{N}{s['box_any']:>6}/{N}")
    print("\ncard test, runs where the dog did NOT reach the card (where it ended up):")
    for label, s in rows:
        print(f"  {label:<22}" + (", ".join(f"{n} x{c}" for n, c in s["else"].most_common()) or "-"))
    print("box test, where the dog walked/stopped (should be none; timeout = never settled):")
    for label, s in rows:
        print(f"  {label:<22}" + (", ".join(f"{n} x{c}" for n, c in s["box_f"].most_common()) or "-"))
    print("test-phase look target (share of steer steps whose chosen blob is mostly this):")
    for label, s in rows:
        print(f"  {label:<22}" + ", ".join(f"{k} {v * 100:.0f}%" for k, v in sorted(s["test_lock"].items())))


def print_detail(label, s):
    print(f"\n{label}: furniture value (mean over seeds), empty-room view {s['empty']:.3f}, "
          f"training-look lock-on purity {s['purity']:.2f}")
    print("  " + "  ".join(f"{k}={v:.3f}" for k, v in sorted(s["fv"].items(), key=lambda t: -t[1])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring()")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--room", default=None, help="force every stage into this room")
    ap.add_argument("--ext", default="abc", help="which extractors to run (letters from a,b,c)")
    ap.add_argument("--detail", action="store_true", help="print every furniture piece's value")
    a = ap.parse_args()
    if a.real:
        from self_reward import real_wiring
        wiring = real_wiring()
        assert isinstance(wiring, MBWiring)
    else:
        wiring = synthetic_wiring()
    t0 = time.time()
    print(f"wiring: {wiring.source}; rooms: {a.room or 'per stage_rooms (kitchen/living_room/workshop)'}; "
          f"{a.seeds} seeds. Object values = mean over the 4 rooms, each seen alone 0.5 m ahead.")
    rows, detail = [], []
    for k in a.ext:
        for wl, w in (("self-reward", wiring), ("no_feedback", control(wiring, "no_feedback"))):
            s = summarise(run_many(w, k, a.seeds, a.room), a.seeds)
            rows.append((f"{EXTRACTORS[k].name} {wl}", s))
            detail.append((f"{EXTRACTORS[k].name} {wl}", s))
    print_table(rows, a.seeds)
    if a.detail:
        for l, s in detail:
            print_detail(l, s)
    print(f"\n[{time.time() - t0:.0f}s]  c = background subtraction: stationary dog + stored empty-room view only.")


if __name__ == "__main__":
    main()
