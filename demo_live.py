"""LIVE demo server: the fly-brain dog learns in real time and every tick is streamed to a web page.

Nothing is precomputed. A sim thread owns the brain and the body, advances at --tps ticks/second and
emits one JSON frame per tick over Server-Sent Events. Every restart draws a new seed from the clock
(unless --seed / a restart seed is given): start poses, object positions in each room, the order of
the middle rooms, the order of the tests, camera noise and brightness jitter all change, so runs
differ. Failures are not hidden: if a test is failed the stream shows it.

    python3 demo_live.py                       # synthetic wiring, http://localhost:8792/
    python3 demo_live.py --real                # FlyWire v783 mushroom body (mb_wiring_flywire783.npz)
    python3 demo_live.py --real --seed 42 --tps 12 --compare          # loop-cut twin (= --compare cut)
    python3 demo_live.py --real --compare mlp                         # standard network baseline in lockstep
    python3 demo_live.py --real --bench 300    # measure achievable ticks/sec (no server), then exit
    python3 demo_live.py --real --eyes photo [--eyes-desc hybrid|color|cnn] [--compare cut|mlp|lineartd]
                                               # photo_sim's 320x240 photo camera + pretrained eyes

EYES. --eyes color (default): roam_sim's 96x24 colour-disc camera, hue-histogram parts (12 inputs).
--eyes photo (needs --real): photo_sim.PhotoBody renders a 320x240 first-person photo-sprite image per
room; photo_sim.PhotoEyes (background subtraction against the empty-room render -> masks -> colour+CNN
descriptor -> fixed projection onto the 685 PNs) gives the parts; brains are photo_sim.make_brain
(685 inputs, identity retina, sparse kc_pn); training = photo_sim.train_reward_photo (contrast 1.5);
loop params + group_gap=20, ior_thr=1.0; value read-outs = mean of brain.value over photo_sim.readout_x
(each object alone at 0.5 and 0.9 m). Baselines in photo mode get the same 685-d PN vector (MLP hidden
size re-matched to the fly's learnable synapses; learning rates are baselines.CHOSEN_LR, tuned on the
colour features, NOT re-tuned for photo inputs). Photo mode is weaker than colour mode (see report).

    stdlib only (http.server, threading, json, zlib); numpy + scipy as the rest of the repo.

Endpoints
    GET  /           the page file (--page, default demo_show_live.html), else redirect to /debug
    GET  /debug      tiny built-in check page (top-down canvas, camera strip, values, control buttons)
    GET  /events     Server-Sent Events stream (see EVENTS)
    GET  /state      current state JSON (same as the "state" object below)
    POST /control    JSON command (see CONTROLS); answers {"ok": bool, "state": {...}, "error"?: str}
    GET  /<file>     other files in this folder with .html .js .json .css .png extensions (e.g. vendor/three.module.min.js)
    All responses carry Access-Control-Allow-Origin: * (a page on localhost:8791 can connect).

THE STORY (one run; roam_sim's walk story, driven tick by tick)
    stage "train"    reward training: n_train photos of the apple WITH sugar (the only innate reward)
                     plus unrewarded photos of neutral things (roam_sim.train_reward). One photo = one tick.
    stage "check"    kitchen floor, an apple roughly ahead: does it walk to it? (n_check put-downs)
    rooms            roam_sim.ROUTES[--route] (default "journey": kitchen, living_room, workshop);
                     first room fixed, the rest shuffled per run. Each room = roam_sim.JOURNEY[key]:
                     `puts` put-downs of `ticks` ticks; the dog walks and learns continuously
                     (brain_loop, part vision walk_parts -> brain.see). Object clusters are jittered
                     +-0.2 m and the room is mirrored left/right with p=0.5.
                     --variant natural (default): EATING fruit (roam_sim.WALK_FOODS: apple, orange) gives
                     sugar and the fruit disappears until the next put-down; bowls/mats/cups never give sugar.
                     --variant strict: no sugar at all after reward training.
                     Body = roam_sim.SimBody exactly as run_walk builds it (foods=WALK_FOODS, consume=True,
                     climb=True): arriving at a bowl/cup rim makes the body climb on for a few ticks and
                     eat any fruit inside; mats are walkable. Start pose 1.0-1.7 m from the main group,
                     heading off it by 0.3 rad..180 deg (often facing away: it has to search).
                     Loop settings = roam_sim.walk_loop_params() (so roam_sim's choice of search="turn" or
                     "explore" is followed; --search overrides).
    tests            roam_sim.WALK_TESTS in random order, room roam_sim.TEST_ROOM, learning OFF,
                     random sides; result = which group the dog reached first (or none in test_ticks).
                     As run_walk: in tests body.foods, body.climb = (), False (no eating, no climbing).
                     "headline" (bowl with an orange vs a cup) is THE test. Control tests are reported
                     apart, not in `passed`: box_vs_cup (negative control), apple_vs_cup (positive
                     control: the fruit it was trained on), plus any roam_sim.CONTROL_TESTS.
                     With a comparison learner, after each test it walks the same test (same layout and
                     put-down pose) on its own twin body, steered by ITS values (not streamed per tick:
                     its path comes in the test_result mark). Like-for-like: its twin body is a copy of
                     the fly's body at the put-down (same noise streams), its loop rng a copy of the fly's,
                     and its relative steering floor (5% of its running value peak) uses its OWN peak,
                     tracked through the whole run in lockstep the way brain_loop tracks the fly's.
    "done"           the run is over; the server idles until a restart (or --loop restarts it after 20 s).

EVENTS (SSE; `event: <name>` + `data: <json>`; every payload has "run" = restart counter)
  hello   sent on connect and to everyone on every restart. Page: reset everything on hello.
    {run, seed, wiring: {source, P, K, M, D, beta, syn: {kc_pn, mbon_kc, dan_mbon, mbon_dan}},
     variant, search: "turn"|"explore" (loop's no-value behaviour), compare: null|"cut"|"mlp"|"lineartd", compare_label: str|null,
     control_tests: [test names reported apart], control_kinds: {test: "negative"|"positive"|"control"}, route: [room keys in the order of this run], names: [objects, the order of every "v"],
     catalogue: {name: {rgb: [r,g,b] 0..1, r: radius m}}, rooms: <rooms.json as loaded>,
     offset: [ox, oy] (sim = rooms.json - offset; ALL positions in the stream are rooms.json coords),
     titles: {stage key: caption}, tests: [[name, target names, other names], ...] in run order,
     realism: {cam_noise, jitter, motion_noise}, eyes: "color"|"photo", eyes_desc: str|null,
     cam: {w, h, fov_deg: 70, img_fmt: "png"|"jpeg"}  (colour 96x24 png, photo 320x240 jpeg),
     state: <state>, history: [compact, ...] (every tick so far), marks: [mark, ...] so far,
     last: <last frame or null>}
  frame   one per tick:
    {run, tick, seed, wiring: "synthetic"|"FlyWire v783",
     k: "look" (training photo) | "move" (walking tick) | "test" (walking tick, learning off),
     st: stage key (train/check/<room key>/<test name>), cap: caption, room: rooms.json room name,
     put: [i, n] put-down i of n in this stage (1-based) or null, test: test name or null,
     dog: [x, y, heading] (m, rad CCW from +x, wrapped to [-pi, pi)),
     ob:  [[name, x, y], ...] objects present,  obx: [[name, x, y, radius, inside-name|null], ...],
     cmd: forward/left/right/stop (null on training photos), su: sugar given this tick (0/1),
     ate: ate a fruit this tick (bool; natural variant: su = 1 then),
     act: "climb" while the body is on a container rim (motor commands ignored) or null,
     eaten: fruit name eaten this tick or null, from: container being climbed or null,
     src: why cmd was chosen -- "steer" (valued thing in view: L/C/R values), "explore" (nothing valued:
          brain-weighted random walk, see probs), "search" (nothing valued: search turn), "bout" (a queued
          arrive / turn-away / walk-off sequence), "bump" (explore walked into something), or any newer
          roam_sim.brain_loop source passed through as-is (seen: "scan", "avoid"); null on training photos,
     probs: [p(left), p(forward), p(right)] of an explore choice, else null, learned: brain learned this tick (bool),
     di: dopamine from us (innate, summed over this tick's glances), ds: dopamine from itself,
     pe: null (kept for demo_show schema compatibility),
     v:  [value of each object in `names`, seen alone at 0.5 m, in innate-reward units (1.0 = sugar)],
     vals: [L, C, R] the brain's value of each camera third THIS tick -- exactly the numbers
           roam_sim.brain_loop steered by to pick `cmd` (turn to the best third, forward if the centre is
           ~best, search turn when nothing is valued; -1 = nothing there / inhibition of return).
           All walking comes from these values; the story only picks put-down poses and room contents.
           On training photos (k "look") cmd is null and vals are the photo's part values per third,
     look: [{n: object name or "?", t: third 0..2, s: size (pixel fraction), v: value,
             x0?, x1?: image columns the part spans (photo mode; and colour mode if walk_parts gives them),
             box?: [x0, y0, x1, y1] and poly?: [[x, y], ...] (<= 48 points) outline of the part's mask in
             camera-image pixels (photo mode)}, ...] parts the eyes segmented (photo: n is display only,
             from the renderer's label image; the loop never uses it),
     seen: [names inside the camera's field of view (ground truth, for highlighting)],
     img: base64 camera image; format and size in hello.cam: colour mode PNG 96x24
          (data:image/png;base64,<img>), photo mode JPEG 320x240 quality 70 (data:image/jpeg;base64,<img>),
     cut: feedback loop cut on the main brain (bool),
     cmp: null or {label, kind: "cut"|"mlp"|"lineartd", v: [...] like v (same units: fly's are innate-
          reward units; a baseline's are scaled so its post-training apple value = the fly's),
          cut: kind == "cut", di, ds (kind "cut": its dopamine from us / from itself; baselines: null),
          pe (baselines: summed TD error of this tick's updates, raw reward units; null for "cut" or
          when it made no update)} -- the comparison learner, fed the SAME views, glance order and
          sugar in lockstep (it does not steer during the story; the fly brain steers),
     cnt: {ticks, steps, sugar, touches, arrivals, episodes, dop_innate, dop_self, self_frac},
     result: on the last tick of a test: {first: "target"|"other"|null, target, other}, else absent}
  mark    story markers: {run, tick, kind, ...}
     kind "stage"   {st, cap, room}            a stage begins
     kind "putdown" {st, put: [i, n], dog, ob}  the dog was picked up and put down (episode ended)
     kind "values"  {st, v, cmp_v|null}        values at the end of a stage
     kind "test_result" {test, first, target, other, side,
                         cmp?: {first, ticks, path: [[x, y], ...] (every 2nd tick)}  comparison's own walk}
     kind "eat"     {st, food, from (container or null), sugar (1 natural / 0 strict), dog}
     kind "climb"   {st, container, fruit (null = empty), dog}   a climb starts
     kind "calibrate" {learner, fly_apple, raw_apple, scale}   baseline value scale frozen (end of training)
     kind "control" {cmd, ...}                 a control was applied (cut, compare, place, ...)
     kind "done"    {tests: {name: first}, passed: # non-control tests with first == "target",
                    n_tests: # non-control tests, headline: first of the "headline" test (or null),
                    controls: {control test: first}, sugar_total, self_frac, check_reached,
                    cmp: null | {kind, label, tests, passed, n_tests, headline, controls, v (final values)}}
     kind "error"   {error}                    the sim thread crashed; it waits for a restart
  state   whenever pause/speed/cut/compare change: <state>
  heartbeat  <state>, sent whenever nothing else was sent for 2 s (paused, done, between stages), so
          the connection stays alive and the page can tell "done" from "disconnected".
    state = {run, seed, paused, tps, cut, compare: null|"cut"|"mlp"|"lineartd", stage, tick,
             done: true once the run's tests are over (stage "done")}
  compact (history entry) = {tick, st, di, ds, su, v, cv (comparison v or null), cut}

CONTROLS (POST /control, JSON body)
    {"cmd": "restart", "seed"?: int, "compare"?: false|true(="cut")|"cut"|"mlp"|"lineartd", "route"?: str,
     "variant"?: "strict"|"natural"}        compare learners start from scratch with the run
    {"cmd": "pause"} | {"cmd": "resume"} | {"cmd": "toggle"}
    {"cmd": "step", "n"?: 1}                  advance n ticks (pauses first)
    {"cmd": "speed", "tps": float}            0 = as fast as possible
    {"cmd": "cut", "on": bool}                cut / restore MBON->DAN feedback (brain.Fb) on the RUNNING brain
    {"cmd": "compare", "on": bool, "kind"?: "cut"|"mlp"|"lineartd" (default "cut")}
              on + "cut": fork a copy of the fly brain as it is NOW with its loop cut, run it in lockstep
              on + "mlp"/"lineartd": RESTART the run with the same seed and that baseline from scratch
              off: drop the comparison
    {"cmd": "skip"}                           end the current stage now, go to the next
    {"cmd": "place", "name": str, "x": m, "y": m}   rooms.json coords; moves it (with anything inside it)
                                              if present, else adds it. Names: catalogue (+ sim_arena colours)
    {"cmd": "remove", "name": str}            removes it (and anything inside it)
  Placing/removing does not move a test's scoring spots: test results stay tied to where the
  experimenter put the groups.

BODY. The loop only talks to roam_sim.Body (frame/send/ate). --body sim (default) uses roam_sim.SimBody.
--body real is the hook for the robot: implement RealBody below (see roam_sim's "real dog" notes);
frames then carry dog/ob = null because there is no ground truth.
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import os
import queue
import struct
import sys
import threading
import time
import zlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

import roam_sim as R
from self_reward import SelfRewardBrain, control, synthetic_wiring
from sim_arena import COLOURS, N_BINS, Arena, Obj

HERE = os.path.dirname(os.path.abspath(__file__))
FOV = np.deg2rad(70.0)


# =============================================================================== small helpers
def png_b64(img) -> str:
    """(H, W, 3) float 0..1 -> base64 PNG (stdlib zlib, no PIL)."""
    a = np.clip(np.round(np.asarray(img) * 255), 0, 255).astype(np.uint8)
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def r4(x):
    return None if x is None else round(float(x), 4)


def catalogue():
    cat = {n: {"rgb": list(c), "r": 0.10} for n, c in COLOURS.items()}
    for n, (rgb, r) in {**getattr(R, "NEUTRAL", {}), **R.WALK}.items():
        cat[n] = {"rgb": list(rgb), "r": r}
    return cat


class Restart(Exception):
    pass


class Skip(Exception):
    pass


class Twin:
    """The brain the loop sees. Forwards learning calls to the main brain AND (if set) a comparison
    brain, in lockstep on the same views and the same glance order. Steering uses the main brain only."""

    def __init__(self, a, b=None):
        self.__dict__.update(a=a, b=b, out_b=[])

    def __getattr__(self, k):              # prev, v_peak, usage, ... come from the main brain
        return getattr(self.a, k)

    def step(self, x, sugar=0.0, pain=0.0, learn=True):
        if self.b is not None:
            self.out_b.append(self.b.step(x, sugar=sugar, pain=pain, learn=learn))
        return self.a.step(x, sugar=sugar, pain=pain, learn=learn)

    def see(self, views, sugar=0.0, rng=None, patience=3):
        if self.b is not None:
            rb = copy.deepcopy(rng) if rng is not None else None   # same glance order
            self.out_b.extend(self.b.see(views, sugar=sugar, rng=rb, patience=patience))
        return self.a.see(views, sugar=sugar, rng=rng, patience=patience)

    def end_episode(self):
        if self.b is not None:
            self.b.end_episode()
        self.a.end_episode()

    def value(self, x):
        return self.a.value(x)


class FastBrain(SelfRewardBrain):
    """FALLBACK ONLY (used when self_reward.SelfRewardBrain is the old slow version; see Brain below).
    Same maths as SelfRewardBrain, computed sparsely: PN input folded into a (K, n_features) matrix, and
    only the ~5% active Kenyon cells' columns are read / updated (G is zero off real synapses, so
    G * mask == G). Not bit-exact: folding the PN product rounds differently, which can flip a KC that is
    in a near-tie at the winner-take-all boundary (an audit saw 0/300 differing views and max |dG| 4e-16;
    with sparse random inputs I saw 9/300 views flip, after which weights drift apart by up to ~0.2 on
    single synapses). The current self_reward.py is bit-exact and as fast, so it is used instead."""

    def __init__(self, w, n_features, **kw):
        super().__init__(w, n_features, **kw)
        E = np.zeros((len(self.feat_to_pn), n_features))
        E[np.arange(len(self.feat_to_pn)), self.feat_to_pn] = 1.0
        self.A = self.kc_pn @ E                      # (K, n_features)

    def encode(self, x):
        h = self.A @ np.asarray(x, float)
        k = np.zeros(h.shape[0])
        k[np.argpartition(h, -self.k_active)[-self.k_active:]] = 1.0
        return k

    def mbon(self, k):
        idx = np.flatnonzero(k)
        n = np.maximum(self.mask[:, idx].sum(1), 1.0)
        return self.G[:, idx].sum(1) / n

    def _learn(self, future_m):
        k, m, innate = self.prev
        dan = innate + self.beta * (self.Fb @ future_m)
        delta = self.T @ dan - m
        idx = np.flatnonzero(k)
        gate = 1.0 / (1.0 + self.usage[idx]) if self.gated else np.ones(len(idx))
        sub = self.G[:, idx] + self.lr * np.outer(delta, gate) * self.mask[:, idx]
        self.G[:, idx] = np.clip(sub, 0, None)
        self.usage[idx] += self.usage_rate


def _self_reward_is_fast():
    import inspect
    try:
        return "_enc_cache" in inspect.getsource(SelfRewardBrain.__init__)
    except (OSError, TypeError):
        return False


# The brain class used for the fly (and the loop-cut twin): self_reward's own if it has the sparse
# speed-ups (bit-exact), else the FastBrain fallback above.
Brain = SelfRewardBrain if _self_reward_is_fast() else FastBrain


CMP_KINDS = ("cut", "mlp", "lineartd")
CMP_LABELS = {"cut": "same fly brain, self-reward loop cut", "mlp": "standard neural network (MLP, online TD)",
              "lineartd": "linear TD learner"}


def cmp_kind(v):
    """compare value from a control / CLI -> None or one of CMP_KINDS (True means "cut")."""
    if v in (None, False, "", "none", "off"):
        return None
    if v is True:
        return "cut"
    if v not in CMP_KINDS:
        raise ValueError(f"compare kind must be one of {CMP_KINDS}")
    return v


class NetLearner:
    """A standard baseline from baselines.py in the fly brain's place: MLPTD (hidden size matched to the
    fly's learnable KC->MBON synapses with baselines.match_hidden(fly_params)) or LinearTD, learning
    rates baselines.CHOSEN_LR. It gets the SAME glance sequence as the fly (SelfRewardBrain.see is
    reused, so see() -> step() per glance in the same order) and the same sugar.
    Value scale (baselines' rule, adapted to this story): at the end of reward training the scale is
    frozen at fly_apple / max(raw_apple, baselines.MIN_DIV), where both are the apple's value on the
    same read-out view; before that, raw values are shown. step() returns {"pe": TD error of the update
    it just made (raw reward units, sugar = 1) or None}."""

    see = SelfRewardBrain.see

    def __init__(self, kind, n_bins, seed, wiring):
        import baselines as B
        self.kind, self.min_div, self.scale = kind, B.MIN_DIV, 1.0
        if kind == "mlp":
            hidden = B.match_hidden(B.fly_params(wiring), n_bins)
            self.net = B.MLPTD(n_bins, seed, lr=B.CHOSEN_LR["MLPTD"], hidden=hidden)
        else:
            self.net = B.LinearTD(n_bins, seed, lr=B.CHOSEN_LR["LinearTD"])
        self.n_params = B.n_params(self.net)
        self.v_peak = 0.0                    # highest value it predicted for a view it learned on (as the fly)

    @property
    def prev(self):
        return self.net.prev

    def step(self, x, sugar=0.0, pain=0.0, learn=True):
        x = np.asarray(x, float)
        err = None
        if self.net.prev is not None:
            px, pr = self.net.prev
            err = pr + self.net.gamma * self.net._pred(x) - self.net._pred(px)
        if learn:
            self.v_peak = max(self.v_peak, self.value(x))
            self.net.step(x, sugar=sugar)
        return {"pe": err}

    def end_episode(self):
        self.net.end_episode()

    def value(self, x):
        return self.scale * self.net.value(x)

    def calibrate(self, fly_apple, raw_apple):
        raw = float(raw_apple)
        self.scale = float(fly_apple) / max(raw, self.min_div)
        self.v_peak *= self.scale            # values are linear in the scale: keep the peak in the new units
        return raw


class RealBody(R.Body):
    """Hook for the real robot dog (not implemented here; see the end of roam_sim.py)."""

    def __init__(self, *a, **k):
        raise SystemExit("--body real: implement RealBody.frame/send/ate (camera, Bittle serial, sugar key)")


# =============================================================================== the engine
class Engine:
    def __init__(self, wiring, tps=8.0, seed=None, compare=None, route="journey", variant="natural",
                 body="sim", n_train=20, n_check=2, loop=False, paused=False, search=None, eyes="color",
                 eyes_desc="hybrid"):
        self.wiring, self.wiring_cut = wiring, control(wiring, "no_feedback")
        self.tps, self.route_key, self.variant, self.body_kind = float(tps), route, variant, body
        self.n_train, self.n_check, self.loop, self.search = n_train, n_check, loop, search
        self.eyes_mode, self.eyes_desc, self.eyes, self.PS = eyes, eyes_desc, None, None
        if eyes == "photo":
            import photo_sim
            if wiring.kc_pn.shape[1] != 685:
                raise SystemExit("--eyes photo needs the real FlyWire wiring (685 PNs): add --real")
            self.PS = photo_sim
            self.eyes = photo_sim.PhotoEyes(desc=eyes_desc)
        self.names = list(R.WALK_NAMES)
        self.cat = catalogue()
        self.bins = {n: int(R._hue_bins(np.array([self.cat[n]["rgb"]]))[0]) for n in self.cat}
        self.ox, self.oy = getattr(R, "ROOM_OFFSET", (0.0, 0.8))
        with open(os.path.join(HERE, "rooms.json")) as f:
            self.rooms = json.load(f)
        self.lock = threading.RLock()
        self.clients = []                       # list of queue.Queue
        self.cmds = queue.Queue()
        self.run_id = 0
        self.next_cfg = {"seed": seed, "compare": compare}
        self.paused, self.steps_left = paused, 0
        self.want_restart = None
        self.done = False
        self.hello = None
        self.history, self.marks, self.last = [], [], None
        self.tick_time = []
        threading.Thread(target=self._thread, daemon=True).start()

    # ---------------------------------------------------------------- streaming
    def subscribe(self):
        q = queue.Queue(maxsize=2000)
        with self.lock:
            self.clients.append(q)
            if self.hello is not None:
                q.put(("hello", self._hello_payload()))
        return q

    def unsubscribe(self, q):
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def _send(self, kind, data):
        msg = json.dumps(data, separators=(",", ":"))
        with self.lock:
            for q in list(self.clients):
                try:
                    q.put_nowait((kind, msg))
                except queue.Full:            # a stuck client: drop it
                    self.clients.remove(q)

    def _hello_payload(self):
        h = dict(self.hello, state=self.state(), history=self.history, marks=self.marks, last=self.last)
        return json.dumps(h, separators=(",", ":"))

    def state(self):
        return {"run": self.run_id, "seed": getattr(self, "seed", None), "paused": self.paused, "tps": self.tps,
                "cut": getattr(self, "cut", False),
                "compare": getattr(self, "cmp_kind", None) if getattr(self, "twin", None) is not None
                and self.twin.b is not None else None, "stage": getattr(self, "stage", None),
                "tick": getattr(self, "tick", 0), "done": self.done}

    def mark(self, kind, **kw):
        m = {"run": self.run_id, "tick": self.tick, "kind": kind, **kw}
        with self.lock:
            self.marks.append(m)
        self._send("mark", m)

    # ---------------------------------------------------------------- controls (any thread)
    def control(self, c):
        cmd = c.get("cmd")
        if cmd == "restart":
            with self.lock:
                self.want_restart = {"seed": c.get("seed"), "compare": cmp_kind(c.get("compare")),
                                     "route": c.get("route"), "variant": c.get("variant")}
                self.paused = False
        elif cmd == "pause":
            self.paused = True
        elif cmd == "resume":
            self.paused, self.steps_left = False, 0
        elif cmd == "toggle":
            self.paused = not self.paused
        elif cmd == "step":
            self.paused = True
            self.steps_left += int(c.get("n", 1))
        elif cmd == "speed":
            self.tps = max(0.0, float(c["tps"]))
        elif cmd == "compare" and c.get("on", True) and cmp_kind(c.get("kind", "cut")) != "cut":
            with self.lock:                   # a baseline starts from scratch: same seed, new run
                self.want_restart = {"seed": self.seed, "compare": cmp_kind(c.get("kind"))}
                self.paused = False
        elif cmd in ("cut", "compare", "skip", "place", "remove"):
            if cmd in ("place", "remove") and c.get("name") not in self.cat:
                raise ValueError(f"unknown object {c.get('name')!r}; known: {sorted(self.cat)}")
            self.cmds.put(c)                  # applied by the sim thread between ticks
        else:
            raise ValueError(f"unknown cmd {cmd!r}")
        self._send("state", self.state())
        return self.state()

    def _apply(self, c):
        """Sim thread only, between ticks."""
        cmd = c["cmd"]
        if cmd == "cut":
            self.cut = bool(c.get("on", True))
            self.brain.Fb = np.zeros_like(self.Fb0) if self.cut else self.Fb0.copy()
            self.mark("control", cmd="cut", on=self.cut)
        elif cmd == "compare":
            if c.get("on", True):
                b = copy.deepcopy(self.brain)
                b.Fb = np.zeros_like(b.Fb)
                self.twin.b, self.cmp_kind = b, "cut"
                self.cmp_stats = copy.deepcopy(self.stats)   # the fork starts with the fly's loop memory
                self.cmp_label = f"same fly brain, self-reward loop cut from tick {self.tick}"
            else:
                self.twin.b = None
            self.mark("control", cmd="compare", on=self.twin.b is not None, learner=self.cmp_kind,
                      label=self.cmp_label)
        elif cmd == "skip":
            self.mark("control", cmd="skip", st=self.stage)
            raise Skip()
        elif cmd in ("place", "remove"):
            self._edit_objects(c)
            self.mark("control", **c)
        self._send("state", self.state())

    def _edit_objects(self, c):
        if self.body_kind != "sim":
            return
        a = self.body.arena
        name = c["name"]
        o = next((o for o in a.objects if o.name == name), None)
        inside = [] if o is None else [q for q in a.objects if q is not o and q.r < o.r
                                        and np.hypot(q.x - o.x, q.y - o.y) < o.r - q.r + 1e-6]
        if c["cmd"] == "remove":
            a.objects = [q for q in a.objects if q is not o and q not in inside]
            return
        x, y = float(c["x"]) - self.ox, float(c["y"]) - self.oy
        if o is None:
            cat = self.cat[name]
            a.objects.append(Obj(name, tuple(cat["rgb"]), x, y, cat["r"]))
        else:
            dx, dy = x - o.x, y - o.y
            for q in [o] + inside:
                q.x, q.y = q.x + dx, q.y + dy
        # containers first (render ties: later paints over), so things put IN a bowl show
        a.objects.sort(key=lambda q: -q.r)

    # ---------------------------------------------------------------- pacing gate (sim thread)
    def _gate(self):
        t_next = self.t_last + (1.0 / self.tps if self.tps > 0 else 0.0)
        while True:
            if self.want_restart is not None:
                raise Restart()
            while not self.cmds.empty():
                self._apply(self.cmds.get())
            if self.paused:
                if self.steps_left > 0:
                    self.steps_left -= 1
                    break
                time.sleep(0.02)
                t_next = time.time()
                continue
            now = time.time()
            if now >= t_next:
                break
            time.sleep(min(0.02, t_next - now))
        self.t_last = time.time()

    # ---------------------------------------------------------------- frames
    def _values(self, brain):
        """roam_sim.walk_value for every object. The readout camera is noise-free, so each object's
        view (largest part's histogram) is the same every time: computed once, then only brain.value()."""
        if not hasattr(self, "_ro_x"):
            self._ro_x = {}                   # name -> [input vector or None, ...] (one per read-out distance)
            for n in self.names:
                if self.eyes_mode == "photo":    # photo_sim.readout_x: alone, straight ahead, 0.5 and 0.9 m
                    self._ro_x[n] = self.PS.readout_x(self.eyes, n)
                else:
                    tap = type("Tap", (), {"value": lambda _s, x, n=n: self._ro_x.__setitem__(n, [np.array(x)]) or 0.0})()
                    R.walk_value(tap, self.ro, n)
        return [r4(self._val(brain, n)) for n in self.names]

    def _val(self, brain, n, raw=False):
        f = (lambda x: brain.net.value(x)) if raw else brain.value
        xs = self._ro_x.get(n) or [None]
        return float(np.mean([float(f(x)) if x is not None else 0.0 for x in xs]))

    def _name_of(self, part):
        if self.eyes_mode == "photo":
            return part.get("name") or "?"
        b = part.get("bin")
        here = [o.name for o in self.body.arena.objects] if self.body_kind == "sim" else []
        for n in here + list(self.cat):
            if self.bins.get(n) == b:
                return n
        return "?"

    def _frame(self, k, img, cmd, su, ate, learned, dop, vals, parts, dog, objs):
        t0 = time.time()
        self.tick += 1
        st = self.stats
        if k == "look":
            st.dop_innate += dop[0]
            st.dop_self += dop[1]
        cmp = None
        cv = None
        if self.twin.b is not None:
            outs = self.twin.out_b
            cv = self._values(self.twin.b)
            cmp = {"label": self.cmp_label, "kind": self.cmp_kind, "v": cv, "cut": self.cmp_kind == "cut",
                   "di": None, "ds": None, "pe": None}
            if self.cmp_kind == "cut":
                cmp["di"] = r4(sum(max(o["dopamine_innate"], 0.0) for o in outs))
                cmp["ds"] = r4(sum(max(o["dopamine_self"], 0.0) for o in outs))
            else:
                pes = [o["pe"] for o in outs if o.get("pe") is not None]
                cmp["pe"] = r4(sum(pes)) if pes else None
        self.twin.out_b = []
        v = self._values(self.brain)
        seen = []
        if dog is not None:
            for n, x, y, r, _ in objs:
                d = max(np.hypot(x - dog[0], y - dog[1]), r * 1.05)
                b = (np.arctan2(y - dog[1], x - dog[0]) - dog[2] + np.pi) % (2 * np.pi) - np.pi
                if abs(b) - np.arcsin(min(r / d, 1.0)) < FOV / 2:
                    seen.append(n)
        tot = st.dop_innate + st.dop_self
        f = {"run": self.run_id, "tick": self.tick, "seed": self.seed, "wiring": self.wiring.source,
             "k": k, "st": self.stage, "cap": self.titles.get(self.stage, self.stage), "room": self.room,
             "put": self.put, "test": self.test,
             "dog": None if dog is None else [r4(dog[0]), r4(dog[1]), r4((dog[2] + np.pi) % (2 * np.pi) - np.pi)],
             "ob": [[n, r4(x), r4(y)] for n, x, y, *_ in objs],
             "obx": [[n, r4(x), r4(y), r4(r), ins] for n, x, y, r, ins in objs],
             "cmd": cmd, "su": int(su > 0), "ate": bool(ate), "learned": bool(learned),
             "di": r4(dop[0]), "ds": r4(dop[1]), "pe": None, "v": v,
             "vals": [r4(x) for x in vals],
             "look": [self._look(p) for p in (parts or [])],
             "seen": seen, "img": self._img(img), "cut": self.cut, "cmp": cmp,
             **(self.tick_extra or {"act": None, "eaten": None, "from": None, "src": None, "probs": None}),
             "cnt": {"ticks": self.tick, "steps": st.steps, "sugar": st.sugar, "touches": st.touches,
                     "arrivals": st.arrivals, "episodes": st.episodes, "dop_innate": r4(st.dop_innate),
                     "dop_self": r4(st.dop_self), "self_frac": r4(st.dop_self / tot) if tot > 0 else 0.0}}
        if self.pending_result is not None:
            f["result"], self.pending_result = self.pending_result, None
        with self.lock:
            self.last = f
            self.history.append({"tick": self.tick, "st": self.stage, "di": f["di"], "ds": f["ds"],
                                 "su": f["su"], "v": v, "cv": cv, "cut": self.cut})
        self._send("frame", f)
        self.tick_extra = None
        self.tick_time.append(time.time() - t0)
        self._gate()

    def _img(self, img):
        if self.eyes_mode != "photo":
            return png_b64(img)
        import cv2
        a = np.clip(np.round(np.asarray(img) * 255), 0, 255).astype(np.uint8)
        ok, buf = cv2.imencode(".jpg", a[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 70])
        return base64.b64encode(buf.tobytes()).decode("ascii")

    def _look(self, p):
        d = {"n": self._name_of(p), "t": int(p.get("third", 1)), "s": r4(p.get("size", 0)),
             "v": r4(p.get("value", -1))}
        if "x0" in p:
            d["x0"], d["x1"] = int(p["x0"]), int(p["x1"])
        cs = p.get("contour")
        if cs is not None and len(cs):
            import cv2
            c = max(cs, key=cv2.contourArea)
            poly = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
            if len(poly) > 48:
                poly = poly[np.linspace(0, len(poly) - 1, 48).astype(int)]
            pts = np.vstack([q.reshape(-1, 2) for q in cs])
            d["box"] = [int(pts[:, 0].min()), int(pts[:, 1].min()), int(pts[:, 0].max()), int(pts[:, 1].max())]
            d["poly"] = poly.astype(int).tolist()
        return d

    def _world(self):
        """(dog pose, objects) in rooms.json coordinates."""
        if self.body_kind != "sim":
            return None, []
        (x, y, h), _ = self.body.truth()
        objs = [(n, ox + self.ox, oy + self.oy, r, ins) for n, ox, oy, r, ins in self.body.truth_full()]
        return (x + self.ox, y + self.oy, h), objs

    def on_tick(self, e):                     # brain_loop's on_event
        if e.get("kind") != "tick":
            return
        dog, objs = self._world()
        b = self.body
        act = getattr(b, "act", None)
        info = getattr(b, "act_info", None) or {}
        self.tick_extra = {"act": act, "eaten": info.get("ate") if act == "climb" else
                           (getattr(b, "last_eaten", None) if e.get("ate") else None),
                           "from": info.get("from") if act == "climb" else None,
                           "src": e.get("src"), "probs": e.get("probs")}
        if self.twin.b is not None and not self.test:   # comparison's loop memory, in lockstep (see _cmp_test)
            cb, cs = self.twin.b, self.cmp_stats
            pv = [float(cb.value(p["x"])) for p in (e["parts"] or [])]
            cs.vmax = max([cs.vmax, getattr(cb, "v_peak", 0.0)] + pv)
        self._frame("test" if self.test else "move", e["img"], e["cmd"], e["sugar"], e["ate"], e["learned"],
                    e["dop"], e["vals"], e["parts"], dog, objs)

    def on_train(self, e):                    # train_reward's emit: one photo = one tick
        if e.get("kind") != "train":
            return
        x, y = e["dist"] * np.cos(np.pi / 2 + e["bearing"]), e["dist"] * np.sin(np.pi / 2 + e["bearing"])
        rgb_r = self.cat.get(e["name"], {"r": 0.1})["r"]
        if self.twin.b is not None:
            self.cmp_stats.vmax = max(self.cmp_stats.vmax, getattr(self.twin.b, "v_peak", 0.0))
        self.stats.sugar += int(e["sugar"] > 0)
        vals = [-1.0, -1.0, -1.0]
        for p in e["parts"]:
            vals[p["third"]] = max(vals[p["third"]], p["value"])
        self._frame("look", e["img"], None, e["sugar"], e["sugar"] > 0, True, e["dop"], vals, e["parts"],
                    (0.0, 0.0, np.pi / 2), [(e["name"], x, y, rgb_r, None)])

    # ---------------------------------------------------------------- the story (sim thread)
    def _thread(self):
        while True:
            try:
                self._new_run()
                self._story()
                self.done = True
                self._send("state", self.state())
                t_end = time.time()
                while True:                   # idle until a restart
                    if self.want_restart is not None:
                        raise Restart()
                    while not self.cmds.empty():
                        c = self.cmds.get()
                        if c["cmd"] in ("cut", "compare"):
                            try:
                                self._apply(c)
                            except Skip:
                                pass
                    if self.loop and time.time() - t_end > 20:
                        self.want_restart = {}
                    time.sleep(0.05)
            except Restart:
                continue
            except Exception as ex:           # keep the server alive, show the error
                import traceback
                traceback.print_exc()
                self.mark("error", error=repr(ex))
                while self.want_restart is None:
                    time.sleep(0.1)

    def _new_run(self):
        with self.lock:
            cfg = {**self.next_cfg, **{k: v for k, v in (self.want_restart or {}).items() if v is not None}}
            self.want_restart = None
        seed = cfg.get("seed")
        self.seed = int(seed) if seed is not None else int(time.time() * 1000) % 1_000_000
        self.next_cfg = {"seed": None, "compare": cfg.get("compare")}
        self.route_key = cfg.get("route") or self.route_key
        self.variant = cfg.get("variant") or self.variant
        while not self.cmds.empty():
            self.cmds.get()
        self.run_id += 1
        s = self.seed
        self.g = np.random.default_rng(3000 + s)          # the experimenter: layouts, poses, orders
        self.rng = np.random.default_rng(s + 31)          # the loop's own randomness
        rz = R.Realism(cam_noise=float(self.g.uniform(0.02, 0.05)), jitter=float(self.g.uniform(0.03, 0.10)))
        self.realism = rz
        kw = dict(getattr(R, "WALK_BRAIN_KW", R.BRAIN_KW))
        ur = kw.pop("usage_rate", None)
        photo = self.eyes_mode == "photo"
        nf = 685 if photo else N_BINS                     # photo eyes: the PN vector is the brain input
        if photo:                                         # exactly photo_sim.make_brain (sparse kc_pn, identity retina)
            self.brain = self.PS.make_brain(self.wiring, s)
            self.eyes.ms, self.eyes.n, self.eyes.protos = 0.0, 0, []
        else:
            self.brain = Brain(self.wiring, N_BINS, seed=s, **kw)
            if ur is not None:
                self.brain.usage_rate = ur
        self.Fb0 = self.brain.Fb.copy()
        cmpb = None
        self.cmp_kind = cmp_kind(cfg.get("compare"))
        self.cmp_label = None
        if self.cmp_kind == "cut":
            if photo:
                cmpb = self.PS.make_brain(self.wiring, s, feedback_cut=True)
            else:
                cmpb = Brain(self.wiring_cut, N_BINS, seed=s, **kw)
                if ur is not None:
                    cmpb.usage_rate = ur
            self.cmp_label = CMP_LABELS["cut"] + " (from the start)"
        elif self.cmp_kind is not None:
            cmpb = NetLearner(self.cmp_kind, nf, s, self.wiring)
            self.cmp_label = f"{CMP_LABELS[self.cmp_kind]}, {cmpb.n_params} parameters"
        self.twin = Twin(self.brain, cmpb)
        if self.body_kind == "sim":
            self.body = self._make_body(s)
            self._hook_body()
        else:
            self.body = RealBody()
        self.ro = Arena(seed=10_000 + s, noise=0.0, jitter=0.0)   # readout camera (clean)
        self.stats = R.LoopStats()
        self.params = R.walk_loop_params(**({"search": self.search} if self.search else {}))
        if self.eyes_mode == "photo":   # as photo_sim.run_photo_walk: pixel gap 96 -> 320 px, ior on sum-1 PN vectors
            self.params = replace(self.params, group_gap=20, ior_thr=1.0)
            self.features = lambda img: self.eyes(img, self.body)
        else:
            self.features = R.walk_parts
        route = list(R.ROUTES[self.route_key])
        rest = route[1:]
        self.g.shuffle(rest)
        self.route = route[:1] + rest
        tests = list(R.WALK_TESTS)
        self.g.shuffle(tests)
        self.tests = tests
        # control tests: reported under `controls`, not counted in `passed`
        self.control_kinds = {"box_vs_cup": "negative", "apple_vs_cup": "positive",
                              **{t: "control" for t in getattr(R, "CONTROL_TESTS", ())}}
        self.control_tests = tuple(self.control_kinds)
        self.cmp_stats = R.LoopStats()      # comparison learner's own loop memory (running value peak)
        self.titles = dict(getattr(R, "WALK_TITLES", {}))
        self.titles.setdefault("train", "Reward training")
        self.tick, self.stage, self.room, self.put, self.test = 0, None, None, None, None
        self.cut, self.done, self.pending_result, self.tick_extra = False, False, None, None
        self.t_last = time.time()
        w = self.wiring
        K, P = w.kc_pn.shape
        with self.lock:
            self.history, self.marks, self.last = [], [], None
            self.hello = {
                "run": self.run_id, "seed": s,
                "wiring": {"source": w.source, "P": P, "K": K, "M": w.mbon_kc.shape[0], "D": w.dan_mbon.shape[0],
                           "beta": w.beta, "syn": {k: int((getattr(w, k) > 0).sum())
                                                   for k in ("kc_pn", "mbon_kc", "dan_mbon", "mbon_dan")}},
                "variant": self.variant, "search": getattr(self.params, "search", "turn"), "compare": self.cmp_kind, "compare_label": self.cmp_label,
                "control_tests": list(self.control_tests), "control_kinds": self.control_kinds, "route": self.route, "names": self.names, "catalogue": self.cat,
                "rooms": self.rooms, "offset": [self.ox, self.oy], "titles": self.titles,
                "tests": [[t, list(a), list(b)] for t, a, b in tests],
                "realism": {"cam_noise": round(rz.cam_noise, 4), "jitter": round(rz.jitter, 4),
                            "motion_noise": rz.motion_noise},
                "eyes": self.eyes_mode, "eyes_desc": self.eyes_desc if self.eyes_mode == "photo" else None,
                "cam": ({"w": 320, "h": 240, "fov_deg": 70, "img_fmt": "jpeg"} if self.eyes_mode == "photo"
                        else {"w": 96, "h": 24, "fov_deg": 70, "img_fmt": "png"})}
            for q in self.clients:
                try:
                    q.put_nowait(("hello", self._hello_payload()))
                except queue.Full:
                    pass
        print(f"[run {self.run_id}] seed {s}  route {self.route}  tests {[t[0] for t in tests]}  "
              f"variant {self.variant}  compare {self.cmp_kind}", flush=True)

    def _make_body(self, s):
        if self.eyes_mode == "photo":
            return self.PS.PhotoBody(seed=s, realism=self.realism, half=R.WALK_HALF, foods=R.WALK_FOODS,
                                     consume=True, climb=True)
        try:   # the walk story's body: eating fruit (apple, orange) gives sugar and the fruit is eaten
            b = R.SimBody(seed=s, realism=self.realism, half=R.WALK_HALF,
                          foods=getattr(R, "WALK_FOODS", ("apple",)), consume=True, climb=True)
        except TypeError:
            try:
                b = R.SimBody(seed=s, realism=self.realism, half=R.WALK_HALF,
                              foods=getattr(R, "WALK_FOODS", ("apple",)), consume=True)
            except TypeError:
                b = R.SimBody(seed=s, realism=self.realism, half=R.WALK_HALF)
        return b

    def _hook_body(self):
        """Marks for eating / climbing (same events as run_walk's "eat" / "climb")."""
        b = self.body
        if not hasattr(b, "on_eat"):
            return

        def on_eat(name):
            frm = b.act_info["from"] if getattr(b, "act", None) == "climb" and b.act_info else None
            self.mark("eat", st=self.stage, food=name, **{"from": frm},
                      sugar=1 if self.variant == "natural" else 0, dog=self._dog_now())

        def on_climb(container, fruit):
            self.mark("climb", st=self.test or self.stage, container=container, fruit=fruit, dog=self._dog_now())
        b.on_eat = on_eat
        if hasattr(b, "on_climb"):
            b.on_climb = on_climb

    def _dog_now(self):
        dog, _ = self._world()
        return None if dog is None else [r4(dog[0]), r4(dog[1]), r4((dog[2] + np.pi) % (2 * np.pi) - np.pi)]

    def _begin(self, stage, room):
        self.stage, self.room, self.put = stage, room, None
        self.mark("stage", st=stage, cap=self.titles.get(stage, stage), room=room)

    def _end_values(self, stage):
        self.mark("values", st=stage, v=self._values(self.brain),
                  cmp_v=self._values(self.twin.b) if self.twin.b is not None else None)

    def _put_down(self, groups_room, pose, i, n):
        """groups in rooms.json coords: [(names, x, y)]; pose in sim coords."""
        objs = [R.wobj(nm, x - self.ox, y - self.oy) for names, x, y in groups_room for nm in names]
        self.twin.end_episode()               # lifted: nothing follows
        if self.eyes_mode == "photo":         # photo camera: floor / wall textures of this room
            self.body.room = self.room if self.room in self.PS.ROOMS else "patio"
        self.body.setup(objs, pose, pose_noise=(0.0, 0.0))
        self.last_setup = (objs, pose)
        self.put = [i, n]
        dog, ob = self._world()
        self.mark("putdown", st=self.stage, put=self.put, dog=[r4(dog[0]), r4(dog[1]), r4((dog[2] + np.pi) % (2 * np.pi) - np.pi)],
                  ob=[[nm, r4(x), r4(y)] for nm, x, y, *_ in ob])

    def _loop(self, ticks, learn=True, stop_when=None):
        give = 1.0 if self.variant == "natural" else 0.0
        R.brain_loop(self.body, self.twin, self.features, ticks, on_event=self.on_tick, learn=learn,
                     sugar=give if learn else 0.0, params=self.params, rng=self.rng, stats=self.stats,
                     stop_when=stop_when)

    def _layout(self, groups):
        """Randomise a room: mirror left/right (p=0.5), jitter each cluster (groups < 0.35 m apart move
        together, so 'next to' stays next to) by +-0.2 m, clipped to the free working area."""
        g = self.g
        flip = -1.0 if g.random() < 0.5 else 1.0
        pts = [(names, flip * x, y) for names, x, y in groups]
        cl = list(range(len(pts)))
        for i in range(len(pts)):
            for j in range(i):
                if np.hypot(pts[i][1] - pts[j][1], pts[i][2] - pts[j][2]) < 0.35:
                    cl[i] = cl[j]
        off = {c: (g.uniform(-0.2, 0.2), g.uniform(-0.2, 0.2)) for c in set(cl)}
        out = []
        for (names, x, y), c in zip(pts, cl):
            out.append((names, float(np.clip(x + off[c][0], -0.9, 0.9)), float(np.clip(y + off[c][1], -0.2, 1.4))))
        return out

    def _start_near(self, target_room):
        g = self.g
        tx, ty = target_room[0] - self.ox, target_room[1] - self.oy
        while True:
            x, y = g.uniform(-1.3, 1.3), g.uniform(-1.4, 0.3)
            if 1.0 <= np.hypot(tx - x, ty - y) <= 1.7:
                break
        # as roam_sim.run_walk's start_near: heading off the target by 0.3 rad .. 180 deg either way,
        # so the target is often out of view and the dog must search for it
        return (x, y, np.arctan2(ty - y, tx - x) + g.choice([-1, 1]) * g.uniform(0.3, np.pi))

    def _story(self):
        g = self.g
        oy = self.oy
        # ---- reward training
        self._begin("train", self.route[0] if self.route else "kitchen")
        try:
            if self.eyes_mode == "photo":
                self.PS.train_reward_photo(self.twin, self.eyes, self.n_train, self.seed, contrast=1.5,
                                           emit=self.on_train)
            else:
                R.train_reward(self.twin, self.n_train, self.seed, emit=self.on_train, ro=self.ro)
        except Skip:
            self.twin.end_episode()
        if isinstance(self.twin.b, NetLearner):
            self._values(self.brain)          # makes sure the read-out views exist
            fly_apple = self._val(self.brain, "apple")
            raw = self.twin.b.calibrate(fly_apple, self._val(self.twin.b, "apple", raw=True))
            self.cmp_stats.vmax *= self.twin.b.scale
            self.mark("calibrate", learner=self.cmp_kind, fly_apple=r4(fly_apple), raw_apple=r4(raw),
                      scale=r4(self.twin.b.scale))
        self._end_values("train")
        # ---- an apple on the kitchen floor, roughly ahead
        self._begin("check", "kitchen")
        reached = 0
        try:
            for i in range(self.n_check):
                d, b = g.uniform(0.9, 1.3), g.uniform(-0.35, 0.35)
                self._put_down([(("apple",), -d * np.sin(b), d * np.cos(b))],
                               (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)), i + 1, self.n_check)
                t0 = self.stats.touches
                self._loop(120, stop_when=lambda: self.stats.touches > t0)
                reached += self.stats.touches > t0
        except Skip:
            pass
        self._end_values("check")
        # ---- the rooms
        for key in self.route:
            rm = R.JOURNEY[key]
            self._begin(key, rm.get("room", key))
            groups = self._layout(rm["groups"])
            try:
                for i in range(rm["puts"]):
                    self._put_down(groups, self._start_near(groups[0][1:]), i + 1, rm["puts"])
                    self._loop(int(rm["ticks"]))
            except Skip:
                pass
            self._end_values(key)
        # ---- tests, learning OFF
        results, cmp_results = {}, {}
        for ti, (tname, tgt, oth) in enumerate(self.tests):
            self._begin(tname, getattr(R, "TEST_ROOM", "patio"))
            self.test = tname
            side = int(g.choice([-1, 1]))
            pt = (side * g.uniform(0.35, 0.5), g.uniform(1.0, 1.4))      # rooms.json coords
            po = (-side * g.uniform(0.35, 0.5), g.uniform(1.0, 1.4))
            self._put_down([(tgt, *pt), (oth, *po)], (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)), 1, 1)
            b = self.body
            if hasattr(b, "foods"):           # as run_walk: no eating / climbing in tests, scoring is by reaching
                b.foods = ()
            if hasattr(b, "climb"):
                b.climb = False
            twin = None
            if self.twin.b is not None:       # the comparison's twin: same body, same noise streams, from here
                hooks = (getattr(b, "on_eat", None), getattr(b, "on_climb", None))
                if hasattr(b, "on_eat"):
                    b.on_eat = None
                if hasattr(b, "on_climb"):
                    b.on_climb = None
                twin = (copy.deepcopy(b), copy.deepcopy(self.rng))
                if hasattr(b, "on_eat"):
                    b.on_eat = hooks[0]
                if hasattr(b, "on_climb"):
                    b.on_climb = hooks[1]
            r_t = self.cat[tgt[0]]["r"] + R.SimBody.DOG_R + 0.08
            r_o = self.cat[oth[0]]["r"] + R.SimBody.DOG_R + 0.08

            def hit_test(body, first, live):
                def check():
                    x, y, _ = body.truth()[0]
                    x, y = x + self.ox, y + self.oy
                    if np.hypot(x - pt[0], y - pt[1]) < r_t:
                        first["hit"] = "target"
                    elif np.hypot(x - po[0], y - po[1]) < r_o:
                        first["hit"] = "other"
                    if first["hit"] is not None and live:
                        self.pending_result = {"first": first["hit"], "target": "+".join(tgt),
                                               "other": "+".join(oth)}
                    return first["hit"] is not None
                return check

            first = {"hit": None}
            try:
                self._loop(150, learn=False, stop_when=hit_test(self.body, first, True))
            except Skip:
                pass
            results[tname] = first["hit"]
            res = {"test": tname, "first": first["hit"], "target": "+".join(tgt), "other": "+".join(oth), "side": side}
            if self.twin.b is not None:       # the comparison learner on its own twin body, same layout and pose
                cres = self._cmp_test(twin, hit_test)
                cmp_results[tname] = cres["first"]
                res["cmp"] = cres
            self.mark("test_result", **res)
            self.test = None
        st = self.stats
        tot = st.dop_innate + st.dop_self
        self.stage = "done"

        def score(rs):
            main = {k: v for k, v in rs.items() if k not in self.control_tests}
            return {"passed": sum(v == "target" for v in main.values()), "n_tests": len(main),
                    "headline": rs.get("headline"), "controls": {k: v for k, v in rs.items() if k in self.control_tests}}

        done = {"tests": results, **score(results), "sugar_total": st.sugar,
                "self_frac": r4(st.dop_self / tot) if tot > 0 else 0.0, "check_reached": reached, "cmp": None}
        if self.twin.b is not None:
            done["cmp"] = {"kind": self.cmp_kind, "label": self.cmp_label, "tests": cmp_results, **score(cmp_results),
                           "v": self._values(self.twin.b)}
        self.mark("done", **done)
        print(f"[run {self.run_id}] done: {results}" + (f"  cmp {self.cmp_kind}: {cmp_results}" if cmp_results else ""),
              flush=True)

    def _cmp_test(self, twin, hit_test):
        """The comparison learner walks the same test on its own twin body (learning off, unpaced, not
        streamed per tick). Like-for-like with the fly's test: the twin body is a copy of the fly's body
        right after the put-down (same layout, pose, camera-noise and motion-noise streams), the loop rng
        is a copy of the fly's, and its loop memory (running value peak -> relative steering floor) is its
        own, carried through the whole run in lockstep exactly as the fly's is (self.cmp_stats).
        Returns {first, ticks, path: [[x, y], ...] every 2nd tick in rooms.json coords}."""
        body, rng = twin
        path, first = [], {"hit": None}

        def on(e):
            if e.get("kind") == "tick" and len(path) < 400:
                (x, y, _), _ = body.truth()
                path.append([r4(x + self.ox), r4(y + self.oy)])

        cs = self.cmp_stats
        t0 = cs.ticks
        feats = R.walk_parts if self.eyes_mode != "photo" else (lambda img: self.eyes(img, body))
        protos = list(self.eyes.protos) if self.eyes_mode == "photo" else None
        R.brain_loop(body, self.twin.b, feats, 150, on_event=on, learn=False, sugar=0.0, params=self.params,
                     rng=rng, stats=cs, stop_when=hit_test(body, first, False))
        if protos is not None:                # the eyes' online appearance ids: as if the twin never looked
            self.eyes.protos = protos
        return {"first": first["hit"], "ticks": cs.ticks - t0, "path": path[::2]}


# =============================================================================== HTTP
DEBUG_PAGE = r"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>demo_live debug</title>
<style>body{font:13px system-ui,sans-serif;margin:10px;background:#f6f6f4;color:#222}
canvas{background:#fff;border:1px solid #bbb}#cam{image-rendering:pixelated;width:480px;height:120px;border:1px solid #bbb}
button{margin:2px}td{padding:1px 8px}.bar{display:inline-block;height:10px;background:#c3c}</style></head><body>
<div><b id="cap">connecting...</b> <span id="info"></span></div>
<div style="display:flex;gap:14px;margin-top:6px"><div><canvas id="map" width="480" height="480"></canvas>
<div>click map: place <select id="obj"></select> <button onclick="ctl({cmd:'remove',name:sel()})">remove it</button></div></div>
<div><img id="cam"><div id="look"></div><table id="vals"></table><div id="cnt"></div>
<div style="margin-top:8px"><button onclick="ctl({cmd:'toggle'})">pause/resume</button>
<button onclick="ctl({cmd:'step'})">step</button>
<button onclick="ctl({cmd:'speed',tps:4})">4 tps</button><button onclick="ctl({cmd:'speed',tps:8})">8</button>
<button onclick="ctl({cmd:'speed',tps:30})">30</button><button onclick="ctl({cmd:'speed',tps:0})">max</button><br>
<button onclick="ctl({cmd:'cut',on:!S.cut})">cut loop on/off</button>
compare: <button onclick="ctl({cmd:'compare',on:true,kind:'cut'})">cut (fork now)</button>
<button onclick="ctl({cmd:'compare',on:true,kind:'mlp'})">mlp</button>
<button onclick="ctl({cmd:'compare',on:true,kind:'lineartd'})">lineartd</button>
<button onclick="ctl({cmd:'compare',on:false})">off</button>
<button onclick="ctl({cmd:'skip'})">skip stage</button>
<button onclick="ctl({cmd:'restart'})">restart</button>
<button onclick="ctl({cmd:'restart',compare:true})">restart + compare</button></div>
<pre id="marks" style="height:220px;overflow:auto;background:#fff;border:1px solid #bbb;width:520px"></pre></div></div>
<script>
let H=null,S={},F=null;const $=id=>document.getElementById(id);
const sel=()=>$('obj').value;
function ctl(c){fetch('/control',{method:'POST',body:JSON.stringify(c)}).then(r=>r.json()).then(j=>{if(j.state)S=j.state;if(!j.ok)alert(j.error)})}
const es=new EventSource('/events');
es.addEventListener('hello',e=>{H=JSON.parse(e.data);S=H.state;$('marks').textContent='';
 $('obj').innerHTML=Object.keys(H.catalogue).map(n=>`<option>${n}</option>`).join('');
 H.marks.forEach(addMark);if(H.last)draw(H.last)});
es.addEventListener('state',e=>{S=JSON.parse(e.data)});es.addEventListener('heartbeat',e=>{S=JSON.parse(e.data)});
es.addEventListener('mark',e=>addMark(JSON.parse(e.data)));
es.addEventListener('frame',e=>draw(JSON.parse(e.data)));
function addMark(m){const p=$('marks');const c=Object.assign({},m);delete c.run;p.textContent+=JSON.stringify(c)+'\n';p.scrollTop=1e9}
const B=()=>H.rooms.bounds;
function tx(x,y){const b=B(),c=$('map'),s=Math.min(c.width/(b.x_max-b.x_min),c.height/(b.y_max-b.y_min));
 return [(x-b.x_min)*s,c.height-(y-b.y_min)*s,s]}
$('map').onclick=ev=>{const b=B(),c=$('map'),r=c.getBoundingClientRect(),s=Math.min(c.width/(b.x_max-b.x_min),c.height/(b.y_max-b.y_min));
 ctl({cmd:'place',name:sel(),x:(ev.clientX-r.left)/s+b.x_min,y:(c.height-(ev.clientY-r.top))/s+b.y_min})};
const rgb=a=>`rgb(${a.map(v=>Math.round(v*255)).join(',')})`;
function draw(f){F=f;if(!H)return;const c=$('map'),g=c.getContext('2d');g.clearRect(0,0,c.width,c.height);
 const room=H.rooms.rooms[f.room];
 if(room){g.fillStyle=rgb(room.floor.rgb);g.fillRect(0,0,c.width,c.height);
  room.furniture.forEach(u=>{const[a,b,s]=tx(u.x-u.w/2,u.y+u.d/2);g.fillStyle=rgb(u.rgb);g.fillRect(a,b,u.w*s,u.d*s);
   g.fillStyle='#000';g.fillText(u.name,a+2,b+10)})}
 f.obx.forEach(([n,x,y,r])=>{const[a,b,s]=tx(x,y);g.beginPath();g.arc(a,b,r*s,0,7);g.fillStyle=rgb(H.catalogue[n].rgb);g.fill();
  g.strokeStyle=f.seen.includes(n)?'#000':'#888';g.stroke();g.fillStyle='#000';g.fillText(n,a+r*s+2,b)});
 if(f.dog){const[a,b,s]=tx(f.dog[0],f.dog[1]),h=f.dog[2];g.save();g.translate(a,b);g.rotate(-h);
  g.fillStyle='rgba(255,200,0,.18)';g.beginPath();g.moveTo(0,0);g.arc(0,0,2.5*s,-0.61,0.61);g.fill();
  g.fillStyle='#333';g.beginPath();g.moveTo(0.12*s,0);g.lineTo(-0.08*s,0.06*s);g.lineTo(-0.08*s,-0.06*s);g.fill();g.restore()}
 const fmt=(H.cam&&H.cam.img_fmt)||'png';$('cam').src='data:image/'+fmt+';base64,'+f.img;
 $('cam').style.height=fmt=='jpeg'?'360px':'120px';
 $('cap').textContent=f.cap+(f.put?` (put-down ${f.put[0]}/${f.put[1]})`:'')+' — '+f.room;
 $('info').textContent=` run ${f.run} seed ${f.seed} ${f.wiring} tick ${f.tick} cmd ${f.cmd} ${S.paused?'PAUSED':''} tps ${S.tps}${f.cut?' LOOP CUT':''}`;
 $('look').textContent='sees: '+f.look.map(p=>`${p.n}@${'LCR'[p.t]} v=${p.v}`).join('  ')+(f.su?'  SUGAR':'');
 $('vals').innerHTML='<tr><td></td><td>value (main)</td><td>'+(f.cmp?f.cmp.kind:'')+'</td></tr>'+H.names.map((n,i)=>
  `<tr><td>${n}</td><td><span class=bar style="width:${Math.max(0,f.v[i])*200}px"></span> ${f.v[i]}</td><td>${f.cmp?f.cmp.v[i]:''}</td></tr>`).join('');
 const k=f.cnt;$('cnt').textContent=`dopamine from us ${f.di}  from itself ${f.ds} | totals: us ${k.dop_innate} itself ${k.dop_self} (${Math.round(100*k.self_frac)}% self) sugar ${k.sugar} steps ${k.steps} arrivals ${k.arrivals}`+(f.cmp?` | cmp ${f.cmp.kind} ds ${f.cmp.ds} pe ${f.cmp.pe}`:'')+(f.result?' | RESULT '+JSON.stringify(f.result):'')}
</script></body></html>"""

STATIC_EXT = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".json": "application/json",
              ".css": "text/css", ".png": "image/png"}


def make_handler(engine: Engine, page: str):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _body(self, code, data: bytes, ctype):
            self.send_response(code)
            self._cors()
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, obj):
            self._body(code, json.dumps(obj).encode(), "application/json")

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/events":
                return self._events()
            if path == "/debug":
                return self._body(200, DEBUG_PAGE.encode(), "text/html; charset=utf-8")
            if path == "/state":
                return self._json(200, engine.state())
            if path == "/":
                p = os.path.join(HERE, page)
                if os.path.exists(p):
                    with open(p, "rb") as f:
                        return self._body(200, f.read(), "text/html; charset=utf-8")
                self.send_response(302)
                self.send_header("Location", "/debug")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            p = os.path.realpath(os.path.join(HERE, path.lstrip("/")))
            ext = os.path.splitext(p)[1]
            if p.startswith(HERE + os.sep) and ext in STATIC_EXT and os.path.isfile(p):
                with open(p, "rb") as f:
                    return self._body(200, f.read(), STATIC_EXT[ext])
            self._body(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.split("?")[0] != "/control":
                return self._body(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                c = json.loads(self.rfile.read(n) or b"{}")
                self._json(200, {"ok": True, "state": engine.control(c)})
            except Exception as ex:
                self._json(400, {"ok": False, "error": str(ex), "state": engine.state()})

        def _events(self):
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.close_connection = True
            q = engine.subscribe()
            try:
                self.wfile.write(b"retry: 1000\n\n")
                self.wfile.flush()
                while True:
                    try:
                        kind, msg = q.get(timeout=2)
                    except queue.Empty:       # quiet (paused / done): heartbeat with the state
                        kind, msg = "heartbeat", json.dumps(engine.state())
                    self.wfile.write(f"event: {kind}\ndata: {msg}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                engine.unsubscribe(q)

    return H


# =============================================================================== main
def load_wiring(real):
    if real:
        from self_reward import real_wiring
        return real_wiring()
    return synthetic_wiring()


def bench(wiring, n, compare, eyes="color", eyes_desc="hybrid"):
    """Run the story with no pacing and no clients; report ticks/sec over n ticks (after training)."""
    eng = Engine(wiring, tps=0, compare=compare, paused=True, eyes=eyes, eyes_desc=eyes_desc)
    time.sleep(0.5)
    eng.control({"cmd": "speed", "tps": 0})
    t0, k0 = time.time(), eng.tick
    eng.control({"cmd": "resume"})
    while eng.tick - k0 < n:
        time.sleep(0.05)
    dt = time.time() - t0
    eng.control({"cmd": "pause"})
    tt = np.array(eng.tick_time[-n:]) * 1000
    print(f"{wiring.source}: {eng.tick - k0} ticks in {dt:.1f} s = {(eng.tick - k0) / dt:.1f} ticks/s "
          f"(stage now {eng.stage}; frame build incl. value readout median {np.median(tt):.1f} ms)"
          f"{' with comparison ' + compare if compare else ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="FlyWire v783 mushroom body (mb_wiring_flywire783.npz)")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--seed", type=int, default=None, help="first run's seed (default: from the clock)")
    ap.add_argument("--tps", type=float, default=8.0, help="ticks per second (0 = as fast as possible)")
    ap.add_argument("--page", default="demo_show_live.html", help="file served at /")
    ap.add_argument("--compare", nargs="?", const="cut", default=None, choices=CMP_KINDS,
                    help="comparison learner run in lockstep: cut (default if no value), mlp, lineartd")
    ap.add_argument("--route", default="journey", help=f"roam_sim.ROUTES key: {list(R.ROUTES)}")
    ap.add_argument("--variant", default="natural", choices=("strict", "natural"),
                    help="natural: eating fruit (apple, orange) gives sugar; strict: no sugar after training")
    ap.add_argument("--body", default="sim", choices=("sim", "real"))
    ap.add_argument("--search", default=None, choices=("turn", "explore"),
                    help="what the loop does when nothing is valued (default: roam_sim's walk setting)")
    ap.add_argument("--paused", action="store_true", help="start paused")
    ap.add_argument("--loop", action="store_true", help="restart with a new seed 20 s after each run ends")
    ap.add_argument("--eyes", default="color", choices=("color", "photo"),
                    help="color: 96x24 colour-disc camera + hue parts; photo: photo_sim's 320x240 photo camera "
                         "+ pretrained eyes (needs --real)")
    ap.add_argument("--eyes-desc", default="hybrid", choices=("hybrid", "color", "cnn"),
                    help="photo eyes' object descriptor (photo_sim.PhotoEyes desc)")
    ap.add_argument("--bench", type=int, default=0, help="measure ticks/sec over N ticks and exit")
    a = ap.parse_args()
    wiring = load_wiring(a.real)
    if a.bench:
        bench(wiring, a.bench, a.compare, eyes=a.eyes, eyes_desc=a.eyes_desc)
        return
    eng = Engine(wiring, tps=a.tps, seed=a.seed, compare=a.compare, route=a.route, variant=a.variant,
                 body=a.body, loop=a.loop, paused=a.paused, search=a.search, eyes=a.eyes, eyes_desc=a.eyes_desc)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(eng, a.page))
    srv.daemon_threads = True
    print(f"demo_live: {wiring.source} wiring, http://localhost:{a.port}/  (debug: /debug, stream: /events)",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
