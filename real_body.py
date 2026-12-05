"""The real-world body: the SAME brain_loop that drives the simulated dog (roam_sim.brain_loop) drives a
real Petoi Bittle with a camera. Only the Body changes: frame() = a camera frame, send() = a Bittle
skill, ate() = the human gives sugar (key) or, optionally, the food fills the view.

    python3 real_body.py --selftest                               # no hardware: closed-loop synthetic tests
    python3 real_body.py --robot mock --synthetic --show          # watch the loop on a synthetic camera
    python3 real_body.py --robot mock --video clip.mp4 --show     # a recorded video, commands only logged
    python3 real_body.py --list-ports                             # find the Bittle's USB serial port
    python3 real_body.py --motor-test --port /dev/cu.usbmodemXXXX # 1-line motor check (stand, walk, turn, rest)
    python3 real_body.py --camera-test --url http://PHONE:8080/video   # camera + what the brain sees, no robot
    python3 real_body.py --robot bittle --port /dev/cu.usbmodemXXXX --url http://PHONE:8080/video --show
    python3 real_body.py --robot bittle --ble --camera 0 --show --real --load brain_state.npz
    python3 real_body.py --robot bittle --port ... --camera 0 --dry-run --show   # prints, never moves

  --robot mock      log-only stand-in for the robot (default; also what --dry-run uses)
  --robot kitmock   the kit's MockBittle firmware simulator behind the real Bittle class (tests the
                    exact serial-protocol code path with no hardware)
  --robot bittle    the real dog, USB serial (--port, auto-detected if omitted) or Bluetooth (--ble [NAME])
  --eyes color      saturated colour parts -> 12-bin hue histograms (same format as the sim's walk_parts)
  --eyes pretrained eyes.py frozen ImageNet CNN via live_demo.EyesFront: proposals -> embedding -> 685 PNs
                    (use with --real: the FlyWire wiring has 685 PNs, one per eyes feature)

Keys (window focused; --show):
  s / space  SUGAR: "it ate" (ate() is True on the next tick).  While PAUSED: a sugar glance at what it sees
             (hold the food in front of the camera and tap s a few times = teaching)
  p          pause / resume (dog stands; the brain does not run)
  Esc / x    EMERGENCY STOP: rest + servos off immediately, ignore the brain until g
  g          get up again after an emergency stop (and resume)
  n          new episode (you picked the dog up / moved it: nothing that follows is linked)
  b / B      grab / clear an empty-scene background reference
  w          save the brain to --state          q   quit (the dog is put to rest)
Ctrl-C, closing the program, an exception, or no command for --watchdog s all stop/rest the dog.

Everything that talks to the robot or the camera is UNTESTED ON HARDWARE (see HARDWARE CHECKLIST at the end).
"""

from __future__ import annotations

import argparse
import atexit
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
KIT_SRC = HERE / "kit/packages/flybrain-edge/src"

try:
    import cv2
except ImportError:  # pragma: no cover
    raise SystemExit("needs OpenCV (python3 -m pip install opencv-python)")

from roam_sim import BRAIN_KW, CMDS, Body, LoopStats, brain_loop, walk_loop_params  # noqa: E402
from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring  # noqa: E402
from sim_arena import N_BINS, Arena, Obj  # noqa: E402
import live_demo as LD  # noqa: E402  (FeatureParams, extract, hue_hist, HUE_NAMES, SIZE)

WORK = LD.SIZE                     # (w, h) = (160, 120): every frame is processed at this size
DEFAULT_SKILLS = {"forward": "wkF", "left": "vtL", "right": "vtR", "stop": "up"}


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


# =============================================================================== robot drivers
class Driver:
    """Blocking robot primitives. Called ONLY from the CommandGate worker thread (and on close)."""
    name = "driver"
    def start(self): pass                       # connect + stand
    def skill(self, cmd: str, name: str): raise NotImplementedError
    def rest(self): pass
    def stand(self): pass
    def close(self): pass


class LogDriver(Driver):
    """--robot mock / --dry-run: prints and records every command the real robot would get."""
    def __init__(self, label="mock", quiet=False):
        self.name, self.quiet, self.history = label, quiet, []
        self.t0 = time.monotonic()

    def _p(self, s):
        self.history.append((time.monotonic() - self.t0, s))
        if not self.quiet:
            log(f"[{self.name}] {s}")

    def start(self): self._p("connect + stand (kup)")
    def skill(self, cmd, name): self._p(f"{cmd:<8} -> k{name}")
    def rest(self): self._p("REST (d)")
    def stand(self): self._p("stand (kup)")
    def close(self): self._p("close: rest (d)")


class KitDriver(Driver):
    """The kit's flybrain_edge.bittle.Bittle over a transport (USB serial, BLE, or the kit's firmware mock).
    UNTESTED ON HARDWARE. API used: open_transport(mock=, port=, ble=) (bittle/__init__.py:27),
    Bittle.connect() (robot.py:178), stand(balance) (robot.py:572), skill(name, wait, timeout) (robot.py:530),
    rest() (robot.py:581), close(rest=True) (robot.py:733)."""

    def __init__(self, mock=False, port=None, ble=None, balance=True, skill_timeout=2.0):
        sys.path.insert(0, str(KIT_SRC))
        try:
            from flybrain_edge.bittle import Bittle, open_transport
        except ImportError as e:
            raise SystemExit(f"cannot import the kit's flybrain_edge.bittle ({e}); expected under {KIT_SRC}")
        if not mock:
            need = "bleak" if ble else "serial"
            try:
                __import__(need)
            except ImportError:
                raise SystemExit(f"--robot bittle needs the python package {'bleak' if ble else 'pyserial'}: "
                                 f"{sys.executable} -m pip install {'bleak' if ble else 'pyserial'}")
        self.bot = Bittle(open_transport(mock=mock, port=port, ble=ble))
        self.name = "kitmock" if mock else ("bittle-ble" if ble else "bittle-usb")
        self.balance, self.skill_timeout = balance, skill_timeout

    def start(self):
        log(f"[{self.name}] connecting ({self.bot.transport.description}) ...")
        self.bot.connect()
        log(f"[{self.name}] connected: model={self.bot.model} version={self.bot.version}")
        self.bot.stand(balance=self.balance)

    def skill(self, cmd, name):
        # wait=True is fine: we run in the gate's worker thread. Gaits echo at once, postures after the
        # transition (NOTES.md:20), so a "stop" (kup) blocks this thread ~0.5-1 s, never the brain loop.
        ok = self.bot.skill(name, wait=True, timeout=self.skill_timeout)
        if not ok:
            log(f"[{self.name}] !! no echo for k{name} (sent anyway; check the skill name exists)")

    def rest(self): self.bot.rest()
    def stand(self): self.bot.stand(balance=self.balance)
    def close(self):
        self.bot.close(rest=True)
        log(f"[{self.name}] closed: rest (d) sent, servos off")


class CommandGate:
    """Non-blocking command path between the brain loop and the robot.

    request(cmd) returns at once; a worker thread sends the LATEST wanted command (older ones are dropped,
    so a slow link never builds a queue) subject to:
      * dedup: a gait keeps running on the Bittle, so the same command is never re-sent;
      * min_gap: at most one command per min_gap seconds;
      * dwell: a gait (forward/left/right) is kept at least `dwell` s before switching to another gait,
        so per-tick flicker (left,right,left...) does not shake the dog; "stop" skips the dwell;
      * watchdog: no request() for `watchdog` s (loop stalled, camera dead, paused) -> stop;
      * estop(): rest immediately, ignore requests until resume()."""

    def __init__(self, driver: Driver, skills=None, min_gap=0.15, dwell=0.5, watchdog=1.5):
        self.d, self.skills = driver, dict(DEFAULT_SKILLS, **(skills or {}))
        self.min_gap, self.dwell, self.watchdog = min_gap, dwell, watchdog
        self.want, self.current = "stop", "stop"    # current = what the robot is executing (last sent)
        self.t_sent = self.t_change = 0.0
        self.t_req = time.monotonic()
        self.estopped = False
        self.n_sent = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._run = True
        self._closed = False
        self._busy = threading.Lock()                # held while the driver is talking
        self.d.start()
        self._th = threading.Thread(target=self._loop, name="cmd-gate", daemon=True)
        self._th.start()

    def request(self, cmd):
        if cmd not in CMDS:
            raise ValueError(cmd)
        with self._lock:
            self.t_req = time.monotonic()
            if not self.estopped:
                self.want = cmd
        self._wake.set()

    def _due(self, now):
        w = self.want
        if self.estopped or w == self.current:
            return None
        if now - self.t_sent < self.min_gap:
            return None
        if w != "stop" and self.current != "stop" and now - self.t_change < self.dwell:
            return None
        return w

    def _loop(self):
        while self._run:
            self._wake.wait(0.02)
            self._wake.clear()
            now = time.monotonic()
            with self._lock:
                if now - self.t_req > self.watchdog and not self.estopped:
                    self.want = "stop"
                cmd = self._due(now)
            if cmd is None:
                continue
            with self._busy:
                if not self._run or self.estopped:
                    continue
                try:
                    self.d.skill(cmd, self.skills[cmd])
                except Exception as e:  # noqa: BLE001 - a failed command must not kill the loop
                    log(f"!! command {cmd} failed: {e!r}")
                t = time.monotonic()
                with self._lock:
                    self.t_sent = t
                    if cmd != self.current:
                        self.t_change = t
                    self.current = cmd
                    self.n_sent += 1

    def estop(self):
        with self._lock:
            self.estopped, self.want = True, "stop"
        log("!! EMERGENCY STOP: rest")
        try:
            self.d.rest()            # straight from the caller: do not wait for the worker
        except Exception as e:  # noqa: BLE001
            log(f"!! rest failed: {e!r}  -> SWITCH THE DOG OFF")
        with self._lock:
            self.current = "stop"

    def resume(self):
        with self._busy:
            self.d.stand()
        with self._lock:
            self.estopped, self.want, self.current = False, "stop", "stop"
            self.t_req = time.monotonic()
        log("resumed (standing)")

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._run = False
        self._wake.set()
        self._th.join(timeout=3.0)
        try:
            self.d.close()           # Bittle.close() flushes and RESTS the dog
        except Exception as e:  # noqa: BLE001
            log(f"!! close failed: {e!r}  -> SWITCH THE DOG OFF")


# =============================================================================== camera sources
class LatestFrame:
    """Live camera (index) or http/mjpeg URL. A background thread drains the stream and keeps only the
    newest frame, so the brain never acts on a buffered, seconds-old picture (OpenCV queues frames)."""

    def __init__(self, target, label):
        self.label = label
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open camera {label}")
        try:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            pass
        self.frame, self.t, self.n = None, 0.0, 0
        self._run = True
        self._cv = threading.Condition()
        self._th = threading.Thread(target=self._loop, daemon=True, name="camera")
        self._th.start()

    def _loop(self):
        fails = 0
        while self._run:
            ok, f = self.cap.read()
            if not ok:
                fails += 1
                time.sleep(0.02)
                continue
            fails = 0
            with self._cv:
                self.frame, self.t = f, time.monotonic()
                self.n += 1
                self._cv.notify_all()

    def read(self, timeout=2.0):
        with self._cv:
            n0 = self.n
            self._cv.wait_for(lambda: self.n > n0 or not self._run, timeout)  # a frame newer than the last read
            return self.frame

    def age(self):
        return time.monotonic() - self.t if self.t else float("inf")

    def close(self):
        self._run = False
        self._th.join(timeout=1.0)
        self.cap.release()


class VideoFile:
    """A video file, read frame by frame in loop order (deterministic; loops at the end)."""
    def __init__(self, path, step=1):
        self.cap, self.step = cv2.VideoCapture(path), max(1, step)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open video {path}")
        self.label, self.n = path, 0

    def read(self, timeout=None):
        for _ in range(self.step):
            ok, f = self.cap.read()
            if not ok:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = self.cap.read()
        self.n += 1
        return f if ok else None

    def age(self): return 0.0
    def close(self): self.cap.release()


class SynthWorld:
    """TEST HARNESS (no hardware): a closed-loop camera. The sim arena rendered at WORK size, and the dog
    moves in REAL TIME by whatever gait the CommandGate last actually sent (so dwell, rate limits, posture
    delays and camera latency are all in the loop), plus gait shake. Touching `food` sets the body's sugar
    flag, as a human pressing s would. The brain never sees any of this state."""

    def __init__(self, objects, pose, gate_ref, fwd_speed=0.15, turn_rate=np.deg2rad(35), latency=1,
                 shake_px=3, seed=0, food="apple", touch=0.2):
        self.ar = Arena(seed=seed, noise=0.03, jitter=0.06)
        self.ar.objects = [Obj(n, rgb, x, y, r) for n, rgb, x, y, r in objects]
        self.ar.pose(*pose)
        self.gate_ref, self.v, self.w = gate_ref, fwd_speed, turn_rate
        self.buf, self.latency, self.shake = deque(maxlen=latency + 1), latency, shake_px
        self.rng = np.random.default_rng(seed + 1)
        self.t = time.monotonic()
        self.food, self.touch, self.armed, self.body = food, touch, True, None
        self.label, self.trace = "synthetic", []

    def read(self, timeout=None):
        now = time.monotonic()
        dt, self.t = now - self.t, now
        cmd = self.gate_ref().current if self.gate_ref() is not None else "stop"
        a = self.ar
        if cmd == "forward":
            nx, ny = a.x + self.v * dt * np.cos(a.heading), a.y + self.v * dt * np.sin(a.heading)
            if all(np.hypot(o.x - nx, o.y - ny) > o.r + 0.06 for o in a.objects):
                a.x, a.y = nx, ny
            a.heading += self.rng.normal(0, 0.02)
        elif cmd in ("left", "right"):
            a.heading += (1 if cmd == "left" else -1) * self.w * dt * (1 + 0.2 * self.rng.normal())
        self.trace.append((now, a.x, a.y, a.heading, cmd))
        f = next((o for o in a.objects if o.name == self.food), None)
        if f is not None and self.body is not None:
            d = np.hypot(f.x - a.x, f.y - a.y)
            if self.armed and d < f.r + 0.06 + self.touch:
                self.armed = False
                self.body.give_sugar("touched the food (synthetic)")
            elif d > f.r + 0.06 + self.touch + 0.25:
                self.armed = True
        img = a.render(WORK[0], WORK[1])
        if cmd != "stop" and self.shake:  # the gait shakes the head-mounted camera
            dy, dx = self.rng.integers(-self.shake, self.shake + 1, 2)
            img = np.roll(img, (int(dy), int(dx)), (0, 1))
        self.buf.append((np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8))
        return self.buf[0]

    def dist(self, name):
        o = next(o for o in self.ar.objects if o.name == name)
        return float(np.hypot(o.x - self.ar.x, o.y - self.ar.y))

    def age(self): return 0.0
    def close(self): pass


# =============================================================================== eyes (features_fn)
def _bins12(hue01, n=N_BINS):
    return np.round(hue01 * n).astype(int) % n


class ColorEyes:
    """features_fn for real frames, the real-camera twin of roam_sim.walk_parts:
    img (H, W, 3) float RGB -> ([L, C, R] hue histograms, [L, C, R] object fill, parts).

    Object mask = live_demo.extract (saturation/brightness threshold, optional empty-scene background
    subtraction, 3x3 opening, blobs between min_px and max_frac of the frame). Each blob is then split into
    hue parts like walk_parts does (an apple sitting in a red bowl = two parts), except that neighbouring
    hue bins are merged first (real objects straddle bin edges). Part = {"x": 12-bin hue histogram,
    "thirds": [L, C, R] covered, "third", "size", "box", "bin"}; brain_loop puts "value" on it."""

    def __init__(self, params: LD.FeatureParams = None):
        self.p = params or LD.FeatureParams(min_px=60, k_blobs=6, max_frac=0.85)
        self.last = None
        self.n_features = N_BINS

    def grab_background(self):
        """Empty-scene reference: only meaningful while the dog stands still (B clears it before walking)."""
        if self.last is not None:
            self.p.bg_ref = self.last["small"].copy()

    def __call__(self, img):
        bgr = img if img.dtype == np.uint8 else (np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8)
        ex = LD.extract(bgr, self.p)
        small, mask = ex["img"], ex["bmask"]
        H, W = mask.shape
        hue = cv2.cvtColor(small, cv2.COLOR_BGR2HSV_FULL)[..., 0] / 256.0
        bins = np.full(mask.shape, -1)
        bins[mask] = _bins12(hue[mask])
        n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        min_part = max(6, self.p.min_px // 3)
        parts, used = [], np.zeros_like(mask)
        for k in range(1, n):
            blob = lab == k
            cnt = np.bincount(bins[blob], minlength=N_BINS)
            present = [b for b in range(N_BINS) if cnt[b] >= min_part]
            for grp in _adjacent_groups(present):
                pm = blob & np.isin(bins, grp)
                m2, l2 = cv2.connectedComponents(pm.astype(np.uint8), connectivity=8)
                for j in range(1, m2):
                    ys, xs = np.nonzero(l2 == j)
                    if len(xs) < min_part:
                        continue
                    used[ys, xs] = True
                    c3 = np.bincount(xs * 3 // W, minlength=3)
                    parts.append({"x": LD.hue_hist(hue[ys, xs]), "bin": int(np.bincount(bins[ys, xs]).argmax()),
                                  "thirds": [bool(c >= max(3, min_part // 4)) for c in c3],
                                  "third": int(np.mean(xs) * 3 // W), "size": len(xs) / (H * W),
                                  "px3": c3, "box": (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                                  "x0": int(xs.min()), "x1": int(xs.max()), "cx": float(np.mean(xs) / W)})
        feats, fills = [], []
        for i in range(3):
            ps = [p for p in parts if p["thirds"][i]]
            feats.append(np.mean([p["x"] for p in ps], 0) if ps else np.zeros(N_BINS))
            fills.append(float(used[:, i * W // 3:(i + 1) * W // 3].mean()) if ps else 0.0)
        self.last = {"small": small, "mask": used, "parts": parts, "feats": feats, "fills": fills}
        return feats, fills, parts


def _adjacent_groups(bins):
    """[0, 1, 5, 11] -> [[11, 0, 1], [5]]: hue bins next to each other on the wheel form one group."""
    s = set(bins)
    groups, seen = [], set()
    for b in bins:
        if b in seen:
            continue
        g, stack = [], [b]
        while stack:
            c = stack.pop()
            if c in seen or c not in s:
                continue
            seen.add(c)
            g.append(c)
            stack += [(c - 1) % N_BINS, (c + 1) % N_BINS]
        groups.append(g)
    return groups


class PretrainedEyes:
    """--eyes pretrained: the frozen ImageNet CNN eyes (eyes.py) through live_demo.EyesFront, exactly as the
    live demo uses them: colour-independent proposals (eyes.Proposer, "contrast" mode: no background, the
    camera moves) -> one batched MobileNetV3 pass (eyes.Eyes.embed) -> fixed map onto the PNs (Eyes.to_pn).
    Each proposal becomes a part (x = its PN vector, length P = 685); thirds / fills from its box.
    Crops are cut from the FULL-resolution camera frame when the body is attached (body.last_bgr)."""

    def __init__(self, size=160, k=4, desc="cnn", split=True):
        try:
            self.front = LD.EyesFront(size=size, k_blobs=k, desc=desc, split=split)
        except Exception as e:  # noqa: BLE001 - onnxruntime / model export missing
            raise SystemExit(f"--eyes pretrained unavailable ({e!r}). Use --eyes color.")
        self.n_features = self.front.P
        self.body, self.last = None, None
        log(f"pretrained eyes: {self.front.eyes.name}, descriptor {desc}, {self.n_features} PN inputs")

    def grab_background(self):
        log("pretrained eyes: no background on a moving dog (proposals use contrast to the frame border)")

    def __call__(self, img):
        if self.body is not None and self.body.last_bgr is not None and img.dtype != np.uint8:
            bgr = self.body.last_bgr                      # full-res frame this tick
        else:
            bgr = img if img.dtype == np.uint8 else (np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8)
        ex = self.front(bgr)
        small = ex["img"]
        H, W = small.shape[:2]
        parts, used = [], np.zeros((H, W), bool)
        for b in ex["blobs"]:
            x, y, w, h = b["box"]
            x0, y0, x1, y1 = x, y, min(W - 1, x + w), min(H - 1, y + h)
            used[y0:y1 + 1, x0:x1 + 1] = True
            cov = [max(0, min(x1 + 1, (i + 1) * W // 3) - max(x0, i * W // 3)) for i in range(3)]
            parts.append({"x": np.asarray(b["feat"], float), "thirds": [c >= 3 for c in cov],
                          "third": int((x0 + x1) / 2 * 3 // W), "size": w * h / (H * W), "box": (x0, y0, x1, y1),
                          "bin": None, "label": b.get("label", "part"), "x0": x0, "x1": x1, "cx": (x0 + x1) / 2 / W})
        feats, fills = [], []
        for i in range(3):
            ps = [p for p in parts if p["thirds"][i]]
            feats.append(np.mean([p["x"] for p in ps], 0) if ps else np.zeros(self.n_features))
            fills.append(float(used[:, i * W // 3:(i + 1) * W // 3].mean()) if ps else 0.0)
        self.last = {"small": small, "mask": used, "parts": parts, "feats": feats, "fills": fills}
        return feats, fills, parts


# =============================================================================== the body
class RealBody(Body):
    """frame(): newest camera frame at WORK size, (H, W, 3) float RGB 0..1 (what the sim body returns);
    paces the loop to one tick per `tick` s (one tick = one command, like one sim step).
    send(cmd): to the CommandGate (non-blocking).  ate(): True once per sugar (key / UI flag / synthetic
    touch), or once when a part of hue `eat_bin` fills > eat_frac of the centre third (optional)."""

    def __init__(self, source, gate: CommandGate, tick=0.25, eyes=None, eat_bin=None, eat_frac=0.35,
                 ui=None, mirror=False):
        self.src, self.gate, self.tick, self.eyes, self.ui = source, gate, tick, eyes, ui
        self.eat_bin, self.eat_frac, self.mirror = eat_bin, eat_frac, mirror
        self._sugar, self._eat_armed = 0, True
        self.paused, self.quit = False, False
        self.t_next = time.monotonic()
        self.last_bgr, self.last_cmd, self.n_frames, self.cam_lag = None, "stop", 0, 0.0
        self.sugar_log = []

    # ---- flags (keys / UI / harness)
    def give_sugar(self, why="key"):
        self._sugar += 1
        self.sugar_log.append((time.monotonic(), why))

    # ---- Body
    def frame(self):
        while self.paused or self.gate.estopped:
            if self.quit:
                break
            self.gate.request("stop")
            if self.ui is not None:
                self.ui.hold(self)
            else:
                time.sleep(0.05)
        now = time.monotonic()
        if self.t_next > now:
            time.sleep(self.t_next - now)
        self.t_next = max(self.t_next + self.tick, time.monotonic())
        t0 = time.monotonic()
        f = None
        while f is None:
            f = self.src.read()
            if f is None:
                if time.monotonic() - t0 > 3.0:
                    raise RuntimeError(f"no camera frame for 3 s from {getattr(self.src, 'label', '?')}")
                self.gate.request("stop")
                time.sleep(0.02)
        self.cam_lag = self.src.age()
        if self.mirror:
            f = cv2.flip(f, 1)
        self.last_bgr = f
        self.n_frames += 1
        small = cv2.resize(f, WORK, interpolation=cv2.INTER_AREA)
        return small[..., ::-1].astype(np.float32) / 255.0

    def send(self, cmd):
        if cmd not in CMDS:
            raise ValueError(cmd)
        self.last_cmd = cmd
        if not self.paused:
            self.gate.request(cmd)

    def ate(self):
        if self._sugar > 0:
            self._sugar -= 1
            return True
        if self.eat_bin is None or self.eyes is None or self.eyes.last is None:
            return False
        L = self.eyes.last
        W = L["mask"].shape[1]
        area = L["mask"].shape[0] * (W // 3)
        fill = sum(p["px3"][1] for p in L["parts"] if p.get("bin") == self.eat_bin and "px3" in p) / max(area, 1)
        if self._eat_armed and fill > self.eat_frac:
            self._eat_armed = False
            self.sugar_log.append((time.monotonic(), f"food filled the view ({fill:.2f})"))
            return True
        if fill < self.eat_frac / 2:
            self._eat_armed = True
        return False


# =============================================================================== the overlay window
def _txt(c, s, xy, sc=0.6, col=(255, 255, 255), th=1):
    cv2.putText(c, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(c, s, xy, cv2.FONT_HERSHEY_SIMPLEX, sc, col, th, cv2.LINE_AA)


class UI:
    """OpenCV overlay + keys. on_tick is brain_loop's on_event (runs in the main thread)."""

    def __init__(self, brain, eyes, gate, show=True, record=None, state="brain_state.npz", rng=None,
                 verbose=False):
        self.brain, self.eyes, self.gate, self.show, self.state = brain, eyes, gate, show, state
        self.rng = rng or np.random.default_rng(0)
        self.body = None
        self.trace = deque(maxlen=120)
        self.msg, self.msg_t = "", 0.0
        self.last = None
        self.verbose = verbose
        self.cmd_hist = []
        self.writer = None
        self.sugar_flash = 0.0
        self.n_ticks = 0
        if record:
            self.writer = cv2.VideoWriter(record, cv2.VideoWriter_fourcc(*"mp4v"), 8, (1000, 560))
        if show:
            cv2.namedWindow("fly brain -> Bittle", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("fly brain -> Bittle", 1000, 560)

    def say(self, s):
        self.msg, self.msg_t = s, time.time()
        log(s)

    # ---- brain_loop event
    def on_tick(self, e):
        if e.get("kind") != "tick":
            return
        self.n_ticks += 1
        self.last = e
        self.trace.append(tuple(e["dop"]))
        self.cmd_hist.append(e["cmd"])
        if e["ate"]:
            self.sugar_flash = time.time() + 0.8
        if self.verbose:
            v = " ".join(f"{x:+.3f}" if x > -1 else "  -- " for x in e["vals"])
            log(f"tick {self.n_ticks:4d} L/C/R {v} -> {e['cmd']:<7} robot={self.gate.current:<7}"
                f"{' SUGAR' if e['ate'] else ''}{' learned' if e['learned'] else ''}")
        self._draw_and_keys()

    def hold(self, body):
        """Called by RealBody.frame() while paused / e-stopped: keep the window alive; s = teaching glance."""
        self._draw_and_keys(wait=30)
        if not self.show:
            time.sleep(0.03)

    def _draw_and_keys(self, wait=1):
        if not (self.show or self.writer):
            return
        c = self.render()
        if self.writer is not None:
            self.writer.write(c)
        if self.show:
            cv2.imshow("fly brain -> Bittle", c)
            k = cv2.waitKey(wait) & 0xFF
            if k != 255:
                self.key(k)

    def key(self, k):
        b = self.body
        ch = chr(k) if k < 128 else ""
        if ch in ("s", " "):
            if b.paused and b.last_bgr is not None:       # teaching glance: sugar on what it sees now
                _, _, parts = self.eyes(cv2.resize(b.last_bgr, WORK, interpolation=cv2.INTER_AREA))
                views = [p["x"] for p in parts]
                if views:
                    self.brain.see(views, sugar=1.0, rng=self.rng)
                    self.brain.end_episode()
                    self.say(f"taught: sugar on {len(views)} part(s); "
                             f"value now {max(self.brain.value(v) for v in views):+.3f}")
                else:
                    self.say("teach: nothing seen (check the mask)")
            else:
                b.give_sugar("key")
                self.sugar_flash = time.time() + 0.8
                self.say("SUGAR")
        elif ch == "p":
            b.paused = not b.paused
            self.gate.request("stop")
            self.say("PAUSED (s = teach)" if b.paused else "running")
        elif k == 27 or ch == "x":
            self.gate.estop()
            self.say("EMERGENCY STOP (g = get up)")
        elif ch == "g":
            if self.gate.estopped:
                self.gate.resume()
            b.paused = False
        elif ch == "n":
            self.brain.end_episode()
            self.say("new episode")
        elif ch == "b":
            self.eyes.grab_background()
            self.say("background grabbed")
        elif ch == "B":
            if hasattr(self.eyes, "p"):
                self.eyes.p.bg_ref = None
            self.say("background cleared")
        elif ch == "w":
            save_brain(self.brain, self.state)
            self.say(f"saved {self.state}")
        elif ch == "q":
            b.quit = True
            b.paused = False
            self.say("quit")

    def render(self):
        W, H = 1000, 560
        c = np.full((H, W, 3), 22, np.uint8)
        L = self.eyes.last
        e = self.last or {"vals": [-1, -1, -1], "cmd": "stop", "parts": [], "dop": [0, 0], "learned": False}
        if L is not None:
            sx = 640 / L["small"].shape[1]
            cam = cv2.resize(L["small"], (640, 480), interpolation=cv2.INTER_NEAREST)
            mk = cv2.resize(L["mask"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST).astype(bool)
            cam[mk] = (0.65 * cam[mk] + 0.35 * np.array([0, 255, 0])).astype(np.uint8)
            for i in (1, 2):
                cv2.line(cam, (i * 640 // 3, 0), (i * 640 // 3, 480), (255, 255, 255), 1)
            pk = max(getattr(self.brain, "v_peak", 0.0), 0.05)
            for p in (e.get("parts") or L["parts"]):
                v = p.get("value", float(self.brain.value(p["x"])))
                x0, y0, x1, y1 = (int(z * sx) for z in p["box"])
                like = float(np.clip(v / pk, 0, 1))
                col = (0, 255, 255) if like > 0.25 else (200, 200, 200)
                cv2.rectangle(cam, (x0, y0), (x1, y1), col, 1 + int(5 * like))
                _txt(cam, f"{LD.HUE_NAMES[p['bin']] if p.get('bin') is not None else p.get('label', 'part')[:14]}"
                     f" {v:+.2f}" if v > -1 else "seen (ignored)", (x0, max(14, y0 - 4)), 0.5, col)
            c[50:530, 10:650] = cam
        _txt(c, f"camera (lag {self.body.cam_lag * 1000:.0f} ms)  mask green, box width = value"
             if self.body else "camera", (12, 40), 0.55)
        # values per third
        x0 = 670
        _txt(c, "value per third", (x0, 70), 0.6)
        vals = e["vals"]
        top = max([0.05] + [v for v in vals if v > -1])
        for i, (n, v) in enumerate(zip("LCR", vals)):
            y = 90 + i * 34
            _txt(c, n, (x0, y + 18), 0.6)
            if v > -1:
                cv2.rectangle(c, (x0 + 25, y + 4), (x0 + 25 + int(220 * max(v, 0) / top), y + 24), (80, 220, 80), -1)
                _txt(c, f"{v:+.3f}", (x0 + 255, y + 20), 0.5)
            else:
                _txt(c, "--", (x0 + 30, y + 20), 0.5, (150, 150, 150))
        # command
        _txt(c, "brain says", (x0, 220), 0.55)
        _txt(c, e["cmd"].upper(), (x0, 262), 1.3, (0, 255, 0), 3)
        _txt(c, f"robot doing: {self.gate.current}  (sent {self.gate.n_sent})", (x0, 290), 0.5)
        st = "EMERGENCY STOP (g)" if self.gate.estopped else ("PAUSED (p, s=teach)" if self.body and self.body.paused else "")
        if st:
            _txt(c, st, (x0, 320), 0.7, (0, 80, 255), 2)
        # dopamine
        gx, gy, gw, gh = x0, 350, 310, 110
        cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), (70, 70, 70), 1)
        tr = list(self.trace)
        tmax = max(0.02, max([max(a, b) for a, b in tr], default=0.02))
        for k, col in ((0, (80, 200, 255)), (1, (255, 160, 60))):
            pts = [(gx + int(i * gw / 119), gy + gh - 2 - int(min(t[k] / tmax, 1) * (gh - 6))) for i, t in enumerate(tr)]
            if len(pts) > 1:
                cv2.polylines(c, [np.array(pts)], False, col, 2, cv2.LINE_AA)
        _txt(c, "dopamine from us", (gx + 4, gy + 16), 0.45, (80, 200, 255))
        _txt(c, "dopamine from itself", (gx + 4, gy + 34), 0.45, (255, 160, 60))
        _txt(c, "s sugar   p pause (s = teach)   Esc STOP   g up", (x0, 485), 0.42, (180, 180, 180))
        _txt(c, "n new episode   b/B background   w save   q quit", (x0, 505), 0.42, (180, 180, 180))
        if self.msg and time.time() - self.msg_t < 3:
            _txt(c, self.msg, (12, 552), 0.6, (0, 255, 255))
        if time.time() < self.sugar_flash:
            cv2.rectangle(c, (0, 0), (W - 1, H - 1), (0, 220, 255), 8)
            _txt(c, "SUGAR!", (430, 30), 1.0, (0, 220, 255), 2)
        return c

    def close(self):
        if self.writer is not None:
            self.writer.release()
        if self.show:
            cv2.destroyAllWindows()


# =============================================================================== brain helpers
def loop_params(**kw):
    """roam_sim's walk-story loop settings, with pixel-based ones rescaled from the sim's 96 px wide camera
    to WORK width (fields that a given roam_sim version lacks are skipped)."""
    p = walk_loop_params()
    if hasattr(p, "group_gap"):
        kw.setdefault("group_gap", int(round(p.group_gap * WORK[0] / 96)))
    return replace(p, **{k: v for k, v in kw.items() if hasattr(p, k)})



def make_wiring(real):
    if real:
        try:
            from self_reward import real_wiring
            w = real_wiring()
            assert isinstance(w, MBWiring)
            return w
        except Exception as e:  # noqa: BLE001
            print("!" * 70 + f"\n!! --real FAILED ({e!r}); FALLING BACK TO SYNTHETIC WIRING\n" + "!" * 70)
    return synthetic_wiring()


def make_brain(wiring, n_features, seed=0, feedback_cut=False):
    kw = dict(BRAIN_KW)
    usage_rate = kw.pop("usage_rate", None)
    b = SelfRewardBrain(control(wiring, "no_feedback") if feedback_cut else wiring, n_features, seed=seed, **kw)
    if usage_rate is not None:
        b.usage_rate = usage_rate
    if n_features != N_BINS:  # pretrained eyes: PN i <- eyes feature i (as live_demo.Demo.new_brain)
        if n_features == b.kc_pn.shape[1]:
            b.feat_to_pn = np.arange(n_features)
        else:
            log(f"!! eyes give {n_features} features but the wiring has {b.kc_pn.shape[1]} PNs: random tiling "
                "(use --real for the 685-PN FlyWire wiring)")
    return b


def save_brain(brain, path):  # same format as live_demo.Demo.save, so states move between the two
    np.savez(path, G=brain.G, usage=brain.usage, feedback_cut=False)


def load_brain(brain, path):
    d = np.load(path)
    brain.G[:] = d["G"]
    brain.usage[:] = d["usage"]
    log(f"loaded brain from {path}")


def teach(brain, eyes, frames, sugar=1.0, rng=None):
    """Sugar on whatever is seen in each frame, one episode per frame (roam_sim.train_reward on real frames).
    Returns how many frames had something in view."""
    n = 0
    for img in frames:
        parts = eyes(img)[2]
        if parts:
            brain.see([p["x"] for p in parts], sugar=sugar, rng=rng)
            n += 1
        brain.end_episode()
    return n


# =============================================================================== self-test (no hardware)
APPLE = ("apple", (0.9, 0.1, 0.9), 0.08)
CUP = ("cup", (0.9, 0.9, 0.1), 0.10)
BOX = ("box", (0.1, 0.9, 0.1), 0.10)


def _place(obj, d, b, base=(0.0, 0.0)):
    n, rgb, r = obj
    return (n, rgb, base[0] + d * np.cos(np.pi / 2 + b), base[1] + d * np.sin(np.pi / 2 + b), r)


def _teach_synthetic(brain, eyes, rng, n=20):
    """Apple photos at random distance/bearing WITH sugar, box photos without (like roam_sim.train_reward)."""
    frames_s, frames_0 = [], []
    for i in range(n + n // 2):
        obj = APPLE if i < n else BOX
        ar = Arena(seed=100 + i, noise=0.03, jitter=0.1)
        d, b = rng.uniform(0.4, 1.8), rng.uniform(-0.5, 0.5)
        n_, rgb, x, y, r = _place(obj, d, b)
        ar.objects = [Obj(n_, rgb, x, y, r)]
        ar.pose(0.0, 0.0, np.pi / 2)
        (frames_s if obj is APPLE else frames_0).append(ar.render(WORK[0], WORK[1]))
    order = [(f, 1.0) for f in frames_s] + [(f, 0.0) for f in frames_0]
    rng.shuffle(order)
    for f, s in order:
        teach(brain, eyes, [f], sugar=s, rng=rng)


def _scenario(name, wiring, objects, pose, ticks, tick, seed=0, teach_n=20, gate_kw=None, check=None,
              learn=True, show=False, touch=0.2, stop_frac=0.55):
    rng = np.random.default_rng(seed)
    eyes = ColorEyes()
    brain = make_brain(wiring, N_BINS, seed)
    if teach_n:
        _teach_synthetic(brain, eyes, rng, teach_n)
    drv = LogDriver("mock", quiet=True)
    holder = {"gate": None}
    world = SynthWorld(objects, pose, lambda: holder["gate"], seed=seed,
                       fwd_speed=0.15 * 0.25 / tick, turn_rate=np.deg2rad(35) * 0.25 / tick, touch=touch)
    gate = CommandGate(drv, **(gate_kw or {}))
    holder["gate"] = gate
    body = RealBody(world, gate, tick=tick, eyes=eyes)
    world.body = body
    ui = UI(brain, eyes, gate, show=show, verbose=False)
    ui.body = body
    st = LoopStats()
    try:
        brain_loop(body, brain, eyes, ticks, on_event=ui.on_tick, sugar=1.0, params=loop_params(stop_frac=stop_frac),
                   rng=rng, stats=st, learn=learn, stop_when=lambda: (check is not None and check(world, body)) or body.quit)
    finally:
        gate.close()
        ui.close()
    vals = {o[0]: float(brain.value(eyes(_single_view(o))[2][0]["x"])) if eyes(_single_view(o))[2] else 0.0
            for o in (APPLE, CUP, BOX)}
    return {"name": name, "world": world, "body": body, "gate": gate, "drv": drv, "ui": ui, "stats": st,
            "vals": vals, "cmds": ui.cmd_hist}


def _single_view(obj, d=0.6):
    ar = Arena(seed=1, noise=0.02, jitter=0.0)
    n, rgb, x, y, r = _place(obj, d, 0.0)
    ar.objects = [Obj(n, rgb, x, y, r)]
    ar.pose(0.0, 0.0, np.pi / 2)
    return ar.render(WORK[0], WORK[1])


def selftest(wiring, show=False, tick=0.12):
    """Closed-loop checks with the sim camera + log-only robot, in real time. No hardware involved."""
    results = []

    def ok(cond, label):
        results.append((bool(cond), label))
        print(f"  [{'PASS' if cond else 'FAIL'}] {label}")

    print(f"wiring: {wiring.source}; tick {tick} s (real time)")
    # 1+2: valued apple left / right, unvalued cup on the other side -> first turn toward the apple, reach it
    for side, word in ((+1, "left"), (-1, "right")):
        objs = [_place(APPLE, 1.0, side * 0.55), _place(CUP, 1.0, -side * 0.55)]
        r = _scenario(f"apple {word}", wiring, objs, (0.0, 0.0, np.pi / 2), 140, tick, seed=1 + (side > 0),
                      check=lambda w, b: len(b.sugar_log) > 0, show=show)
        turns = [c for c in r["cmds"] if c in ("left", "right")]
        print(f"  {r['name']}: values {', '.join(f'{k} {v:+.3f}' for k, v in r['vals'].items())}; "
              f"first turns {turns[:6]}; ticks {r['stats'].ticks}; robot got {r['gate'].n_sent} commands; "
              f"apple dist {r['world'].dist('apple'):.2f} m, cup {r['world'].dist('cup'):.2f} m")
        ok(r["vals"]["apple"] > 3 * max(r["vals"]["cup"], 1e-3), f"{word}: taught apple valued above never-rewarded cup")
        ok(turns and turns[0] == word, f"{word}: first turn is toward the apple ({word})")
        ok(len(r["body"].sugar_log) > 0, f"{word}: reached and touched the apple (closed loop, real-time gaits)")
        sent = [h for _, h in r["drv"].history if "->" in h]
        ok(all(a != b for a, b in zip(sent, sent[1:])), f"{word}: no command re-sent while unchanged (dedup)")
    # 2b: apple OUT of view (behind-left), cup in view ahead: search turns, ignore the cup, find + reach the apple
    objs = [_place(APPLE, 1.2, 1.4), _place(CUP, 0.9, 0.0)]
    r = _scenario("apple out of view", wiring, objs, (0.0, 0.0, np.pi / 2), 300, tick, seed=7,
                  check=lambda w, b: len(b.sugar_log) > 0, show=show)
    print(f"  {r['name']}: ticks {r['stats'].ticks}; commands sent {r['gate'].n_sent}; "
          f"apple dist {r['world'].dist('apple'):.2f} m, cup {r['world'].dist('cup'):.2f} m; "
          f"cmd counts { {c: r['cmds'].count(c) for c in CMDS} }")
    ok(len(r["body"].sugar_log) > 0 and r["world"].dist("cup") > 0.4,
       "out of view: searched, passed over the cup, reached the apple")
    # 3: arrival -> the brain says stop and the robot gets the stop skill
    objs = [_place(APPLE, 0.45, 0.0)]
    r = _scenario("arrive", wiring, objs, (0.0, 0.0, np.pi / 2), 60, tick, seed=5, touch=-1.0, show=show,
                  check=lambda w, b: b.last_cmd == "stop" and b.gate.current == "stop")
    sent = [h for _, h in r["drv"].history]
    ok("stop" in r["cmds"], "arrive: brain_loop issued stop at the apple")
    ok(any("kup" in h for h in sent[1:]), "arrive: the robot was sent the stop skill (kup)")
    # 4: dwell / rate limit with a brain that flickers every tick
    drv = LogDriver("mock", quiet=True)
    g = CommandGate(drv, min_gap=0.15, dwell=0.5, watchdog=1.0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0:
        g.request("left" if int((time.monotonic() - t0) / 0.1) % 2 else "right")
        time.sleep(0.02)
    n_flicker = g.n_sent
    g.request("forward")
    time.sleep(0.05)
    g.request("stop")          # stop skips the dwell
    time.sleep(0.25)
    stop_fast = g.current == "stop"
    g.request("forward")
    time.sleep(1.6)            # no requests: watchdog
    wd = g.current == "stop"
    g.request("left")
    time.sleep(0.2)
    g.estop()
    g.request("forward")
    time.sleep(0.3)
    es = g.current == "stop" and any("REST" in h for _, h in drv.history)
    g.close()
    ok(n_flicker <= 5, f"dwell: 20 left/right flips in 2 s became {n_flicker} commands (<= 5)")
    ok(stop_fast, "stop skips the dwell (sent within 0.25 s)")
    ok(wd, "watchdog: no command for > 1 s -> stop")
    ok(es, "emergency stop: rest sent, brain commands ignored afterwards")
    ok(any("close: rest" in h for _, h in drv.history), "close() rests the robot")
    # 5: the kit's firmware simulator behind the real Bittle class (exact serial protocol path)
    try:
        kd = KitDriver(mock=True)
        g = CommandGate(kd, min_gap=0.15, dwell=0.3)
        seen = []
        for cmd in ("forward", "left", "right", "stop"):
            g.request(cmd)
            t0 = time.monotonic()
            while g.current != cmd and time.monotonic() - t0 < 3:
                g.request(cmd)
                time.sleep(0.02)
            seen.append((cmd, kd.bot.transport.robot.skill))
        g.close()
        rest = kd.bot.transport.robot.skill
        print(f"  kit MockBittle skills after each command: {seen}; after close: {rest}")
        ok([s for _, s in seen] == ["wkF", "vtL", "vtR", "up"] and rest == "rest",
           "kitmock: forward/left/right/stop -> wkF/vtL/vtR/up on the firmware simulator; close -> rest")
    except SystemExit as e:
        ok(False, f"kitmock: {e}")
    n_ok = sum(c for c, _ in results)
    print(f"{n_ok}/{len(results)} checks passed")
    return n_ok == len(results)


def make_synthetic_video(path, seconds=12, fps=10):
    """A test video: an apple (magenta) and a cup (yellow) drift across a grey floor as if the dog turned."""
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    ar = Arena(seed=3, noise=0.03, jitter=0.05)
    for k in range(int(seconds * fps)):
        t = k / (seconds * fps)
        ar.objects = [Obj("apple", APPLE[1], *_place(APPLE, 1.2 - 0.8 * t, 0.0)[2:4], APPLE[2]),
                      Obj("cup", CUP[1], *_place(CUP, 1.0, -0.5)[2:4], CUP[2])]
        ar.pose(0.0, 0.0, np.pi / 2 + 0.8 * np.sin(2 * np.pi * t))   # sweeps left and right
        img = ar.render(320, 240)
        vw.write((np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8))
    vw.release()
    return path


# =============================================================================== hardware one-offs
def motor_test(a):
    """One line per step, ~1 s each: stand, walk forward, turn left, turn right, stop, rest. Lift the dog
    (legs in the air) the first time."""
    drv = KitDriver(mock=a.robot == "kitmock", port=a.port, ble=a.ble, balance=not a.no_balance)
    skills = dict(DEFAULT_SKILLS, **parse_skills(a.skills))
    try:
        drv.start()
        for cmd in ("forward", "stop", "left", "stop", "right", "stop"):
            log(f"motor test: {cmd} -> k{skills[cmd]}")
            drv.skill(cmd, skills[cmd])
            time.sleep(1.0)
    finally:
        drv.close()
        log("motor test done (resting)")


def camera_test(a, eyes):
    src = open_source(a, None)
    t0, n = time.monotonic(), 0
    try:
        while True:
            f = src.read()
            if f is None:
                continue
            n += 1
            feats, fills, parts = eyes(cv2.resize(f, WORK, interpolation=cv2.INTER_AREA))
            L = eyes.last
            cam = cv2.resize(L["small"], (640, 480), interpolation=cv2.INTER_NEAREST)
            mk = cv2.resize(L["mask"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST).astype(bool)
            cam[mk] = (0.6 * cam[mk] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
            fps = n / max(time.monotonic() - t0, 1e-6)
            _txt(cam, f"{fps:.1f} fps  lag {src.age() * 1000:.0f} ms  parts: " +
                 ", ".join(LD.HUE_NAMES[p['bin']] for p in parts[:6]), (8, 22), 0.55)
            for i in (1, 2):
                cv2.line(cam, (i * 640 // 3, 0), (i * 640 // 3, 480), (255, 255, 255), 1)
            if a.headless:
                if n % 10 == 0:
                    log(f"{fps:.1f} fps, lag {src.age() * 1000:.0f} ms, fills {np.round(fills, 2)}, "
                        f"parts {[LD.HUE_NAMES[p['bin']] for p in parts]}")
                if a.ticks and n >= a.ticks:
                    break
                continue
            cv2.imshow("camera test (q quits, b background)", cam)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("b"):
                eyes.grab_background()
    finally:
        src.close()
        cv2.destroyAllWindows()


# =============================================================================== main
def parse_skills(s):
    if not s:
        return {}
    out = dict(kv.split("=", 1) for kv in s.split(","))
    bad = set(out) - set(CMDS)
    if bad:
        raise SystemExit(f"--skills: unknown commands {bad}")
    return out


def open_source(a, gate_holder):
    if a.synthetic:
        objs = [_place(APPLE, 1.1, 0.5), _place(CUP, 1.0, -0.5), _place(BOX, 1.6, 1.4)]
        return SynthWorld(objs, (0.0, 0.0, np.pi / 2), gate_holder or (lambda: None), seed=a.seed)
    if a.video:
        return VideoFile(a.video, a.video_step)
    if a.url:
        return LatestFrame(a.url, a.url)
    return LatestFrame(a.camera, f"index {a.camera}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    r = ap.add_argument_group("robot")
    r.add_argument("--robot", choices=("mock", "kitmock", "bittle"), default="mock")
    r.add_argument("--port", help="USB serial device (default: auto-detect, see --list-ports)")
    r.add_argument("--ble", nargs="?", const=True, default=None, help="Bluetooth instead of USB (optional name)")
    r.add_argument("--dry-run", action="store_true", help="print commands, never talk to the robot")
    r.add_argument("--skills", default="", help="override skill names, e.g. forward=wkF,left=vtL,right=vtR,stop=up")
    r.add_argument("--no-balance", action="store_true", help="stand with the gyro balance reflex OFF (gb)")
    r.add_argument("--tick", type=float, default=0.25, help="seconds per loop tick = per command (calibrate!)")
    r.add_argument("--dwell", type=float, default=0.5, help="min seconds a gait runs before another gait")
    r.add_argument("--min-gap", type=float, default=0.15, help="min seconds between two robot commands")
    r.add_argument("--watchdog", type=float, default=1.5, help="stop if the loop sends nothing this long")
    c = ap.add_argument_group("camera (first given wins: synthetic, video, url, camera)")
    c.add_argument("--camera", type=int, default=0)
    c.add_argument("--url", help="http/mjpeg stream, e.g. phone IP-camera app or ESP32 camera")
    c.add_argument("--video", help="video file (testing)")
    c.add_argument("--video-step", type=int, default=1, help="advance this many video frames per tick")
    c.add_argument("--synthetic", action="store_true", help="closed-loop sim camera (testing, no hardware)")
    c.add_argument("--mirror", action="store_true")
    v = ap.add_argument_group("eyes / brain")
    v.add_argument("--eyes", choices=("color", "pretrained"), default="color")
    v.add_argument("--desc", choices=("cnn", "hybrid", "color"), default="cnn",
                   help="--eyes pretrained: mask descriptor (see live_demo --desc)")
    v.add_argument("--no-split", action="store_true", help="--desc hybrid/color: do not split blobs by colour")
    v.add_argument("--sat-min", type=float, default=0.50)
    v.add_argument("--val-min", type=float, default=0.25)
    v.add_argument("--min-px", type=int, default=60, help="min blob pixels at 160x120")
    v.add_argument("--max-blob-frac", type=float, default=0.85, help="blobs bigger than this = background")
    v.add_argument("--stop-frac", type=float, default=0.55,
                   help="arrived when the best third is this full (sim 0.8; real camera is taller than the sim strip)")
    v.add_argument("--real", action="store_true", help="FlyWire wiring (self_reward.real_wiring)")
    v.add_argument("--feedback-cut", action="store_true", help="control: no_feedback wiring")
    v.add_argument("--load", help="brain state .npz (live_demo / real_body format)")
    v.add_argument("--state", default="brain_state.npz", help="where w saves")
    v.add_argument("--teach-secs", type=float, default=0.0,
                   help="before moving: this long, sugar on everything in view (hold the food in front)")
    v.add_argument("--eat-hue", choices=LD.HUE_NAMES, help="also 'ate' when a part of this hue fills the centre")
    v.add_argument("--eat-frac", type=float, default=0.35)
    v.add_argument("--no-learn", action="store_true", help="steer only (test)")
    v.add_argument("--seed", type=int, default=0)
    o = ap.add_argument_group("run")
    o.add_argument("--show", action="store_true", help="OpenCV window with overlay and keys")
    o.add_argument("--record", help="write the overlay to this .mp4")
    o.add_argument("--ticks", type=int, default=0, help="stop after this many ticks (0 = until q / Ctrl-C)")
    o.add_argument("--verbose", action="store_true", help="print every tick")
    o.add_argument("--headless", action="store_true", help="(camera-test) print instead of a window")
    t = ap.add_argument_group("tests / tools")
    t.add_argument("--selftest", action="store_true")
    t.add_argument("--make-video", metavar="PATH", help="write a synthetic test video and exit")
    t.add_argument("--list-ports", action="store_true")
    t.add_argument("--motor-test", action="store_true")
    t.add_argument("--camera-test", action="store_true")
    a = ap.parse_args()

    if a.list_ports:
        sys.path.insert(0, str(KIT_SRC))
        from flybrain_edge.bittle import find_serial_ports
        ports = find_serial_ports()
        print("Bittle serial candidates (best first):", *(ports or ["(none: plug in USB-C, battery ON)"]), sep="\n  ")
        return
    if a.make_video:
        print("wrote", make_synthetic_video(a.make_video))
        return
    wiring = make_wiring(a.real)
    if a.selftest:
        sys.exit(0 if selftest(wiring, show=a.show) else 1)
    if a.motor_test:
        if a.robot == "mock":
            a.robot = "bittle"
        return motor_test(a)

    eyes = ColorEyes(LD.FeatureParams(a.sat_min, a.val_min, a.min_px, True, 40, 6, a.max_blob_frac)) \
        if a.eyes == "color" else PretrainedEyes(desc=a.desc, split=not a.no_split)
    if a.camera_test:
        return camera_test(a, eyes)

    # ---- the robot
    if a.dry_run:
        drv = LogDriver("dry-run")
    elif a.robot == "mock":
        drv = LogDriver("mock")
    else:
        drv = KitDriver(mock=a.robot == "kitmock", port=a.port, ble=a.ble, balance=not a.no_balance)
    holder = {"gate": None}
    src = open_source(a, lambda: holder["gate"])
    gate = None
    ui = None
    finished = {"done": False}

    def shutdown(*_):
        if finished["done"]:
            return
        finished["done"] = True
        if gate is not None:
            gate.close()            # Bittle.close(): flush + REST
        try:
            src.close()
        except Exception:  # noqa: BLE001
            pass
        if ui is not None:
            ui.close()

    atexit.register(shutdown)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        gate = CommandGate(drv, skills=parse_skills(a.skills), min_gap=a.min_gap, dwell=a.dwell,
                           watchdog=max(a.watchdog, 3 * a.tick))
        holder["gate"] = gate
        rng = np.random.default_rng(a.seed)
        # brain size: pretrained eyes may not know their dimension until the first frame
        nf = eyes.n_features
        if nf is None:
            eyes(cv2.resize(src.read(), WORK, interpolation=cv2.INTER_AREA))
            nf = eyes.n_features or N_BINS
        brain = make_brain(wiring, nf, a.seed, a.feedback_cut)
        if a.load:
            load_brain(brain, a.load)
        eat_bin = LD.HUE_NAMES.index(a.eat_hue) if a.eat_hue else None
        body = RealBody(src, gate, tick=a.tick, eyes=eyes, eat_bin=eat_bin, eat_frac=a.eat_frac, mirror=a.mirror)
        if isinstance(src, SynthWorld):
            src.body = body
        if isinstance(eyes, PretrainedEyes):
            eyes.body = body
        ui = UI(brain, eyes, gate, show=a.show, record=a.record, state=a.state, rng=rng, verbose=a.verbose or not a.show)
        ui.body = body
        body.ui = ui
        if a.teach_secs > 0:
            log(f"TEACHING for {a.teach_secs:.0f} s: hold the food in front of the camera (dog stands still)")
            t0 = time.monotonic()
            while time.monotonic() - t0 < a.teach_secs:
                gate.request("stop")
                img = body.frame()
                teach(brain, eyes, [img], sugar=1.0, rng=rng)
                ui.on_tick({"kind": "tick", "img": img, "cmd": "stop", "vals": [-1, -1, -1], "ate": True,
                            "sugar": 1.0, "step": None, "learned": True, "dop": [0.0, 0.0], "parts": eyes.last["parts"]})
            log(f"taught; peak value {brain.v_peak:.3f}")
        params = loop_params(stop_frac=a.stop_frac)
        log(f"brain_loop: wiring {wiring.source}, eyes {a.eyes}, robot {drv.name}, tick {a.tick}s, "
            f"dwell {a.dwell}s; params {params}")
        st = brain_loop(body, brain, eyes, a.ticks or 10**9, on_event=ui.on_tick, sugar=1.0, params=params,
                        rng=rng, learn=not a.no_learn, stop_when=lambda: body.quit)
        log(f"done: {st}")
    except KeyboardInterrupt:
        log("Ctrl-C: stopping the dog")
    finally:
        shutdown()


if __name__ == "__main__":
    main()


# =============================================================================== HARDWARE CHECKLIST
# Nothing below has been run on a real Bittle or a real robot camera. Do these IN ORDER, dog on a stand
# (legs free) for steps 2-3, then on the floor.
#  0. deps:   python3 -m pip install pyserial   (bleak too for --ble; on macOS BLE also needs the kit's
#             helper app: PYTHONPATH=kit/packages/flybrain-edge/src python3 -m flybrain_edge.bittle.probe ble-run -- <cmd>)
#  1. port:   python3 real_body.py --list-ports     (or ls /dev/cu.usb*). Battery ON, USB-C data cable.
#             Opening the port RESETS the ESP32 (~3 s boot, robot.py connect waits for "Ready!").
#  2. motors: python3 real_body.py --motor-test --port /dev/cu.usbmodemXXXX
#             expect: stand, walk ~1 s, stand, turn left ~1 s, stand, turn right, stand, rest.
#             If a step does nothing / "no echo for k...": that skill name is missing on this firmware;
#             try --skills stop=balance or left=wkL,right=wkR (NOTES.md:84-90 lists the table).
#  3. camera: python3 real_body.py --camera-test --url http://PHONE:8080/video   (or --camera N)
#             check fps >= 8 and lag < 300 ms; the food shows as a green mask + its hue name; press b with
#             the floor empty if the floor/walls light up. Mount the camera low, facing forward, level.
#  4. loop, robot NOT moving: python3 real_body.py --robot bittle --port ... --url ... --dry-run --show
#             hold the food left/centre/right: the "brain says" command must follow it (after teaching:
#             press p, hold food in front, tap s 5-10x, press p).
#  5. full:   same without --dry-run, on the floor, hand near Esc. Calibrate --tick so one tick of vtL is
#             ~10 deg (sim scale): time a full vtL circle T, then tick ~= T/36.
# Likely failure points: skill names (wkF/vtL/vtR/up exist in InstinctBittleESP_arm.h per NOTES.md, not
# verified); the stop posture blocks the command thread ~0.5-1 s (fine, worker thread) but an e-stop issued
# during it waits for that echo; BLE adds ~0.5 s guards (robot.py:63-66) -> use USB if possible; camera
# latency (phone MJPEG 150-500 ms) makes it overshoot turns -> raise --dwell, lower turn speed or tick;
# the gait shakes a head-mounted camera (blur -> saturation drops -> mask flickers) -> mount on the body,
# lower --sat-min, or raise --dwell; a close-up target may exceed --max-blob-frac and vanish.
