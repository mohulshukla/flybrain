"""Live (real camera) version of the self-rewarding fly-brain demo.

Same loop as sim_arena.run_protocol, but on real frames: webcam / MJPEG URL / video / image dir.

    kit/.venv/bin/python live_demo.py                       # laptop webcam 0, synthetic wiring, mock robot
    kit/.venv/bin/python live_demo.py --camera 1 --real     # other camera, real FlyWire wiring (falls back)
    kit/.venv/bin/python live_demo.py --url http://<robot>:81/stream --robot bittle --port /dev/cu.usbserial-XXXX
    kit/.venv/bin/python live_demo.py --headless --images DIR --script "show:apple,s,enter,..."

AUTO mode is the DEFAULT: every --every frames (default 8, ~3-4 learning glances/s at 30 fps) the frame's
things (up to --k-blobs separate saturated blobs, or the left/centre/right thirds with --views thirds) go to
brain.see(), so things seen TOGETHER teach each other. No trial keys. New objects are auto-remembered once
stable for ~1 s (max 8). --manual restores one-key-per-look. Headless AUTO script (image steps):
    --script "apple.png:15:s,apple_bowl.png:40,bowl_card.png:40,card_cup.png:5:test,probe:cup,vals"
  step = IMAGE:FRAMES[:s][:test]   s = sugar on all those frames, test = steer only (no learning)
  other tokens: probe:IMAGE (blob values, no learning), vals, f, r, x, bg:IMAGE, png:PATH, plus the old manual ones.

Keys (window must be focused):
  a      toggle AUTO / manual
  AUTO:  s  SUGAR burst (~0.5 s of sugared frames; hold to keep it going)
  manual: space  look (no sugar)   s  look + SUGAR (the only human reward)   enter  end of trial
  x      forget all remembered objects
  1-9    remember the blob nearest the centre (centre third in thirds/manual) under that slot (value bar)
  t      toggle test mode: L/C/R values + steering command, sent to the robot
  f      toggle feedback cut: RESETS to a fresh brain wired with control(w, "no_feedback") (and back)
  r      reset brain      w / l  save / load brain (G, usage) to --state file      q  quit
  b      grab the current frame as "empty scene" background reference (subtracted from the mask; B clears)
  n      next image (--images source only)
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring  # noqa: E402
from sim_arena import N_BINS  # noqa: E402  (hue bins = brain input size)

try:
    import cv2
except ImportError:  # pragma: no cover
    raise SystemExit("needs OpenCV: kit/.venv/bin/pip install opencv-python")

SIZE = (160, 120)  # (w, h) frames are downscaled to this before feature extraction
HUE_NAMES = ["red", "orange", "yellow", "lime", "green", "spring", "cyan", "azure",
             "blue", "violet", "magenta", "rose"]  # bin i is centred on hue i/12 of the wheel


# ======================================================================== features
class FeatureParams:
    def __init__(self, sat_min=0.50, val_min=0.25, min_px=80, largest_blob=True, bg_tol=40,
                 k_blobs=4, max_frac=0.5):
        self.sat_min, self.val_min, self.min_px = sat_min, val_min, min_px
        self.largest_blob, self.bg_tol = largest_blob, bg_tol
        self.k_blobs = k_blobs      # max separate blobs per frame
        self.max_frac = max_frac    # a blob bigger than this share of the frame is background, ignored
        self.bg_ref = None  # optional (H, W, 3) uint8 empty-scene frame at SIZE


def _largest_blob(m):
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 2:
        return m
    return lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def hue_hist(hue01, n_bins=N_BINS):
    """Same convention as sim_arena.features: bins centred on pure hues, sums to 1 (or zeros)."""
    out = np.zeros(n_bins)
    if hue01.size:
        np.add.at(out, np.round(hue01 * n_bins).astype(int) % n_bins, 1.0)
        out /= out.sum()
    return out


def extract(frame_bgr, p: FeatureParams, n_bins=N_BINS):
    """frame -> dict(img small BGR, mask (H,W) bool after blob filtering, feats [L,C,R], fill [L,C,R]).

    Object pixels = high saturation AND not too dark (thresholds p.sat_min / p.val_min), minus an optional
    empty-scene reference, 3x3-opened to drop speckle, then only the LARGEST connected blob per view third
    survives so scattered background clutter never reaches the histogram. A third with fewer than
    p.min_px object pixels yields a zero feature vector."""
    img = cv2.resize(frame_bgr, SIZE, interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV_FULL)  # hue 0..255 -> full wheel
    m = (hsv[..., 1] >= p.sat_min * 255) & (hsv[..., 2] >= p.val_min * 255)
    if p.bg_ref is not None:
        m &= np.abs(img.astype(int) - p.bg_ref.astype(int)).max(-1) > p.bg_tol
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    w = SIZE[0]
    feats, fills, out = [], [], np.zeros_like(m)
    for i in range(3):
        sl = slice(i * w // 3, (i + 1) * w // 3)
        t = m[:, sl]
        if p.largest_blob and t.any():
            t = _largest_blob(t)
        if t.sum() < p.min_px:
            t = np.zeros_like(t)
        out[:, sl] = t
        feats.append(hue_hist(hsv[:, sl][t][:, 0] / 256.0, n_bins))
        fills.append(float(t.mean()))
    # per-blob path: separate saturated blobs over the WHOLE frame (things anywhere, even in the same third)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    tot = m.size
    cand = [i for i in range(1, n) if p.min_px <= stats[i, cv2.CC_STAT_AREA] <= p.max_frac * tot]
    cand.sort(key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    blobs, bmask = [], np.zeros_like(m)
    for i in cand[:p.k_blobs]:
        bm = lab == i
        bmask |= bm
        x0, y0, bw, bh = (int(stats[i, c]) for c in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP,
                                                        cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        blobs.append({"box": (x0, y0, bw, bh), "area": int(stats[i, cv2.CC_STAT_AREA]),
                      "cx": float(cents[i][0]), "feat": hue_hist(hsv[bm][:, 0] / 256.0, n_bins)})
    return {"img": img, "mask": out, "feats": feats, "fill": fills, "blobs": blobs, "bmask": bmask}


def hue_name(x):
    return HUE_NAMES[int(np.argmax(x))] if np.sum(x) > 0 else "?"


# ======================================================================== steering
def steer_feats(brain, feats, fills, floor=0.02, stop_frac=0.8, margin=1.15, rel_floor=0.06):
    """MIRROR of sim_arena.steer (which takes an image and calls sim features, so it can't be reused with
    the HSV/blob extractor). Identical logic: ignore values < floor, compare sides relatively, stop when
    the best third is filled by its dominant colour (fill * max hue-bin share > stop_frac).
    Returns (cmd, [vL, vC, vR])."""
    floor = max(floor, rel_floor * getattr(brain, "v_peak", 0.0))  # relative to the best thing it has known
    seen = [f.sum() > 0 for f in feats]
    vals = [float(brain.value(f)) if s else float("-inf") for f, s in zip(feats, seen)]
    if not any(seen):
        return "left", vals
    best = int(np.argmax(vals))
    if vals[best] < floor:
        return "left", vals
    if fills[best] * feats[best].max() > stop_frac:
        return "stop", vals
    if vals[1] * margin >= vals[best]:
        return "forward", vals
    return ("left" if best == 0 else "right"), vals


# ======================================================================== robot
class Robot:
    """Tiny robot interface. send(cmd) with cmd in forward / left / right / stop. close() optional."""
    def send(self, cmd): raise NotImplementedError
    def close(self): pass


class MockRobot(Robot):
    def __init__(self, quiet=False): self.last, self.quiet = None, quiet
    def send(self, cmd):
        if cmd != self.last and not self.quiet:
            print(f"[robot:mock] {cmd}")
        self.last = cmd


class BittleRobot(Robot):
    """UNTESTED ON HARDWARE. Uses the kit's flybrain_edge.bittle.Bittle: open_transport(port=/ble=),
    connect(), stand(), skill("wkF") (walk forward, documented in kit/docs/hardware.md + adding-a-demo.md),
    skill(protocol.SKILL_TURN_LEFT/RIGHT = "vtL"/"vtR"), skill(protocol.SKILL_BALANCE) to halt, close() rests.
    Gaits keep running until the next skill, so we only send when the command changes."""
    def __init__(self, port=None, ble=None):
        sys.path.insert(0, str(HERE / "kit/packages/flybrain-edge/src"))
        from flybrain_edge.bittle import Bittle, open_transport, protocol as P
        self.P, self.last = P, None
        self.bot = Bittle(open_transport(port=port, ble=ble))
        self.bot.connect()
        self.bot.stand()

    def send(self, cmd):
        if cmd == self.last:
            return
        self.last = cmd
        name = {"forward": "wkF", "left": self.P.SKILL_TURN_LEFT, "right": self.P.SKILL_TURN_RIGHT,
                "stop": self.P.SKILL_BALANCE}[cmd]
        self.bot.skill(name, wait=False)

    def close(self):
        self.bot.close()  # rests the dog


# ======================================================================== frame sources
class Source:
    def read(self): raise NotImplementedError
    def close(self): pass
    def next(self): pass


class CamSource(Source):
    def __init__(self, target, label):
        self.cap = cv2.VideoCapture(target)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {label}")
    def read(self):
        ok, f = self.cap.read()
        return f if ok else None
    def close(self): self.cap.release()


class VideoSource(CamSource):
    def read(self):
        f = super().read()
        if f is None:  # loop the file
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            f = super().read()
        return f


class ImageSource(Source):
    def __init__(self, d, jitter=0, seed=0):
        self.jitter, self.rng = jitter, np.random.default_rng(seed)
        self.files = sorted(p for p in Path(d).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))
        if not self.files:
            raise SystemExit(f"no images in {d}")
        self.names = {p.stem: p for p in self.files}
        self.i = 0
        self.cur = cv2.imread(str(self.files[0]))
    def show(self, name):
        self.cur = cv2.imread(str(self.names[name]))
    def read(self):
        # tiny sensor-like noise so frame averaging is not a no-op
        cur = self.cur
        if self.jitter:  # small random shift between frames (replicated border)
            dx, dy = self.rng.integers(-self.jitter, self.jitter + 1, 2)
            cur = cv2.warpAffine(cur, np.float32([[1, 0, dx], [0, 1, dy]]), (cur.shape[1], cur.shape[0]),
                                 borderMode=cv2.BORDER_REPLICATE)
        n = self.rng.normal(0, 2, cur.shape)
        return np.clip(cur + n, 0, 255).astype(np.uint8)
    def next(self):
        self.i = (self.i + 1) % len(self.files)
        self.cur = cv2.imread(str(self.files[self.i]))


def make_source(a):
    if a.images:
        return ImageSource(a.images, a.jitter, a.seed)
    if a.video:
        return VideoSource(a.video, a.video)
    if a.url:
        return CamSource(a.url, a.url)
    return CamSource(a.camera, f"camera {a.camera}")


# ======================================================================== the demo state
def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def hue_bgr(x):
    h = int(np.argmax(x)) * 256 // N_BINS % 256
    return tuple(int(z) for z in cv2.cvtColor(np.uint8([[[h, 255, 255]]]), cv2.COLOR_HSV2BGR_FULL)[0, 0])


class Demo:
    def __init__(self, wiring: MBWiring, params: FeatureParams, robot: Robot, seed=0, n_look=5,
                 auto=True, every=8, views="blobs", match_thr=0.8, max_slots=8, sugar_secs=0.5):
        self.wiring, self.params, self.robot, self.seed, self.n_look = wiring, params, robot, seed, n_look
        self.auto, self.every, self.views = auto, max(1, every), views
        self.match_thr, self.max_slots, self.sugar_secs = match_thr, max_slots, sugar_secs
        self.slots = {}  # id -> feature vector (kept across brain resets so you can redo a step)
        self.slot_val = {}
        self.cands = []  # unmatched blobs being watched for auto-remember
        self.hist = {}   # slot id -> deque of (t, value) for the rolling graph
        self.last_hist_t = -1.0
        self.feedback_cut = False
        self.test_mode = False
        self.msg, self.msg_t = "", 0.0
        self.t, self.sugar_until, self.frame_i = 0.0, -1.0, 0
        self.rng = np.random.default_rng(seed)
        self.annot = []  # per-blob (blob, slot id or None, value) of the last processed frame
        self.new_brain()

    def say(self, s):
        self.msg, self.msg_t = s, time.time()
        print(f"[demo] {s}")

    def new_brain(self):
        w = control(self.wiring, "no_feedback") if self.feedback_cut else self.wiring
        self.brain = SelfRewardBrain(w, N_BINS, seed=self.seed)
        self.rewards, self.looks, self.trials, self.learned = 0, 0, 0, 0
        self.trace = deque(maxlen=60)  # (from_us, from_itself) per step
        self.last_step = None
        for d in self.hist.values():
            d.clear()
        self.refresh_slots()

    def refresh_slots(self):
        self.slot_val = {k: float(self.brain.value(v)) for k, v in self.slots.items()}

    def toggle_feedback(self):
        self.feedback_cut = not self.feedback_cut
        self.new_brain()
        self.say("FEEDBACK CUT: fresh brain, no_feedback wiring (redo the protocol)" if self.feedback_cut
                 else "feedback RESTORED: fresh brain, normal wiring")

    def reset(self):
        self.new_brain()
        self.say("brain reset")

    def likes(self):
        """remembered objects whose value is above 25% of the highest value it has ever predicted"""
        pk = self.brain.v_peak
        return [k for k, v in sorted(self.slot_val.items()) if pk > 0.02 and v > 0.25 * pk]

    def slot_name(self, k):
        return f"#{k} {hue_name(self.slots[k])}"

    def match(self, feat):
        best, bs = None, self.match_thr
        for k, f in self.slots.items():
            c = cos(feat, f)
            if c > bs:
                best, bs = k, c
        return best

    # ---- AUTO: one camera frame (called once per frame by the window loop and the headless script)
    def process(self, ex, dt, sugar_on=False, learn=True):
        self.t += dt
        self.frame_i += 1
        self.refresh_slots()
        feats3 = ex["feats"]
        blobs = ex["blobs"]
        self.annot = []
        for b in blobs:
            self.annot.append((b, self.match(b["feat"]), float(self.brain.value(b["feat"]))))
        if self.auto:
            self._auto_remember(blobs)
            if learn and not self.test_mode and self.frame_i % self.every == 0:
                views = [b["feat"] for b in blobs] if self.views == "blobs" else list(feats3)
                sugar = 1.0 if (sugar_on or self.t < self.sugar_until) else 0.0
                outs = self.brain.see(views, sugar=sugar, rng=self.rng)
                if outs:
                    self.learned += 1
                    self.rewards += int(sugar > 0)
                    self.trace.append((float(np.mean([o["dopamine_innate"] for o in outs])),
                                       float(np.mean([o["dopamine_self"] for o in outs]))))
                    self.last_step = outs[-1]
        if self.t - self.last_hist_t >= 0.25:  # sample the rolling value graph at 4 Hz
            self.last_hist_t = self.t
            for k, v in self.slot_val.items():
                self.hist.setdefault(k, deque(maxlen=400)).append((self.t, v))

    def _auto_remember(self, blobs):
        """A blob matching no remembered object that stays put ~1 s becomes a new remembered object."""
        unmatched = [b for b in blobs if self.match(b["feat"]) is None]
        keep = []
        for b in unmatched:
            c = next((c for c in self.cands if cos(c["feat"], b["feat"]) > self.match_thr
                      and not any(c is k for k in keep)), None)
            if c is None:
                c = {"feat": b["feat"].copy(), "t0": self.t, "last": self.t}
            else:
                c["feat"] = 0.8 * c["feat"] + 0.2 * b["feat"]
                c["last"] = self.t
            keep.append(c)
        # tolerate flicker: keep unseen candidates for 0.6 s
        self.cands = keep + [c for c in self.cands if not any(c is k for k in keep) and self.t - c["last"] < 0.6]
        for c in list(self.cands):
            if self.t - c["t0"] >= 1.0 and len(self.slots) < self.max_slots and self.match(c["feat"]) is None:
                k = next(i for i in range(1, 100) if i not in self.slots)
                self.remember(k, c["feat"], auto=True)
                self.cands = [k for k in self.cands if k is not c]

    def look(self, feats_list, sugar=0.0):
        """manual: centre-third feature vectors from several frames -> one brain.step."""
        nz = [f for f in feats_list if f.sum() > 0]
        if len(nz) < max(1, len(feats_list) // 2):
            self.say("nothing seen in centre third - no step taken (check the mask)")
            return None
        x = np.mean(nz, 0)
        x /= x.sum()
        r = self.brain.step(x, sugar=sugar)
        self.looks += 1
        self.learned += 1
        self.rewards += int(sugar > 0)
        self.trace.append((r["dopamine_innate"], r["dopamine_self"]))
        self.last_step = r
        return r

    def end_trial(self):
        self.brain.end_episode()
        self.trials += 1
        self.refresh_slots()
        self.say(f"trial {self.trials} ended")

    def remember(self, slot, x, auto=False):
        if x.sum() == 0:
            self.say(f"slot {slot}: nothing there")
            return
        self.slots[slot] = x.copy()
        self.slot_val[slot] = float(self.brain.value(x))
        self.hist.pop(slot, None)
        self.say(f"{'auto-' if auto else ''}remembered #{slot} = {hue_name(x)}")

    def remember_key(self, slot, ex):
        """digit key: blob nearest the centre (blobs mode) or the centre third"""
        if self.views == "blobs" and ex["blobs"]:
            b = min(ex["blobs"], key=lambda b: abs(b["cx"] - SIZE[0] / 2))
            self.remember(slot, b["feat"])
        else:
            self.remember(slot, ex["feats"][1])

    def clear_slots(self):
        self.slots.clear(); self.slot_val.clear(); self.hist.clear(); self.cands.clear()
        self.say("remembered objects cleared")

    def test(self, ex):
        cmd, vals = steer_feats(self.brain, ex["feats"], ex["fill"])
        self.robot.send(cmd)
        return cmd, vals

    def save(self, path):
        np.savez(path, G=self.brain.G, usage=self.brain.usage, feedback_cut=self.feedback_cut)
        self.say(f"saved {path}")

    def load(self, path):
        try:
            d = np.load(path)
            if bool(d["feedback_cut"]) != self.feedback_cut:
                self.feedback_cut = bool(d["feedback_cut"])
                self.new_brain()
            self.brain.G[:] = d["G"]
            self.brain.usage[:] = d["usage"]
            self.refresh_slots()
            self.say(f"loaded {path}")
        except Exception as e:
            self.say(f"load failed: {e!r}")


# ======================================================================== drawing
def _t(c, s, xy, scale=0.7, col=(255, 255, 255), th=2):
    x, y = xy
    cv2.putText(c, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(c, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def render(demo: Demo, ex, vals_lcr, cmd, W=1280, H=720):
    c = np.full((H, W, 3), 24, np.uint8)
    S = 640 // SIZE[0]  # 4: small frame -> 640x480 camera view
    blobs_mode = demo.views == "blobs" and demo.auto
    cam = cv2.resize(ex["img"], (640, 480), interpolation=cv2.INTER_NEAREST)
    show_mask = ex["bmask"] if blobs_mode else ex["mask"]
    mk = cv2.resize(show_mask.astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST).astype(bool)
    cam[mk] = (0.6 * cam[mk] + 0.4 * np.array([0, 255, 0])).astype(np.uint8)
    if not blobs_mode:
        for i in (1, 2):
            cv2.line(cam, (i * 640 // 3, 0), (i * 640 // 3, 480), (255, 255, 255), 2)
        cv2.rectangle(cam, (640 // 3, 0), (2 * 640 // 3, 479), (0, 255, 255), 3)  # centre = what a manual look sees
    pk = max(demo.brain.v_peak, 0.05)
    for b, k, v in demo.annot if blobs_mode else []:
        x0, y0, bw, bh = (z * S for z in b["box"])
        like = float(np.clip(v / pk, 0, 1))
        col = hue_bgr(b["feat"])
        glow = cam.copy()  # the more it likes it, the stronger the glow
        cv2.rectangle(glow, (x0 - 6, y0 - 6), (x0 + bw + 6, y0 + bh + 6), (255, 255, 255) if like > 0.25 else col, -1)
        cam[:] = cv2.addWeighted(glow, 0.45 * like, cam, 1 - 0.45 * like, 0)
        cv2.rectangle(cam, (x0, y0), (x0 + bw, y0 + bh), col, 1 + int(round(8 * like)))
        label = f"{demo.slot_name(k) if k else hue_name(b['feat']) + '?'} {v:+.2f}"
        ty = y0 - 8 if y0 > 30 else y0 + bh + 22
        _t(cam, label, (max(2, x0), ty), 0.6, (0, 255, 255) if like > 0.25 else (255, 255, 255), 2)
    c[70:550, 10:650] = cam
    _t(c, f"camera ({'blobs' if blobs_mode else 'thirds'}, mask green)", (12, 62), 0.7)
    seen = np.zeros_like(ex["img"])
    seen[show_mask] = ex["img"][show_mask]
    c[70:250, 670:910] = cv2.resize(seen, (240, 180), interpolation=cv2.INTER_NEAREST)
    _t(c, "what the brain sees", (672, 62), 0.7)
    # mode line
    _t(c, ("AUTO learning (a=manual)" if demo.auto else "MANUAL (a=auto)") + f"  every {demo.every}f", (672, 285), 0.65,
       (120, 255, 120) if demo.auto else (200, 200, 200))
    if vals_lcr and (not blobs_mode or demo.test_mode):
        for i, (n, v) in enumerate(zip("LCR", vals_lcr)):
            _t(c, f"{n} {v:+.3f}" if np.isfinite(v) else f"{n}  --", (672 + i * 110, 315), 0.7)
    if demo.test_mode:
        _t(c, (cmd or "").upper(), (672, 395), 1.8, (0, 255, 0), 4)
        _t(c, "TEST MODE (t to leave, no learning)", (672, 420), 0.6, (0, 255, 0))
    else:
        _t(c, "TRAIN MODE (t = test)", (672, 345), 0.6, (200, 200, 200))
    if demo.feedback_cut:
        _t(c, "FEEDBACK CUT (control)", (672, 440), 0.8, (0, 100, 255))
    # sugar: unmissable
    if demo.t < demo.sugar_until:
        cv2.rectangle(c, (0, 0), (W - 1, H - 1), (0, 220, 255), 10)
        _t(c, "SUGAR!", (480, 40), 1.3, (0, 220, 255), 4)
    # counters
    lk = demo.likes()
    _t(c, f"Sugared frames from us: {demo.rewards}", (12, 585), 0.7, (80, 220, 255))
    _t(c, f"Frames learned from: {demo.learned}" + ("" if demo.auto else f"   trials: {demo.trials}"), (12, 615), 0.7)
    _t(c, "Things it likes: " + (", ".join(demo.slot_name(k) for k in lk) if lk else "-"), (12, 640), 0.6, (120, 255, 255))
    # dopamine trace
    x0, y0, w, h = 10, 655, 640, 55
    cv2.rectangle(c, (x0, y0), (x0 + w, y0 + h), (60, 60, 60), 1)
    tr = list(demo.trace)
    top = max(0.05, max([max(a, b) for a, b in tr], default=0.05))
    for k, col in ((0, (80, 200, 255)), (1, (255, 160, 60))):
        pts = [(x0 + int(i * w / 59), y0 + h - int(min(t[k] / top, 1) * (h - 4)) - 2) for i, t in enumerate(tr)]
        if len(pts) > 1:
            cv2.polylines(c, [np.array(pts)], False, col, 3, cv2.LINE_AA)
    _t(c, "dopamine from us", (x0 + 4, y0 + 18), 0.45, (80, 200, 255), 1)
    _t(c, "dopamine from itself", (x0 + 4, y0 + 36), 0.45, (255, 160, 60), 1)
    # remembered objects (live value bars)
    _t(c, "Remembered objects", (1005, 62), 0.7)
    vmax = max([0.05] + [abs(v) for v in demo.slot_val.values()])
    for j, k in enumerate(sorted(demo.slots)):
        y = 78 + j * 40
        v = demo.slot_val.get(k, 0.0)
        cv2.rectangle(c, (1005, y), (1030, y + 24), hue_bgr(demo.slots[k]), -1)
        _t(c, f"{k}:{hue_name(demo.slots[k])}", (1038, y + 18), 0.5)
        cv2.rectangle(c, (1130, y + 4), (1130 + int(120 * min(abs(v) / vmax, 1)), y + 20),
                      (80, 220, 80) if k in lk else (130, 130, 130), -1)
        _t(c, f"{v:+.2f}", (1130, y + 36), 0.4, th=1)
    # rolling value history
    gx, gy, gw, gh = 680, 520, 580, 185
    cv2.rectangle(c, (gx, gy), (gx + gw, gy + gh), (60, 60, 60), 1)
    _t(c, "value of each remembered object, last 60 s", (gx + 4, gy - 6), 0.5, th=1)
    allp = [p for d in demo.hist.values() for p in d]
    if allp:
        span = float(np.clip(demo.t - min(p[0] for p in allp), 10, 60))
        gmax = max(0.05, demo.brain.v_peak, max(p[1] for p in allp))
        for k, d in demo.hist.items():
            pts = [(gx + int((t - (demo.t - span)) / span * gw), gy + gh - 4 - int(np.clip(v / gmax, 0, 1) * (gh - 10)))
                   for t, v in d if t >= demo.t - span]
            if len(pts) > 1 and k in demo.slots:
                cv2.polylines(c, [np.array(pts)], False, hue_bgr(demo.slots[k]), 3, cv2.LINE_AA)
    if demo.msg and time.time() - demo.msg_t < 4:
        _t(c, demo.msg, (12, 28), 0.8, (0, 255, 255))
    return c


# ======================================================================== loops
def grab_centre_feats(src, demo, n):
    out = []
    for _ in range(n):
        f = src.read()
        if f is not None:
            out.append(extract(f, demo.params)["feats"][1])
    return out


def run_window(a, demo, src):
    win = "self-reward fly brain (live)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, 1280, 720)
    if a.fullscreen:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    writer, last_w, t_prev = None, 0.0, time.time()
    if a.record:
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), a.rec_fps, (1280, 720))
        if not writer.isOpened():
            print(f"!! cannot open {a.record} for writing; recording off")
            writer = None
    try:
        while True:
            f = src.read()
            if f is None:
                time.sleep(0.01)
                continue
            if a.mirror:
                f = cv2.flip(f, 1)
            ex = extract(f, demo.params)
            now = time.time()
            demo.process(ex, now - t_prev)
            t_prev = now
            vals = cmd = None
            if demo.test_mode:
                cmd, vals = demo.test(ex)
            else:
                vals = [float(demo.brain.value(x)) if x.sum() else float("-inf") for x in ex["feats"]]
            img = render(demo, ex, vals, cmd)
            cv2.imshow(win, img)
            if writer is not None and now - last_w >= 1.0 / a.rec_fps:
                writer.write(img)
                last_w = now
            k = cv2.waitKey(1) & 0xFF
            if k == 255:
                continue
            ch = chr(k) if k < 128 else ""
            if ch == "q":
                break
            elif ch == "a":
                demo.auto = not demo.auto
                demo.brain.end_episode()
                demo.say("AUTO mode" if demo.auto else "MANUAL mode (space/s/enter)")
            elif ch == "s" and demo.auto:
                demo.sugar_until = demo.t + demo.sugar_secs
                demo.say("SUGAR")
            elif k == 32 or ch == "s":
                r = demo.look(grab_centre_feats(src, demo, demo.n_look), 1.0 if ch == "s" else 0.0)
                if r:
                    demo.say(f"{'SUGAR ' if ch == 's' else ''}look: value {r['value']:+.3f}")
            elif k in (13, 10):
                demo.end_trial()
            elif ch == "t":
                demo.test_mode = not demo.test_mode
                if not demo.test_mode:
                    demo.robot.send("stop")
                demo.say("test mode " + ("ON" if demo.test_mode else "off"))
            elif ch == "f":
                demo.toggle_feedback()
            elif ch == "r":
                demo.reset()
            elif ch == "x":
                demo.clear_slots()
            elif ch == "w":
                demo.save(a.state)
            elif ch == "l":
                demo.load(a.state)
            elif ch == "b":
                demo.params.bg_ref = ex["img"].copy()
                demo.say("background reference captured (B clears)")
            elif ch == "B":
                demo.params.bg_ref = None
                demo.say("background reference cleared")
            elif ch == "n":
                src.next()
            elif ch in "123456789" and ch:
                demo.remember_key(int(ch), ex)
    finally:
        demo.robot.send("stop")
        demo.robot.close()
        src.close()
        if writer is not None:
            writer.release()
            print(f"recording saved: {a.record}")
        cv2.destroyAllWindows()


def _slot_line(demo):
    return " ".join(f"{demo.slot_name(k)}={v:+.4f}" for k, v in sorted(demo.slot_val.items())) or "(no remembered objects)"


def run_headless(a, demo, src):
    """--script tokens (comma separated).
    AUTO image step  IMAGE.png:FRAMES[:s][:test]   (s = sugar on every frame; test = steer only, no learning)
    others: show:NAME  bg:NAME  probe:NAME  vals  f  r  x  png:PATH  plus the manual ones
    look[:NAME] s[:NAME] enter store:N t."""
    if not isinstance(src, ImageSource):
        raise SystemExit("--headless needs --images DIR (names in the script are file stems)")
    CMDS = {"show", "look", "s", "sugar", "enter", "bg", "store", "f", "r", "t", "vals", "png", "x", "probe"}
    dt = 1 / 30
    for tok in [t.strip() for t in a.script.split(",") if t.strip()]:
        key, _, arg = tok.partition(":")
        stem = Path(key).stem
        if key not in CMDS and stem in src.names:  # AUTO image step
            n, _, flags = arg.partition(":")
            flags = flags.split(":") if flags else []
            n, sugar, test = int(n or 1), "s" in flags, "test" in flags
            src.show(stem)
            l0, cnt = demo.learned, {}
            if test:
                for _ in range(n):
                    ex = extract(src.read(), demo.params)
                    demo.process(ex, dt, learn=False)
                    cmd, vals = demo.test(ex)
                    cnt[cmd] = cnt.get(cmd, 0) + 1
                print(f"  {tok:<26} TEST L/C/R " + " ".join(f"{v:+.4f}" for v in vals) + f"  commands {cnt}")
            else:
                nb = []
                for _ in range(n):
                    ex = extract(src.read(), demo.params)
                    demo.process(ex, dt, sugar_on=sugar)
                    nb.append(len(ex["blobs"]))
                lab = ",".join(f"{demo.slot_name(k) if k else '?'}:{v:+.3f}" for b, k, v in demo.annot)
                print(f"  {tok:<26} blobs/frame~{np.median(nb):.0f} learned+{demo.learned - l0} peak={demo.brain.v_peak:.3f}"
                      f" | last frame: {lab or 'nothing'}")
            continue
        if key == "show":
            src.show(arg)
            continue
        if key in ("look", "s", "sugar") and arg:
            src.show(arg)
        if key in ("look", "s", "sugar"):
            sugar = 1.0 if key in ("s", "sugar") else 0.0
            r = demo.look(grab_centre_feats(src, demo, demo.n_look), sugar)
            print(f"  {tok:<14} value={r['value']:+.4f} us={r['dopamine_innate']:+.4f} self={r['dopamine_self']:+.4f}"
                  if r else f"  {tok:<14} nothing seen, no step")
        elif key == "enter":
            demo.end_trial()
            demo.refresh_slots()
            print("  trial end   " + _slot_line(demo))
        elif key == "bg":  # empty-scene reference from image NAME (the 'b' key)
            demo.params.bg_ref = extract(cv2.imread(str(src.names[arg])), demo.params)["img"]
        elif key == "store":
            demo.remember_key(int(arg), extract(src.read(), demo.params))
        elif key == "f":
            demo.toggle_feedback()
        elif key == "r":
            demo.reset()
        elif key == "x":
            demo.clear_slots()
        elif key == "probe":  # value of whatever blobs image NAME shows, no learning
            ex = extract(cv2.imread(str(src.names[arg])), demo.params)
            demo.refresh_slots()
            print(f"  probe:{arg:<10} " + (" ".join(
                f"[{hue_name(b['feat'])} area {b['area']} -> {demo.slot_name(demo.match(b['feat'])) if demo.match(b['feat']) else 'unmatched'}"
                f" v={demo.brain.value(b['feat']):+.4f}]" for b in ex["blobs"]) or "no blobs"))
        elif key == "t":
            ex = extract(src.read(), demo.params)
            cmd, vals = demo.test(ex)
            print(f"  test: L/C/R values " + " ".join(f"{v:+.4f}" for v in vals) + f"  -> {cmd}")
        elif key == "vals":
            demo.refresh_slots()
            print(f"  values (peak {demo.brain.v_peak:.4f}, likes {[demo.slot_name(k) for k in demo.likes()]}): " + _slot_line(demo))
        elif key == "png":
            ex = extract(src.read(), demo.params)
            demo.process(ex, 0.0, learn=False)
            cv2.imwrite(arg, render(demo, ex, None, None))
        else:
            raise SystemExit(f"unknown script token {tok!r}")


# ======================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_argument_group("frame source (first given wins: images, video, url, camera)")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--url", help="MJPEG/http stream, e.g. the robot's Seeed camera")
    s.add_argument("--video", help="video file (looped)")
    s.add_argument("--images", help="directory of images (offline replay / headless)")
    s.add_argument("--mirror", action="store_true", help="flip the live view horizontally (selfie cameras)")
    f = ap.add_argument_group("features")
    f.add_argument("--sat-min", type=float, default=0.50, help="min HSV saturation 0..1 (default .50)")
    f.add_argument("--val-min", type=float, default=0.25, help="min HSV brightness 0..1 (default .25)")
    f.add_argument("--min-px", type=int, default=80, help="min object pixels per third at 160x120 (default 80)")
    f.add_argument("--no-blob", action="store_true", help="do NOT keep only the largest blob per third")
    f.add_argument("--bg-tol", type=int, default=40, help="colour distance for the 'b' background reference")
    a_ = ap.add_argument_group("auto mode")
    a_.add_argument("--manual", action="store_true", help="old behaviour: one key press per look (key a toggles)")
    a_.add_argument("--every", type=int, default=8, help="learn from every Nth frame (default 8 = ~4/s at 30 fps)")
    a_.add_argument("--views", choices=["blobs", "thirds"], default="blobs", help="what each frame's glances see")
    a_.add_argument("--k-blobs", type=int, default=4, help="max separate blobs per frame (default 4)")
    a_.add_argument("--max-blob-frac", type=float, default=0.5, help="blobs bigger than this frame share = background")
    a_.add_argument("--match-thr", type=float, default=0.8, help="cosine similarity to call a blob a remembered object")
    a_.add_argument("--sugar-secs", type=float, default=0.5, help="length of one sugar press")
    a_.add_argument("--jitter", type=int, default=0, help="--images: random shift in px per frame (testing)")
    o_ = ap.add_argument_group("output")
    o_.add_argument("--record", help="write the composed window to this .mp4")
    o_.add_argument("--rec-fps", type=float, default=15.0)
    o_.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring() (falls back to synthetic)")
    ap.add_argument("--robot", choices=["mock", "bittle"], default="mock")
    ap.add_argument("--port", help="bittle USB serial port")
    ap.add_argument("--ble", nargs="?", const=True, default=None, help="bittle over BLE (optional name)")
    ap.add_argument("--state", default="brain_state.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-look", type=int, default=5, help="frames averaged per look")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--script", default="")
    a = ap.parse_args()

    wiring = None
    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:
            print("!" * 70 + f"\n!! --real FAILED ({e!r})\n!! FALLING BACK TO SYNTHETIC WIRING\n" + "!" * 70)
    wiring = wiring or synthetic_wiring()
    print(f"wiring: {wiring.source}")

    params = FeatureParams(a.sat_min, a.val_min, a.min_px, not a.no_blob, a.bg_tol, a.k_blobs, a.max_blob_frac)
    robot = BittleRobot(a.port, a.ble) if a.robot == "bittle" else MockRobot(quiet=a.headless)
    demo = Demo(wiring, params, robot, seed=a.seed, n_look=a.n_look, auto=not a.manual, every=a.every,
                views=a.views, match_thr=a.match_thr, sugar_secs=a.sugar_secs)
    src = make_source(a)
    if a.headless:
        run_headless(a, demo, src)
    else:
        run_window(a, demo, src)


if __name__ == "__main__":
    main()
