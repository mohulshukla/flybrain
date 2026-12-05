"""Live (real camera) version of the self-rewarding fly-brain demo.

Same loop as sim_arena.run_protocol, but on real frames: webcam / MJPEG URL / video / image dir.

    kit/.venv/bin/python live_demo.py                       # laptop webcam 0, synthetic wiring, mock robot
    kit/.venv/bin/python live_demo.py --camera 1 --real     # other camera, real FlyWire wiring (falls back)
    kit/.venv/bin/python live_demo.py --url http://<robot>:81/stream --robot bittle --port /dev/cu.usbserial-XXXX
    kit/.venv/bin/python live_demo.py --headless --images DIR --script "show:apple,s,enter,..."

Keys (window must be focused):
  space  look (no sugar)        s  look + SUGAR (the only human reward)   enter  end of trial
  1-9    remember the object currently in the centre third under that slot (shows a value bar)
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
    def __init__(self, sat_min=0.50, val_min=0.25, min_px=80, largest_blob=True, bg_tol=40):
        self.sat_min, self.val_min, self.min_px = sat_min, val_min, min_px
        self.largest_blob, self.bg_tol = largest_blob, bg_tol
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
    return {"img": img, "mask": out, "feats": feats, "fill": fills}


def hue_name(x):
    return HUE_NAMES[int(np.argmax(x))] if np.sum(x) > 0 else "?"


# ======================================================================== steering
def steer_feats(brain, feats, fills, floor=0.02, stop_frac=0.8, margin=1.15):
    """MIRROR of sim_arena.steer (which takes an image and calls sim features, so it can't be reused with
    the HSV/blob extractor). Identical logic: ignore values < floor, compare sides relatively, stop when
    the best third is filled by its dominant colour (fill * max hue-bin share > stop_frac).
    Returns (cmd, [vL, vC, vR])."""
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
    def __init__(self, d):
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
        n = np.random.normal(0, 2, self.cur.shape)
        return np.clip(self.cur + n, 0, 255).astype(np.uint8)
    def next(self):
        self.i = (self.i + 1) % len(self.files)
        self.cur = cv2.imread(str(self.files[self.i]))


def make_source(a):
    if a.images:
        return ImageSource(a.images)
    if a.video:
        return VideoSource(a.video, a.video)
    if a.url:
        return CamSource(a.url, a.url)
    return CamSource(a.camera, f"camera {a.camera}")


# ======================================================================== the demo state
class Demo:
    def __init__(self, wiring: MBWiring, params: FeatureParams, robot: Robot, seed=0, n_look=5):
        self.wiring, self.params, self.robot, self.seed, self.n_look = wiring, params, robot, seed, n_look
        self.slots = {}  # digit -> feature vector (kept across brain resets so you can redo a step)
        self.slot_val = {}
        self.feedback_cut = False
        self.test_mode = False
        self.msg, self.msg_t = "", 0.0
        self.new_brain()

    def say(self, s):
        self.msg, self.msg_t = s, time.time()
        print(f"[demo] {s}")

    def new_brain(self):
        w = control(self.wiring, "no_feedback") if self.feedback_cut else self.wiring
        self.brain = SelfRewardBrain(w, N_BINS, seed=self.seed)
        self.rewards, self.looks, self.trials = 0, 0, 0
        self.trace = deque(maxlen=60)  # (from_us, from_itself) per step
        self.last_step = None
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

    def look(self, feats_list, sugar=0.0):
        """feats_list: centre-third feature vectors from several frames -> one brain.step."""
        nz = [f for f in feats_list if f.sum() > 0]
        if len(nz) < max(1, len(feats_list) // 2):
            self.say("nothing seen in centre third - no step taken (check the mask)")
            return None
        x = np.mean(nz, 0)
        x /= x.sum()
        r = self.brain.step(x, sugar=sugar)
        self.looks += 1
        self.rewards += int(sugar > 0)
        self.trace.append((r["dopamine_innate"], r["dopamine_self"]))
        self.last_step = r
        return r

    def end_trial(self):
        self.brain.end_episode()
        self.trials += 1
        self.refresh_slots()
        self.say(f"trial {self.trials} ended")

    def remember(self, slot, x):
        if x.sum() == 0:
            self.say(f"slot {slot}: nothing in centre third")
            return
        self.slots[slot] = x.copy()
        self.slot_val[slot] = float(self.brain.value(x))
        self.say(f"slot {slot} = {hue_name(x)}")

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
    # camera view with mask overlay + thirds
    cam = cv2.resize(ex["img"], (640, 480), interpolation=cv2.INTER_NEAREST)
    mk = cv2.resize(ex["mask"].astype(np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST).astype(bool)
    cam[mk] = (0.4 * cam[mk] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    for i in (1, 2):
        cv2.line(cam, (i * 640 // 3, 0), (i * 640 // 3, 480), (255, 255, 255), 2)
    cv2.rectangle(cam, (640 // 3, 0), (2 * 640 // 3, 479), (0, 255, 255), 3)  # centre = what a "look" sees
    c[70:550, 10:650] = cam
    _t(c, "camera + mask (green)", (12, 62), 0.7)
    # what the brain sees: masked pixels only
    seen = np.zeros_like(ex["img"])
    seen[ex["mask"]] = ex["img"][ex["mask"]]
    c[70:310, 670:990] = cv2.resize(seen, (320, 240), interpolation=cv2.INTER_NEAREST)
    _t(c, "what the brain sees", (672, 62), 0.7)
    # values
    cv = vals_lcr[1] if vals_lcr else (demo.brain.value(ex["feats"][1]) if ex["feats"][1].sum() else 0.0)
    _t(c, f"value of centre view: {cv:+.3f}", (672, 345), 0.9, (0, 255, 255))
    if vals_lcr:
        for i, (n, v) in enumerate(zip("LCR", vals_lcr)):
            _t(c, f"{n} {v:+.3f}" if np.isfinite(v) else f"{n}  --", (672 + i * 110, 380), 0.7)
    # big command
    if demo.test_mode:
        _t(c, (cmd or "").upper(), (672, 470), 2.2, (0, 255, 0), 4)
        _t(c, "TEST MODE (t to leave)", (672, 500), 0.7, (0, 255, 0))
    else:
        _t(c, "TRAIN MODE (t = test)", (672, 500), 0.7, (200, 200, 200))
    if demo.feedback_cut:
        _t(c, "FEEDBACK CUT (control)", (672, 535), 0.9, (0, 100, 255))
    # counters
    _t(c, f"Human rewards given: {demo.rewards}", (12, 600), 0.9, (80, 220, 255))
    _t(c, f"Looks: {demo.looks}   Trials: {demo.trials}", (12, 635), 0.9)
    # dopamine trace
    x0, y0, w, h = 10, 650, 640, 60
    cv2.rectangle(c, (x0, y0), (x0 + w, y0 + h), (60, 60, 60), 1)
    tr = list(demo.trace)
    top = max(0.05, max([max(a, b) for a, b in tr], default=0.05))
    for k, col in ((0, (80, 200, 255)), (1, (255, 160, 60))):
        pts = [(x0 + int(i * w / 59), y0 + h - int(min(t[k] / top, 1) * (h - 4)) - 2) for i, t in enumerate(tr)]
        if len(pts) > 1:
            cv2.polylines(c, [np.array(pts)], False, col, 3, cv2.LINE_AA)
    _t(c, "dopamine: from us", (660, 665), 0.6, (80, 200, 255))
    _t(c, "dopamine: from itself", (660, 695), 0.6, (255, 160, 60))
    # remembered objects
    _t(c, "Remembered objects", (1005, 62), 0.7)
    vmax = max([0.05] + [abs(v) for v in demo.slot_val.values()])
    for j, k in enumerate(sorted(demo.slots)):
        y = 90 + j * 52
        v = demo.slot_val.get(k, 0.0)
        rgb = cv2.cvtColor(np.uint8([[[int(np.argmax(demo.slots[k]) * 256 / N_BINS) % 256, 255, 255]]]),
                           cv2.COLOR_HSV2BGR_FULL)[0, 0]
        cv2.rectangle(c, (1005, y), (1035, y + 30), tuple(int(z) for z in rgb), -1)
        _t(c, f"{k}:{hue_name(demo.slots[k])}", (1045, y + 22), 0.6)
        cv2.rectangle(c, (1140, y + 4), (1140 + int(130 * min(abs(v) / vmax, 1)), y + 26), (80, 220, 80), -1)
        _t(c, f"{v:+.3f}", (1140, y + 46), 0.5)
    if demo.msg and time.time() - demo.msg_t < 4:
        _t(c, demo.msg, (12, 28), 0.9, (0, 255, 255))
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
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    vals, cmd, nframes = None, None, 0
    try:
        while True:
            f = src.read()
            if f is None:
                time.sleep(0.01)
                continue
            if a.mirror:
                f = cv2.flip(f, 1)
            ex = extract(f, demo.params)
            vals = cmd = None
            if demo.test_mode:
                cmd, vals = demo.test(ex)
            else:
                vals = [float(demo.brain.value(x)) if x.sum() else float("-inf") for x in ex["feats"]]
            cv2.imshow(win, render(demo, ex, vals, cmd))
            nframes += 1
            k = cv2.waitKey(1) & 0xFF
            if k == 255:
                continue
            ch = chr(k) if k < 128 else ""
            if ch == "q":
                break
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
                demo.remember(int(ch), ex["feats"][1])
    finally:
        demo.robot.send("stop")
        demo.robot.close()
        src.close()
        cv2.destroyAllWindows()


def run_headless(a, demo, src):
    """--script tokens (comma separated): show:NAME  bg:NAME  look  s  enter  t  f  r  store:N  vals  png:PATH
    A bare 'look:NAME' / 's:NAME' shows image NAME first. Prints values after every trial."""
    if not isinstance(src, ImageSource):
        raise SystemExit("--headless needs --images DIR (names in the script are file stems)")
    for tok in [t.strip() for t in a.script.split(",") if t.strip()]:
        key, _, arg = tok.partition(":")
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
            print("  trial end   " + " ".join(f"{k}:{hue_name(demo.slots[k])}={v:+.4f}" for k, v in sorted(demo.slot_val.items())))
        elif key == "bg":  # empty-scene reference from image NAME (the 'b' key)
            demo.params.bg_ref = extract(cv2.imread(str(src.names[arg])), demo.params)["img"]
        elif key == "store":
            demo.remember(int(arg), extract(src.read(), demo.params)["feats"][1])
        elif key == "f":
            demo.toggle_feedback()
        elif key == "r":
            demo.reset()
        elif key == "t":
            ex = extract(src.read(), demo.params)
            cmd, vals = demo.test(ex)
            print(f"  test: L/C/R values " + " ".join(f"{v:+.4f}" for v in vals) + f"  -> {cmd}")
        elif key == "vals":
            print("  values: " + " ".join(f"{hue_name(demo.slots[k])}={v:+.4f}" for k, v in sorted(demo.slot_val.items())))
        elif key == "png":
            ex = extract(src.read(), demo.params)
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

    params = FeatureParams(a.sat_min, a.val_min, a.min_px, not a.no_blob, a.bg_tol)
    robot = BittleRobot(a.port, a.ble) if a.robot == "bittle" else MockRobot(quiet=a.headless)
    demo = Demo(wiring, params, robot, seed=a.seed, n_look=a.n_look)
    src = make_source(a)
    if a.headless:
        run_headless(a, demo, src)
    else:
        run_window(a, demo, src)


if __name__ == "__main__":
    main()
