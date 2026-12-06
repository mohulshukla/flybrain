"""Fly forager: an overhead phone camera + the fly's pursuit circuit drive the Bittle to food.

Loop (about 8 Hz, as fast as the phone sends frames):
  1. Grab the newest phone frame from the phonecam server (https://localhost:8443/latest.jpg).
  2. Find FOOD (red/orange: apple, orange) and the DOG (blue tape near its head, optional
     green tape near its tail) by colour.
  3. Turn that into what a fly would sense: the food's bearing relative to the dog's nose
     (+ = left) and its distance in body lengths.
  4. The bearing drives the connectome pursuit circuit (LC10a -> AOTU019/AOTU025 -> DNa02,
     265 neurons from the fly connectome; flybrain_models.pursuit). Its output is a turn rate.
  5. Turn rate -> gait: spin in place (vtL/vtR), curve (wkL/wkR) or walk straight (wkF).
  6. Food within reach = REWARD: the dog stops and sits, the run's time-to-food is logged.

Controllers (--controller): connectome (default), rewired, random, no-aotu019, ... and the
baselines proportional / bang-bang (no neurons) -- same keys as the fly-pursuit demo.

Run from the starter-kit folder (it uses that venv):
  uv run python ../forager/forager.py                     # dry run: no dog, prints commands
  uv run flybrain-bittle ble-run -- uv run python ../forager/forager.py --ble BittleB0
Live view with detections drawn: http://localhost:8771/
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import ssl
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
FRAME_URL = "https://localhost:8443/latest.jpg"
_SSL = ssl._create_unverified_context()  # our own self-signed phonecam cert

# ---------------------------------------------------------------- colour detection
# PIL HSV: all channels 0..255 (hue 0..255 around the wheel).
COLOURS = {
    # name: (hue ranges, min sat, min val)
    "food": ([(0, 34), (238, 255)], 200, 110),  # red / orange fruit (skin is sat ~100-160, dog yellow hue ~40)
    "head": ([(132, 185)], 80, 60),  # blue tape
    "tail": ([(52, 115)], 60, 60),  # green tape (dog body yellow is hue ~34-50)
}
MIN_PIXELS = 4  # on the 160x120 grid
GW, GH = 160, 120
DOG_RADIUS = 9.0  # grid px: minimum food-exclusion radius around the dog
ROI_TOP = 0.3  # fraction of the image (from the top) that is never searched


def _mask(hsv: np.ndarray, spec) -> np.ndarray:
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    ranges, smin, vmin = spec
    hm = np.zeros(h.shape, bool)
    for lo, hi in ranges:
        hm |= (h >= lo) & (h <= hi)
    return hm & (s >= smin) & (v >= vmin)


def _largest_blob(mask: np.ndarray):
    """Centroid (x, y) and size of the largest 4-connected blob, or None. Plain BFS."""
    H, W = mask.shape
    seen = np.zeros_like(mask)
    best = None
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        stack, pts = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if best is None or len(pts) > len(best):
            best = pts
    if best is None or len(best) < MIN_PIXELS:
        return None
    a = np.array(best, float)
    return float(a[:, 1].mean()), float(a[:, 0].mean()), len(best)


def detect(img: Image.Image) -> dict:
    """Blobs on a GWxGH grid; coordinates returned in that grid. The dog's own yellow/orange
    body has the same hue as an orange, so food pixels inside a circle around the dog (placed
    by its blue/green tape) are ignored."""
    small = img.resize((GW, GH), Image.BILINEAR)
    hsv = np.asarray(small.convert("HSV")).copy()
    hsv[: int(GH * ROI_TOP)] = 0  # ignore the top of the image (walls, windows)
    out = {name: _largest_blob(_mask(hsv, COLOURS[name])) for name in ("head", "tail")}
    food = _mask(hsv, COLOURS["food"])
    marks = [b for b in (out["head"], out["tail"]) if b]
    if marks:
        cx = sum(b[0] for b in marks) / len(marks)
        cy = sum(b[1] for b in marks) / len(marks)
        span = math.hypot(marks[0][0] - marks[-1][0], marks[0][1] - marks[-1][1])
        r = max(DOG_RADIUS, 0.9 * span)
        yy, xx = np.mgrid[0:GH, 0:GW]
        food &= (xx - cx) ** 2 + (yy - cy) ** 2 > r * r
    out["food"] = _largest_blob(food)
    return out


# ---------------------------------------------------------------- fly's-eye view
class Sensor:
    """Food bearing (rad, + = left of the dog's nose) and distance (body lengths)."""

    def __init__(self) -> None:
        self.heading = None  # unit vector in math coords (x right, y up)
        self.trail = deque(maxlen=8)  # recent head positions, for heading without tail tape
        self.body_px = 12.0  # head-tail distance, grid pixels (default guess)

    def update(self, det: dict, t: float):
        head, tail, food = det["head"], det["tail"], det["food"]
        if head is None:
            return None, None
        hx, hy = head[0], -head[1]  # flip y: image y points down
        self.trail.append((t, hx, hy))
        if tail is not None:
            vx, vy = hx - tail[0], hy + tail[1]
            n = math.hypot(vx, vy)
            if n > 1:
                self.heading = (vx / n, vy / n)
                self.body_px = 0.8 * self.body_px + 0.2 * n
        elif len(self.trail) >= 4:  # no tail tape: heading = direction the head moved
            _, x0, y0 = self.trail[0]
            vx, vy = hx - x0, hy - y0
            n = math.hypot(vx, vy)
            if n > 4.0:
                self.heading = (vx / n, vy / n)
        if food is None or self.heading is None:
            return None, None
        fx, fy = food[0] - hx, -food[1] - hy
        dist = math.hypot(fx, fy)
        a_head = math.atan2(self.heading[1], self.heading[0])
        a_food = math.atan2(fy, fx)
        bearing = (a_food - a_head + math.pi) % (2 * math.pi) - math.pi  # + = left
        return bearing, dist / max(self.body_px, 1.0)


# ---------------------------------------------------------------- turn -> gait
def gait_for(turn_dps: float, bearing_deg: float) -> str:
    """Only the controller's turn output decides (bearing is unused on purpose, so the brain
    alone is responsible for the behaviour)."""
    if abs(turn_dps) > 250:
        return "vtL" if turn_dps > 0 else "vtR"  # spin in place toward it
    if abs(turn_dps) > 60:
        return "wkL" if turn_dps > 0 else "wkR"
    return "wkF"


# ---------------------------------------------------------------- live view
class View:
    def __init__(self, port: int = 8771) -> None:
        self.jpeg = b""
        self.text = ""
        view = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.startswith("/view.jpg"):
                    body, ct = view.jpeg, "image/jpeg"
                elif self.path.startswith("/text"):
                    body, ct = view.text.encode(), "text/plain"
                else:
                    body = (
                        b"<html><body style='background:#111;color:#eee;font:16px monospace'>"
                        b"<img id=i width=640><pre id=t></pre><script>setInterval(async()=>{"
                        b"i.src='/view.jpg?'+Date.now();t.textContent=await (await fetch('/text')).text()},150)"
                        b"</script></body></html>"
                    )
                    ct = "text/html"
                self.send_response(200)
                self.send_header("Content-Type", ct)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    def show(self, img: Image.Image, det: dict, sensor: Sensor, text: str) -> None:
        im = img.resize((320, 240)).copy()
        d = ImageDraw.Draw(im)
        k = 320 / GW  # grid -> 320x240
        colours = {"food": "orange", "head": "deepskyblue", "tail": "lime"}
        for name, blob in det.items():
            if blob:
                x, y = blob[0] * k, blob[1] * k
                d.ellipse([x - 8, y - 8, x + 8, y + 8], outline=colours[name], width=3)
                d.text((x + 10, y - 6), name, fill=colours[name])
        if det["head"] and sensor.heading:
            x, y = det["head"][0] * k, det["head"][1] * k
            d.line([x, y, x + 40 * sensor.heading[0], y - 40 * sensor.heading[1]], fill="white", width=3)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=75)
        self.jpeg, self.text = b.getvalue(), text


# ---------------------------------------------------------------- dog via the holder daemon
class DaemonBot:
    """Same three calls the loop uses on Bittle (stand, skill, close), sent as one-line commands
    to brain/dogd.py, the process that keeps the dog's Bluetooth connection."""

    def _send(self, cmd: str) -> str:
        import socket

        try:
            with socket.create_connection(("127.0.0.1", 8790), timeout=2) as s:
                f = s.makefile("rw")
                f.write(cmd + "\n")
                f.flush()
                return f.readline().strip()
        except OSError as e:
            return f"ERR {e}"

    def stand(self) -> None:
        r = self._send("up")
        if r != "ok":
            raise SystemExit(f"dogd did not accept the stand command: {r}")

    def skill(self, name: str, wait: bool = False) -> bool:
        return self._send(name) == "ok"

    def close(self) -> None:
        self._send("rest")


# ---------------------------------------------------------------- main loop
def grab() -> Image.Image | None:
    try:
        with urllib.request.urlopen(FRAME_URL, timeout=1.0, context=_SSL) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    except Exception:
        return None


def make_controller(key: str):
    from fly_pursuit.controllers import CONTROLLERS

    return CONTROLLERS[key].make()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="connectome")
    ap.add_argument("--ble", nargs="?", const="", default=None, help="drive the dog over BLE (optional name)")
    ap.add_argument("--port", help="drive the dog over USB serial instead")
    ap.add_argument("--daemon", action="store_true",
                    help="drive the dog through brain/dogd.py (127.0.0.1:8790), which already holds its Bluetooth link")
    ap.add_argument("--reach", type=float, default=0.6, help="reward when food is this many body lengths away")
    ap.add_argument("--reach-hold", type=float, default=1.0, help="food must stay within reach this long")
    ap.add_argument("--flip", action="store_true", help="phone mounted upside down: rotate frames 180 deg")
    ap.add_argument("--hold", type=float, default=0.6, help="min seconds between gait changes")
    ap.add_argument("--duration", type=float, default=120.0)
    args = ap.parse_args()

    ctrl = make_controller(args.controller)
    ctrl.reset()
    sensor, view = Sensor(), View()
    bot = None
    if args.daemon:
        bot = DaemonBot()
        bot.stand()
        print("dog reached through dogd")
    elif args.ble is not None or args.port:
        from flybrain_edge.bittle import Bittle, open_transport

        bot = Bittle(open_transport(port=args.port, ble=args.ble if args.ble is not None else None))
        bot.connect()
        bot.stand()
        print("dog connected and standing")
    print(f"controller={args.controller}  dog={'yes' if bot else 'DRY RUN'}  view: http://localhost:8771/")

    current, last_change, t_prev = "up", 0.0, time.time()
    t_start, lost_since, near_since = time.time(), None, None
    log_path = HERE / "runs.csv"
    try:
        t_end = time.time() + args.duration
        while time.time() < t_end:
            img = grab()
            t = time.time()
            dt, t_prev = max(t - t_prev, 1e-3), t
            if img is None:
                time.sleep(0.1)
                continue
            if args.flip:
                img = img.rotate(180)
            det = detect(img)
            bearing, dist = sensor.update(det, t)
            if bearing is None:
                ctrl.step(None, dt, arousal=1.0)  # the circuit still runs, with nothing seen
                want = "balance"
                lost_since = lost_since or t
                status = "searching: " + ", ".join(k for k, v in det.items() if v is None) + " not seen"
                if sensor.heading is None and det["head"]:
                    status = "dog seen, heading unknown: move it a bit or add green tail tape"
            else:
                lost_since = None
                out = ctrl.step(bearing, dt, arousal=1.0)
                turn_dps = math.degrees(out.turn)
                if dist < args.reach:
                    near_since = near_since or t
                else:
                    near_since = None
                if near_since and t - near_since >= args.reach_hold:
                    secs = t - t_start
                    status = f"REWARD! food reached in {secs:.1f}s (logged to runs.csv)"
                    print("\n" + status)
                    with log_path.open("a", newline="") as f:
                        csv.writer(f).writerow([time.strftime("%H:%M:%S"), args.controller, f"{secs:.2f}"])
                    if bot:
                        bot.skill("sit", wait=False)
                    view.show(img, det, sensor, status)
                    current, near_since = "sit", None
                    time.sleep(6)  # celebrate, then start a new run: move the food
                    ctrl.reset()
                    sensor.__init__()
                    t_start = t_prev = time.time()
                    continue
                want = gait_for(turn_dps, math.degrees(bearing))
                dna = f"DNa02 L={out.dna02_left:.2f} R={out.dna02_right:.2f}" if hasattr(out, "dna02_left") else ""
                status = (
                    f"bearing={math.degrees(bearing):+6.1f}deg dist={dist:4.1f} bodies  "
                    f"turn={turn_dps:+7.1f}deg/s  {dna}  -> {want}"
                )
            if want != current and t - last_change >= args.hold:
                current, last_change = want, t
                if bot:
                    bot.skill(want, wait=False)
            view.show(img, det, sensor, f"[{args.controller}] cmd={current}\n{status}")
            print(f"\r{status:<110}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if bot:
            bot.close()  # always rests


if __name__ == "__main__":
    main()
