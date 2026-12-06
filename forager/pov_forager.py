"""First-person forager: the camera on the dog's head (XIAO ESP32-S3 Sense, wireless) is the eye.

Each picture (about 9 a second, 80x60):
  1. Every strongly coloured blob in view = an object: its 12-bin hue histogram (the simulator's format),
     where it is left/right in the picture, and how much of the picture it fills.
  2. SelfRewardBrain (self_reward.py, real FlyWire mushroom-body wiring) gives each a value. Sugar comes
     only from reaching food (--food-bins); at the start it gets --teach sugar trials on the food it sees.
  3. Target = most valued blob. Its direction in the picture drives the connectome pursuit circuit
     (LC10a -> AOTU -> DNa02); the circuit's turn output picks the gait. Nothing valued = search turn.
  4. Step-and-look: every move is a short burst, then the dog stands and looks again.
  5. Arrived when the target fills --arrive of the picture width (or vanishes right under the nose).

  uv run python ../forager/pov_forager.py                 # dry run
  uv run python ../forager/pov_forager.py --daemon        # real dog through brain/dogd.py
Live panel: http://localhost:8771/
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "brain"))

import forager as F  # noqa: E402
import mb_forager as M  # noqa: E402
from camera import Eye  # noqa: E402
from self_reward import SelfRewardBrain, control, real_wiring  # noqa: E402

NAMES, N_BINS, MOVES = M.NAMES, M.N_BINS, M.MOVES


def blobs(rgb: np.ndarray, sat_min: int, val_min: int, min_px: int):
    """[(cx, cy, npix, width, hist12, dominant bin)] of saturated blobs, largest first."""
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV")).astype(int)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bins = np.round(h / 255.0 * N_BINS).astype(int) % N_BINS
    mask = (s >= sat_min) & (v >= val_min)
    H, W = mask.shape
    seen, out = np.zeros_like(mask), []
    for y0, x0 in zip(*np.nonzero(mask)):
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
        if len(pts) < min_px:
            continue
        a = np.array(pts)
        hist = np.bincount(bins[a[:, 0], a[:, 1]], minlength=N_BINS).astype(float)
        hist /= hist.sum()
        out.append((float(a[:, 1].mean()), float(a[:, 0].mean()), len(pts),
                    int(a[:, 1].max() - a[:, 1].min() + 1), hist, int(hist.argmax())))
    out.sort(key=lambda o: -o[2])
    return out[:5]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daemon", action="store_true")
    ap.add_argument("--controller", default="connectome")
    ap.add_argument("--cut", action="store_true")
    ap.add_argument("--food-bins", default="0,1,2")
    ap.add_argument("--teach", type=int, default=5)
    ap.add_argument("--fov", type=float, default=66.0, help="camera horizontal field of view, degrees")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument("--turn-sign", type=int, default=1, choices=[1, -1])
    ap.add_argument("--sat-min", type=int, default=110)
    ap.add_argument("--val-min", type=int, default=90)
    ap.add_argument("--min-px", type=int, default=4)
    ap.add_argument("--arrive", type=float, default=0.38, help="arrived when the target is this fraction of the picture wide")
    ap.add_argument("--look", type=float, default=0.3)
    ap.add_argument("--horizon", type=float, default=0.42, help="ignore blobs above this fraction of the picture height")
    ap.add_argument("--min-share", type=float, default=0.55, help="chase only things worth this share of the best value seen")
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    w = real_wiring()
    if args.cut:
        w = control(w, "no_feedback")
    brain = SelfRewardBrain(w, N_BINS, seed=args.seed)
    brain.usage_rate = 0.5
    food_bins = {int(b) for b in args.food_bins.split(",")}
    label = ("cut" if args.cut else "fly") + "/pov"
    ctrl = F.make_controller(args.controller)
    ctrl.reset()
    eye, page = Eye(), M.Page()
    bot = None
    if args.daemon:
        bot = F.DaemonBot()
        bot.stand()
    log = (HERE / "pov_runs.csv").open("a", newline="")
    out = csv.writer(log)
    events = []

    def event(kind, name="", value=0.0, extra=""):
        out.writerow([time.strftime("%H:%M:%S"), label, kind, name, f"{value:.3f}", extra])
        log.flush()
        events.insert(0, f"{time.strftime('%H:%M:%S')}  {kind} {name}  {extra}")
        del events[12:]
        print(f"\n[{time.strftime('%H:%M:%S')}] {kind} {name} value={value:.3f} {extra}", flush=True)

    print(f"wiring={w.source} brain={label} dog={'yes' if bot else 'DRY RUN'}  panel: http://localhost:8771/")
    current, burst_until, look_after = "up", 0.0, 0.0
    taught = args.teach == 0
    last_n, t_fresh, t_prev, t_run, fps = 0, time.time(), time.time(), time.time(), 0.0
    close, ignore_until, dop_us, dop_self = None, 0.0, 0.0, 0.0
    last_side = "vtL"
    try:
        t_end = time.time() + args.duration
        while time.time() < t_end:
            t = time.time()
            if current in MOVES and t >= burst_until:
                if bot:
                    bot.skill("up", wait=False)
                current, look_after = "up", t + args.look
            if eye.n == last_n or eye.frame is None:
                if t - t_fresh > 1.5:
                    if current != "up":
                        if bot:
                            bot.skill("up", wait=False)
                        current = "up"
                    page.state = dict(page.state or {}, state="no pictures from the head camera", cmd="up", fps=0.0,
                                      objs=[], events=events, brain=label, learning=True, floor=0.015,
                                      kc_active=brain.k_active, kc_total=int(brain.kc_pn.shape[0]),
                                      dop_us=dop_us, dop_self=dop_self, target=None, dna=None, turn=0.0)
                time.sleep(0.02)
                continue
            fps = 0.8 * fps + 0.2 / max(t - t_fresh, 1e-3)
            last_n, t_fresh = eye.n, t
            dt, t_prev = max(t - t_prev, 1e-3), t
            rgb = eye.frame
            if args.rotate:
                rgb = np.rot90(rgb, k=args.rotate // 90).copy()
            Hh, Ww = rgb.shape[:2]
            objs = blobs(rgb, args.sat_min, args.val_min, args.min_px)
            # the camera sits on the head, level: food is on the floor, so only the lower part of the
            # picture can hold it (lights, walls and windows above the horizon are ignored)
            objs = [o for o in objs if o[1] >= args.horizon * Hh]
            vals = [brain.value(o[4]) for o in objs]

            if not taught:
                foods = [o for o in objs if o[5] in food_bins]
                foods.sort(key=lambda o: abs(o[0] / Ww - 0.5))     # the one straight ahead is the food shown to it
                if foods:
                    for _ in range(args.teach):
                        r = brain.step(foods[0][4], sugar=1.0)
                        dop_us += abs(r["dopamine_innate"])
                        brain.end_episode()
                    taught = True
                    event("taught", NAMES[foods[0][5]], brain.value(foods[0][4]), f"{args.teach} sugar trials")
                    continue

            floor = max(0.015, args.min_share * brain.v_peak)   # only chase what is worth nearly as much as food
            cands = [i for i, v in enumerate(vals) if v > floor] if t >= ignore_until else []
            target = max(cands, key=lambda i: vals[i]) if cands else None
            dna, turn, want, phase = None, 0.0, "up", "searching"
            arrived = False
            if target is not None:
                o = objs[target]
                frac = o[3] / Ww
                close = (t, o, frac)
                arrived = frac >= args.arrive
            elif close is not None and t - close[0] < 1.5 and close[2] > 0.6 * args.arrive and t >= ignore_until:
                arrived, target_o = True, close[1]   # it filled the view and slid under the nose
            if arrived:
                o = objs[target] if target is not None else close[1]
                is_food = o[5] in food_bins
                if is_food:
                    r = brain.step(o[4], sugar=1.0)
                    dop_us += abs(r["dopamine_innate"])
                    brain.end_episode()
                event("ate" if is_food else "reached", NAMES[o[5]], brain.value(o[4]), f"{t - t_run:.1f}s")
                if bot:
                    bot.skill("sit", wait=False)
                current, close, ignore_until = "sit", None, time.time() + 10.0
                phase = "eating"
                time.sleep(3.0)
                ctrl.reset()
                t_run = time.time()
            elif target is not None:
                o = objs[target]
                bearing = -math.radians((o[0] / Ww - 0.5) * args.fov) * args.turn_sign   # + = left
                oc = ctrl.step(bearing, dt, arousal=1.0)
                turn = math.degrees(oc.turn)
                if hasattr(oc, "dna02_left"):
                    dna = [float(oc.dna02_left), float(oc.dna02_right)]
                # calibrated on the head camera: the circuit gives ~5 deg/s of turn per degree off-centre, so
                # walk straight within ~14 deg, curve to ~45 deg, spin in place beyond that
                want = ("vtL" if turn > 0 else "vtR") if abs(turn) > 260 else ("wkL" if turn > 0 else "wkR") if abs(turn) > 75 else "wkF"
                last_side = "vtL" if bearing > 0 else "vtR"
                phase = "approaching"
            else:
                ctrl.step(None, dt, arousal=1.0)
                want = last_side if taught else "up"      # circle toward where it was last seen
            if not arrived and want in MOVES and current not in MOVES and t >= look_after:
                frac = close[2] if close and t - close[0] < 0.5 else 0.0
                if want == "wkF" and frac > 0.18:
                    want = "crF"
                dur = {"vtL": 0.4, "vtR": 0.4, "wkL": 0.7, "wkR": 0.7, "crF": 0.8}.get(want, 1.0)
                current, burst_until = want, t + dur
                if bot:
                    bot.skill(want, wait=False)

            im = Image.fromarray(rgb).resize((480, 360), Image.NEAREST)
            d = ImageDraw.Draw(im)
            k = 480 / Ww
            for i, o in enumerate(objs):
                col = "yellow" if i == target else "white"
                r_ = max(8, o[3] * k / 2)
                d.ellipse([o[0] * k - r_, o[1] * k - r_, o[0] * k + r_, o[1] * k + r_], outline=col, width=3)
                d.text((o[0] * k + r_ + 3, o[1] * k - 6), f"{NAMES[o[5]]} {vals[i]:.2f}", fill=col)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=80)
            page.jpeg = b.getvalue()
            page.state = {
                "state": phase, "brain": label + " · " + w.source, "learning": True, "fps": fps,
                "objs": [{"name": NAMES[o[5]], "value": float(v), "in_view": True, "target": i == target,
                          "bearing": -(o[0] / Ww - 0.5) * args.fov, "dist": 1.0 / max(o[3] / Ww, 1e-3) * 0.3}
                         for i, (o, v) in enumerate(zip(objs, vals))],
                "floor": floor, "kc_active": brain.k_active, "kc_total": int(brain.kc_pn.shape[0]),
                "dop_us": dop_us, "dop_self": dop_self,
                "target": (f"{NAMES[objs[target][5]]} (value {vals[target]:.2f})" if target is not None else None),
                "dna": dna, "turn": turn, "cmd": current, "events": events}
            print(f"\r{phase} cmd={current} objs={[(NAMES[o[5]], round(v, 2), round(o[3] / Ww, 2)) for o, v in zip(objs, vals)]}   ", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        if bot:
            bot.close()


if __name__ == "__main__":
    main()
