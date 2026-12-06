"""Mushroom-body forager: the self-rewarding fly brain decides WHAT to walk to, the fly's pursuit
circuit decides HOW to turn, on the real Bittle, seen by the overhead phone camera.

Each frame (as fast as the phone sends them):
  1. Overhead frame -> the dog (blue head tape, green tail tape) and every other coloured object
     (any saturated blob that is not blue/green and not on the dog). Each object = a 12-bin hue
     histogram, the same input format as the simulator (sim_arena.features).
  2. The dog's "eye": only objects in front of its nose (--fov) count as in view.
  3. SelfRewardBrain (self_reward.py, real FlyWire mushroom-body wiring) gives each a value.
     Things in view together are glanced at together (brain.see), so a valued thing teaches
     its neighbours through the MBON->DAN feedback. Sugar comes ONLY from reaching food
     (--food-bins, default red/orange fruit); nothing else ever gets sugar.
  4. Target = most valued object in view. Its bearing drives the connectome pursuit circuit
     (LC10a -> AOTU -> DNa02), whose turn output picks the gait. Nothing valued in view = search turn.

  uv run python ../forager/mb_forager.py                       # dry run, no dog
  uv run python ../forager/mb_forager.py --daemon --flip       # real dog through brain/dogd.py
  ... --cut         same brain with the MBON->DAN feedback removed (the ablation)
  ... --no-learn    test mode: values frozen, no sugar
  ... --load / --save brain.npz
Live view: http://localhost:8771/   (buttons: sugar, learning on/off, forget visits)
Events are appended to forager/mb_runs.csv.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import forager as F  # noqa: E402  (detector for the dog, Sensor, gait_for, grab, DaemonBot)
from self_reward import SelfRewardBrain, control, real_wiring, synthetic_wiring  # noqa: E402

MOVES = ("wkF", "wkL", "wkR", "vtL", "vtR", "crF")
N_BINS = 12
NAMES = ["red", "orange", "yellow", "lime", "green", "teal", "cyan", "sky", "blue", "violet", "magenta", "pink"]
TAPE_BINS = {3, 4, 5, 6, 7, 8}  # green and blue: reserved for the dog's tape
# Measured on the shiny brown hallway floor (2026-12-05): floor saturation <= ~120 and value ~120-180,
# the orange's saturation ~190-255 and value ~230. Only strongly coloured, bright things are objects.
SAT_MIN, VAL_MIN, MIN_PX = 180, 160, 5
F.COLOURS["tail"] = ([(38, 115)], 100, 60)   # the lime tail tape reads yellow-green (hue ~35-55) in this light


def find_objects(img: Image.Image, det: dict):
    """All saturated non-tape blobs away from the dog: [(x, y, npix, hist12, dominant bin)]."""
    small = img.resize((F.GW, F.GH), Image.BILINEAR)
    hsv = np.asarray(small.convert("HSV")).copy()
    hsv[: int(F.GH * F.ROI_TOP)] = 0
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    bins = np.round(h / 255.0 * N_BINS).astype(int) % N_BINS
    mask = (s >= SAT_MIN) & (v >= VAL_MIN) & ~np.isin(bins, list(TAPE_BINS))
    marks = [b for b in (det["head"], det["tail"]) if b]
    if marks:
        cx = sum(b[0] for b in marks) / len(marks)
        cy = sum(b[1] for b in marks) / len(marks)
        span = math.hypot(marks[0][0] - marks[-1][0], marks[0][1] - marks[-1][1])
        r = max(F.DOG_RADIUS, 0.9 * span) if len(marks) == 2 else 5.0
        yy, xx = np.mgrid[0:F.GH, 0:F.GW]
        mask &= (xx - cx) ** 2 + (yy - cy) ** 2 > r * r
    out, seen = [], np.zeros_like(mask)
    H, W = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, pts = [(y0, x0)], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy_, xx_ in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy_ < H and 0 <= xx_ < W and mask[yy_, xx_] and not seen[yy_, xx_]:
                    seen[yy_, xx_] = True
                    stack.append((yy_, xx_))
        if len(pts) < MIN_PX:
            continue
        a = np.array(pts)
        hist = np.bincount(bins[a[:, 0], a[:, 1]], minlength=N_BINS).astype(float)
        hist /= hist.sum()
        out.append((float(a[:, 1].mean()), float(a[:, 0].mean()), len(pts), hist, int(hist.argmax())))
    out.sort(key=lambda o: -o[2])
    return out[:6]


PAGE_HTML = r"""<!doctype html><html><head><meta charset=utf-8><title>Fly brain live</title>
<meta name=viewport content="width=device-width,initial-scale=1">
<style>
:root{--bg:#f4f3ef;--card:#fff;--ink:#1b1a18;--mute:#6d6a63;--line:#dcd9d1;--acc:#c2410c;--good:#15803d;--blue:#1d4ed8;--bar:#e7e4dc}
@media(prefers-color-scheme:dark){:root{--bg:#141412;--card:#1e1e1b;--ink:#eceae4;--mute:#9b978e;--line:#34322d;--acc:#fb923c;--good:#4ade80;--blue:#7aa2ff;--bar:#2b2a26}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.35 -apple-system,system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:12px;padding:12px;max-width:1400px;margin:0 auto}
@media(max-width:900px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-bottom:10px}
h2{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute);margin:0 0 6px;font-weight:600}
img{width:100%;border-radius:8px;display:block}
.big{font-size:22px;font-weight:700}.mute{color:var(--mute)}
.row{display:grid;grid-template-columns:90px 1fr 52px;gap:8px;align-items:center;margin:3px 0;font-variant-numeric:tabular-nums}
.track{background:var(--bar);height:14px;border-radius:7px;position:relative;overflow:hidden}
.fill{height:100%;border-radius:7px;background:var(--mute)}.fill.t{background:var(--acc)}.fill.g{background:var(--good)}.fill.b{background:var(--blue)}
.thr{position:absolute;top:0;bottom:0;width:2px;background:var(--ink);opacity:.5}
.step{display:flex;gap:8px;align-items:baseline}.n{color:var(--mute);font-weight:700;width:16px}
button{font:inherit;padding:7px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer}
#log{font:12px ui-monospace,monospace;color:var(--mute);white-space:pre-wrap;max-height:120px;overflow:auto}
.state{display:inline-block;padding:2px 10px;border-radius:99px;background:var(--acc);color:#fff;font-weight:700}
</style></head><body><main>
<div>
 <div class=card><img id=i><div style="margin-top:8px"><span class=state id=state>…</span> <span class=mute id=sub></span></div></div>
 <div class=card><h2>Events</h2><div id=log></div></div>
 <div class=card><button onclick="p('sugar')">give sugar now</button> <button onclick="p('learn')">learning on/off</button> <button onclick="p('forget')">forget visits</button></div>
</div>
<div>
 <div class=card><h2>1 · Eye — what is in front of the dog's nose</h2><div id=eye></div></div>
 <div class=card><h2>2 · Mushroom body — how much is each thing worth</h2><div id=vals></div><div class=mute id=kc></div></div>
 <div class=card><h2>3 · Dopamine — where its reward came from</h2><div id=dop></div></div>
 <div class=card><h2>4 · Decision — what to go for</h2><div class=big id=target>–</div></div>
 <div class=card><h2>5 · Pursuit circuit — the fly's steering neurons</h2><div id=pur></div></div>
 <div class=card><h2>6 · Legs — command sent to the dog</h2><div class=big id=gait>–</div></div>
</div></main><script>
const $=id=>document.getElementById(id),p=x=>fetch('/'+x,{method:'POST'});
const G={wkF:'walk straight',wkL:'curve left',wkR:'curve right',vtL:'spin left',vtR:'spin right',up:'stand',sit:'sit (eating)',balance:'stand still',rest:'rest'};
function bar(l,v,max,cls,thr,txt){const w=Math.max(0,Math.min(100,100*v/max));return `<div class=row><div>${l}</div><div class=track><div class="fill ${cls}" style="width:${w}%"></div>${thr!=null?`<div class=thr style="left:${100*thr/max}%"></div>`:''}</div><div>${txt??v.toFixed(2)}</div></div>`}
async function tick(){try{const s=await (await fetch('/state')).json();
 $('i').src='/view.jpg?'+Date.now();$('state').textContent=s.state;$('sub').textContent=s.brain+' · learning '+(s.learning?'ON':'off')+' · '+s.fps.toFixed(1)+' pictures/s';
 $('eye').innerHTML=s.objs.length?s.objs.map(o=>`<div class=step><span class=n>${o.in_view?'●':'○'}</span><span><b>${o.name}</b> <span class=mute>${o.bearing==null?'':(o.bearing>0?'left ':'right ')+Math.abs(o.bearing).toFixed(0)+'°, '+o.dist.toFixed(1)+' body-lengths'} ${o.in_view?'':'(outside its view)'}</span></span></div>`).join(''):'<span class=mute>nothing coloured on the floor</span>';
 const mx=Math.max(0.6,...s.objs.map(o=>o.value));
 $('vals').innerHTML=s.objs.length?s.objs.map(o=>bar(o.name,o.value,mx,o.target?'t':'',s.floor)).join(''):'<span class=mute>–</span>';
 $('kc').textContent=`${s.kc_active} of ${s.kc_total} Kenyon cells fire per object · line = minimum value worth chasing`;
 const tot=Math.max(1e-9,s.dop_us+s.dop_self);
 $('dop').innerHTML=bar('from sugar',s.dop_us,tot,'g',null,(100*s.dop_us/tot).toFixed(0)+'%')+bar('from itself',s.dop_self,tot,'b',null,(100*s.dop_self/tot).toFixed(0)+'%');
 $('target').textContent=s.target||'nothing valued in view';
 $('pur').innerHTML=s.dna?bar('DNa02 left',s.dna[0],Math.max(1.2,s.dna[0],s.dna[1]),'b')+bar('DNa02 right',s.dna[1],Math.max(1.2,s.dna[0],s.dna[1]),'b')+`<div class=mute>turn asked for: <b>${s.turn>0?'left':'right'} ${Math.abs(s.turn).toFixed(0)}°/s</b></div>`:'<span class=mute>idle (no target)</span>';
 $('gait').textContent=G[s.cmd]||s.cmd;$('log').textContent=s.events.join('\n');
}catch(e){$('state').textContent='waiting for the loop…'}setTimeout(tick,250)}tick();
</script></body></html>"""


class EyeFinder:
    """Pretrained eyes (eyes.py, frozen MobileNetV3-Small): WHERE = eyes.Proposer object masks against
    an empty-floor snapshot (colour-independent), WHAT = the CNN embedding mapped onto the 685 PNs.
    Returns the same tuples as find_objects, with a 685-long brain input instead of the 12-bin histogram.
    The dominant hue of the masked pixels is kept only as a display name and as the innate "taste"."""

    def __init__(self):
        from eyes import Eyes, Proposer

        self.eyes = Eyes(size=160)
        self.prop = Proposer(res=(320, 240), tol=24, min_frac=0.0006, max_frac=0.08, k=8, pad=0.25)
        self.P = self.eyes.P
        self.ms = 0.0
        self.last = []   # [(proposal, x, y)] of the last frame

    def set_background(self, img: Image.Image):
        self.prop.set_background(np.asarray(img.convert("RGB").resize((320, 240))))

    def make_empty_floor(self, img: Image.Image, det: dict, blobs) -> Image.Image:
        """No empty-floor snapshot: paint the dog and the coloured objects out of this frame (OpenCV
        inpainting from the surrounding carpet) and use that as the empty scene."""
        import cv2

        rgb = np.asarray(img.convert("RGB").resize((320, 240))).copy()
        m = np.zeros((240, 320), np.uint8)
        marks = [b for b in (det["head"], det["tail"]) if b]
        if marks:
            cx = sum(b[0] for b in marks) / len(marks) * 2
            cy = sum(b[1] for b in marks) / len(marks) * 2
            span = math.hypot(marks[0][0] - marks[-1][0], marks[0][1] - marks[-1][1]) * 2
            cv2.circle(m, (int(cx), int(cy)), int(max(2 * F.DOG_RADIUS, 1.25 * span)), 255, -1)
        for o in blobs:
            cv2.circle(m, (int(o[0] * 2), int(o[1] * 2)), int(6 + 1.6 * math.sqrt(o[2]) * 2), 255, -1)
        out = Image.fromarray(cv2.inpaint(rgb, m, 7, cv2.INPAINT_TELEA))
        self.set_background(out)
        return out

    def photo_views(self, img: Image.Image, det: dict, near_xy, n: int, rng):
        """The proposal nearest to near_xy (grid px) -> n varied 'photos' of it (shift, zoom, mirror,
        brightness), each mapped to the brain's input. Returns (X (n, P), list of PIL crops)."""
        self(img, det)
        if not self.last:
            return np.zeros((0, self.P)), []
        p, _, _ = min(self.last, key=lambda q: (q[1] - near_xy[0]) ** 2 + (q[2] - near_xy[1]) ** 2)
        base = Image.fromarray(p["crop"])
        w, h = base.size
        crops = []
        for i in range(n):
            z = rng.uniform(0.8, 1.3)
            im = base.resize((max(8, int(w * z)), max(8, int(h * z))), Image.BILINEAR)
            canvas = Image.new("RGB", (int(w * 1.3) + 1, int(h * 1.3) + 1), (124, 124, 124))
            ox = rng.randint(0, max(0, canvas.size[0] - im.size[0]))
            oy = rng.randint(0, max(0, canvas.size[1] - im.size[1]))
            canvas.paste(im, (ox, oy))
            if rng.random() < 0.5:
                canvas = canvas.transpose(Image.FLIP_LEFT_RIGHT)
            a = np.clip(np.asarray(canvas, float) * rng.uniform(0.8, 1.2), 0, 255).astype(np.uint8)
            crops.append(Image.fromarray(a))
        Z = self.eyes.embed([np.asarray(c) for c in crops])
        return self.eyes.to_pn(Z), crops

    def __call__(self, img: Image.Image, det: dict):
        t0 = time.perf_counter()
        rgb = np.asarray(img.convert("RGB").resize((320, 240)))
        props, _ = self.prop(rgb, "bgsub")
        marks = [b for b in (det["head"], det["tail"]) if b]
        r = cx = cy = None
        if marks:
            cx = sum(b[0] for b in marks) / len(marks)
            cy = sum(b[1] for b in marks) / len(marks)
            span = math.hypot(marks[0][0] - marks[-1][0], marks[0][1] - marks[-1][1])
            r = max(6.0, 0.6 * span)   # the body between the tapes only: food next to the nose must stay visible
        keep = []
        for p in props:
            bx, by, bw, bh = p["box"]
            x, y = (bx + bw / 2) / 2.0, (by + bh / 2) / 2.0          # 320x240 -> 160x120 grid
            if y < F.GH * F.ROI_TOP:
                continue
            if r is not None and (x - cx) ** 2 + (y - cy) ** 2 <= r * r:   # the dog itself
                continue
            # a blob whose box contains the head or tail tape IS the dog (its tail tape is often hidden)
            if any(bx - 6 <= 2 * mk[0] <= bx + bw + 6 and by - 6 <= 2 * mk[1] <= by + bh + 6 for mk in marks):
                continue
            keep.append((p, x, y))
        self.last = keep
        if not keep:
            self.ms = (time.perf_counter() - t0) * 1e3
            return []
        Z = self.eyes.embed([p["crop"] for p, _, _ in keep])
        X = self.eyes.to_pn(Z)
        out = []
        for (p, x, y), feat in zip(keep, X):
            hsv = np.asarray(Image.fromarray(p["crop_raw"]).convert("HSV"))
            m = p["mask"] & (hsv[..., 1] >= 90)
            hues = hsv[..., 0][m] if m.sum() >= 4 else hsv[..., 0][p["mask"]]
            b = int(np.bincount(np.round(hues / 255.0 * N_BINS).astype(int) % N_BINS, minlength=N_BINS).argmax()) if hues.size else 0
            out.append((x, y, int(p["area_frac"] * F.GW * F.GH), np.asarray(feat, float), b))
        self.ms = (time.perf_counter() - t0) * 1e3
        return out


class Page:
    """Live view + three buttons."""

    def __init__(self, port=8771):
        self.jpeg, self.text = b"", ""
        self.sugar_now = False
        self.learning = True
        self.forget = False
        self.grab_bg = False
        self.state = {}
        page = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _ok(self, body, ct):
                self.send_response(200)
                self.send_header("Content-Type", ct)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if "sugar" in self.path:
                    page.sugar_now = True
                elif "learn" in self.path:
                    page.learning = not page.learning
                elif "forget" in self.path:
                    page.forget = True
                elif "background" in self.path:
                    page.grab_bg = True
                self._ok(b"ok", "text/plain")

            def do_GET(self):
                if self.path.startswith("/view.jpg"):
                    self._ok(page.jpeg, "image/jpeg")
                elif self.path.startswith("/text"):
                    self._ok(page.text.encode(), "text/plain")
                elif self.path.startswith("/state"):
                    import json

                    self._ok(json.dumps(page.state).encode(), "application/json")
                else:
                    self._ok(PAGE_HTML.encode(), "text/html")

        srv = ThreadingHTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    arena = None  # (x0, y0, x1, y1) on the grid

    def show(self, img, det, sensor, objs, vals, target, text):
        im = img.resize((480, 360)).copy()
        d = ImageDraw.Draw(im)
        k = 480 / F.GW
        if self.arena:
            x0, y0, x1, y1 = (v * k for v in self.arena)
            d.rectangle([x0, y0, x1, y1], outline="red", width=2)
        for name, col in (("head", "deepskyblue"), ("tail", "lime")):
            if det[name]:
                x, y = det[name][0] * k, det[name][1] * k
                d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=col, width=3)
        if det["head"] and sensor.heading:
            x, y = det["head"][0] * k, det["head"][1] * k
            d.line([x, y, x + 50 * sensor.heading[0], y - 50 * sensor.heading[1]], fill="white", width=3)
        for i, o in enumerate(objs):
            x, y = o[0] * k, o[1] * k
            col = "yellow" if i == target else "white"
            d.ellipse([x - 11, y - 11, x + 11, y + 11], outline=col, width=4 if i == target else 2)
            d.text((x + 13, y - 8), f"{NAMES[o[4]]} {vals[i]:.2f}", fill=col)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=78)
        self.jpeg, self.text = b.getvalue(), text


def grab_new():
    """Newest phone picture and a signature of its JPEG bytes. A new capture always has different bytes,
    even of a perfectly still scene, so an unchanged signature means the phone sent nothing new."""
    import urllib.request

    try:
        with urllib.request.urlopen(F.FRAME_URL, timeout=1.0, context=F._SSL) as r:
            raw = r.read()
        return Image.open(io.BytesIO(raw)).convert("RGB"), hash(raw)
    except Exception:
        return None, None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--daemon", action="store_true", help="drive the real dog through brain/dogd.py")
    ap.add_argument("--flip", action="store_true")
    ap.add_argument("--controller", default="connectome", help="pursuit controller (connectome, rewired, proportional, ...)")
    ap.add_argument("--cut", action="store_true", help="mushroom body with the MBON->DAN feedback removed")
    ap.add_argument("--synthetic", action="store_true", help="synthetic wiring instead of FlyWire")
    ap.add_argument("--food-bins", default="0,1", help="hue bins that give sugar when reached (0 red, 1 orange)")
    ap.add_argument("--teach", type=int, default=5, help="sugar trials on the food at the start (0 = none)")
    ap.add_argument("--no-learn", action="store_true", help="test mode: no learning, no sugar")
    ap.add_argument("--fov", type=float, default=75.0, help="half field of view of the dog's eye, degrees")
    ap.add_argument("--reach", type=float, default=0.9, help="arrived when the head is this many body lengths away")
    ap.add_argument("--hold", type=float, default=1.4, help="min seconds a gait runs (about one step cycle)")
    ap.add_argument("--smooth", type=float, default=0.0, help="bearing smoothing (0 = none; the dog stands still when it looks)")
    ap.add_argument("--look", type=float, default=0.7, help="seconds to stand after each burst before trusting a picture")
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--load")
    ap.add_argument("--save", default=str(HERE / "mb_brain.npz"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arena", default="0.08,0.38,0.92,0.95",
                    help="allowed box as fractions of the picture: left,top,right,bottom. Outside it the dog "
                         "turns back toward the middle (a fixed reflex, like the simulator's wall bump)")
    ap.add_argument("--roi-top", type=float, default=None, help="ignore this top fraction of the picture (walls, windows)")
    ap.add_argument("--eyes", choices=["color", "pretrained"], default="color",
                    help="pretrained = eyes.py CNN finds and describes objects (needs an empty-floor snapshot)")
    ap.add_argument("--background", help="image of the empty floor for --eyes pretrained (else: page button)")
    args = ap.parse_args()

    if args.roi_top is not None:
        F.ROI_TOP = args.roi_top
    w = synthetic_wiring() if args.synthetic else real_wiring()
    if args.cut:
        w = control(w, "no_feedback")
    finder = None
    if args.eyes == "pretrained":
        finder = EyeFinder()
        brain = SelfRewardBrain(w, finder.P, seed=args.seed)
        brain.feat_to_pn = np.arange(finder.P)   # PN i <- eyes feature i (as live_demo / real_body)
        if args.background:
            finder.set_background(Image.open(args.background))
    else:
        brain = SelfRewardBrain(w, N_BINS, seed=args.seed)
    brain.usage_rate = 0.5  # roam_sim.BRAIN_KW
    if args.load:
        z = np.load(args.load)
        brain.G[:], brain.usage[:], brain.v_peak = z["G"], z["usage"], float(z["v_peak"])
    food_bins = {int(b) for b in args.food_bins.split(",")}
    label = ("cut" if args.cut else "fly") + ("" if args.controller == "connectome" else "+" + args.controller)
    label += "/eyes" if args.eyes == "pretrained" else ""
    rng = random.Random(args.seed)

    ctrl = F.make_controller(args.controller)
    ctrl.reset()
    sensor, page = F.Sensor(), Page()
    fa = [float(v) for v in args.arena.split(",")]
    arena = (fa[0] * F.GW, fa[1] * F.GH, fa[2] * F.GW, fa[3] * F.GH)
    page.arena = arena
    returning = False
    page.learning = not args.no_learn
    bot = None
    if args.daemon:
        bot = F.DaemonBot()
        bot.stand()
    log = (HERE / "mb_runs.csv").open("a", newline="")
    out = csv.writer(log)

    def event(kind, name="", value=0.0, extra=""):
        out.writerow([time.strftime("%H:%M:%S"), label, kind, name, f"{value:.3f}", extra])
        events.insert(0, f"{time.strftime('%H:%M:%S')}  {kind} {name}  {extra}")
        del events[12:]
        log.flush()
        print(f"\n[{time.strftime('%H:%M:%S')}] {kind} {name} value={value:.3f} {extra}", flush=True)

    print(f"wiring={w.source} brain={label} dog={'yes' if bot else 'DRY RUN'}  view: http://localhost:8771/")
    current, last_change, t_prev = "up", 0.0, time.time()
    taught = args.teach == 0 or args.no_learn or bool(args.load)
    visited = {}          # dominant bin -> time until which it is ignored (inhibition of return)
    near_since, near_bin = None, None
    last_view, last_glance, t_run = None, 0.0, time.time()
    dop_self = dop_us = 0.0
    b_smooth, b_target, search_t0 = None, None, None
    memory = None   # (time, object) of the last target seen
    events, fps, dna, turn_now, phase = [], 0.0, None, 0.0, "starting"
    last_sig, t_fresh = None, time.time()
    close = None   # (time, object, distance) of the target when last seen
    burst_until, look_after = 0.0, 0.0
    try:
        t_end = time.time() + args.duration
        while time.time() < t_end:
            if current in MOVES and time.time() >= burst_until:
                # step-and-look: every move is a short burst, then the dog stands until a picture taken
                # AFTER it stopped has arrived, so a slow camera cannot make it overshoot
                if bot:
                    bot.skill("up", wait=False)
                current, look_after = "up", time.time() + args.look
            img, sig = grab_new()
            t = time.time()
            dt, t_prev = max(t - t_prev, 1e-3), t
            if img is None:
                time.sleep(0.1)
                continue
            if sig == last_sig:
                # the same picture again: the phone has not sent a new one
                if t - t_fresh > 1.5:
                    if current != "up" and bot:
                        bot.skill("up", wait=False)
                    current = "up"
                    page.state = dict(page.state or {}, state="camera frozen — phone is not sending pictures",
                                      cmd="up", fps=0.0)
                time.sleep(0.05)
                continue
            fps = 0.8 * fps + 0.2 / max(t - t_fresh, 1e-3)
            last_sig, t_fresh = sig, t
            dna = None
            deciding = current not in MOVES and t >= look_after
            if args.flip:
                img = img.rotate(180)
            det = F.detect(img)
            det["food"] = None
            sensor.update(det, t)
            if page.grab_bg and finder is not None:
                finder.set_background(img)
                img.save(HERE / "empty_floor.jpg")
                page.grab_bg = False
                event("background", "empty floor grabbed")
            if finder is not None and finder.prop.bg is None and det["head"]:
                finder.make_empty_floor(img, det, find_objects(img, det)).save(HERE / "empty_floor.jpg")
                event("background", "empty floor made by painting out the dog and objects")
            if finder is not None and not taught and finder.prop.bg is not None:
                foods = [o for o in find_objects(img, det) if o[4] in food_bins]   # innate: what food looks like
                if foods:
                    X, crops = finder.photo_views(img, det, (foods[0][0], foods[0][1]), max(args.teach, 1) * 4, rng)
                    for x in X:
                        r = brain.step(x, sugar=1.0)
                        dop_us += abs(r["dopamine_innate"])
                        brain.end_episode()
                    if crops:
                        sheet = Image.new("RGB", (5 * 100, ((len(crops) + 4) // 5) * 100), (30, 30, 30))
                        for i, c in enumerate(crops):
                            sheet.paste(c.resize((96, 96), Image.BILINEAR), (i % 5 * 100 + 2, i // 5 * 100 + 2))
                        sheet.save(HERE / "teach_photos.jpg")
                        taught = True
                        event("taught", NAMES[foods[0][4]], float(np.mean([brain.value(x) for x in X])),
                              f"{len(X)} photos of the food, each with sugar (teach_photos.jpg)")
                    continue
            if finder is None:
                objs = find_objects(img, det)
            elif finder.prop.bg is None:
                objs = []
            else:
                objs = finder(img, det)
            vals = [brain.value(o[3]) for o in objs]
            if page.forget:
                visited.clear()
                page.forget = False

            # ---- reward training: sugar trials on the food it can see (like the apple photos)
            if not taught and finder is None:
                foods = [o for o in objs if o[4] in food_bins]
                if foods:
                    for _ in range(args.teach):
                        r = brain.step(foods[0][3], sugar=1.0)
                        dop_us += abs(r["dopamine_innate"])
                        brain.end_episode()
                    taught = True
                    event("taught", NAMES[foods[0][4]], brain.value(foods[0][3]), f"{args.teach} sugar trials")
                    continue

            # ---- the dog's eye: bearing / distance of each object from its nose
            geo = []
            if det["head"] and sensor.heading:
                hx, hy = det["head"][0], -det["head"][1]
                a_head = math.atan2(sensor.heading[1], sensor.heading[0])
                for o in objs:
                    fx, fy = o[0] - hx, -o[1] - hy
                    bearing = (math.atan2(fy, fx) - a_head + math.pi) % (2 * math.pi) - math.pi
                    geo.append((bearing, math.hypot(fx, fy) / max(sensor.body_px, 1.0)))
            in_view = [i for i, g in enumerate(geo) if abs(math.degrees(g[0])) <= args.fov]

            # ---- arrival: sugar only for food
            target, status, want = None, "", "balance"
            floor = max(0.015, 0.05 * brain.v_peak)
            cands = [i for i in in_view if vals[i] > floor and visited.get(objs[i][4], 0) < t]
            if cands:
                target = max(cands, key=lambda i: vals[i])
                memory = (t, objs[target])
            elif memory and t - memory[0] < 2.5 and det["head"] and sensor.heading and visited.get(memory[1][4], 0) < t:
                # the eyes lost it for a moment (blur, the dog's own body in the way): it is still there
                o_ = memory[1]
                objs = objs + [o_]
                vals = vals + [brain.value(o_[3])]
                fx, fy = o_[0] - det["head"][0], -o_[1] + det["head"][1]
                a_head = math.atan2(sensor.heading[1], sensor.heading[0])
                geo = geo + [((math.atan2(fy, fx) - a_head + math.pi) % (2 * math.pi) - math.pi,
                              math.hypot(fx, fy) / max(sensor.body_px, 1.0))]
                target = len(objs) - 1
            sugar = 0.0
            if page.sugar_now and in_view:
                page.sugar_now = False
                i = min(in_view, key=lambda i: geo[i][1])
                if page.learning:
                    r = brain.step(objs[i][3], sugar=1.0)
                    dop_us += abs(r["dopamine_innate"])
                    brain.end_episode()
                    event("sugar_by_hand", NAMES[objs[i][4]], brain.value(objs[i][3]))
            if target is not None:
                close = (t, objs[target], geo[target][1])
            covered = (target is None and close is not None and t - close[0] < 2.0 and close[2] < 1.9
                       and not any(o[4] == close[1][4] for o in objs))
            if covered:   # it was right at the nose and is now hidden by the dog's own body: it is there
                objs, vals, geo = objs + [close[1]], vals + [brain.value(close[1][3])], geo + [(0.0, 0.0)]
                target = len(objs) - 1
                near_since, near_bin = t - 10.0, close[1][4]
            if target is not None and geo[target][1] < args.reach:
                b = objs[target][4]
                if near_bin != b:
                    near_since, near_bin = t, b
                if t - near_since >= 0.4:
                    is_food = b in food_bins
                    if is_food and page.learning:
                        others = [objs[i][3] for i in in_view if i != target]
                        brain.see(others)                       # glance at the rest first, no sugar
                        r = brain.step(objs[target][3], sugar=1.0)
                        dop_us += abs(r["dopamine_innate"])
                        brain.end_episode()
                    event("ate" if is_food else "reached", NAMES[b], vals[target], f"{t - t_run:.1f}s")
                    visited[b] = t + (25.0 if not is_food else 12.0)
                    if bot:
                        bot.skill("sit" if is_food else "up", wait=False)
                    current, near_since, near_bin = "sit", None, None
                    memory = close = None
                    page.show(img, det, sensor, objs, vals, target, f"[{label}] {'ATE' if is_food else 'REACHED'} {NAMES[b]}")
                    time.sleep(4.0)
                    ctrl.reset()
                    t_run = t_prev = time.time()
                    last_view = None
                    continue
            else:
                near_since, near_bin = None, None

            # ---- learning: things in view together are glanced at together
            view_key = tuple(sorted(objs[i][4] for i in in_view))
            if page.learning and in_view and (view_key != last_view or (len(in_view) > 1 and t - last_glance > 2.5)):
                views = [objs[i][3] for i in in_view]
                rng.shuffle(views)
                for r in brain.see(views):
                    dop_self += abs(r["dopamine_self"])
                brain.end_episode()
                last_view, last_glance = view_key, t
            if not in_view:
                last_view = None

            # ---- steering: the pursuit circuit turns toward the most valued thing in view
            if det["head"] and not sensor.heading:
                # head seen but no tail tape: walk a few steps so the heading shows from the head's motion
                ctrl.step(None, dt, arousal=1.0)
                want = "wkF"
                status = "head seen, tail tape hidden -> a few steps forward to find which way it faces"
            elif not det["head"]:
                ctrl.step(None, dt, arousal=1.0)
                status = "dog not seen (the blue head tape must be visible to the phone)"
            elif finder is not None and finder.prop.bg is None:
                ctrl.step(None, dt, arousal=1.0)
                status = "pretrained eyes: clear the floor (no dog, no objects) and press 'grab EMPTY floor'"
            elif (returning := (lambda hx_, hy_, m: not (arena[0] + m <= hx_ <= arena[2] - m and arena[1] + m <= hy_ <= arena[3] - m))(
                    det["head"][0], det["head"][1], 6.0 if returning else 0.0)):
                # boundary reflex: outside the box (or not yet 6 px back inside) -> steer to the middle
                mx, my = (arena[0] + arena[2]) / 2, (arena[1] + arena[3]) / 2
                a_head = math.atan2(sensor.heading[1], sensor.heading[0])
                bb = (math.atan2(-(my - det["head"][1]), mx - det["head"][0]) - a_head + math.pi) % (2 * math.pi) - math.pi
                o = ctrl.step(bb, dt, arousal=1.0)
                turn = math.degrees(o.turn)
                want = ("vtL" if turn > 0 else "vtR") if abs(turn) > 330 else ("wkL" if turn > 0 else "wkR") if abs(turn) > 110 else "wkF"
                b_smooth = b_target = search_t0 = None
                target = None
                status = f"edge of the box -> back to the middle (bearing {math.degrees(bb):+.0f}deg) -> {want}"
            elif target is None:
                ctrl.step(None, dt, arousal=1.0)
                b_smooth = b_target = None
                # nothing valued in view: search in bursts (turn 1.6 s, stand 1.2 s so the slow camera catches up)
                search_t0 = search_t0 or t
                want = "vtL"
                status = "nothing valued in view -> search turn"
            else:
                search_t0 = None
                tb = objs[target][4]
                raw = geo[target][0]
                if b_smooth is None or b_target != tb or args.smooth <= 0:
                    b_smooth, b_target = raw, tb
                else:   # smooth on the circle: walking sways the body and the camera is slow
                    d = (raw - b_smooth + math.pi) % (2 * math.pi) - math.pi
                    b_smooth += (1 - args.smooth) * d
                o = ctrl.step(b_smooth, dt, arousal=1.0)
                turn = math.degrees(o.turn)
                turn_now = turn
                if hasattr(o, "dna02_left"):
                    dna = [float(o.dna02_left), float(o.dna02_right)]
                # the circuit's turn output picks the gait; wider bands than forager.gait_for so the dog
                # walks straight when roughly lined up instead of flipping between gaits
                if abs(turn) > 330:
                    want = "vtL" if turn > 0 else "vtR"
                elif abs(turn) > 110:
                    want = "wkL" if turn > 0 else "wkR"
                else:
                    want = "wkF"
                status = (f"target {NAMES[objs[target][4]]} value={vals[target]:.3f} bearing={math.degrees(geo[target][0]):+.0f}deg "
                          f"dist={geo[target][1]:.1f} turn={turn:+.0f}deg/s -> {want}")
            if want in MOVES:
                if current not in MOVES and t >= look_after:
                    d_t = geo[target][1] if target is not None and target < len(geo) else 9.0
                    if want == "wkF" and d_t < 2.2:
                        want = "crF"                      # close: crawl the last stretch
                    dur = {"vtL": 0.55, "vtR": 0.55, "wkL": 0.8, "wkR": 0.8, "crF": 0.9}.get(want, 1.3 if d_t > 3.5 else 1.0)
                    current, last_change, burst_until = want, t, t + dur
                    if bot:
                        bot.skill(want, wait=False)
            elif want != current and current not in MOVES:
                current, last_change = want, t
                if bot:
                    bot.skill(want, wait=False)
            phase = ("can't see the dog" if not det["head"] else "finding which way it faces" if not sensor.heading
                     else "back from the edge" if status.startswith("edge") else "searching" if target is None else "approaching")
            page.state = {
                "state": phase, "brain": label + " · " + w.source, "learning": page.learning, "fps": fps,
                "objs": [{"name": NAMES[o[4]], "value": float(v), "in_view": i in in_view, "target": i == target,
                          "bearing": (math.degrees(geo[i][0]) if i < len(geo) else None),
                          "dist": (geo[i][1] if i < len(geo) else None)} for i, (o, v) in enumerate(zip(objs, vals))],
                "floor": floor, "kc_active": brain.k_active, "kc_total": int(brain.kc_pn.shape[0]),
                "dop_us": dop_us, "dop_self": dop_self,
                "target": (f"{NAMES[objs[target][4]]} (value {vals[target]:.2f})" if target is not None else None),
                "dna": dna, "turn": turn_now, "cmd": current, "events": events}
            share = dop_self / max(dop_self + dop_us, 1e-9)
            vline = "  ".join(f"{NAMES[o[4]]}={v:.3f}{'*' if i in in_view else ''}" for i, (o, v) in enumerate(zip(objs, vals)))
            page.show(img, det, sensor, objs, vals, target,
                      f"[{label}] learning={'ON' if page.learning else 'off'} cmd={current}\n{status}\n"
                      f"values (* = in the dog's view): {vline}\ndopamine from itself: {100 * share:.0f}%")
            print(f"\r{status:<120}", end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        np.savez(args.save, G=brain.G, usage=brain.usage, v_peak=brain.v_peak)
        print(f"\nbrain saved to {args.save}")
        if bot:
            bot.close()


if __name__ == "__main__":
    main()
