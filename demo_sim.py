"""Visual replay of the self-rewarding robot-dog demo.

Runs sim_arena.run_protocol twice with the same seed (normal wiring and the
"no_feedback" control), records every event, prints a plain-text summary of the
six demo steps and writes ONE self-contained HTML file (no network, no external files).

    python3 demo_sim.py                    # -> demo_replay.html
    python3 demo_sim.py --seed 3 --real --out my_replay.html
"""

from __future__ import annotations

import argparse
import base64
import json

import numpy as np

from self_reward import MBWiring, control, synthetic_wiring
from sim_arena import COLOURS, run_protocol

NAMES = list(COLOURS)
MAX_TEST_FRAMES = 40   # a test segment is shown with at most this many steps (long searches are subsampled)
START_HOLD = 8         # ticks to hold on the "knows nothing" frame
END_HOLD = 20          # ticks to hold on the final result frame
THR_FRAC = 0.25        # "valued" = value above this fraction of the apple's final value (self-reward run)


# --------------------------------------------------------------------------- recording
def record(wiring, seed):
    ev = []
    out = run_protocol(wiring, seed=seed, on_event=ev.append)
    return ev, out


def img_b64(img):
    a = np.clip(np.round(np.asarray(img) * 255), 0, 255).astype(np.uint8)
    return base64.b64encode(a.tobytes()).decode("ascii"), a.shape


def build_run(label, ev, out):
    """Turn the raw event list into JSON-friendly frames. Returns (run dict, segments info)."""
    imgs, shape = [], None
    vec = lambda d: [round(float(d[n]), 5) for n in NAMES]
    before = next(e for e in ev if e["kind"] == "values" and e["when"] == "before")
    after = next(e for e in ev if e["kind"] == "values" and e["when"] == "after")
    cur = vec(before["values"])
    hr = 0
    dop = []          # per look: [innate, self]
    train, tests = [], {"card_vs_cup": [], "box_vs_cup": []}
    last_img = None
    for e in ev:
        k = e["kind"]
        if k == "look":
            b, shape = img_b64(e["img"])
            imgs.append(b)
            last_img = len(imgs) - 1
            hr += int(e["sugar"] > 0)
            r = e["result"]
            dop.append([round(float(r.get("dopamine_innate", 0.0)), 5),
                        round(float(r.get("dopamine_self", 0.0)), 5)])
            train.append({"k": "l", "ph": e["phase"], "nm": e["name"], "su": int(e["sugar"] > 0),
                          "im": last_img, "li": len(dop), "v": cur, "hr": hr})
        elif k == "end":
            cur = vec(e["values"])
            train.append({"k": "e", "ph": e["phase"], "nm": "", "su": 0, "im": last_img,
                          "li": len(dop), "v": cur, "hr": hr})
        elif k == "move":
            b, shape = img_b64(e["img"])
            imgs.append(b)
            x, y, h = e["pose"]
            tests[e["test"]].append({
                "k": "m", "ph": "card" if e["test"] == "card_vs_cup" else "box", "nm": "",
                "su": 0, "im": len(imgs) - 1, "li": len(dop), "v": vec(after["values"]), "hr": hr,
                "cmd": e["cmd"], "pose": [round(x, 4), round(y, 4), round(h, 4)],
                "ob": [[n, round(ox, 4), round(oy, 4)] for n, ox, oy in e["objects"]]})
    run = {"label": label, "imgs": imgs, "dop": dop, "train": train, "tests": tests,
           "before": vec(before["values"]), "after": vec(after["values"]),
           "card": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["card_test"].items()},
           "box": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["box_test"].items()},
           "humanRewards": hr}
    return run, shape


def resample(frames, n):
    """n frames from a list, keeping first and last (subsample or stretch)."""
    if len(frames) == n:
        return list(frames)
    idx = np.round(np.linspace(0, len(frames) - 1, n)).astype(int)
    return [dict(frames[i]) for i in idx]


def align(runs):
    """Give both runs the same number of frames with matching phases (one shared timeline)."""
    n_train = {len(r["train"]) for r in runs}
    assert len(n_train) == 1, "runs differ in training length"
    seg_len = {}
    for t in ("card_vs_cup", "box_vs_cup"):
        seg_len[t] = min(max(len(r["tests"][t]) for r in runs), MAX_TEST_FRAMES)
    for r in runs:
        frames = []
        first = r["train"][0]
        frames += [dict(first, k="s", ph="start", nm="", su=0, hr=0, li=0, v=r["before"])
                   for _ in range(START_HOLD)]
        frames += r["train"]
        for t in ("card_vs_cup", "box_vs_cup"):
            frames += resample(r["tests"][t], seg_len[t])
        last = dict(frames[-1], ph="done", k="r")
        frames += [dict(last) for _ in range(END_HOLD)]
        r["frames"] = frames
        del r["train"], r["tests"]
    assert len({len(r["frames"]) for r in runs}) == 1


# --------------------------------------------------------------------------- summary
def fmt_vals(v):
    return "  ".join(f"{n}={x:.3f}" for n, x in zip(NAMES, v))


def summary(on, off, thr):
    def yn(b):
        return "yes" if b else "no"
    lines = []
    for r in (on, off):
        lines.append(f"[{r['label']}]")
        lines.append(f"  step 1  values before : {fmt_vals(r['before'])}")
        lines.append(f"  step 2  human rewards given (apple + sugar): {r['humanRewards']}")
        lines.append(f"  step 3/4 values after  : {fmt_vals(r['after'])}")
        n = sum(1 for x in r["after"] if x > thr)
        lines.append(f"          things valued (> {thr:.3f}): {n} of {len(NAMES)}")
        lines.append(f"  step 5  walked to the card: {yn(r['card']['reached'])} "
                     f"(steps={r['card']['steps']}, final distance {r['card']['d_target']:.2f} m); "
                     f"approached the cup instead: {yn(r['card']['approached_other'])}")
        lines.append(f"          box vs cup: approached box {yn(r['box']['reached'])}, "
                     f"approached cup {yn(r['box']['approached_other'])}, steps={r['box']['steps']}")
    lines.insert(0, "Six steps, same seed, same wiring except the feedback connections:")
    return "\n".join(lines)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring()")
    ap.add_argument("--out", default="demo_replay.html")
    a = ap.parse_args()

    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}\n"
                             "Run without --real to use the synthetic wiring.")
    else:
        wiring = synthetic_wiring()

    ev_on, out_on = record(wiring, a.seed)
    ev_off, out_off = record(control(wiring, "no_feedback"), a.seed)
    on, shape = build_run("Self-reward ON", ev_on, out_on)
    off, _ = build_run("Feedback cut", ev_off, out_off)

    apple_i = NAMES.index("apple")
    # the value of the apple at the end of step 2 (last teach trial)
    thr = THR_FRAC * max(on["after"][apple_i], 1e-6)  # apple's value at the end of the self-reward run

    align([on, off])
    allv = [x for r in (on, off) for f in r["frames"] for x in f["v"]]
    alld = [x for r in (on, off) for d in r["dop"] for x in d]
    data = {"names": NAMES, "colours": {n: [int(round(c * 255)) for c in COLOURS[n]] for n in NAMES},
            "H": shape[0], "W": shape[1], "seed": a.seed, "wiring": wiring.source,
            "thr": round(thr, 5), "thrFrac": THR_FRAC,
            "vmax": round(max(allv) * 1.15, 4), "dmax": round(max(alld) * 1.15, 4),
            "runs": [on, off]}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)

    print(summary(on, off, thr))
    print(f"\nwrote {a.out} ({len(html) / 1e6:.2f} MB, {len(on['frames'])} frames, "
          f"{len(on['imgs'])}+{len(off['imgs'])} camera images, wiring={wiring.source}, seed={a.seed})")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-rewarding fly brain: replay</title>
<style>
:root {
  --bg:#f6f6f4; --panel:#ffffff; --panel2:#ececE8; --text:#1d1d1b; --muted:#66665f; --line:#cfcfc8;
  --innate:#d55e00; --self:#0072b2; --accent:#0072b2; --ok:#1b7f3b; --bad:#a3342a;
}
@media (prefers-color-scheme: dark) {
  :root { --bg:#16171a; --panel:#202226; --panel2:#2a2d32; --text:#ececea; --muted:#a0a09a; --line:#40434a;
    --innate:#ff9a3d; --self:#56b4e9; --accent:#56b4e9; --ok:#6fd48a; --bad:#ff8a7d; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font:15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1240px; margin:0 auto; padding:16px; }
h1 { font-size:20px; margin:0 0 2px; }
.sub { color:var(--muted); margin:0 0 12px; font-size:13px; }
#steps { display:flex; gap:6px; flex-wrap:wrap; margin-bottom:8px; }
.chip { padding:2px 10px; border-radius:99px; border:1px solid var(--line); color:var(--muted); font-size:13px; }
.chip.on { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
@media (prefers-color-scheme: dark) { .chip.on { color:#10131a; } }
#caption { min-height:3em; font-size:17px; margin:0 0 12px; padding:10px 14px; background:var(--panel);
  border:1px solid var(--line); border-radius:8px; }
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
#cam-wrap canvas { image-rendering:pixelated; image-rendering:crisp-edges; }
.result { margin-top:8px; font-weight:600; min-height:2.8em; }
.result.yes { color:var(--ok); } .result.no { color:var(--bad); }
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
<h1>A robot dog that rewards itself</h1>
<p class="sub">Replay of a simulated run (mushroom-body model, <span id="meta"></span>). Both panels run the same
 experiment from the same random seed; the only difference is that on the right the feedback connections are cut.</p>
<div id="steps"></div>
<div id="caption" aria-live="polite"></div>
<div id="panels"></div>
<div id="controls">
  <button id="play" aria-label="Play or pause">Play</button>
  <button id="restart" aria-label="Restart">Restart</button>
  <input id="scrub" type="range" min="0" value="0" aria-label="Timeline">
  <label>Speed <select id="speed">
    <option value="0.5">0.5x</option><option value="1" selected>1x</option>
    <option value="2">2x</option><option value="4">4x</option></select></label>
  <span class="sub" style="margin:0">Space: play / pause</span>
</div>
<p class="note" id="note"></p>
</main>
<script>
"use strict";
const D = /*__DATA__*/null;
const TICKS_PER_SEC = 5;
const NF = D.runs[0].frames.length;
const NLOOK = D.runs[0].dop.length;
const rgb = n => "rgb(" + D.colours[n].join(",") + ")";
const STEP_OF = {start:1, teach:2, A:3, B:4, ctrl:4, card:5, box:5, done:6};
const CAPTION = {
  start: "Step 1. It starts out knowing nothing: every object has a value of about zero.",
  teach: "Step 2. We give it ONE basic reward: the apple together with sugar, 5 times. This is the last reward a human gives.",
  A: "Step 3. Room A: it sees the red bowl, then the apple, with no sugar. Seeing the apple makes the brain fire its own dopamine, and that teaches it the bowl is good.",
  B: "Step 4. Room B: the blue card, then the now-empty bowl. No apple, no sugar. The bowl triggers self-made dopamine, which teaches it the card.",
  ctrl: "Step 4, control. A green box seen on its own, never followed by anything it values. It should gain nothing.",
  card: "Step 5 (left) and step 6 (right). Behaviour test: the card on one side, a never-seen yellow cup on the other. Does the dog walk to the card? Right: the same brain with its feedback connections cut.",
  box: "Steps 5 and 6, second test: the green box against the yellow cup. The box was never valued, so the dog should approach neither.",
  done: "Result. With self-reward the dog learned the bowl and card from the apple alone and walked to the card. With the feedback cut it only learned the apple."
};

document.getElementById("meta").textContent = "wiring: " + D.wiring + ", seed " + D.seed;
document.getElementById("note").textContent =
  "\"Things it values\" counts objects whose value is above " + D.thr.toFixed(3) + ", which is " +
  Math.round(D.thrFrac * 100) + "% of the apple's final value in the self-reward run (dashed line on the value bars). " +
  "Dopamine traces use the same scale in both panels. Long searches in the tests are shown subsampled.";

// ---- decode camera images lazily into offscreen canvases
function decodeImgs(run) {
  run._cv = new Array(run.imgs.length);
  run.getImg = i => {
    if (run._cv[i]) return run._cv[i];
    const bin = atob(run.imgs[i]), c = document.createElement("canvas");
    c.width = D.W; c.height = D.H;
    const ctx = c.getContext("2d"), id = ctx.createImageData(D.W, D.H);
    for (let p = 0, q = 0; p < D.W * D.H; p++) {
      id.data[q++] = bin.charCodeAt(p * 3); id.data[q++] = bin.charCodeAt(p * 3 + 1);
      id.data[q++] = bin.charCodeAt(p * 3 + 2); id.data[q++] = 255;
    }
    ctx.putImageData(id, 0, 0);
    return (run._cv[i] = c);
  };
  // trails: pose history of the current test, per frame
  let trail = [], cur = null;
  run.frames.forEach(f => {
    if (f.pose && (f.ph === "card" || f.ph === "box")) {
      if (cur !== f.ph) { trail = []; cur = f.ph; }
      trail.push(f.pose);
      f.trail = trail.slice();
    } else if (f.pose) { f.trail = trail.slice(); }
  });
}
D.runs.forEach(decodeImgs);

// ---- build panels
const panelsEl = document.getElementById("panels");
const panels = D.runs.map((run, ri) => {
  const el = document.createElement("section");
  el.className = "panel";
  el.innerHTML =
    '<h2></h2>' +
    '<div class="counters"><div class="counter"><b class="hr">0</b><span>Human rewards given</span></div>' +
    '<div class="counter"><b class="tv">0</b><span>Things it values</span></div></div>' +
    '<div class="lbl">What the dog sees (camera)</div><div id="cam-wrap"><canvas class="cam" width="' + D.W + '" height="' + D.H + '" style="aspect-ratio:' + D.W + '/' + D.H + '"></canvas></div>' +
    '<div class="lbl stagelbl">Scene</div><canvas class="stage" style="aspect-ratio:16/10"></canvas>' +
    '<div class="lbl">Dopamine over time (same scale in both panels)</div><canvas class="dop" style="aspect-ratio:16/6"></canvas>' +
    '<div class="lbl">How much it values each object</div><canvas class="bars" style="aspect-ratio:16/6.5"></canvas>' +
    '<div class="result"></div>';
  el.querySelector("h2").textContent = run.label;
  panelsEl.appendChild(el);
  return {run, el, cam: el.querySelector(".cam"), stage: el.querySelector(".stage"),
    dop: el.querySelector(".dop"), bars: el.querySelector(".bars"), hr: el.querySelector(".hr"),
    tv: el.querySelector(".tv"), res: el.querySelector(".result"), stagelbl: el.querySelector(".stagelbl")};
});
const stepsEl = document.getElementById("steps");
const chips = [1,2,3,4,5,6].map(n => {
  const c = document.createElement("span"); c.className = "chip"; c.textContent = "Step " + n;
  stepsEl.appendChild(c); return c;
});

// ---- canvas helpers
let C = {};
function readColours() {
  const s = getComputedStyle(document.documentElement);
  ["text","muted","line","panel","panel2","innate","self","ok","bad","accent"].forEach(k =>
    C[k] = s.getPropertyValue("--" + k).trim());
}
function fit(cv) {
  const dpr = window.devicePixelRatio || 1, w = Math.max(50, cv.clientWidth), h = Math.max(30, cv.clientHeight);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
  }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  return {g, w, h};
}
const FONT = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
function txt(g, s, x, y, col, align, size, bold) {
  g.fillStyle = col || C.text; g.textAlign = align || "left"; g.textBaseline = "middle";
  g.font = (bold ? "600 " : "") + (size || 12) + "px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
  g.fillText(s, x, y);
}

// ---- drawing
function drawCam(p, f) {
  const g = p.cam.getContext("2d");
  g.imageSmoothingEnabled = false;
  g.drawImage(p.run.getImg(f.im), 0, 0);
}
function drawStage(p, f) {
  const {g, w, h} = fit(p.stage);
  g.clearRect(0, 0, w, h);
  const isTest = f.ph === "card" || f.ph === "box" || f.ph === "done";
  if (!isTest) {
    p.stagelbl.textContent = "Training: what is being shown";
    if (f.ph === "start") {
      txt(g, "Nothing shown yet", w / 2, h / 2 - 8, C.text, "center", 18, true);
      txt(g, "It knows nothing", w / 2, h / 2 + 16, C.muted, "center", 14);
      return;
    }
    if (f.k === "l") {
      g.beginPath(); g.arc(w / 2, h / 2 - 6, Math.min(h * 0.28, w * 0.2), 0, 7);
      g.fillStyle = rgb(f.nm); g.fill(); g.lineWidth = 2; g.strokeStyle = C.text; g.stroke();
      txt(g, "Showing: " + f.nm, w / 2, h - 18, C.text, "center", 16, true);
      if (f.su) {
        g.fillStyle = C.innate; g.fillRect(0, 0, w, 34);
        txt(g, "SUGAR", w / 2, 17, "#111", "center", 22, true);
        g.lineWidth = 5; g.strokeStyle = C.innate; g.strokeRect(2.5, 2.5, w - 5, h - 5);
      } else {
        txt(g, "no sugar", w / 2, 16, C.muted, "center", 14);
      }
    } else {
      txt(g, "Trial ends", w / 2, h / 2 - 8, C.text, "center", 18, true);
      txt(g, "values updated", w / 2, h / 2 + 16, C.muted, "center", 14);
    }
    return;
  }
  p.stagelbl.textContent = "Test: top-down view of the arena (dog and trail)";
  const X0 = -0.85, X1 = 0.85, Y0 = -0.12, Y1 = 1.18;
  const sc = Math.min(w / (X1 - X0), h / (Y1 - Y0));
  const ox = (w - sc * (X1 - X0)) / 2, oy = (h - sc * (Y1 - Y0)) / 2;
  const mx = x => ox + (x - X0) * sc, my = y => h - oy - (y - Y0) * sc;
  g.strokeStyle = C.line; g.lineWidth = 1; g.strokeRect(mx(X0), my(Y1), sc * (X1 - X0), sc * (Y1 - Y0));
  (f.ob || []).forEach(o => {
    g.beginPath(); g.arc(mx(o[1]), my(o[2]), 0.10 * sc, 0, 7);
    g.fillStyle = rgb(o[0]); g.fill(); g.lineWidth = 1.5; g.strokeStyle = C.text; g.stroke();
    txt(g, o[0], mx(o[1]), my(o[2]) - 0.10 * sc - 9, C.text, "center", 13, true);
  });
  const tr = f.trail || [];
  if (tr.length > 1) {
    g.beginPath(); tr.forEach((q, i) => i ? g.lineTo(mx(q[0]), my(q[1])) : g.moveTo(mx(q[0]), my(q[1])));
    g.strokeStyle = C.accent; g.lineWidth = 2; g.stroke();
  }
  const [x, y, th] = f.pose, px = mx(x), py = my(y), s = 0.07 * sc;
  g.save(); g.translate(px, py); g.rotate(-th);   // canvas y is flipped
  g.beginPath(); g.moveTo(s * 1.4, 0); g.lineTo(-s, s * 0.9); g.lineTo(-s * 0.5, 0); g.lineTo(-s, -s * 0.9); g.closePath();
  g.fillStyle = C.text; g.fill(); g.restore();
  txt(g, "dog", px, py + s * 2.2, C.muted, "center", 12);
  if (f.ph === "done") txt(g, "final position", w - 8, h - 10, C.muted, "right", 12);
}
function drawDop(p, f) {
  const {g, w, h} = fit(p.dop);
  g.clearRect(0, 0, w, h);
  const L = 8, R = 8, T = 22, B = 6, pw = w - L - R, ph = h - T - B, y0 = T + ph;
  const run = p.run, dp = run.dop, slot = pw / NLOOK;
  // phase bands
  const frames = run.frames; let start = 0;
  const looks = frames.filter(q => q.k === "l");
  const names = {teach: "sugar", A: "room A", B: "room B", ctrl: "control"};
  for (let i = 0; i <= looks.length; i++) {
    if (i === looks.length || looks[i].ph !== looks[start].ph) {
      const x = L + start * slot, x2 = L + i * slot;
      g.fillStyle = (names[looks[start].ph] && (looks[start].ph === "teach" || looks[start].ph === "B")) ? "rgba(128,128,128,0.10)" : "rgba(128,128,128,0.0)";
      g.fillRect(x, T, x2 - x, ph);
      g.strokeStyle = C.line; g.beginPath(); g.moveTo(x, T); g.lineTo(x, y0); g.stroke();
      txt(g, names[looks[start].ph], (x + x2) / 2, 10, C.muted, "center", 11);
      start = i;
    }
  }
  g.strokeStyle = C.muted; g.beginPath(); g.moveTo(L, y0 + 0.5); g.lineTo(w - R, y0 + 0.5); g.stroke();
  const bw = Math.max(1.5, slot * 0.38);
  for (let i = 0; i < f.li; i++) {
    [[0, C.innate], [1, C.self]].forEach(([k, col]) => {
      const v = dp[i][k]; if (v <= 0) return;
      const hh = Math.max(1, ph * v / D.dmax);
      g.fillStyle = col; g.fillRect(L + i * slot + (k ? slot * 0.5 : slot * 0.1), y0 - hh, bw, hh);
    });
  }
  if (f.li < NLOOK) { g.strokeStyle = C.text; g.setLineDash([3, 3]); g.beginPath();
    g.moveTo(L + f.li * slot, T); g.lineTo(L + f.li * slot, y0); g.stroke(); g.setLineDash([]); }
  // legend
  const lx = w - R - 2;
  txt(g, "from itself", lx, T + 8, C.self, "right", 12, true);
  txt(g, "from us (sugar)", lx, T + 24, C.innate, "right", 12, true);
}
function drawBars(p, f) {
  const {g, w, h} = fit(p.bars);
  g.clearRect(0, 0, w, h);
  const n = D.names.length, rowH = h / n, labW = 58, valW = 46, bx = labW + 6, bw = w - bx - valW - 6;
  D.names.forEach((nm, i) => {
    const cy = rowH * (i + 0.5), v = f.v[i], bl = Math.max(0, bw * v / D.vmax);
    g.fillStyle = C.line; g.globalAlpha = 0.35; g.fillRect(bx, cy - rowH * 0.3, bw, rowH * 0.6); g.globalAlpha = 1;
    g.fillStyle = rgb(nm); g.fillRect(bx, cy - rowH * 0.3, bl, rowH * 0.6);
    g.strokeStyle = C.text; g.lineWidth = 1; g.strokeRect(bx + 0.5, cy - rowH * 0.3 + 0.5, bl, rowH * 0.6);
    txt(g, nm, labW, cy, C.text, "right", 13, true);
    txt(g, v.toFixed(3), w - 4, cy, C.muted, "right", 12);
  });
  const tx = bx + bw * D.thr / D.vmax;
  g.strokeStyle = C.text; g.setLineDash([4, 3]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(tx, 0); g.lineTo(tx, h); g.stroke(); g.setLineDash([]);
}
function resultText(p) {
  const r = p.run, c = r.card, b = r.box;
  const bn = b.reached || b.approached_other;
  return [["Walked to the card: " + (c.reached ? "yes" : "no") +
    (c.approached_other ? " (went to the cup instead)" : "") +
    ". Box vs cup: " + (bn ? "approached one of them" : "approached neither") + ".", c.reached]];
}
function render(i) {
  readColours();
  const fi = Math.min(NF - 1, Math.max(0, Math.floor(i)));
  panels.forEach(p => {
    const f = p.run.frames[fi];
    drawCam(p, f); drawStage(p, f); drawDop(p, f); drawBars(p, f);
    p.hr.textContent = f.hr;
    p.tv.textContent = f.v.filter(x => x > D.thr).length;
    if (f.ph === "done") {
      const [t, ok] = resultText(p)[0];
      p.res.textContent = t; p.res.className = "result " + (ok ? "yes" : "no");
    } else { p.res.textContent = ""; p.res.className = "result"; }
  });
  const ph = panels[0].run.frames[fi].ph, st = STEP_OF[ph];
  document.getElementById("caption").textContent = CAPTION[ph];
  chips.forEach((c, k) => c.classList.toggle("on", k + 1 === st || (st === 6 && k === 4)));
  scrub.value = fi;
}

// ---- transport
const scrub = document.getElementById("scrub"), playBtn = document.getElementById("play"),
  speedSel = document.getElementById("speed");
scrub.max = NF - 1;
let pos = 0, playing = false, last = 0;
function setPlaying(v) {
  playing = v; playBtn.textContent = v ? "Pause" : "Play";
  if (v) { if (pos >= NF - 1) pos = 0; last = performance.now(); requestAnimationFrame(tick); }
}
function tick(now) {
  if (!playing) return;
  pos += (now - last) / 1000 * TICKS_PER_SEC * parseFloat(speedSel.value); last = now;
  if (pos >= NF - 1) { pos = NF - 1; render(pos); setPlaying(false); return; }
  render(pos); requestAnimationFrame(tick);
}
playBtn.onclick = () => setPlaying(!playing);
document.getElementById("restart").onclick = () => { pos = 0; render(pos); };
scrub.oninput = () => { pos = +scrub.value; render(pos); };
document.addEventListener("keydown", e => {
  if (e.code === "Space" && !/^(BUTTON|SELECT|INPUT)$/.test(document.activeElement.tagName)) { e.preventDefault(); setPlaying(!playing); }
});
window.addEventListener("resize", () => render(pos));
if (window.matchMedia) matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => render(pos));
render(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
