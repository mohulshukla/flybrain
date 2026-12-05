"""Cinematic replay of the self-rewarding robot-dog demo: a 3D room, an animated dog, live graphs.

Runs the demo protocol (sim_arena.run_protocol) with the same seed for
  1. the fly-brain model (self-reward ON),
  2. the same brain with its self-reward loop cut (control "no_feedback"),
  3. a standard neural network of matched size trained by online TD (baselines.MLPTD), unless --no-net,
records every event, turns each run into a generic "world timeline" and writes ONE self-contained HTML
file (three.js is inlined from vendor/three.module.min.js; no network at view time).

    python3 demo_show.py                          # -> demo_show.html (synthetic wiring)
    kit/.venv/bin/python demo_show.py --real      # -> demo_show_real.html (FlyWire wiring)
    python3 demo_show.py --seed 3 --full --no-net --source flashcards --out x.html

Sources: --source together (default; together.run_together, objects side by side) or --source flashcards
(sim_arena.run_protocol, one object after another). TODO: --source roam (roam_sim.run_roam) and --source rooms
(sim_rooms.run_protocol_rooms) only need an adapter that emits the world-timeline schema below.

URL parameters of the page: ?record=1 (clean autoplay once, no controls), ?compare=none|cut|net,
?env=auto|kitchen|living|workshop|garden, ?speed=2, ?t=SECONDS (start time), ?pause=1.

World-timeline schema (one list of frames per run; a future --roam adapter only has to produce this):
    frame = {k: "hold"|"look"|"end"|"move", st: stage key, tr: [trial, n_trials] or null,
             dog: [x, y, heading] (sim metres / radians, heading CCW from +x),
             ob: [[name, x, y], ...]  objects physically present,
             cmd: motion command or null,  su: sugar given (0/1),
             di: dopamine from us, ds: dopamine from itself, pe: prediction error (net) or null,
             v: [value per object in NAMES] or absent (carry forward),  img: camera-strip index or -1}
    run = {id, label, kind: "fly"|"net", frames, segs: [{st, a, b}] (frame ranges per stage), ...results}
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys

import numpy as np

import sim_arena
from self_reward import MBWiring, control, synthetic_wiring
from sim_arena import COLOURS, run_protocol

HERE = os.path.dirname(os.path.abspath(__file__))
THREE_JS = os.path.join(HERE, "vendor", "three.module.min.js")
ROOMS_JSON = os.path.join(HERE, "rooms.json")  # shared room layouts (scenery here; see sim_rooms.py)

THR_FRAC = 0.10    # "learned" = value >= 10% of that brain's apple value right after step 2
SELF_FRAC = 0.02   # a self-reward is counted when its own dopamine on a no-sugar look > 2% of a sugar reward
MAX_TEST_IMGS = 40  # camera strips kept per test (long searches keep every k-th strip; all poses are kept)
HIDE = {"ctrl", "box_vs_cup"}  # cut from the default replay (shown with --full)


# --------------------------------------------------------------------------- image pool
class Pool:
    def __init__(self):
        self.idx, self.items = {}, []

    def add(self, img):
        a = np.clip(np.round(np.asarray(img) * 255), 0, 255).astype(np.uint8)
        b = a.tobytes()
        if b not in self.idx:
            self.idx[b] = len(self.items)
            self.items.append(base64.b64encode(b).decode("ascii"))
        self.shape = a.shape
        return self.idx[b]


def r4(x):
    return round(float(x), 4)


# --------------------------------------------------------------------------- net learner with a TD-error tap
def make_net_factory(fly_post, hidden, rec):
    """make_brain for run_protocol: baselines.MLPTD wrapped in baselines.Probe exactly as baselines.run_one
    does, plus a read-only tap that records the TD error the learner is about to use (no behaviour change)."""
    import baselines as B

    class Tap:
        def __init__(self, probe):
            self.p, self.b = probe, probe.b

        def _err(self, nxt):
            if self.b.prev is None:
                return None
            x, r = self.b.prev
            tgt = r + (self.b.gamma * self.b._pred(nxt) if nxt is not None else 0.0)
            return tgt - self.b._pred(x)

        def step(self, x, sugar=0.0):
            rec["pe"].append(self._err(np.asarray(x, float)))
            return self.p.step(x, sugar=sugar)

        def end_episode(self):
            rec["pe_end"].append(self._err(None))
            return self.p.end_episode()

        def value(self, x):
            return self.p.value(x)

    def make(n_bins, s):
        b = B.MLPTD(n_bins, s, lr=B.CHOSEN_LR["MLPTD"], hidden=hidden)
        probe = B.Probe(b, "td", fly_post)
        rec["probe"] = probe
        return Tap(probe)

    return make


# --------------------------------------------------------------------------- adapter: run_protocol events -> world timeline
def look_positions(seed, n_looks):
    """Exact object positions of the training looks: run_protocol's own rng is used only by _look
    (distance and bearing jitter), so replaying its draws reproduces every placement."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_looks):
        d = 0.5 + rng.uniform(-0.1, 0.1)
        a = np.pi / 2 + rng.uniform(-0.08, 0.08)
        out.append((d * np.cos(a), d * np.sin(a)))
    return out


def adapt(ev, out, seed, names, pool, full, pe=None, pe_end=None, scale=1.0):
    """Turn run_protocol events into world-timeline frames."""
    vec = lambda d: [r4(d[n]) for n in names]
    before = next(e for e in ev if e["kind"] == "values" and e["when"] == "before")
    after = next(e for e in ev if e["kind"] == "values" and e["when"] == "after")
    n_looks = sum(e["kind"] == "look" for e in ev)
    pos = look_positions(seed, n_looks)
    home = [0.0, 0.0, r4(np.pi / 2)]
    frames = [{"k": "hold", "st": "intro", "tr": None, "dog": home, "ob": [], "img": -1,
               "v": [r4(x * scale) for x in vec(before["values"])]}]
    # trials per phase (for "trial i of n")
    n_trials = {}
    for e in ev:
        if e["kind"] == "end":
            n_trials[e["phase"]] = n_trials.get(e["phase"], 0) + 1
    trial = {}
    li = ei = 0
    for e in ev:
        k = e["kind"]
        if k == "look":
            ph = e["phase"]
            x, y = pos[li]
            r = e["result"] or {}
            f = {"k": "look", "st": ph, "tr": [trial.get(ph, 0) + 1, n_trials[ph]], "dog": home,
                 "ob": [[e["name"], r4(x), r4(y)]], "su": int(e["sugar"] > 0),
                 "di": r4(r.get("dopamine_innate", 0.0)), "ds": r4(r.get("dopamine_self", 0.0)),
                 "img": pool.add(e["img"])}
            if pe is not None:
                f["pe"] = None if pe[li] is None else r4(pe[li] * scale)
            li += 1
            if ph in ("ctrl",) and not full:
                continue
            frames.append(f)
        elif k == "end":
            ph = e["phase"]
            trial[ph] = trial.get(ph, 0) + 1
            sc = scale if ph == "teach" else 1.0  # net: values before calibration are raw (see footnote)
            f = {"k": "end", "st": ph, "tr": [trial[ph], n_trials[ph]], "dog": home, "ob": [], "img": -1,
                 "v": [r4(x * sc) for x in vec(e["values"])]}
            if pe_end is not None:
                f["pe"] = None if pe_end[ei] is None else r4(pe_end[ei] * scale)
            ei += 1
            if ph == "ctrl" and not full:
                continue
            frames.append(f)
    tests = {"card_vs_cup": "test_card", "box_vs_cup": "test_box"}
    moves = {t: [e for e in ev if e["kind"] == "move" and e["test"] == t] for t in tests}
    for t, st in tests.items():
        if t in HIDE and not full:
            continue
        mv = moves[t]
        keep = max(1, int(np.ceil(len(mv) / MAX_TEST_IMGS)))
        last_img = -1
        for i, e in enumerate(mv):
            if i % keep == 0 or i == len(mv) - 1:
                last_img = pool.add(e["img"])
            x, y, h = e["pose"]
            frames.append({"k": "move", "st": st, "tr": None, "dog": [r4(x), r4(y), r4(h)],
                           "ob": [[n, r4(ox), r4(oy)] for n, ox, oy in e["objects"]], "cmd": e["cmd"],
                           "img": last_img, "v": vec(after["values"])})
    frames.append({"k": "hold", "st": "final", "tr": None, "dog": frames[-1]["dog"], "ob": frames[-1]["ob"],
                   "img": frames[-1]["img"], "v": vec(after["values"])})
    segs = []
    for i, f in enumerate(frames):
        if not segs or segs[-1]["st"] != f["st"]:
            segs.append({"st": f["st"], "a": i, "b": i})
        segs[-1]["b"] = i
    res = lambda d: {k: (r4(v) if isinstance(v, float) else v) for k, v in d.items()}
    return {"frames": frames, "segs": segs, "before": vec(before["values"]), "after": vec(after["values"]),
            "card": res(out["card_test"]), "box": res(out["box_test"])}


# --------------------------------------------------------------------------- adapter: together.run_together -> world timeline
TOGETHER_STAGE = {"apple+sugar": "teach", "apple+bowl": "A", "bowl+card": "B", "box": "ctrl"}


def _hue_to_name():
    """Dominant hue bin of each object's colour -> object name (to label each glance exactly)."""
    m = {}
    for n, rgb in COLOURS.items():
        img = np.ones((4, 4, 3)) * np.array(rgb)
        m[int(np.argmax(sim_arena.features(img)))] = n
    return m


class Recorder:
    """Wraps a learner for together.run_together. Glances go through SelfRewardBrain.see (the exact
    same code, so learners without see() get the identical glance sequence via their step()).
    Records, per glance: object looked at, dopamine (fly) or TD error (net), value of the view.
    After each frame it reads every object's value from a PRIVATE arena (value() is pure, and the
    private arena's render noise does not touch the run's random streams)."""

    def __init__(self, brain, kind, probe=None):
        from self_reward import SelfRewardBrain
        self._see = SelfRewardBrain.see
        self.b, self.kind, self.probe = brain, kind, probe
        self.hue = _hue_to_name()
        self.readout_arena = sim_arena.Arena(seed=987654)
        self.frames = []   # per see(): {"gl": [...], "v": {...}}
        self.cur = []

    def _name(self, x):
        return self.hue.get(int(np.argmax(x)), "?")

    def step(self, x, sugar=0.0):
        x = np.asarray(x, float)
        if self.kind == "fly":
            out = self.b.step(x, sugar=sugar)
            self.cur.append([self._name(x), out["dopamine_innate"], out["dopamine_self"], None, out["value"]])
            return out
        lb = self.probe.b  # the raw learner inside baselines.Probe
        err = None
        if lb.prev is not None:
            px, pr = lb.prev
            err = pr + lb.gamma * lb._pred(x) - lb._pred(px)
        v = self.probe.value(x)
        self.probe.step(x, sugar=sugar)
        self.cur.append([self._name(x), None, None, err, v])
        # run_together reads these two keys for its trace; the net has no dopamine (shown as n/a)
        return {"dopamine_innate": 0.0, "dopamine_self": 0.0}

    def see(self, views, sugar=0.0, rng=None, patience=3):
        self.cur = []
        outs = self._see(self, views, sugar=sugar, rng=rng, patience=patience)
        v = {n: float(self.value(sim_arena.features_lcr_centre(self.readout_arena, n))) for n in COLOURS}
        self.frames.append({"gl": self.cur, "v": v})
        return outs

    def end_episode(self):
        (self.b if self.kind == "fly" else self.probe).end_episode()

    def value(self, x):
        return (self.b if self.kind == "fly" else self.probe).value(x)


def record_together(kind, seed, wiring=None, net=None):
    """kind 'fly' (wiring) or 'net' (net = dict(cls, lr, hidden, fly_post)). Returns (events, out, recorder)."""
    import together
    import baselines as B
    holder = {}

    def make(n_bins, s):
        if kind == "fly":
            from self_reward import SelfRewardBrain
            rec = Recorder(SelfRewardBrain(wiring, n_bins, seed=s), "fly")
        else:
            lb = net["cls"](n_bins, s, lr=net["lr"], **({"hidden": net["hidden"]} if net.get("hidden") else {}))
            rec = Recorder(None, "net", probe=B.Probe(lb, "td", net["fly_post"]))
        holder["rec"] = rec
        return rec

    ev = []
    out = together.run_together(wiring, seed=seed, make_brain=make, on_event=ev.append)
    return ev, out, holder["rec"]


def adapt_together(ev, out, rec, names, pool, full, scale=1.0):
    vec = lambda d, k=1.0: [r4(d[n] * k) for n in names]
    home = [0.0, 0.0, r4(np.pi / 2)]
    v0 = out["history"]["before"]  # read by run_together before any learning
    # before any learning the net's values are raw (scale 1); show them in calibrated units
    frames = [{"k": "hold", "st": "intro", "tr": None, "dog": home, "ob": [], "img": -1, "v": vec(v0, scale)}]
    fr_ev = [e for e in ev if e["kind"] == "frame"]
    assert len(fr_ev) == len(rec.frames)
    n_in = {}
    for e in fr_ev:
        n_in[e["stage"]] = n_in.get(e["stage"], 0) + 1
    i_in, fi = {}, 0
    for e in ev:
        if e["kind"] == "frame":
            st = TOGETHER_STAGE[e["stage"]]
            i_in[st] = i_in.get(st, 0) + 1
            r = rec.frames[fi]
            fi += 1
            if st == "ctrl" and not full:
                continue
            k = scale if st == "teach" else 1.0
            gl = [[g[0], None if g[1] is None else r4(g[1]), None if g[2] is None else r4(g[2]),
                   None if g[3] is None else r4(g[3] * scale), r4(g[4] * k)] for g in r["gl"]]
            frames.append({"k": "see", "st": st, "tr": [i_in[st], n_in[e["stage"]]], "dog": home,
                           "ob": [[n, r4(x), r4(y)] for n, x, y in e["objects"]], "su": int(e["sugar"] > 0),
                           "gl": gl, "img": pool.add(e["img"]), "v": vec(r["v"], k)})
        elif e["kind"] == "stage_end":
            st = TOGETHER_STAGE[e["stage"]]
            if st == "ctrl" and not full:
                continue
            k = scale if st == "teach" else 1.0
            frames.append({"k": "end", "st": st, "tr": [n_in[e["stage"]], n_in[e["stage"]]], "dog": home, "ob": [],
                           "img": -1, "v": vec(e["values"], k)})
    after = out["values"]
    tests = {"card_vs_cup": "test_card", "box_vs_cup": "test_box"}
    for t, st in tests.items():
        if t in HIDE and not full:
            continue
        mv = [e for e in ev if e["kind"] == "move" and e["test"] == t]
        keep = max(1, int(np.ceil(len(mv) / MAX_TEST_IMGS)))
        last_img = -1
        for i, e in enumerate(mv):
            if i % keep == 0 or i == len(mv) - 1:
                last_img = pool.add(e["img"])
            x, y, h = e["pose"]
            frames.append({"k": "move", "st": st, "tr": None, "dog": [r4(x), r4(y), r4(h)],
                           "ob": [[n, r4(ox), r4(oy)] for n, ox, oy in e["objects"]], "cmd": e["cmd"],
                           "img": last_img, "v": vec(after)})
    frames.append({"k": "hold", "st": "final", "tr": None, "dog": frames[-1]["dog"], "ob": frames[-1]["ob"],
                   "img": frames[-1]["img"], "v": vec(after)})
    segs = []
    for i, f in enumerate(frames):
        if not segs or segs[-1]["st"] != f["st"]:
            segs.append({"st": f["st"], "a": i, "b": i})
        segs[-1]["b"] = i
    res = lambda d: {k: (r4(v) if isinstance(v, float) else v) for k, v in d.items()}
    return {"frames": frames, "segs": segs, "before": vec(v0, scale), "after": vec(after),
            "card": res(out["card_test"]), "box": res(out["box_test"])}


def glances(f):
    """Uniform glance list [name, dopamine_us, dopamine_self, prediction_error, value] for look/see frames."""
    if f["k"] == "look":
        return [[f["ob"][0][0], f.get("di"), f.get("ds"), f.get("pe"), None]]
    return f.get("gl", []) if f["k"] == "see" else []


# --------------------------------------------------------------------------- derived facts (also shown on the page)
def facts(run, names):
    fr = run["frames"]
    teach_ends = [f for f in fr if f["k"] == "end" and f["st"] == "teach"]
    apple_post = teach_ends[-1]["v"][names.index("apple")]
    thr = THR_FRAC * apple_post
    learned = {}
    for f in fr:
        if f.get("v") is None or f["k"] not in ("end", "move", "see"):
            continue
        for n, x in zip(names, f["v"]):
            if n not in learned and x >= thr:
                learned[n] = f["st"]
    ends = {st: [f for f in fr if f["k"] == "end" and f["st"] == st] for st in ("teach", "A", "B")}
    return {"applePost": r4(apple_post), "thr": r4(thr), "learned": learned,
            "endOf": {st: (e[-1]["v"] if e else None) for st, e in ends.items()}}


def verdict(run):
    c = run["card"]
    if c["reached"]:
        return f"walked to the card ({c['steps']} steps)"
    if c["approached_other"]:
        return "walked to the cup instead"
    return f"did not reach the card (ended {c['d_target']:.2f} m away after {c['steps']} steps)"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring() (FlyWire)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--full", action="store_true", help="also show the green-box control and the box-vs-cup test")
    ap.add_argument("--no-net", action="store_true", help="do not record the standard neural network baseline")
    ap.add_argument("--source", choices=["together", "flashcards"], default="together",
                    help="together.run_together (objects side by side; default) or sim_arena.run_protocol")
    a = ap.parse_args()
    out_path = a.out or ("demo_show_real.html" if a.real else "demo_show.html")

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

    names = ["apple", "bowl", "card", "cup"] + (["box"] if a.full else [])
    pool = Pool()
    runs = []

    net_info = net_rate = lin_rate = None
    if a.source == "flashcards":
        for rid, label, w in (("fly", "Fly brain — self-reward ON", wiring),
                              ("cut", "Same brain — self-reward loop cut", control(wiring, "no_feedback"))):
            ev = []
            out = run_protocol(w, seed=a.seed, on_event=ev.append)
            r = adapt(ev, out, a.seed, names, pool, a.full)
            r.update(id=rid, label=label, kind="fly")
            runs.append(r)
        if not a.no_net:
            import baselines as B
            fly_post = B.measure_fly_post(wiring, range(20))  # = baselines.compare's calibration target
            hidden = B.match_hidden(B.fly_params(wiring))
            rec = {"pe": [], "pe_end": []}
            ev = []
            out = run_protocol(None, seed=a.seed, make_brain=make_net_factory(fly_post, hidden, rec), on_event=ev.append)
            scale = rec["probe"].scale
            r = adapt(ev, out, a.seed, names, pool, a.full, pe=rec["pe"], pe_end=rec["pe_end"], scale=scale)
            nparams = B.n_params(rec["probe"].b)
            r.update(id="net", label="Standard neural network — same size", kind="net",
                     netInfo=f"1-hidden-layer MLP, {hidden} hidden units, {nparams} weights, online TD, "
                             f"lr {B.CHOSEN_LR['MLPTD']}")
            runs.append(r)
            net_info = []
            for s in range(5):  # typicality: the same learner through baselines.run_one
                rr = B.run_one("MLPTD", None, s, lr=B.CHOSEN_LR["MLPTD"], hidden=hidden, fly_post=fly_post)
                net_info.append((s, rr["values"], rr["card_test"], rr["box_test"]))
            rr0 = B.run_one("MLPTD", None, a.seed, lr=B.CHOSEN_LR["MLPTD"], hidden=hidden, fly_post=fly_post)
            assert rr0["card_test"] == out["card_test"], "tap changed the net's behaviour"
            net_rate = (5, 20, None, 17)  # measured in baselines.py (20 seeds, synthetic wiring)
    else:
        import together
        for rid, label, w in (("fly", "Fly brain — self-reward ON", wiring),
                              ("cut", "Same brain — self-reward loop cut", control(wiring, "no_feedback"))):
            ev, out, rec = record_together("fly", a.seed, wiring=w)
            plain = together.run_together(w, seed=a.seed)
            assert plain["card_test"] == out["card_test"], "recorder changed the run"
            r = adapt_together(ev, out, rec, names, pool, a.full)
            r.update(id=rid, label=label, kind="fly")
            runs.append(r)
        if not a.no_net:
            import baselines as B
            # calibration exactly as baselines.compare: the fly's mean apple value right after the sugar
            # stage, over seeds 0-19 (here measured on this data source)
            fly_post = float(np.mean([together.run_together(wiring, seed=s)["history"]["apple+sugar"]["apple"]
                                      for s in range(20)]))
            hidden = B.match_hidden(B.fly_params(wiring))
            spec = {"cls": B.MLPTD, "lr": B.CHOSEN_LR["MLPTD"], "hidden": hidden, "fly_post": fly_post}
            ev, out, rec = record_together("net", a.seed, net=spec)
            r = adapt_together(ev, out, rec, names, pool, a.full, scale=rec.probe.scale)
            nparams = B.n_params(rec.probe.b)
            r.update(id="net", label="Standard neural network — same size", kind="net",
                     netInfo=f"1-hidden-layer MLP, {hidden} hidden units, {nparams} weights, online TD, "
                             f"lr {B.CHOSEN_LR['MLPTD']}, same glances via its step()")
            runs.append(r)
            res = {}
            for s in range(20):
                _, o, _ = record_together("net", s, net=spec)
                res[s] = o
            net_info = [(s, res[s]["values"], res[s]["card_test"], res[s]["box_test"]) for s in range(5)]
            net_rate = (sum(o["card_test"]["reached"] for o in res.values()), 20,
                        sum(o["card_test"]["approached_other"] for o in res.values()),
                        sum(o["box_test"]["reached"] or o["box_test"]["approached_other"] for o in res.values()))
            lspec = {"cls": B.LinearTD, "lr": B.CHOSEN_LR["LinearTD"], "hidden": None, "fly_post": fly_post}
            lin_rate = (sum(record_together("net", s, net=lspec)[1]["card_test"]["reached"] for s in range(20)), 20)

    # checks: training structure identical across runs
    sig = lambda r: [(f["k"], f["st"], tuple(o[0] for o in f["ob"])) for f in r["frames"] if f["k"] in ("look", "see", "end")]
    assert all(sig(r) == sig(runs[0]) for r in runs), "runs differ in training structure"

    dmax_us = max((g[1] or 0) for r in runs if r["kind"] == "fly" for f in r["frames"] for g in glances(f))
    self_thr = SELF_FRAC * dmax_us
    for r in runs:
        r.update(facts(r, names))
        r["selfCount"] = sum(1 for f in r["frames"] if not f.get("su") for g in glances(f)
                             if (g[2] or 0) > self_thr) if r["kind"] == "fly" else None
        r["humanRewards"] = sum(1 for f in r["frames"] if f["k"] in ("look", "see") and f.get("su"))
        r["verdict"] = verdict(r)

    fly, cut = runs[0], runs[1]
    real = str(wiring.source).lower().startswith("flywire")
    wiring_label = (f"{wiring.source} connectome wiring" if real
                    else f"{wiring.source} wiring (not the real connectome)")
    # one data-driven summary line
    lb = lambda r, n: n in r["learned"] and n != "apple"
    taught = [n for n in ("bowl", "card") if lb(fly, n)]
    s1 = ("One reward from us. " +
          (f"It rewarded itself {fly['selfCount']} times, taught itself the " +
           " and the ".join(taught) if taught else "The fly brain learned nothing beyond the apple") +
          (", and walked to the card." if fly["card"]["reached"] else f", but {verdict(fly)}."))
    s2 = (f"Loop cut: learned {', '.join(n for n in names if n in cut['learned']) or 'nothing'}"
          f" · {verdict(cut)}.")
    with open(ROOMS_JSON, encoding="utf-8") as f:
        rooms = json.load(f)
    data = {"names": names, "colours": {n: [int(round(c * 255)) for c in COLOURS[n]] for n in COLOURS},
            "rooms": rooms,
            "camH": pool.shape[0], "camW": pool.shape[1], "imgs": pool.items, "seed": a.seed,
            "wiring": str(wiring.source), "wiringLabel": wiring_label, "real": real, "full": a.full,
            "thrFrac": THR_FRAC, "selfFrac": SELF_FRAC, "selfThr": r4(self_thr), "runs": runs,
            "summary": s1, "summary2": s2, "objR": sim_arena.OBJ_R, "source": a.source,
            "netRate": net_rate, "linRate": lin_rate}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    with open(THREE_JS, encoding="utf-8") as f:
        three = f.read()
    assert "</script" not in three.lower()
    html = TEMPLATE.replace("/*__DATA__*/null", blob).replace("/*__THREE__*/", three)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    # ---- printed summary
    fv = lambda v: "  ".join(f"{n}={x:+.3f}" for n, x in zip(names, v))
    print(f"source: {a.source}; wiring: {wiring_label}; seed {a.seed}; learned threshold = {THR_FRAC:.0%} of the apple value after step 2")
    for r in runs:
        print(f"[{r['label']}]")
        print(f"  start              : {fv(r['before'])}")
        print(f"  after step 2 (sugar)  : {fv(r['endOf']['teach'])}")
        print(f"  after step 3 (A)      : {fv(r['endOf']['A'])}")
        print(f"  after step 4 (B)      : {fv(r['endOf']['B'])}")
        print(f"  at the test        : {fv(r['after'])}")
        print(f"  learned (>= {r['thr']:.3f}): " + (", ".join(f"{n} (step {r['learned'][n]})" for n in r["learned"]) or "nothing"))
        if r["kind"] == "fly":
            print(f"  rewards from us: {r['humanRewards']}; self-rewards counted (ds > {self_thr:.4f}): {r['selfCount']}")
        print(f"  card vs cup test   : {r['verdict']}; approached cup: {r['card']['approached_other']}")
        if a.full:
            print(f"  box vs cup test    : box {r['box']['reached']}, cup {r['box']['approached_other']}, steps {r['box']['steps']}")
    if net_info:
        print(f"standard neural network (baselines.MLPTD, source {a.source}), seeds 0-4:")
        for s, vals, c, b in net_info:
            print(f"  seed {s}: card={vals['card']:+.3f} cup={vals['cup']:+.3f} -> "
                  f"{'reached card' if c['reached'] else ('went to cup' if c['approached_other'] else 'no card')}"
                  f" ({c['steps']} steps); box test wrong approach: {b['reached'] or b['approached_other']}"
                  + ("   <- shown" if s == a.seed else ""))
    if net_rate:
        print(f"  net reached the card in {net_rate[0]}/{net_rate[1]} seeds" + (f", went to the cup in {net_rate[2]}/20" if net_rate[2] is not None else " (baselines.py)")
              + f"; approached a never-rewarded object in the box-vs-cup test in {net_rate[3]}/20")
    if lin_rate:
        print(f"  linear TD (baselines.LinearTD) reached the card in {lin_rate[0]}/{lin_rate[1]} seeds")
    print(f"summary: {s1}\n         {s2}")
    print(f"wrote {out_path} ({len(html) / 1e6:.2f} MB; {len(pool.items)} camera strips; "
          f"{len(runs[0]['frames'])} frames in the fly run)")


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A robot dog that rewards itself</title>
<style>
:root { --bg:#06070a; --ink:#eef1f6; --mute:#8f98a8; --dim:#525b69; --line:#1a2029;
  --amber:#ffab2e; --cyan:#3fe0ff; --grey:#aab2bf; --ok:#8dffc0; }
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--bg); overflow:hidden; color:var(--ink);
  font-family:-apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  -webkit-font-smoothing:antialiased; }
#stage { position:absolute; left:0; top:0; width:1920px; height:1080px; transform-origin:0 0; }
#top { position:absolute; left:34px; top:22px; right:34px; height:70px; display:flex; justify-content:space-between; align-items:flex-start; }
.title { font-size:38px; font-weight:700; letter-spacing:-0.6px; line-height:1.05; }
.sub { font-size:18.5px; color:var(--mute); margin-top:7px; }
.sub b { color:var(--ink); font-weight:600; }
.sub .a { color:var(--amber); } .sub .c { color:var(--cyan); }
#pick { display:flex; gap:18px; align-items:center; font-size:16px; color:var(--mute); padding-top:6px; }
#pick label { display:flex; gap:8px; align-items:center; }
select { font:inherit; font-size:16px; color:var(--ink); background:#11151c; border:1px solid #232a35; border-radius:8px; padding:6px 10px; }
#world { position:absolute; left:34px; top:104px; width:1250px; height:806px; border-radius:16px; overflow:hidden; background:#090b0f; }
#gl { position:absolute; left:0; top:0; width:1250px; height:806px; display:block; }
#vign { position:absolute; inset:0; pointer-events:none;
  background:radial-gradient(ellipse at 50% 45%, rgba(0,0,0,0) 55%, rgba(0,0,0,0.55) 100%); }
#fade { position:absolute; inset:0; background:#000; opacity:0; pointer-events:none; }
.view { position:absolute; overflow:hidden; pointer-events:none; }
.vlab { position:absolute; left:20px; top:16px; font-size:21px; font-weight:650; text-shadow:0 1px 8px #000; }
.vlab small { display:block; font-size:18px; font-weight:600; color:#c3cad5; margin-top:2px; }
.vsep { position:absolute; top:0; bottom:0; width:2px; background:#06070a; }
.cam { position:absolute; right:18px; top:16px; text-align:right; }
.cam canvas { display:block; image-rendering:pixelated; image-rendering:crisp-edges; border-radius:4px;
  box-shadow:0 0 0 1px rgba(255,255,255,0.16), 0 6px 24px rgba(0,0,0,0.6); background:#888; }
.cam span { display:block; font-size:18px; font-weight:600; color:#cfd5de; margin-top:6px; text-shadow:0 1px 6px #000; }
.ff { position:absolute; left:20px; top:76px; font-size:17px; font-weight:700; color:#0b0d11; background:#e8edf4;
  border-radius:6px; padding:3px 9px; letter-spacing:0.5px; opacity:0; transition:opacity .25s; }
.lab { position:absolute; left:0; top:0; white-space:nowrap; transform:translate(-50%,-100%); font-weight:650;
  text-shadow:0 1px 6px rgba(0,0,0,0.9); will-change:transform,opacity; }
.lab.obj { font-size:16px; font-weight:600; color:#e6e9ef; }
.lab.tag { font-size:20px; padding:4px 11px; border-radius:999px; color:#0a0c10; text-shadow:none; }
.lab.tag.us { background:var(--amber); } .lab.tag.self { background:var(--cyan); }
.lab.tag.none { background:rgba(20,24,30,0.85); color:#8f98a8; border:1px dashed #4a5260; font-weight:600; }
.lab.tag.pe { background:#c7cdd6; }
.lab.tag.learn { background:rgba(8,10,14,0.88); color:var(--cyan); border:1.5px solid var(--cyan); }
.lab.tag.learn.us { color:var(--amber); border-color:var(--amber); background:rgba(8,10,14,0.88); }
.lab.tag.learn.neutral { color:#e6e9ef; border-color:#9aa3b0; }
.lab.tag.miss { background:rgba(8,10,14,0.85); color:#8f98a8; border:1.5px dashed #59616e; }
.lab.big { font-size:34px; font-weight:800; }
.lab.q { font-size:44px; font-weight:800; color:#e6e9ef; }
.lab.note { font-size:17px; color:#c9cfd8; font-weight:550; }
.verdict { position:absolute; left:50%; bottom:22px; transform:translateX(-50%); padding:12px 22px; border-radius:14px;
  background:rgba(8,10,14,0.86); font-size:26px; font-weight:700; white-space:nowrap; opacity:0; border:1.5px solid #39414d; }
.verdict.yes { border-color:var(--cyan); color:var(--cyan); }
.verdict.no { color:#e6e9ef; }
#card { position:absolute; left:0; right:0; top:42%; height:120px; transform:translateY(-50%); pointer-events:none;
  display:flex; align-items:center; justify-content:center; opacity:0; }
#card .band { position:absolute; inset:0; background:linear-gradient(90deg, rgba(6,7,10,0) 0%, rgba(6,7,10,0.88) 18%, rgba(6,7,10,0.88) 82%, rgba(6,7,10,0) 100%); }
#card .txt { position:relative; font-size:56px; font-weight:800; letter-spacing:-1px; }
#card .num { color:var(--mute); font-weight:700; margin-right:18px; }
#capbox { position:absolute; left:34px; top:922px; width:1250px; height:120px; }
#segs { display:flex; gap:8px; height:26px; align-items:center; }
.seg { flex:1; height:26px; position:relative; cursor:pointer; }
.seg i { position:absolute; left:0; right:0; top:0; height:4px; border-radius:2px; background:#222a35; overflow:hidden; }
.seg i b { position:absolute; left:0; top:0; bottom:0; width:0; background:#e8edf4; }
.seg span { position:absolute; left:0; top:8px; font-size:14.5px; color:var(--dim); white-space:nowrap; }
.seg.on span { color:var(--ink); font-weight:600; }
#cap { font-size:38px; font-weight:700; letter-spacing:-0.4px; margin-top:8px; line-height:1.15; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#cap.long { font-size:25px; white-space:normal; line-height:1.18; margin-top:6px; }
#cap.long + #capsub { margin-top:2px; font-size:18px; }
#capsub { font-size:21px; color:var(--mute); margin-top:6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#capsub b { color:var(--ink); font-weight:600; }
#capsub .ffb { color:#0b0d11; background:#e8edf4; border-radius:5px; padding:1px 7px; font-weight:700; font-size:17px; margin-left:6px; }
#side { position:absolute; left:1312px; top:104px; width:574px; height:938px; }
.ctrs { display:flex; gap:14px; }
.ctr { flex:1; padding:6px 0 0 0; }
.ctr .n { font-size:54px; font-weight:750; line-height:1; font-variant-numeric:tabular-nums; }
.ctr .l { font-size:17px; color:var(--mute); margin-top:5px; }
.ctr .l2 { font-size:14.5px; color:var(--dim); margin-top:3px; min-height:18px; }
.ctr.us .n { color:var(--amber); } .ctr.self .n { color:var(--cyan); }
.gh { font-size:19px; font-weight:650; margin:16px 0 4px; display:flex; justify-content:space-between; align-items:baseline; }
.gh span { font-size:14px; font-weight:500; color:var(--dim); }
canvas.g { display:block; width:574px; cursor:crosshair; }
#g1 { height:310px; } #g2 { height:140px; }
#side.tight #g1 { height:262px; } #side.tight #g2 { height:128px; }
#learn { margin-top:2px; }
.lr { display:flex; align-items:center; gap:10px; height:31px; font-size:18px; }
.lr .dot { width:13px; height:13px; border-radius:50%; flex:none; }
.lr .nm { width:52px; font-weight:650; }
.lr .st { color:var(--dim); flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lr .st.y { color:var(--ink); } .lr .st.y.c { color:var(--cyan); } .lr .st.y.a { color:var(--amber); }
.lr .bs { font-size:14.5px; color:var(--dim); white-space:nowrap; max-width:190px; overflow:hidden; text-overflow:ellipsis; }
#fn { position:absolute; left:0; right:0; bottom:0; font-size:15px; line-height:1.35; color:#6f7888; }
#fn .netnote { margin-top:4px; }
#fn .netnote { color:#8f98a8; }
#foot { position:absolute; left:34px; right:34px; top:1048px; height:26px; display:flex; align-items:center; gap:12px;
  font-size:14px; color:var(--dim); opacity:0.5; transition:opacity .2s; }
#foot:hover { opacity:1; }
#foot button { font:inherit; color:var(--ink); background:#11151c; border:1px solid #232a35; border-radius:6px; padding:2px 10px; cursor:pointer; }
#foot input[type=range] { flex:1; accent-color:#c9d1dc; }
#foot select { font-size:13px; padding:1px 4px; }
#tm { font-variant-numeric:tabular-nums; min-width:92px; text-align:right; }
body.rec #foot, body.rec #pick { display:none; }
body.rec, body.rec * { cursor:none !important; }
#dim { position:absolute; inset:0; background:rgba(5,6,9,0.78); opacity:0; pointer-events:none; }
#montage { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; opacity:0; pointer-events:none; }
#montage .mh { font-size:30px; font-weight:750; letter-spacing:-0.3px; margin-bottom:4px; }
#montage .ms { font-size:20px; color:var(--mute); margin-bottom:18px; }
#montage .ms b { color:var(--amber); font-variant-numeric:tabular-nums; }
#montage .grid { display:grid; gap:14px 22px; }
.tile { position:relative; opacity:0; transform:translateY(10px); transition:none; }
.tile canvas { display:block; image-rendering:pixelated; image-rendering:crisp-edges; border-radius:5px; box-shadow:0 0 0 1px rgba(255,255,255,0.14), 0 8px 26px rgba(0,0,0,0.6); }
.tile .tk { position:absolute; right:-10px; top:-10px; background:var(--amber); color:#0b0d11; font-size:15px; font-weight:800; border-radius:999px; padding:3px 10px; box-shadow:0 2px 10px rgba(0,0,0,0.5); }
.tile .tn { position:absolute; left:8px; bottom:6px; font-size:14px; font-weight:700; color:#fff; text-shadow:0 1px 4px #000; }
.tile.cur canvas { box-shadow:0 0 0 2px var(--amber), 0 0 30px rgba(255,171,46,0.45); }
#err { position:absolute; left:40px; top:120px; color:#ff8a7d; font-size:18px; white-space:pre-wrap; }
</style>
</head>
<body>
<div id="stage">
  <div id="top">
    <div>
      <div class="title">A robot dog that rewards itself</div>
      <div class="sub" id="subtitle"></div>
    </div>
    <div id="pick">
      <label>Compare with <select id="cmp">
        <option value="none">— none —</option>
        <option value="cut">Same brain, self-reward loop cut</option>
        <option value="net">Standard neural network (same size)</option>
      </select></label>
      <label>Room <select id="env"></select></label>
    </div>
  </div>
  <div id="world">
    <canvas id="gl"></canvas>
    <div id="views"></div>
    <div id="vign"></div>
    <div id="dim"></div>
    <div id="montage"><div class="mh">Reward training</div><div class="ms"></div><div class="grid"></div></div>
    <div id="card"><div class="band"></div><div class="txt"><span class="num"></span><span class="t"></span></div></div>
    <div id="fade"></div>
  </div>
  <div id="capbox">
    <div id="segs"></div>
    <div id="cap"></div>
    <div id="capsub"></div>
  </div>
  <div id="side">
    <div class="ctrs">
      <div class="ctr us"><div class="n" id="nUs">0</div><div class="l">rewards from us</div><div class="l2" id="nUs2"></div></div>
      <div class="ctr self"><div class="n" id="nSelf">0</div><div class="l">rewards it gave itself</div><div class="l2" id="nSelf2"></div></div>
    </div>
    <div class="gh">How much it values each object <span id="g1note">drag to scrub</span></div>
    <canvas class="g" id="g1"></canvas>
    <div class="gh">Reward signal (dopamine) <span id="g2note"></span></div>
    <canvas class="g" id="g2"></canvas>
    <div class="gh">What it has learned <span id="lnote"></span></div>
    <div id="learn"></div>
    <div id="fn"></div>
  </div>
  <div id="foot">
    <button id="play" aria-label="Play or pause">Play</button>
    <button id="restart" aria-label="Restart">Restart</button>
    <input id="scrub" type="range" min="0" max="1000" value="0" aria-label="Timeline">
    <span id="tm">0.0 s</span>
    <select id="speed" aria-label="Speed"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select>
    <span>Space play · R restart · 1–5 steps · C compare · E room · ←/→ seek</span>
  </div>
</div>
<script type="text/plain" id="three-src">/*__THREE__*/</script>
<script type="module">
"use strict";
const D = /*__DATA__*/null;

// ============================================================ pacing (seconds at 1x) — edit freely
const PACE = {
  intro: 3.2,          // "It knows nothing"
  card: 1.5,           // title card at the start of each step (scene waits under it)
  teachLook: 1.55, teachEnd: 0.6,   // each of the 5 sugar trials (flashcards source)
  drop: 0.5, glance: 0.62, leave: 0.32,          // a frame of objects seen together: drop in, glances, lift out
  fastDrop: 0.12, fastGlance: 0.13, fastLeave: 0.08,
  stageEnd: 0.9,
  slowTrials: 2,       // first N trials of steps 3/4 at normal pace, with full annotation
  look: 1.6, end: 0.85,             // normal-pace look / trial end
  fastLook: 0.36, fastEnd: 0.2,     // fast-forwarded trials
  ffLabel: "▶▶ x4",
  move: 0.27, testMax: 12,          // test: seconds per step (shortened for long searches), cap
  testHold: 2.6, final: 9,
};

const errEl = m => { const e = document.createElement("div"); e.id = "err"; e.textContent = m; document.getElementById("stage").appendChild(e); };
let THREE;
try {
  const src = document.getElementById("three-src").textContent;
  THREE = await import(URL.createObjectURL(new Blob([src], {type: "text/javascript"})));
} catch (e) { errEl("Could not start three.js: " + e); throw e; }

const Q = new URLSearchParams(location.search);
const RECORD = Q.get("record") === "1";
const REDUCED = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
if (RECORD) document.body.classList.add("rec");
const NAMES = D.names, RUNS = D.runs, BY = Object.fromEntries(RUNS.map(r => [r.id, r]));
const FLY = BY.fly, HAS_NET = !!BY.net;
const ROOMS = D.rooms.rooms;
const PI = Math.PI;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
const eOut = x => 1 - Math.pow(1 - clamp(x), 3);
const eIO = x => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
const bump = (x) => { x = clamp(x); return Math.sin(PI * x); };
const rgbCss = n => "rgb(" + D.colours[n].join(",") + ")";
const AMBER = "#ffab2e", CYAN = "#3fe0ff";
const OBJ_ALL = Object.keys(D.colours);

// ============================================================ static text
const STAGES = {
  intro: {n: 1, card: "It knows nothing", cap: "It starts knowing nothing.",
          sub: "A robot dog driven by a model of the fruit-fly brain. Nothing has any value to it yet."},
  teach: {n: 2, card: "We reward it once", cap: "We reward it once: apple + sugar.", sub: "The only reward we ever give it"},
  A: {n: 3, card: "It sees the bowl, then the apple", cap: "Red bowl, then the apple. No reward.",
      sub: "Watch for cyan: dopamine the brain fires on its own"},
  B: {n: 4, card: "The apple is gone", cap: "Blue card, then the empty bowl. No apple, no reward.", sub: "The apple is not here"},
  ctrl: {n: 4, card: "A box nobody cares about", cap: "A green box on its own. No reward.", sub: "Nothing ever follows it"},
  test_card: {n: 5, card: "Which one does it walk to?", cap: "Blue card, or a yellow cup it has never seen?",
              sub: "No learning now: it steers toward whatever it values most"},
  test_box: {n: 5, card: "Box or cup?", cap: "Green box, or the yellow cup?", sub: "Neither was ever valued"},
  final: {n: 5, card: "Result", cap: D.summary, sub: ""},
};
if (D.source === "together") Object.assign(STAGES, {
  teach: {n: 2, card: "We teach it one thing", cap: "First we teach it one thing: apples are good.", sub: "", montage: true},
  A: {n: 3, card: "The apple sits next to a bowl", cap: "Now the apple sits next to a bowl. No reward.", sub: "Watch for cyan: dopamine the brain fires on its own",
      learnedCap: ["bowl", "It learns to like the bowl."]},
  B: {n: 4, card: "The apple is gone", cap: "The bowl next to a card. No apple, no reward.", sub: "The apple is not here",
      learnedCap: ["card", "It learns to like the card."]},
  ctrl: {n: 4, card: "A box on its own", cap: "A green box on its own. No reward.", sub: "Nothing valued is next to it"},
});
const SEG_LABELS = D.source === "together" ? ["It knows nothing", "Reward training", "Apple + bowl", "Bowl + card", "The test"]
  : ["It knows nothing", "We reward it once", "Bowl → apple", "Card → bowl", "The test"];
const SEG_STAGE = ["intro", "teach", "A", "B", "test_card"];

// ============================================================ timeline (shared clock for every run)
let TL = null;
const segOf = (run, st) => run.segs.find(s => s.st === st);
function isFast(f) { return f.tr && f.st !== "teach" && (f.st === "ctrl" || f.tr[0] > PACE.slowTrials); }
function seeTiming(f) {
  const fast = isFast(f), n = Math.max(1, f.gl.length);
  const drop = fast ? PACE.fastDrop : PACE.drop, gd = fast ? PACE.fastGlance : PACE.glance, leave = fast ? PACE.fastLeave : PACE.leave;
  return {drop, gd, leave, n, d: drop + n * gd + leave};
}
function frameDur(f) {
  if (f.k === "see") return seeTiming(f).d;
  if (f.k === "end" && D.source === "together") return PACE.stageEnd;
  if (f.st === "teach") return f.k === "look" ? PACE.teachLook : PACE.teachEnd;
  if (isFast(f)) return f.k === "look" ? PACE.fastLook : PACE.fastEnd;
  return f.k === "look" ? PACE.look : PACE.end;
}
function buildTL(shown) {
  const F = FLY.frames, fT = new Float64Array(F.length), fD = new Float64Array(F.length), segs = [];
  let t = 0;
  for (const s of FLY.segs) {
    const seg = {st: s.st, t0: t, a: s.a, b: s.b};
    if (s.st === "intro") { fT[s.a] = t; fD[s.a] = PACE.intro; t += PACE.intro; seg.tc = 0; }
    else if (s.st === "final") { seg.tc = t; fT[s.a] = t; fD[s.a] = PACE.final; t += PACE.final; }
    else if (s.st.startsWith("test")) {
      seg.tc = t + PACE.card;
      seg.n = Math.max(...shown.map(r => { const q = segOf(r, s.st); return q.b - q.a + 1; }));
      seg.dt = Math.min(PACE.move, PACE.testMax / seg.n);
      t = seg.tc + (seg.n - 1) * seg.dt + PACE.testHold;
    } else {
      t += PACE.card; seg.tc = t;
      for (let i = s.a; i <= s.b; i++) {
        const d = frameDur(F[i]); fT[i] = t; fD[i] = d; t += d;
        if (isFast(F[i]) && seg.ff == null) seg.ff = fT[i];
      }
    }
    seg.t1 = t; segs.push(seg);
  }
  TL = {segs, T: t, fT, fD};
  for (const r of RUNS) prepRun(r);
}
function segAt(t) { let s = TL.segs[0]; for (const q of TL.segs) if (q.t0 <= t) s = q; return s; }
function frameAt(seg, t) {   // training: last frame index with fT <= t
  let lo = seg.a, hi = seg.b;
  if (t < TL.fT[lo]) return -1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (TL.fT[m] <= t) lo = m; else hi = m - 1; }
  return lo;
}
function lookTiming(d) {  // object drop and reward timings inside a look of duration d
  const k = clamp(d / PACE.look, 0.2, 1);
  return {drop: 0.42 * k, k};
}

// per-run derived series: value keyframes, dopamine events, learned times, first-seen times
function prepRun(r) {
  const F = r.frames, kv = [], ev = [], seen = {};
  for (const s of TL.segs) {
    const rs = segOf(r, s.st);
    if (s.st === "intro") kv.push({t: 0, d: 0, v: F[rs.a].v});
    else if (s.st.startsWith("test") || s.st === "final") {
      kv.push({t: s.t0 + 0.4, d: 0.8, v: F[rs.a].v});
      for (let i = rs.a; i <= rs.b; i++) for (const o of F[i].ob) if (seen[o[0]] == null) seen[o[0]] = s.t0 + 0.6;
    } else {
      for (let i = s.a; i <= s.b; i++) {
        const f = F[i], t = TL.fT[i], d = TL.fD[i];
        if (f.k === "end") kv.push({t: t + Math.min(0.12, d * 0.3), d: Math.min(0.6, d * 0.8), v: f.v});
        if (f.k === "see") {
          const tm = seeTiming(f);
          f.gl.forEach((g, gi) => ev.push({t: t + tm.drop + (gi + 0.4) * tm.gd, i, gi, su: f.su, di: g[1] || 0, ds: g[2] || 0, pe: g[3], st: f.st, d}));
          kv.push({t: t + d - tm.leave, d: Math.min(0.45, tm.leave + 0.2), v: f.v});
          for (const o of f.ob) if (seen[o[0]] == null) seen[o[0]] = t;
        }
        if (f.k === "look") {
          const lt = lookTiming(d);
          ev.push({t: t + lt.drop, i, su: f.su, di: f.di || 0, ds: f.ds || 0, pe: f.pe, st: f.st, d});
          if (seen[f.ob[0][0]] == null) seen[f.ob[0][0]] = t;
        }
      }
    }
  }
  r._kv = kv; r._ev = ev; r._seen = seen;
  r._learnT = {};
  for (const n of NAMES) {
    const j = NAMES.indexOf(n);
    const k = kv.find(q => q.v[j] >= r.thr);
    if (k) r._learnT[n] = k.t + k.d * 0.5;
  }
  r._peMax = Math.max(1e-9, ...ev.map(e => Math.abs(e.pe || 0)));
}
function valueAt(r, t) {
  const kv = r._kv; let i = 0;
  for (let j = 0; j < kv.length; j++) if (kv[j].t <= t) i = j;
  const k = kv[i], p = kv[Math.max(0, i - 1)];
  if (i === 0 || k.d <= 0) return k.v;
  const e = eIO((t - k.t) / k.d);
  return k.v.map((x, j) => lerp(p.v[j], x, e));
}
function maxValueUpTo(r, n, t) {
  const j = NAMES.indexOf(n); let m = 0;
  for (const k of r._kv) if (k.t <= t) m = Math.max(m, k.v[j]);
  return m;
}
const DS_REF = Math.max(1e-9, ...RUNS.filter(r => r.kind === "fly").flatMap(r => r.frames.filter(f => f.k === "look" && !f.su).map(f => f.ds || 0)));
const V_REF = FLY.applePost || 0.5;

// ============================================================ run state at time t (pure function of t)
function runState(r, t) {
  const seg = segAt(t), st = seg.st, S = {r, st, seg, t, objs: [], ghost: null, fx: [], cmd: null,
    dog: [0, 0, PI / 2], gait: 0, moving: 0, turning: 0, img: -1, values: valueAt(r, t), tr: null, ff: false};
  if (st === "intro") return S;
  const F = r.frames;
  if (st.startsWith("test") || st === "final") {
    const rs = segOf(r, st === "final" ? TL.segs[TL.segs.length - 2].st : st);
    const n = rs.b - rs.a + 1;
    let x = 0, i = 0;
    if (st === "final") { i = n - 1; x = n - 1; S.done = true; S.since = t - seg.t0 + 2; }
    else {
      x = clamp((t - seg.tc) / seg.dt, 0, n - 1); i = Math.min(n - 1, Math.floor(x));
      S.done = t >= seg.tc + (n - 1) * seg.dt;
      S.since = t - (seg.tc + (n - 1) * seg.dt);
    }
    const f0 = F[rs.a + i], f1 = F[rs.a + Math.min(n - 1, i + 1)], u = eIO(x - i);
    const h0 = f0.dog[2]; let dh = f1.dog[2] - h0; dh = ((dh + PI) % (2 * PI) + 2 * PI) % (2 * PI) - PI;
    S.dog = [lerp(f0.dog[0], f1.dog[0], u), lerp(f0.dog[1], f1.dog[1], u), h0 + dh * u];
    S.cmd = S.done ? "stop" : f0.cmd;
    S.moving = (!S.done && f0.cmd === "forward") ? 1 : 0;
    S.turning = (!S.done && (f0.cmd === "left" || f0.cmd === "right")) ? (f0.cmd === "left" ? 1 : -1) : 0;
    S.gait = x * PI;
    S.img = f0.img;
    const appear = st === "final" ? 1 : eOut((t - seg.t0 - 0.25) / 0.6);
    S.objs = f0.ob.map((o, j) => ({name: o[0], x: o[1], y: o[2], a: clamp(appear * 1.4 - j * 0.25), drop: true}));
    S.trail = []; for (let j = 0; j <= i; j++) S.trail.push(F[rs.a + j].dog); S.trail.push(S.dog);
    S.test = rs; S.testN = n; S.ix = x;
    return S;
  }
  // training stage
  const fi = frameAt(seg, t);
  if (fi < 0) return S;  // title card: room is empty
  const f = F[fi], u = t - TL.fT[fi], d = TL.fD[fi];
  S.tr = f.tr; S.ff = isFast(f); S.f = f; S.fi = fi;
  const prev = F[fi - 1], sameTrial = prev && prev.k === "look" && prev.st === f.st && prev.tr && f.tr && prev.tr[0] === f.tr[0];
  const prevD = TL.fD[fi - 1] || 1;
  const leaveT = Math.min(0.3, d * 0.45);
  if (f.k === "see") {
    const tm = seeTiming(f);
    S.img = f.img; S.k = tm.gd / PACE.glance;
    const lu = u - (d - tm.leave);
    f.ob.forEach((o, j) => {
      const ob = {name: o[0], x: o[1], y: o[2], a: 1, dropU: MONTAGE && f.st === "teach" ? 5 : (u - j * tm.drop * 0.25) / (tm.drop * 0.8), drop: true};
      if (lu > 0) ob.leaveU = clamp(lu / tm.leave);
      S.objs.push(ob);
    });
    const gx = (u - tm.drop) / tm.gd, gi = Math.floor(gx);
    const tgt = gi2 => { const g = f.gl[clamp(gi2, 0, f.gl.length - 1)]; const o = f.ob.find(q => q[0] === g[0]) || f.ob[0]; return o; };
    const yawOf = o => clamp(Math.atan2(o[2] - S.dog[1], o[1] - S.dog[0]) - S.dog[2], -0.7, 0.7);
    if (gx >= 0 && lu < 0) {
      const cur = tgt(gi), prv = gi > 0 ? tgt(gi - 1) : cur;
      S.headYaw = lerp(yawOf(prv), yawOf(cur), eIO((gx - gi) / 0.3));
      S.gaze = cur[0];
      S.lookU = (gx - gi) * tm.gd; S.dropT = 0; 
    } else S.headYaw = f.ob.length === 1 ? yawOf(f.ob[0]) : 0;
    // effects of every glance that already happened in this frame
    f.gl.forEach((g, j) => {
      const tg = tm.drop + (j + 0.4) * tm.gd, su = u - tg;
      if (su < 0) return;
      const here = tgt(j), before = j > 0 ? tgt(j - 1) : null;
      const to = before && before[0] !== here[0] ? {name: before[0], x: before[1], y: before[2]} : null;
      const from = {x: here[1], y: here[2]};
      const k = clamp(tm.gd / PACE.glance, 0.2, 1);
      if (f.su && j === 0 && !MONTAGE) S.fx.push({type: "sugar", u: su, k});
      if (r.kind === "fly") {
        if ((g[2] || 0) > 1e-6) S.fx.push({type: "self", u: su, k, s: clamp((g[2] || 0) / DS_REF, 0.08, 1.6), to, from,
          counted: !f.su && g[2] > D.selfThr, ff: S.ff, gi: j});
        else if (!f.su && to) S.fx.push({type: "nosig", u: su, k, ff: S.ff, gi: j});
      } else if (g[3] != null && Math.abs(g[3]) > 1e-6) S.fx.push({type: "pe", u: su, k, s: clamp(Math.abs(g[3]) / r._peMax, 0.08, 1), to, from, ff: S.ff, gi: j});
    });
    // only the most recent effect of each kind is drawn
    const last = {}; for (const e of S.fx) last[e.type] = e; S.fx = Object.values(last);
  } else if (f.k === "look") {
    const lt = lookTiming(d);
    const o = f.ob[0];
    S.objs.push({name: o[0], x: o[1], y: o[2], a: 1, dropU: u / lt.drop, drop: true});
    S.img = f.img;
    S.lookU = u; S.dropT = lt.drop; S.k = lt.k;
    if (sameTrial) {
      const p = prev.ob[0];
      if (u < leaveT) S.objs.push({name: p[0], x: p[1], y: p[2], a: 1, leaveU: u / leaveT});
      S.ghost = {name: p[0], x: p[1], y: p[2], a: clamp((u - leaveT * 0.5) / 0.3)};
    }
    const su = u - lt.drop;  // time since the dog sees it
    if (su >= 0) {
      if (f.su) S.fx.push({type: "sugar", u: su, k: lt.k});
      if (r.kind === "fly") {
        if ((f.ds || 0) > 1e-6) S.fx.push({type: "self", u: su, k: lt.k, s: clamp((f.ds || 0) / DS_REF, 0.08, 1.6),
          to: S.ghost, counted: !f.su && f.ds > D.selfThr, ff: S.ff});
        if (!f.su && (f.ds || 0) <= D.selfThr && sameTrial) S.fx.push({type: "nosig", u: su, k: lt.k, ff: S.ff});
      } else if (f.pe != null && Math.abs(f.pe) > 1e-6) {
        S.fx.push({type: "pe", u: su, k: lt.k, s: clamp(Math.abs(f.pe) / r._peMax, 0.08, 1), to: S.ghost, ff: S.ff});
      }
    }
  } else if (f.k === "end") {
    if (prev && prev.k === "look") {
      const p = prev.ob[0];
      if (u < leaveT) S.objs.push({name: p[0], x: p[1], y: p[2], a: 1, leaveU: u / leaveT});
      const pp = F[fi - 2];
      if (pp && pp.k === "look" && pp.tr && pp.tr[0] === f.tr[0] && pp.st === f.st) {
        const g = pp.ob[0]; S.ghost = {name: g[0], x: g[1], y: g[2], a: 1 - clamp((u - leaveT) / 0.35)};
      }
    }
  }
  for (const n of NAMES) {
    const lt = r._learnT[n];
    if (lt != null && t >= lt && t - lt < 2.6 && segAt(lt) === seg) S.fx.push({type: "learned", name: n, u: t - lt});
  }
  return S;
}

// stage-end "not learned" notes (contrast on runs where the stage's target never crossed)
const STAGE_TARGET = {teach: "apple", A: "bowl", B: "card"};

// ============================================================ three.js: shared assets
const glowTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"), gr = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  gr.addColorStop(0, "rgba(255,255,255,1)"); gr.addColorStop(0.25, "rgba(255,255,255,0.55)");
  gr.addColorStop(0.6, "rgba(255,255,255,0.12)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
})();
const ringTex = (() => {
  const c = document.createElement("canvas"); c.width = c.height = 128;
  const g = c.getContext("2d"), gr = g.createRadialGradient(64, 64, 30, 64, 64, 64);
  gr.addColorStop(0, "rgba(255,255,255,0)"); gr.addColorStop(0.55, "rgba(255,255,255,0.9)");
  gr.addColorStop(0.75, "rgba(255,255,255,0.35)"); gr.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
})();
function floorTex(kind, rgb) {
  const c = document.createElement("canvas"); c.width = c.height = 512; const g = c.getContext("2d");
  const col = (k, a = 1) => `rgba(${Math.round(rgb[0] * 255 * k)},${Math.round(rgb[1] * 255 * k)},${Math.round(rgb[2] * 255 * k)},${a})`;
  g.fillStyle = col(1); g.fillRect(0, 0, 512, 512);
  let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  if (kind === "tile") {
    for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++) { g.fillStyle = col(0.97 + 0.06 * rnd()); g.fillRect(i * 128 + 3, j * 128 + 3, 122, 122); }
    g.strokeStyle = col(0.72); g.lineWidth = 5; for (let i = 0; i <= 4; i++) { g.beginPath(); g.moveTo(i * 128, 0); g.lineTo(i * 128, 512); g.stroke(); g.beginPath(); g.moveTo(0, i * 128); g.lineTo(512, i * 128); g.stroke(); }
  } else if (kind === "wood") {
    for (let j = 0; j < 8; j++) { const off = rnd() * 512;
      for (let i = -1; i < 3; i++) { g.fillStyle = col(0.88 + 0.2 * rnd()); g.fillRect(off + i * 256, j * 64 + 2, 254, 60); }
      for (let k = 0; k < 6; k++) { g.strokeStyle = col(0.8, 0.35); g.lineWidth = 1; g.beginPath(); const y = j * 64 + 8 + rnd() * 48; g.moveTo(0, y); g.bezierCurveTo(170, y + 4, 340, y - 4, 512, y); g.stroke(); } }
    g.fillStyle = col(0.55); for (let j = 0; j <= 8; j++) g.fillRect(0, j * 64 - 1, 512, 3);
  } else if (kind === "concrete") {
    for (let k = 0; k < 2600; k++) { g.fillStyle = col(0.85 + 0.3 * rnd(), 0.35); g.fillRect(rnd() * 512, rnd() * 512, 2 + rnd() * 3, 2 + rnd() * 3); }
    g.strokeStyle = col(0.7); g.lineWidth = 3; g.beginPath(); g.moveTo(256, 0); g.lineTo(256, 512); g.moveTo(0, 256); g.lineTo(512, 256); g.stroke();
  } else if (kind === "grass") {
    for (let k = 0; k < 9000; k++) { g.strokeStyle = col(0.75 + 0.5 * rnd(), 0.5); g.lineWidth = 1.2; const x = rnd() * 512, y = rnd() * 512; g.beginPath(); g.moveTo(x, y); g.lineTo(x + (rnd() - 0.5) * 4, y - 3 - rnd() * 6); g.stroke(); }
  }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.anisotropy = 8; return t;
}
const MAT = {};
function mat(hex, o = {}) {
  const key = hex + JSON.stringify(o);
  if (!MAT[key]) MAT[key] = new THREE.MeshStandardMaterial(Object.assign({color: new THREE.Color(hex), roughness: 0.7, metalness: 0.0}, o));
  return MAT[key];
}
const rgbHex = (rgb, k = 1) => new THREE.Color().setRGB(clamp(rgb[0] * k), clamp(rgb[1] * k), clamp(rgb[2] * k), THREE.SRGBColorSpace);
function mesh(geo, m, cast = true, recv = true) { const o = new THREE.Mesh(geo, m); o.castShadow = cast; o.receiveShadow = recv; return o; }
// sim (x, y) -> three (x, 0, -y)
function box(g, w, h, d, m, x, y, z0) { const o = mesh(new THREE.BoxGeometry(w, h, d), m); o.position.set(x, z0 + h / 2, -y); g.add(o); return o; }
function cyl(g, r1, r2, h, m, x, y, z0, seg = 20) { const o = mesh(new THREE.CylinderGeometry(r1, r2, h, seg), m); o.position.set(x, z0 + h / 2, -y); g.add(o); return o; }

// ============================================================ rooms (from rooms.json; footprint, height and main colour kept)
function buildFurniture(g, f) {
  const C = (k = 1) => mat(rgbHex(f.rgb, k).getHex(), {roughness: 0.75});
  const dark = mat(0x23262c, {roughness: 0.6}), metal = mat(0xb9bec6, {roughness: 0.35, metalness: 0.6});
  const {x, y, w, d, h} = f;
  // front = side facing the working area
  let fx = 0, fy = 0;
  if (Math.abs(x) > 1.0) fx = -Math.sign(x); else fy = y > 0.6 ? -1 : 1;
  const frontPos = (inset) => [x + fx * (w / 2 + inset), y + fy * (d / 2 + inset)];
  const along = fx !== 0 ? d : w;  // width of the front face
  const faceBox = (fw, fh, z0, off = 0, m = dark) => {
    const [px, py] = frontPos(0.004);
    const o = fx !== 0 ? box(g, 0.012, fh, fw, m, px, py + off, z0) : box(g, fw, fh, 0.012, m, px + off, py, z0);
    o.castShadow = false; return o;
  };
  switch (f.kind) {
    case "counter": case "workbench": {
      const top = f.kind === "counter" ? mat(0xd9d5cd, {roughness: 0.35}) : C(1.15);
      if (f.kind === "counter") { box(g, w, h - 0.04, d, C(), x, y, 0); box(g, w + 0.03, 0.04, d + 0.03, top, x, y, h - 0.04);
        const n = Math.max(2, Math.round(along / 0.5));
        for (let i = 0; i < n; i++) { const off = (i + 0.5) * along / n - along / 2;
          faceBox(along / n - 0.03, h - 0.16, 0.08, off, C(0.86)); faceBox(0.12, 0.015, h - 0.2, off, metal); }
        box(g, 0.42, 0.012, 0.3, mat(0x9aa1aa, {roughness: 0.3, metalness: 0.5}), x - w * 0.25, y, h);
        cyl(g, 0.012, 0.012, 0.22, metal, x - w * 0.25, y + d * 0.32, h);
      } else {
        box(g, w, 0.06, d, top, x, y, h - 0.06);
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) box(g, 0.06, h - 0.06, 0.06, C(0.8), x + sx * (w / 2 - 0.05), y + sy * (d / 2 - 0.05), 0);
        box(g, w - 0.1, 0.03, d - 0.1, C(0.9), x, y, 0.16);
        box(g, 0.3, 0.1, 0.18, mat(0x5d6168), x - 0.5, y, h); box(g, 0.22, 0.05, 0.08, mat(0x6f7378), x + 0.4, y + 0.05, h);
      }
      break;
    }
    case "fridge": {
      box(g, w, h, d, C(), x, y, 0);
      faceBox(along - 0.02, 0.008, h * 0.62, 0, dark);
      faceBox(0.025, 0.32, h * 0.66, along * 0.36, metal); faceBox(0.025, 0.45, h * 0.12, along * 0.36, metal);
      break;
    }
    case "stove": {
      box(g, w, h, d, C(), x, y, 0);
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) { const b = cyl(g, 0.08, 0.08, 0.012, mat(0x0f1012), x + sx * w * 0.22, y + sy * d * 0.22, h); b.castShadow = false; }
      faceBox(along * 0.7, h * 0.4, h * 0.2, 0, mat(0x0b0c0e, {roughness: 0.2}));
      faceBox(along * 0.6, 0.02, h * 0.66, 0, metal);
      break;
    }
    case "table": {
      box(g, w, 0.045, d, C(), x, y, h - 0.045);
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) box(g, 0.05, h - 0.045, 0.05, C(0.8), x + sx * (w / 2 - 0.06), y + sy * (d / 2 - 0.06), 0);
      break;
    }
    case "bin": {
      cyl(g, w / 2, w / 2 * 0.9, h - 0.04, C(), x, y, 0, 24); cyl(g, w / 2 + 0.01, w / 2 + 0.01, 0.04, C(0.8), x, y, h - 0.04, 24);
      break;
    }
    case "sofa": case "armchair": {
      const seatH = h * 0.5, arm = Math.min(0.16, Math.min(w, d) * 0.25);
      box(g, w, seatH, d, C(), x, y, 0);
      // back on the side away from the working area
      if (fx !== 0) box(g, 0.18, h, d, C(0.92), x - fx * (w / 2 - 0.09), y, 0); else box(g, w, h, 0.18, C(0.92), x, y - fy * (d / 2 - 0.09), 0);
      if (fx !== 0) { for (const s of [-1, 1]) box(g, w, h * 0.72, arm, C(0.95), x, y + s * (d / 2 - arm / 2), 0); }
      else { for (const s of [-1, 1]) box(g, arm, h * 0.72, d, C(0.95), x + s * (w / 2 - arm / 2), y, 0); }
      const n = f.kind === "sofa" ? 3 : 1;
      for (let i = 0; i < n; i++) { const span = (fx !== 0 ? d : w) - 2 * arm, off = (i + 0.5) * span / n - span / 2;
        if (fx !== 0) box(g, w - 0.24, 0.1, span / n - 0.03, C(1.12), x + fx * 0.04, y + off, seatH);
        else box(g, span / n - 0.03, 0.1, d - 0.24, C(1.12), x + off, y + fy * 0.04, seatH); }
      break;
    }
    case "tv_stand": {
      box(g, w, h, d, C(), x, y, 0);
      faceBox(along * 0.9, 0.012, h * 0.5, 0, mat(0x111214));
      for (const s of [-1, 1]) faceBox(0.08, 0.015, h * 0.72, s * along * 0.25, metal);
      break;
    }
    case "plant": {
      const potH = h * 0.32;
      cyl(g, w * 0.42, w * 0.32, potH, mat(0x7c6a5c, {roughness: 0.9}), x, y, 0, 18);
      const leaf = C();
      const blobs = [[0, 0, potH + h * 0.2, 0.17], [0.07, 0.03, potH + h * 0.38, 0.14], [-0.06, -0.04, potH + h * 0.45, 0.13], [0.0, 0.02, h - 0.12, 0.12], [-0.05, 0.06, potH + h * 0.28, 0.12]];
      for (const [bx, by, bz, br] of blobs) { const s = mesh(new THREE.IcosahedronGeometry(br * w / 0.35, 1), leaf); s.position.set(x + bx, bz, -(y + by)); g.add(s); }
      break;
    }
    case "lamp": {
      cyl(g, w / 2, w / 2, 0.03, dark, x, y, 0); cyl(g, 0.012, 0.012, h - 0.3, metal, x, y, 0.03);
      const shade = cyl(g, w * 0.32, w / 2, 0.3, mat(rgbHex(f.rgb).getHex(), {emissive: rgbHex(f.rgb), emissiveIntensity: 0.55, roughness: 0.9}), x, y, h - 0.3);
      shade.castShadow = false;
      break;
    }
    case "shelves": {
      const posts = C(0.9);
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) box(g, 0.03, h, 0.03, posts, x + sx * (w / 2 - 0.02), y + sy * (d / 2 - 0.02), 0);
      for (let i = 0; i < 4; i++) box(g, w, 0.025, d, C(), x, y, 0.08 + i * (h - 0.12) / 3);
      const cols = [0x7a6e60, 0x5f6670, 0x8a8578, 0x6b6259];
      for (let i = 0; i < 3; i++) for (let k = 0; k < 3; k++) { const bh = 0.12 + 0.08 * ((i + k) % 2);
        box(g, w * 0.7, bh, 0.25, mat(cols[(i + k) % 4]), x, y - d / 2 + 0.25 + k * (d - 0.4) / 2, 0.105 + i * (h - 0.12) / 3); }
      break;
    }
    case "toolbox": {
      box(g, w, h - 0.06, d, C(), x, y, 0); faceBox(along * 0.95, 0.01, (h - 0.06) * 0.62, 0, mat(0x3a1210));
      for (const s of [-1, 1]) box(g, 0.025, 0.06, 0.025, metal, x + s * w * 0.25, y, h - 0.06);
      box(g, w * 0.55, 0.02, 0.025, metal, x, y, h - 0.02);
      break;
    }
    case "barrel": {
      cyl(g, w / 2, w / 2, h, C(), x, y, 0, 28);
      for (const z of [0.12, h / 2, h - 0.12]) cyl(g, w / 2 + 0.008, w / 2 + 0.008, 0.03, C(0.7), x, y, z - 0.015, 28);
      break;
    }
    case "fence": {
      const n = Math.max(2, Math.round(w / 0.25));
      for (let i = 0; i <= n; i++) box(g, 0.07, h, 0.05, C(), x - w / 2 + i * w / n, y, 0);
      for (const z of [h * 0.25, h * 0.75]) box(g, w, 0.07, 0.03, C(0.9), x, y + 0.035, z);
      break;
    }
    case "planter": {
      box(g, w, h, d, C(), x, y, 0); box(g, w - 0.06, 0.02, d - 0.06, mat(0x3b2c22), x, y, h - 0.01);
      for (const [bx, by] of [[-0.1, -0.08], [0.1, 0.06], [0, 0.1], [0.05, -0.1]]) { const s = mesh(new THREE.IcosahedronGeometry(0.09, 1), mat(0x5d6b4c, {roughness: 0.95})); s.position.set(x + bx, h + 0.06, -(y + by)); g.add(s); }
      break;
    }
    case "bench": {
      const legs = C(0.7);
      box(g, w, 0.05, d, C(), x, y, h - 0.05);
      for (const sy of [-1, 1]) box(g, w - 0.08, h - 0.05, 0.05, legs, x, y + sy * (d / 2 - 0.1), 0);
      break;
    }
    case "grill": {
      for (let i = 0; i < 3; i++) { const a = i * 2 * PI / 3; const l = cyl(g, 0.012, 0.012, h * 0.6, C(1.4), x + Math.cos(a) * w * 0.3, y + Math.sin(a) * w * 0.3, 0, 8); }
      const bowl = mesh(new THREE.SphereGeometry(w / 2, 28, 16, 0, 2 * PI, PI / 2, PI / 2), C()); bowl.position.set(x, h * 0.78, -y); g.add(bowl);
      const lid = mesh(new THREE.SphereGeometry(w / 2, 28, 16, 0, 2 * PI, 0, PI / 2), C(1.1)); lid.scale.y = 0.85; lid.position.set(x, h * 0.78 + 0.01, -y); g.add(lid);
      break;
    }
    default: box(g, w, h, d, C(), x, y, 0);
  }
}
function buildRoom(key) {
  const R = ROOMS[key], B = D.rooms.bounds, g = new THREE.Group();
  const W = B.x_max - B.x_min, H = B.y_max - B.y_min, cx = (B.x_max + B.x_min) / 2, cy = (B.y_max + B.y_min) / 2;
  const ft = floorTex(R.floor.kind, R.floor.rgb); ft.repeat.set(W / (R.floor.kind === "tile" ? 1.2 : 1.6), H / (R.floor.kind === "tile" ? 1.2 : 1.6));
  const floor = mesh(new THREE.BoxGeometry(W, 0.08, H), [mat(0x1b1d22), mat(0x1b1d22), new THREE.MeshStandardMaterial({map: ft, roughness: R.floor.kind === "tile" ? 0.45 : 0.85}), mat(0x1b1d22), mat(0x15171b), mat(0x15171b)], false, true);
  floor.position.set(cx, -0.04, -cy); g.add(floor);
  const wallM = mat(rgbHex(R.wall_rgb).getHex(), {roughness: 0.95}), trim = mat(rgbHex(R.wall_rgb, 0.8).getHex());
  const outdoor = R.floor.kind === "grass";
  const wh = outdoor ? 0.0 : 1.25, t = 0.06;
  if (!outdoor) {
    box(g, W + 2 * t, wh, t, wallM, cx, B.y_max + t / 2, 0);              // back
    box(g, t, wh, H, wallM, B.x_min - t / 2, cy, 0);                       // left
    box(g, t, wh, H, wallM, B.x_max + t / 2, cy, 0);                       // right
    box(g, W, 0.08, 0.015, trim, cx, B.y_max - 0.008, 0);
    for (const s of [-1, 1]) box(g, 0.015, 0.08, H, trim, s < 0 ? B.x_min + 0.008 : B.x_max - 0.008, cy, 0);
    // window light on the back wall (decor, low saturation)
    const win = mesh(new THREE.PlaneGeometry(0.9, 0.5), new THREE.MeshBasicMaterial({color: 0xdfe6ee}), false, false);
    win.position.set(key === "workshop" ? -0.6 : 0.75, 1.0, -(B.y_max - 0.001)); if (key !== "living_room" || true) g.add(win);
    const fr = mat(0x2c3036); box(g, 0.96, 0.03, 0.02, fr, win.position.x, B.y_max - 0.01, 0.735); box(g, 0.96, 0.03, 0.02, fr, win.position.x, B.y_max - 0.01, 1.235);
  } else {
    for (const s of [-1, 1]) { const xx = s < 0 ? B.x_min : B.x_max; const n = 12;
      for (let i = 0; i <= n; i++) box(g, 0.06, 0.55, 0.06, wallM, xx, B.y_min + i * H / n, 0);
      box(g, 0.03, 0.05, H, wallM, xx, cy, 0.42); }
  }
  if (key === "living_room") {  // a round rug (decor) under the working area
    const rug = mesh(new THREE.CylinderGeometry(1.0, 1.0, 0.008, 48), mat(0x4a4540, {roughness: 1}), false, true); rug.position.set(0, 0.004, -0.55); g.add(rug);
  }
  for (const f of R.furniture) buildFurniture(g, f);
  g.userData.light = outdoor ? {hemi: 1.25, sun: 2.6, sky: 0xcfe3ff, grd: 0x3d5130, bg: 0x0b1016} : {hemi: 1.15, sun: 2.1, sky: 0xe9eef7, grd: 0x30261c, bg: 0x090b0f};
  return g;
}

// ============================================================ the robot dog (~20 cm, Bittle-sized)
function makeDog() {
  const root = new THREE.Group(), body = new THREE.Group(); root.add(body);
  const shell = mat(0xe9edf2, {roughness: 0.45}), darkM = mat(0x2a2f37, {roughness: 0.55}), joint = mat(0x3b414b, {roughness: 0.5});
  const add = (geo, m, x, y, z, p = body) => { const o = mesh(geo, m); o.position.set(x, y, z); p.add(o); return o; };
  add(new THREE.BoxGeometry(0.17, 0.045, 0.095), shell, 0, 0.098, 0);
  add(new THREE.BoxGeometry(0.15, 0.022, 0.085), darkM, 0, 0.068, 0);
  add(new THREE.BoxGeometry(0.06, 0.006, 0.05), mat(0x9aa3ad), -0.02, 0.123, 0);
  const head = new THREE.Group(); head.position.set(0.1, 0.11, 0); body.add(head);
  add(new THREE.BoxGeometry(0.055, 0.05, 0.065), shell, 0.012, 0.0, 0, head);
  add(new THREE.BoxGeometry(0.02, 0.03, 0.05), darkM, 0.045, -0.006, 0, head);
  const lensM = new THREE.MeshStandardMaterial({color: 0x0c1218, roughness: 0.15, metalness: 0.3, emissive: new THREE.Color(0x000000)});
  const lens = add(new THREE.CylinderGeometry(0.011, 0.011, 0.01, 18), lensM, 0.056, -0.004, 0, head); lens.rotation.z = PI / 2;
  for (const s of [-1, 1]) { const e = add(new THREE.ConeGeometry(0.01, 0.026, 8), darkM, 0.0, 0.034, s * 0.02, head); e.rotation.x = s * 0.25; }
  const legs = [];
  for (const [lx, lz] of [[0.065, 0.052], [0.065, -0.052], [-0.065, 0.052], [-0.065, -0.052]]) {
    const hip = new THREE.Group(); hip.position.set(lx, 0.085, lz); body.add(hip);
    add(new THREE.BoxGeometry(0.022, 0.045, 0.016), shell, 0, -0.022, 0, hip);
    const knee = new THREE.Group(); knee.position.set(0, -0.045, 0); hip.add(knee);
    add(new THREE.SphereGeometry(0.009, 10, 8), joint, 0, 0, 0, knee);
    add(new THREE.BoxGeometry(0.016, 0.042, 0.013), darkM, 0, -0.021, 0, knee);
    legs.push({hip, knee});
  }
  const tail = new THREE.Group(); tail.position.set(-0.085, 0.11, 0); body.add(tail);
  const ant = add(new THREE.CylinderGeometry(0.003, 0.003, 0.07, 6), darkM, 0, 0.035, 0, tail);
  const tipM = new THREE.MeshStandardMaterial({color: 0x99a3ad, emissive: new THREE.Color(0x000000), roughness: 0.4});
  const tip = add(new THREE.SphereGeometry(0.008, 12, 10), tipM, 0, 0.072, 0, tail);
  tail.rotation.z = 0.5;
  // view cone (70 deg camera field of view), flat on the floor
  const coneGeo = new THREE.CircleGeometry(0.62, 40, -35 * PI / 180, 70 * PI / 180);
  const coneM = new THREE.MeshBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.07, depthWrite: false});
  const gaze = new THREE.Group(); gaze.position.set(0.1, 0, 0); root.add(gaze);
  const cone = new THREE.Mesh(coneGeo, coneM); cone.rotation.x = -PI / 2; cone.position.set(0.02, 0.004, 0); gaze.add(cone);
  const edgeGeo = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0.62 * Math.cos(0.611), 0.62 * Math.sin(0.611), 0), new THREE.Vector3(0, 0, 0), new THREE.Vector3(0.62 * Math.cos(-0.611), 0.62 * Math.sin(-0.611), 0)]);
  const edges = new THREE.Line(edgeGeo, new THREE.LineBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.18})); edges.rotation.x = -PI / 2; edges.position.copy(cone.position); gaze.add(edges);
  // soft contact shadow
  const blob = new THREE.Mesh(new THREE.PlaneGeometry(0.3, 0.2), new THREE.MeshBasicMaterial({map: glowTex, color: 0x000000, transparent: true, opacity: 0.45, depthWrite: false}));
  blob.rotation.x = -PI / 2; blob.position.y = 0.002; root.add(blob);
  return {root, body, head, legs, tail, tipM, lensM, coneM, edges, gaze};
}

// ============================================================ the objects (sim colours; footprint radius OBJ_R)
function makeObject(name, ghost) {
  const g = new THREE.Group(), col = rgbHex(D.colours[name].map(c => c / 255));
  const M = ghost ? new THREE.MeshBasicMaterial({color: col, transparent: true, opacity: 0.22, depthWrite: false, wireframe: false})
                  : new THREE.MeshStandardMaterial({color: col, roughness: 0.42, metalness: 0.0});
  const M2 = ghost ? M : new THREE.MeshStandardMaterial({color: rgbHex(D.colours[name].map(c => c / 255), 0.7), roughness: 0.6});
  const add = (geo, m, x, y, z) => { const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.castShadow = !ghost; o.receiveShadow = !ghost; g.add(o); return o; };
  const R = D.objR;
  if (name === "apple") {
    const a = add(new THREE.SphereGeometry(R * 0.78, 32, 24), M, 0, R * 0.72, 0); a.scale.set(1, 0.9, 1);
    add(new THREE.CylinderGeometry(0.004, 0.006, 0.05, 6), ghost ? M : mat(0x4a3322), 0, R * 1.42 + 0.012, 0);
    const lf = add(new THREE.SphereGeometry(0.02, 10, 6), ghost ? M : mat(0x4f7a3a), 0.022, R * 1.45 + 0.012, 0); lf.scale.set(1.4, 0.3, 0.7); lf.rotation.z = -0.4;
  } else if (name === "bowl") {
    const pts = []; for (let i = 0; i <= 12; i++) { const k = i / 12; pts.push(new THREE.Vector2(R * (0.45 + 0.55 * Math.sin(k * PI / 2)), 0.075 * (1 - Math.cos(k * PI / 2)) + 0.004)); }
    const b = add(new THREE.LatheGeometry(pts, 40), ghost ? M : new THREE.MeshStandardMaterial({color: col, roughness: 0.35, side: THREE.DoubleSide}), 0, 0, 0);
    add(new THREE.CylinderGeometry(R * 0.45, R * 0.42, 0.006, 32), M2, 0, 0.003, 0);
  } else if (name === "card") {
    const c = add(new THREE.BoxGeometry(R * 1.8, R * 1.3, 0.012), M, 0, R * 0.65 + 0.03, 0);
    add(new THREE.BoxGeometry(R * 1.2, 0.03, 0.06), M2, 0, 0.015, 0);
  } else if (name === "cup") {
    add(new THREE.CylinderGeometry(R * 0.62, R * 0.52, 0.11, 32, 1, true), ghost ? M : new THREE.MeshStandardMaterial({color: col, roughness: 0.3, side: THREE.DoubleSide}), 0, 0.055, 0);
    add(new THREE.CylinderGeometry(R * 0.52, R * 0.52, 0.006, 32), M2, 0, 0.003, 0);
    const h = add(new THREE.TorusGeometry(0.03, 0.007, 8, 20, PI), M, R * 0.6, 0.06, 0); h.rotation.z = -PI / 2;
  } else {
    add(new THREE.BoxGeometry(R * 1.4, R * 1.4, R * 1.4), M, 0, R * 0.7, 0);
  }
  return g;
}
function makeHalo(name) {
  const col = new THREE.Color().setRGB(...D.colours[name].map(c => c / 255), THREE.SRGBColorSpace).lerp(new THREE.Color(1, 1, 1), 0.15);
  const g = new THREE.Group();
  const disc = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({map: glowTex, color: col, transparent: true, opacity: 0, depthWrite: false, toneMapped: false}));
  disc.rotation.x = -PI / 2; disc.position.y = 0.006; g.add(disc);
  const ring = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({map: ringTex, color: col, transparent: true, opacity: 0, depthWrite: false, toneMapped: false}));
  ring.rotation.x = -PI / 2; ring.position.y = 0.007; g.add(ring);
  g.userData = {disc, ring};
  return g;
}
function sprite(color, size) {
  const s = new THREE.Sprite(new THREE.SpriteMaterial({map: glowTex, color, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false}));
  s.scale.set(size, size, 1); s.visible = false; return s;
}

// ============================================================ a world = one run's 3D scene
class World {
  constructor(run) {
    this.run = run;
    const sc = this.scene = new THREE.Scene();
    sc.background = new THREE.Color(0x090b0f);
    this.hemi = new THREE.HemisphereLight(0xe9eef7, 0x30261c, 1.1); sc.add(this.hemi);
    const L = this.sun = new THREE.DirectionalLight(0xfff0dc, 2.0);
    L.position.set(1.8, 4.5, 1.6); L.target.position.set(0, 0, -0.8); L.castShadow = true;
    L.shadow.mapSize.set(2048, 2048); Object.assign(L.shadow.camera, {left: -2.6, right: 2.6, top: 2.6, bottom: -2.6, near: 0.5, far: 12});
    L.shadow.bias = -0.0005; L.shadow.normalBias = 0.02; L.shadow.radius = 3;
    sc.add(L, L.target);
    this.fill = new THREE.DirectionalLight(0xbfd4ff, 0.35); this.fill.position.set(-3, 2, 2); sc.add(this.fill);
    this.rooms = {}; this.roomKey = null;
    this.dog = makeDog(); sc.add(this.dog.root);
    this.objs = {}; this.ghosts = {}; this.halos = {};
    for (const n of OBJ_ALL) {
      const o = makeObject(n, false); o.visible = false; sc.add(o); this.objs[n] = o;
      const g = makeObject(n, true); g.visible = false; sc.add(g); this.ghosts[n] = g;
      const h = makeHalo(n); sc.add(h); this.halos[n] = h;
    }
    // effects
    this.cube = mesh(new THREE.BoxGeometry(0.035, 0.035, 0.035), new THREE.MeshStandardMaterial({color: 0xfff3dc, emissive: new THREE.Color(AMBER), emissiveIntensity: 0.9, roughness: 0.3}));
    this.cube.visible = false; sc.add(this.cube);
    this.burst = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({map: ringTex, color: new THREE.Color(AMBER), transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false}));
    this.burst.rotation.x = -PI / 2; this.burst.position.y = 0.01; sc.add(this.burst);
    this.glowUs = sprite(new THREE.Color(AMBER), 0.4); sc.add(this.glowUs);
    this.glowSelf = sprite(new THREE.Color(CYAN), 0.4); sc.add(this.glowSelf);
    this.rings = [0, 1, 2].map(() => { const m = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({map: ringTex, color: new THREE.Color(CYAN), transparent: true, opacity: 0, depthWrite: false, blending: THREE.AdditiveBlending, toneMapped: false})); m.rotation.x = -PI / 2; sc.add(m); return m; });
    this.orbs = [0, 1, 2, 3, 4].map(i => { const s = sprite(new THREE.Color(CYAN), 0.09 - i * 0.012); sc.add(s); return s; });
    this.ghostGlow = sprite(new THREE.Color(CYAN), 0.5); sc.add(this.ghostGlow);
    this.spark = [];
    for (let i = 0; i < 14; i++) { const s = sprite(new THREE.Color(CYAN), 0.05); sc.add(s); this.spark.push(s); }
    this.trailGeo = new THREE.BufferGeometry(); this.trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 400), 3));
    this.trail = new THREE.Line(this.trailGeo, new THREE.LineBasicMaterial({color: 0xffffff, transparent: true, opacity: 0.55}));
    this.trail.frustumCulled = false; sc.add(this.trail);
  }
  setRoom(key) {
    if (this.roomKey === key) return;
    if (this.roomKey) this.rooms[this.roomKey].visible = false;
    if (!this.rooms[key]) { this.rooms[key] = buildRoom(key); this.scene.add(this.rooms[key]); }
    const g = this.rooms[key]; g.visible = true; this.roomKey = key;
    const L = g.userData.light;
    this.hemi.intensity = L.hemi; this.hemi.color.setHex(L.sky); this.hemi.groundColor.setHex(L.grd);
    this.sun.intensity = L.sun; this.scene.background.setHex(L.bg);
  }
  // returns label specs for the overlay
  update(S, t) {
    const labels = [], run = this.run;
    const P = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
    // ---- dog
    const dg = this.dog, [x, y, h] = S.dog;
    dg.root.position.set(x, 0, -y); dg.root.rotation.y = h;
    const still = !S.moving && !S.turning;
    const bob = REDUCED ? 0 : (still ? 0.0025 * Math.sin(t * 2 * PI / 1.7) : 0.004 * Math.abs(Math.sin(S.gait)));
    dg.body.position.y = bob;
    const amp = S.moving ? 0.55 : (S.turning ? 0.3 : 0);
    dg.legs.forEach((L, i) => {
      const ph = S.gait * 2 + ((i === 0 || i === 3) ? 0 : PI);
      L.hip.rotation.z = amp * Math.sin(ph) * (i < 2 ? 1 : -1);
      L.knee.rotation.z = (i < 2 ? -0.35 : 0.35) * (1 + (amp ? 0.6 * Math.max(0, Math.sin(ph + 0.6)) : 0));
    });
    let look = 0, perkUs = 0, perkSelf = 0;
    if (S.lookU != null) look = bump(clamp((S.lookU - S.dropT * 0.6) / Math.max(0.3, 1.2 * S.k)));
    dg.head.rotation.z = -0.12 * look;
    const yaw = S.headYaw || 0; dg.head.rotation.y = yaw; dg.gaze.rotation.y = yaw;
    for (const fx of S.fx) {
      if (fx.type === "sugar") perkUs = Math.max(perkUs, 1 - clamp((fx.u - 0.3) / 1.0));
      if (fx.type === "self") perkSelf = Math.max(perkSelf, (1 - clamp(fx.u / (1.2 * fx.k + 0.2))) * Math.min(1, fx.s));
    }
    dg.tail.rotation.z = 0.5 - 0.45 * Math.max(perkUs, perkSelf) + (still && !REDUCED ? 0.05 * Math.sin(t * 3) : 0);
    dg.tipM.emissive.set(perkSelf > perkUs ? CYAN : AMBER); dg.tipM.emissiveIntensity = 2.2 * Math.max(perkUs, perkSelf);
    dg.lensM.emissive.set(CYAN); dg.lensM.emissiveIntensity = 1.5 * perkSelf;
    const inTraining = S.st !== "intro" && !S.st.startsWith("test") && S.st !== "final";
    dg.coneM.opacity = 0.05 + (S.objs.length ? 0.05 : 0) + 0.05 * look;
    dg.edges.material.opacity = 0.14 + 0.12 * look;
    const headW = () => { const v = new THREE.Vector3(); dg.head.getWorldPosition(v); return v; };
    dg.root.updateMatrixWorld(true);
    const hp = headW();

    // ---- objects
    for (const n of OBJ_ALL) { this.objs[n].visible = false; this.ghosts[n].visible = false; const hh = this.halos[n].userData; hh.disc.material.opacity = 0; hh.ring.material.opacity = 0; }
    const valOf = n => { const j = NAMES.indexOf(n); return j < 0 ? 0 : S.values[j]; };
    const halo = (n, px, py, a) => {
      const v = valOf(n), k = clamp(v / V_REF), H = this.halos[n].userData;
      this.halos[n].position.set(px, 0, -py);
      const s = 0.3 + 0.35 * Math.sqrt(k);
      H.disc.scale.set(s, s, 1); H.disc.material.opacity = 0.9 * Math.sqrt(k) * a;
      H.ring.scale.set(s * 0.85, s * 0.85, 1); H.ring.material.opacity = 0.9 * Math.sqrt(k) * a * (0.75 + 0.25 * Math.sin(t * 3));
    };
    for (const o of S.objs) {
      const m = this.objs[o.name]; m.visible = true;
      let yy = 0, sc = 1, a = o.a;
      if (o.dropU != null) { const u = clamp(o.dropU); yy = 0; sc = 0.35 + 0.65 * eOut(u); a = Math.min(a, clamp(u * 2)); }
      if (o.leaveU != null) { const u = eIO(o.leaveU); yy = 0.18 * u; sc = 1 - 0.35 * u; a = 1 - clamp(u * 1.4); }
      if (S.st.startsWith("test") && o.a < 1) { yy = 0; sc = 0.35 + 0.65 * o.a; }
      m.position.set(o.x, yy, -o.y); m.scale.set(sc, sc, sc);
      if (o.name === "card") m.rotation.y = Math.atan2(o.x - S.dog[0], o.y - S.dog[1]) * 0 + Math.atan2(-(S.dog[0] - o.x), (S.dog[1] - o.y)) + PI;
      m.visible = a > 0.02;
      if (o.leaveU == null) halo(o.name, o.x, o.y, clamp(a));
      labels.push({key: "o" + o.name, p: P(o.x, o.y, 0), text: o.name, cls: "obj", dy: 30, a: clamp(a) * (o.leaveU != null ? 1 - o.leaveU : 1)});
    }
    if (S.ghost && S.ghost.a > 0.01) {
      const g = this.ghosts[S.ghost.name]; g.visible = true; g.position.set(S.ghost.x, 0, -S.ghost.y);
      g.children.forEach(c => c.material.opacity = 0.22 * S.ghost.a);
      halo(S.ghost.name, S.ghost.x, S.ghost.y, S.ghost.a);
      if (!S.ff) labels.push({key: "g", p: P(S.ghost.x, S.ghost.y, 0), text: "(memory: " + S.ghost.name + ")", cls: "note", dy: 30, a: S.ghost.a * 0.9});
    }
    // ---- effects
    this.cube.visible = false; this.burst.material.opacity = 0; this.glowUs.visible = false; this.glowSelf.visible = false;
    this.rings.forEach(r => r.material.opacity = 0); this.orbs.forEach(o => o.visible = false); this.ghostGlow.visible = false;
    this.spark.forEach(s => s.visible = false);
    for (const fx of S.fx) {
      if (fx.type === "sugar") {
        const fall = 0.32;
        if (fx.u < fall) { this.cube.visible = true; const k = fx.u / fall; this.cube.position.set(x, 0.9 - 0.77 * k * k, -y); this.cube.rotation.set(k * 3, k * 2, 0); }
        else {
          const u = fx.u - fall;
          if (u < 0.25) { this.cube.visible = true; this.cube.position.set(x, 0.13, -y); this.cube.scale.setScalar(1 - u / 0.25); } else this.cube.scale.setScalar(1);
          const e = clamp(u / 0.9);
          this.burst.position.set(x, 0.01, -y); const bs = 0.2 + 0.9 * eOut(e); this.burst.scale.set(bs, bs, 1); this.burst.material.opacity = 0.75 * (1 - e);
          this.glowUs.visible = true; this.glowUs.position.set(x, 0.12, -y); const gs = 0.25 + 0.35 * bump(clamp(u / 0.8)); this.glowUs.scale.set(gs, gs, 1); this.glowUs.material.opacity = 0.55 * (1 - clamp(u / 1.1));
          if (u < 1.5) labels.push({key: "us", p: P(x, y, 0.2), text: "+ reward from us", cls: "tag us", dy: 26 + 40 * eOut(u / 1.5), a: 1 - clamp((u - 1.1) / 0.4)});
        }
      }
      if (fx.type === "self" || fx.type === "pe") {
        const isSelf = fx.type === "self";
        const col = isSelf ? CYAN : "#c9d0da";
        const k = fx.k, s = fx.s;
        const dur = 0.9 * k + 0.3;
        const e = clamp(fx.u / dur);
        // head glow + rings from the head
        const gl = isSelf ? this.glowSelf : this.glowUs;
        if (!isSelf) gl.material.color.set(col);
        gl.visible = true; gl.position.copy(hp); const gs = 0.12 + 0.35 * s * bump(clamp(fx.u / (0.7 * k + 0.2))); gl.scale.set(gs, gs, 1); gl.material.opacity = 0.95 * (1 - e);
        this.rings.forEach((r, i) => {
          const u = clamp((fx.u - i * 0.12 * k) / dur); if (u <= 0 || u >= 1) return;
          r.material.color.set(col); r.position.set(hp.x, 0.012, hp.z); const rs = 0.08 + 0.75 * s * eOut(u); r.scale.set(rs, rs, 1); r.material.opacity = 0.85 * (1 - u) * Math.min(1, 0.4 + s);
        });
        if (fx.to) {  // travels back to the memory of what came before
          const a = clamp((fx.u - 0.1 * k) / (0.55 * k + 0.15));
          const src = fx.from ? P(fx.from.x, fx.from.y, 0.12) : hp;
          const to = P(fx.to.x, fx.to.y, 0.1), mid = src.clone().lerp(to, 0.5); mid.y += 0.3;
          this.orbs.forEach((o, i) => {
            const u = clamp(a - i * 0.045); if (a <= 0 || u >= 1 || a >= 1.2) return;
            const p = new THREE.Vector3(); const q = 1 - u;
            p.set(q * q * src.x + 2 * q * u * mid.x + u * u * to.x, q * q * src.y + 2 * q * u * mid.y + u * u * to.y, q * q * src.z + 2 * q * u * mid.z + u * u * to.z);
            o.material.color.set(col); o.visible = true; o.position.copy(p); o.material.opacity = (1 - i * 0.17) * Math.min(1, 0.4 + s);
          });
          if (a >= 1) { const u2 = clamp((fx.u - (0.65 * k + 0.25)) / 0.9); this.ghostGlow.material.color.set(col); this.ghostGlow.visible = u2 < 1; this.ghostGlow.position.copy(to); const gg = 0.25 + 0.4 * s * eOut(u2); this.ghostGlow.scale.set(gg, gg, 1); this.ghostGlow.material.opacity = 0.9 * (1 - u2); }
        }
        if (isSelf && fx.counted && fx.u < (fx.ff ? 0.6 : 1.6) + 0.1) labels.push({key: "self", p: hp.clone().setY(0.2), text: "+ self-reward", cls: "tag self", dy: 26 + 34 * eOut(fx.u / 1.6), a: 1 - clamp((fx.u - (fx.ff ? 0.45 : 1.2)) / 0.3), raw: true});
        if (!isSelf && !fx.ff && fx.u < 1.6) labels.push({key: "pe", p: hp.clone().setY(0.2), text: "prediction error", cls: "tag pe", dy: 26 + 34 * eOut(fx.u / 1.6), a: 1 - clamp((fx.u - 1.2) / 0.3), raw: true});
      }
      if (fx.type === "nosig" && fx.u < (fx.ff ? 0.5 : 1.6)) labels.push({key: "nosig", p: hp.clone().setY(0.2), text: "no self-reward signal", cls: "tag none", dy: 30, a: 1 - clamp((fx.u - (fx.ff ? 0.35 : 1.2)) / 0.3), raw: true});
      if (fx.type === "learned") {
        const n = fx.name, isApple = n === "apple";
        let txt, cls;
        if (run.kind === "net") { txt = "learned: " + n; cls = "tag learn neutral"; }
        else if (isApple) { txt = "learned: apple — we rewarded it"; cls = "tag learn us"; }
        else if (n === "bowl" || n === "card") { txt = "learned: " + n + " — taught itself"; cls = "tag learn"; }
        else { txt = "valued: " + n; cls = "tag learn neutral"; }
        labels.push({key: "learn" + n, p: P(0, 0.25, 0.32), text: txt, cls, dy: 10 + 16 * eOut(fx.u / 0.5), a: clamp(fx.u / 0.2) * (1 - clamp((fx.u - 1.6) / 0.4))});
      }
    }
    // stage-end "not learned" contrast
    if (S.f && S.f.k === "end" && STAGE_TARGET[S.f.st] && S.f.tr[0] === S.f.tr[1]) {
      const n = STAGE_TARGET[S.f.st], j = NAMES.indexOf(n);
      if (S.f.v[j] < run.thr) { const u = t - TL.fT[S.fi]; labels.push({key: "miss", p: P(0, 0.25, 0.32), text: n + ": not learned", cls: "tag miss", dy: 10, a: clamp(u / 0.2)}); }
    }
    // ---- test: trail, arrival, verdict
    const pos = this.trailGeo.attributes.position;
    if (S.trail) {
      const n = Math.min(400, S.trail.length);
      for (let i = 0; i < n; i++) { const q = S.trail[S.trail.length - n + i]; pos.setXYZ(i, q[0], 0.006, -q[1]); }
      this.trailGeo.setDrawRange(0, n); pos.needsUpdate = true; this.trail.visible = n > 1;
    } else this.trail.visible = false;
    if (S.done && S.test) {
      const res = S.st === "test_box" ? run.box : (S.st === "final" ? (TL.segs[TL.segs.length - 2].st === "test_box" ? run.box : run.card) : run.card);
      const u = S.since;
      if (res.reached) {
        const tgt = S.objs[0];
        this.spark.forEach((s, i) => { const a = i / this.spark.length * 2 * PI, e = clamp(u / 1.4); if (e >= 1 && S.st !== "final") return;
          const ee = S.st === "final" ? 0.6 + 0.05 * Math.sin(t * 2 + i) : eOut(e);
          s.visible = true; s.position.set(tgt.x + Math.cos(a) * 0.25 * ee, 0.06 + 0.25 * ee * (0.5 + 0.5 * Math.sin(i * 1.7)), -tgt.y - Math.sin(a) * 0.25 * ee);
          s.material.opacity = S.st === "final" ? 0.5 : 1 - e; });
      } else if (u > 0) {
        labels.push({key: "q", p: P(x, y, 0.18), text: "?", cls: "q", dy: 10 + (REDUCED ? 0 : 4 * Math.sin(t * 4)), a: clamp(u / 0.4)});
      }
    }
    return labels;
  }
}

// ============================================================ layout, views, overlay
const stageEl = document.getElementById("stage"), worldEl = document.getElementById("world"), viewsEl = document.getElementById("views");
const WW = 1250, WH = 806;
let SCALE = 1;
function fitStage() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080); SCALE = s;
  stageEl.style.transform = `translate(${(innerWidth - 1920 * s) / 2}px, ${(innerHeight - 1080 * s) / 2}px) scale(${s})`;
  resizeGL(); drawGraphs(true);
}
const renderer = new THREE.WebGLRenderer({canvas: document.getElementById("gl"), antialias: true, powerPreference: "high-performance"});
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.9;
renderer.outputColorSpace = THREE.SRGBColorSpace;
let PX = 1;
function resizeGL() {
  PX = Math.min(2, (window.devicePixelRatio || 1)) * SCALE;
  renderer.setPixelRatio(1); renderer.setSize(Math.round(WW * PX), Math.round(WH * PX), false);
  const c = renderer.domElement; c.style.width = WW + "px"; c.style.height = WH + "px";
}
const WORLDS = Object.fromEntries(RUNS.map(r => [r.id, new World(r)]));
let VIEWS = [];
function makeView(run, rect, label, sub) {
  const el = document.createElement("div"); el.className = "view";
  Object.assign(el.style, {left: rect.x + "px", top: rect.y + "px", width: rect.w + "px", height: rect.h + "px"});
  const lab = document.createElement("div"); lab.className = "vlab"; lab.innerHTML = label + (sub ? "<small>" + sub + "</small>" : ""); el.appendChild(lab);
  const cam = document.createElement("div"); cam.className = "cam";
  const cv = document.createElement("canvas"); cv.width = D.camW; cv.height = D.camH;
  const z = rect.w > 900 ? 3 : 2; cv.style.width = D.camW * z + "px"; cv.style.height = D.camH * z + "px";
  const sp = document.createElement("span"); sp.textContent = "what the brain sees";
  cam.appendChild(cv); cam.appendChild(sp); el.appendChild(cam);
  const ff = document.createElement("div"); ff.className = "ff"; ff.textContent = PACE.ffLabel; el.appendChild(ff);
  const ver = document.createElement("div"); ver.className = "verdict"; el.appendChild(ver);
  viewsEl.appendChild(el);
  const camera = new THREE.PerspectiveCamera(38, rect.w / rect.h, 0.05, 40);
  return {run, world: WORLDS[run.id], rect, el, cv, ctx: cv.getContext("2d"), ff, ver, camera, labels: {}, camState: null, lastImg: -2};
}
let COMPARE = "none";
function setCompare(c) {
  if (c === "net" && !HAS_NET) c = "none";
  if (!BY[c]) c = "none";
  COMPARE = c; document.getElementById("cmp").value = c;
  viewsEl.innerHTML = ""; VIEWS = [];
  const sub = D.real ? "FlyWire mushroom-body wiring" : "synthetic wiring";
  if (c === "none") VIEWS.push(makeView(FLY, {x: 0, y: 0, w: WW, h: WH}, "Fly brain · self-reward ON", ""));
  else {
    const w2 = (WW - 2) / 2;
    VIEWS.push(makeView(FLY, {x: 0, y: 0, w: w2, h: WH}, "Fly brain", "self-reward ON"));
    const b = BY[c];
    VIEWS.push(makeView(b, {x: w2 + 2, y: 0, w: w2, h: WH}, c === "cut" ? "Same brain" : "Standard neural network",
      c === "cut" ? "self-reward loop cut" : "same size, same experience"));
    const sep = document.createElement("div"); sep.className = "vsep"; sep.style.left = w2 + "px"; viewsEl.appendChild(sep);
  }
  const tFrac = TL ? T / TL.T : 0, st = TL ? segAt(T).st : null, rel = TL ? T - segAt(T).t0 : 0;
  buildTL([FLY].concat(c === "none" ? [] : [BY[c]]));
  if (st) { const s = TL.segs.find(q => q.st === st); T = s ? Math.min(s.t1, s.t0 + rel) : tFrac * TL.T; }
  document.getElementById("side").classList.toggle("tight", c === "net");
  buildLearnList(); setFootnote(); buildMontage(); drawGraphs(true);
}

// ============================================================ camera framing (eases between shots)
function framing(S, aspect) {
  let tx = 0, ty = 0.32, dist = 1.55, az = 0.42, el = 0.6;
  const st = S.st, seg = S.seg;
  if (st === "intro") { const u = clamp((S.t - seg.t0) / PACE.intro); dist = lerp(4.8, 3.3, eIO(u)); az = lerp(0.75, 0.4, eIO(u)); el = lerp(0.62, 0.48, eIO(u)); ty = 0.75; }
  else if (st.startsWith("test") || st === "final") {
    const [x, y] = S.dog; tx = lerp(0, x, 0.5); ty = lerp(0.85, y, 0.35); dist = 2.6; az = 0.28; el = 0.55;
    if (S.t < seg.tc) { dist = 3.6; el = 0.58; }
    if (st === "final") { dist = 2.6; az = 0.3 + 0.08 * Math.sin((S.t - seg.t0) * 0.35); }
  } else {
    const wide = S.t < seg.tc + 0.2;
    dist = wide ? 3.8 : (S.ff ? 2.6 : 2.25); el = wide ? 0.6 : 0.42; az = wide ? 0.5 : 0.36; ty = wide ? 0.8 : 0.55;
  }
  if (aspect < 1.25) dist *= 1.25 / aspect * 0.92;
  return {tx, ty, dist, az, el};
}
function placeCamera(v, S, dt, snap) {
  const f = framing(S, v.rect.w / v.rect.h);
  if (!v.camState || snap) v.camState = Object.assign({}, f);
  else { const k = 1 - Math.exp(-dt * 2.2); for (const key in f) v.camState[key] = lerp(v.camState[key], f[key], k); }
  const c = v.camState, cam = v.camera;
  const tgt = new THREE.Vector3(c.tx, 0.04, -c.ty);
  cam.position.set(tgt.x + Math.sin(c.az) * Math.cos(c.el) * c.dist, tgt.y + Math.sin(c.el) * c.dist, tgt.z + Math.cos(c.az) * Math.cos(c.el) * c.dist);
  cam.lookAt(tgt); cam.aspect = v.rect.w / v.rect.h; cam.updateProjectionMatrix();
}

// ============================================================ room per stage
const ENV_KEYS = Object.keys(ROOMS);
let ENV = "auto";
function roomFor(st) {
  if (ENV !== "auto") return ENV;
  const m = D.rooms.stage_rooms;
  if (st === "intro") return m.teach;
  if (st.startsWith("test") || st === "final") return m.test;
  return m[st] || m.teach;
}
const envSel = document.getElementById("env");
envSel.innerHTML = '<option value="auto">Story (changes per step)</option>' + ENV_KEYS.map(k => `<option value="${k}">${ROOMS[k].label}</option>`).join("");

// ============================================================ labels overlay
const _v = new THREE.Vector3();
function drawLabels(v, specs) {
  const seen = new Set();
  for (const s of specs) {
    let el = v.labels[s.key];
    if (!el) { el = document.createElement("div"); v.el.appendChild(el); v.labels[s.key] = el; }
    if (el.className !== "lab " + s.cls) el.className = "lab " + s.cls;
    if (el.textContent !== s.text) el.textContent = s.text;
    _v.copy(s.p).project(v.camera);
    const px = (_v.x * 0.5 + 0.5) * v.rect.w, py = (-_v.y * 0.5 + 0.5) * v.rect.h - (s.dy || 0);
    el.style.transform = `translate(${px.toFixed(1)}px, ${py.toFixed(1)}px) translate(-50%, -100%)`;
    el.style.opacity = clamp(s.a == null ? 1 : s.a).toFixed(3);
    seen.add(s.key);
  }
  for (const k in v.labels) if (!seen.has(k)) v.labels[k].style.opacity = 0;
}

// ============================================================ camera strip (the model's real input)
const IMGC = {};
function camImage(i) {
  if (IMGC[i]) return IMGC[i];
  const c = document.createElement("canvas"); c.width = D.camW; c.height = D.camH; const g = c.getContext("2d");
  const id = g.createImageData(D.camW, D.camH), bin = atob(D.imgs[i]);
  for (let p = 0, q = 0; p < D.camW * D.camH; p++) { id.data[q++] = bin.charCodeAt(p * 3); id.data[q++] = bin.charCodeAt(p * 3 + 1); id.data[q++] = bin.charCodeAt(p * 3 + 2); id.data[q++] = 255; }
  g.putImageData(id, 0, 0); return (IMGC[i] = c);
}
function drawCam(v, img) {
  if (v.lastImg === img) return; v.lastImg = img;
  const g = v.ctx; g.imageSmoothingEnabled = false;
  if (img < 0) { const gr = g.createLinearGradient(0, 0, 0, D.camH); gr.addColorStop(0, "#7c7c7c"); gr.addColorStop(1, "#9a9a9a"); g.fillStyle = gr; g.fillRect(0, 0, D.camW, D.camH); }
  else g.drawImage(camImage(img), 0, 0);
}

// ============================================================ graphs (2D canvas)
const g1 = document.getElementById("g1"), g2 = document.getElementById("g2");
function fitCanvas(cv) {
  const w = cv.clientWidth || 574, h = cv.clientHeight || 100, px = Math.min(2, devicePixelRatio || 1) * SCALE * 1.0;
  const W = Math.round(w * px), H = Math.round(h * px);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const g = cv.getContext("2d"); g.setTransform(px, 0, 0, px, 0, 0); g.clearRect(0, 0, w, h); return {g, w, h};
}
const FONT = (s, w = 500) => `${w} ${s}px -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", Roboto, Helvetica, Arial, sans-serif`;
const PHASE_SHORT = D.source === "together" ? {teach: "training", A: "apple + bowl", B: "bowl + card", ctrl: "box", test_card: "test", test_box: "test 2"}
  : {teach: "reward once", A: "bowl → apple", B: "card → bowl", ctrl: "box", test_card: "test", test_box: "test 2"};
function bands(g, X, top, bot, labels) {
  TL.segs.forEach((s, i) => {
    if (!PHASE_SHORT[s.st]) return;
    const x0 = X(s.t0), x1 = X(s.t1);
    g.fillStyle = i % 2 ? "rgba(255,255,255,0.028)" : "rgba(255,255,255,0.055)"; g.fillRect(x0, top, x1 - x0, bot - top);
    if (labels) { g.fillStyle = "#6c7584"; g.font = FONT(13.5); g.textAlign = "center"; g.textBaseline = "top"; g.fillText(PHASE_SHORT[s.st], (x0 + x1) / 2, 2); }
  });
}
let lastG = -1;
function drawGraphs(force) {
  if (!TL) return;
  if (!force && Math.abs(T - lastG) < 1e-4) return; lastG = T;
  const base = COMPARE === "none" ? null : BY[COMPARE];
  // ---- values
  {
    const {g, w, h} = fitCanvas(g1), L = 6, R = 100, top = 22, bot = h - 6;
    const X = t => L + (w - L - R) * t / TL.T;
    const runs = [FLY].concat(base ? [base] : []);
    let vmax = 0, vmin = 0;
    for (const r of runs) for (const k of r._kv) for (const x of k.v) { vmax = Math.max(vmax, x); vmin = Math.min(vmin, x); }
    vmax = Math.min(vmax, Math.max(1.1, FLY.applePost * 1.6)) * 1.08; vmin = Math.max(vmin, -0.5) * 1.1;
    const Y = v => bot - (bot - top) * (clamp(v, vmin, vmax) - vmin) / (vmax - vmin);
    bands(g, X, top, bot, true);
    g.strokeStyle = "#2a313c"; g.lineWidth = 1; g.beginPath(); g.moveTo(L, Y(0) + 0.5); g.lineTo(w - R, Y(0) + 0.5); g.stroke();
    // threshold
    g.setLineDash([3, 4]); g.strokeStyle = "#596272"; g.beginPath(); g.moveTo(L, Y(FLY.thr)); g.lineTo(w - R, Y(FLY.thr)); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#6c7584"; g.font = FONT(12.5); g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("learned", L + 3, Y(FLY.thr) - 2);
    const N = 360, tEnd = T;
    const ends = [];
    runs.forEach((r, ri) => {
      NAMES.forEach((n, j) => {
        g.strokeStyle = rgbCss(n); g.lineWidth = ri ? 1.6 : 2.6; g.globalAlpha = ri ? 0.7 : 1; g.setLineDash(ri ? [5, 4] : []);
        if (n === "card") { g.strokeStyle = "rgb(84,96,255)"; }
        g.beginPath();
        for (let i = 0; i <= N; i++) { const t = tEnd * i / N, v = valueAt(r, t)[j]; i ? g.lineTo(X(t), Y(v)) : g.moveTo(X(t), Y(v)); }
        g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        const lt = r._learnT[n];
        if (lt != null && lt <= tEnd) { const v = valueAt(r, lt)[j]; g.fillStyle = n === "card" ? "rgb(84,96,255)" : rgbCss(n); g.beginPath(); g.arc(X(lt), Y(v), ri ? 3 : 4.5, 0, 7); g.fill(); g.strokeStyle = "#06070a"; g.lineWidth = 1.5; g.stroke(); }
        ends.push({ri, n, y: Y(valueAt(r, tEnd)[j]), v: valueAt(r, tEnd)[j]});
      });
    });
    // direct labels at the line ends (de-collided)
    const lab = ends.filter(e => e.ri === 0 && FLY._seen[e.n] != null && FLY._seen[e.n] <= tEnd).sort((a, b) => a.y - b.y);
    for (let i = 1; i < lab.length; i++) if (lab[i].y - lab[i - 1].y < 17) lab[i].y = lab[i - 1].y + 17;
    const over = lab.length ? lab[lab.length - 1].y - (bot - 4) : 0; if (over > 0) lab.forEach(e => e.y -= over);
    const xe = X(tEnd);
    g.font = FONT(14.5, 600); g.textBaseline = "middle"; g.textAlign = "left";
    lab.forEach(e => { g.fillStyle = e.n === "card" ? "rgb(110,122,255)" : rgbCss(e.n); g.fillText(`${e.n} ${e.v.toFixed(2)}`, xe + 7, e.y); });
    if (base) { g.font = FONT(12.5); g.fillStyle = "#6c7584"; g.textAlign = "right"; g.textBaseline = "top"; g.fillText("dashed: " + (COMPARE === "cut" ? "loop cut" : "neural net"), w - 4, top + 2); }
    g.strokeStyle = "rgba(255,255,255,0.75)"; g.lineWidth = 1; g.beginPath(); g.moveTo(xe + 0.5, top); g.lineTo(xe + 0.5, bot); g.stroke();
  }
  // ---- dopamine
  {
    const {g, w, h} = fitCanvas(g2), L = 6, R = 100, top = 20, bot = h - 6, mid = base && base.kind === "net" ? (top + bot) / 2 + 18 : bot;
    const X = t => L + (w - L - R) * t / TL.T;
    bands(g, X, top, bot, true);
    const dm = Math.max(...FLY._ev.map(e => e.di + e.ds)) * 1.05;
    const H = mid - top - 2;
    g.strokeStyle = "#2a313c"; g.beginPath(); g.moveTo(L, mid + 0.5); g.lineTo(w - R, mid + 0.5); g.stroke();
    const bw = 3;
    const lastSugar = FLY._ev.filter(e => e.su).pop();
    for (const e of FLY._ev) {
      if (e.t > T) break;
      const x = X(e.t), hu = H * e.di / dm, hs = H * e.ds / dm;
      if (hu > 0) { g.fillStyle = AMBER; g.fillRect(x - bw / 2, mid - hu, bw, hu); }
      if (hs > 0.3) { g.fillStyle = CYAN; g.fillRect(x - bw / 2, mid - hu - hs, bw, hs); }
    }
    if (base && base.kind === "net") {
      const pm = base._peMax, H2 = bot - mid - 2;
      for (const e of base._ev) { if (e.t > T) break; if (e.pe == null) continue; const x = X(e.t), hh = H2 * Math.abs(e.pe) / pm;
        g.fillStyle = "#9aa3b0"; g.fillRect(x - 1, e.pe >= 0 ? mid + 1 : mid + 1, 2, hh); }
      g.fillStyle = "#8f98a8"; g.font = FONT(12.5); g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("net: |prediction error| (own scale)", L + 2, bot);
    }
    if (lastSugar && T >= lastSugar.t) {
      const x = X(lastSugar.t) + 3; g.setLineDash([3, 3]); g.strokeStyle = AMBER; g.globalAlpha = 0.7; g.beginPath(); g.moveTo(x, top); g.lineTo(x, mid); g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
      g.fillStyle = AMBER; g.font = FONT(12.5, 600); g.textAlign = "left"; g.textBaseline = "top"; g.fillText("last reward from us", x + 4, top + 2);
    }
    const xe = X(T);
    g.strokeStyle = "rgba(255,255,255,0.75)"; g.beginPath(); g.moveTo(xe + 0.5, top); g.lineTo(xe + 0.5, bot); g.stroke();
    g.font = FONT(14, 600); g.textAlign = "left"; g.textBaseline = "middle";
    g.fillStyle = AMBER; g.fillText("from us", w - R + 10, top + 14);
    g.fillStyle = CYAN; g.fillText("from itself", w - R + 10, top + 34);
    if (base && base.kind === "fly") { g.fillStyle = "#6c7584"; g.font = FONT(12.5); g.fillText("loop cut:", w - R + 10, top + 62); g.fillText("no cyan, ever", w - R + 10, top + 78); }
  }
}
function scrubFrom(cv, ev) {
  const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * 574;
  const L = 6, R = 100; seek(clamp((x - L) / (574 - L - R)) * TL.T);
}
for (const cv of [g1, g2]) {
  cv.addEventListener("pointerdown", e => { cv.setPointerCapture(e.pointerId); setPlaying(false); scrubFrom(cv, e); });
  cv.addEventListener("pointermove", e => { if (e.buttons & 1) scrubFrom(cv, e); });
}

// ============================================================ side: counters, learned list, footnote
function counts(r, t) {
  let us = 0, self = 0;
  for (const e of r._ev) { if (e.t > t) break; if (e.su) { if (!e.gi) us++; } else if (r.kind === "fly" && e.ds > D.selfThr) self++; }
  return {us, self};
}
function buildLearnList() {
  const el = document.getElementById("learn"); el.innerHTML = "";
  for (const n of NAMES) {
    const row = document.createElement("div"); row.className = "lr";
    row.innerHTML = `<span class="dot" style="background:${rgbCss(n)}"></span><span class="nm">${n}</span><span class="st"></span><span class="bs"></span>`;
    el.appendChild(row);
  }
}
function status(r, n, t) {
  const j = NAMES.indexOf(n), v = valueAt(r, t)[j], seen = r._seen[n] != null && r._seen[n] <= t;
  if (v >= r.thr) {
    if (r.kind === "net") return [n === "apple" ? "learned — we rewarded it" : (n === "bowl" || n === "card") ? "learned — no reward given" : "valued — never paired with anything", "y"];
    if (n === "apple") { const fade = v < 0.6 * maxValueUpTo(r, n, t); return ["learned — we rewarded it" + (fade ? " · fades without sugar" : ""), "y a"]; }
    if (n === "bowl") return ["learned — taught itself", "y c"];
    if (n === "card") return ["learned — taught itself, the apple was never there", "y c"];
    return ["valued — never paired with anything", "y"];
  }
  if (!seen) return [n === "cup" ? "never seen before the test" : "not shown yet", ""];
  return [v < 0 ? "not learned (avoids it)" : "not learned", ""];
}
function updateSide() {
  const c = counts(FLY, T);
  setText("nUs", c.us); setText("nSelf", c.self);
  const lastSugar = FLY._ev.filter(e => e.su).pop();
  setText("nUs2", lastSugar && T >= lastSugar.t + 0.5 ? "that was the last one" : "");
  const base = COMPARE === "none" ? null : BY[COMPARE];
  setText("nSelf2", base ? (base.kind === "fly" ? "loop cut: " + counts(base, T).self : "neural net: has no such signal") : "");
  const rows = document.getElementById("learn").children;
  NAMES.forEach((n, i) => {
    const [txt, cls] = status(FLY, n, T), row = rows[i];
    const st = row.children[2], bs = row.children[3];
    if (st.textContent !== txt) st.textContent = txt; const cn = "st " + cls; if (st.className !== cn) st.className = cn;
    const b = base ? (COMPARE === "cut" ? "cut: " : "net: ") + (valueAt(base, T)[i] >= base.thr ? "learned" : "not learned") : "";
    if (bs.textContent !== b) bs.textContent = b;
  });
}
const _txt = {};
function setText(id, s) { s = String(s); if (_txt[id] !== s) { _txt[id] = s; document.getElementById(id).textContent = s; } }
function setFootnote() {
  let net = "";
  if (COMPARE === "net" && BY.net) {
    const nr = D.netRate, lr = D.linRate;
    net = `<div class="netnote">` + (lr ? `A simple linear TD learner also solves this task (${lr[0]}/${lr[1]} seeds); ` : `A simple linear TD learner also solves this task; `) +
      (nr && nr[0] * 2 < nr[1] ? `matched-size neural networks trained the same way usually do not (${nr[0]}/${nr[1]}).`
        : `matched-size neural networks trained the same way reach the card in ${nr[0]}/${nr[1]} seeds, but walk to a never-rewarded object in a box-vs-cup test in ${nr[3]}/${nr[1]}.`) +
      ` ${BY.net.netInfo}; values calibrated to the fly's apple after step 2 (baselines.py).</div>`;
  }
  document.getElementById("fn").innerHTML =
    `“Learned” = value ≥ ${Math.round(D.thrFrac * 100)}% of the apple's value after step 2. Rooms are scenery: the brain sees only the inset strip. ` +
    `All data recorded (seed ${D.seed}, ${D.wiring}).` + net;
}

// ============================================================ captions, cards, progress
const segsEl = document.getElementById("segs");
SEG_LABELS.forEach((l, i) => {
  const d = document.createElement("div"); d.className = "seg"; d.innerHTML = `<i><b></b></i><span>${i + 1} · ${l}</span>`;
  d.onclick = () => jumpStep(i + 1); segsEl.appendChild(d);
});
function jumpStep(n) { const s = TL.segs.find(q => q.st === SEG_STAGE[n - 1]); if (s) seek(s.t0 + 0.01); }
function updateCaption(S) {
  const st = S.st, info = STAGES[st];
  const capEl = document.getElementById("cap");
  let cap = info.cap, sub = info.sub;
  if (info.learnedCap) { const lt = FLY._learnT[info.learnedCap[0]]; if (lt != null && T >= lt && segAt(lt) === S.seg) cap = info.learnedCap[1]; }
  if (st === "final") {
    const base = COMPARE === "none" ? null : BY[COMPARE];
    sub = "<b>Fly brain:</b> " + FLY.verdict + (base ? " · <b>" + (COMPARE === "cut" ? "Loop cut" : "Neural net") + ":</b> " + base.verdict : "");
  } else {
    const room = ROOMS[roomFor(st)].label;
    if (st === "B" && ENV === "auto" && roomFor("B") !== roomFor("A")) sub = "New room — the apple is not here";
    sub = `<b>${room}</b> · ` + sub;
    if (S.tr) sub += ` · ${D.source === "together" ? "view" : "trial"} ${S.tr[0]} of ${S.tr[1]}` + (S.ff ? ` <span class="ffb">${PACE.ffLabel}</span>` : "");
  }
  if (capEl.textContent !== cap) { capEl.textContent = cap; capEl.className = cap.length > 70 ? "long" : ""; }
  const se = document.getElementById("capsub"); if (se.innerHTML !== sub) se.innerHTML = sub;
  const step = info.n;
  [...segsEl.children].forEach((d, i) => {
    const s = TL.segs.find(q => q.st === SEG_STAGE[i]);
    const nx = TL.segs[TL.segs.indexOf(s) + 1];
    let p = 0; if (s) { const end = i === 4 ? TL.T : (TL.segs.find(q => q.st === SEG_STAGE[i + 1]) || {t0: TL.T}).t0; p = clamp((T - s.t0) / (end - s.t0)); }
    d.querySelector("b").style.width = (p * 100).toFixed(1) + "%";
    d.classList.toggle("on", i + 1 === step && st !== "final");
  });
  // title card
  const card = document.getElementById("card"), seg = S.seg, u = T - seg.t0;
  let a = 0, dx = 0;
  if (st !== "intro" && u < PACE.card) { a = clamp(u / 0.25) * (1 - clamp((u - PACE.card + 0.3) / 0.3)); dx = (1 - eOut(u / 0.4)) * -60 + eIO((u - PACE.card + 0.3) / 0.3) * 60; }
  if (st === "intro" && u < PACE.intro) { a = clamp((u - 0.1) / 0.3) * (1 - clamp((u - 1.6) / 0.3)); dx = 0; }
  card.style.opacity = a.toFixed(3); card.querySelector(".txt").style.transform = `translateX(${dx.toFixed(1)}px)`;
  card.querySelector(".num").textContent = st === "final" ? "" : info.n + " ·"; card.querySelector(".t").textContent = info.card;
  // fade between rooms
  const prev = TL.segs[TL.segs.indexOf(seg) - 1];
  let fade = 0;
  if (prev && roomFor(prev.st) !== roomFor(st)) fade = bump(clamp(u / 0.7)) ;
  document.getElementById("fade").style.opacity = (0.9 * fade).toFixed(3);
}

// ============================================================ reward-training montage (together source, step 2)
const MONTAGE = D.source === "together";
let MT = [];
function buildMontage() {
  const grid = document.querySelector("#montage .grid"); grid.innerHTML = ""; MT = [];
  if (!MONTAGE) return;
  const seg = TL.segs.find(q => q.st === "teach"); if (!seg) return;
  const fr = [];
  for (let i = seg.a; i <= seg.b; i++) if (FLY.frames[i].k === "see") fr.push(i);
  const n = fr.length, cols = n > 6 ? 2 : 1, z = n > 6 ? 3 : 4;
  grid.style.gridTemplateColumns = `repeat(${cols}, auto)`;
  fr.forEach((i, j) => {
    const f = FLY.frames[i], tile = document.createElement("div"); tile.className = "tile";
    const cv = document.createElement("canvas"); cv.width = D.camW; cv.height = D.camH;
    cv.style.width = D.camW * z + "px"; cv.style.height = D.camH * z + "px";
    cv.getContext("2d").drawImage(camImage(f.img), 0, 0);
    tile.appendChild(cv);
    tile.insertAdjacentHTML("beforeend", (f.su ? `<span class="tk">✓ reward</span>` : "") + `<span class="tn">example ${j + 1}</span>`);
    grid.appendChild(tile);
    MT.push({el: tile, t: TL.fT[i] + seeTiming(f).drop * 0.5, su: f.su, d: TL.fD[i]});
  });
  STAGES.teach.sub = `${MT.filter(m => m.su).length} example views of the apple, each paired with reward · the only reward it ever gets from us`;
}
function updateMontage() {
  const el = document.getElementById("montage"), dim = document.getElementById("dim");
  if (!MONTAGE || !MT.length) { el.style.opacity = 0; dim.style.opacity = 0; return; }
  const seg = TL.segs.find(q => q.st === "teach");
  const a = clamp((T - (seg.tc - 0.35)) / 0.35) * (1 - clamp((T - (seg.t1 - 0.45)) / 0.45));
  el.style.opacity = a.toFixed(3); dim.style.opacity = a.toFixed(3);
  let k = 0, ks = 0;
  MT.forEach((m, j) => {
    const u = clamp((T - m.t) / 0.3); if (T >= m.t) { k = j + 1; if (m.su) ks++; }
    m.el.style.opacity = u.toFixed(3); m.el.style.transform = `translateY(${(10 * (1 - eOut(u))).toFixed(1)}px)`;
    m.el.classList.toggle("cur", T >= m.t && T < m.t + m.d);
  });
  const ms = document.querySelector("#montage .ms"), txt = `apple examples: <b>${k}</b> of ${MT.length} · rewarded: <b>${ks}</b>`;
  if (ms.innerHTML !== txt) ms.innerHTML = txt;
}

// ============================================================ main render
let T = 0, playing = false, speed = 1, lastNow = 0, lastT = -1;
function render(now) {
  const dtReal = lastNow ? Math.min(0.1, (now - lastNow) / 1000) : 0.016; lastNow = now;
  if (playing) {
    T += dtReal * speed;
    if (T >= TL.T) { T = TL.T; setPlaying(false); }
  }
  drawAll(dtReal);
  requestAnimationFrame(render);
}
function drawAll(dtReal) {
  const snap = Math.abs(T - lastT) > 1.0; lastT = T;
  const seg = segAt(T), st = seg.st;
  // room switch happens under the fade
  const u = T - seg.t0, prev = TL.segs[TL.segs.indexOf(seg) - 1];
  const roomNow = (prev && u < 0.35) ? roomFor(prev.st) : roomFor(st);
  const W = renderer.domElement.width, H = renderer.domElement.height;
  renderer.setScissorTest(true);
  let S0 = null;
  for (const v of VIEWS) {
    const S = runState(v.run, T); if (!S0) S0 = S;
    v.world.setRoom(roomNow);
    placeCamera(v, S, dtReal, snap);
    const labels = v.world.update(S, T);
    const x = Math.round(v.rect.x * PX), y = Math.round((WH - v.rect.y - v.rect.h) * PX), w = Math.round(v.rect.w * PX), h = Math.round(v.rect.h * PX);
    renderer.setViewport(x, y, w, h); renderer.setScissor(x, y, w, h);
    renderer.render(v.world.scene, v.camera);
    drawLabels(v, labels);
    drawCam(v, S.img);
    v.ff.style.opacity = S.ff ? 1 : 0;
    // verdict
    const showV = (S.st === "final") || (S.done && S.since > 0.3);
    if (showV && S.st !== "test_box") {
      const res = v.run.card, ok = res.reached;
      const txt = ok ? "✓ walked to the card" : (res.approached_other ? "✗ walked to the cup" :
        (Math.max(valueAt(v.run, T)[NAMES.indexOf("card")], valueAt(v.run, T)[NAMES.indexOf("cup")]) < v.run.thr ? "✗ nothing here is worth anything to it" : "✗ did not reach the card"));
      if (v.ver.textContent !== txt) v.ver.textContent = txt;
      v.ver.className = "verdict " + (ok ? "yes" : "no");
      v.ver.style.opacity = clamp((S.st === "final" ? 1 : (S.since - 0.3) / 0.4));
    } else v.ver.style.opacity = 0;
  }
  updateCaption(S0);
  updateMontage();
  updateSide();
  drawGraphs(false);
  const sc = document.getElementById("scrub"); if (document.activeElement !== sc) sc.value = Math.round(1000 * T / TL.T);
  setText("tm", T.toFixed(1) + " / " + TL.T.toFixed(0) + " s");
}
function seek(t) { T = clamp(t, 0, TL.T); }
const playBtn = document.getElementById("play");
function setPlaying(p) { playing = p; playBtn.textContent = p ? "Pause" : "Play"; if (p && T >= TL.T - 0.01) T = 0; }
playBtn.onclick = () => setPlaying(!playing);
document.getElementById("restart").onclick = () => { T = 0; setPlaying(true); };
document.getElementById("scrub").oninput = e => seek(e.target.value / 1000 * TL.T);
document.getElementById("speed").onchange = e => speed = parseFloat(e.target.value);
document.getElementById("cmp").onchange = e => setCompare(e.target.value);
envSel.onchange = e => { ENV = e.target.value; };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") { if (e.code !== "Space") return; }
  if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  else if (e.key === "r" || e.key === "R") { T = 0; setPlaying(true); }
  else if (/^[1-5]$/.test(e.key)) jumpStep(+e.key);
  else if (e.key === "c" || e.key === "C") { const o = ["none", "cut"].concat(HAS_NET ? ["net"] : []); setCompare(o[(o.indexOf(COMPARE) + 1) % o.length]); }
  else if (e.key === "e" || e.key === "E") { const o = ["auto"].concat(ENV_KEYS); ENV = o[(o.indexOf(ENV) + 1) % o.length]; envSel.value = ENV; }
  else if (e.key === "ArrowRight") seek(T + 2); else if (e.key === "ArrowLeft") seek(T - 2);
});
if (!HAS_NET) document.querySelector('#cmp option[value="net"]').remove();

// subtitle
document.getElementById("subtitle").innerHTML =
  `Fruit-fly mushroom body · <b>${D.wiringLabel}</b> · simulation · <span class="a">one reward from us</span>, <span class="c">everything else it teaches itself</span>`;

// ---- start
const qEnv = Q.get("env"); if (qEnv && (qEnv === "auto" || ROOMS[qEnv])) ENV = qEnv; envSel.value = ENV;
setCompare(Q.get("compare") || "none");
speed = parseFloat(Q.get("speed") || "1") || 1; document.getElementById("speed").value = String(speed);
if (Q.get("t")) T = clamp(parseFloat(Q.get("t")) || 0, 0, TL.T);
if (Q.get("step")) jumpStep(+Q.get("step"));
fitStage(); addEventListener("resize", fitStage);
if (RECORD || Q.get("autoplay") === "1") setPlaying(Q.get("pause") !== "1");
requestAnimationFrame(render);
window.__demo = {renderAt: t => { T = t; drawAll(0.016); }, get T() { return TL.T; }, get t() { return T; }, seek, setCompare, setPlaying, runState: (id, t) => runState(BY[id], t),
  setEnv: k => { ENV = k; envSel.value = k; }, TL: () => TL};
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
