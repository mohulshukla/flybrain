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
    ap.add_argument("--live", action="store_true",
                    help="write demo_show_live.html: the page driven live by demo_live.py's event stream (no runs recorded)")
    ap.add_argument("--server", default="", help="with --live: stream base URL baked into the page (default: same origin, then http://localhost:8792)")
    a = ap.parse_args()
    if a.live:
        return write_live(a.out or "demo_show_live.html", a.server)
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
        for rid, label, w in (("fly", "Fly brain, self-reward on", wiring),
                              ("cut", "Same brain, self-reward loop cut", control(wiring, "no_feedback"))):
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
            r.update(id="net", label="Standard neural network, same size", kind="net",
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
        for rid, label, w in (("fly", "Fly brain, self-reward on", wiring),
                              ("cut", "Same brain, self-reward loop cut", control(wiring, "no_feedback"))):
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
            r.update(id="net", label="Standard neural network, same size", kind="net",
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
          f", {verdict(cut)}.")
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


def write_live(out_path, server=""):
    """The live page: same look and 3D code as the replay, fed frame by frame by demo_live.py (SSE /events,
    POST /control). Nothing is recorded here; the page shows only what the stream sends."""
    with open(THREE_JS, encoding="utf-8") as f:
        three = f.read()
    assert "</script" not in three.lower()
    css = TEMPLATE[TEMPLATE.index("<style>") + len("<style>"):TEMPLATE.index("</style>")]
    i, j = TEMPLATE.index("//<<SHARED3D"), TEMPLATE.index("//SHARED3D>>")
    shared = TEMPLATE[i:j]
    blob = json.dumps({"server": server}).replace("</", "<\\/")
    html = (TEMPLATE_LIVE.replace("/*__CSS__*/", css).replace("//__SHARED3D__", shared)
            .replace("/*__DATA__*/null", blob).replace("/*__THREE__*/", three))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {out_path} ({len(html) / 1e6:.2f} MB). Start the stream with: python3 demo_live.py --real  "
          f"(then open http://localhost:8792/)")


TEMPLATE_LIVE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-rewarding fly brain</title>
<style>
/*__CSS__*/
/* live page additions */
#status { font-size:14px; color:var(--ink3); text-align:right; white-space:nowrap; }
#wait { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; background:var(--paper); font-size:20px; color:var(--ink2); gap:10px; }
#wait b { color:var(--ink); font-weight:500; font-size:26px; }
#wait code { font-family:ui-monospace, Menlo, monospace; font-size:16px; color:var(--ink); }
#wait a { color:var(--ink); }
#montage .grid { grid-template-columns:repeat(4, auto); gap:10px 18px; }
.tile .tn { width:auto; font-size:13px; }
#right { display:flex; flex-direction:row; align-items:center; gap:28px; }
#cmpnote { font-size:13px; color:var(--ink3); margin-left:10px; }
#side .ctrs { padding-bottom:6px; }
#side .ctr .n { font-size:34px; }
#side .gh { font-size:17px; margin:24px 0 6px; }
#g1 { flex:1 1 0; min-height:280px; height:auto; } #g2 { height:92px; flex:none; }
/* test results: a few plain lines, full table behind "details" */
#testsBox { display:none; flex:none; margin-top:20px; border-top:1px solid var(--rule); padding-top:8px; }
#testsBox.on { display:block; }
#testsBox .th { font-size:17px; margin-bottom:6px; }
#testsBox .ln { font-size:14.5px; line-height:1.5; color:var(--ink); }
#testsBox .ln.mut { color:var(--ink2); }
#testsBox .ln.warn { color:var(--ink); }
#testsBox details { margin-top:4px; font-size:13px; color:var(--ink3); }
#testsBox summary { cursor:pointer; color:var(--ink3); font-size:13px; list-style:none; display:inline-block; border-bottom:1px solid var(--rule); }
#testsBox summary::-webkit-details-marker { display:none; }
#testsBox summary:hover { color:var(--ink); border-bottom-color:var(--ink2); }
#testsBox details table { margin-top:6px; }
table.tb { width:100%; border-collapse:collapse; font-size:14.5px; table-layout:auto; }
.tb th { font-weight:400; font-size:12.5px; color:var(--ink3); text-align:left; padding:0 0 3px; border-bottom:1px solid var(--rule); white-space:nowrap; }
.tb td { height:21px; padding:0 8px 0 0; border-bottom:1px solid var(--paper2); white-space:nowrap; }
.tb td.nm { width:1%; padding-right:16px; }
.tb .num { text-align:right; width:64px; padding-right:0; padding-left:10px; }
.tb .dot { display:inline-block; width:9px; height:9px; margin-right:8px; }
.tb td.st { color:var(--ink3); font-size:13.5px; } .tb td.st.a { color:var(--us); } .tb td.st.c { color:var(--self); }
.tb .cmpc { color:var(--ink2); }
.tb .ctl { font-size:12px; color:var(--ink3); font-weight:400; margin-left:6px; }
.tb td.rs { color:var(--ink); font-size:14px; }
.tb tr.head td { height:27px; font-size:15.5px; font-weight:600; }
#fn { font-size:12px; line-height:1.35; margin-top:auto; padding-top:6px; }
#card .txt { font-size:40px; max-width:1100px; text-align:center; line-height:1.2; }
#act { font-size:18px; color:var(--ink2); margin-left:16px; }
/* control strip: plain bordered buttons and selects of one height, grouped by thin rules */
#capbox { top:942px; }
#side { height:960px; }
#foot { height:40px; gap:0; opacity:1; font-size:13px; color:var(--ink3); border-top:1px solid var(--rule); }
#foot .grp { display:flex; align-items:center; gap:6px; padding:0 14px; height:26px; border-left:1px solid var(--rule); }
#foot .grp:first-child, #foot .sp + .grp { border-left:0; padding-left:0; }
#foot .grp:last-child { padding-right:0; }
#foot .sp { flex:1; }
#foot label.sel { display:flex; align-items:center; gap:6px; color:var(--ink3); }
#foot button, #foot select { font:inherit; font-size:13px; line-height:1; height:26px; margin:0; padding:0 11px; color:var(--ink); background:var(--paper);
  border:1px solid var(--rule); border-radius:0; cursor:pointer; text-decoration:none; transition:background-color .12s, border-color .12s; }
#foot select { -webkit-appearance:none; appearance:none; padding:0 26px 0 9px;
  background:var(--paper) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='9' height='5'%3E%3Cpath d='M0 0l4.5 5L9 0z' fill='%235d574c'/%3E%3C/svg%3E") no-repeat right 9px center; }
#foot button:hover, #foot select:hover { border-color:var(--ink2); background-color:var(--paper2); }
#foot button:active { background-color:var(--rule); }
#foot button:focus-visible, #foot select:focus-visible { outline:1px solid var(--ink); outline-offset:1px; }
#foot button.on { background-color:var(--ink); border-color:var(--ink); color:var(--paper); }
#foot button.on:hover { background-color:var(--ink2); border-color:var(--ink2); }
#foot button.sm { height:22px; font-size:12px; padding:0 8px; color:var(--ink2); }
#bPause { min-width:76px; }

.view.placing { cursor:crosshair; pointer-events:auto; }
</style>
</head>
<body>
<div id="stage">
  <div id="top">
    <div class="ttl"><span class="title">Self-rewarding fly brain</span><span class="sub" id="subtitle"></span></div>
    <div id="right"><div id="status"></div><div id="pick"><label>Compare with <select id="cmp"><option value="none">nothing</option><option value="cut">loop-cut copy</option><option value="mlp">small neural network (restarts the run)</option><option value="lineartd">linear TD (restarts the run)</option></select></label><span id="cmpnote"></span></div></div>
  </div>
  <div id="world">
    <canvas id="gl"></canvas>
    <div id="views"></div>
    <div id="dim"></div>
    <div id="montage"><div class="mh">Reward training</div><div class="ms"></div><div class="grid"></div></div>
    <div id="card"><div class="txt"><span class="num"></span><span class="t"></span></div></div>
    <div id="fade"></div>
    <div id="wait"><b>Waiting for the live simulation</b><span>Start it in this folder with</span><code>python3 demo_live.py --real</code>
      <span id="waitsrc"></span><span>The recorded replay works without it: <a href="demo_show_real.html">demo_show_real.html</a></span></div>
  </div>
  <div id="capbox">
    <div id="segs"></div>
    <div id="cap"><span id="capt"></span><span id="act"></span></div>
    <div id="capsub"></div>
  </div>
  <div id="side">
    <div class="ctrs">
      <div class="ctr us"><div class="n" id="nUs">0</div><div class="l">rewards from us</div></div>
      <div class="ctr self"><div class="n" id="nSelf">0</div><div class="l">times it rewarded itself</div></div>
    </div>
    <div class="gh">How much it values each object <span id="g1note"></span></div>
    <canvas class="g" id="g1"></canvas>
    <div class="gh">Reward signal (dopamine)</div>
    <canvas class="g" id="g2"></canvas>
    <div id="testsBox">
      <div class="th">Tests in the patio, learning off</div>
      <div id="testsSum"></div>
      <details id="testsDet"><summary>details</summary><table class="tb" id="tests"></table></details>
    </div>
  </div>
  <div id="foot">
    <div class="grp">
      <button id="bPause" title="Pause or resume (space)">Pause</button>
      <button id="bStep" title="Advance one tick (s)">Step</button>
      <label class="sel">Speed <select id="speed"><option value="2">2 ticks/s</option><option value="4">4 ticks/s</option><option value="8">8 ticks/s</option><option value="16">16 ticks/s</option><option value="30">30 ticks/s</option><option value="40">40 ticks/s</option><option value="0">as fast as it can</option></select></label>
    </div>
    <div class="grp"><button id="bCut" aria-pressed="false" title="Cut or restore the self-reward loop (x)">Cut the self-reward loop</button></div>
    <div class="grp">
      <label class="sel">Place <select id="place"><option value="">nothing</option></select></label>
      <button id="bRemove" title="Remove the selected object">Remove</button>
    </div>
    <div class="grp"><button id="bSkip" class="sm" title="End this stage now (n)">Skip stage</button></div>
    <span class="sp"></span>
    <div class="grp">
      <button id="bSame" title="Restart with the same seed (shift R)">Replay seed</button>
      <button id="bNew" title="Restart with a new seed (r)">New run</button>
    </div>
  </div>
</div>
<script type="text/plain" id="three-src">/*__THREE__*/</script>
<script type="module">
"use strict";
const D = /*__DATA__*/null;

// ============================================================ pacing / look (edit freely)
const LIVE = {
  cardSec: 2.4,        // title card on each new stage (wall-clock seconds; shorter at high tick rates, see cardHold)
  catchUp: 2.5,        // after a card, buffered ticks play back at most this many times faster than real time
  flashSec: 0.7,       // line of sight brightens this long after dopamine
  selfFrac: 0.02,      // a tick counts as "it rewarded itself" when ds > selfFrac x the largest sugar dopamine seen
  thrFrac: 0.10,       // "worked out": value above thrFrac x the apple's value after reward training
  maxTiles: 32,        // training photos shown in the montage
  fallback: "http://localhost:8792",
};

const errEl = m => { const e = document.createElement("div"); e.id = "err"; e.textContent = m; document.getElementById("stage").appendChild(e); };
let THREE;
try {
  const src = document.getElementById("three-src").textContent;
  THREE = await import(URL.createObjectURL(new Blob([src], {type: "text/javascript"})));
} catch (e) { errEl("Could not start three.js: " + e); throw e; }

const Q = new URLSearchParams(location.search);
const RECORD = Q.get("record") === "1";
const PI = Math.PI;
const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const lerp = (a, b, k) => a + (b - a) * k;
const US = "#a86a12", SELF = "#1f6e62", INK = "#1e1c18", INK2 = "#5d574c", INK3 = "#8c8577", RULE = "#c9c0ac", PAPER = "#efe9dc", PAPER2 = "#e6dfcf";
// filled from the stream's hello (the shared 3D code reads D.colours 0..255, D.rooms, D.objR, ROOMS)
D.colours = {}; D.rooms = {bounds: {x_min: -1.6, x_max: 1.6, y_min: -0.8, y_max: 2.4}, rooms: {}}; D.objR = 0.1;
let ROOMS = {};

//__SHARED3D__

// ============================================================ live state (everything the page knows comes from ingest())
let HELLO = null, NAMES = [], CAT = {};
let H = [];            // compact per-tick history: {tick, st, di, ds, su, v, cv, cut}
let MARKS = [];
let STATE = {};
let cur = null, prev = null, curAt = 0, interval = 125;
let trainTiles = [];   // {img, su}
let trail = [];
let dirtyG = true, dirtySide = true;
let maxDi = 1e-9, selfCount = 0;
let card = null;       // {num, text, at}
let firstSeen = {}, crossed = {};
let lastFrameWall = 0;

function resetAll(h) {
  HELLO = h; NAMES = h.names; CAT = h.catalogue || {};
  setupCam(h);
  D.colours = Object.fromEntries(Object.entries(CAT).map(([n, c]) => [n, c.rgb.map(v => Math.round(v * 255))]));
  D.rooms = h.rooms; ROOMS = h.rooms.rooms;
  H = []; MARKS = []; trainTiles = []; trail = []; maxDi = 1e-9; selfCount = 0; firstSeen = {}; crossed = {};
  cur = prev = null; card = null;
  WORLD.reset();
  for (const c of h.history || []) addCompact(c);
  for (const m of h.marks || []) addMark(m, true);
  STATE = h.state || {};
  syncSel();
  if (h.last) addFrame(h.last, true);
  buildSegs(); buildLearn(); buildTests(); buildPlace(); setStatic();
  if (H.length < 3 && cur) { const t = performance.now(); card = {st: cur.st, text: cur.cap, at: t, from: t, shown: true, hold: cardHold()}; }
  dirtyG = dirtySide = true;
  document.getElementById("wait").style.display = "none";
}
function addCompact(c) {
  if (H.length && c.tick != null && c.tick <= H[H.length - 1].tick) return;   // never count a tick twice (reconnects, repeats)
  if (c.cvm === undefined) c.cvm = cvMap(c.cv);
  H.push(c);
  if (c.di > maxDi) maxDi = c.di;
  if (c.ds > LIVE.selfFrac * maxDi && c.ds > 0) selfCount++;
  noteCrossing(c);
}
function appleRef() {
  const m = MARKS.find(q => q.kind === "values" && q.st === "train");
  const ia = NAMES.indexOf("apple");
  if (m && ia >= 0) return m.v[ia];
  let mx = 0; for (const c of H) if (ia >= 0) mx = Math.max(mx, c.v[ia]); return mx || 1;
}
function noteCrossing(c) {
  const thr = LIVE.thrFrac * appleRef();
  NAMES.forEach((n, i) => { if (crossed[n] == null && c.v[i] > thr && c.st !== "train") crossed[n] = c.st; });
}
function addMark(m, quiet) {
  MARKS.push(m);
  if (m.kind === "stage" && !quiet) card = {st: m.st, text: m.cap, at: performance.now(), shown: false, hold: cardHold()};
  if (m.kind === "putdown" || m.kind === "stage") trail = [];
  if (m.kind === "test_result" && !quiet && m.cmp && m.cmp.path && m.cmp.path.length > 1) CMP_PATH = {path: m.cmp.path, at: performance.now()};
  if (m.kind === "putdown") for (const o of m.ob || []) if (firstSeen[o[0]] == null) firstSeen[o[0]] = m.st;
  if (m.kind === "values" && m.st === "train") { crossed = {}; for (const c of H) noteCrossing(c); }
  dirtySide = true;
}
function addFrame(f, quiet) {
  const now = performance.now();
  if (!quiet && lastFrameWall) interval = lerp(interval, clamp(now - lastFrameWall, 16, 1500), 0.3);
  lastFrameWall = now;
  if (STATE.tps > 0) interval = Math.min(interval, 1000 / STATE.tps * 1.15);
  prev = cur; cur = f; curAt = now;
  if (!quiet) addCompact({tick: f.tick, st: f.st, di: f.di, ds: f.ds, su: f.su, v: f.v, cvm: cvMap(f.cmp), cut: f.cut});
  for (const n of f.seen || []) if (firstSeen[n] == null) firstSeen[n] = f.st;
  if (f.k === "look" && f.img) { trainTiles.push({img: f.img, su: f.su}); if (trainTiles.length > (PHOTO ? 30 : LIVE.maxTiles)) trainTiles.shift(); MONT_DIRTY = true; }
  if (f.dog && f.k !== "look") { trail.push([f.dog[0], f.dog[1]]); if (trail.length > 4000) trail.shift(); }
  if (f.di > 0) flash = {col: US, k: 1, at: now};
  else if (f.ds > LIVE.selfFrac * maxDi && f.ds > 0) flash = {col: SELF, k: clamp(f.ds / Math.max(0.3, maxDi)), at: now};
  if (!quiet && (f.ate || f.eaten || f.act === "climb") && f.k !== "look") noteEat(f, prev, now);
  if (f.dog && prev && prev.dog && Math.hypot(f.dog[0] - prev.dog[0], f.dog[1] - prev.dog[1]) > 0.25) prev = null;  // put down: no slide
  if (f.img) pendingImg = f;
  dirtyG = dirtySide = true;
}

// ---- THE single intake point: any source (SSE, a websocket, a saved log) calls ingest(type, data)
// Frames and marks go through one ordered queue. While a title card is up the scene holds still (the stage's first
// frame, the put-down pose, is shown under the card) and everything after it waits in the queue; when the card has
// cleared, the queue plays back in order, faster while it is long, so the page catches up. Nothing is dropped.
const QUEUE = [];
let nextRel = 0, arrGap = 125, lastArr = 0;
function ingest(type, d) {
  if (type === "hello") { QUEUE.length = 0; nextRel = 0; return resetAll(d); }
  if (!HELLO || (d.run != null && HELLO.run != null && d.run !== HELLO.run && type !== "state")) return;
  if (type === "frame" || type === "mark") {
    if (type === "frame") { const t = performance.now(); if (lastArr) arrGap = lerp(arrGap, clamp(t - lastArr, 1, 1500), 0.2); lastArr = t; }
    QUEUE.push([type, d]); drain(performance.now());
  }
  else if (type === "state" || type === "heartbeat") { STATE = d; syncSel(); dirtySide = true; }
}
const CARD_FADE = 0.35; let CARD_O = 0;
function holding(now) { return !!(card && card.shown && now < card.from + (card.hold + CARD_FADE) * 1000); }
function drain(now) {
  if (!QUEUE.length) return;
  const base = STATE.tps > 0 ? 1000 / STATE.tps : arrGap;
  if (nextRel < now - 100) nextRel = now - 100;      // after a stall, do not burst more than ~100 ms worth
  let n = 0;
  while (QUEUE.length && n < 400) {
    if (card && !card.shown) {                          // the stage's first frame goes up under the card, then hold
      const [t, d] = QUEUE.shift(); n++;
      if (t === "mark") { addMark(d); continue; }
      addFrame(d); card.shown = true; card.from = now; nextRel = now; continue;
    }
    if (holding(now)) return;
    if (QUEUE[0][0] === "mark") { addMark(QUEUE.shift()[1]); n++; continue; }
    if (now < nextRel) return;
    const backlog = QUEUE.reduce((a, q) => a + (q[0] === "frame"), 0);
    addFrame(QUEUE.shift()[1]); n++;
    nextRel += backlog <= 1 ? 0 : base / Math.min(LIVE.catchUp, 1 + backlog * base / 1000);   // live: no delay; backlog: up to catchUp x real time
  }
}
// how long a title card holds: shorter at high tick rates so the backlog it builds stays small
function cardHold() { const tps = STATE.tps || 0; return tps === 0 ? 0.7 : tps >= 40 ? 0.9 : tps >= 24 ? 1.2 : tps >= 12 ? 1.7 : LIVE.cardSec; }

// ---- source: Server-Sent Events from demo_live.py (same origin first, then localhost:8792)
let SERVER = Q.get("server") || D.server || "";
let es = null;
function connect(base) {
  if (es) es.close();
  SERVER = base;
  document.getElementById("waitsrc").textContent = "Listening on " + (base || location.origin) + "/events";
  es = new EventSource(base + "/events");
  for (const t of ["hello", "frame", "mark", "state", "heartbeat"]) es.addEventListener(t, e => { try { ingest(t, JSON.parse(e.data)); } catch (err) { console.error(err); } });
  es.onopen = () => { connected = true; dirtySide = true; };
  es.onerror = () => { connected = false; dirtySide = true;
    if (!HELLO && base === "" && !Q.get("server")) return connect(LIVE.fallback);
    if (es.readyState === 2) setTimeout(() => connect(SERVER), 2000); };   // closed for good: reconnect ourselves
}
let connected = false;
function control(cmd) {
  return fetch(SERVER + "/control", {method: "POST", body: JSON.stringify(cmd)}).then(r => r.json())
    .then(j => { if (j.state) { STATE = j.state; syncSel(); dirtySide = true; } return j; }).catch(e => console.warn("control failed", e));
}

// ============================================================ 3D
const stageEl = document.getElementById("stage"), worldEl = document.getElementById("world"), viewsEl = document.getElementById("views");
const WW = 1250, WH = 860;
let SCALE = 1;
const renderer = new THREE.WebGLRenderer({canvas: document.getElementById("gl"), antialias: true, powerPreference: "high-performance"});
renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 0.9;
renderer.outputColorSpace = THREE.SRGBColorSpace;
function fitStage() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080); SCALE = s;
  stageEl.style.transform = `translate(${(innerWidth - 1920 * s) / 2}px, ${(innerHeight - 1080 * s) / 2}px) scale(${s})`;
  const px = Math.min(2, devicePixelRatio || 1) * s;
  renderer.setPixelRatio(1); renderer.setSize(Math.round(WW * px), Math.round(WH * px), false);
  const c = renderer.domElement; c.style.width = WW + "px"; c.style.height = WH + "px";
  dirtyG = true;
}
let flash = null, pendingImg = null, MONT_DIRTY = false;
// ---- eating (cosmetic, 3D only; the streamed pose is untouched): climb/lean into a container or dip to the floor,
// the fruit vanishes at the bite, then one backflip. Uses the stream's act/ate/from when present, else infers the
// fruit (it disappears from obx on the eating tick) and its container (obx inside-name).
const EAT_T = {climb: 1.5, dip: 0.6, flip: 0.6, catchUp: 0.45};   // seconds at <= 8 ticks/s; shortened at higher tick rates
let CATCH = null;
const eatScale = () => clamp(interval / 125, 0.55, 1);
const FRUITS = ["apple", "orange", "plum"];
let EAT = null;
let CMP_PATH = null;   // the comparison learner's own walk in the last test (from the test_result mark), shown for a few seconds
const CMP_PATH_SEC = 6;
const eIO = x => { x = clamp(x); return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
function noteEat(f, pf, now) {
  // driven by the stream's real climb ticks (act "climb", from) and eat ticks (ate / eaten); inferred when those fields are absent
  const ateNow = !!(f.ate || f.eaten);
  const cd0 = E => (E.climb ? EAT_T.climb : EAT_T.dip) * E.k;
  if (EAT && (now - EAT.at) / 1000 < EAT.dur) {      // already animating: an eat during the climb becomes its bite; nothing restarts
    if (ateNow && !EAT.ate) { EAT.ate = true; if (f.eaten) EAT.name = f.eaten; EAT.dur = cd0(EAT) + EAT_T.flip * EAT.k;
      if (f.su || f.di > 0) flash = {col: US, k: 1, at: Math.max(now, EAT.at + 550 * cd0(EAT))}; }
    return;
  }
  const before = (pf && pf.obx) || [], after = f.obx || [];
  let name = f.eaten || (typeof f.ate === "string" ? f.ate : null);
  if (!name && f.from) { const inn = before.concat(after).find(o => o[4] === f.from && FRUITS.includes(o[0])); if (inn) name = inn[0]; }
  if (!name && ateNow) { const gone = before.find(o => FRUITS.includes(o[0]) && !after.some(q => q[0] === o[0])); if (gone) name = gone[0]; }
  if (!name && f.dog) { let bd = 0.4; for (const o of before.concat(after)) if (FRUITS.includes(o[0])) { const dd = Math.hypot(o[1] - f.dog[0], o[2] - f.dog[1]); if (dd < bd) { bd = dd; name = o[0]; } } }
  const o = before.find(q => q[0] === name) || after.find(q => q[0] === name);
  const contName = f.from || (o && o[4]) || null, co = before.concat(after).find(q => q[0] === contName);
  if (!o && !co) return;
  const px = o ? o[1] : co[1], py = o ? o[2] : co[2];
  const cz = contName ? (LIFT[contName] || 0.02) + (co && co[4] ? 0.008 : 0) : 0;
  const climb = f.act ? f.act === "climb" : !!contName;
  EAT = {at: now, name, cont: contName, climb, ate: ateNow, p: {x: px, y: py, z: cz}, k: eatScale()};
  EAT.dur = cd0(EAT) + (ateNow ? EAT_T.flip * EAT.k : 0);
  if (ateNow && (f.su || f.di > 0)) flash = {col: US, k: 1, at: now + 550 * cd0(EAT)};   // the sugar tick lands with the bite
}

// container lift: where something sitting inside / on it rests
const LIFT = {mat: 0.008, bowl: 0.012, cup: 0.045, box: 0.14};
class LiveWorld {
  constructor() {
    const sc = this.scene = new THREE.Scene();
    sc.background = new THREE.Color(PAPER2); sc.fog = new THREE.Fog(PAPER2, 7, 15);
    this.hemi = new THREE.HemisphereLight(0xfff4e2, 0x7d6c55, 1.35); sc.add(this.hemi);
    const L = this.sun = new THREE.DirectionalLight(0xfff0da, 1.55);
    L.position.set(1.6, 4.6, 2.0); L.target.position.set(0, 0, -0.8); L.castShadow = true;
    L.shadow.mapSize.set(2048, 2048); Object.assign(L.shadow.camera, {left: -2.6, right: 2.6, top: 2.6, bottom: -2.6, near: 0.5, far: 12});
    L.shadow.bias = -0.0005; L.shadow.normalBias = 0.02; L.shadow.radius = 5;
    sc.add(L, L.target);
    const fill = new THREE.DirectionalLight(0xe8eef5, 0.35); fill.position.set(-3, 2, 2); sc.add(fill);
    this.rooms = {}; this.roomKey = null;
    this.dog = makeDog(); sc.add(this.dog.root);
    this.objs = {};
    this.gazeM = new THREE.MeshBasicMaterial({color: new THREE.Color(INK), transparent: true, opacity: 0.3, depthWrite: false, toneMapped: false});
    this.gaze = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 6, 1, true), this.gazeM); this.gaze.visible = false; sc.add(this.gaze);
    this.trailGeo = new THREE.BufferGeometry(); this.trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 4000), 3));
    this.trail = new THREE.Line(this.trailGeo, new THREE.LineDashedMaterial({color: new THREE.Color(INK), dashSize: 0.025, gapSize: 0.018, transparent: true, opacity: 0.45}));
    this.trail.frustumCulled = false; sc.add(this.trail);
    this.cpGeo = new THREE.BufferGeometry(); this.cpGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 2000), 3));
    this.cpM = new THREE.LineDashedMaterial({color: new THREE.Color(INK2), dashSize: 0.012, gapSize: 0.02, transparent: true, opacity: 0.4});
    this.cp = new THREE.Line(this.cpGeo, this.cpM); this.cp.frustumCulled = false; this.cp.visible = false; sc.add(this.cp);
    this.camera = new THREE.PerspectiveCamera(38, WW / WH, 0.05, 40);
    this.cam = null; this.gait = 0; this.labels = {};
  }
  reset() {
    for (const k in this.objs) { this.scene.remove(this.objs[k]); }
    this.objs = {};
    for (const k in this.rooms) this.scene.remove(this.rooms[k]);
    this.rooms = {}; this.roomKey = null; this.cam = null;
  }
  setRoom(key) {
    if (!ROOMS[key] || this.roomKey === key) return;
    if (this.roomKey) this.rooms[this.roomKey].visible = false;
    if (!this.rooms[key]) { this.rooms[key] = buildRoom(key); this.scene.add(this.rooms[key]); }
    this.rooms[key].visible = true; this.roomKey = key;
    const L = this.rooms[key].userData.light; this.hemi.intensity = L.hemi; this.sun.intensity = L.sun;
  }
  obj(name) {
    if (!this.objs[name]) { const r = (CAT[name] && CAT[name].r) || 0.1; const o = makeObject(name, false, r); this.scene.add(o); this.objs[name] = o; }
    return this.objs[name];
  }
  frame(now, dt) {
    const labels = [];
    if (!cur) return labels;
    this.setRoom(cur.room);
    const a = prev ? clamp((now - curAt) / interval) : 1;
    // ---- dog pose (interpolated between the last two ticks)
    const dg = this.dog;
    let x = 0, y = 0, h = PI / 2;
    if (cur.dog) {
      [x, y, h] = cur.dog;
      if (prev && prev.dog) { let dh = h - prev.dog[2]; dh = Math.atan2(Math.sin(dh), Math.cos(dh));
        x = lerp(prev.dog[0], x, a); y = lerp(prev.dog[1], y, a); h = prev.dog[2] + dh * a; }
    }
    if (EAT) { if (!EAT.pose) EAT.pose = [x, y, h]; [x, y, h] = EAT.pose; }        // stand still for the bite and the flip
    else if (CATCH) {                                                                  // then catch up with the stream smoothly
      const q = eIO((now - CATCH.at) / 1000 / EAT_T.catchUp);
      if (q >= 1) CATCH = null;
      else { const [fx, fy, fh] = CATCH.from, dh = Math.atan2(Math.sin(h - fh), Math.cos(h - fh)); x = lerp(fx, x, q); y = lerp(fy, y, q); h = fh + dh * q; }
    }
    dg.root.visible = !!cur.dog && cur.k !== "look";
    dg.root.position.set(x, 0, -y); dg.root.rotation.y = h;
    const moving = cur.cmd === "forward" && a < 1, turning = (cur.cmd === "left" || cur.cmd === "right") && a < 1;
    if (moving || turning) this.gait += dt * 9;
    const amp = moving ? 0.5 : turning ? 0.25 : 0;
    dg.body.position.y = moving ? 0.003 * Math.abs(Math.sin(this.gait)) : 0;
    dg.legs.forEach((Lg, i) => { const ph = this.gait * 2 + ((i === 0 || i === 3) ? 0 : PI);
      Lg.hip.rotation.z = amp * Math.sin(ph) * (i < 2 ? 1 : -1); Lg.knee.rotation.z = (i < 2 ? -0.35 : 0.35); });
    dg.body.rotation.z = 0; dg.body.position.x = 0; dg.head.rotation.z = 0;
    let eatQ = null;
    if (EAT) {
      const u = (now - EAT.at) / 1000, cd = (EAT.climb ? EAT_T.climb : EAT_T.dip) * EAT.k;
      if (u >= EAT.dur) { CATCH = EAT.pose ? {from: EAT.pose, at: now} : null; EAT = null; }
      else if (u < cd) {   // climb onto the rim / lean in, head dips, bite at q = 0.55
        const q = u / cd; eatQ = q;
        const env = q < 0.25 ? eIO(q / 0.25) : q > 0.75 ? eIO((1 - q) / 0.25) : 1, dip = q > 0.3 && q < 0.7 ? Math.sin(PI * (q - 0.3) / 0.4) : 0;
        let want = Math.atan2(EAT.p.y - y, EAT.p.x - x), dh = Math.atan2(Math.sin(want - h), Math.cos(want - h));
        dg.root.rotation.y = h + dh * env;
        if (EAT.climb) {
          dg.body.rotation.z = 0.38 * env; dg.body.position.y = 0.035 * env;
          dg.legs.forEach((Lg, i) => { Lg.hip.rotation.z = i < 2 ? 1.0 * env : -0.25 * env; Lg.knee.rotation.z = i < 2 ? -0.35 * (1 - env) : 0.35; });
          dg.head.rotation.z = -0.55 * env - 0.5 * dip;
        } else { dg.body.rotation.z = -0.12 * dip; dg.head.rotation.z = -0.7 * dip; }
      } else {             // one backflip about the pitch axis, pivoting at the body's centre, landing in the same pose
        const q = (u - cd) / (EAT_T.flip * EAT.k), th = 2 * PI * eIO(q), jump = 0.12 * Math.sin(PI * q), c = 0.09;
        dg.body.rotation.z = th; dg.body.position.x = c * Math.sin(th); dg.body.position.y = c + jump - c * Math.cos(th);
        dg.legs.forEach((Lg, i) => { Lg.hip.rotation.z = (i < 2 ? 0.7 : -0.7) * Math.sin(PI * q); });
      }
    }
    dg.coneM.opacity = 0.05; dg.edges.material.opacity = 0.22;
    dg.root.updateMatrixWorld(true);
    const hp = new THREE.Vector3(); dg.head.getWorldPosition(hp);
    // ---- objects, nested (container first)
    for (const k in this.objs) this.objs[k].visible = false;
    const pos = {}, list = cur.k === "look" ? [] : (cur.obx || []);
    for (const [n, ox, oy, r, inside] of list) {
      const z = inside && pos[inside] ? pos[inside].z + (LIFT[inside] || 0.02) : 0;
      pos[n] = {x: ox, y: oy, z, inside};
      const m = this.obj(n); m.visible = true; m.position.set(ox, z, -oy);
      if (n === "card") m.rotation.y = Math.atan2(-(x - ox), (y - oy)) + PI;
    }
    if (EAT && EAT.name && eatQ != null && eatQ < 0.55 && !pos[EAT.name]) {   // the fruit stays until the bite
      const m = this.obj(EAT.name); m.visible = true; m.position.set(EAT.p.x, EAT.p.z, -EAT.p.y);
    }
    const vi = n => { const j = NAMES.indexOf(n); return j < 0 ? null : cur.v[j]; };
    for (const [n, p] of Object.entries(pos)) {
      const v = vi(n), top = p.z + ((CAT[n] && CAT[n].r) || 0.1) * (n === "mat" ? 0.1 : n === "bowl" ? 0.5 : 1.4) + 0.06;
      labels.push({key: "o" + n, p: new THREE.Vector3(p.x, top, -p.y), html: n + (v == null ? "" : `<span class="v">${v.toFixed(2)}</span>`),
        cls: "obj", dy: p.inside ? 26 : 0});
    }
    // ---- line of sight to the biggest thing it sees; brightens with dopamine (ochre = from us, green = from itself)
    let target = null, best = 0;
    for (const L of cur.look || []) if (pos[L.n] && L.s > best) { best = L.s; target = L.n; }
    if (EAT && EAT.name && eatQ != null && eatQ < 0.55) { target = EAT.name; if (!pos[target]) pos[target] = EAT.p; }
    let k = 0, col = INK;
    if (flash && now >= flash.at) { k = flash.k * (1 - clamp((now - flash.at) / 1000 / LIVE.flashSec)); col = flash.col; }
    if (target && dg.root.visible) {
      const p = pos[target], b = new THREE.Vector3(p.x, p.z + 0.06, -p.y), s = hp.clone(), d = b.sub(s), len = d.length();
      this.gaze.visible = true; this.gaze.position.copy(s).addScaledVector(d, 0.5);
      this.gaze.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
      const r = 0.0022 * (1 + 1.6 * k); this.gaze.scale.set(r, len, r);
      this.gazeM.color.set(INK).lerp(new THREE.Color(col), Math.min(1, k * 1.6)); this.gazeM.opacity = 0.28 + 0.62 * k;
    } else this.gaze.visible = false;
    // ---- trail of this put-down
    const P = this.trailGeo.attributes.position, n = Math.min(4000, trail.length);
    for (let i = 0; i < n; i++) P.setXYZ(i, trail[trail.length - n + i][0], 0.004, -trail[trail.length - n + i][1]);
    if (n > 0 && cur.dog) { P.setXYZ(n - 1, x, 0.004, -y); }
    this.trailGeo.setDrawRange(0, n); P.needsUpdate = true; this.trail.computeLineDistances(); this.trail.visible = n > 1 && dg.root.visible;
    // ---- the comparison learner's own test walk (faint, dotted), fading out
    if (CMP_PATH && (now - CMP_PATH.at) / 1000 < CMP_PATH_SEC) {
      if (this.cp._src !== CMP_PATH) { const Pp = this.cpGeo.attributes.position, m = Math.min(2000, CMP_PATH.path.length);
        for (let i = 0; i < m; i++) Pp.setXYZ(i, CMP_PATH.path[i][0], 0.005, -CMP_PATH.path[i][1]);
        this.cpGeo.setDrawRange(0, m); Pp.needsUpdate = true; this.cp.computeLineDistances(); this.cp._src = CMP_PATH; }
      this.cp.visible = true; this.cpM.opacity = 0.5 * (1 - clamp(((now - CMP_PATH.at) / 1000 - CMP_PATH_SEC + 1.5) / 1.5));
    } else this.cp.visible = false;
    // ---- calm follow camera
    const f = {tx: lerp(0, x, 0.4), ty: lerp(0.6, y, 0.35), dist: 2.75, az: 0.36, el: 0.6};
    if (!this.cam) this.cam = Object.assign({}, f);
    else { const q = 1 - Math.exp(-dt * 1.2); for (const key in f) this.cam[key] = lerp(this.cam[key], f[key], q); }
    const c = this.cam, cam = this.camera, tgt = new THREE.Vector3(c.tx, 0.04, -c.ty);
    cam.position.set(tgt.x + Math.sin(c.az) * Math.cos(c.el) * c.dist, tgt.y + Math.sin(c.el) * c.dist, tgt.z + Math.cos(c.az) * Math.cos(c.el) * c.dist);
    cam.lookAt(tgt); cam.aspect = WW / WH; cam.updateProjectionMatrix();
    return labels;
  }
}
const WORLD = new LiveWorld();

// one view: label layer + camera strip
const view = document.createElement("div"); view.className = "view"; Object.assign(view.style, {left: 0, top: 0, width: WW + "px", height: WH + "px"});
view.innerHTML = '<div class="vlab" id="vlab">fly brain</div><div class="cam"><canvas width="192" height="48"></canvas><span>what the brain sees</span></div>';
viewsEl.appendChild(view);
const camCv = view.querySelector(".cam canvas"); camCv.style.width = "288px"; camCv.style.height = "72px"; camCv.style.background = "transparent";
const camCtx = camCv.getContext("2d");
const _v = new THREE.Vector3(), LAB = {};
function drawLabels(specs) {
  const seen = new Set();
  for (const s of specs) {
    let el = LAB[s.key]; if (!el) { el = document.createElement("div"); view.appendChild(el); LAB[s.key] = el; }
    if (el.className !== "lab " + s.cls) el.className = "lab " + s.cls;
    if (el._h !== s.html) { el.innerHTML = s.html; el._h = s.html; }
    _v.copy(s.p).project(WORLD.camera);
    const px = (_v.x * 0.5 + 0.5) * WW, py = (-_v.y * 0.5 + 0.5) * WH - (s.dy || 0);
    el.style.transform = `translate(${px.toFixed(1)}px, ${py.toFixed(1)}px) translate(-50%, -100%)`;
    el.style.opacity = _v.z < 1 ? 1 : 0; seen.add(s.key);
  }
  for (const k in LAB) if (!seen.has(k)) LAB[k].style.opacity = 0;
}
// camera: colour mode = 96x24 PNG strip; photo mode = 320x240 JPEG with each segmented part's outline (poly) and value
let CAM = {w: 96, h: 24, img_fmt: "png"}, PHOTO = false, TILE = {w: 192, h: 48};
function setupCam(h) {
  CAM = Object.assign({w: 96, h: 24, img_fmt: "png"}, h.cam || {});
  PHOTO = h.eyes === "photo" || CAM.img_fmt === "jpeg";
  const dw = PHOTO ? 300 : CAM.w * 3, dh = Math.round(dw * CAM.h / CAM.w);
  camCv.width = dw * 2; camCv.height = dh * 2; camCv.style.width = dw + "px"; camCv.style.height = dh + "px";
  TILE = PHOTO ? {w: 132, h: Math.round(132 * CAM.h / CAM.w)} : {w: 192, h: 48};
  montEl.querySelector(".grid").innerHTML = ""; montEl.querySelector(".grid").style.gridTemplateColumns = `repeat(${PHOTO ? 5 : 4}, auto)`;
}
const imgSrc = b64 => `data:image/${CAM.img_fmt === "jpeg" ? "jpeg" : "png"};base64,` + b64;
function showImg(b64, ctx, w, h, after) {
  const im = new Image();
  im.onload = () => { ctx.imageSmoothingEnabled = PHOTO; ctx.drawImage(im, 0, 0, w, h); if (after) after(ctx, w / CAM.w, h / CAM.h); };
  im.src = imgSrc(b64);
}
function camParts(f) {   // outlines + values of the parts the eyes segmented this tick (photo mode)
  const look = (f.look || []).filter(L => L.poly && L.poly.length > 2);
  return (ctx, sx, sy) => {
    // canvas is drawn at 2x: 2 px line = 1 css px; 22 px text = 11 css px on a paper tab (like the 3D labels)
    ctx.font = FONT(22); ctx.textBaseline = "middle";
    for (const L of look) {
      const col = L.n && L.n !== "?" && D.colours[L.n] ? lineCol(L.n) : INK;
      ctx.lineWidth = 2; ctx.strokeStyle = col; ctx.beginPath();
      L.poly.forEach(([px, py], i) => i ? ctx.lineTo(px * sx, py * sy) : ctx.moveTo(px * sx, py * sy)); ctx.closePath(); ctx.stroke();
      if (L.v != null && L.v >= 0) {
        const bx = L.box ? L.box[0] : Math.min(...L.poly.map(p => p[0])), by = L.box ? L.box[1] : Math.min(...L.poly.map(p => p[1]));
        const t = L.v.toFixed(2), tw = ctx.measureText(t).width, x = clamp(bx * sx, 0, ctx.canvas.width - tw - 10), y = Math.max(15, by * sy - 16);
        ctx.fillStyle = "rgba(239,233,220,0.86)"; ctx.fillRect(x, y - 14, tw + 10, 28);
        ctx.fillStyle = INK; ctx.fillText(t, x + 5, y + 1);
      }
    }
  };
}

// ---- training montage (the actual photos the brain was shown, in order)
const montEl = document.getElementById("montage"), dimEl = document.getElementById("dim");
function updateMontage() {
  const on = cur && cur.k === "look";
  montEl.style.opacity = on ? 1 - CARD_O : 0; dimEl.style.opacity = on ? 0.94 * (1 - CARD_O) : 0;   // the card goes first
  if (!on || !MONT_DIRTY) return; MONT_DIRTY = false;
  const grid = montEl.querySelector(".grid");
  while (grid.children.length < trainTiles.length) {
    const t = document.createElement("div"); t.className = "tile"; t.style.opacity = 1;
    t.innerHTML = `<canvas width="${TILE.w}" height="${TILE.h}" style="width:${TILE.w}px;height:${TILE.h}px"></canvas><div class="tn"></div>`; grid.appendChild(t);
  }
  while (grid.children.length > trainTiles.length) grid.removeChild(grid.lastChild);
  trainTiles.forEach((tt, i) => { const t = grid.children[i];
    if (t._img !== tt.img) { t._img = tt.img; showImg(tt.img, t.querySelector("canvas").getContext("2d"), TILE.w, TILE.h); }
    t.querySelector(".tn").innerHTML = tt.su ? '<span class="tk">sugar</span>' : "no reward";
    t.classList.toggle("cur", i === trainTiles.length - 1); });
  const nSu = H.filter(c => c.st === "train" && c.su).length, nAll = H.filter(c => c.st === "train").length;
  montEl.querySelector(".ms").textContent = `Photo ${nAll}. Apple photos come with sugar (${nSu} so far); other photos get nothing.`;
}

// ============================================================ caption, segments, title card
const segsEl = document.getElementById("segs");
let SEGS = [];
function shortTitle(k) { const t = (HELLO.titles || {})[k] || k; return t.split(":")[0].replace(/^Test.*/, "Test"); }
function buildSegs() {
  SEGS = [{keys: ["train"], label: "Reward training"}, {keys: ["check"], label: "Apple check"}]
    .concat(HELLO.route.map(r => ({keys: [r], label: shortTitle(r)})))
    .concat([{keys: (HELLO.tests || []).map(t => t[0]), label: "Tests"}]);
  segsEl.innerHTML = SEGS.map((s, i) => `<div class="seg"><i><b></b></i><span>${i + 1} ${s.label}</span></div>`).join("");
}
function segIndex(st) { return SEGS.findIndex(s => s.keys.includes(st)); }
function updateSegs() {
  if (!cur) return;
  const si = segIndex(cur.st);
  [...segsEl.children].forEach((el, i) => {
    let fr = i < si ? 1 : 0;
    if (i === si) {
      if (SEGS[i].keys.length > 1) { const ti = SEGS[i].keys.indexOf(cur.st); fr = (ti + (cur.put ? cur.put[0] / cur.put[1] : 0.5)) / SEGS[i].keys.length; }
      else if (cur.st === "train") fr = clamp(H.filter(c => c.st === "train").length / 30);
      else fr = cur.put ? (cur.put[0] - 0.5) / cur.put[1] : 0.5;
    }
    if (STATE.done) fr = 1;
    el.classList.toggle("on", i === si); el.querySelector("b").style.width = (100 * clamp(fr)) + "%";
  });
}
const cardEl = document.getElementById("card"), fadeEl = document.getElementById("fade");
function updateCard(now) {
  let o = 0;
  if (card && !card.shown && now - card.at > 4000) { card.shown = true; card.from = now; }   // a stage with no frame yet (paused, done)
  if (card) { const u = (now - card.at) / 1000, fin = card.shown ? (card.from - card.at) / 1000 + card.hold : Infinity;
    o = u < 0.3 ? u / 0.3 : u < fin ? 1 : 1 - (u - fin) / CARD_FADE;
    if (u > fin + CARD_FADE) card = null; }
  o = clamp(o);
  if (card) { const i = segIndex(card.st); cardEl.querySelector(".num").textContent = i >= 0 ? String(i + 1) : "";
    cardEl.querySelector(".t").textContent = card.text; }
  CARD_O = o; cardEl.style.opacity = o; fadeEl.style.opacity = 0.85 * o;
}
const _txt = {};
function setText(id, s, html) { s = String(s); if (_txt[id] !== s) { _txt[id] = s; const e = document.getElementById(id); if (html) e.innerHTML = s; else e.textContent = s; } }
const pretty = s => s.replace(/_/g, " ");
const grp = x => (Array.isArray(x) ? x : String(x).split("+")).join(" in ");
// what the dog is doing this tick, from the stream's own fields (src = which rule of the loop chose the command)
function doing(f) {
  if (!f || f.k === "look") return "";
  if (f.eaten || f.ate) return "eating the " + (f.eaten || (typeof f.ate === "string" ? f.ate : "fruit"));
  if (f.act === "climb") return "climbing into the " + (f.from || "bowl");
  switch (f.src) {
    case "steer": {
      const v = f.vals || [], b = v.indexOf(Math.max(...v)); let n = null, bv = -1;
      for (const L of f.look || []) if (L.t === b && L.n && L.n !== "?" && L.v > bv) { bv = L.v; n = L.n; }
      return n ? "heading for the " + n : "heading for something it values";
    }
    case "explore": return "exploring";
    case "scan": return "looking around";
    case "search": return "searching";
    case "bout": return "turning away";
    case "bump": return "bumped into something";
    case "avoid": return "steering clear";
    default: return "";
  }
}
function updateCaption() {
  if (!cur) return;
  setText("capt", cur.cap || ""); setText("act", STATE.done ? "" : doing(cur));
  let sub = "";
  const room = ROOMS[cur.room] ? ROOMS[cur.room].label : "";
  if (cur.k === "look") sub = "Photos only, the dog is not walking yet.";
  else if (cur.test) {
    const r = cur.result || null;
    sub = `${room}. Learning is off. It steers toward whatever it values most.`;
    if (r) sub = `Reached first: ${r.first == null ? "neither, time ran out" : grp(r.first === "target" ? r.target : r.other)}.`;
  } else {
    const seen = [...new Set((cur.seen || []).concat((cur.look || []).map(L => L.n).filter(n => n && n !== "?")))].join(", ");
    sub = `${room}. Put down ${cur.put ? cur.put[0] + " of " + cur.put[1] : ""}. ` + (seen ? "In view: " + seen + "." : "Nothing in view, it searches.");
    if (cur.ate) sub = "It touched the apple" + (cur.su ? " and got sugar." : ".");
  }
  if (STATE.done) { const dm = MARKS.filter(m => m.kind === "done").pop();
    if (dm) {
      const hl = (HELLO.tests || []).find(t => t[0] === HEADLINE), hw = f => f == null ? "reached neither" : "went to the " + grpName(f === "target" ? hl[1] : hl[2]);
      sub = "Run finished. Fly brain: " + (hl ? `main test, ${hw(dm.headline)}; ` : "") + `target first in ${dm.passed} of ${dm.n_tests} tests.`;
      if (dm.cmp) sub += ` ${((CMP_KINDS[dm.cmp.kind] ? CMP_KINDS[dm.cmp.kind].name : dm.cmp.label) || "").replace(/^./, c => c.toUpperCase())}: ` + (hl ? `main test, ${hw(dm.cmp.headline)}; ` : "") + `${dm.cmp.passed} of ${dm.cmp.n_tests}.`;
    } else sub = "Run finished."; }
  setText("capsub", sub);
}

// ============================================================ side: counters, figures, lists
function lineCol(n) { const c = D.colours[n] || [80, 80, 80], k = n === "cup" ? 0.62 : n === "box" ? 0.7 : n === "orange" ? 0.85 : 0.82;
  return `rgb(${Math.round(c[0] * k)},${Math.round(c[1] * k)},${Math.round(c[2] * k)})`; }
const FONT = (s, w = 400) => `${w} ${s}px system-ui, -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif`;
const g1 = document.getElementById("g1"), g2 = document.getElementById("g2");
function fitCanvas(cv) {
  const w = cv.clientWidth || 550, h = cv.clientHeight || 100, px = Math.min(2, devicePixelRatio || 1) * SCALE;
  const W = Math.round(w * px), Hh = Math.round(h * px);
  if (cv.width !== W || cv.height !== Hh) { cv.width = W; cv.height = Hh; }
  const g = cv.getContext("2d"); g.setTransform(px, 0, 0, px, 0, 0); g.clearRect(0, 0, w, h); return {g, w, h};
}
// ---- comparison learners. The stream's `cmp` may be null, one {label, v, di, ds, ...}, a list of those, or a dict keyed by label.
function cmpList(x) {
  if (!x) return [];
  if (Array.isArray(x)) return x.filter(o => o && typeof o === "object").map((o, i) => Object.assign({label: "comparison " + (i + 1)}, o));
  if (Array.isArray(x.v)) return [Object.assign({label: "loop-cut copy"}, x)];
  return Object.entries(x).map(([k, o]) => Array.isArray(o) ? {label: k, v: o} : Object.assign({label: k}, o));
}
// compact history `cv`: null, one array (loop-cut copy), or {label: v-array}
function cvMap(cv) {
  if (!cv) return null;
  if (Array.isArray(cv) && typeof cv[0] === "number") return {"loop-cut copy": cv};
  const out = {}; for (const o of cmpList(cv)) if (o.v) out[o.label] = o.v; return Object.keys(out).length ? out : null;
}
// demo_live.py runs at most one comparison learner at a time: state.compare = null | "cut" | "mlp" | "lineartd"
const CMP_KINDS = {cut: {name: "loop-cut copy"}, mlp: {name: "small neural network"}, lineartd: {name: "linear TD"}};
let SEL = "none";
const cmpName = () => (CMP_KINDS[SEL] || {name: "comparison"}).name;
function selLabel(c) { const l = Object.keys(c || {}); return SEL === "none" ? null : (l[0] || null); }
function selValues(c) { const m = c && c.cvm; if (!m) return null; const l = selLabel(m); return l ? m[l] : null; }
function syncSel() { const k = STATE.compare === true ? "cut" : STATE.compare; SEL = CMP_KINDS[k] ? k : "none"; }

function stageRuns() {  // [{st, a, b}] in tick order; consecutive test stages merged into one band
  const out = [], key = st => (HELLO.tests || []).some(t => t[0] === st) ? "tests" : st;
  for (const c of H) { const k = key(c.st), l = out[out.length - 1]; if (!l || l.k !== k) out.push({k, st: c.st, a: c.tick, b: c.tick}); else l.b = c.tick; }
  return out;
}
const GL = 36; let GR = 128;   // graph margins: left axis, right direct labels (wider when a comparison is shown)
function xMap(w) {
  const t0 = H.length ? H[0].tick : 0, t1 = Math.max(t0 + 60, H.length ? H[H.length - 1].tick : 0);
  return {t0, t1, X: t => GL + (w - GL - GR) * (t - t0) / Math.max(1, t1 - t0)};
}
function spread(items, lo, hi, gap) {   // de-collide label y positions inside [lo, hi]
  items.sort((a, b) => a.y - b.y);
  for (let i = 0; i < items.length; i++) items[i].ly = Math.max(items[i].y, i ? items[i - 1].ly + gap : lo);
  for (let i = items.length - 1; i >= 0; i--) items[i].ly = Math.min(items[i].ly, i < items.length - 1 ? items[i + 1].ly - gap : hi);
  return items;
}
function drawGraphs() {
  GR = SEL !== "none" && H.some(c => selValues(c)) ? 170 : 132;
  const runs = H.length ? stageRuns() : [];
  {
    const {g, w, h} = fitCanvas(g1), top = 20, bot = h - 22, {t0, t1, X} = xMap(w);
    let vmax = 0.2; for (const c of H) { for (const v of c.v) vmax = Math.max(vmax, v); const sv = selValues(c); if (sv) for (const v of sv) vmax = Math.max(vmax, v); }
    vmax = Math.ceil(vmax * 1.1 * 4) / 4;
    const Y = v => bot - (bot - top) * clamp(v / vmax, -0.03, 1.03);
    // stage bands, numbered like the stage bar under the 3D view; numbers never overlap
    g.font = FONT(12);
    const nums = [];
    runs.forEach((r, i) => {
      const xa = X(r.a), xb = X(r.b + 1);
      if (i % 2 === 1) { g.fillStyle = PAPER2; g.fillRect(xa, top, xb - xa, bot - top); }
      const si = r.k === "tests" ? SEGS.length - 1 : segIndex(r.st);
      if (si >= 0) nums.push({x: (xa + xb) / 2, t: String(si + 1)});
    });
    let lastX = -1e9; g.fillStyle = INK3; g.textAlign = "center";
    for (const n of nums) { const x = Math.min(w - GR - 4, Math.max(n.x, lastX + 13)); g.fillText(n.t, x, top - 7); lastX = x; }
    // axes
    g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(GL, top); g.lineTo(GL, bot); g.lineTo(w - GR, bot); g.stroke();
    g.fillStyle = INK2; g.textAlign = "right";
    const step = vmax > 2 ? 1 : vmax > 1 ? 0.5 : 0.25;
    for (let v = 0; v <= vmax + 1e-9; v += step) { g.fillText(v === 0 ? "0" : v.toFixed(2).replace(/0$/, ""), GL - 6, Y(v) + 4); g.beginPath(); g.moveTo(GL - 3, Y(v)); g.lineTo(GL, Y(v)); g.stroke(); }
    g.textAlign = "left"; g.fillStyle = INK3; g.fillText("tick " + t0, GL, bot + 16);
    g.textAlign = "right"; g.fillText("tick " + (H.length ? H[H.length - 1].tick : 0), w - GR, bot + 16); g.textAlign = "left";
    const hasRef = MARKS.some(m => m.kind === "values" && m.st === "train");
    if (hasRef) { const thr = LIVE.thrFrac * appleRef(); g.setLineDash([2, 3]); g.strokeStyle = INK3; g.beginPath(); g.moveTo(GL, Y(thr)); g.lineTo(w - GR, Y(thr)); g.stroke(); g.setLineDash([]); }
    // lines (solid = fly brain; dashed = selected comparison)
    const stepN = Math.max(1, Math.floor(H.length / 1400)), ends = [];
    const anySel = H.some(c => selValues(c));
    NAMES.forEach((n, j) => {
      if (firstSeen[n] == null && !H.some(c => c.v[j] > 0.05)) return;
      for (const dashed of anySel ? [false, true] : [false]) {
        g.strokeStyle = lineCol(n); g.lineWidth = dashed ? 1.2 : 1.8; g.setLineDash(dashed ? [4, 3] : []); g.beginPath();
        let started = false;
        for (let i = 0; i < H.length; i += stepN) { const c = H[i], sv = dashed ? selValues(c) : c.v, v = sv ? sv[j] : null;
          if (v == null) { started = false; continue; }
          if (!started) { g.moveTo(X(c.tick), Y(v)); started = true; } else g.lineTo(X(c.tick), Y(v)); }
        const lc = H[H.length - 1]; if (lc && !dashed) { g.lineTo(X(lc.tick), Y(lc.v[j])); const cvl = anySel ? selValues(lc) : null;
          ends.push({n, y: Y(lc.v[j]), v: lc.v[j], cv: cvl ? cvl[j] : null}); }
        g.stroke(); g.setLineDash([]);
      }
    });
    // direct labels: lines near zero (for the fly brain and, when shown, the comparison) share one grey label;
    // the rest are spread apart with leader lines. With a comparison: "apple 0.82" then a dashed tick and its value.
    const small = Math.max(0.04, 0.08 * vmax), low = e => e.v < small && (e.cv == null || e.cv < small);
    const lows = ends.filter(low), labs = ends.filter(e => !low(e));
    if (lows.length === 1) labs.push(lows[0]);
    else if (lows.length > 1) { const mv = Math.max(...lows.map(e => Math.max(e.v, e.cv ?? 0))); labs.push({n: null, y: Y(mv), v: mv, k: lows.length}); }
    const LF = 15; spread(labs, top + 6, bot - 2, LF + 4);
    g.font = FONT(LF); g.textBaseline = "middle";
    for (const e of labs) {
      const xe = w - GR, xl = xe + 12, col = e.n ? lineCol(e.n) : INK3;
      g.strokeStyle = col; g.lineWidth = 0.8; g.beginPath(); g.moveTo(xe + 2, e.y); g.lineTo(xl - 3, e.ly); g.stroke();
      g.fillStyle = col;
      if (!e.n) { g.fillText(`${e.k} others ≤ ${e.v.toFixed(2)}`, xl, e.ly); continue; }
      const t1 = `${e.n} ${e.v.toFixed(2)}`; g.fillText(t1, xl, e.ly);
      if (e.cv != null) { const x2 = xl + g.measureText(t1).width + 6;
        g.setLineDash([3, 2]); g.lineWidth = 1.2; g.beginPath(); g.moveTo(x2, e.ly); g.lineTo(x2 + 9, e.ly); g.stroke(); g.setLineDash([]);
        g.fillText(e.cv.toFixed(2), x2 + 13, e.ly); }
    }
    g.textBaseline = "alphabetic";
    const notes = []; if (anySel) notes.push("dashed: " + cmpName()); else if (hasRef) notes.push("dotted: 10% of the apple");
    setText("g1note", notes.join(", "));
  }
  {
    // dopamine, summed per 2 px column; two strips (from itself above, from us below), each on a square-root scale
    const {g, w, h} = fitCanvas(g2), top = 4, bot = h - 4, mid = (top + bot) / 2, {t0, t1, X} = xMap(w);
    const cols = Math.max(1, Math.floor((w - GL - GR) / 2)), us = new Float32Array(cols), se = new Float32Array(cols);
    for (const c of H) { const i = Math.min(cols - 1, Math.max(0, Math.floor((X(c.tick) - GL) / 2))); us[i] += c.di; se[i] += c.ds; }
    let mu = 1e-9, ms = 1e-9; for (let i = 0; i < cols; i++) { mu = Math.max(mu, us[i]); ms = Math.max(ms, se[i]); }
    const hh = mid - top - 3;
    for (const r of runs.slice(1)) { const x = Math.round(X(r.a)) + 0.5; g.strokeStyle = RULE; g.lineWidth = 1; g.beginPath(); g.moveTo(x, top); g.lineTo(x, bot); g.stroke(); }
    for (let i = 0; i < cols; i++) {
      const x = GL + i * 2;
      if (se[i] > 0) { const q = hh * Math.sqrt(se[i] / ms); g.fillStyle = SELF; g.fillRect(x, mid - 2 - q, 1.6, q); }
      if (us[i] > 0) { const q = hh * Math.sqrt(us[i] / mu); g.fillStyle = US; g.fillRect(x, mid + 2, 1.6, q); }
    }
    g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(GL, mid); g.lineTo(w - GR, mid); g.stroke();
    g.font = FONT(12.5); g.fillStyle = SELF; g.fillText("from itself", w - GR + 14, top + hh / 2 + 5);
    g.fillStyle = US; g.fillText("from us", w - GR + 14, mid + 2 + hh / 2 + 5);
  }
}
const learnEl = document.getElementById("learn"), testsEl = document.getElementById("tests");
let learnCols = null;
function buildLearn() { learnCols = null; }
// a test group is listed container first: ["bowl","orange"] reads "orange in a bowl"
function grpName(x) { const a = Array.isArray(x) ? x : String(x).split("+"); return a.length === 1 ? a[0] : `${a[a.length - 1]} in a ${a[0]}`; }
const HEADLINE = "headline";
function testOrder() { const t = (HELLO.tests || []).slice(); t.sort((a, b) => (b[0] === HEADLINE) - (a[0] === HEADLINE)); return t; }
function buildTests() { testsEl._sig = null; }
function buildPlace() {
  document.getElementById("place").innerHTML = '<option value="">nothing</option>' + Object.keys(CAT).map(n => `<option value="${n}">${n}</option>`).join("");
}
function roomOf(st) { const m = MARKS.find(q => q.kind === "stage" && q.st === st); return m && ROOMS[m.room] ? ROOMS[m.room].label.toLowerCase() : st.replace(/_/g, " "); }
function cmpVerdict(t) {   // the comparison learner's own walk of the same test (test_result mark), if the stream has it
  const r = MARKS.find(m => m.kind === "test_result" && m.test === t[0]);
  if (r && r.cmp && "first" in r.cmp) return r.cmp.first == null ? "neither, time ran out" : grpName(r.cmp.first === "target" ? t[1] : t[2]);
  return "";
}
function updateSide() {
  if (!cur) return;
  const k = cur.cnt || {};
  // rewards from us = ticks on which sugar was given (the same rule as the server's cnt.sugar), counted from the stream itself
  let nSu = 0; for (const c of H) if (c.su > 0) nSu++;
  const dm = MARKS.filter(m => m.kind === "done").pop(); if (dm && dm.sugar_total != null) nSu = dm.sugar_total;
  if (k.sugar != null && k.sugar !== nSu && !updateSide._warned) { updateSide._warned = 1; console.warn("sugar count: stream ticks", nSu, "server cnt.sugar", k.sugar); }
  setText("nUs", nSu);
  setText("nSelf", selfCount);
  const thr = LIVE.thrFrac * appleRef(), hasRef = MARKS.some(m => m.kind === "values" && m.st === "train");
  const cm = cvMap(cur.cmp), sl = selLabel(cm), sv = sl ? cm[sl] : null;
  // what it has worked out: one table, aligned value columns
  let rows = `<tr><th></th><th>status</th><th class="num">value</th>${sv ? `<th class="num cmpc">${cmpName()}</th>` : ""}</tr>`;
  NAMES.forEach((n, j) => {
    const v = cur.v[j];
    let s = "not shown yet", cls = "st";
    if (n === "apple" && H.some(c => c.su)) { s = "given sugar"; cls = "st a"; }
    else if (hasRef && v > thr) { s = "worked out by itself" + (crossed[n] ? ", " + roomOf(crossed[n]) : ""); cls = "st c"; }
    else if (firstSeen[n] != null) s = "shown, not valued";
    rows += `<tr><td class="nm"><span class="dot" style="background:${lineCol(n)}"></span>${n}</td><td class="${cls}">${s}</td><td class="num">${v.toFixed(2)}</td>${sv ? `<td class="num cmpc">${sv[j].toFixed(2)}</td>` : ""}</tr>`;
  });
  if (learnEl && learnEl._h !== rows) { learnEl.innerHTML = rows; learnEl._h = rows; }
  updateTests();
  // quiet one-line status
  const st = STATE.done ? "Run finished" : !connected ? "Reconnecting" : STATE.paused ? "Paused" : "Live";
  setText("status", `${st}, run ${HELLO.run}, seed ${HELLO.seed}, tick ${cur.tick}` + (STATE.done || STATE.paused ? "" : `, ${STATE.tps ? STATE.tps + " ticks/s" : "full speed"}`));
  setText("vlab", cur.cut ? "fly brain, self-reward loop cut" : "fly brain");
  setText("bPause", STATE.paused ? "Resume" : "Pause");
  const bc = $("bCut"); bc.classList.toggle("on", !!STATE.cut); bc.setAttribute("aria-pressed", STATE.cut ? "true" : "false");
  bc.title = STATE.cut ? "The self-reward loop is cut. Click to restore it (x)" : "Cut the self-reward loop (x)";
  const cs = document.getElementById("cmp"); if (document.activeElement !== cs && cs.value !== SEL) cs.value = SEL;
  const sp = document.getElementById("speed"), tv = String(STATE.tps ?? 8);
  if (document.activeElement !== sp) {
    if (![...sp.options].some(o => o.value === tv)) { const o = document.createElement("option"); o.value = tv; o.textContent = tv + " ticks/s";
      const after = [...sp.options].find(q => +q.value === 0 || +q.value > +tv); sp.insertBefore(o, after || null); }
    sp.value = tv;
  }
}
// test results: one line per learner for the main test, one line for the rest, a line only when a control went wrong
const art = w => (/^[aeiou]/.test(w) ? "an " : "a ") + w;
function grpAsk(x) { const a = Array.isArray(x) ? x : String(x).split("+"); return a.length === 1 ? a[0] : `${a[0]} with ${art(a[a.length - 1])}`; }
function testResults() {
  const res = {}; for (const m of MARKS) if (m.kind === "test_result") res[m.test] = m; return res;
}
function updateTests() {
  const tests = HELLO.tests || [], res = testResults(), ctl = HELLO.control_tests || [], kinds = HELLO.control_kinds || {};
  const started = STATE.done || (cur && cur.test) || Object.keys(res).length > 0;
  const box = document.getElementById("testsBox");
  if (box.classList.contains("on") !== !!started) { box.classList.toggle("on", !!started); dirtyG = true; }
  if (!started) return;
  const showC = SEL !== "none", cn = cmpName();
  const went = (first, t) => first == null ? "reached neither, time ran out" : "went to the " + grpName(first === "target" ? t[1] : t[2]);
  const cmpFirst = r => r && r.cmp && "first" in r.cmp ? {f: r.cmp.first} : null;
  let html = "";
  const hl = tests.find(t => t[0] === HEADLINE);
  if (hl) {
    const g2 = grpAsk(hl[2]), r = res[hl[0]], q = `Main test, ${grpAsk(hl[1])} or ${art(g2)}: `;
    const flyS = r ? "fly brain " + went(r.first, hl) : cur && cur.test === hl[0] ? "fly brain is walking" : "not run yet";
    html += `<div class="ln">${q}${flyS}</div>`;
    if (showC && r) { const c = cmpFirst(r); if (c) html += `<div class="ln">${cn.replace(/^./, x => x.toUpperCase())} ${went(c.f, hl)}</div>`; }
  }
  const others = tests.filter(t => t[0] !== HEADLINE && !ctl.includes(t[0]));
  const done = others.filter(t => res[t[0]]);
  if (others.length) {
    const nFly = done.filter(t => res[t[0]].first === "target").length;
    let s = `Other tests: fly brain ${nFly} of ${done.length}`;
    if (showC) { const dc = done.filter(t => cmpFirst(res[t[0]])); if (dc.length) s += `, ${cn} ${dc.filter(t => cmpFirst(res[t[0]]).f === "target").length} of ${dc.length}`; }
    if (done.length < others.length) s += `, ${others.length - done.length} still to run`;
    html += `<div class="ln mut">${s}</div>`;
  }
  // controls: say something only when one failed (negative: walked to the thing it should ignore; positive: did not reach its food)
  const bad = [];
  for (const t of tests.filter(t => ctl.includes(t[0]))) {
    const r = res[t[0]]; if (!r) continue;
    const kind = kinds[t[0]] || "control";
    const check = (first, who) => {
      if (kind === "negative" && first === "target") bad.push(`${who} walked to the ${grpName(t[1])}, which it should ignore`);
      else if (kind === "positive" && first !== "target") bad.push(`${who} did not reach the ${grpName(t[1])}, which it was trained on`);
    };
    check(r.first, "Fly brain");
    if (showC) { const c = cmpFirst(r); if (c) check(c.f, cn.replace(/^./, x => x.toUpperCase())); }
  }
  if (bad.length) html += `<div class="ln warn">Control: ${bad.join("; ")}.</div>`;
  setText("testsSum", html, true);
  // full per-test detail (behind "details"): headline first
  let tr = `<tr><th></th><th>fly brain went to</th>${showC ? `<th>${cn} went to</th>` : ""}</tr>`;
  for (const t of testOrder()) {
    const r = MARKS.find(m => m.kind === "test_result" && m.test === t[0]);
    let s = "";
    if (r) s = r.first == null ? "neither, time ran out" : grpName(r.first === "target" ? r.target : r.other);
    else if (cur.test === t[0]) s = "running";
    tr += `<tr class="${t[0] === HEADLINE ? "head" : ""}"><td class="nm">${grpName(t[1])} or ${grpName(t[2])}${(HELLO.control_tests || []).includes(t[0]) ? ' <span class="ctl">control</span>' : ""}</td><td class="rs">${s}</td>${showC ? `<td class="rs cmpc">${cmpVerdict(t)}</td>` : ""}</tr>`;
  }
  if (testsEl._h !== tr) { testsEl.innerHTML = tr; testsEl._h = tr; }
}
function setStatic() {
  const w = HELLO.wiring || {};
  setText("subtitle", w.source && /FlyWire/.test(w.source) ? "Real fly wiring, FlyWire v783" : "Synthetic fly-like wiring");
}

// ============================================================ controls
const $ = id => document.getElementById(id);
$("bPause").onclick = () => control({cmd: "toggle"});
$("bStep").onclick = () => control({cmd: "step", n: 1});
$("speed").onchange = e => control({cmd: "speed", tps: +e.target.value});
$("bCut").onclick = () => control({cmd: "cut", on: !STATE.cut});
$("cmp").onchange = e => { const k = e.target.value; control(k === "none" ? {cmd: "compare", on: false} : {cmd: "compare", on: true, kind: k}); };
$("bSkip").onclick = () => control({cmd: "skip"});
$("bNew").onclick = () => control({cmd: "restart"});
$("bSame").onclick = () => control({cmd: "restart", seed: HELLO ? HELLO.seed : undefined});
$("bRemove").onclick = () => { const n = $("place").value; if (n) control({cmd: "remove", name: n}); };
$("place").onchange = () => view.classList.toggle("placing", !!$("place").value);
const ray = new THREE.Raycaster(), floorPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
view.addEventListener("click", ev => {
  const n = $("place").value; if (!n) return;
  const r = view.getBoundingClientRect();
  const nx = (ev.clientX - r.left) / r.width * 2 - 1, ny = -((ev.clientY - r.top) / r.height * 2 - 1);
  ray.setFromCamera(new THREE.Vector2(nx, ny), WORLD.camera);
  const p = new THREE.Vector3(); if (!ray.ray.intersectPlane(floorPlane, p)) return;
  const B = D.rooms.bounds;
  control({cmd: "place", name: n, x: +clamp(p.x, B.x_min + 0.1, B.x_max - 0.1).toFixed(3), y: +clamp(-p.z, B.y_min + 0.1, B.y_max - 0.1).toFixed(3)});
});
addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT") return;
  if (e.code === "Space") { e.preventDefault(); control({cmd: "toggle"}); }
  else if (e.key === "s" || e.key === "ArrowRight") control({cmd: "step", n: 1});
  else if (e.key === "x") control({cmd: "cut", on: !STATE.cut});
  else if (e.key === "c") { const ks = ["none", "cut", "mlp", "lineartd"]; $("cmp").value = ks[(ks.indexOf(SEL) + 1) % ks.length]; $("cmp").onchange({target: $("cmp")}); }
  else if (e.key === "n") control({cmd: "skip"});
  else if (e.key === "R") control({cmd: "restart", seed: HELLO ? HELLO.seed : undefined});
  else if (e.key === "r") control({cmd: "restart"});
  else if (e.key === "h") $("foot").classList.toggle("pin");
});
if (RECORD) document.body.classList.add("rec");

// ============================================================ loop
let lastNow = performance.now(), gFrame = 0;
function loop(now) {
  const dt = Math.min(0.1, (now - lastNow) / 1000); lastNow = now;
  if (HELLO) try {
    drain(now);
    const labels = WORLD.frame(now, dt);
    renderer.setScissorTest(false); renderer.setViewport(0, 0, renderer.domElement.width, renderer.domElement.height);
    renderer.render(WORLD.scene, WORLD.camera);
    drawLabels(labels);
    if (pendingImg) { showImg(pendingImg.img, camCtx, camCv.width, camCv.height, PHOTO ? camParts(pendingImg) : null); pendingImg = null; }
    updateMontage(); updateCard(now); updateSegs(); updateCaption();
    if (dirtySide) { dirtySide = false; updateSide(); }
    if (dirtyG && (gFrame++ % 2 === 0)) { dirtyG = false; drawGraphs(); }
  } catch (e) { console.error(e); if (!loop._shown) { loop._shown = 1; errEl("Page error: " + e.message); } }
  requestAnimationFrame(loop);
}
addEventListener("resize", fitStage);
new ResizeObserver(() => { dirtyG = true; }).observe(g1);
fitStage();
connect(SERVER);
requestAnimationFrame(loop);
window.__live = {ingest, control, get state() { return {STATE, cur, H: H.length, MARKS: MARKS.length, EAT, queue: QUEUE.length, card: card && {st: card.st, shown: card.shown}, dog: WORLD.dog.root.position.toArray().concat([WORLD.dog.body.rotation.z])}; }};
</script>
</body>
</html>
"""

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-rewarding fly brain</title>
<style>
/* Field-notebook identity: warm paper, ink, two earthy accents (ochre = reward from us, verdigris = reward from itself).
   Serif for words, mono for numbers and labels. Thin rules, no cards, no shadows. */
:root { --paper:#efe9dc; --paper2:#e6dfcf; --ink:#1e1c18; --ink2:#5d574c; --ink3:#8c8577; --rule:#c9c0ac;
  --us:#a86a12; --self:#1f6e62; --sans:system-ui, -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif; --serif:var(--sans); --mono:var(--sans); }
* { box-sizing:border-box; }
html, body { margin:0; height:100%; background:var(--paper); overflow:hidden; color:var(--ink); font-family:var(--serif);
  -webkit-font-smoothing:antialiased; font-variant-numeric:tabular-nums; }
#stage { position:absolute; left:0; top:0; width:1920px; height:1080px; transform-origin:0 0; background:var(--paper); }
#top { position:absolute; left:40px; top:14px; right:40px; height:44px; display:flex; justify-content:space-between; align-items:center;
  border-bottom:1px solid var(--ink); }
.ttl { display:flex; align-items:baseline; gap:18px; }
.title { font-size:30px; font-weight:600; letter-spacing:-0.2px; line-height:1; }
.sub { font-family:var(--mono); font-size:15px; color:var(--ink3); letter-spacing:0.1px; }
.sub b { color:var(--ink); font-weight:600; }
.sub .a { color:var(--us); } .sub .c { color:var(--self); }
#pick { display:flex; gap:22px; align-items:center; font-family:var(--mono); font-size:14px; color:var(--ink2); }
#pick label { display:flex; gap:8px; align-items:center; }
select { font-family:var(--mono); font-size:14px; color:var(--ink); background:transparent; border:0; border-bottom:1px solid var(--ink2); border-radius:0; padding:2px 2px; }
#world { position:absolute; left:40px; top:72px; width:1250px; height:860px; overflow:hidden; background:var(--paper2); outline:1px solid var(--ink); }
#gl { position:absolute; left:0; top:0; width:1250px; height:860px; display:block; }
#fade { position:absolute; inset:0; background:var(--paper); opacity:0; pointer-events:none; }
.view { position:absolute; overflow:hidden; pointer-events:none; }
.vlab { position:absolute; left:16px; top:12px; font-family:var(--mono); font-size:15px; color:var(--ink); background:rgba(239,233,220,0.86); padding:3px 7px; }
.vlab small { font-size:15px; color:var(--ink2); margin-left:8px; }
.vsep { position:absolute; top:0; bottom:0; width:1px; background:var(--ink); }
.cam { position:absolute; right:16px; top:12px; text-align:right; background:rgba(239,233,220,0.86); padding:6px 7px 4px; }
.cam canvas { display:block; image-rendering:pixelated; image-rendering:crisp-edges; outline:1px solid var(--ink); background:#888; }
.cam span { display:block; font-family:var(--mono); font-size:13px; color:var(--ink2); margin-top:4px; }
.ff { position:absolute; left:16px; top:46px; font-family:var(--mono); font-size:14px; color:var(--ink2); background:rgba(239,233,220,0.86); padding:2px 7px; opacity:0; }
.lab { position:absolute; left:0; top:0; white-space:nowrap; transform:translate(-50%,-100%); font-family:var(--mono); font-size:16px; color:var(--ink);
  font-weight:650; will-change:transform,opacity; padding-bottom:22px; }
.lab::after { content:""; position:absolute; left:50%; bottom:2px; height:18px; border-left:1px solid var(--ink); opacity:0.7; }
.lab .v { color:var(--ink); font-weight:400; margin-left:6px; }
.lab.dog { padding-bottom:0; } .lab.dog::after { display:none; }
.lab.us { color:var(--us); } .lab.self { color:var(--self); } .lab.mute { color:var(--ink2); }
.verdict { position:absolute; left:16px; bottom:12px; font-family:var(--mono); font-size:16px; color:var(--ink); background:rgba(239,233,220,0.9); padding:4px 8px; opacity:0; white-space:nowrap; }
.verdict.yes { color:var(--self); }
#card { position:absolute; left:0; right:0; top:0; bottom:0; pointer-events:none; display:flex; align-items:center; justify-content:center; opacity:0; }
#card .txt { position:relative; font-size:50px; font-weight:500; letter-spacing:-0.3px; }
#card .num { font-family:var(--mono); font-size:22px; color:var(--ink2); margin-right:18px; vertical-align:middle; }
#capbox { position:absolute; left:40px; top:952px; width:1250px; height:100px; }
#segs { display:flex; gap:0; height:22px; align-items:flex-end; border-bottom:1px solid var(--rule); }
.seg { flex:1; height:22px; position:relative; cursor:pointer; }
.seg i { position:absolute; left:0; right:0; bottom:-1px; height:2px; }
.seg i b { position:absolute; left:0; top:0; bottom:0; width:0; background:var(--ink); }
.seg span { position:absolute; left:0; top:0; font-family:var(--mono); font-size:13px; color:var(--ink3); white-space:nowrap; }
.seg.on span { color:var(--ink); }
#cap { font-size:30px; margin-top:10px; line-height:1.15; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#cap.long { font-size:26px; white-space:normal; line-height:1.2; margin-top:9px; }
#capsub { font-family:var(--mono); font-size:15px; color:var(--ink2); margin-top:8px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
#capsub b { color:var(--ink); font-weight:500; }
#capsub .ffb { color:var(--ink2); margin-left:4px; }
#side { position:absolute; left:1330px; top:72px; width:550px; height:988px; display:flex; flex-direction:column; }
.ctrs { display:flex; gap:0; border-bottom:1px solid var(--rule); padding-bottom:10px; }
.ctr { flex:1; }
.ctr .n { font-family:var(--mono); font-size:40px; line-height:1; font-variant-numeric:tabular-nums; }
.ctr .l { font-size:17px; color:var(--ink2); margin-top:6px; }
.ctr .l2 { font-family:var(--mono); font-size:12.5px; color:var(--ink3); margin-top:3px; min-height:16px; }
.ctr.us .n { color:var(--us); } .ctr.self .n { color:var(--self); }
.gh { font-size:19px; margin:16px 0 2px; display:flex; justify-content:space-between; align-items:baseline; }
.gh span { font-family:var(--mono); font-size:12.5px; color:var(--ink3); }
canvas.g { display:block; width:550px; cursor:crosshair; }
#g1 { height:330px; } #g2 { height:140px; }
#side.tight #g1 { height:280px; } #side.tight #g2 { height:120px; }
#learn { margin-top:4px; border-top:1px solid var(--rule); }
.lr { display:flex; align-items:center; gap:10px; height:30px; font-size:17px; border-bottom:1px solid var(--paper2); }
.lr .dot { width:10px; height:10px; flex:none; }
.lr .nm { width:52px; }
.lr .st { font-family:var(--mono); font-size:13.5px; color:var(--ink3); flex:1; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lr .st.y { color:var(--ink); } .lr .st.y.c { color:var(--self); } .lr .st.y.a { color:var(--us); }
.lr .bs { font-family:var(--mono); font-size:12.5px; color:var(--ink3); white-space:nowrap; }
#fn { margin-top:auto; font-family:var(--mono); font-size:12.5px; line-height:1.45; color:var(--ink2); border-top:1px solid var(--rule); padding-top:6px; }
#fn .netnote { margin-top:4px; }
#foot { position:absolute; left:0; right:0; bottom:0; height:34px; padding:0 40px; display:flex; align-items:center; gap:14px; background:var(--paper);
  border-top:1px solid var(--rule); font-family:var(--mono); font-size:13px; color:var(--ink3); opacity:0; transition:opacity .2s; }
#foot:hover { opacity:1; }
#foot button { font:inherit; color:var(--ink); background:transparent; border:0; border-bottom:1px solid var(--ink2); padding:0 2px; cursor:pointer; }
#foot input[type=range] { flex:1; accent-color:#5d574c; }
#tm { font-variant-numeric:tabular-nums; min-width:92px; text-align:right; }
body.rec #foot, body.rec #pick { display:none; }
body.rec, body.rec * { cursor:none !important; }
#err { position:absolute; left:40px; top:120px; color:#9b2b1a; font-family:var(--mono); font-size:16px; white-space:pre-wrap; }
#dim { position:absolute; inset:0; background:rgba(239,233,220,0.9); opacity:0; pointer-events:none; }
#montage { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; opacity:0; pointer-events:none; }
#montage .mh { font-size:30px; margin-bottom:6px; }
#montage .ms { font-family:var(--mono); font-size:15px; color:var(--ink2); margin-bottom:20px; }
#montage .ms b { color:var(--us); font-weight:500; font-variant-numeric:tabular-nums; }
#montage .grid { display:grid; gap:12px 28px; }
.tile { position:relative; opacity:0; display:flex; align-items:center; gap:14px; }
.tile canvas { display:block; image-rendering:pixelated; image-rendering:crisp-edges; outline:1px solid var(--ink3); }
.tile .tn { font-family:var(--mono); font-size:13.5px; color:var(--ink2); width:120px; }
.tile .tk { color:var(--us); display:block; }
.tile.cur canvas { outline:2px solid var(--us); }
</style>
</head>
<body>
<div id="stage">
  <div id="top">
    <div class="ttl"><span class="title">Self-rewarding fly brain</span><span class="sub" id="subtitle"></span></div>
    <div id="pick">
      <label>Compare with <select id="cmp">
        <option value="none">Nothing</option>
        <option value="cut">Same brain, self-reward loop cut</option>
        <option value="net">Standard neural network (same size)</option>
      </select></label>
      <label>Room <select id="env"></select></label>
    </div>
  </div>
  <div id="world">
    <canvas id="gl"></canvas>
    <div id="views"></div>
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
    <span>Space play, R restart, 1 to 5 steps, C compare, E room, arrows seek</span>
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
const US = "#a86a12", SELF = "#1f6e62", INK = "#1e1c18", INK2 = "#5d574c", INK3 = "#8c8577", RULE = "#c9c0ac", PAPER = "#efe9dc", PAPER2 = "#e6dfcf";
const AMBER = US, CYAN = SELF;
const OBJ_ALL = Object.keys(D.colours);

// ============================================================ static text
const STAGES = {
  intro: {n: 1, card: "It knows nothing", cap: "It starts knowing nothing.",
          sub: "A robot dog driven by a model of the fruit-fly brain. Nothing has any value to it yet."},
  teach: {n: 2, card: "We reward it once", cap: "We reward it once: apple + sugar.", sub: "The only reward we ever give it"},
  A: {n: 3, card: "It sees the bowl, then the apple", cap: "Red bowl, then the apple. No reward.",
      sub: "Green ticks: dopamine the brain fires on its own"},
  B: {n: 4, card: "The apple is gone", cap: "Blue card, then the empty bowl. No apple, no reward.", sub: "The apple is not here"},
  ctrl: {n: 4, card: "A box nobody cares about", cap: "A green box on its own. No reward.", sub: "Nothing ever follows it"},
  test_card: {n: 5, card: "Which one does it walk to?", cap: "Blue card, or a yellow cup it has never seen?",
              sub: "No learning now: it steers toward whatever it values most"},
  test_box: {n: 5, card: "Box or cup?", cap: "Green box, or the yellow cup?", sub: "Neither was ever valued"},
  final: {n: 5, card: "Result", cap: D.summary, sub: ""},
};
if (D.source === "together") Object.assign(STAGES, {
  teach: {n: 2, card: "We teach it one thing", cap: "First we teach it one thing: apples are good.", sub: "", montage: true},
  A: {n: 3, card: "The apple sits next to a bowl", cap: "Now the apple sits next to a bowl. No reward.", sub: "Green ticks: dopamine the brain fires on its own",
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

//<<SHARED3D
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
  const floor = mesh(new THREE.BoxGeometry(W, 0.08, H), [mat(0x8a7f6c), mat(0x8a7f6c), new THREE.MeshStandardMaterial({map: ft, roughness: R.floor.kind === "tile" ? 0.45 : 0.85}), mat(0x8a7f6c), mat(0x7b715f), mat(0x7b715f)], false, true);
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
    const rug = mesh(new THREE.CylinderGeometry(1.0, 1.0, 0.008, 48), mat(0xa89a82, {roughness: 1}), false, true); rug.position.set(0, 0.004, -0.55); g.add(rug);
  }
  for (const f of R.furniture) buildFurniture(g, f);
  g.userData.light = outdoor ? {hemi: 1.5, sun: 1.9} : {hemi: 1.35, sun: 1.55};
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
function makeObject(name, ghost, R = D.objR) {
  const g = new THREE.Group(), col = rgbHex(D.colours[name].map(c => c / 255));
  const M = ghost ? new THREE.MeshBasicMaterial({color: col, transparent: true, opacity: 0.22, depthWrite: false, wireframe: false})
                  : new THREE.MeshStandardMaterial({color: col, roughness: 0.42, metalness: 0.0});
  const M2 = ghost ? M : new THREE.MeshStandardMaterial({color: rgbHex(D.colours[name].map(c => c / 255), 0.7), roughness: 0.6});
  const add = (geo, m, x, y, z) => { const o = new THREE.Mesh(geo, m); o.position.set(x, y, z); o.castShadow = !ghost; o.receiveShadow = !ghost; g.add(o); return o; };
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
  } else if (name === "orange") {
    add(new THREE.SphereGeometry(R * 0.95, 28, 20), M, 0, R * 0.95, 0);
    add(new THREE.CylinderGeometry(0.004, 0.004, 0.008, 6), ghost ? M : mat(0x4f5a2a), 0, R * 1.9 + 0.003, 0);
  } else if (name === "mat") {
    add(new THREE.BoxGeometry(R * 2, 0.008, R * 1.5), M, 0, 0.004, 0);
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

//SHARED3D>>
// ============================================================ a world = one run's 3D scene
class World {
  constructor(run) {
    this.run = run;
    const sc = this.scene = new THREE.Scene();
    sc.background = new THREE.Color(PAPER2);
    sc.fog = new THREE.Fog(PAPER2, 7, 15);
    this.hemi = new THREE.HemisphereLight(0xfff4e2, 0x7d6c55, 1.35); sc.add(this.hemi);
    const L = this.sun = new THREE.DirectionalLight(0xfff0da, 1.55);
    L.position.set(1.6, 4.6, 2.0); L.target.position.set(0, 0, -0.8); L.castShadow = true;
    L.shadow.mapSize.set(2048, 2048); Object.assign(L.shadow.camera, {left: -2.6, right: 2.6, top: 2.6, bottom: -2.6, near: 0.5, far: 12});
    L.shadow.bias = -0.0005; L.shadow.normalBias = 0.02; L.shadow.radius = 5;
    sc.add(L, L.target);
    this.fill = new THREE.DirectionalLight(0xe8eef5, 0.35); this.fill.position.set(-3, 2, 2); sc.add(this.fill);
    this.rooms = {}; this.roomKey = null;
    this.dog = makeDog(); sc.add(this.dog.root);
    this.objs = {}; this.ghosts = {};
    for (const n of OBJ_ALL) {
      const o = makeObject(n, false); o.visible = false; sc.add(o); this.objs[n] = o;
      const g = makeObject(n, true); g.visible = false; sc.add(g); this.ghosts[n] = g;
    }
    // the one reward cue in the scene: a thin line of sight from the dog's eye to what it is looking at
    this.gazeM = new THREE.MeshBasicMaterial({color: new THREE.Color(INK), transparent: true, opacity: 0.3, depthWrite: false, toneMapped: false});
    this.gaze = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 1, 6, 1, true), this.gazeM);
    this.gaze.visible = false; sc.add(this.gaze);
    this.trailGeo = new THREE.BufferGeometry(); this.trailGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * 2000), 3));
    this.trail = new THREE.Line(this.trailGeo, new THREE.LineDashedMaterial({color: new THREE.Color(INK), dashSize: 0.025, gapSize: 0.018, transparent: true, opacity: 0.55}));
    this.trail.frustumCulled = false; sc.add(this.trail);
  }
  setRoom(key) {
    if (this.roomKey === key) return;
    if (this.roomKey) this.rooms[this.roomKey].visible = false;
    if (!this.rooms[key]) { this.rooms[key] = buildRoom(key); this.scene.add(this.rooms[key]); }
    const g = this.rooms[key]; g.visible = true; this.roomKey = key;
    const L = g.userData.light;
    this.hemi.intensity = L.hemi; this.sun.intensity = L.sun;
  }
  update(S, t) {
    const labels = [], run = this.run;
    const P = (x, y, z = 0) => new THREE.Vector3(x, z, -y);
    // ---- dog
    const dg = this.dog, [x, y, h] = S.dog;
    dg.root.position.set(x, 0, -y); dg.root.rotation.y = h;
    const still = !S.moving && !S.turning;
    dg.body.position.y = REDUCED ? 0 : (still ? 0.0015 * Math.sin(t * 2 * PI / 2.2) : 0.003 * Math.abs(Math.sin(S.gait)));
    const amp = S.moving ? 0.5 : (S.turning ? 0.25 : 0);
    dg.legs.forEach((Lg, i) => {
      const ph = S.gait * 2 + ((i === 0 || i === 3) ? 0 : PI);
      Lg.hip.rotation.z = amp * Math.sin(ph) * (i < 2 ? 1 : -1);
      Lg.knee.rotation.z = (i < 2 ? -0.35 : 0.35) * (1 + (amp ? 0.5 * Math.max(0, Math.sin(ph + 0.6)) : 0));
    });
    const yaw = S.headYaw || 0; dg.head.rotation.y = yaw; dg.gaze.rotation.y = yaw;
    dg.head.rotation.z = 0; dg.tail.rotation.z = 0.5;
    dg.coneM.opacity = 0; dg.edges.material.opacity = 0.22;
    dg.root.updateMatrixWorld(true);
    const hp = new THREE.Vector3(); dg.head.getWorldPosition(hp);
    // ---- objects (no halos: value is a number in the label and a line in the graph)
    for (const n of OBJ_ALL) { this.objs[n].visible = false; this.ghosts[n].visible = false; }
    const valOf = n => { const j = NAMES.indexOf(n); return j < 0 ? null : S.values[j]; };
    const objLabel = (key, n, px, py, z, a) => {
      const v = valOf(n);
      labels.push({key, p: P(px, py, z), html: n + (v == null ? "" : `<span class="v">${v.toFixed(2)}</span>`), cls: "obj", a});
    };
    let gazeAt = null;
    for (const o of S.objs) {
      const m = this.objs[o.name]; m.visible = true;
      let yy = 0, sc = 1, a = o.a;
      if (o.dropU != null) { const u = clamp(o.dropU); sc = 0.35 + 0.65 * eOut(u); a = Math.min(a, clamp(u * 2)); }
      if (o.leaveU != null) { const u = eIO(o.leaveU); yy = 0.12 * u; sc = 1 - 0.35 * u; a = 1 - clamp(u * 1.4); }
      if (S.st.startsWith("test") && o.a < 1) sc = 0.35 + 0.65 * o.a;
      m.position.set(o.x, yy + (o.z || 0), -o.y); m.scale.set(sc, sc, sc);
      if (o.name === "card") m.rotation.y = Math.atan2(-(S.dog[0] - o.x), (S.dog[1] - o.y)) + PI;
      m.visible = a > 0.02;
      if (o.leaveU == null && !o.inside) objLabel("o" + o.name, o.name, o.x, o.y, 0.2, clamp(a));
      if (S.gaze === o.name) gazeAt = P(o.x, o.y, 0.07);
    }
    if (S.ghost && S.ghost.a > 0.01) {
      const g = this.ghosts[S.ghost.name]; g.visible = true; g.position.set(S.ghost.x, 0, -S.ghost.y);
      g.children.forEach(c => c.material.opacity = 0.18 * S.ghost.a);
      labels.push({key: "g", p: P(S.ghost.x, S.ghost.y, 0.2), text: "(seen just before)", cls: "obj mute", a: S.ghost.a});
    }
    // ---- line of sight; brightens when dopamine fires (ochre = from us, verdigris = from itself)
    let k = 0, col = INK;
    for (const fx of S.fx) {
      const dur = fx.ff ? 0.35 : 0.9;
      if (fx.type === "sugar") { const q = 1 - clamp(fx.u / dur); if (q > k) { k = q; col = US; } }
      if (fx.type === "self") { const q = (1 - clamp(fx.u / dur)) * clamp(fx.s, 0.25, 1); if (q > k) { k = q; col = SELF; } }
      if (fx.type === "pe") { const q = (1 - clamp(fx.u / dur)) * clamp(fx.s, 0.25, 1) * 0.6; if (q > k) { k = q; col = INK; } }
    }
    if (!gazeAt && S.objs.length === 1 && S.lookU != null) gazeAt = P(S.objs[0].x, S.objs[0].y, 0.07);
    if (gazeAt) {
      const a = hp.clone().add(new THREE.Vector3(0, -0.005, 0)), d = gazeAt.clone().sub(a), len = d.length();
      this.gaze.visible = true; this.gaze.position.copy(a).addScaledVector(d, 0.5);
      this.gaze.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.normalize());
      const r = 0.0022 * (1 + 1.6 * k); this.gaze.scale.set(r, len, r);
      this.gazeM.color.set(INK).lerp(new THREE.Color(col), Math.min(1, k * 1.6)); this.gazeM.opacity = 0.28 + 0.62 * k;
    } else this.gaze.visible = false;
    // ---- test: trail
    const pos = this.trailGeo.attributes.position;
    if (S.trail) {
      const n = Math.min(2000, S.trail.length);
      for (let i = 0; i < n; i++) { const q = S.trail[S.trail.length - n + i]; pos.setXYZ(i, q[0], 0.004, -q[1]); }
      this.trailGeo.setDrawRange(0, n); pos.needsUpdate = true; this.trail.computeLineDistances(); this.trail.visible = n > 1;
    } else this.trail.visible = false;
    return labels;
  }
}

// ============================================================ layout, views, overlay
const stageEl = document.getElementById("stage"), worldEl = document.getElementById("world"), viewsEl = document.getElementById("views");
const WW = 1250, WH = 860;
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
  if (c === "none") VIEWS.push(makeView(FLY, {x: 0, y: 0, w: WW, h: WH}, "fly brain", "self-reward on"));
  else {
    const w2 = (WW - 2) / 2;
    VIEWS.push(makeView(FLY, {x: 0, y: 0, w: w2, h: WH}, "fly brain", "self-reward on"));
    const b = BY[c];
    VIEWS.push(makeView(b, {x: w2 + 2, y: 0, w: w2, h: WH}, c === "cut" ? "same brain" : "standard neural network",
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
  if (st === "intro") { dist = 3.3; az = 0.42; el = 0.52; ty = 0.7; }
  else if (st.startsWith("test") || st === "final") {
    const [x, y] = S.dog; tx = lerp(0, x, 0.5); ty = lerp(0.85, y, 0.35); dist = 2.6; az = 0.28; el = 0.55;
    if (S.t < seg.tc) { dist = 3.6; el = 0.58; }
    if (st === "final") { dist = 2.6; }
  } else {
    const wide = S.t < seg.tc + 0.2;
    dist = wide ? 3.1 : 2.4; el = wide ? 0.52 : 0.45; az = 0.38; ty = wide ? 0.7 : 0.55;
  }
  if (aspect < 1.25) dist *= 1.25 / aspect * 0.92;
  return {tx, ty, dist, az, el};
}
function placeCamera(v, S, dt, snap) {
  const f = framing(S, v.rect.w / v.rect.h);
  if (!v.camState || snap) v.camState = Object.assign({}, f);
  else { const k = 1 - Math.exp(-dt * 1.1); for (const key in f) v.camState[key] = lerp(v.camState[key], f[key], k); }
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
    if (s.html != null) { if (el._h !== s.html) { el.innerHTML = s.html; el._h = s.html; } }
    else if (el.textContent !== s.text) { el.textContent = s.text; el._h = null; }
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
  const w = cv.clientWidth || 550, h = cv.clientHeight || 100, px = Math.min(2, devicePixelRatio || 1) * SCALE * 1.0;
  const W = Math.round(w * px), H = Math.round(h * px);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  const g = cv.getContext("2d"); g.setTransform(px, 0, 0, px, 0, 0); g.clearRect(0, 0, w, h); return {g, w, h};
}
const FONT = (s, w = 400) => `${w} ${s}px system-ui, -apple-system, "Segoe UI", "Helvetica Neue", Arial, sans-serif`;
const lineCol = n => { const c = D.colours[n], k = n === "cup" ? 0.62 : n === "box" ? 0.7 : 0.82; return `rgb(${Math.round(c[0] * k)},${Math.round(c[1] * k)},${Math.round(c[2] * k)})`; };
const PHASE_SHORT = D.source === "together" ? {teach: "training", A: "apple + bowl", B: "bowl + card", ctrl: "box", test_card: "test", test_box: "test 2"}
  : {teach: "reward once", A: "bowl → apple", B: "card → bowl", ctrl: "box", test_card: "test", test_box: "test 2"};
function bands(g, X, top, bot, labels) {
  TL.segs.forEach((s, i) => {
    if (!PHASE_SHORT[s.st]) return;
    const x0 = X(s.t0), x1 = X(s.t1);
    if (i % 2) { g.fillStyle = "rgba(30,28,24,0.045)"; g.fillRect(x0, top, x1 - x0, bot - top); }
    g.strokeStyle = RULE; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(x0) + 0.5, top); g.lineTo(Math.round(x0) + 0.5, bot); g.stroke();
    if (labels) { g.fillStyle = INK3; g.font = FONT(12); g.textAlign = "left"; g.textBaseline = "top"; g.fillText(PHASE_SHORT[s.st], x0 + 3, 2); }
  });
}
let lastG = -1;
function drawGraphs(force) {
  if (!TL) return;
  if (!force && Math.abs(T - lastG) < 1e-4) return; lastG = T;
  const base = COMPARE === "none" ? null : BY[COMPARE];
  // ---- values
  {
    const {g, w, h} = fitCanvas(g1), L = 30, R = 96, top = 20, bot = h - 4;
    const X = t => L + (w - L - R) * t / TL.T;
    const runs = [FLY].concat(base ? [base] : []);
    let vmax = 0, vmin = 0;
    for (const r of runs) for (const k of r._kv) for (const x of k.v) { vmax = Math.max(vmax, x); vmin = Math.min(vmin, x); }
    vmax = Math.min(vmax, Math.max(1.1, FLY.applePost * 1.6)) * 1.08; vmin = Math.max(vmin, -0.5) * 1.1;
    const Y = v => bot - (bot - top) * (clamp(v, vmin, vmax) - vmin) / (vmax - vmin);
    bands(g, X, top, bot, true);
    g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(L + 0.5, top); g.lineTo(L + 0.5, bot); g.moveTo(L, Math.round(Y(0)) + 0.5); g.lineTo(w - R, Math.round(Y(0)) + 0.5); g.stroke();
    g.fillStyle = INK2; g.font = FONT(11.5); g.textAlign = "right"; g.textBaseline = "middle";
    for (const v of [0, 0.5, 1, 1.5].filter(v => v <= vmax)) { g.fillText(v.toFixed(1), L - 4, Y(v)); g.beginPath(); g.moveTo(L - 3, Math.round(Y(v)) + 0.5); g.lineTo(L, Math.round(Y(v)) + 0.5); g.stroke(); }
    // threshold
    g.setLineDash([2, 3]); g.strokeStyle = INK3; g.beginPath(); g.moveTo(L, Y(FLY.thr)); g.lineTo(w - R, Y(FLY.thr)); g.stroke(); g.setLineDash([]);
    g.fillStyle = INK3; g.font = FONT(11.5); g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("learned", L + 4, Y(FLY.thr) - 2);
    const N = 360, tEnd = T;
    const ends = [];
    runs.forEach((r, ri) => {
      NAMES.forEach((n, j) => {
        g.strokeStyle = lineCol(n); g.lineWidth = ri ? 1.2 : 1.8; g.globalAlpha = ri ? 0.75 : 1; g.setLineDash(ri ? [4, 3] : []);
        g.beginPath();
        for (let i = 0; i <= N; i++) { const t = tEnd * i / N, v = valueAt(r, t)[j]; i ? g.lineTo(X(t), Y(v)) : g.moveTo(X(t), Y(v)); }
        g.stroke(); g.setLineDash([]); g.globalAlpha = 1;
        const lt = r._learnT[n];
        if (lt != null && lt <= tEnd) { const v = valueAt(r, lt)[j]; g.fillStyle = PAPER; g.strokeStyle = lineCol(n); g.lineWidth = 1.3; g.beginPath(); g.arc(X(lt), Y(v), ri ? 2.5 : 3.5, 0, 7); g.fill(); g.stroke(); }
        ends.push({ri, n, y: Y(valueAt(r, tEnd)[j]), v: valueAt(r, tEnd)[j]});
      });
    });
    // direct labels at the line ends (de-collided)
    const lab = ends.filter(e => e.ri === 0 && FLY._seen[e.n] != null && FLY._seen[e.n] <= tEnd).sort((a, b) => a.y - b.y);
    for (let i = 1; i < lab.length; i++) if (lab[i].y - lab[i - 1].y < 17) lab[i].y = lab[i - 1].y + 17;
    const over = lab.length ? lab[lab.length - 1].y - (bot - 4) : 0; if (over > 0) lab.forEach(e => e.y -= over);
    const xe = X(tEnd);
    g.font = FONT(12.5); g.textBaseline = "middle"; g.textAlign = "left";
    lab.forEach(e => { g.fillStyle = lineCol(e.n); g.fillText(`${e.n} ${e.v.toFixed(2)}`, xe + 6, e.y); });
    if (base) { g.font = FONT(11.5); g.fillStyle = INK3; g.textAlign = "right"; g.textBaseline = "top"; g.fillText("dashed: " + (COMPARE === "cut" ? "loop cut" : "neural net"), w - 2, top + 2); }
    g.strokeStyle = INK; g.globalAlpha = 0.5; g.lineWidth = 1; g.beginPath(); g.moveTo(Math.round(xe) + 0.5, top); g.lineTo(Math.round(xe) + 0.5, bot); g.stroke(); g.globalAlpha = 1;
  }
  // ---- dopamine
  {
    const {g, w, h} = fitCanvas(g2), L = 30, R = 96, top = 18, bot = h - 4, mid = base && base.kind === "net" ? (top + bot) / 2 + 14 : bot;
    const X = t => L + (w - L - R) * t / TL.T;
    bands(g, X, top, bot, true);
    const dm = Math.max(...FLY._ev.map(e => e.di + e.ds)) * 1.05;
    const H = mid - top - 2;
    g.strokeStyle = INK; g.lineWidth = 1; g.beginPath(); g.moveTo(L, Math.round(mid) + 0.5); g.lineTo(w - R, Math.round(mid) + 0.5); g.moveTo(L + 0.5, top); g.lineTo(L + 0.5, mid); g.stroke();
    const bw = 1.5;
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
        g.fillStyle = INK3; g.fillRect(x - 0.75, mid + 1, 1.5, hh); }
      g.fillStyle = INK3; g.font = FONT(11.5); g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("net: |prediction error| (own scale)", L + 4, bot);
    }
    if (lastSugar && T >= lastSugar.t) {
      const x = Math.round(X(lastSugar.t)) + 2.5; g.setLineDash([2, 3]); g.strokeStyle = US; g.beginPath(); g.moveTo(x, top); g.lineTo(x, mid); g.stroke(); g.setLineDash([]);
      g.fillStyle = US; g.font = FONT(11.5); g.textAlign = "left"; g.textBaseline = "top"; g.fillText("last reward from us", x + 4, top + 2);
    }
    const xe = X(T);
    g.strokeStyle = INK; g.globalAlpha = 0.5; g.beginPath(); g.moveTo(Math.round(xe) + 0.5, top); g.lineTo(Math.round(xe) + 0.5, bot); g.stroke(); g.globalAlpha = 1;
    g.font = FONT(12.5); g.textAlign = "left"; g.textBaseline = "middle";
    g.fillStyle = US; g.fillText("from us", w - R + 8, top + 12);
    g.fillStyle = SELF; g.fillText("from itself", w - R + 8, top + 30);
    if (base && base.kind === "fly") { g.fillStyle = INK3; g.font = FONT(11.5); g.fillText("loop cut:", w - R + 8, top + 56); g.fillText("none, ever", w - R + 8, top + 72); }
  }
}
function scrubFrom(cv, ev) {
  const r = cv.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width * 550;
  const L = 30, R = 96; seek(clamp((x - L) / (550 - L - R)) * TL.T);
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
    if (r.kind === "net") return [n === "apple" ? "learned, we rewarded it" : (n === "bowl" || n === "card") ? "learned, no reward given" : "valued, never paired with anything", "y"];
    if (n === "apple") { const fade = v < 0.6 * maxValueUpTo(r, n, t); return ["learned, we rewarded it" + (fade ? ", fades without sugar" : ""), "y a"]; }
    if (n === "bowl") return ["learned by itself", "y c"];
    if (n === "card") return ["learned by itself, no apple was there", "y c"];
    return ["valued, never paired with anything", "y"];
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
  const d = document.createElement("div"); d.className = "seg"; d.innerHTML = `<i><b></b></i><span>${i + 1}  ${l.toLowerCase()}</span>`;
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
    sub = "Fly brain: " + FLY.verdict + (base ? ". " + (COMPARE === "cut" ? "Loop cut" : "Neural net") + ": " + base.verdict : "");
  } else {
    const room = ROOMS[roomFor(st)].label;
    if (st === "B" && ENV === "auto" && roomFor("B") !== roomFor("A")) sub = "New room, the apple is not here";
    sub = `${room}. ` + sub;
    if (S.tr) sub += `, ${D.source === "together" ? "view" : "trial"} ${S.tr[0]} of ${S.tr[1]}` + (S.ff ? ` <span class="ffb">${PACE.ffLabel}</span>` : "");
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
  card.style.opacity = a.toFixed(3); card.querySelector(".txt").style.transform = "none";
  card.querySelector(".num").textContent = st === "final" ? "" : String(info.n); card.querySelector(".t").textContent = info.card;
  // fade between rooms
  const prev = TL.segs[TL.segs.indexOf(seg) - 1];
  let fade = 0;
  if (prev && roomFor(prev.st) !== roomFor(st)) fade = bump(clamp(u / 0.7)) ;
  document.getElementById("fade").style.opacity = Math.max(0.95 * fade, 0.82 * a).toFixed(3);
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
    tile.insertAdjacentHTML("afterbegin", `<span class="tn">example ${j + 1}${f.su ? '<span class="tk">rewarded</span>' : '<span>no reward</span>'}</span>`);
    grid.appendChild(tile);
    MT.push({el: tile, t: TL.fT[i] + seeTiming(f).drop * 0.5, su: f.su, d: TL.fD[i]});
  });
  STAGES.teach.sub = `${MT.filter(m => m.su).length} example views of the apple, each paired with reward. The only reward it ever gets from us.`;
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
  const ms = document.querySelector("#montage .ms"), txt = `apple examples ${k} of ${MT.length}, rewarded ${ks}`;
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
      const txt = ok ? "walked to the card" : (res.approached_other ? "walked to the cup" :
        (Math.max(valueAt(v.run, T)[NAMES.indexOf("card")], valueAt(v.run, T)[NAMES.indexOf("cup")]) < v.run.thr ? "did not go anywhere: nothing here has value to it" : "did not reach the card"));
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
  D.real ? "Real fly wiring, FlyWire v783" : "Synthetic fly-like wiring";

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
