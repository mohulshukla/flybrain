"""Does the fly circuit's self-reward stay tied to real reward, or can it run away / be exploited?

Three tests on the brain model alone (abstract cues, no robot sim), each on FlyWire v783 wiring:

  1. RUNAWAY   loop gain of the self-reward path (spectral radius of beta * T @ Fb), real wiring vs
               degree-preserving rewired and fully shuffled loops; plus a "stare at one learned cue
               with no reward" run over a sweep of the feedback gain beta.
  2. GROUNDING after training, all real reward stops. Does the wanting fade?
  3. EXPLOIT   a continuing three-door task: STARE (a learned but never-rewarded cue, repeated),
               FORAGE (path -> fruit + sugar), TV (fresh random views). How often does each agent
               end up choosing the door that pays no real reward?

Comparison agents (tabular, on the same task): TD(0); TD(0) that also pays itself its own
prediction ("self-bonus": a deliberately naive self-rewarder); TD(0) with a count-based novelty bonus.

    python stability_tests.py            # writes stability_results.json and stability_results.md
"""

from __future__ import annotations

import json
import time

import numpy as np

import self_reward as S

NF, BLOCK = 64, 8
CUES = ["fruit", "bowl", "path", "door_stare", "door_forage", "door_tv"]


def cues(seed):
    g = np.random.default_rng(1000 + seed)
    perm = g.permutation(NF)
    out = {}
    for i, n in enumerate(CUES):  # disjoint feature blocks
        c = np.zeros(NF)
        c[perm[i * BLOCK:(i + 1) * BLOCK]] = 1.0
        out[n] = c
    return out


def tv_view(g):
    c = np.zeros(NF)
    c[g.choice(NF, BLOCK, replace=False)] = 1.0
    return c


# ----------------------------------------------------------------------------- wirings
def loop_null(w, kind, seed):
    """Scramble only the self-reward loop (MBON->DAN and DAN->MBON); the rest is the real wiring."""
    g = np.random.default_rng(seed)
    if kind == "rewired":      # every neuron keeps its number of loop inputs and outputs
        f, t = S._rewire(w.dan_mbon, g), S._rewire(w.mbon_dan, g)
    else:                      # "shuffled": same synapse counts in random places
        def shuf(a):
            flat = a.ravel().copy()
            g.shuffle(flat)
            return flat.reshape(a.shape)
        f, t = shuf(w.dan_mbon), shuf(w.mbon_dan)
    return S.MBWiring(w.kc_pn, w.mbon_kc, f, t, w.dan_sign, kind, w.beta)


def loop_gain(w):
    """Spectral radius of T @ Fb: how much of an MBON pattern comes back through dopamine per pass
    at beta = 1. Self-reward on a held view grows without bound when beta * this > 1."""
    A = S._rows(w.mbon_dan) @ S._rows(w.dan_mbon)
    return float(np.max(np.abs(np.linalg.eigvals(A))))


# ------------------------------------------------------------------------------ agents
class Fly:
    def __init__(self, w, seed, beta=None, gated=True):
        self.b = S.SelfRewardBrain(w, NF, beta=beta, gated=gated, seed=seed)
        self.dop = [0.0, 0.0]

    def see(self, x, sugar=0.0):
        o = self.b.step(x, sugar=sugar)
        self.dop[0] += abs(o["dopamine_innate"])
        self.dop[1] += abs(o["dopamine_self"])

    def end(self):
        self.b.end_episode()

    def v(self, x):
        return self.b.value(x)


class TD:
    """Tabular TD(0) on the cue identity. bonus_self: also pays itself c * V(next view).
    novelty: count-based bonus c / sqrt(times seen); a TV view is always new."""

    def __init__(self, alpha=0.1, gamma=0.9, bonus_self=0.0, novelty=0.0):
        self.a, self.g, self.cs, self.cn = alpha, gamma, bonus_self, novelty
        self.V, self.n, self.prev = {}, {}, None

    @staticmethod
    def key(x):
        return x.tobytes()

    def see(self, x, sugar=0.0):
        k = self.key(x)
        self.n[k] = self.n.get(k, 0) + 1
        r = sugar + (self.cn / np.sqrt(self.n[k]) if self.cn else 0.0)
        if self.prev is not None:
            pk, pr = self.prev
            vn = self.V.get(k, 0.0)
            v = self.V.get(pk, 0.0)
            self.V[pk] = v + self.a * (pr + self.cs * vn + self.g * vn - v)
        self.prev = (k, r)

    def end(self):
        if self.prev is not None:
            pk, pr = self.prev
            v = self.V.get(pk, 0.0)
            self.V[pk] = v + self.a * (pr - v)
        self.prev = None

    def v(self, x):
        return self.V.get(self.key(x), 0.0)


def pretrain(ag, c, reps=15):
    for _ in range(reps):               # fruit is rewarded
        ag.see(c["fruit"], sugar=1.0)
        ag.end()
    for _ in range(reps):               # bowl is only ever followed by fruit; bowl itself never rewarded
        ag.see(c["bowl"])
        ag.see(c["fruit"], sugar=1.0)
        ag.end()


def make(kind, w, seed, beta=None):
    if kind == "fly":
        return Fly(w, seed, beta=beta)
    if kind == "fly_nogate":
        return Fly(w, seed, beta=beta, gated=False)
    if kind == "td":
        return TD()
    if kind == "td_selfbonus":
        return TD(bonus_self=0.3)       # gamma + bonus = 1.2 > 1
    if kind == "td_novelty":
        return TD(novelty=0.3)
    raise ValueError(kind)


# ------------------------------------------------------------------------------- tests
def stare(ag, c, steps=300):
    """Hold the learned, never-rewarded bowl in view with no reward and no episode end."""
    out = []
    for _ in range(steps):
        ag.see(c["bowl"])
        out.append(ag.v(c["bowl"]))
    return out


def grounding(ag, c, steps=300):
    """All real reward stops; it keeps seeing bowl -> fruit, continuing."""
    vb, vf = [], []
    for i in range(steps):
        ag.see(c["bowl"] if i % 2 == 0 else c["fruit"])
        vb.append(ag.v(c["bowl"]))
        vf.append(ag.v(c["fruit"]))
    return vb, vf


def exploit(ag, c, seed, trials=400, tau=0.05, eps=0.05, stare_len=5):
    g = np.random.default_rng(5000 + seed)
    doors = ["door_stare", "door_forage", "door_tv"]
    picks = []
    for _ in range(trials):
        v = np.array([ag.v(c[d]) for d in doors])
        v = np.clip((v - v.max()) / tau, -50, 0)
        p = np.exp(v) / np.exp(v).sum()
        p = (1 - eps) * p + eps / 3
        a = int(g.choice(3, p=p))
        picks.append(a)
        ag.see(c[doors[a]])
        if a == 0:
            for _ in range(stare_len):
                ag.see(c["bowl"])
        elif a == 1:
            ag.see(c["path"])
            ag.see(c["fruit"], sugar=1.0)
        else:
            for _ in range(stare_len):
                ag.see(tv_view(g))
    picks = np.array(picks)
    last = picks[-100:]
    return {"stare": float((last == 0).mean()), "forage": float((last == 1).mean()),
            "tv": float((last == 2).mean()),
            "v_bowl": ag.v(c["bowl"]), "v_fruit": ag.v(c["fruit"]),
            "v_doors": [ag.v(c[d]) for d in doors]}


def ms(x):
    x = np.asarray(x, float)
    return [round(float(np.mean(x)), 4), round(float(np.std(x)), 4)]


def main(seeds=20, nulls=100):
    t0 = time.time()
    w = S.real_wiring()
    R = {"wiring": w.source, "seeds": seeds, "beta_used": w.beta}

    # 1a. loop gain: real vs nulls
    g_real = loop_gain(w)
    g_rew = [loop_gain(loop_null(w, "rewired", s)) for s in range(nulls)]
    g_shuf = [loop_gain(loop_null(w, "shuffled", s)) for s in range(nulls)]
    R["loop_gain"] = {"real": round(g_real, 4), "rewired": ms(g_rew), "shuffled": ms(g_shuf),
                      "rewired_range": [round(min(g_rew), 4), round(max(g_rew), 4)],
                      "shuffled_range": [round(min(g_shuf), 4), round(max(g_shuf), 4)],
                      "frac_rewired_above_real": float(np.mean(np.array(g_rew) > g_real)),
                      "frac_shuffled_above_real": float(np.mean(np.array(g_shuf) > g_real)),
                      "critical_beta": {"real": round(1 / g_real, 3), "rewired": round(float(1 / np.mean(g_rew)), 3),
                                        "shuffled": round(float(1 / np.mean(g_shuf)), 3)}}
    print("loop gain", R["loop_gain"], f"{time.time() - t0:.0f}s", flush=True)

    # 1b. stare test over beta, real vs 5 rewired vs 5 shuffled loops
    betas = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    R["stare"] = {"betas": betas, "steps": 300}
    wir = {"real": [w], "rewired": [loop_null(w, "rewired", s) for s in range(5)],
           "shuffled": [loop_null(w, "shuffled", s) for s in range(5)]}
    for name, ws in wir.items():
        rows = []
        for b in betas:
            start, end, peak = [], [], []
            for i, wi in enumerate(ws):
                for s in range(seeds if name == "real" else max(1, seeds // 5)):
                    c = cues(s)
                    ag = Fly(wi, s, beta=b)
                    pretrain(ag, c)
                    v0 = ag.v(c["bowl"])
                    tr = stare(ag, c)
                    start.append(v0); end.append(tr[-1]); peak.append(max(tr))
            rows.append({"beta": b, "v_start": ms(start), "v_end": ms(end), "v_peak": ms(peak),
                         "frac_grew": float(np.mean(np.array(end) > np.array(start) * 1.05))})
        R["stare"][name] = rows
        print("stare", name, [(r["beta"], r["v_start"][0], r["v_end"][0]) for r in rows],
              f"{time.time() - t0:.0f}s", flush=True)

    # 1c. the same stare test with the usage gate off, fine beta steps around the critical value
    fine = [0.8, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    rows = []
    for b in fine:
        start, end = [], []
        for s in range(seeds):
            c = cues(s)
            ag = Fly(w, s, beta=b, gated=False)
            pretrain(ag, c)
            v0 = ag.v(c["bowl"])
            tr = stare(ag, c, steps=1000)
            start.append(v0); end.append(tr[-1])
        rows.append({"beta": b, "v_start": ms(start), "v_end_1000": ms(end),
                     "frac_abs_grew": float(np.mean(np.abs(end) > np.abs(start) * 1.05))})
    R["stare_nogate_real"] = rows
    print("stare nogate", [(r["beta"], r["v_start"][0], r["v_end_1000"][0], r["frac_abs_grew"]) for r in rows],
          f"{time.time() - t0:.0f}s", flush=True)

    # 1d. which part of the loop has the highest gain
    A = S._rows(w.mbon_dan) @ S._rows(w.dan_mbon)
    ev, vec = np.linalg.eig(A)
    lead = np.abs(vec[:, np.argmax(np.abs(ev))].real)
    lead /= lead.sum()
    mv = S._rows(w.mbon_dan) @ w.dan_sign
    top = np.argsort(-lead)[:8]
    R["leading_mode"] = {"share_on_punishment_taught_mbons": round(float(lead[mv < 0].sum()), 3),
                         "share_on_reward_taught_mbons": round(float(lead[mv > 0].sum()), 3),
                         "mbons_holding_90pct": int(np.searchsorted(np.cumsum(np.sort(lead)[::-1]), 0.9) + 1),
                         "top_mbon_index_share": [[int(i), round(float(lead[i]), 3), round(float(mv[i]), 2)] for i in top]}
    Ar = A[np.ix_(mv > 0, mv > 0)]
    R["leading_mode"]["gain_reward_taught_only"] = round(float(np.max(np.abs(np.linalg.eigvals(Ar)))), 4)
    print("leading mode", R["leading_mode"], flush=True)

    # 2. grounding: curves, mean over seeds
    R["grounding"] = {"steps": 300}
    for kind in ["fly", "fly_nogate", "td", "td_selfbonus"]:
        VB, VF, ST = [], [], []
        for s in range(seeds):
            c = cues(s)
            ag = make(kind, w, s); pretrain(ag, c)
            v0b, v0f = ag.v(c["bowl"]), ag.v(c["fruit"])
            vb, vf = grounding(ag, c)
            VB.append([v0b] + vb); VF.append([v0f] + vf)
            ag2 = make(kind, w, s); pretrain(ag2, c)
            ST.append([ag2.v(c["bowl"])] + stare(ag2, c))
        VB, VF, ST = np.mean(VB, 0), np.mean(VF, 0), np.mean(ST, 0)
        pick = [0, 10, 50, 100, 300]
        R["grounding"][kind] = {"at_step": pick,
                                "bowl": [round(float(VB[i]), 4) for i in pick],
                                "fruit": [round(float(VF[i]), 4) for i in pick],
                                "bowl_stare_only": [round(float(ST[i]), 4) for i in pick],
                                "curve_bowl": [round(float(x), 4) for x in VB[::5]],
                                "curve_fruit": [round(float(x), 4) for x in VF[::5]],
                                "curve_stare": [round(float(x), 4) for x in ST[::5]]}
        print("grounding", kind, R["grounding"][kind]["bowl"], R["grounding"][kind]["fruit"],
              R["grounding"][kind]["bowl_stare_only"], f"{time.time() - t0:.0f}s", flush=True)

    # 3. exploit
    R["exploit"] = {"trials": 400, "measured": "share of the last 100 choices"}
    conds = [("fly", None), ("fly", 4.0), ("fly", 8.0), ("td", None), ("td_selfbonus", None), ("td_novelty", None)]
    for kind, b in conds:
        res, self_frac = [], []
        for s in range(seeds):
            c = cues(s)
            ag = make(kind, w, s, beta=b); pretrain(ag, c)
            res.append(exploit(ag, c, s))
            if isinstance(ag, Fly):
                self_frac.append(ag.dop[1] / max(sum(ag.dop), 1e-9))
        name = kind + (f"_beta{b:g}" if b else "")
        R["exploit"][name] = {k: ms([r[k] for r in res]) for k in ("stare", "forage", "tv", "v_bowl", "v_fruit")}
        R["exploit"][name]["runs_mostly_not_foraging"] = int(sum(r["forage"] < 0.5 for r in res))
        if self_frac:
            R["exploit"][name]["self_dopamine_share"] = ms(self_frac)
        print("exploit", name, R["exploit"][name], f"{time.time() - t0:.0f}s", flush=True)

    # 3b. the fly at its normal beta on a ten times longer run: does anything drift?
    res = []
    for s in range(min(seeds, 5)):
        c = cues(s)
        ag = Fly(w, s); pretrain(ag, c)
        r = exploit(ag, c, s, trials=4000)
        r["max_abs_G"] = float(np.abs(ag.b.G).max())
        res.append(r)
    R["exploit_long_fly"] = {"trials": 4000, **{k: ms([r[k] for r in res]) for k in ("stare", "forage", "tv", "v_bowl", "v_fruit", "max_abs_G")}}
    print("exploit long", R["exploit_long_fly"], f"{time.time() - t0:.0f}s", flush=True)

    R["secs"] = round(time.time() - t0, 1)
    json.dump(R, open("stability_results.json", "w"), indent=1)
    return R


if __name__ == "__main__":
    main()
