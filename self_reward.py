"""Self-reward on fly mushroom-body wiring. Starter for the Neuraffica hackathon.

Two parts:
  1. INNATE reward: a fixed "sugar" signal drives the reward dopamine neurons (DANs).
  2. LEARNED reward: Kenyon cells (KC) -> output neurons (MBON) learn to predict it, and
     MBON -> DAN feedback lets a learned cue fire dopamine by itself and teach other cues.

Run the built-in check (no robot, no data needed):
    python self_reward.py

Use the real wiring (needs the kit's data folder, see real_wiring):
    kit/.venv/bin/python self_reward.py --real

Matrices are (post, pre), like the kit's CircuitPack.W.
"""

from __future__ import annotations

import argparse
import zlib
from dataclasses import dataclass

import numpy as np


# ----------------------------------------------------------------------------- wiring
@dataclass
class MBWiring:
    kc_pn: np.ndarray    # (K, P) projection neurons -> Kenyon cells, synapse counts
    mbon_kc: np.ndarray  # (M, K) Kenyon cells -> output neurons, synapse counts
    dan_mbon: np.ndarray  # (D, M) FEEDBACK: output neurons -> dopamine neurons
    mbon_dan: np.ndarray  # (M, D) teaching: which dopamine neurons instruct which MBON
    dan_sign: np.ndarray  # (D,) +1 reward (PAM), -1 punishment (PPL1)
    source: str = "synthetic"
    beta: float = 0.7     # feedback gain that suits this wiring (see real_wiring)


def synthetic_wiring(seed=0, P=120, K=2000, M=30, D=40) -> MBWiring:
    """Placeholder with roughly fly-like shapes. NOT the connectome. For plumbing tests only."""
    g = np.random.default_rng(seed)
    kc_pn = np.zeros((K, P))
    for i in range(K):  # each KC samples ~6 inputs
        kc_pn[i, g.choice(P, 6, replace=False)] = g.integers(3, 15, 6)
    mbon_kc = (g.random((M, K)) < 0.3) * g.integers(1, 20, (M, K))
    comp = np.arange(M) % D  # MBON j shares a compartment with DAN comp[j]
    mbon_dan = np.zeros((M, D))
    mbon_dan[np.arange(M), comp] = 1.0
    dan_mbon = mbon_dan.T * 0.6 + (g.random((D, M)) < 0.1) * 0.4  # loops + cross-compartment
    dan_sign = np.where(np.arange(D) < int(0.7 * D), 1.0, -1.0)
    return MBWiring(kc_pn, mbon_kc.astype(float), dan_mbon, mbon_dan, dan_sign)


def real_wiring(min_syn=5) -> MBWiring:
    """Pull the mushroom body out of FlyWire v783 with the kit's loaders.

    Needs pandas + pyarrow (use kit/.venv/bin/python) and the kit's data in kit/data
    (852 MB connections file + annotations; `flybrain-data download --required-only`).
    Checked 2026-12-05: 685 PN, 5,177 KC, 96 MBON, 323 DAN (307 PAM, 16 PPL1);
    21,509 PN->KC, 21,438 KC->MBON, 465 MBON->DAN and 732 DAN->MBON pairs with >= 5 synapses.
    All synapses are treated as excitatory (MBON transmitter signs are ignored).
    """
    import os
    import sys
    from pathlib import Path

    cache = Path(__file__).resolve().parent / "mb_wiring_flywire783.npz"
    if cache.exists() and min_syn == 5:  # small extracted copy: no kit, pandas or download needed
        z = np.load(cache)
        mats = {}
        for k in ("kc_pn", "mbon_kc", "dan_mbon", "mbon_dan"):
            m = np.zeros(tuple(z[k + "_shape"]))
            m[z[k + "_post"], z[k + "_pre"]] = z[k + "_syn"]
            mats[k] = m
        return MBWiring(dan_sign=z["dan_sign"].astype(float), source="FlyWire v783", beta=1.5, **mats)

    import pandas as pd

    kit = Path(__file__).resolve().parent / "kit"  # the Neuraffica starter kit, cloned here
    sys.path.insert(0, str(kit / "packages" / "flybrain-data" / "src"))
    from flybrain_data.build import FILES, _sign_of, default_data_dir, load_edges

    d = Path(os.environ["FLYBRAIN_DATA"]) if "FLYBRAIN_DATA" in os.environ else kit / "data"
    if not (d / FILES["connections"].name).exists():
        d = default_data_dir()
    ann = pd.read_csv(d / FILES["annotations"].name, sep="\t", low_memory=False,
                      dtype={"root_id": "int64"})
    ct = ann.cell_type.fillna("").astype(str)
    cc = ann.cell_class.fillna("").astype(str) if "cell_class" in ann else ct
    groups = {
        "PN": cc.eq("ALPN"),
        "KC": cc.eq("Kenyon_Cell") | ct.str.startswith("KC"),
        "MBON": cc.eq("MBON") | ct.str.startswith("MBON"),
        "DAN": ct.str.startswith("PAM") | ct.str.startswith("PPL1"),
    }
    idx = {k: ann.root_id[m].to_numpy(np.int64) for k, m in groups.items()}
    print({k: len(v) for k, v in idx.items()})
    ids = np.concatenate(list(idx.values()))
    pos = {r: i for i, r in enumerate(ids)}
    e = load_edges(d / FILES["connections"].name, ids)
    n = len(ids)
    W = np.zeros((n, n))
    np.add.at(W, (e.post_pt_root_id.map(pos).to_numpy(), e.pre_pt_root_id.map(pos).to_numpy()),
              e.syn_count.to_numpy())
    W[W < min_syn] = 0
    off = np.cumsum([0] + [len(v) for v in idx.values()])
    sl = {k: slice(off[i], off[i + 1]) for i, k in enumerate(idx)}
    dan_types = ct[groups["DAN"]].to_numpy()
    _ = _sign_of  # transmitter signs are in the kit if you want inhibitory MBONs later
    w = MBWiring(
        kc_pn=W[sl["KC"], sl["PN"]], mbon_kc=W[sl["MBON"], sl["KC"]],
        dan_mbon=W[sl["DAN"], sl["MBON"]], mbon_dan=W[sl["MBON"], sl["DAN"]],
        dan_sign=np.where(np.char.startswith(dan_types.astype(str), "PAM"), 1.0, -1.0),
        source="FlyWire v783",
        # Feedback gain. The real loop is more diluted than the synthetic one (only 188 of 323
        # DANs get MBON input), so 0.7 gives ~0.25 value kept per hop; 1.5 gives ~0.5 per hop,
        # still decaying. Controls built from this wiring inherit the same gain.
        beta=1.5,
    )
    if min_syn == 5:  # save the extracted mushroom body so others can skip the 852 MB download
        out = {"dan_sign": w.dan_sign.astype(np.int8)}
        for k in ("kc_pn", "mbon_kc", "dan_mbon", "mbon_dan"):
            m = getattr(w, k)
            post, pre = np.nonzero(m)
            out.update({k + "_shape": np.array(m.shape), k + "_post": post.astype(np.int32),
                        k + "_pre": pre.astype(np.int32), k + "_syn": m[post, pre].astype(np.int32)})
        np.savez_compressed(cache, **out)
    return w


def _rewire(a: np.ndarray, g, swaps_per_edge=10) -> np.ndarray:
    """Degree-preserving double-edge swaps on a (post, pre) matrix. Each weight stays with
    its presynaptic neuron; every neuron keeps its number of inputs and outputs."""
    post, pre = np.nonzero(a)
    wts = a[post, pre].copy()
    n = len(post)
    if n < 2:
        return a.copy()
    post = post.copy()
    have = set(zip(post.tolist(), pre.tolist()))
    pairs = g.integers(0, n, (swaps_per_edge * n, 2))
    for e1, e2 in pairs.tolist():
        i1, j1, i2, j2 = post[e1], pre[e1], post[e2], pre[e2]
        if i1 == i2 or j1 == j2 or (i2, j1) in have or (i1, j2) in have:
            continue
        have.discard((i1, j1)); have.discard((i2, j2))
        have.add((i2, j1)); have.add((i1, j2))
        post[e1], post[e2] = i2, i1
    out = np.zeros_like(a)
    out[post, pre] = wts
    return out


def control(w: MBWiring, kind: str, seed=0) -> MBWiring:
    """Quick controls. For the submission use the kit's degree-preserving rewire instead."""
    g = np.random.default_rng(seed)

    def shuf(a):  # same weights, random places
        flat = a.ravel().copy()
        g.shuffle(flat)
        return flat.reshape(a.shape)

    if kind == "rewired":  # same in/out degree for every neuron, partners scrambled
        return MBWiring(_rewire(w.kc_pn, g), _rewire(w.mbon_kc, g), _rewire(w.dan_mbon, g),
                        _rewire(w.mbon_dan, g), w.dan_sign, kind, w.beta)
    if kind == "rewired_feedback":  # only the self-reward path is scrambled
        return MBWiring(w.kc_pn, w.mbon_kc, _rewire(w.dan_mbon, g), w.mbon_dan, w.dan_sign, kind,
                        w.beta)
    if kind == "no_feedback":  # ablation: cut MBON -> DAN, so no self-reward
        return MBWiring(w.kc_pn, w.mbon_kc, w.dan_mbon * 0, w.mbon_dan, w.dan_sign, kind, w.beta)
    if kind == "shuffled":
        return MBWiring(shuf(w.kc_pn), shuf(w.mbon_kc), shuf(w.dan_mbon), shuf(w.mbon_dan),
                        w.dan_sign, kind, w.beta)
    raise ValueError(kind)


# ------------------------------------------------------------------------------ brain
def _rows(a):
    return a / np.maximum(a.sum(1, keepdims=True), 1e-9)


class SelfRewardBrain:
    def __init__(self, w: MBWiring, n_features: int, sparsity=0.05, beta=None, lr=0.3,
                 gated=True, seed=0):
        self.w = w
        K, P = w.kc_pn.shape
        g = np.random.default_rng(seed)
        self.feat_to_pn = g.integers(0, n_features, P)  # the engineered "retina": tile features
        self.kc_pn = _rows(w.kc_pn)
        self.k_active = max(1, int(sparsity * K))
        self.mask = (w.mbon_kc > 0).astype(float)  # only real synapses can learn
        self.G = np.zeros_like(self.mask)          # learned strength on those synapses
        self.T = _rows(w.mbon_dan)                 # DAN -> MBON teaching
        self.Fb = _rows(w.dan_mbon)                # MBON -> DAN feedback (the self-reward path)
        self.sugar = (w.dan_sign > 0).astype(float)
        self.pain = (w.dan_sign < 0).astype(float)
        self.mbon_val = self.T @ w.dan_sign        # is this MBON taught by reward or punishment
        # Value is reported in units of the innate reward: 1.0 = every output neuron fully
        # predicts sugar. This makes values comparable across wirings (real, rewired, synthetic).
        self.v_unit = max(float(self.mbon_val @ (self.T @ self.sugar)), 1e-9)
        self.beta = w.beta if beta is None else beta
        self.lr, self.gated = lr, gated
        self.usage = np.zeros(K)                   # per-KC usage memory (update gate)
        self.usage_rate = 0.2
        self.prev = None                           # (k, m, innate) of the previous step
        self.v_peak = 0.0                          # highest value it has ever predicted
        # Speed-ups below are bit-exact with the plain maths (checked against the original file):
        # G is kept zero off real synapses (every write is masked), so G * mask == G, and only the
        # ~5% active Kenyon cells' columns are read / written. The dense PN -> KC product is kept
        # (a sparse one rounds differently and can flip near-ties in the winner-take-all), but its
        # winners are cached per input (glances a -> b -> a and value() then step() repeat views).
        self._enc_cache = {}
        self._enc_src = None                       # (kc_pn, k_active) the cache was built for

    def encode(self, x) -> np.ndarray:
        pn = np.asarray(x, float)[self.feat_to_pn]
        src = self._enc_src
        if src is None or src[0] is not self.kc_pn or src[1] != self.k_active:
            self._enc_cache.clear()                # kc_pn swapped (e.g. for a sparse copy) or k changed
            self._enc_src = src = (self.kc_pn, self.k_active)
        key = pn.tobytes()
        top = self._enc_cache.get(key)
        if top is None:
            h = self.kc_pn @ pn
            top = np.argpartition(h, -self.k_active)[-self.k_active:]
            if len(self._enc_cache) >= 2048:
                self._enc_cache.clear()
            self._enc_cache[key] = top
        k = np.zeros(self.kc_pn.shape[0])
        k[top] = 1.0  # APL-style global inhibition: winners only
        return k

    def mbon(self, k) -> np.ndarray:
        top = np.flatnonzero(k)
        n = np.maximum(self.mask[:, top] @ k[top], 1.0)  # active real synapses onto each MBON
        G = self.G
        if G is not getattr(self, "_G_ok", None):  # a new G object was assigned: check it is masked
            if not np.array_equal(G * self.mask, G):
                return (G * self.mask) @ k / n
            self._G_ok = G
        return G @ k / n

    def value(self, x) -> float:
        """Predicted reward for a view. Steer toward the larger one."""
        return float(self.mbon_val @ self.mbon(self.encode(x)) / self.v_unit)

    def _learn(self, future_m) -> None:
        """Teach the PREVIOUS state: its reward plus what the brain predicts comes next."""
        k, m, innate = self.prev
        dan = innate + self.beta * (self.Fb @ future_m)  # dopamine = innate + self-predicted
        delta = self.T @ dan - m
        top = np.flatnonzero(k)  # inactive KCs (k = 0) get a zero update: touch only active columns
        kt = k[top]
        gate = 1.0 / (1.0 + self.usage[top]) if self.gated else 1.0  # used KCs are protected
        sub = self.G[:, top]
        sub += self.lr * np.outer(delta, kt * gate) * self.mask[:, top]
        np.clip(sub, 0, None, out=sub)
        self.G[:, top] = sub
        self.usage[top] += self.usage_rate * kt

    def step(self, x, sugar=0.0, pain=0.0, learn=True) -> dict:
        k = self.encode(x)
        m = self.mbon(k)
        if learn and self.prev is not None:
            self._learn(m)
        innate = sugar * self.sugar + pain * self.pain
        self.prev = (k, m, innate) if learn else None
        self_dan = self.beta * (self.Fb @ m)
        dan = innate + self_dan
        sign, n = self.w.dan_sign, len(dan)
        self.v_peak = max(self.v_peak, float(self.mbon_val @ m / self.v_unit))
        return {"value": float(self.mbon_val @ m / self.v_unit),
                "dopamine": float(dan @ sign / n),
                "dopamine_innate": float(innate @ sign / n),   # reward we gave it
                "dopamine_self": float(self_dan @ sign / n),   # reward it gave itself
                "novelty": float(1.0 / (1.0 + (self.usage * k).sum() / self.k_active))}

    def see(self, views, sugar=0.0, rng=None, patience=3) -> list:
        """One camera frame that may contain several things (e.g. left / centre / right views).

        The brain glances at each thing in turn and back again (a -> b -> a), like eyes jumping
        around a scene, so things seen TOGETHER teach each other with the same rule that
        handles "seen just before". Runs automatically frame after frame: no trial markers
        needed. An empty frame is skipped; after `patience` empty frames the episode ends.
        `sugar` is given on every glance of this frame. Returns the step() outputs."""
        views = [np.asarray(v, float) for v in views if np.sum(v) > 0]
        if not views:
            self._empty = getattr(self, "_empty", 0) + 1
            if self._empty == patience:
                self.end_episode()
            return []
        self._empty = 0
        order = list(range(len(views)))
        if rng is not None:
            rng.shuffle(order)
        path = order + order[-2::-1] if len(order) > 1 else order  # a b c b a
        return [self.step(views[i], sugar=sugar) for i in path]

    def end_episode(self) -> None:
        """Call when a trial ends (or the view is lost): nothing comes next."""
        if self.prev is not None:
            self._learn(np.zeros(self.mask.shape[0]))
        self.prev = None


def word_features(word: str, n: int) -> np.ndarray:
    """A word as an 'odor': a fixed sparse pattern from its hash. No language model."""
    g = np.random.default_rng(zlib.crc32(word.lower().encode()))
    x = np.zeros(n)
    x[g.choice(n, max(2, n // 10), replace=False)] = 1.0
    return x


# ------------------------------------------------------------------- the chain experiment
def chain_experiment(w: MBWiring, n_features=64, depth=4, reps=15, seed=1, gated=True):
    """Cue 0 is paired with sugar. Cue i is only ever followed by cue i-1, never by sugar.
    Returns the value of each cue, then of a never-seen cue (should stay near 0)."""
    g = np.random.default_rng(seed)
    perm, per = g.permutation(n_features), n_features // (depth + 1)
    cues = []  # disjoint feature blocks, so any value on a later cue came from the chain
    for i in range(depth + 1):
        c = np.zeros(n_features)
        c[perm[i * per:(i + 1) * per]] = 1.0
        cues.append(c)
    brain = SelfRewardBrain(w, n_features, gated=gated)
    for _ in range(reps):  # first order: real reward
        brain.step(cues[0], sugar=1.0)
        brain.end_episode()
    for i in range(1, depth):  # higher orders: no real reward, ever
        for _ in range(reps):
            brain.step(cues[i])      # new cue first...
            brain.step(cues[i - 1])  # ...then the cue it predicts
            brain.end_episode()
    return [brain.value(c) for c in cues]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="use FlyWire wiring (needs kit data)")
    a = ap.parse_args()
    wiring = real_wiring() if a.real else synthetic_wiring()
    print(f"wiring: {wiring.source}")
    print("cue:           sugar-paired   2nd order   3rd order   4th order   never seen")
    for name, w in [("wiring", wiring), ("no_feedback", control(wiring, "no_feedback")),
                    ("shuffled", control(wiring, "shuffled")), ("no_gate", wiring)]:
        v = chain_experiment(w, gated=name != "no_gate")
        print(f"{name:<14}" + "".join(f"{x:>12.3f}" for x in v))
