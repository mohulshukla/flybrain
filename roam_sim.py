"""Robot dog driven by the self-rewarding fly brain: it walks, sees and learns continuously.

DEFAULT STORY (--story walk, run_walk):
  1. reward training: ~20 varied photos of an apple, each with sugar (+ unrewarded photos of a cyan block /
     violet plum).
  FOOD (natural variant, the default): afterwards sugar comes only from EATING fruit (apple or orange) that
     the dog walked up to by itself; an eaten fruit disappears (it is back at the next put-down). Bowl, mat,
     cup and box never give sugar: their value can only come from the brain's own dopamine.
     strict variant (--variants strict): no sugar at all after reward training (fruit is still eaten).
  2. kitchen check: an apple on the floor; the dog walks to it on its own.
  3. rooms (ROUTES["journey"]): kitchen (apple in a red bowl), living room (apple next to an orange),
     workshop (orange in the bowl, no apple), patio (empty bowl on a blue mat, no fruit). Each room also has a never-paired distractor (box / cup).
     The dog is put down 3 times per room at a random spot and heading (sometimes facing away) and walks.
  4. the test, new room (patio), learning OFF: bowl with an orange in it vs a cup ("headline"); also
     reported, not shown: orange vs cup, orange-in-bowl vs orange-in-cup, (empty) bowl vs cup, box vs cup,
     mat vs cup, apple vs cup.
  Every run is repeated with control(w, "no_feedback") (self-reward loop cut, same seed).

WHO MOVES THE DOG: every motor command (forward / left / right / stop) in every room and test comes from
brain_loop, i.e. from the brain's values of the parts the camera sees in the left / centre / right thirds
(turn to the best third, forward when the centre is best; when nothing is valued, the walk story's default
search="explore": look around (a scan turn) first, then a brain-weighted random walk -- softmax over its own
L/C/R values incl. sub-threshold ones, forward bias, momentum -- turning away from close things it does not
value; search="turn" = the old search-turn in place; nose-forward/stand/turn-away
after arriving). No waypoints, no scripted approach, no use of object positions in the loop.
FIXED BODY REFLEXES (they move the dog without a brain command, as a real animal's would): the touch /
arrival sequence (a few steps forward, stand, turn away, walk off after eating), the bite, the climb onto
a container's rim (see CLIMB), and, in explore mode, the turn away after a bump and from close unvalued things ("not interested"). The brain decides only
where to walk; the reflexes are the same in every run and both twins. Scripted: only where the dog is put down and which objects are in the room.
Ground truth is used only inside SimBody (walls, collisions, eating fruit) and for scoring/replay.
SUGAR: on an eating tick the sugar is paired ONLY with the view of the part at the mouth (mouth_part:
chosen by image geometry, the innermost part straight ahead); the other parts in view are glanced at
first, without sugar. So non-food never receives sugar: any value it has, the brain gave it.
Runs where the dog never finds the target are counted as failures ("neither").

WALK EVENTS (on_event(dict) of run_walk; for the 3D page). Coordinates: metres, sim frame (room centred
on (0, 0), dog heading in radians CCW from +x); rooms.json frame = sim + ROOM_OFFSET (0, 0.8).
  {"kind": "stage", "stage", "brain"}                       stage starts (brain object: for value readouts)
  {"kind": "train", "stage": "train", "i", "name", "sugar", "img" (H,W,3 float), "parts", "dist", "bearing",
   "apple_value", "dop": [from us, from itself]}             one reward-training photo
  {"kind": "values", "stage", "values": {object: value}}     readout (each object alone at 0.5 m) after a stage
  {"kind": "room", "room", "stage", "offset", "layout": [{"names" (nested, container first), "x", "y"}]}
                                                             room change; layout in rooms.json coordinates
  {"kind": "putdown", "stage", "room", "pose": (x, y, heading), "objects"}   dog placed (scripted)
  {"kind": "tick", "stage", "room", "test" (None or test name), "pose", "cmd", "vals": [L, C, R] values that
   produced cmd (-1 = nothing / inhibited), "parts": [{"bin", "third", "thirds", "size", "cx", "value", "x"}],
   "dop": [from us, from itself] this tick, "ate" (bool), "sugar", "sugar_total", "learned",
   "act": "climb" or None, "eaten": fruit name eaten this tick or None, "from": container climbed or None,
   "objects": [(name, x, y, radius, inside)], "img"}         one control tick (brain_loop)
  {"kind": "eat", "stage", "food", "from" (container or None), "sugar" (0 in strict), "pose"}
                                                             the dog ate a fruit (it disappears)
  {"kind": "climb", "stage" (or test name), "container", "fruit" (None = empty), "pose"}   climb starts
CLIMB: arriving at the rim of a bowl or cup (centre distance < r + DOG_R + 0.08 = r + 0.14 m, facing it
within 1 rad) makes the BODY climb onto the
rim for SimBody.CLIMB_TICKS=6 ticks (pose moves onto the rim, motor commands ignored, tick events carry
act="climb"); on tick 3 any fruit inside is eaten (sugar in natural) and disappears; then the dog steps
back off. An empty container gives nothing. Fruit inside a container can only be eaten by climbing.
The climb is a body reflex (like the bite), not steering: the brain still decides where to walk.
Mats are flat: the dog can walk onto them.
  {"kind": "test_result", "test", "first": "target"|"other"|None, "target", "other", "side"}

OLDER STORY (--story roam, run_roam): one control loop (`brain_loop`) in a bare arena. The loop only talks to an abstract `Body` (frame / send / ate) and takes the feature extractor as a
parameter, so the same loop can run on the real Bittle (see "Running on the real dog" at the end).

Stages. The "rooms" are one 2.5 m arena that people rearrange; the dog is picked up and put back down
(= brain.end_episode()) 3 times per stage, at fixed spots, facing a little right of the objects:
  1-2 food   apple moved to 3 spots; dog put down nose-to-apple; touching it = sugar (the only innate reward)
  3   room A red bowl and the apple side by side (apple LEFT of the bowl, so left search turns see bowl->apple)
  4   room B blue card right of the (empty) bowl; green box alone in a corner (control)
  5   tests  card vs never-seen yellow cup; box vs cup (learning stays ON: it is continuous)
Reward variants: strict  = sugar only in stages 1-2 (afterwards touching the apple gives nothing)
                 natural = touching the apple always gives sugar (room B has no apple: pure self-reward)
Every run is repeated with control(w, "no_feedback") (self-reward loop cut), same seed.

Design choices (numbers in the sweep notes of the hand-off report):
  learning view   centre third (where the dog is heading). Empty centre -> no step.
  learning tick   on view CHANGE (centre histogram moved > change_thr), not every frame: every-frame
                  learning makes thousands of X->X self-transitions with no reward, which extinguish
                  everything (bowl 0.02, card 0.006, 0/10 card tests). --learn-every k is the alternative.
  episodes        end_episode() after lost_ticks=10 empty centre frames (1 search-turn of ~100 deg) and at
                  every pick-up. Shorter (4-6) cuts the bowl->apple links -> chain fails; never ending
                  links everything in the room incl. the control box (box test fails 10/10).
  steering        sim_arena.steer logic per third + floor = max(0.015, 5% of the largest value seen so far),
                  arrival = best third filled OR the view stops growing while walking (vision-only bump),
                  then inhibition of return on that view (40 ticks) and a turn away; after eating also walk off.

    python3 roam_sim.py                      # walk story: natural + strict, normal + no_feedback, 10 seeds,
                                             # writes roam_replay.html (natural, seed 0)
    python3 roam_sim.py --route inbowl       # walk story through other rooms (see ROUTES)
    python3 roam_sim.py --story roam         # the older arena story (options below apply to it)
    python3 roam_sim.py --seeds 3 --no-replay
    python3 roam_sim.py --noisy              # pessimistic realism knobs (see NOISY)
    python3 roam_sim.py --learn-every 3      # learn on every 3rd non-empty frame instead of on change
    python3 roam_sim.py --wander             # random short walks while searching (optional)
    python3 roam_sim.py --learn together     # feed all three thirds to brain.see() (co-seen things teach
                                             # each other): stronger chain, survives --layout loose, but
                                             # the green-box control gains value (box test fails)
    python3 roam_sim.py --layout loose       # random pair arrangement per seed, random search direction
    python3 roam_sim.py --real               # FlyWire wiring via self_reward.real_wiring()
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace

import numpy as np

from self_reward import MBWiring, SelfRewardBrain, control, synthetic_wiring
from sim_arena import COLOURS, N_BINS, OBJ_R, Arena, Obj, features_lcr_centre, object_mask

NAMES = list(COLOURS)
CMDS = ("forward", "left", "right", "stop")


# =============================================================================== body interface
class Body:
    """What the control loop is allowed to know about the robot. Nothing else.

    frame() -> (H, W, 3) float RGB in 0..1 from the forward camera
    send(cmd)   cmd in forward / left / right / stop (same names as live_demo.Robot.send)
    ate() -> bool   innate sugar event ("it ate"): sim = touching the apple; robot = key press
                    or a "the food fills the view" check."""

    def frame(self) -> np.ndarray: raise NotImplementedError
    def send(self, cmd: str) -> None: raise NotImplementedError
    def ate(self) -> bool: raise NotImplementedError


def _hue_hist(px, n_bins=N_BINS):
    """Hue histogram of (N, 3) pixels, bins centred on pure hues (same convention as sim_arena.features)."""
    out = np.zeros(n_bins)
    r, g, b = px.T
    mx, mn = px.max(-1), px.min(-1)
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    np.add.at(out, np.round(h * n_bins).astype(int) % n_bins, 1.0)
    return out / out.sum()


def sim_features(img, min_px=6):
    """Default features_fn: ([L, C, R] hue histograms, [L, C, R] object-pixel fill fractions).

    Same as sim_arena.features_lcr, plus a 3x3 erosion of the object mask so isolated noisy background
    pixels (which pass the saturation test at high camera noise) cannot form a fake object; the real
    camera extractor (live_demo.extract) does the equivalent with an opening + largest blob.
    For the real camera: lambda f: (lambda ex: (ex["feats"], ex["fill"]))(live_demo.extract(f, params))."""
    m = object_mask(img)
    e = m.copy()
    e[1:-1, 1:-1] = (m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                     & m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:])
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    w = img.shape[1]
    feats, fills = [], []
    for i in range(3):
        sl = slice(i * w // 3, (i + 1) * w // 3)
        mm = e[:, sl]
        fills.append(float(m[:, sl].mean()) if mm.sum() >= min_px else 0.0)
        feats.append(_hue_hist(img[:, sl][mm]) if mm.sum() >= min_px else np.zeros(N_BINS))
    return feats, fills


# =============================================================================== the loop
@dataclass
class LoopParams:
    learn_mode: str = "sequence"  # "sequence": brain.step(centre third); "together": brain.see([L, C, R])
    learn_on: str = "change"    # "change": learn only when the view changes; "every": every k-th frame
    see_scope: str = "frame"    # parts vision: "frame" = all parts in view go to see(); "attended" = only the
                                # group of touching/overlapping parts the dog attends to (best value, else centre)
    group_gap: int = 6          # "attended": parts whose image columns are within this many px form one group
    switch_ends: bool = False   # "attended": end the episode when attention moves to a different group
    sig_share: float = 0.25     # together/change: hue bins with this share in some third = "a thing in view"
    learn_every: int = 1        # k for learn_on="every" (eating always learns)
    change_thr: float = 0.3     # "change": L1 distance between centre histograms that counts as a new view
    lost_ticks: int = 10        # centre empty this many frames in a row -> end_episode()
    floor: float = 0.015        # values below this count as "nothing valuable"
    rel_floor: float = 0.05     # ... and below this fraction of the largest value it has ever seen
    margin: float = 1.15        # go forward if centre value * margin >= best side
    stop_frac: float = 0.8      # best third filled by its dominant colour -> "arrived"
    touch_ticks: int = 3        # after arriving keep nosing forward this many ticks (touch it)
    hold_ticks: int = 2         # then stand still
    ior_ticks: int = 40         # inhibition of return: a view just arrived at is ignored this long
    ior_thr: float = 0.5        # ... "same view" = L1 histogram distance below this
    turn_away: tuple = (6, 12)  # after arriving: turn away this many ticks (interrupted by anything valued)
    eat_fwd: tuple = (6, 12)    # after eating: also walk away this many ticks (not interruptible)
    search_dir: str = "left"    # search turns go this way; "random" = picked anew at each put-down
    leave_dir: str = "search"   # turn-away direction: "search" (same as search_dir) / "left" / "right" / "random"
    stall_ticks: int = 8        # walking forward this long with the view not growing -> treat as a bump
    stall_rel: float = 0.04     # "not growing": every third's fill changed by less than this (relative)
    wander: bool = False        # optional: random short walks instead of pure search turns
    wander_p: float = 0.15      # per search tick, chance to start a short random walk
    # what to do when nothing is valued (no part above the floor):
    #   "turn"    search-turn in place (search_dir)
    #   "explore" correlated random walk weighted by the brain: every explore_hold ticks pick left /
    #             forward / right from softmax(explore_gain * [L, C, R] value / floor + forward bias +
    #             momentum on the last choice); sub-threshold values bias it. A bump (body.bumped, if the
    #             body has it) turns it away by 60-120 deg. No positions are used.
    search: str = "turn"
    explore_gain: float = 3.0   # logit per floor-unit of value (a third at the floor gets +3)
    explore_fwd: float = 1.0    # forward bias (logit)
    explore_mom: float = 1.5    # momentum: logit bonus for repeating the last explore choice
    explore_hold: int = 3       # ticks each explore choice is kept
    scan_ticks: int = 0         # explore: look around first (search-turn this many ticks, stopped by anything
                                # valued) at the start and after rescan_after ticks with nothing valued
    rescan_after: int = 80
    avoid_fill: float = 0.0     # explore: centre third filled above this by something NOT valued -> turn away
                                # ("not interested"; 0 = off)


@dataclass
class LoopStats:
    ticks: int = 0
    steps: int = 0              # brain.step calls (learning events)
    sugar: int = 0              # sugar deliveries
    touches: int = 0            # ate() events (with or without sugar)
    arrivals: int = 0
    episodes: int = 0
    dop_innate: float = 0.0     # sum of positive "from us" dopamine
    dop_self: float = 0.0       # sum of positive "from itself" dopamine
    vmax: float = 0.0           # largest value the brain has predicted for any view so far (loop memory)


def mouth_part(parts, width):
    """The part being eaten, chosen by image geometry only (not by name): among the parts whose column
    span covers the image centre (straight ahead of the mouth), the smallest one (the innermost of nested
    things, e.g. the fruit inside the bowl); if none covers the centre, the part whose centre is nearest."""
    c = (width - 1) / 2
    cover = [pp for pp in parts if pp["x0"] <= c <= pp["x1"]]
    if cover:
        return min(cover, key=lambda pp: pp["size"])
    return min(parts, key=lambda pp: abs(pp["cx"] - 0.5))  # cx is a fraction of the width


def brain_loop(body: Body, brain, features_fn, n_ticks: int, on_event=None, learn=True, sugar=1.0,
               params: LoopParams = None, rng=None, stats: LoopStats = None, stop_when=None):
    """Run the dog for n_ticks: frame -> features -> brain.step (learning) -> command -> body.send.

    Learning: the CENTRE third (what the dog is heading at) is fed to brain.step (every k-th
    non-empty frame, or only when it changes); empty frames are skipped, and after `lost_ticks` empty
    frames in a row the episode ends (nothing follows). ate() delivers `sugar` with the current view.
    Steering: value of each third (brain.value, no learning), turn to the best, forward if the centre
    is (nearly) best, search-turn when nothing is valued. Arrival (best third filled, or walking with a
    view that stopped growing = pushing against it): nose forward, stand, then ignore that view for a
    while (inhibition of return) and turn away; after eating also walk away.
    Must not touch any simulator object: only body.frame / body.send / body.ate."""
    p = params or LoopParams()
    rng = rng or np.random.default_rng(0)
    st = stats if stats is not None else LoopStats()
    emit = on_event or (lambda e: None)
    bout, hard = [], False       # queued commands; hard = not interruptible by valued views
    empty, seen_n, last_x, last_grp = 0, 0, None, None
    fwd_fills = []               # fills while walking toward something (vision-only stall check)
    ior = []                     # [(histogram, expiry tick)] views recently arrived at

    search = p.search_dir if p.search_dir != "random" else ("left" if rng.random() < 0.5 else "right")
    ex_cmd, ex_hold, bumped, src = "forward", 0, False, None
    unvalued = 0
    if p.search == "explore" and p.scan_ticks > 0:  # look around before walking anywhere
        bout, hard = [search] * p.scan_ticks, False
    EX_CMDS = ("left", "forward", "right")

    def turn_cmd():
        if p.leave_dir == "search":
            return search
        return p.leave_dir if p.leave_dir != "random" else ("left" if rng.random() < 0.5 else "right")

    def arrive(t, xs, eaten):
        st.arrivals += 1
        ior.extend((np.array(x, float), t + p.ior_ticks) for x in xs)
        tc = turn_cmd()
        seq = ["stop"] * p.hold_ticks + [tc] * int(rng.integers(*p.turn_away, endpoint=True))
        if eaten:
            seq += ["forward"] * int(rng.integers(*p.eat_fwd, endpoint=True))
        return seq

    for t in range(n_ticks):
        img = body.frame()
        out = features_fn(img)
        feats, fills = out[0], out[1]
        parts = out[2] if len(out) > 2 else None   # part-based vision: [{"x", "thirds", ...}]
        ate = bool(body.ate())
        su = sugar if ate else 0.0
        st.ticks += 1
        st.touches += int(ate)
        st.sugar += int(su > 0)

        # ---- learning: continuous
        r, x = None, feats[1]
        if x.sum() == 0 and ate:  # ate with nothing in the centre: use the fullest third
            x = feats[int(np.argmax(fills))]
        dop = [0.0, 0.0]
        if learn and (p.learn_mode == "together" or parts is not None):
            # all views (the three thirds, or the parts vision found) go to brain.see(): things in
            # view TOGETHER teach each other (glances a -> b -> a); see() skips empty frames and ends
            # the episode itself after `lost_ticks` empty frames in a row.
            mouth = mouth_part(parts, img.shape[1]) if (su > 0 and parts) else None
            if parts is not None and p.see_scope == "attended" and parts:
                grp = attended_group(parts, brain, p.group_gap)
                views = [pp["x"] for pp in grp]
                gsig = frozenset(pp["bin"] for pp in grp)
                if p.switch_ends and last_grp is not None and gsig != last_grp and brain.prev is not None:
                    brain.end_episode()
                    st.episodes += 1
                last_grp = gsig
            else:
                views = [pp["x"] for pp in parts] if parts is not None else feats
            nonempty = [f for f in views if f.sum() > 0]
            if nonempty:
                seen_n += 1
                sig = frozenset(int(i) for f in nonempty for i in np.flatnonzero(f >= p.sig_share))
                due = (sig != last_x) if p.learn_on == "change" else (seen_n - 1) % p.learn_every == 0
                if su > 0 or due:
                    last_x = sig
                    if mouth is not None:
                        # eating: sugar goes ONLY with the eaten thing's own view (the part at the mouth);
                        # the rest of the attended group is glanced at first, without sugar
                        rest = [f for f in nonempty if f is not mouth["x"]]
                        outs = brain.see(rest, sugar=0.0, rng=rng, patience=p.lost_ticks) if rest else []
                        outs = outs + [brain.step(mouth["x"], sugar=su)]
                    else:
                        outs = brain.see(nonempty, sugar=su, rng=rng, patience=p.lost_ticks)
                    if outs:
                        r = outs[-1]
                        st.steps += len(outs)
                        dop = [sum(max(o["dopamine_innate"], 0.0) for o in outs),
                               sum(max(o["dopamine_self"], 0.0) for o in outs)]
            else:
                before = brain.prev is not None
                brain.see([], patience=p.lost_ticks)
                if before and brain.prev is None:
                    st.episodes += 1
                    last_x = None
        elif learn:
            if x.sum() > 0:
                empty = 0
                seen_n += 1
                if p.learn_on == "change":
                    due = last_x is None or np.abs(x - last_x).sum() > p.change_thr
                else:
                    due = (seen_n - 1) % p.learn_every == 0
                if su > 0 or due:
                    last_x = x
                    r = brain.step(x, sugar=su)
                    st.steps += 1
                    dop = [max(r["dopamine_innate"], 0.0), max(r["dopamine_self"], 0.0)]
            else:
                empty += 1
                if empty == p.lost_ticks:
                    brain.end_episode()
                    last_x = None
                    st.episodes += 1

        st.dop_innate += dop[0]
        st.dop_self += dop[1]

        # ---- steering
        ior = [(h, e) for h, e in ior if e > t]
        inhibited = lambda f: any(np.abs(f - h).sum() < p.ior_thr for h, _ in ior)
        if parts is not None:  # value of each third = its best (not inhibited) part
            for pp in parts:
                pp["value"] = -1.0 if inhibited(pp["x"]) else float(brain.value(pp["x"]))
            vals = [max([pp["value"] for pp in parts if pp["thirds"][i]], default=-1.0) for i in range(3)]
        else:
            seen = [f.sum() > 0 and not inhibited(f) for f in feats]
            vals = [float(brain.value(f)) if s else -1.0 for f, s in zip(feats, seen)]
        best = int(np.argmax(vals))
        st.vmax = max(st.vmax, vals[best], getattr(brain, "v_peak", 0.0) if learn else 0.0)
        valued = vals[best] >= max(p.floor, p.rel_floor * st.vmax)

        def here(i):  # what to inhibit after arriving: everything in third i
            if parts is None:
                return [feats[i]] if feats[i].sum() > 0 else []
            return [pp["x"] for pp in parts if pp["thirds"][i]]

        probs = None
        if ate:
            bout, hard = arrive(t, here(1) or [x], True), True
        elif bout and not hard and valued:
            bout = []  # a turn-away or random walk is interrupted by anything valued
        if bout:
            cmd, src = bout.pop(0), "bout"
            if not bout:
                hard = False
        elif valued:
            src, unvalued = "steer", 0
            share = 1.0 if parts is not None else feats[best].max()  # parts: nested things count as one
            if fills[best] * share > p.stop_frac:
                bout, hard = ["forward"] * p.touch_ticks + arrive(t, here(best), False), True
                cmd = bout.pop(0)
            elif vals[1] * p.margin >= vals[best]:
                cmd = "forward"
                fwd_fills.append(np.asarray(fills, float))
                if len(fwd_fills) > p.stall_ticks:
                    a0, a1 = fwd_fills[-p.stall_ticks - 1], fwd_fills[-1]
                    if np.all(np.abs(a1 - a0) <= p.stall_rel * np.maximum(a0, 0.02)):
                        bout, hard = arrive(t, here(best), False), True  # pushing against something
                        cmd = bout.pop(0)
            else:
                cmd = "left" if best == 0 else "right"
        elif p.search == "explore":
            unvalued += 1
            if p.scan_ticks > 0 and unvalued >= p.rescan_after:
                unvalued = 0
                bout, hard = [search] * p.scan_ticks, False
                cmd, src = bout.pop(0), "scan"
            elif p.avoid_fill > 0 and fills[1] > p.avoid_fill and src in ("explore", "avoid"):
                tc = "left" if rng.random() < 0.5 else "right"  # close to something it does not want
                bout, hard = [tc] * int(rng.integers(6, 13)), False
                cmd, src, ex_hold = bout.pop(0), "avoid", 0
            elif bumped and src in ("explore", "bump"):  # walked into something: turn away 60-120 deg
                tc = "left" if rng.random() < 0.5 else "right"
                bout, hard = [tc] * int(rng.integers(6, 13)), True
                cmd, src, ex_hold = bout.pop(0), "bump", 0
            elif ex_hold > 0:
                cmd, src = ex_cmd, "explore"
                ex_hold -= 1
            else:
                thr = max(p.floor, p.rel_floor * st.vmax)
                lg = p.explore_gain * np.maximum(np.asarray(vals, float), 0.0) / thr
                lg[1] += p.explore_fwd
                lg[EX_CMDS.index(ex_cmd)] += p.explore_mom
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                probs = [round(float(q), 3) for q in pr]
                ex_cmd = EX_CMDS[int(rng.choice(3, p=pr))]
                ex_hold = p.explore_hold - 1
                cmd, src = ex_cmd, "explore"
        else:
            cmd, src = search, "search"
            if p.wander and rng.random() < p.wander_p:
                bout, hard = ["forward"] * int(rng.integers(4, 15)), False
                cmd = bout.pop(0)
        if cmd != "forward":
            fwd_fills = []
        body.send(cmd)
        bumped = bool(getattr(body, "bumped", False))  # optional body sensor (SimBody: a blocked step)
        emit({"kind": "tick", "img": img, "cmd": cmd, "vals": vals, "ate": ate, "sugar": su,
              "step": r, "learned": r is not None, "dop": dop, "parts": parts, "src": src, "probs": probs})
        if stop_when is not None and stop_when():
            break
    return st


# =============================================================================== sim body
@dataclass
class Realism:
    """Simulator timing / realism knobs. NOISY is the pessimistic setting."""
    cam_noise: float = 0.03       # per-pixel gaussian noise
    jitter: float = 0.05          # global brightness jitter (+-)
    motion_noise: float = 0.1     # relative std of step / turn size (and heading drift)
    p_drop: float = 0.0           # chance a command is dropped (robot does nothing this tick)
    p_repeat: float = 0.0         # chance a command is executed twice (gait overshoot)
    latency: int = 0              # frames of camera delay


DEFAULT = Realism()
NOISY = Realism(cam_noise=0.08, jitter=0.15, motion_noise=0.3, p_drop=0.15, p_repeat=0.15, latency=1)


class SimBody(Body):
    """The arena seen through the Body interface. Ground truth stays in here (ate, walls, contact)."""
    DOG_R = 0.06       # dog body radius: it cannot get closer than OBJ_R + DOG_R to an object centre
    EAT_DIST = 0.24    # touching the apple (centre distance)
    REARM_DIST = 0.30  # a new bite needs the dog to have backed off this far
    CONTAINERS = ("bowl", "cup")  # things fruit can sit IN: the dog climbs onto the rim to get at it
    FLAT = ("mat",)               # things the dog can walk onto
    CLIMB_TICKS = 6               # ticks spent on the rim (the bite happens on tick CLIMB_BITE)
    CLIMB_BITE = 3

    def __init__(self, seed=0, realism: Realism = DEFAULT, half=1.25, foods=("apple",), consume=False,
                 climb=False):
        self.arena = Arena(seed=seed, noise=realism.cam_noise, jitter=realism.jitter,
                           motion_noise=realism.motion_noise)
        self.rz = realism
        self.rng = np.random.default_rng(seed + 7919)
        self.half = half
        self.buf, self.armed = [], True
        self.foods, self.consume = tuple(foods), consume  # consume: an eaten fruit disappears
        self.last_eaten, self.on_eat = None, None         # on_eat(name) is called just before ate() -> True
        # climb (walk story): arriving at the rim of a container (bowl / cup) makes the body climb onto it
        # for CLIMB_TICKS ticks (a reflex of the body, like the bite; motor commands are ignored meanwhile)
        # and eat any fruit inside. An empty container gives nothing. Fruit inside a container can only
        # be eaten this way. act / act_info describe the current tick for the replay / 3D page.
        self.climb, self.climbing, self.climb_armed = climb, None, True
        self.act, self.act_info, self.on_climb = None, None, None  # on_climb(container, fruit or None)
        self.bumped = False  # the last send() was blocked (wall / object): a bump sensor

    # ---- the experimenter (not the loop): rearrange the arena and put the dog down
    def setup(self, objects, pose, pose_noise=(0.05, 0.15)):
        a = self.arena
        a.objects = []
        for o in objects:  # (name, x, y) or (name, x, y, radius, rgb); list containers BEFORE contents
            if len(o) == 3:
                a.add(*o)
            else:
                a.objects.append(Obj(o[0], tuple(o[4]), o[1], o[2], o[3]))
        x, y, h = pose
        a.pose(x + self.rng.normal(0, pose_noise[0]), y + self.rng.normal(0, pose_noise[0]),
               h + self.rng.normal(0, pose_noise[1]))
        self.buf, self.armed = [], True
        self.climbing, self.climb_armed, self.act, self.act_info = None, True, None, None

    # ---- Body
    def frame(self):
        self.buf.append(self.arena.render())
        self.buf = self.buf[-(self.rz.latency + 1):]
        return self.buf[0]

    def send(self, cmd):
        if cmd not in CMDS:
            raise ValueError(cmd)
        self.bumped = False
        if self.climbing is not None:  # on the rim: the body is busy
            return
        u = self.rng.random()
        n = 0 if u < self.rz.p_drop else (2 if u > 1 - self.rz.p_repeat else 1)
        for _ in range(n):
            self._move(cmd)

    def _inside(self, o):
        a = self.arena
        cont = [c for c in a.objects if c is not o and c.r > o.r and np.hypot(c.x - o.x, c.y - o.y) < c.r - o.r + 1e-6]
        return min(cont, key=lambda c: c.r) if cont else None

    def _climb_tick(self):
        """Advance / start a climb. Returns the fruit eaten this tick (or None)."""
        a = self.arena
        self.act, self.act_info = None, None
        c = self.climbing
        if c is None:
            if not self.climb_armed:  # a new climb needs the dog to have backed off the rim
                if all(np.hypot(o.x - a.x, o.y - a.y) > o.r + self.DOG_R + 0.15
                       for o in a.objects if o.name in self.CONTAINERS):
                    self.climb_armed = True
                return None
            for o in a.objects:
                if o.name not in self.CONTAINERS:
                    continue
                d = np.hypot(o.x - a.x, o.y - a.y)
                bearing = (np.arctan2(o.y - a.y, o.x - a.x) - a.heading + np.pi) % (2 * np.pi) - np.pi
                if d < o.r + self.DOG_R + 0.08 and abs(bearing) < 1.0:
                    inside = [f for f in a.objects if f.name in self.foods and self._inside(f) is o]
                    u = np.array([a.x - o.x, a.y - o.y]) / max(d, 1e-9)
                    c = self.climbing = {"c": o, "t": 0, "food": inside[0] if inside else None,
                                         "back": (o.x + u[0] * (o.r + self.DOG_R + 0.02),
                                                  o.y + u[1] * (o.r + self.DOG_R + 0.02))}
                    a.x, a.y = o.x + u[0] * o.r, o.y + u[1] * o.r  # front paws on the rim
                    a.heading = float(np.arctan2(o.y - a.y, o.x - a.x))
                    self.climb_armed = False
                    if self.on_climb:
                        self.on_climb(o.name, c["food"].name if c["food"] is not None else None)
                    break
            if c is None:
                return None
        c["t"] += 1
        eaten = None
        if c["t"] == self.CLIMB_BITE and c["food"] is not None and c["food"] in a.objects:
            eaten = c["food"]
        self.act = "climb"
        self.act_info = {"from": c["c"].name, "ate": eaten.name if eaten is not None else None,
                         "had_food": c["food"] is not None, "t": c["t"]}
        if c["t"] >= self.CLIMB_TICKS:  # climb back down
            a.x, a.y = c["back"]
            self.climbing = None
        return eaten

    def ate(self):
        """Touching a fruit = at the rim of whatever it sits in (bowl) or of the fruit itself.
        With climb=True, fruit inside a container is eaten only by climbing onto the container."""
        a = self.arena
        if self.climb and self.consume:
            food = self._climb_tick()
            if food is not None:
                self.last_eaten = food.name
                if self.on_eat:
                    self.on_eat(food.name)
                a.objects.remove(food)
                return True
            if self.climbing is not None or self.act == "climb":
                return False
        best = None
        for food in (o for o in a.objects if o.name in self.foods):
            if self.climb and self._inside(food) is not None and self._inside(food).name in self.CONTAINERS:
                continue
            d = float(np.hypot(food.x - a.x, food.y - a.y))
            outer = max(o.r for o in a.objects if np.hypot(o.x - food.x, o.y - food.y) < 0.01)
            eat = max(self.EAT_DIST, outer + self.DOG_R + 0.05)
            if d < eat and (best is None or d < best[1]):
                best = (food, d, eat)
        if self.consume:  # the fruit is eaten and disappears (it is back at the next put-down)
            if best is None:
                return False
            self.last_eaten = best[0].name
            if self.on_eat:
                self.on_eat(best[0].name)
            a.objects.remove(best[0])
            return True
        if best is not None and self.armed:  # roam story: the apple stays; a new bite needs backing off
            self.armed = False
            self.last_eaten = best[0].name
            return True
        if best is None and all(np.hypot(o.x - a.x, o.y - a.y) > self.REARM_DIST
                                for o in a.objects if o.name in self.foods):
            self.armed = True
        return False

    # ---- physics / ground truth
    def _move(self, cmd):
        a = self.arena
        x0, y0 = a.x, a.y
        a.move(cmd)
        lim = self.half - self.DOG_R
        blocked = abs(a.x) > lim or abs(a.y) > lim or any(
            np.hypot(o.x - a.x, o.y - a.y) < o.r + self.DOG_R for o in a.objects
            if not (self.climb and o.name in self.FLAT))
        if blocked:
            a.x, a.y = x0, y0
            self.bumped = True

    def dist(self, name):
        o = next((o for o in self.arena.objects if o.name == name), None)
        return None if o is None else float(np.hypot(o.x - self.arena.x, o.y - self.arena.y))

    def truth(self):
        a = self.arena
        return (a.x, a.y, a.heading), [(o.name, o.x, o.y) for o in a.objects]

    def truth_full(self):
        """[(name, x, y, radius, inside)]: `inside` = name of the larger object it sits in, or None."""
        ob = self.arena.objects
        out = []
        for o in ob:
            cont = [c for c in ob if c is not o and c.r > o.r and np.hypot(c.x - o.x, c.y - o.y) < c.r - o.r + 1e-6]
            out.append((o.name, o.x, o.y, o.r, min(cont, key=lambda c: c.r).name if cont else None))
        return out


# =============================================================================== stages
# One 2.5 m x 2.5 m arena, rearranged between stages. y is "away from where the dog is put down".
def _aim(pos, target, offset):
    """Heading that points `offset` rad to the RIGHT of `target` (so a left search turn sweeps onto it)."""
    return (pos[0], pos[1], float(np.arctan2(target[1] - pos[1], target[0] - pos[0]) - offset))


def make_stages(n_feed=3, feed_ticks=200, n_A=3, A_ticks=400, n_B=3, B_ticks=400, sep=0.22, wall_y=0.95,
                box=(-0.85, -0.6), aim_offset=0.6, layout="tuned", seed=0, box_min=0.9):
    """The arena rearrangements, in order. Each entry is one put-down: (key, objects, dog pose, ticks).

    food: the apple is moved to a new spot each time and the dog is put down nose-to-apple (0.18 m).
    A:    bowl and apple side by side (0.44 m apart) near the far wall; the apple is LEFT of the bowl,
          so the dog's left search turn sweeps bowl -> apple. The dog is put down at one of three spots,
          facing a little to the right of the bowl.
    B:    the same spot now holds card (right) and bowl (left): left sweeps go card -> bowl.
          The green box stands alone in a corner (control)."""
    if layout == "loose":
        return _loose_stages(n_feed, feed_ticks, n_A, A_ticks, n_B, B_ticks, seed, box_min)
    P = np.pi / 2
    spots = ((0.0, -0.4), (0.55, -0.1), (-0.5, -0.2))
    apple_spots = ((0.0, 0.6, P), (0.6, -0.3, P + 0.6), (-0.3, 0.3, -0.4))
    st = []
    for i in range(n_feed):
        ax, ay, h = apple_spots[i % 3]
        st.append(("food", [("apple", ax, ay)], (ax - 0.18 * np.cos(h), ay - 0.18 * np.sin(h), h), feed_ticks))
    for i in range(n_A):
        st.append(("A", [("bowl", sep, wall_y), ("apple", -sep, wall_y)],
                   _aim(spots[i % 3], (sep, wall_y), aim_offset), A_ticks))
    for i in range(n_B):
        st.append(("B", [("card", sep, wall_y), ("bowl", -sep, wall_y), ("box", *box)],
                   _aim(spots[i % 3], (sep, wall_y), aim_offset), B_ticks))
    return st


def _loose_stages(n_feed, feed_ticks, n_A, A_ticks, n_B, B_ticks, seed, box_min=0.9):
    """Relaxed scaffolding: nothing tuned to the search-turn direction. Per seed, the pair (apple+bowl,
    later card+bowl, same spot) stands anywhere in the arena, 0.30-0.45 m apart in a random
    orientation (so either may be on the left); the box stands >= 0.9 m away. Each put-down is at a
    random spot >= 0.8 m from the pair, facing the pair +- 45 deg. Food: random apple spot, nose-to-apple."""
    g = np.random.default_rng(1000 + seed)
    lim = 1.25 - 0.3
    u = lambda: g.uniform(-lim, lim)
    c = np.array([g.uniform(-0.6, 0.6), g.uniform(-0.6, 0.6)])
    ang, d = g.uniform(0, 2 * np.pi), g.uniform(0.15, 0.225)
    off = d * np.array([np.cos(ang), np.sin(ang)])
    p1, p2 = c + off, c - off
    while True:
        box = np.array([u(), u()])
        if np.linalg.norm(box - c) > box_min:
            break

    def put(objs, ticks):
        while True:
            pos = np.array([u(), u()])
            if np.linalg.norm(pos - c) > 0.8 and all(np.hypot(o[1] - pos[0], o[2] - pos[1]) > 0.35 for o in objs):
                break
        h = float(np.arctan2(*(c - pos)[::-1]) + g.uniform(-0.8, 0.8))
        return (objs, (pos[0], pos[1], h), ticks)

    st = []
    for _ in range(n_feed):
        ax, ay, h = u(), u(), g.uniform(0, 2 * np.pi)
        st.append(("food", [("apple", ax, ay)], (ax - 0.18 * np.cos(h), ay - 0.18 * np.sin(h), h), feed_ticks))
    for _ in range(n_A):
        st.append(("A",) + put([("bowl", *p1), ("apple", *p2)], A_ticks))
    for _ in range(n_B):
        st.append(("B",) + put([("card", *p2), ("bowl", *p1), ("box", *box)], B_ticks))
    return st


TITLES = {"food": "Stages 1-2: finding food", "A": "Stage 3: room A (bowl + apple)",
          "B": "Stage 4: room B (card + bowl, box alone)", "card_test": "Stage 5: test, card vs cup",
          "box_test": "Stage 5: test, box vs cup"}
BRAIN_KW = dict(usage_rate=0.5)  # SelfRewardBrain overrides (tuned); beta, lr, sparsity stay default
TEST_TICKS = 150
REACH = 0.32  # scoring only: dog centre within this of an object centre = "went to it"


def value_readout(brain, ro_arena):
    """Value of each object alone at 0.5 m, centre third (same as sim_arena.features_lcr_centre)."""
    return {n: float(brain.value(features_lcr_centre(ro_arena, n))) for n in NAMES}


def run_roam(wiring: MBWiring, seed=0, variant="strict", on_event=None, realism: Realism = DEFAULT,
             params: LoopParams = None, brain_kw=None, stages=None, ticks_scale=1.0, layout="tuned", stage_kw=None):
    """Run the whole continuous protocol once. Returns a results dict (values per stage, sugar,
    tests, dopamine split, ticks). on_event(dict) gets every tick (with ground truth for replays)."""
    assert variant in ("strict", "natural")
    p = params or LoopParams()
    kw = dict(BRAIN_KW if brain_kw is None else brain_kw)
    usage_rate = kw.pop("usage_rate", None)
    brain = SelfRewardBrain(wiring, N_BINS, seed=seed, **kw)
    if usage_rate is not None:
        brain.usage_rate = usage_rate
    body = SimBody(seed=seed, realism=realism)
    ro = Arena(seed=10_000 + seed)                 # separate camera for value readouts
    rng = np.random.default_rng(seed + 31)          # the loop's own randomness (leave direction)
    stats = LoopStats()
    emit = on_event or (lambda e: None)
    out = {"variant": variant, "seed": seed, "values": {"start": value_readout(brain, ro)}, "sugar": {}}
    stage_id = {"cur": None}

    def ev(e):
        if on_event:
            pose, objs = body.truth()
            e.update(stage=stage_id["cur"], pose=pose, objects=objs, sugar_total=stats.sugar)
            emit(e)

    def pick_up(name, objects, pose):
        brain.end_episode()  # the dog is lifted: nothing follows
        stage_id["cur"] = name
        body.setup(objects, pose)
        emit({"kind": "stage", "stage": name, "brain": brain})

    for name, objs, pose, ticks in (stages or make_stages(layout=layout, seed=seed, **(stage_kw or {}))):
        pick_up(name, objs, pose)
        s0 = stats.sugar
        give = 1.0 if (variant == "natural" or name == "food") else 0.0
        brain_loop(body, brain, sim_features, int(ticks * ticks_scale), on_event=ev, sugar=give,
                   params=p, rng=rng, stats=stats)
        out["values"][name] = value_readout(brain, ro)
        out["sugar"][name] = out["sugar"].get(name, 0) + stats.sugar - s0
        if name == "food":
            d0 = (stats.dop_innate, stats.dop_self)
        emit({"kind": "values", "stage": name, "values": out["values"][name]})

    side = 1 if seed % 2 == 0 else -1
    tests = {}
    for tname, target, other, tside in (("card_test", "card", "cup", side), ("box_test", "box", "cup", -side)):
        pick_up(tname, [(target, 0.4 * tside, 1.0), (other, -0.4 * tside, 1.0)], (0.0, 0.0, np.pi / 2))
        first = {"hit": None, "t": 0}

        def check():
            first["t"] += 1
            for n in (target, other):
                if body.dist(n) < REACH and first["hit"] is None:
                    first["hit"] = n
            return first["hit"] is not None

        brain_loop(body, brain, sim_features, TEST_TICKS, on_event=ev, sugar=0.0, params=p, rng=rng,
                   stats=stats, stop_when=check)
        tests[tname] = {"first": first["hit"], "ticks": first["t"],
                        "reached": first["hit"] == target, "wrong": first["hit"] == other}
        out["values"][tname] = value_readout(brain, ro)
    out["tests"] = tests
    out["ticks"] = stats.ticks
    out["steps"] = stats.steps
    out["touches"] = stats.touches
    out["sugar_total"] = stats.sugar
    di, ds = stats.dop_innate - d0[0], stats.dop_self - d0[1]
    out["dop_after_food"] = {"innate": di, "self": ds, "self_frac": ds / max(di + ds, 1e-12)}
    return out


# =============================================================================== summary table
COLS = ["food", "A", "B", "card_test"]


def summarise(label, runs, show_head=False):
    n = len(runs)
    if show_head:
        print(f"{'':<22}{'stage':<7}" + "".join(f"{x:>7}" for x in NAMES))
    for c in COLS:
        v = {k: np.mean([r["values"][c][k] for r in runs]) for k in NAMES}
        print(f"{label if c == 'food' else '':<22}{c[:6]:<7}" + "".join(f"{v[k]:>7.3f}" for k in NAMES))
    sug = np.mean([r["sugar_total"] for r in runs])
    sA = np.mean([r["sugar"]["A"] for r in runs])
    card = sum(r["tests"]["card_test"]["reached"] for r in runs)
    wrong = sum(r["tests"]["card_test"]["wrong"] for r in runs)
    box = sum(r["tests"]["box_test"]["first"] is not None for r in runs)
    fr = np.mean([r["dop_after_food"]["self_frac"] for r in runs])
    ticks = np.mean([r["ticks"] for r in runs])
    print(f"{'':<22}sugar/run {sug:.1f} (room A {sA:.1f}) | card reached {card}/{n}, cup instead "
          f"{wrong}/{n} | box test: approached box or cup {box}/{n} | after stage 2 dopamine "
          f"{100 * fr:.0f}% from itself, {100 * (1 - fr):.0f}% from us | ticks {ticks:.0f}")


# =============================================================================== replay
REPLAY_EVERY = 2        # keep every 2nd tick
MAX_FRAMES = 2600       # per panel, hard cap


def rle_labels(img, palette=None):
    """Camera frame -> run-length string of colour labels (0 = background, 1.. = palette colours, <= 9).
    Pixel noise is dropped (the replay shows what the features see), size ~ a few hundred bytes."""
    m = object_mask(img)
    cols = np.array(palette if palette is not None else [COLOURS[n] for n in NAMES])
    lab = np.zeros(img.shape[:2], np.int8)
    if m.any():
        d = ((img[m][:, None, :] - cols[None]) ** 2).sum(-1)
        lab[m] = np.argmin(d, 1) + 1
    f = lab.ravel()
    idx = np.flatnonzero(np.diff(f)) + 1
    starts = np.r_[0, idx]
    lens = np.diff(np.r_[starts, len(f)])
    return "".join(f"{f[s]}{np.base_repr(L, 36)}." for s, L in zip(starts, lens))


def record(wiring, seed, variant, realism, params, brain_kw, layout="tuned"):
    """Run once and keep a subsampled, JSON-friendly frame list (ground truth used for drawing only)."""
    frames, ro = [], Arena(seed=99)
    cur = {"brain": None, "pl": -1, "i": 0, "di": 0.0, "ds": 0.0, "ate": 0, "v": None, "vt": -999}

    def on_event(e):
        if e["kind"] == "stage":
            cur["brain"] = e["brain"]
            cur["pl"] += 1
            return
        if e["kind"] != "tick":
            return
        r = e["step"]
        if r:
            cur["di"] = max(cur["di"], r["dopamine_innate"])
            cur["ds"] = max(cur["ds"], r["dopamine_self"])
        cur["ate"] |= int(e["ate"])
        cur["i"] += 1
        if cur["i"] % REPLAY_EVERY:
            return
        if cur["i"] - cur["vt"] >= 6:  # value bars: refreshed every 6 ticks (readout is not free)
            cur["v"] = [round(float(cur["brain"].value(features_lcr_centre(ro, n))), 4) for n in NAMES]
            cur["vt"] = cur["i"]
        x, y, h = e["pose"]
        frames.append({"st": e["stage"], "pl": cur["pl"], "p": [round(x, 3), round(y, 3), round(h, 3)],
                       "ob": [[NAMES.index(n), round(ox, 3), round(oy, 3)] for n, ox, oy in e["objects"]],
                       "c": e["cmd"][0], "im": rle_labels(e["img"]),
                       "d": [round(cur["di"], 4), round(cur["ds"], 4)], "v": cur["v"],
                       "su": e["sugar_total"], "a": cur["ate"]})
        cur.update(di=0.0, ds=0.0, ate=0)

    res = run_roam(wiring, seed, variant, on_event=on_event, realism=realism, params=params, brain_kw=brain_kw,
                   layout=layout)
    return frames, res


def roam_captions(variant):
    return {
        "food": "Stages 1-2. We put the dog down with its nose at the apple. Touching the apple gives sugar: the only "
                "reward we give. From then on it drives itself: it searches, walks to whatever it values, touches it, "
                "turns away, and learns from every frame.",
        "A": "Stage 3, room A. People put a red bowl right next to the apple. When the dog turns to look for food it "
             "sweeps past the bowl just before it finds the apple, so the brain's own dopamine for the apple can teach "
             "it that the bowl is good." + (" Strict version: the apple no longer gives sugar." if variant == "strict"
                                            else " Natural version: eating the apple still gives sugar."),
        "B": "Stage 4, room B. No apple anywhere. A blue card next to the bowl, a green box alone in the corner. Any "
             "value the card gains comes from the brain's own dopamine. The box is the control.",
        "card_test": "Stage 5, test. The blue card on one side, a yellow cup it has never seen on the other. Learning "
                     "stays on. Does it walk to the card?",
        "box_test": "Stage 5, second test. The green box against the yellow cup. Neither was ever valued, so it should "
                    "keep searching and approach neither."}


def write_replay(path, wiring, seed, variant, realism, params, brain_kw, layout="tuned"):
    runs = []
    for lab, w in (("Self-reward ON", wiring), ("Feedback cut", control(wiring, "no_feedback"))):
        fr, res = record(w, seed, variant, realism, params, brain_kw, layout)
        runs.append({"label": lab, "frames": fr, "res": {
            "card": res["tests"]["card_test"], "box": res["tests"]["box_test"],
            "values": res["values"]}})
    # align: both runs have the same stage budgets, only the test lengths differ -> pad per stage
    stages = []
    for f in runs[0]["frames"] + runs[1]["frames"]:
        if f["st"] not in stages:
            stages.append(f["st"])
    aligned = [[], []]
    for s in stages:
        segs = [[f for f in r["frames"] if f["st"] == s] for r in runs]
        L = max(len(x) for x in segs)
        for k, seg in enumerate(segs):
            if not seg:
                continue
            aligned[k] += seg + [dict(seg[-1], hold=1) for _ in range(L - len(seg))]
    step = max(1, int(np.ceil(len(aligned[0]) / MAX_FRAMES)))
    for k, r in enumerate(runs):
        r["frames"] = aligned[k][::step]
    allv = [x for r in runs for f in r["frames"] for x in f["v"]]
    alld = [x for r in runs for f in r["frames"] for x in f["d"]]
    data = {"names": NAMES, "colours": [[int(round(c * 255)) for c in COLOURS[n]] for n in NAMES],
            "W": 96, "H": 24, "seed": seed, "variant": variant, "wiring": wiring.source,
            "half": 1.25, "objR": OBJ_R, "vmax": round(max(allv) * 1.1 + 1e-6, 4),
            "dmax": round(max(alld) * 1.1 + 1e-6, 4), "thr": round(0.25 * max(max(allv), 1e-6), 4),
            "titles": TITLES, "captions": roam_captions(variant),
            "runs": runs}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return len(html), len(runs[0]["frames"])


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Free-roaming self-rewarding fly brain: replay</title>
<style>
:root { --bg:#f6f6f4; --panel:#fff; --panel2:#ececE8; --text:#1d1d1b; --muted:#66665f; --line:#cfcfc8;
  --innate:#d55e00; --self:#0072b2; --accent:#0072b2; --floor:#e4e2da; }
:root.dark { --bg:#16171a; --panel:#202226; --panel2:#2a2d32; --text:#ececea; --muted:#a0a09a; --line:#40434a;
  --innate:#ff9a3d; --self:#56b4e9; --accent:#56b4e9; --floor:#2b2d31; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--text);
  font:15px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width:1240px; margin:0 auto; padding:16px; }
h1 { font-size:20px; margin:0 0 2px; }
.sub { color:var(--muted); margin:0 0 12px; font-size:13px; }
#caption { min-height:3.2em; font-size:16.5px; margin:0 0 12px; padding:10px 14px; background:var(--panel);
  border:1px solid var(--line); border-radius:8px; }
#caption b { display:block; font-size:13px; color:var(--accent); }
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
canvas.cam { image-rendering:pixelated; image-rendering:crisp-edges; }
.result { margin-top:8px; font-weight:600; min-height:1.4em; }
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
<h1>A free-roaming robot dog that rewards itself</h1>
<p class="sub">Simulated replay. One continuous loop: the fly-brain model drives the dog AND learns from every frame it sees
 (<span id="meta"></span>). Both panels: same seed, same arena changes; on the right the brain's feedback connections are cut.</p>
<div id="caption" aria-live="polite"></div>
<div id="panels"></div>
<div id="controls">
  <button id="play" aria-label="Play or pause">Play</button>
  <button id="restart" aria-label="Restart">Restart</button>
  <input id="scrub" type="range" min="0" value="0" aria-label="Timeline">
  <label>Speed <select id="speed">
    <option value="10">0.5x</option><option value="20" selected>1x</option>
    <option value="40">2x</option><option value="80">4x</option><option value="160">8x</option></select></label>
  <label>Theme <select id="theme"><option value="auto">auto</option><option value="light">light</option>
    <option value="dark">dark</option></select></label>
  <span class="sub" style="margin:0">Space: play / pause</span>
</div>
<p class="note" id="note"></p>
</main>
<script>
"use strict";
const D = /*__DATA__*/null;
const NF = D.runs[0].frames.length;
const rgb = i => "rgb(" + D.colours[i].join(",") + ")";
const CAPTION = D.captions;
const OBC = D.objColours || D.colours, OBN = D.objNames || D.names;
const orgb = i => "rgb(" + OBC[i].join(",") + ")";
document.getElementById("meta").textContent = D.wiring + " wiring, seed " + D.seed + ", " + D.variant + " reward variant";
document.getElementById("note").textContent =
  "Top-down view: the arena is " + (2 * D.half).toFixed(1) + " m square; the dog is the triangle, its recent trail the line. The camera strip is what the features see (pixel noise removed). " +
  "Dopamine bars: orange = given by us (sugar), blue = made by the brain itself, same scale in both panels. " +
  "Value bars: each object seen alone at 0.5 m. \"Things it values\" counts objects above " + D.thr.toFixed(3) +
  " (dashed line; " + (D.thrNote || "25% of the largest value in the replay") + "). Every " + "2nd tick is shown; time is subsampled further if long.";

// ---- camera frames: RLE label strings -> canvases (cached)
const PAL = [null].concat(OBC);
function decode(s) {
  const out = new Uint8Array(D.W * D.H); let p = 0;
  s.split(".").forEach(tok => { if (!tok) return; const v = +tok[0], n = parseInt(tok.slice(1), 36); out.fill(v, p, p + n); p += n; });
  return out;
}
function camCanvas(f) {
  if (f._cv) return f._cv;
  const c = document.createElement("canvas"); c.width = D.W; c.height = D.H;
  const g = c.getContext("2d"), id = g.createImageData(D.W, D.H), lab = decode(f.im);
  for (let y = 0; y < D.H; y++) for (let x = 0; x < D.W; x++) {
    const i = y * D.W + x, q = i * 4, v = lab[i];
    if (v) { const c3 = PAL[v]; id.data[q] = c3[0]; id.data[q+1] = c3[1]; id.data[q+2] = c3[2]; }
    else { const gr = Math.round(255 * (0.60 - 0.10 * y / D.H)); id.data[q] = id.data[q+1] = id.data[q+2] = gr; }
    id.data[q+3] = 255;
  }
  g.putImageData(id, 0, 0);
  return (f._cv = c);
}

// ---- panels
const panelsEl = document.getElementById("panels");
const panels = D.runs.map(run => {
  const el = document.createElement("section"); el.className = "panel";
  el.innerHTML = '<h2></h2>' +
    '<div class="counters"><div class="counter"><b class="su">0</b><span>Sugar deliveries (from us)</span></div>' +
    '<div class="counter"><b class="tv">0</b><span>Things it values</span></div></div>' +
    '<div class="lbl stagelbl"></div><canvas class="room" style="aspect-ratio:1/0.82"></canvas>' +
    '<div class="lbl">What the dog sees (camera)</div><canvas class="cam" width="' + D.W + '" height="' + D.H + '" style="aspect-ratio:' + D.W + '/' + D.H + '"></canvas>' +
    '<div class="lbl">Dopamine over time</div><canvas class="dop" style="aspect-ratio:16/5"></canvas>' +
    '<div class="lbl">How much it values each object</div><canvas class="bars" style="aspect-ratio:16/6"></canvas>' +
    '<div class="result"></div>';
  el.querySelector("h2").textContent = run.label;
  panelsEl.appendChild(el);
  const q = s => el.querySelector(s);
  // trails per frame: positions since the last stage change
  let tr = [], cur = null;
  run.frames.forEach((f, i) => { if (f.pl !== cur) { tr = []; cur = f.pl; } tr.push(f.p); f._t0 = i - tr.length + 1; });
  return {run, room:q(".room"), cam:q(".cam"), dop:q(".dop"), bars:q(".bars"), su:q(".su"), tv:q(".tv"),
          res:q(".result"), stagelbl:q(".stagelbl")};
});

let C = {};
function readColours() {
  const s = getComputedStyle(document.documentElement);
  ["text","muted","line","panel","panel2","innate","self","accent","floor"].forEach(k => C[k] = s.getPropertyValue("--" + k).trim());
}
function fit(cv) {
  const dpr = window.devicePixelRatio || 1, w = Math.max(50, cv.clientWidth), h = Math.max(30, cv.clientHeight);
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); return {g, w, h};
}
function txt(g, s, x, y, col, align, size, bold) {
  g.fillStyle = col || C.text; g.textAlign = align || "left"; g.textBaseline = "middle";
  g.font = (bold ? "600 " : "") + (size || 12) + "px -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif";
  g.fillText(s, x, y);
}
function drawRoom(p, fi) {
  const f = p.run.frames[fi], {g, w, h} = fit(p.room);
  g.clearRect(0, 0, w, h);
  p.stagelbl.textContent = (D.titles[f.st] || f.st) + " (top-down)";
  const H = D.half, sc = Math.min(w, h) / (2 * H + 0.1), ox = w / 2, oy = h / 2;
  const mx = x => ox + x * sc, my = y => oy - y * sc;
  g.fillStyle = C.floor; g.fillRect(mx(-H), my(H), 2 * H * sc, 2 * H * sc);
  g.strokeStyle = C.muted; g.lineWidth = 2; g.strokeRect(mx(-H), my(H), 2 * H * sc, 2 * H * sc);
  if (f.st === "train") {  // reward training: a photo montage, not a room
    txt(g, "Photo " + (f.ti + 1) + ": " + OBN[f.tn] + (f.ts ? "  +  SUGAR" : "  (no sugar)"), w / 2, h / 2 - 10,
        f.ts ? C.innate : C.muted, "center", 18, true);
    txt(g, "apple value so far: " + f.v[0].toFixed(3), w / 2, h / 2 + 18, C.text, "center", 14);
    return;
  }
  f.ob.slice().sort((a, b) => (b[3] || D.objR) - (a[3] || D.objR)).forEach(o => {  // big (containers) first
    const R = (o[3] || D.objR) * sc;
    g.beginPath(); g.arc(mx(o[1]), my(o[2]), R, 0, 7); g.fillStyle = orgb(o[0]); g.fill();
    g.lineWidth = 1.5; g.strokeStyle = C.text; g.stroke();
    if (!o[4]) txt(g, OBN[o[0]], mx(o[1]), my(o[2]) - R - 9, C.text, "center", 12, true);
    else txt(g, OBN[o[0]] + " in " + o[4], mx(o[1]), my(o[2]) + R + 18, C.muted, "center", 11);
  });
  const fr = p.run.frames, t0 = Math.max(f._t0, fi - 400);
  g.beginPath();
  for (let i = t0; i <= fi; i++) { const q = fr[i].p; i === t0 ? g.moveTo(mx(q[0]), my(q[1])) : g.lineTo(mx(q[0]), my(q[1])); }
  g.strokeStyle = C.accent; g.globalAlpha = 0.55; g.lineWidth = 1.5; g.stroke(); g.globalAlpha = 1;
  const [x, y, th] = f.p, s = 0.06 * sc;
  // field of view
  g.beginPath(); g.moveTo(mx(x), my(y));
  g.arc(mx(x), my(y), 0.6 * sc, -th - 0.61, -th + 0.61); g.closePath();
  g.fillStyle = C.accent; g.globalAlpha = 0.12; g.fill(); g.globalAlpha = 1;
  g.save(); g.translate(mx(x), my(y)); g.rotate(-th);
  g.beginPath(); g.moveTo(s * 1.5, 0); g.lineTo(-s, s * 0.9); g.lineTo(-s * 0.4, 0); g.lineTo(-s, -s * 0.9); g.closePath();
  g.fillStyle = C.text; g.fill(); g.restore();
  if (f.a) { txt(g, "touched the apple" + (f.d[0] > 0 ? ": SUGAR" : " (no sugar)"), w / 2, 14, f.d[0] > 0 ? C.innate : C.muted, "center", 14, true); }
  const cmd = {f:"forward", l:"turn left", r:"turn right", s:"stop"}[f.c];
  txt(g, "command: " + cmd, 8, h - 10, C.muted, "left", 12);
}
function drawCam(p, fi) { const g = p.cam.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(camCanvas(p.run.frames[fi]), 0, 0); }
function drawDop(p, fi) {
  const {g, w, h} = fit(p.dop); g.clearRect(0, 0, w, h);
  const N = 300, L = 4, R = 4, T = 18, B = 4, pw = w - L - R, ph = h - T - B, y0 = T + ph, fr = p.run.frames;
  const a = Math.max(0, fi - N + 1), bw = pw / N;
  let last = null;
  for (let i = a; i <= fi; i++) {
    const f = fr[i], x = L + (i - a) * bw;
    if (f.st !== last && i > a) { g.strokeStyle = C.line; g.beginPath(); g.moveTo(x, T); g.lineTo(x, y0); g.stroke(); txt(g, f.st, x + 2, T + 6, C.muted, "left", 10); }
    last = f.st;
    const hi = ph * Math.min(1, f.d[0] / D.dmax), hs = ph * Math.min(1, Math.max(0, f.d[1]) / D.dmax);
    if (hs > 0) { g.fillStyle = C.self; g.fillRect(x, y0 - hs, Math.max(1, bw), hs); }
    if (hi > 0) { g.fillStyle = C.innate; g.fillRect(x, y0 - hi, Math.max(1.5, bw * 1.5), hi); }
  }
  g.strokeStyle = C.muted; g.beginPath(); g.moveTo(L, y0 + 0.5); g.lineTo(w - R, y0 + 0.5); g.stroke();
  txt(g, "from us (sugar)", L, 8, C.innate, "left", 12, true);
  txt(g, "from itself", w - R, 8, C.self, "right", 12, true);
}
function drawBars(p, fi) {
  const f = p.run.frames[fi], {g, w, h} = fit(p.bars); g.clearRect(0, 0, w, h);
  const n = D.names.length, rowH = h / n, labW = 50, valW = 46, bx = labW + 6, bw = w - bx - valW - 6;
  D.names.forEach((nm, i) => {
    const cy = rowH * (i + 0.5), v = f.v[i], bl = Math.max(0, bw * v / D.vmax);
    g.fillStyle = C.line; g.globalAlpha = 0.35; g.fillRect(bx, cy - rowH * 0.3, bw, rowH * 0.6); g.globalAlpha = 1;
    g.fillStyle = rgb(i); g.fillRect(bx, cy - rowH * 0.3, bl, rowH * 0.6);
    g.strokeStyle = C.text; g.lineWidth = 1; g.strokeRect(bx + 0.5, cy - rowH * 0.3 + 0.5, bl, rowH * 0.6);
    txt(g, nm, labW, cy, C.text, "right", 13, true);
    txt(g, v.toFixed(3), w - 4, cy, C.muted, "right", 12);
  });
  const tx = bx + bw * D.thr / D.vmax;
  g.strokeStyle = C.text; g.setLineDash([4, 3]); g.lineWidth = 1.5; g.beginPath(); g.moveTo(tx, 0); g.lineTo(tx, h); g.stroke(); g.setLineDash([]);
}
function resultText(p, st) {
  if (p.run.results) return p.run.results[st] || "";
  const r = p.run.res, t = st === "card_test" ? r.card : r.box;
  if (st === "card_test") return t.first ? (t.reached ? "Went to the card." : "Went to the " + t.first + " (the wrong one).") : "Approached neither within the time limit.";
  return t.first ? ("Approached the " + t.first + ".") : "Approached neither (kept searching).";
}
function render(i) {
  readColours();
  const fi = Math.min(NF - 1, Math.max(0, Math.floor(i)));
  panels.forEach(p => {
    drawRoom(p, fi); drawCam(p, fi); drawDop(p, fi); drawBars(p, fi);
    const f = p.run.frames[fi];
    p.su.textContent = f.su; p.tv.textContent = f.v.filter(x => x > D.thr).length;
    const end = fi === NF - 1 || p.run.frames[fi + 1].st !== f.st || f.hold;
    p.res.textContent = ((D.testStages || ["card_test", "box_test"]).includes(f.st) && end) ? resultText(p, f.st) : "";
  });
  const st = panels[0].run.frames[fi].st;
  const cap = document.getElementById("caption");
  cap.innerHTML = ""; const b = document.createElement("b"); b.textContent = D.titles[st] || st; cap.appendChild(b);
  cap.appendChild(document.createTextNode(CAPTION[st] || ""));
  scrub.value = fi;
}

const scrub = document.getElementById("scrub"), playBtn = document.getElementById("play"), speedSel = document.getElementById("speed");
scrub.max = NF - 1;
let pos = 0, playing = false, last = 0;
function setPlaying(v) {
  playing = v; playBtn.textContent = v ? "Pause" : "Play";
  if (v) { if (pos >= NF - 1) pos = 0; last = performance.now(); requestAnimationFrame(tick); }
}
function tick(now) {
  if (!playing) return;
  pos += (now - last) / 1000 * parseFloat(speedSel.value); last = now;
  if (pos >= NF - 1) { pos = NF - 1; render(pos); setPlaying(false); return; }
  render(pos); requestAnimationFrame(tick);
}
playBtn.onclick = () => setPlaying(!playing);
document.getElementById("restart").onclick = () => { pos = 0; render(pos); };
scrub.oninput = () => { pos = +scrub.value; render(pos); };
const themeSel = document.getElementById("theme");
function applyTheme() {
  const v = themeSel.value, dark = v === "dark" || (v === "auto" && window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches);
  document.documentElement.classList.toggle("dark", dark); render(pos);
}
themeSel.onchange = applyTheme;
document.addEventListener("keydown", e => {
  if (e.code === "Space" && !/^(BUTTON|SELECT|INPUT)$/.test(document.activeElement.tagName)) { e.preventDefault(); setPlaying(!playing); }
});
window.addEventListener("resize", () => render(pos));
if (window.matchMedia) matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);
applyTheme();
</script>
</body>
</html>
"""


# =============================================================================== walk story
# The dog is trained on apple views with sugar (reward training), then put down in rooms and WALKS.
# Things are NESTED (apple in a bowl, bowl on a mat) and vision splits the view into PARTS, so
# "apple in bowl" is two things seen together; brain.see(parts) lets them teach each other.
WALK = {  # name: (rgb, radius m)
    "apple": ((0.9, 0.1, 0.9), 0.07), "bowl": ((0.9, 0.1, 0.1), 0.18), "mat": ((0.1, 0.1, 0.9), 0.32),
    "orange": ((1.0, 0.5, 0.0), 0.07), "cup": ((0.9, 0.9, 0.1), 0.12), "box": ((0.1, 0.9, 0.1), 0.10),
}
NEUTRAL = {"block": ((0.1, 0.9, 0.9), 0.10), "plum": ((0.5, 0.1, 0.9), 0.08)}  # reward-training contrast only
WALK_NAMES = list(WALK)
WALK_HALF = 1.6   # room half-size (3.2 m square)
WALK_FOODS = ("apple", "orange")  # fruit: eating gives sugar (natural variant). Everything else never does.


def wobj(name, x, y):
    rgb, r = {**WALK, **NEUTRAL}[name]
    return (name, float(x), float(y), r, rgb)


def _hue_bins(px, n_bins=N_BINS):
    r, g, b = px.T
    mx, mn = px.max(-1), px.min(-1)
    d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    return np.round(h * n_bins).astype(int) % n_bins


def walk_parts(img, min_px=6):
    """Part-based vision (no ground truth): saturated pixels (3x3-eroded mask, as sim_features) are split
    into connected regions of the same hue bin. Each part: {"x": 12-bin hue histogram, "bin": dominant
    bin, "thirds": [L, C, R] it covers (>= 3 px), "third": third of its centroid, "size": pixel fraction}.
    Returns (per-third combined histograms, per-third fill, parts) -- the 3-tuple brain_loop accepts."""
    from scipy import ndimage
    m = object_mask(img)
    e = m.copy()
    e[1:-1, 1:-1] = (m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
                     & m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:])
    e[0, :] = e[-1, :] = False
    e[:, 0] = e[:, -1] = False
    H, W = e.shape
    parts = []
    if e.sum() >= min_px:
        bins = np.full(e.shape, -1)
        bins[e] = _hue_bins(img[e])
        for b in np.unique(bins[e]):
            lab, n = ndimage.label(bins == b, structure=np.ones((3, 3)))
            for k in range(1, n + 1):
                ys, xs = np.nonzero(lab == k)
                if len(xs) < min_px:
                    continue
                cnt = np.bincount(xs * 3 // W, minlength=3)
                parts.append({"x": _hue_hist(img[ys, xs]), "bin": int(b), "thirds": [bool(c >= 3) for c in cnt],
                              "third": int(np.mean(xs) * 3 // W), "size": len(xs) / (H * W),
                              "x0": int(xs.min()), "x1": int(xs.max()), "cx": float(np.mean(xs) / W)})
    feats, fills = [], []
    for i in range(3):
        ps = [p for p in parts if p["thirds"][i]]
        feats.append(np.mean([p["x"] for p in ps], 0) if ps else np.zeros(N_BINS))
        fills.append(float(m[:, i * W // 3:(i + 1) * W // 3].mean()) if ps else 0.0)
    return feats, fills, parts


def attended_group(parts, brain, gap=6):
    """Group parts whose image column ranges overlap or nearly touch (nested or side-by-side things);
    return the group holding the most valuable part, or (if nothing has value) the one nearest the
    image centre. Uses only the image and the brain's own values."""
    order = sorted(range(len(parts)), key=lambda i: parts[i]["x0"])
    groups, cur, end = [], [], -10 ** 9
    for i in order:
        if cur and parts[i]["x0"] > end + gap:
            groups.append(cur)
            cur, end = [], -10 ** 9
        cur.append(parts[i])
        end = max(end, parts[i]["x1"])
    groups.append(cur)
    vals = [max(float(brain.value(pp["x"])) for pp in g_) for g_ in groups]
    if max(vals) > 0.01:
        return groups[int(np.argmax(vals))]
    return min(groups, key=lambda g_: min(abs(pp["cx"] - 0.5) for pp in g_))


def walk_value(brain, ro, name, dist=0.5, bearing=0.0):
    """Value of `name` alone (largest part), seen at `dist` m and `bearing` rad (+ = left)."""
    ro.objects = [Obj(name, *({**WALK, **NEUTRAL}[name][:1]), 0.0, 0.0, {**WALK, **NEUTRAL}[name][1])]
    a = np.pi / 2 + bearing
    ro.objects[0].x, ro.objects[0].y = dist * np.cos(a), dist * np.sin(a)
    ro.pose(0.0, 0.0, np.pi / 2)
    parts = walk_parts(ro.render())[2]
    return float(brain.value(max(parts, key=lambda p: p["size"])["x"])) if parts else 0.0


def walk_readout(brain, ro):
    return {n: walk_value(brain, ro, n) for n in WALK_NAMES}


def train_reward(brain, n=20, seed=0, contrast=0.5, emit=None, ro=None):
    """Reward training: n varied photos of the apple, each WITH sugar (the only innate reward in the
    strict story), plus about contrast*n unrewarded photos of neutral things that never appear later
    (green box, cyan block). Apple at 0.35-2.2 m, bearing +-0.7 rad (so sometimes cut by the image edge),
    random camera noise, brightness and background. Same part vision and brain.see(); each photo is
    its own episode. Bowl, mat, orange and cup never appear here."""
    g = np.random.default_rng(5000 + seed)
    ar = Arena(seed=6000 + seed)
    ro = ro or Arena(seed=7000 + seed)
    emit = emit or (lambda e: None)
    plan = ["apple"] * n + [str(g.choice(list(NEUTRAL))) for _ in range(int(round(contrast * n)))]
    g.shuffle(plan)
    for i, name in enumerate(plan):
        ar.noise, ar.jitter, ar.bg = g.uniform(0.02, 0.08), g.uniform(0.03, 0.15), g.uniform(0.4, 0.7)
        d, b = g.uniform(0.35, 2.2), g.uniform(-0.7, 0.7)
        ar.objects = []
        ar.pose(0.0, 0.0, np.pi / 2)
        o = wobj(name, d * np.cos(np.pi / 2 + b), d * np.sin(np.pi / 2 + b))
        ar.objects.append(Obj(o[0], o[4], o[1], o[2], o[3]))
        img = ar.render()
        parts = walk_parts(img)[2]
        su = 1.0 if name == "apple" else 0.0
        outs = brain.see([p["x"] for p in parts], sugar=su) if parts else []
        brain.end_episode()
        for p in parts:
            p["value"] = float(brain.value(p["x"]))
        emit({"kind": "train", "i": i, "name": name, "sugar": su, "img": img, "parts": parts,
              "dist": d, "bearing": b, "apple_value": walk_value(brain, ro, "apple"),
              "dop": [sum(max(o["dopamine_innate"], 0.0) for o in outs),
                      sum(max(o["dopamine_self"], 0.0) for o in outs)]})


def walk_loop_params(**kw):
    """Loop settings for the walk story (part vision -> brain.see; random search direction)."""
    return replace(LoopParams(), **{**WALK_PARAMS, **kw})


WALK_PARAMS = dict(learn_mode="together", learn_on="every", learn_every=2, lost_ticks=10,
                   search_dir="random", floor=0.015, rel_floor=0.05, see_scope="attended", switch_ends=True,
                   touch_ticks=6,  # touch: nose forward until contact (3 stopped short of the rim)
                   # wander (user's choice): look around first, then a brain-weighted random walk; turn away
                   # from close things it does not value. Tuned on the real wiring, seeds 0-2 (see report).
                   search="explore", scan_ticks=36, rescan_after=80, explore_gain=8.0, explore_fwd=0.3,
                   explore_hold=2, avoid_fill=0.35)
# The journey: data-driven, one line per room. Positions are rooms.json coordinates (dog starts
# near (0, 0) facing +y; free working area x in [-0.9, 0.9], y in [-0.3, 1.4]); the sim works in
# coordinates shifted by ROOM_OFFSET so the room is centred on (0, 0). Furniture is NOT rendered
# in this sim (flat floor); the room names only label the stages and pick the 3D scenery.
# groups: (names, x, y) -- names nested, container first. "main" = the group the dog is put down near.
ROOM_OFFSET = (0.0, 0.8)
WALK_BRAIN_KW = {}  # the walk story uses the brain's own defaults (usage_rate 0.2, beta from the wiring)
JOURNEY = {
    "kitchen":     dict(say="an apple in a bowl", puts=3, ticks=250,
                        groups=[(("bowl", "apple"), 0.55, 1.0), (("box",), -0.65, 0.35)]),
    "living_room": dict(say="an apple next to an orange", puts=3, ticks=250,
                        groups=[(("apple",), -0.45, 1.1), (("orange",), -0.29, 1.1), (("cup",), 0.65, 0.45)]),
    "workshop":    dict(say="an orange in a bowl, no apple", puts=3, ticks=250,
                        groups=[(("bowl", "orange"), 0.5, 1.15), (("box",), -0.6, 0.3)]),
    "mat_room":    dict(say="an empty bowl on a blue mat", puts=3, ticks=250, room="patio",
                        groups=[(("mat", "bowl"), -0.4, 1.15), (("cup",), 0.6, 0.5)]),
}
ROUTES = {  # which rooms, in order
    "journey": ["kitchen", "living_room", "workshop", "mat_room"],  # default (+ an empty bowl on a mat)
    "journey3": ["kitchen", "living_room", "workshop"],    # the same without the mat room
    "beside": ["kitchen", "living_room"],                  # orange only ever seen beside the apple
    "inbowl": ["kitchen", "workshop"],                     # orange only ever seen in the (valued) bowl
    "kitchen": ["kitchen"],                                # orange never seen before the test
    "bowl_mat": ["kitchen", "mat_room"],                   # the earlier two-hop story
}
WALK_TESTS = (  # name, target group, other group (each group = nested names, container first)
    ("headline", ("bowl", "orange"), ("cup",)),           # THE demo test: bowl with an orange vs a distractor
    ("orange_vs_cup", ("orange",), ("cup",)),
    ("orange_in_bowl_vs_orange_in_cup", ("bowl", "orange"), ("cup", "orange")),
    ("bowl_vs_cup", ("bowl",), ("cup",)),
    ("box_vs_cup", ("box",), ("cup",)),
    ("mat_vs_cup", ("mat",), ("cup",)),
    ("apple_vs_cup", ("apple",), ("cup",)),               # food it has eaten: the feedback-cut twin should pass too
)
TEST_ROOM = "patio"
POS_CONTROLS = ("apple_vs_cup",)  # food it has eaten: both twins should pass
NEG_CONTROLS = ("box_vs_cup",)    # neither was ever with anything valued: should approach neither
WALK_TITLES = {"train": "Reward training: apple photos + sugar", "check": "Kitchen: does it walk to an apple?",
               **{k: f"{v.get('room', k).replace('_', ' ').capitalize()}: {v['say']}" for k, v in JOURNEY.items()},
               **{t[0]: "Test (patio, learning off): " + t[0].replace("_", " ") for t in WALK_TESTS},
               "headline": "The test (new room, learning off): bowl with an orange vs a cup"}


WALK_START = dict(dist=(1.0, 1.7), heading_off=(0.3, np.pi))  # put-down: distance to the room's main
# group (m) and heading offset from facing it (rad, either side: up to 180 deg = facing away)


def walk_start_pose(g, target, dist=WALK_START["dist"], heading_off=WALK_START["heading_off"]):
    """Random put-down pose (sim frame) for a room whose main group is at `target` (rooms.json frame):
    uniformly in the room's lower part, `dist` metres from the target, heading off by `heading_off` rad
    to either side. g: numpy Generator. Shared with demo_live so both use the same (hard) setting."""
    ox, oy = ROOM_OFFSET
    tx, ty = target[0] - ox, target[1] - oy
    while True:
        x, y = g.uniform(-1.3, 1.3), g.uniform(-1.4, 0.3)
        if dist[0] <= np.hypot(tx - x, ty - y) <= dist[1]:
            break
    h = np.arctan2(ty - y, tx - x) + g.choice([-1, 1]) * g.uniform(*heading_off)
    return (x, y, h)


def run_walk(wiring: MBWiring, seed=0, variant="natural", on_event=None, realism: Realism = DEFAULT,
             params: LoopParams = None, brain_kw=None, n_train=20, n_check=2, check_ticks=120,
             route="journey", test_ticks=150, tests=WALK_TESTS, ticks_scale=1.0, puts=None, climb=True):
    """Walk story: reward training, an apple check, the rooms of ROUTES[route] (the dog is put down and
    walks), then tests with learning off. Returns {"values": {stage: {object: value}}, "tests": {name:
    {"first": "target"|"other"|None, ...}}, "sugar": per room, "check_reached", "apple_views", "ticks",
    "dop_after_train"}. on_event gets the events documented in WALK_EVENTS (top of file)."""
    assert variant in ("strict", "natural")
    p = params or walk_loop_params()
    kw = dict(WALK_BRAIN_KW if brain_kw is None else brain_kw)
    usage_rate = kw.pop("usage_rate", None)
    brain = SelfRewardBrain(wiring, N_BINS, seed=seed, **kw)
    if usage_rate is not None:
        brain.usage_rate = usage_rate
    body = SimBody(seed=seed, realism=realism, half=WALK_HALF, foods=WALK_FOODS, consume=True, climb=climb)
    ro = Arena(seed=10_000 + seed)
    g = np.random.default_rng(3000 + seed)       # start poses, test sides (the experimenter)
    eaten = {}                                    # {stage: {fruit: count}}

    def mark_found():
        if cur.get("found", 0) is None:
            cur["found"] = stats.ticks - cur["put_t0"]

    def on_eat(name):  # SimBody calls this just before ate() returns True (before any learning)
        mark_found()
        st_ = cur["stage"]
        eaten.setdefault(st_, {}).setdefault(name, 0)
        eaten[st_][name] += 1
        if name == "orange" and "orange_value_before_first_bite" not in out:
            out["orange_value_before_first_bite"] = walk_value(brain, ro, "orange")
            out["orange_first_bite_stage"] = st_
        frm = body.act_info["from"] if body.act == "climb" else None
        emit({"kind": "eat", "stage": st_, "food": name, "from": frm, "sugar": give, "pose": body.truth()[0]})
    body.on_eat = on_eat
    climbs = {}                                   # {stage: {"full": n, "empty": n}}

    def on_climb(container, fruit):
        mark_found()
        st_ = cur["test"] or cur["stage"]
        d = climbs.setdefault(st_, {"full": 0, "empty": 0, "empty_bowl": []})
        d["full" if fruit else "empty"] += 1
        if fruit is None and container == "bowl" and not cur["test"]:
            # bowl value just before an empty-bowl climb, and 30 ticks later (filled in by ev)
            d["empty_bowl"].append([walk_value(brain, ro, "bowl"), None])
            cur["pending_bowl"] = (d["empty_bowl"][-1], stats.ticks + 30)
        emit({"kind": "climb", "stage": st_, "container": container, "fruit": fruit, "pose": body.truth()[0]})
    body.on_climb = on_climb
    rng = np.random.default_rng(seed + 31)        # the loop's own randomness
    stats = LoopStats()
    emit = on_event or (lambda e: None)
    cur = {"stage": None, "test": None, "room": None}
    out = {"variant": variant, "seed": seed, "route": route, "values": {"start": walk_readout(brain, ro)},
           "sugar": {}, "tests": {}, "n_check": n_check}
    give = 1.0 if variant == "natural" else 0.0   # natural: eating any fruit gives sugar; strict: never
    ox, oy = ROOM_OFFSET

    def ev(e):
        pose, _ = body.truth()
        e.update(stage=cur["stage"], room=cur["room"], test=cur["test"], pose=pose,
                 objects=body.truth_full(), sugar_total=stats.sugar, act=body.act,
                 eaten=body.act_info["ate"] if body.act == "climb" else (body.last_eaten if e.get("ate") else None),
                 **{"from": body.act_info["from"] if body.act == "climb" else None})
        pb = cur.get("pending_bowl")
        if pb and stats.ticks >= pb[1]:
            pb[0][1] = walk_value(brain, ro, "bowl")
            cur["pending_bowl"] = None
        emit(e)

    emit({"kind": "stage", "stage": "train", "brain": brain})
    cur["stage"] = "train"
    train_reward(brain, n_train, seed, emit=lambda e: emit({**e, "stage": "train"}), ro=ro)
    out["values"]["train"] = walk_readout(brain, ro)
    out["apple_views"] = {k: walk_value(brain, ro, "apple", d, b) for k, d, b in
                          (("near", 0.4, 0.0), ("far", 1.8, 0.0), ("left", 0.9, 0.4), ("right", 0.9, -0.4))}
    emit({"kind": "values", "stage": "train", "values": out["values"]["train"]})
    d0 = (stats.dop_innate, stats.dop_self)

    def put_down(stage, room, groups, pose):
        """groups in rooms.json coordinates; pose in sim coordinates."""
        objs = [wobj(n, x - ox, y - oy) for names, x, y in groups for n in names]
        brain.end_episode()  # lifted: nothing follows
        if room != cur["room"]:
            emit({"kind": "room", "room": room, "stage": stage, "offset": list(ROOM_OFFSET),
                  "layout": [{"names": list(nm), "x": x, "y": y} for nm, x, y in groups]})
        cur["stage"], cur["room"] = stage, room
        body.setup(objs, pose, pose_noise=(0.0, 0.0))
        emit({"kind": "stage", "stage": stage, "brain": brain})
        emit({"kind": "putdown", "stage": stage, "room": room, "pose": body.truth()[0],
              "objects": body.truth_full()})

    def start_near(target):
        return walk_start_pose(g, target)

    # ---- an apple on the kitchen floor, roughly ahead: does it walk to it?
    reached = 0
    for _ in range(n_check):
        d, b = g.uniform(0.9, 1.3), g.uniform(-0.35, 0.35)
        put_down("check", "kitchen", [(("apple",), -d * np.sin(b), d * np.cos(b))], (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)))
        t0 = stats.touches
        brain_loop(body, brain, walk_parts, int(check_ticks * ticks_scale), on_event=ev, sugar=give, params=p,
                   rng=rng, stats=stats, stop_when=lambda: stats.touches > t0)
        reached += stats.touches > t0
    out["check_reached"] = reached
    out["values"]["check"] = walk_readout(brain, ro)
    emit({"kind": "values", "stage": "check", "values": out["values"]["check"]})
    # ---- the rooms
    for key in ROUTES[route] if isinstance(route, str) else route:
        rm = JOURNEY[key]
        s0 = stats.sugar
        main = rm["groups"][0]
        for _ in range(puts or rm["puts"]):
            put_down(key, rm.get("room", key), rm["groups"], start_near(main[1:]))
            cur["put_t0"], cur["found"] = stats.ticks, None
            brain_loop(body, brain, walk_parts, int(rm["ticks"] * ticks_scale), on_event=ev, sugar=give, params=p,
                       rng=rng, stats=stats)
            # ticks from put-down to the first bite or climb (None = never found anything to eat / climb)
            out.setdefault("found", {}).setdefault(key, []).append(cur["found"])
        out["sugar"][key] = stats.sugar - s0
        out["values"][key] = walk_readout(brain, ro)
        emit({"kind": "values", "stage": key, "values": out["values"][key]})
    di, ds = stats.dop_innate - d0[0], stats.dop_self - d0[1]
    out["dop_after_train"] = {"innate": di, "self": ds, "self_frac": ds / max(di + ds, 1e-12)}
    # ---- tests, learning OFF; random side and independent random distances (sim coordinates)
    body.foods, body.climb = (), False  # no eating / climbing in tests (as demo_live): scoring is by reaching
    for tname, tgt, oth in tests:
        side = g.choice([-1, 1])
        pos_t = (side * g.uniform(0.35, 0.5), -oy + g.uniform(1.0, 1.4))
        pos_o = (-side * g.uniform(0.35, 0.5), -oy + g.uniform(1.0, 1.4))
        cur["test"] = tname
        put_down(tname, TEST_ROOM, [(tgt, pos_t[0] + ox, pos_t[1] + oy), (oth, pos_o[0] + ox, pos_o[1] + oy)],
                 (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)))
        first = {"hit": None}
        r_t = WALK[tgt[0]][1] + SimBody.DOG_R + 0.08
        r_o = WALK[oth[0]][1] + SimBody.DOG_R + 0.08

        def check():
            x, y, _ = body.truth()[0]
            if np.hypot(x - pos_t[0], y - pos_t[1]) < r_t:
                first["hit"] = "target"
            elif np.hypot(x - pos_o[0], y - pos_o[1]) < r_o:
                first["hit"] = "other"
            return first["hit"] is not None

        tk0 = stats.ticks
        brain_loop(body, brain, walk_parts, test_ticks, on_event=ev, learn=False, sugar=0.0, params=p,
                   rng=rng, stats=stats, stop_when=check)
        res = {"first": first["hit"], "target": "+".join(tgt), "other": "+".join(oth), "side": int(side),
               "ticks": stats.ticks - tk0}
        out["tests"][tname] = res
        emit({"kind": "test_result", "test": tname, **res})
        cur["test"] = None
    out["ticks"] = stats.ticks
    out["sugar_total"] = stats.sugar
    out["eaten"] = eaten
    out["climbs"] = climbs
    return out


def summarise_walk(label, runs, show_head=False):
    n = len(runs)
    if show_head:
        print(f"{'':<24}{'after':<12}" + "".join(f"{x:>8}" for x in WALK_NAMES))
    for c in [k for k in runs[0]["values"] if k != "start"]:
        v = {k: np.mean([r["values"][c][k] for r in runs]) for k in WALK_NAMES}
        print(f"{label if c == 'train' else '':<24}{c[:11]:<12}" + "".join(f"{v[k]:>8.3f}" for k in WALK_NAMES))
    chk = sum(r["check_reached"] for r in runs)
    sug = np.mean([r["sugar_total"] for r in runs])
    fr = np.mean([r["dop_after_train"]["self_frac"] for r in runs])
    print(f"{'':<24}walked to the apple in the check {chk}/{n * runs[0]['n_check']} | sugar after training "
          f"{sug:.1f}/run | dopamine after training {100 * fr:.0f}% from itself | ticks "
          f"{np.mean([r['ticks'] for r in runs]):.0f}")
    kinds = {k: ("positive control" if k in POS_CONTROLS else "negative control" if k in NEG_CONTROLS else "test")
             for k in runs[0]["tests"]}
    passed = 0
    for k in sorted(runs[0]["tests"], key=lambda k: ("test", "positive control", "negative control").index(kinds[k])):
        a = sum(r["tests"][k]["first"] == "target" for r in runs)
        b = sum(r["tests"][k]["first"] == "other" for r in runs)
        t0 = runs[0]["tests"][k]
        if kinds[k] == "test":
            passed += a
        print(f"{'':<24}{kinds[k]:<17}{k:<34} went to {t0['target']:<12} {a:>2}/{n}   to {t0['other']:<11} "
              f"{b:>2}/{n}   neither {n - a - b:>2}/{n}")
    nt = sum(v == "test" for v in kinds.values())
    print(f"{'':<24}tests (not controls) passed {passed}/{nt * n}. Two choices per test: chance is 50% of the "
          f"runs that approach something; 'neither' counts as a fail. Negative control passes with 'neither'.")


REPLAY_TESTS = ("headline",)  # the other tests are reported as numbers, not shown as demo steps


def walk_captions(variant, route):
    rooms = ROUTES[route] if isinstance(route, str) else route
    nat = variant == "natural"
    c = {"train": "Reward training. Photos of an apple (near, far, left, right, different light), each one paired "
                  "with sugar, plus a few photos of other things without sugar." +
                  (" From now on, sugar comes only from actually eating fruit (apple or orange) the dog walked to "
                   "itself. Bowls, mats, cups and boxes never give sugar: any value they get, the brain gives them."
                   if nat else " This is the only time we ever give it a reward in this version."),
         "check": "Kitchen. An apple on the floor. Nobody steers the dog: it walks to the apple because the brain "
                  "now predicts reward when it sees one." + (" It eats it: sugar." if nat else " No sugar this time.")}
    say = {"kitchen": "The apple sits in a red bowl. Walking up to it, the dog sees apple and bowl together; the apple "
                      "makes the brain fire its own dopamine, and that teaches it the bowl is good too." +
                      (" Eating the apple gives sugar; the bowl never does." if nat else ""),
           "living_room": "An orange sits right next to an apple. The orange was never rewarded, but it keeps being "
                          "seen together with something the brain already values" +
                          (", so it is already worth something before the first bite (then eating it gives sugar)."
                           if nat else "."),
           "workshop": "No apple at all: an orange in the red bowl. The bowl's learned value (from the kitchen) can "
                       "now teach the orange." + (" Eating the orange gives sugar; the bowl stays behind, empty."
                                                   if nat else ""),
           "mat_room": "The empty bowl stands on a blue mat. No fruit, no sugar. The mat can only gain value from "
                       "the bowl."}
    for k in rooms:
        c[k] = say.get(k, JOURNEY[k]["say"]) + (" A cup or box stands elsewhere in the room as a distractor; "
                                                "it is never seen together with the valued things.")
    tests = {"headline": "THE TEST, in a new room (patio), learning off: a bowl with an orange in it on one side, "
                         "a cup on the other. No apple anywhere, and the orange was never rewarded. Does it walk "
                         "to the bowl with the orange?",
             "orange_vs_cup": "Test (learning off): an orange on one side, a cup on the other. We never rewarded "
                              "the orange. Does it walk to the orange?",
             "orange_in_bowl_vs_orange_in_cup": "Test: an orange in a bowl vs an orange in a cup. Same orange in "
                                                "both, so only the container can decide.",
             "bowl_vs_cup": "Test: an empty bowl vs a cup.",
             "box_vs_cup": "Control test: the box and the cup were both in the rooms but never next to anything it "
                           "liked. It should approach neither.",
             "mat_vs_cup": "Test: a mat (never seen on this route, or seen under the bowl) vs a cup.",
             "apple_vs_cup": "Test: an apple vs a cup."}
    c.update(tests)
    return c


def record_walk(wiring, seed, variant, realism, params, brain_kw, route="journey", n_train=20):
    pal_names = WALK_NAMES + list(NEUTRAL)
    pal = [{**WALK, **NEUTRAL}[n][0] for n in pal_names]
    frames, ro = [], Arena(seed=99)
    cur = {"brain": None, "pl": -1, "i": 0, "di": 0.0, "ds": 0.0, "ate": 0, "v": None, "vt": -999}

    def values():
        return [round(walk_value(cur["brain"], ro, n), 4) for n in WALK_NAMES]

    def on_event(e):
        k = e["kind"]
        if k == "stage":
            cur["brain"] = e["brain"]
            cur["pl"] += 1
            return
        if k == "train":
            f = {"st": "train", "pl": cur["pl"], "p": [0, 0, 1.5708], "ob": [], "c": "s",
                 "im": rle_labels(e["img"], pal), "d": [round(e["dop"][0], 4), round(e["dop"][1], 4)],
                 "v": values(), "su": 0, "a": 0, "ti": e["i"], "tn": pal_names.index(e["name"]), "ts": int(e["sugar"] > 0)}
            frames.extend(dict(f) for _ in range(4))  # hold each photo for a moment
            return
        if k != "tick" or (e.get("test") and e["test"] not in REPLAY_TESTS):
            return
        cur["di"] = max(cur["di"], e["dop"][0])
        cur["ds"] = max(cur["ds"], e["dop"][1])
        cur["ate"] |= int(e["ate"])
        cur["i"] += 1
        if cur["i"] % REPLAY_EVERY:
            return
        if cur["i"] - cur["vt"] >= 6:
            cur["v"], cur["vt"] = values(), cur["i"]
        x, y, h = e["pose"]
        frames.append({"st": e["stage"], "pl": cur["pl"], "p": [round(x, 3), round(y, 3), round(h, 3)],
                       "ob": [[pal_names.index(n), round(ox, 3), round(oy, 3), r, inside]
                              for n, ox, oy, r, inside in e["objects"]],
                       "c": e["cmd"][0], "im": rle_labels(e["img"], pal), "d": [round(cur["di"], 4), round(cur["ds"], 4)],
                       "v": cur["v"], "su": e["sugar_total"], "a": cur["ate"]})
        cur.update(di=0.0, ds=0.0, ate=0)

    res = run_walk(wiring, seed, variant, on_event=on_event, realism=realism, params=params, brain_kw=brain_kw,
                   route=route, n_train=n_train)
    return frames, res, pal_names, pal


def walk_result_text(t):
    if t["first"] is None:
        return "Approached neither (kept searching)."
    name = t["target"] if t["first"] == "target" else t["other"]
    return "Walked to the " + name.replace("+", " with ").replace("bowl with orange", "orange in the bowl").replace(
        "cup with orange", "orange in the cup") + "."


def write_walk_replay(path, wiring, seed, variant, realism, params, brain_kw, route="journey", n_train=20):
    runs = []
    for lab, w in (("Self-reward ON", wiring), ("Feedback cut", control(wiring, "no_feedback"))):
        fr, res, pal_names, pal = record_walk(w, seed, variant, realism, params, brain_kw, route, n_train)
        runs.append({"label": lab, "frames": fr, "results": {k: walk_result_text(t) for k, t in res["tests"].items()}})
    stages = []
    for f in runs[0]["frames"] + runs[1]["frames"]:
        if f["st"] not in stages:
            stages.append(f["st"])
    aligned = [[], []]
    for s_ in stages:
        segs = [[f for f in r["frames"] if f["st"] == s_] for r in runs]
        L = max(len(x) for x in segs)
        for k, seg in enumerate(segs):
            if seg:
                aligned[k] += seg + [dict(seg[-1], hold=1) for _ in range(L - len(seg))]
    step = max(1, int(np.ceil(len(aligned[0]) / MAX_FRAMES)))
    for k, r in enumerate(runs):
        r["frames"] = aligned[k][::step]
    allv = [x for r in runs for f in r["frames"] for x in f["v"]]
    alld = [x for r in runs for f in r["frames"] for x in f["d"]]
    data = {"names": WALK_NAMES, "colours": [[int(round(c * 255)) for c in WALK[n][0]] for n in WALK_NAMES],
            "objNames": pal_names, "objColours": [[int(round(c * 255)) for c in col] for col in pal],
            "W": 96, "H": 24, "seed": seed, "variant": variant, "wiring": wiring.source, "half": WALK_HALF,
            "objR": 0.1, "vmax": round(max(allv) * 1.1 + 1e-6, 4), "dmax": round(max(alld) * 1.1 + 1e-6, 4),
            "thr": round(0.1 * max(max(allv), 1e-6), 4), "thrNote": "10% of the largest value in the replay",
            "titles": WALK_TITLES,
            "captions": walk_captions(variant, route), "testStages": ["headline"], "runs": runs}
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.replace("/*__DATA__*/null", blob)
    html = html.replace("<h1>A free-roaming robot dog that rewards itself</h1>",
                        "<h1>A robot dog that walks through rooms and teaches itself what is good</h1>")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return len(html), len(runs[0]["frames"])


# =============================================================================== main
def main_walk(a, wiring, realism):
    params = walk_loop_params()
    if a.learn_every:
        params = replace(params, learn_every=a.learn_every)
    if a.wander:
        params = replace(params, wander=True)
    t0 = time.time()
    print(f"wiring: {wiring.source}; realism: {'NOISY' if a.noisy else 'default'}; route: {ROUTES[a.route]}; "
          f"reward training photos: {a.n_train}")
    print(f"loop: {params}")
    print("mean value of each object seen alone at 0.5 m, after each stage; tests with learning off, random sides")
    results, first = {}, True
    for variant in a.variants.split(","):
        for lab, w in (("self-reward", wiring), ("no_feedback", control(wiring, "no_feedback"))):
            runs = [run_walk(w, s, variant, realism=realism, params=params, route=a.route, n_train=a.n_train)
                    for s in range(a.seeds)]
            results[(variant, lab)] = runs
            summarise_walk(f"{variant} {lab}", runs, show_head=first)
            first = False
    print(f"({time.time() - t0:.0f} s)")
    if a.replay:
        v = a.replay_variant or a.variants.split(",")[0]
        size, nf = write_walk_replay(a.out, wiring, 0, v, realism, params, None, a.route, a.n_train)
        print(f"wrote {a.out} ({size / 1e6:.2f} MB, {nf} frames per panel, variant {v}, seed 0)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--story", choices=("walk", "roam"), default="walk",
                    help="walk (default): reward training, then rooms the dog walks through, then the orange-in-a-"
                         "bowl test; roam: the earlier apple/bowl/card arena story")
    ap.add_argument("--route", default="journey", choices=list(ROUTES), help="walk story: which rooms")
    ap.add_argument("--n-train", type=int, default=20, help="walk story: number of rewarded apple photos")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--real", action="store_true", help="use self_reward.real_wiring()")
    ap.add_argument("--noisy", action="store_true", help="pessimistic realism knobs (NOISY)")
    ap.add_argument("--learn-every", type=int, default=None,
                    help="learn on every k-th non-empty frame (default: learn when the centre view changes)")
    ap.add_argument("--learn", choices=("sequence", "together"), default="sequence",
                    help="sequence: brain.step(centre third); together: brain.see([L, C, R])")
    ap.add_argument("--layout", choices=("tuned", "loose"), default="tuned",
                    help="tuned: pair laid out for the left search turn; loose: random arrangement per seed")
    ap.add_argument("--search", choices=("left", "right", "random"), default=None,
                    help="search-turn direction (default: left for tuned, random per put-down for loose)")
    ap.add_argument("--wander", action="store_true", help="random short walks while searching")
    ap.add_argument("--variants", default="natural,strict",
                    help="walk story: natural (default; eating fruit gives sugar) and/or strict (sugar only in "
                         "reward training)")
    ap.add_argument("--replay", dest="replay", action="store_true", default=True)
    ap.add_argument("--no-replay", dest="replay", action="store_false")
    ap.add_argument("--replay-variant", default=None, help="default: the first of --variants")
    ap.add_argument("--out", default="roam_replay.html")
    a = ap.parse_args()

    if a.real:
        try:
            from self_reward import real_wiring
            wiring = real_wiring()
            assert isinstance(wiring, MBWiring)
        except Exception as e:
            raise SystemExit(f"--real failed: could not build real wiring via real_wiring(): {e!r}\n"
                             "(flybrain_data lives in kit/.venv and needs the downloaded FlyWire data). "
                             "Run without --real to use the synthetic wiring.")
    else:
        wiring = synthetic_wiring()
    realism = NOISY if a.noisy else DEFAULT
    if a.story == "walk":
        return main_walk(a, wiring, realism)
    params = LoopParams()
    if a.learn_every:  # learn on every k-th non-empty frame instead of on view changes
        params = replace(params, learn_on="every", learn_every=a.learn_every)
    if a.wander:
        params = replace(params, wander=True)
    params = replace(params, learn_mode=a.learn,
                     search_dir=a.search or ("random" if a.layout == "loose" else "left"))

    t0 = time.time()
    print(f"wiring: {wiring.source}; realism: {'NOISY' if a.noisy else 'default'} {realism}")
    print(f"loop: {params}; layout: {a.layout}")
    print("mean value of each object seen alone at 0.5 m (centre third), at the end of each stage")
    results = {}
    first = True
    for variant in a.variants.split(","):
        for lab, w in (("self-reward", wiring), ("no_feedback", control(wiring, "no_feedback"))):
            runs = [run_roam(w, s, variant, realism=realism, params=params, brain_kw=BRAIN_KW, layout=a.layout)
                    for s in range(a.seeds)]
            results[(variant, lab)] = runs
            summarise(f"{variant} {lab}", runs, show_head=first)
            first = False
    print(f"({time.time() - t0:.0f} s)")

    if a.replay:
        def score(v):
            rs = results.get((v, "self-reward"))
            return -1 if rs is None else sum(r["tests"]["card_test"]["reached"] for r in rs)
        v = a.replay_variant or max(a.variants.split(","), key=score)
        size, nf = write_replay(a.out, wiring, 0, v, realism, params, BRAIN_KW, a.layout)
        print(f"wrote {a.out} ({size / 1e6:.2f} MB, {nf} frames per panel, variant {v}, seed 0)")




if __name__ == "__main__":
    main()


# =============================================================================== real dog
# Running on the real dog: brain_loop(body, brain, features_fn, n_ticks, sugar=...) is unchanged.
#   class RealBody(Body):
#       frame()   grab a camera frame (live_demo.make_source(...).read()), BGR -> RGB float 0..1
#       send(cmd) live_demo.BittleRobot(port=...).send(cmd)   (forward / left / right / stop)
#       ate()     True once per key press (the human gives sugar), or once when the apple's colour
#                 fills the centre third (live_demo extract()["fill"][1] > ~0.8 with an apple-hue max)
#   features_fn = lambda f: (lambda ex: (ex["feats"], ex["fill"]))(live_demo.extract(bgr(f), FeatureParams()))
# Between stages: rearrange the objects, pick the dog up, call brain.end_episode(), put it down, rerun.
# Timing: one loop tick = one command; with gaits that keep running (Bittle skills), keep the tick at the
# turn granularity used here (~10 deg per "left", ~6 cm per "forward") or rescale lost_ticks/ior_ticks.
