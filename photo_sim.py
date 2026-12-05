"""Photo-sprite camera + pretrained eyes for the roam_sim walk story.

The toy camera (24x96 strip of flat coloured discs, hue-histogram parts) is replaced by:
  camera   320x240 first-person image: textured floor (photo / procedural) and walls per room, rendered by
           ray casting from the dog's pose; objects are real-photo cut-outs (apple, orange, cup, lemon, muffin,
           croissant; Wikimedia Commons, see assets/sprites/SOURCES.tsv) or shaded procedural sprites (bowl,
           box, mat), placed by bearing and distance (pinhole, 70 deg FOV, camera 0.2 m high), far to near,
           fruit sitting IN the bowl (bowl front wall drawn over it), soft contact shadows, brightness jitter
           and pixel noise.
  eyes     no ground truth: eyes.Proposer background subtraction against the EMPTY-room render at the same
           pose (the sim's stand-in for "key b") -> masked crops -> eyes.Eyes.embed (frozen MobileNetV3-Small)
           -> Eyes.to_pn (fixed map onto the 685 PNs) -> one part per mask, in walk_parts' format.
           --gt-masks: masks from the renderer's label image instead (diagnostic only).
  brain    SelfRewardBrain on the real FlyWire wiring with feat_to_pn = arange(685), sparse kc_pn (as live_demo).
  story    run_photo_walk(): same JOURNEY / ROUTES / WALK_TESTS / brain_loop / WALK_PARAMS as roam_sim.run_walk,
           with PhotoBody (SimBody subclass: same physics, eating, walls) and PhotoEyes as features_fn.

    python3 photo_sim.py --prepare-assets          # once: copy cut-outs + make procedural sprites
    python3 photo_sim.py --seeds 2 --route journey --show-frames DIR
"""
from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import roam_sim as RS
from roam_sim import (JOURNEY, ROOM_OFFSET, ROUTES, TEST_ROOM, WALK, WALK_FOODS, WALK_HALF, WALK_TESTS,
                      DEFAULT, LoopStats, SimBody, brain_loop, walk_loop_params)
from self_reward import SelfRewardBrain, control

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets" / "sprites"
SRC = Path("/private/tmp/claude-501/s/456954530090/scratchpad/eyes_test")

W, H = 320, 240
FOV = np.deg2rad(70)
F = (W / 2) / np.tan(FOV / 2)
CX, CY = W / 2, 0.38 * H          # horizon above centre (shifted principal point): more floor in view
CAM_H = 0.20                      # camera height (m)

# ------------------------------------------------------------------------------------------ assets
PHOTO = {  # name: (cut-out in eyes_test/cutouts, raw source file, x-crop fraction or None)
    "apple": ("apple_0.png", "apple_0.jpg", None), "orange": ("orange_0.png", "orange_0.jpg", None),
    "cup": ("cup_3.png", "cup_b7.jpg", None), "lemon": ("lemon_1.png", "lemon_b1.jpg", (0.0, 0.5)),
    "muffin": ("muffin_3.png", "muffin_0.jpg", None), "croissant": ("croissant_0.png", "croissant_0.jpg", None),
}
FLOOR_PHOTO = {"wood_a": "background_0.jpg", "wood_b": "background_1.jpg"}
PROCEDURAL = ("bowl", "bowl_front", "box", "mat", "floor_tile", "floor_concrete", "wall")
HEIGHT = {"apple": 0.13, "orange": 0.13, "lemon": 0.10, "cup": 0.17, "muffin": 0.10, "croissant": 0.07,
          "bowl": 0.12, "box": 0.20}
SHADOW = 0.25  # contact-shadow depth (deeper shadows join the object mask)
INNER = {"bowl": 0.05, "cup": 0.12}  # height a thing sitting in this container rests at
FLAT = ("mat",)


def _trim(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 10)
    return rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _noise(shape, scale, g, oct_=3):
    out = np.zeros(shape, np.float32)
    for i in range(oct_):
        s = max(2, int(shape[0] / (scale * 2 ** -i)))
        n = g.normal(0, 1, (s, max(2, int(s * shape[1] / shape[0])))).astype(np.float32)
        out += cv2.resize(n, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC) * 0.5 ** i
    return out / out.std()


def prepare_assets():
    ASSETS.mkdir(parents=True, exist_ok=True)
    lic = {}
    for f in ("SOURCES.tsv", "SOURCES2.tsv"):
        for row in csv.reader(open(SRC / "raw" / f), delimiter="\t"):
            if len(row) >= 3 and row[0] != "file":
                lic[row[0]] = (row[1], row[2])
    rows = [("sprite", "kind", "source", "licence")]
    for name, (cut, raw, xc) in PHOTO.items():
        im = cv2.imread(str(SRC / "cutouts" / cut), -1)
        if xc:
            im = im[:, int(xc[0] * im.shape[1]):int(xc[1] * im.shape[1])]
        im = _trim(im)
        s = 256 / max(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im
        cv2.imwrite(str(ASSETS / f"{name}.png"), im)
        rows.append((f"{name}.png", f"photo cut-out ({raw}, GrabCut)", *lic[raw]))
    for name, raw in FLOOR_PHOTO.items():
        cv2.imwrite(str(ASSETS / f"{name}.jpg"), cv2.imread(str(SRC / "raw" / raw)))
        rows.append((f"{name}.jpg", f"photo floor texture ({raw})", *lic[raw]))
    g = np.random.default_rng(1)
    # bowl: red glazed ceramic, seen from ~15 deg above; bowl_front = the part that hides what is inside
    bw, bh, rcy, ra, rb = 360, 150, 30, 176, 28
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    nx = (xx - bw / 2) / ra
    rim = nx ** 2 + ((yy - rcy) / rb) ** 2 <= 1
    body = (yy >= rcy) & (nx ** 2 + ((yy - rcy) / (bh - rcy - 12)) ** 2 <= 1)
    foot = (np.abs(xx - bw / 2) < 60) & (yy >= bh - 16)
    m = rim | body | foot
    base = np.array([0.62, 0.30, 0.08], np.float32)  # BGR: blue glazed ceramic (white rim, white band)
    shade = (0.55 + 0.45 * np.sqrt(np.clip(1 - nx ** 2, 0, 1))) * (1 - 0.35 * (yy - rcy).clip(0) / bh)
    img = base * shade[..., None]
    img += 0.35 * np.exp(-((nx + 0.45) ** 2 / 0.01 + ((yy - 70) / 40) ** 2))[..., None]  # highlight
    inner = nx ** 2 + ((yy - rcy) / rb) ** 2 <= 0.88
    t = ((yy - (rcy - rb)) / (2 * rb)).clip(0, 1)
    img[inner] = (base * (0.85 - 0.5 * t[..., None]))[inner]
    ring = rim & ~inner
    img[ring] = np.array([0.92, 0.93, 0.94], np.float32)  # white rim
    band = body & (np.abs(yy - 75) < 6) & ~inner
    img[band] = (np.array([0.92, 0.92, 0.92], np.float32) * shade[..., None])[band]
    img *= (1 + 0.04 * _noise((bh, bw), 20, g))[..., None]
    img[foot & ~body] = base * 0.4
    a = (m * 255).astype(np.uint8)
    cv2.imwrite(str(ASSETS / "bowl.png"), np.dstack([(img.clip(0, 1) * 255).astype(np.uint8), a]))
    lower_arc = rcy + rb * np.sqrt(np.clip(1 - nx ** 2, 0, 1)) - 5
    front = m & (yy >= lower_arc)
    cv2.imwrite(str(ASSETS / "bowl_front.png"),
                np.dstack([(img.clip(0, 1) * 255).astype(np.uint8), (front * 255).astype(np.uint8)]))
    # box: cardboard, top face visible, packing tape
    bw, bh, top = 200, 220, 40
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    card = np.array([0.36, 0.53, 0.70], np.float32)  # BGR
    fib = 1 + 0.06 * _noise((bh, bw), 30, g) + 0.03 * g.normal(0, 1, (bh, bw)).astype(np.float32)
    img = card * fib[..., None] * 0.82
    inset = 18 * (1 - yy / top)
    topm = (yy < top) & (xx >= inset) & (xx <= bw - 1 - inset)
    img[topm] = (card * 1.05 * fib[..., None])[topm]
    tape = (np.abs(xx - bw / 2) < 14) & ((yy < top) | (yy < top + 60))
    img[tape & (topm | (yy >= top))] = np.array([0.55, 0.68, 0.78], np.float32)
    img[(yy >= top) & (yy < top + 3)] *= 0.6
    cv2.putText(img, "THIS SIDE UP", (30, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0.1, 0.1, 0.12), 2)
    cv2.arrowedLine(img, (100, 205), (100, 182), (0.1, 0.1, 0.12), 3, tipLength=0.4)
    a = ((topm | (yy >= top)) * 255).astype(np.uint8)
    cv2.imwrite(str(ASSETS / "box.png"), np.dstack([(img.clip(0, 1) * 255).astype(np.uint8), a]))
    # mat: blue woven rug with a border (texture, laid on the floor plane)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    weave = 0.08 * np.sin(xx * 1.6) * np.sin(yy * 1.6) + 0.05 * g.normal(0, 1, (n, n))
    img = np.array([0.62, 0.30, 0.12], np.float32) * (1 + weave)[..., None]
    b = np.minimum(np.minimum(xx, n - 1 - xx), np.minimum(yy, n - 1 - yy))
    img[(b > 12) & (b < 22)] = np.array([0.80, 0.80, 0.85])
    img[b < 6] = np.array([0.35, 0.15, 0.05])
    cv2.imwrite(str(ASSETS / "mat.png"), (img.clip(0, 1) * 255).astype(np.uint8))
    # floors: white/grey tiles with grout; concrete
    n = 512
    yy, xx = np.mgrid[0:n, 0:n]
    chk = ((xx // 128 + yy // 128) % 2).astype(np.float32)
    img = (0.86 - 0.12 * chk + 0.02 * _noise((n, n), 40, g))[..., None] * np.array([0.95, 0.97, 1.0])
    img[(xx % 128 < 3) | (yy % 128 < 3)] = 0.55
    cv2.imwrite(str(ASSETS / "floor_tile.png"), (img.clip(0, 1) * 255).astype(np.uint8))
    img = (0.55 + 0.06 * _noise((n, n), 60, g) + 0.03 * g.normal(0, 1, (n, n)))[..., None] * np.array([1, 1, 1.02])
    cv2.imwrite(str(ASSETS / "floor_concrete.png"), (img.clip(0, 1) * 255).astype(np.uint8))
    # wall: neutral plaster (tinted per room at render time), skirting board at the bottom
    img = (0.9 + 0.03 * _noise((256, 512), 50, g))[..., None] * np.ones(3)
    img[-8:] = 0.45  # rows = 2.56 m .. 0 m: last 8 rows = 0-8 cm skirting
    cv2.imwrite(str(ASSETS / "wall.png"), (img.clip(0, 1) * 255).astype(np.uint8))
    for p in PROCEDURAL:
        rows.append((f"{p}.png", "procedural (cv2, photo_sim.prepare_assets)", "-", "generated"))
    with open(ASSETS / "SOURCES.tsv", "w") as f:
        f.write("\n".join("\t".join(r) for r in rows) + "\n")
    print(f"assets -> {ASSETS}")


_CACHE = {}


def sprite(name):
    im = cv2.imread(str(ASSETS / f"{name}.png"), -1) if f"s:{name}" not in _CACHE else None
    if im is not None:
        _CACHE[f"s:{name}"] = np.dstack([im[..., [2, 1, 0]], im[..., 3]]).astype(np.float32) / 255
    return _CACHE[f"s:{name}"]


def texture(name):
    k = f"t:{name}"
    if k not in _CACHE:
        p = ASSETS / (f"{name}.jpg" if (ASSETS / f"{name}.jpg").exists() else f"{name}.png")
        im = cv2.imread(str(p))
        if im is None:
            raise SystemExit(f"missing {p}: run python3 photo_sim.py --prepare-assets")
        im = im[..., ::-1].astype(np.float32) / 255
        _CACHE[k] = (np.ascontiguousarray(im), cv2.GaussianBlur(im, (0, 0), 3))
    return _CACHE[k]


# ------------------------------------------------------------------------------------------ rooms
ROOMS = {  # floor texture, floor size per texture (m), wall tint, light
    "kitchen": dict(floor="floor_tile", fm=1.0, wall=(1.0, 0.95, 0.80), light=1.0),
    "living_room": dict(floor="wood_a", fm=0.6, wall=(0.80, 0.86, 0.95), light=0.95),
    "workshop": dict(floor="floor_concrete", fm=2.0, wall=(0.78, 0.78, 0.74), light=0.9),
    "patio": dict(floor="wood_b", fm=0.6, wall=(0.98, 0.98, 0.96), light=1.05),
}
_XC = ((np.arange(W) + 0.5 - CX) / F).astype(np.float32)
_YC = ((np.arange(H) + 0.5 - CY) / F).astype(np.float32)


def render_background(pose, room, flat=(), shadows=()):
    """Floor + walls (+ flat things on the floor: mat, and contact shadows). -> (H, W, 3) float, label (H, W)"""
    st = ROOMS[room] if isinstance(room, str) else room
    x, y, h = pose
    fx, fy, rx, ry = np.cos(h), np.sin(h), np.sin(h), -np.cos(h)
    dx, dy = fx + _XC * rx, fy + _XC * ry                       # per-column ray (forward component 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dx > 0, (WALK_HALF - x) / dx, np.where(dx < 0, (-WALK_HALF - x) / dx, np.inf))
        ty = np.where(dy > 0, (WALK_HALF - y) / dy, np.where(dy < 0, (-WALK_HALF - y) / dy, np.inf))
    zw = np.minimum(tx, ty).astype(np.float32)
    wall_id = np.where(tx < ty, np.where(dx > 0, 0, 2), np.where(dy > 0, 1, 3))
    s = np.where(tx < ty, y + zw * dy, x + zw * dx) + wall_id * 4.0
    hgt = CAM_H - _YC[:, None] * zw[None, :]                      # wall height seen at each pixel
    wt = texture("wall")[0]
    mx = np.broadcast_to((s * 100) % wt.shape[1], (H, W)).astype(np.float32)
    my = np.clip((2.56 - hgt) * 100, 0, wt.shape[0] - 1).astype(np.float32)
    wall = cv2.remap(wt, mx, my, cv2.INTER_LINEAR) * np.array(st["wall"], np.float32)
    wall *= np.array([1.0, 0.9, 0.96, 0.86], np.float32)[wall_id][None, :, None]
    img = wall
    lab = np.zeros((H, W), np.int16)
    rows = _YC > 1e-3
    yc = _YC[rows][:, None]
    zf = CAM_H / yc * np.ones((1, W), np.float32)
    floor = zf < zw[None, :]
    lat = _XC[None, :] * zf
    X, Y = x + zf * fx + lat * rx, y + zf * fy + lat * ry
    tex, far = texture(st["floor"])
    ppm = tex.shape[1] / st["fm"]
    mx, my = (X * ppm).astype(np.float32), (Y * ppm).astype(np.float32)
    near_c = cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    far_c = cv2.remap(far, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    wgt = np.clip((zf - 0.8) / 1.5, 0, 1)[..., None]
    fl = near_c * (1 - wgt) + far_c * wgt
    flab = np.zeros(zf.shape, np.int16)
    for (lid, ox, oy, r) in flat:  # mat: square rug of side 2r
        u, v = (X - ox + r) / (2 * r), (Y - oy + r) / (2 * r)
        inm = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
        if inm.any():
            mt = texture("mat")[0]
            c = cv2.remap(mt, (u * mt.shape[1]).astype(np.float32), (v * mt.shape[0]).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            fl[inm] = c[inm]
            flab[inm] = lid
    for (ox, oy, r) in shadows:
        d2 = (X - ox) ** 2 + (Y - oy) ** 2
        fl *= (1 - SHADOW * np.exp(-d2 / (2 * (0.75 * r) ** 2)))[..., None]
    fl *= (1 - 0.12 * np.clip(zf / 3, 0, 1))[..., None]
    sub = img[rows]
    sub[floor] = fl[floor]
    img[rows] = sub
    lsub = lab[rows]
    lsub[floor] = flab[floor]
    lab[rows] = lsub
    return img * st["light"], lab


def _paste(img, lab, spr, u, bottom, hpx, lid, light):
    hpx = int(round(hpx))
    wpx = int(round(hpx * spr.shape[1] / spr.shape[0]))
    if hpx < 2 or wpx < 2 or hpx > 4 * H:
        return
    x0, y0 = int(round(u - wpx / 2)), int(round(bottom - hpx))
    a0, b0, a1, b1 = max(0, x0), max(0, y0), min(W, x0 + wpx), min(H, y0 + hpx)
    if a0 >= a1 or b0 >= b1:
        return
    s = cv2.resize(spr, (wpx, hpx), interpolation=cv2.INTER_AREA if hpx < spr.shape[0] else cv2.INTER_LINEAR)
    s = s[b0 - y0:b1 - y0, a0 - x0:a1 - x0]
    al = s[..., 3:4]
    img[b0:b1, a0:a1] = img[b0:b1, a0:a1] * (1 - al) + s[..., :3] * light * al
    if lid:
        lab[b0:b1, a0:a1][al[..., 0] > 0.5] = lid


def nesting(objs):
    """objs [(name, x, y, r)] -> container index (smallest larger object containing it) or None, per object"""
    out = []
    for i, (n, x, y, r) in enumerate(objs):
        c = [j for j, (m, xx, yy, rr) in enumerate(objs) if j != i and rr > r and np.hypot(xx - x, yy - y) < rr - r + 1e-6]
        out.append(min(c, key=lambda j: objs[j][3]) if c else None)
    return out


def render_scene(objs, pose, room, rng=None, noise=0.03, jitter=0.05):
    """objs [(name, x, y, r)] in sim coordinates. -> (img uint8 RGB, empty-room uint8 RGB at same pose,
    label image (object index + 1, 0 = background))"""
    x, y, h = pose
    cont = nesting(objs)
    flat = [(i + 1, o[1], o[2], o[3]) for i, o in enumerate(objs) if o[0] in FLAT]
    up = [i for i, o in enumerate(objs) if o[0] not in FLAT]
    top = [i for i in up if cont[i] is None or objs[cont[i]][0] in FLAT]
    img, lab = render_background(pose, room, flat, [(objs[i][1], objs[i][2], objs[i][3]) for i in top])
    light = ROOMS[room]["light"] if isinstance(room, str) else 1.0
    fx, fy = np.cos(h), np.sin(h)

    def proj(o):
        rx, ry = o[1] - x, o[2] - y
        z = rx * fx + ry * fy
        lat = rx * np.sin(h) - ry * np.cos(h)
        return z, CX + F * lat / max(z, 1e-3)

    order = sorted(top, key=lambda i: -proj(objs[i])[0])
    for i in order:
        z, u = proj(objs[i])
        if z < 0.05:
            continue
        n = objs[i][0]
        _paste(img, lab, sprite(n), u, CY + F * CAM_H / z, F * HEIGHT[n] / z, i + 1, light)
        for j in [j for j in up if cont[j] == i]:
            nj = objs[j][0]
            base = INNER.get(n, HEIGHT[n])
            _paste(img, lab, sprite(nj), u, CY + F * (CAM_H - base) / z, F * HEIGHT[nj] / z, j + 1, light)
        if n == "bowl" and any(cont[j] == i for j in up):
            _paste(img, lab, sprite("bowl_front"), u, CY + F * CAM_H / z, F * HEIGHT[n] / z, i + 1, light)
    empty, _ = render_background(pose, room)
    if rng is not None:
        img = img * (1 + rng.uniform(-jitter, jitter)) + rng.normal(0, noise, img.shape).astype(np.float32)
    q = lambda a: (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return q(img), q(empty), lab


# ------------------------------------------------------------------------------------------ body + eyes
class PhotoBody(SimBody):
    """SimBody (same physics, walls, eating, truth) whose camera is the photo-sprite renderer."""

    def __init__(self, *a, room="kitchen", **kw):
        super().__init__(*a, **kw)
        self.room = room
        self.cam_rng = np.random.default_rng(self.rng.integers(1 << 30))
        self.last_empty = self.last_lab = self.last_names = None
        self.render_ms = 0.0

    def frame(self):
        t = time.perf_counter()
        a = self.arena
        objs = [(o.name, o.x, o.y, o.r) for o in a.objects]
        img, empty, lab = render_scene(objs, (a.x, a.y, a.heading), self.room, self.cam_rng,
                                       self.rz.cam_noise, self.rz.jitter)
        self.last_empty, self.last_lab, self.last_names = empty, lab, [o[0] for o in objs]
        self.render_ms += (time.perf_counter() - t) * 1e3
        return img.astype(np.float32) / 255


def split_blob(rgb, p, min_frac=0.12, min_px=40, sep_thr=3.0, min_chroma=14):
    """Nested things (fruit in a bowl) come out of background subtraction as ONE blob. Split it by colour:
    2-means on the CHROMA (Lab a, b) of the blob's coloured pixels (white / grey / black rims, handles and
    shading do not split a thing; they join the nearest coloured cluster); accept when the clusters are well
    separated (centre distance / pooled spread > sep_thr) and each holds >= min_frac of the coloured pixels
    (and min_px); each cluster's largest connected piece (closed, holes filled) becomes its own proposal. Image only, no ground truth."""
    from eyes import _box_crop, _fill_holes, masked_crop
    x0, y0, bw, bh = p["crop_box"]
    m = p["mask"]
    crop = rgb[y0:y0 + bh, x0:x0 + bw]
    n = int(m.sum())
    if n < 2 * min_px:
        return [p]
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
    ab = lab[..., 1:] - 128.0
    chroma = np.hypot(ab[..., 0], ab[..., 1])
    col = m & (chroma >= min_chroma)            # coloured pixels decide; white / grey / black ones follow
    if col.sum() < 2 * min_px:
        return [p]
    px = ab[col]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(0)  # deterministic split
    _, lb, cen = cv2.kmeans(px, 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    lb = lb.ravel()
    sizes = np.bincount(lb, minlength=2)
    spread = np.sqrt(np.mean([((px[lb == j] - cen[j]) ** 2).sum(1).mean() for j in range(2)]))
    p["sep"] = float(np.linalg.norm(cen[0] - cen[1]) / max(spread, 1e-6))
    if sizes.min() < max(min_px, min_frac * col.sum()) or p["sep"] < sep_thr:
        return [p]
    # neutral pixels join the nearest coloured cluster
    seed = np.zeros(m.shape, np.int32)
    seed[col] = lb + 1
    _, near = cv2.distanceTransformWithLabels((seed == 0).astype(np.uint8), cv2.DIST_L2, 3,
                                              labelType=cv2.DIST_LABEL_PIXEL)
    ys0, xs0 = np.nonzero(seed == 0)
    lut = np.zeros(near.max() + 1, np.int32)
    zy, zx = np.nonzero(seed > 0)
    lut[near[zy, zx]] = seed[zy, zx]
    full_lab = lut[near]
    full_lab[~m] = 0
    out = []
    H_, W_ = rgb.shape[:2]
    for j in range(2):
        cm = (full_lab == j + 1).astype(np.uint8)
        cm = cv2.morphologyEx(cm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nn, cl, st, _ = cv2.connectedComponentsWithStats(cm, connectivity=8)
        if nn < 2:
            return [p]
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cm = cv2.morphologyEx((cl == k).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        cm, _ = _fill_holes(cm)
        cm &= m
        if cm.sum() < max(min_px, min_frac * n):
            return [p]
        ys, xs = np.nonzero(cm)
        box = (x0 + int(xs.min()), y0 + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        full = np.zeros((H_, W_), np.uint8)
        full[y0:y0 + bh, x0:x0 + bw] = cm
        cs, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c2, cb2 = _box_crop(rgb, box, 0.08)
        m2 = full[cb2[1]:cb2[1] + cb2[3], cb2[0]:cb2[0] + cb2[2]].astype(bool)
        out.append({"box": box, "crop": masked_crop(c2, m2), "crop_raw": c2, "crop_box": cb2, "mask": m2, "contour": cs, "area_frac": p["area_frac"] * cm.sum() / n,
                    "cxn": (x0 + xs.mean()) / W_, "split_of": p["box"]})
    return out


N_HUE, N_SAT, N_VAL, N_GREY = 24, 3, 2, 4
N_COLOR = N_HUE * N_SAT * N_VAL + N_GREY + 2


def color_code(crop_rgb, mask):
    """Colour/texture descriptor of the masked pixels (size-normalised, so distance-invariant by construction):
    hue (24) x saturation (3) x brightness (2) histogram of coloured pixels + 4 brightness bins for grey pixels, Hellinger
    (sqrt); + 2 small texture stats (L std, edge density). Unit norm."""
    m = mask.astype(bool)
    if m.sum() < 4:
        return np.zeros(N_COLOR, np.float32)
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV_FULL)[m].astype(np.float32)
    h, s_, v = hsv[:, 0] / 256.0, hsv[:, 1] / 255.0, hsv[:, 2] / 255.0
    col = (s_ > 0.2) & (v > 0.15)
    nc = N_HUE * N_SAT * N_VAL
    hist = np.zeros(nc + N_GREY, np.float32)
    hb = (h[col] * N_HUE).astype(int) % N_HUE
    sb = np.minimum(((s_[col] - 0.2) / 0.8 * N_SAT).astype(int), N_SAT - 1)
    vb = (v[col] > 0.55).astype(int)
    np.add.at(hist, (hb * N_SAT + sb) * N_VAL + vb, 1.0)
    np.add.at(hist, nc + np.minimum((v[~col] * N_GREY).astype(int), N_GREY - 1), 1.0)
    hist = np.sqrt(hist / hist.sum())  # not centred: a shared offset would give every code the same KCs
    L = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)[..., 0]
    edges = cv2.Canny(L, 60, 140) > 0
    tex = np.array([L[m].std() / 64.0, edges[m].mean() * 4.0], np.float32) * 0.3
    c = np.concatenate([hist, tex])
    return c / max(np.linalg.norm(c), 1e-9)


class HybridMap:
    """Mask descriptor -> PN drive for the REAL camera path (live_demo.EyesFront / real_body.PretrainedEyes):
    same fixed projection as PhotoEyes(desc=...). Usage inside EyesFront.__call__, after
    `props, fg = self.prop(rgb, ...)` and `Z = self.eyes.embed(...)`:
        props = [q for p in props for q in photo_sim.split_blob(rgb, p)]   # (before embed) nested split
        X = self.hybrid(props, Z)                                         # instead of self.eyes.to_pn(Z)
    with self.hybrid = photo_sim.HybridMap(self.eyes, desc="hybrid")."""

    def __init__(self, eyes, desc="hybrid", w_color=0.85):
        self.pe = PhotoEyes.__new__(PhotoEyes)
        self.pe.eyes, self.pe.P, self.pe.desc, self.pe.w_color = eyes, eyes.P, desc, w_color
        g = np.random.default_rng(1)
        Rc = g.choice([-1.0, 0.0, 0.0, 0.0, 1.0], size=(eyes.P, N_COLOR + eyes.d))
        self.pe.Rc = (Rc / np.sqrt(np.maximum((Rc != 0).sum(1, keepdims=True), 1))).astype(np.float32)

    def __call__(self, props, Z):
        if not len(props):
            return np.zeros((0, self.pe.P))
        C = np.array([color_code(p["crop_raw"], p["mask"]) for p in props])
        if self.pe.desc == "color":
            return self.pe._project(np.hstack([C, np.zeros((len(C), self.pe.eyes.d))]))
        U = self.pe.eyes.standardise(Z)
        un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
        return self.pe._project(np.hstack([self.pe.w_color * C, (1 - self.pe.w_color) * un]))


class PhotoEyes:
    """features_fn for brain_loop: (feats per third, fills per third, parts). Parts as roam_sim.walk_parts:
    x (PN vector, scaled to sum 1: the brain's top-k KC code ignores scale), thirds, third, size, x0, x1, cx,
    bin (appearance id from online clustering of the embedding: used only by switch_ends)."""

    def __init__(self, size=160, k=5, gt=False, tol=18, ref="none", split=True, top_frac=0.05, desc="hybrid",
                 w_color=0.85):
        from eyes import Eyes, Proposer
        self.eyes = Eyes(size=size, top_frac=top_frac)
        self.ref_mode, self.split, self.desc, self.w_color = ref, split, desc, w_color
        g = np.random.default_rng(1)  # fixed sparse random projections onto the PNs (never learned)
        Rc = g.choice([-1.0, 0.0, 0.0, 0.0, 1.0], size=(self.eyes.P, N_COLOR + self.eyes.d))
        self.Rc = (Rc / np.sqrt(np.maximum((Rc != 0).sum(1, keepdims=True), 1))).astype(np.float32)
        self.prop = Proposer(res=(W, H), tol=tol, min_frac=0.0015, max_frac=0.95, k=k, pad=0.08, smooth=0)
        self.gt, self.k = gt, k
        self.P = self.eyes.P
        self.protos = []
        self.ms, self.n = 0.0, 0
        self.last = None

    def _gt_props(self, rgb, lab):
        from eyes import _box_crop, masked_crop
        out = []
        for lid in np.unique(lab[lab > 0]):
            m = lab == lid
            if m.sum() < 0.0015 * m.size:
                continue
            ys, xs = np.nonzero(m)
            box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            crop, (x0, y0, bw, bh) = _box_crop(rgb, box, 0.08)
            mm = m[y0:y0 + bh, x0:x0 + bw]
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out.append({"box": box, "crop": masked_crop(crop, mm), "crop_raw": crop, "mask": mm, "contour": cs, "area_frac": m.mean(),
                        "cxn": xs.mean() / W, "fg": m})
        out.sort(key=lambda p: -p["area_frac"])
        return out[:self.k]

    def _project(self, Y):
        if not len(Y):
            return np.zeros((0, self.P))
        y = np.maximum(Y @ self.Rc.T, 0.0)
        k = max(1, int(self.eyes.top_frac * self.P))
        thr = np.partition(y, -k, axis=1)[:, -k][:, None]
        y = np.where(y >= thr, y, 0.0)
        return y / np.maximum(y.max(1, keepdims=True), 1e-9)

    @staticmethod
    def _name(body, p):
        """display only (never used by the loop): the sim object most of the part's box shows"""
        lab = getattr(body, "last_lab", None)
        if lab is None or not body.last_names:
            return None
        bx, by, bw, bh = p["box"]
        v = lab[by:by + bh, bx:bx + bw]
        v = v[v > 0]
        return body.last_names[int(np.bincount(v).argmax()) - 1] if v.size else None

    def _bin(self, u):
        u = u / max(np.linalg.norm(u), 1e-9)
        if self.protos:
            c = np.array(self.protos) @ u
            j = int(np.argmax(c))
            if c[j] > 0.6:
                return j
        self.protos.append(u)
        return len(self.protos) - 1

    def describe(self, rgb, empty=None, lab=None):
        if self.gt:
            props = self._gt_props(rgb, lab)
            fg = np.zeros((H, W), bool)
            for p in props:
                fg |= p["fg"]
        else:
            self.prop.set_background(empty)
            props, fg = self.prop(rgb, "bgsub")
            if self.split:
                props = [q for p in props for q in split_blob(rgb, p)][:self.k + 2]
        if self.desc in ("color", "hybrid"):
            C = np.array([color_code(p["crop_raw"], p["mask"]) for p in props]).reshape(len(props), N_COLOR)
            if self.desc == "color":
                Y = np.hstack([C, np.zeros((len(C), self.eyes.d))])
                Z = np.zeros((len(C), self.eyes.d), np.float32)
            else:
                Z = self.eyes.embed([p["crop"] for p in props])
                U = self.eyes.standardise(Z) if len(Z) else np.zeros((0, self.eyes.d))
                un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-9)
                Y = np.hstack([self.w_color * C, (1 - self.w_color) * un])
            X = self._project(Y)
            return props, fg, X, (Y if self.desc == "color" else self.eyes.standardise(Z)) if len(props) else []
        if self.ref_mode == "empty" and empty is not None and props:
            # feature-space background subtraction: the same masked crop cut from the empty-room frame is
            # the reference ("what is here that was not there")
            from eyes import masked_crop
            ec = []
            for p in props:
                x0, y0, bw, bh = p["crop_box"]
                ec.append(masked_crop(empty[y0:y0 + bh, x0:x0 + bw], p["mask"]))
            ZZ = self.eyes.embed([p["crop"] for p in props] + ec)
            Z, Ze = ZZ[:len(props)], ZZ[len(props):]
            X = np.array([self.eyes.to_pn(z, ref=ze) for z, ze in zip(Z, Ze)])
        else:
            Z = self.eyes.embed([p["crop"] for p in props])
            X = self.eyes.to_pn(Z) if len(Z) else np.zeros((0, self.P))
        U = self.eyes.standardise(Z) if len(Z) else []
        return props, fg, X, U

    def __call__(self, img, body=None):
        t = time.perf_counter()
        body = body or self.body
        rgb = (np.clip(img, 0, 1) * 255).astype(np.uint8)
        props, fg, X, U = self.describe(rgb, body.last_empty, body.last_lab)
        parts = []
        for p, x, u in zip(props, X, U):
            bx, by, bw, bh = p["box"]
            x0, x1 = bx, min(W - 1, bx + bw - 1)
            cov = [max(0, min(x1 + 1, (i + 1) * W // 3) - max(x0, i * W // 3)) for i in range(3)]
            parts.append({"x": x / max(x.sum(), 1e-12), "thirds": [c >= 3 for c in cov],
                          "third": min(2, int(p["cxn"] * 3)), "size": float(p["area_frac"]), "x0": int(x0),
                          "x1": int(x1), "cx": float(p["cxn"]), "bin": self._bin(u), "contour": p.get("contour"),
                          "name": self._name(body, p)})
        feats, fills = [], []
        for i in range(3):
            ps = [p for p in parts if p["thirds"][i]]
            feats.append(np.mean([p["x"] for p in ps], 0) if ps else np.zeros(self.P))
            fills.append(float(fg[:, i * W // 3:(i + 1) * W // 3].mean()) if ps else 0.0)
        self.last = {"rgb": rgb, "parts": parts}
        self.ms += (time.perf_counter() - t) * 1e3
        self.n += 1
        return feats, fills, parts


def save_frame(path, rgb, parts, text=""):
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for p in parts:
        v = p.get("value")
        col = (0, 255, 0) if v is not None and v > 0.05 else (0, 200, 255)
        if p.get("contour") is not None:
            cv2.drawContours(im, p["contour"], -1, col, 1)
        cv2.putText(im, f"{v:.2f}" if v is not None else "", (p["x0"], 12 + 12 * (p["third"])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)
    im = cv2.resize(im, (2 * W, 2 * H), interpolation=cv2.INTER_NEAREST)
    cv2.putText(im, text, (6, 2 * H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.imwrite(str(path), im)


# ------------------------------------------------------------------------------------------ brain + story
def make_brain(wiring, seed=0, feedback_cut=False):
    import scipy.sparse as sp
    b = SelfRewardBrain(control(wiring, "no_feedback") if feedback_cut else wiring, 685, seed=seed)
    assert b.kc_pn.shape[1] == 685, "pretrained eyes need the 685-PN FlyWire wiring (real_wiring)"
    b.feat_to_pn = np.arange(685)
    b.kc_pn = sp.csr_matrix(b.kc_pn)
    return b


READ_NAMES = ["apple", "orange", "lemon", "bowl", "cup", "box", "mat", "bowl+orange", "bowl+apple"]
NEUTRAL_PHOTO = ("muffin", "croissant")  # reward-training contrast only (never appear later)
R_EXTRA = {"lemon": 0.06, "muffin": 0.07, "croissant": 0.08}


def wobj(name, x, y):
    r = WALK[name][1] if name in WALK else R_EXTRA[name]
    return (name, float(x), float(y), r, (0.5, 0.5, 0.5))


def readout_x(eyes, key, room=TEST_ROOM, dists=(0.5, 0.9)):
    """Brain inputs (sum-1 PN vectors) of a thing (or nested group 'bowl+orange') seen alone straight ahead,
    noise-free, largest part, one per distance. Fixed for a given eyes: cache it (demo_live._values)."""
    xs = []
    for d in dists:
        objs = [(n, 0.0, d - 1.0, wobj(n, 0, 0)[3]) for n in key.split("+")]
        rgb, empty, lab = render_scene(objs, (0.0, -1.0, np.pi / 2), room)
        _, _, X, _ = eyes.describe(rgb, empty, lab)
        xs.append(X[0] / X[0].sum() if len(X) else None)  # proposals are sorted largest first
    return xs


def value_of(brain, eyes, key, room=TEST_ROOM, dists=(0.5, 0.9)):
    """Value of a thing seen alone straight ahead: mean over dists (0 where nothing was found)."""
    return float(np.mean([float(brain.value(x)) if x is not None else 0.0 for x in readout_x(eyes, key, room, dists)]))


def readout(brain, eyes):
    return {k: value_of(brain, eyes, k) for k in READ_NAMES}


def train_reward_photo(brain, eyes, n=20, seed=0, contrast=0.5, frames=None, emit=None, empty_neg=0):
    """roam_sim.train_reward with photos: n views of the apple photo sprite (0.35-2.2 m, bearing +-0.7 rad,
    random room, noise, brightness) each WITH sugar, plus contrast*n unsugared muffin / croissant views.
    Each view is its own episode. emit(e) gets roam_sim's "train" event (img float, parts, dist, ...)."""
    g = np.random.default_rng(5000 + seed)
    plan = ["apple"] * n + [str(g.choice(NEUTRAL_PHOTO)) for _ in range(int(round(contrast * n)))]
    plan += ["empty"] * empty_neg
    g.shuffle(plan)
    rooms = list(ROOMS)
    for i, name in enumerate(plan):
        if name == "empty":  # an object-shaped patch of bare floor / wall, no sugar
            from eyes import _box_crop, masked_crop
            rgb, _, _ = render_scene([], (g.uniform(-1, 1), g.uniform(-1, 0.5), g.uniform(0, 2 * np.pi)),
                                     rooms[int(g.integers(len(rooms)))], g)
            bw, bh = int(g.integers(15, 120)), int(g.integers(15, 90))
            box = (int(g.integers(0, W - bw)), int(g.integers(int(CY) - bh // 2, H - bh)), bw, bh)
            c, cb = _box_crop(rgb, box, 0.08)
            mm = np.zeros(c.shape[:2], np.uint8)
            cv2.ellipse(mm, (c.shape[1] // 2, c.shape[0] // 2), (bw // 2, bh // 2), 0, 0, 360, 1, -1)
            x = eyes.eyes.to_pn(eyes.eyes.embed([masked_crop(c, mm.astype(bool))]))[0]
            brain.see([x / x.sum()], sugar=0.0)
            brain.end_episode()
            continue
        d, b = g.uniform(0.35, 2.2), g.uniform(-0.7, 0.7)
        pose = (0.0, -1.3, np.pi / 2)
        o = wobj(name, d * np.cos(np.pi / 2 + b), -1.3 + d * np.sin(np.pi / 2 + b))
        room = rooms[int(g.integers(len(rooms)))]
        rgb, empty, lab = render_scene([o[:4]], pose, room, g, g.uniform(0.02, 0.08), g.uniform(0.03, 0.15))
        props, fg, X, U = eyes.describe(rgb, empty, lab)
        su = 1.0 if name == "apple" else 0.0
        outs = brain.see([x / x.sum() for x in X], sugar=su) if len(X) else []
        brain.end_episode()
        if emit is not None:
            parts = [{"x": x / x.sum(), "value": float(brain.value(x)), "x0": p["box"][0],
                      "x1": p["box"][0] + p["box"][2] - 1, "cx": p["cxn"], "size": p["area_frac"],
                      "third": min(2, int(p["cxn"] * 3)), "thirds": [True] * 3, "bin": None, "name": name}
                     for p, x in zip(props, X)]
            emit({"kind": "train", "i": i, "name": name, "sugar": su, "img": rgb.astype(np.float32) / 255,
                  "parts": parts, "dist": d, "bearing": b, "apple_value": value_of(brain, eyes, "apple"),
                  "dop": [sum(max(o["dopamine_innate"], 0.0) for o in outs),
                          sum(max(o["dopamine_self"], 0.0) for o in outs)]})
        if frames is not None and i < 4:
            parts = [{"contour": p.get("contour"), "x0": p["box"][0], "third": 0, "value": float(brain.value(x))}
                     for p, x in zip(props, X)]
            save_frame(frames / f"train_{i:02d}_{name}.png", rgb, parts, f"train {name} d={d:.2f} sugar={su}")


def run_photo_walk(wiring, seed=0, variant="natural", feedback_cut=False, route="journey", n_train=20, n_check=2,
                   check_ticks=120, test_ticks=150, tests=WALK_TESTS, ticks_scale=1.0, puts=None, gt=False,
                   frames=None, eyes=None, log=print, climb=True, contrast=1.5):
    """roam_sim.run_walk with the photo camera + pretrained eyes (same rooms, tests, loop, params)."""
    p = walk_loop_params(group_gap=20, ior_thr=1.0)  # pixel gap rescaled 96 -> 320 px; ior on sum-1 PN vectors
    brain = make_brain(wiring, seed, feedback_cut)
    try:  # roam_sim with the climb reflex (bowl / cup rim) -- inherited unchanged
        body = PhotoBody(seed=seed, realism=DEFAULT, half=WALK_HALF, foods=WALK_FOODS, consume=True, climb=climb)
    except TypeError:
        body = PhotoBody(seed=seed, realism=DEFAULT, half=WALK_HALF, foods=WALK_FOODS, consume=True)
    eyes = eyes or PhotoEyes(gt=gt)
    eyes.body = body
    eyes.ms, eyes.n, eyes.protos = 0.0, 0, []
    g = np.random.default_rng(3000 + seed)
    rng = np.random.default_rng(seed + 31)
    stats = LoopStats()
    give = 1.0 if variant == "natural" else 0.0
    ox, oy = ROOM_OFFSET
    out = {"variant": variant, "seed": seed, "feedback_cut": feedback_cut, "values": {}, "sugar": {}, "tests": {},
           "eaten": {}}
    cur = {"stage": "train", "n": 0}
    t_all = time.perf_counter()

    def on_eat(name):
        out["eaten"].setdefault(cur["stage"], {}).setdefault(name, 0)
        out["eaten"][cur["stage"]][name] += 1
        if name == "orange" and "orange_value_before_first_bite" not in out:
            out["orange_value_before_first_bite"] = value_of(brain, eyes, "orange")
            out["orange_first_bite_stage"] = cur["stage"]
    body.on_eat = on_eat

    def ev(e):
        cur["n"] += 1
        if frames is not None and e["kind"] == "tick" and (cur["n"] == 1 or cur["n"] % 60 == 0):
            save_frame(frames / f"s{seed}{'cut' if feedback_cut else ''}_{cur['stage']}_{stats.ticks:05d}.png",
                       eyes.last["rgb"], e["parts"] or [], f"{cur['stage']} cmd={e['cmd']} vals="
                       + " ".join(f"{v:.2f}" for v in e["vals"]))

    out["values"]["start"] = readout(brain, eyes)
    train_reward_photo(brain, eyes, n_train, seed, contrast=contrast, frames=frames if not feedback_cut else None)
    out["values"]["train"] = readout(brain, eyes)
    log(f"  seed {seed}{' cut' if feedback_cut else ''} train: " + _fmt(out["values"]["train"]))

    def put_down(stage, room, groups, pose):
        objs = [wobj(n, x - ox, y - oy) for names, x, y in groups for n in names]
        brain.end_episode()
        cur["stage"], cur["n"] = stage, 0
        body.room = room if room in ROOMS else "patio"
        body.setup(objs, pose, pose_noise=(0.0, 0.0))

    def start_near(target):
        tx, ty = target[0] - ox, target[1] - oy
        while True:
            x, y = g.uniform(-1.3, 1.3), g.uniform(-1.4, 0.3)
            if 1.0 <= np.hypot(tx - x, ty - y) <= 1.7:
                break
        return (x, y, np.arctan2(ty - y, tx - x) + g.choice([-1, 1]) * g.uniform(0.3, np.pi))

    reached = 0
    for _ in range(n_check):
        d, b = g.uniform(0.9, 1.3), g.uniform(-0.35, 0.35)
        put_down("check", "kitchen", [(("apple",), -d * np.sin(b), d * np.cos(b))], (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)))
        t0 = stats.touches
        brain_loop(body, brain, eyes, int(check_ticks * ticks_scale), on_event=ev, sugar=give, params=p, rng=rng,
                   stats=stats, stop_when=lambda: stats.touches > t0)
        reached += stats.touches > t0
    out["check_reached"] = reached
    for key in ROUTES[route] if isinstance(route, str) else route:
        rm = JOURNEY[key]
        s0 = stats.sugar
        for _ in range(puts or rm["puts"]):
            put_down(key, rm.get("room", key), rm["groups"], start_near(rm["groups"][0][1:]))
            brain_loop(body, brain, eyes, int(rm["ticks"] * ticks_scale), on_event=ev, sugar=give, params=p,
                       rng=rng, stats=stats)
        out["sugar"][key] = stats.sugar - s0
        out["values"][key] = readout(brain, eyes)
        log(f"  seed {seed}{' cut' if feedback_cut else ''} {key[:11]:<11} sugar {out['sugar'][key]}: "
            + _fmt(out["values"][key]))
    body.foods, body.climb = (), False  # tests: learning off, nothing eaten / climbed (as roam_sim)
    for tname, tgt, oth in tests:
        side = g.choice([-1, 1])
        pos_t = (side * g.uniform(0.35, 0.5), -oy + g.uniform(1.0, 1.4))
        pos_o = (-side * g.uniform(0.35, 0.5), -oy + g.uniform(1.0, 1.4))
        put_down(tname, TEST_ROOM, [(tgt, pos_t[0] + ox, pos_t[1] + oy), (oth, pos_o[0] + ox, pos_o[1] + oy)],
                 (0.0, -oy, np.pi / 2 + g.normal(0, 0.1)))
        first = {"hit": None}
        r_t, r_o = WALK[tgt[0]][1] + SimBody.DOG_R + 0.08, WALK[oth[0]][1] + SimBody.DOG_R + 0.08

        def check():
            x, y, _ = body.truth()[0]
            if np.hypot(x - pos_t[0], y - pos_t[1]) < r_t:
                first["hit"] = "target"
            elif np.hypot(x - pos_o[0], y - pos_o[1]) < r_o:
                first["hit"] = "other"
            return first["hit"] is not None

        brain_loop(body, brain, eyes, int(test_ticks * ticks_scale), on_event=ev, learn=False, sugar=0.0, params=p,
                   rng=rng, stats=stats, stop_when=check)
        out["tests"][tname] = {"first": first["hit"], "target": "+".join(tgt), "other": "+".join(oth)}
    wall = (time.perf_counter() - t_all) * 1e3
    out.update(ticks=stats.ticks, sugar_total=stats.sugar,
               ms_tick=dict(render=body.render_ms / max(stats.ticks, 1), eyes=eyes.ms / max(eyes.n, 1),
                            total=wall / max(stats.ticks, 1)))
    return out


def _fmt(v):
    return " ".join(f"{k}={x:.3f}" for k, x in v.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-assets", action="store_true")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--route", default="journey", choices=list(ROUTES))
    ap.add_argument("--variant", default="natural", choices=["natural", "strict"])
    ap.add_argument("--show-frames", default=None, help="save camera frames (with mask outlines) here")
    ap.add_argument("--ticks-scale", type=float, default=1.0)
    ap.add_argument("--puts", type=int, default=None)
    ap.add_argument("--top-frac", type=float, default=None, help="PN top fraction (default 0.05; cnn mode 0.02)")
    ap.add_argument("--desc", default="hybrid", choices=["color", "hybrid", "cnn"],
                    help="what describes a mask: colour/texture code, colour+CNN, or the CNN embedding alone")
    ap.add_argument("--gt-masks", action="store_true", help="diagnostic: masks from the renderer, not bg-subtraction")
    ap.add_argument("--no-cut", action="store_true", help="skip the feedback-cut twin")
    ap.add_argument("--n-train", type=int, default=20, help="sugared apple views in reward training")
    ap.add_argument("--contrast", type=float, default=1.5, help="unsugared muffin/croissant views per apple view")
    a = ap.parse_args()
    if a.prepare_assets:
        prepare_assets()
        return
    from self_reward import real_wiring
    w = real_wiring()
    frames = Path(a.show_frames) if a.show_frames else None
    if frames:
        frames.mkdir(parents=True, exist_ok=True)
    eyes = PhotoEyes(gt=a.gt_masks, desc=a.desc,
                     top_frac=a.top_frac or (0.02 if a.desc == "cnn" else 0.05))
    runs = {False: [], True: []}
    for s in range(a.seeds):
        for cut in ([False] if a.no_cut else [False, True]):
            r = run_photo_walk(w, s, a.variant, cut, a.route, ticks_scale=a.ticks_scale, puts=a.puts, gt=a.gt_masks, n_train=a.n_train, contrast=a.contrast,
                               frames=frames if s == 0 else None, eyes=eyes)
            runs[cut].append(r)
            print(f"  seed {s}{' cut' if cut else ''}: check {r['check_reached']}/2 | tests "
                  + " ".join(f"{k}={v['first']}" for k, v in r["tests"].items())
                  + f" | orange before 1st bite {r.get('orange_value_before_first_bite')} | ms/tick "
                  + " ".join(f"{k}={v:.1f}" for k, v in r["ms_tick"].items()), flush=True)
    for cut, rs in runs.items():
        if not rs:
            continue
        print(f"\n== {'no_feedback (cut)' if cut else 'self-reward'}, {len(rs)} seeds, real wiring, "
              f"{'GT masks' if a.gt_masks else 'bg-subtraction masks'}")
        for st in rs[0]["values"]:
            print(f"  {st:<12}" + " ".join(f"{k}={np.mean([r['values'][st][k] for r in rs]):.3f}" for k in READ_NAMES))
        for k in rs[0]["tests"]:
            t = [r["tests"][k]["first"] for r in rs]
            print(f"  test {k:<34} target {t.count('target')}/{len(rs)} other {t.count('other')}/{len(rs)} "
                  f"neither {t.count(None)}/{len(rs)}")


if __name__ == "__main__":
    main()
