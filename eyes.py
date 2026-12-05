"""Small, fast, FROZEN pretrained eyes in front of the fly mushroom body.

    camera frame -> object proposals (where; colour-independent) -> crops
                 -> MobileNetV3-Small (ImageNet weights, frozen, ~0.93 M conv params) -> pooled 576-d embedding
                 -> fixed mapping onto the 685 projection neurons (PN) -> the brain (real PN->KC wiring,
                    top-5% Kenyon cells, dopamine learning)

The eyes never learn and never decide anything: no fine-tuning, no classifier deciding value. The ImageNet
class name of a crop is shown as a cosmetic label only. All learning happens in self_reward.SelfRewardBrain.

Fixed mapping embedding -> PN (`Eyes.to_pn`), no learned layer:
    u = (z - ref) / std        ref = empty-scene embedding (key b) or the fixed calibration mean; std fixed
    y = R u                    R: fixed random +-1 sparse projection, 685 x 576, seed 0
    x = top-k(relu(y))         keep the 5% most active PNs (34 of 685; like an odour driving a few glomeruli)
Pooled CNN features of different objects share a big common component; subtracting a reference and
standardising removes it, so the KC codes of an orange and a muffin overlap little while two views of an
orange still share many Kenyon cells (numbers: eyes_selftest / the report).

Speed: the CNN runs in onnxruntime (CPU, 1 thread, all crops in one batch). The ONNX file is exported once
from torchvision into ~/.cache/flybrain_eyes/ (needs torch the first time only).

    python3 eyes.py            # self-test: latency + parameter count on random crops
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("FLYBRAIN_EYES_CACHE", Path.home() / ".cache" / "flybrain_eyes"))
STATS = HERE / "eyes_stats.npz"  # fixed per-dimension mean/std of the embedding (generic photos, no test objects)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STDV = np.array([0.229, 0.224, 0.225], np.float32)


def torch_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        if (CACHE / "mobilenet_v3_small.onnx").exists():
            return True
    except ImportError:
        pass
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except ImportError:
        return False


# ============================================================================ the CNN
def _export(backbone: str, path: Path):
    """torchvision ImageNet weights -> ONNX with outputs (pooled embedding, logits). Dynamic batch + size."""
    import torch
    import torchvision

    m = getattr(torchvision.models, backbone)(weights="DEFAULT").eval()

    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.f, s.p, s.c = m.features, m.avgpool, m.classifier

        def forward(s, x):
            z = s.p(s.f(x)).flatten(1)
            return z, s.c(z)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.onnx")
    torch.onnx.export(Net().eval(), torch.randn(1, 3, 112, 112), str(tmp), input_names=["x"],
                      output_names=["z", "logits"], opset_version=17, dynamo=False,
                      dynamic_axes={"x": {0: "b", 2: "h", 3: "w"}})
    os.replace(tmp, path)
    w = getattr(torchvision.models, {"mobilenet_v3_small": "MobileNet_V3_Small_Weights",
                                     "efficientnet_b0": "EfficientNet_B0_Weights",
                                     "resnet18": "ResNet18_Weights"}[backbone]).DEFAULT
    meta = {"categories": w.meta["categories"],
            "params_total": int(sum(p.numel() for p in m.parameters())),
            "params_features": int(sum(p.numel() for p in m.features.parameters()))}
    path.with_suffix(".json").write_text(json.dumps(meta))


class Eyes:
    """embed(list of RGB uint8 crops) -> (n, d) pooled features. Frozen ImageNet backbone, batched."""

    def __init__(self, backbone="mobilenet_v3_small", size=160, device="cpu", threads=1, P=685, top_frac=0.05,
                 seed=0):
        self.backbone, self.size, self.device = backbone, int(size), device
        path = CACHE / f"{backbone}.onnx"
        if not path.exists():
            print(f"[eyes] exporting {backbone} to {path} (one time)")
            _export(backbone, path)
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        meta = json.loads(path.with_suffix(".json").read_text())
        self.categories = meta["categories"]
        self.params_total, self.params_features = meta["params_total"], meta["params_features"]
        self.model_mb = path.stat().st_size / 1e6
        self.last_logits = None
        self.ms = 0.0  # last embed() wall time
        # ---- fixed mapping onto the PNs
        self.P, self.top_frac = P, top_frac
        self.d = int(self.sess.get_outputs()[0].shape[1] or 576)
        g = np.random.default_rng(seed)
        R = g.choice([-1.0, 0.0, 0.0, 0.0, 1.0], size=(P, self.d))  # fixed sparse random projection, ~40% nonzero
        self.R = (R / np.sqrt(np.maximum((R != 0).sum(1, keepdims=True), 1))).astype(np.float32)
        if STATS.exists():
            s = np.load(STATS)
            self.mu, self.sd = s["mu"].astype(np.float32), s["sd"].astype(np.float32)
        else:  # no calibration file: identity scaling (works worse; run calibrate())
            self.mu, self.sd = np.zeros(self.d, np.float32), np.ones(self.d, np.float32)
        self.ref = None  # empty-scene embedding(s) (key b); None -> calibration mean

    @property
    def name(self):
        return f"{self.backbone} {self.size}px"

    # ---- CNN
    def prep(self, crops):
        S = self.size
        x = np.empty((len(crops), S, S, 3), np.float32)
        for i, c in enumerate(crops):
            x[i] = cv2.resize(c, (S, S), interpolation=cv2.INTER_AREA)
        x = (x / 255.0 - MEAN) / STDV
        return np.ascontiguousarray(x.transpose(0, 3, 1, 2))

    def embed(self, crops) -> np.ndarray:
        if len(crops) == 0:
            return np.zeros((0, self.d), np.float32)
        t = time.perf_counter()
        z, lg = self.sess.run(None, {"x": self.prep(crops)})
        self.last_logits = lg
        self.ms = (time.perf_counter() - t) * 1e3
        return z

    def labels(self, logits=None):
        """cosmetic only: ImageNet top-1 name per crop of the last embed() (free: the head is in the graph)"""
        lg = self.last_logits if logits is None else logits
        if lg is None:
            return []
        return [self.categories[int(i)] for i in np.argmax(lg, 1)]

    # ---- fixed mapping embedding -> PN input
    def standardise(self, z, ref=None):
        ref = self.mu if ref is None else ref
        return (np.atleast_2d(z) - ref) / self.sd

    def to_pn(self, z, ref=None) -> np.ndarray:
        """(d,) or (n, d) embedding -> (P,) or (n, P) non-negative PN drive. ref: embedding of 'nothing'
        (empty scene) to describe the crop relative to; default = self.ref or the calibration mean."""
        one = np.ndim(z) == 1
        r = self.ref if ref is None else ref
        if r is not None and np.ndim(r) == 2:  # several references (e.g. bg thirds): use their mean
            r = r.mean(0)
        u = self.standardise(z, r)
        y = np.maximum(u @ self.R.T, 0.0)
        k = max(1, int(self.top_frac * self.P))
        if k < self.P:
            thr = np.partition(y, -k, axis=1)[:, -k][:, None]
            y = np.where(y >= thr, y, 0.0)
        y /= np.maximum(y.max(1, keepdims=True), 1e-9)  # scale-free: the KC top-k only cares about pattern
        return y[0] if one else y

    def set_reference(self, zs):
        self.ref = None if zs is None else np.atleast_2d(np.asarray(zs, np.float32)).mean(0)


def similarity(a, b) -> float:
    """cosine in the mapped (PN) space: for matching a crop to remembered objects"""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


# ============================================================================ proposals (where are things)
def _box_crop(frame, box, pad=0.15, square=True):
    """box (x, y, w, h) in frame pixels -> padded, square crop (shifted to stay inside the frame)"""
    H, W = frame.shape[:2]
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * (1 + 2 * pad) if square else None
    bw, bh = (s, s) if square else (w * (1 + 2 * pad), h * (1 + 2 * pad))
    bw, bh = min(bw, W), min(bh, H)
    x0 = int(np.clip(cx - bw / 2, 0, W - bw))
    y0 = int(np.clip(cy - bh / 2, 0, H - bh))
    return frame[y0:y0 + int(bh), x0:x0 + int(bw)], (x0, y0, int(bw), int(bh))


def _components(m, min_px, max_frac, k):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    tot = m.size
    c = [i for i in range(1, n) if min_px <= st[i, cv2.CC_STAT_AREA] <= max_frac * tot]
    c.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
    return [(lab == i, tuple(int(st[i, j]) for j in (0, 1, 2, 3)), int(st[i, cv2.CC_STAT_AREA]), float(cen[i][0]))
            for i in c[:k]]


def _fill_holes(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(m.shape, np.uint8)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool), cs


def masked_crop(crop, m, grey=124, feather=5):
    """object pixels kept, background set to neutral grey (soft edge) so the CNN describes the OBJECT"""
    a = cv2.blur(m.astype(np.float32), (2 * feather + 1, 2 * feather + 1))[..., None]
    return (crop * a + grey * (1 - a)).astype(np.uint8)


class Proposer:
    """Colour-independent object MASKS (one per object) and their crops.

    mode "bgsub"   : difference (Lab, brightness down-weighted and auto-exposure compensated) from the
                     empty-scene frame grabbed with key b. Stationary camera. Smoothed over frames.
    mode "contrast": no empty scene yet: pixels far (Lab) from the frame-border median colour (cheap
                     saliency fallback; assumes the border is mostly table/wall).
    mode "thirds"  : left / centre / right crops (moving camera); emptiness is decided by the caller.
    Masks are computed at `res` (default 320x240), opened/closed, holes filled, k largest kept.
    Each proposal: box / crop_box (frame px), crop (masked if mask_crops), crop_raw, mask (crop-sized bool),
    contour (frame px, for drawing), area_frac, cxn (centre x as a fraction of the width).
    """

    def __init__(self, res=(320, 240), tol=28, min_frac=0.006, max_frac=0.45, k=4, contrast_tol=28, pad=0.08,
                 mask_crops=True, smooth=0.5, small=None):
        self.res = small if small is not None and res is None else res
        self.pad, self.tol, self.min_frac, self.max_frac, self.k = pad, tol, min_frac, max_frac, k
        self.contrast_tol, self.mask_crops, self.smooth = contrast_tol, mask_crops, smooth
        self.bg = None    # blurred float32 Lab empty-scene at res
        self._prev = None  # previous distance map (temporal smoothing -> stable masks)

    def _lab(self, frame_rgb):
        s = cv2.resize(frame_rgb, self.res, interpolation=cv2.INTER_AREA)
        s = cv2.GaussianBlur(s, (5, 5), 0)
        return cv2.cvtColor(s, cv2.COLOR_RGB2LAB).astype(np.float32)

    def set_background(self, frame_rgb):
        self.bg = None if frame_rgb is None else self._lab(frame_rgb)
        self._prev = None

    def __call__(self, frame_rgb, mode="auto"):
        """-> (list of proposals, foreground mask at res)"""
        if mode == "auto":
            mode = "bgsub" if self.bg is not None else "contrast"
        H, W = frame_rgb.shape[:2]
        rw, rh = self.res
        if mode == "thirds":
            out = []
            for i in range(3):
                x0, x1 = i * W // 3, (i + 1) * W // 3
                c = frame_rgb[:, x0:x1]
                out.append({"box": (x0, 0, x1 - x0, H), "crop": c, "crop_raw": c, "crop_box": (x0, 0, x1 - x0, H),
                            "area_frac": 1 / 3, "cxn": (i + 0.5) / 3, "third": i, "contour": None})
            return out, np.zeros((rh, rw), bool)
        lab = self._lab(frame_rgb)
        if mode == "bgsub":
            d = lab - self.bg
            d[..., 0] -= np.median(d[..., 0])  # auto-exposure: ignore a global brightness shift
            tol = self.tol
        else:
            e = np.concatenate([lab[:6].reshape(-1, 3), lab[-6:].reshape(-1, 3),
                                lab[:, :6].reshape(-1, 3), lab[:, -6:].reshape(-1, 3)])
            d = lab - np.median(e, 0)
            tol = self.contrast_tol
        dist = np.sqrt((0.5 * d[..., 0]) ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2)
        if self.smooth and self._prev is not None and mode == "bgsub":
            dist = self.smooth * self._prev + (1 - self.smooth) * dist
        self._prev = dist if mode == "bgsub" else None
        m = (dist > tol).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        m, _ = _fill_holes(m)
        sx, sy = W / rw, H / rh
        fg = np.zeros((rh, rw), bool)
        out = []
        for cm, (x, y, w, h), area, cx in _components(m, self.min_frac * m.size, self.max_frac, self.k):
            fg |= cm
            box = (int(x * sx), int(y * sy), max(1, int(w * sx)), max(1, int(h * sy)))
            crop, cb = _box_crop(frame_rgb, box, self.pad)
            x0, y0, bw, bh = cb
            # object mask at crop resolution
            rx0, ry0 = int(x0 / sx), int(y0 / sy)
            rx1, ry1 = max(rx0 + 1, int(np.ceil((x0 + bw) / sx))), max(ry0 + 1, int(np.ceil((y0 + bh) / sy)))
            mm = cv2.resize(cm[ry0:ry1, rx0:rx1].astype(np.uint8), (bw, bh), interpolation=cv2.INTER_NEAREST) > 0
            cs, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cont = [(c.astype(np.float32) * [sx, sy]).astype(np.int32) for c in cs]
            out.append({"box": box, "crop": masked_crop(crop, mm) if self.mask_crops else crop, "crop_raw": crop,
                        "crop_box": cb, "mask": mm, "contour": cont, "area_frac": area / m.size, "cxn": cx / rw})
        return out, fg


# ============================================================================ calibration + self-test
def calibrate(image_paths, out=STATS, n_crops=6, seed=0, **kw):
    """Fixed per-dimension mean/std of the embedding from random crops of GENERIC photos (not the objects
    you will teach). Written once to eyes_stats.npz; never updated while the brain learns."""
    g = np.random.default_rng(seed)
    e = Eyes(**kw)
    crops = []
    for p in image_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        H, W = im.shape[:2]
        for _ in range(n_crops):
            s = int(min(H, W) * g.uniform(0.3, 1.0))
            y, x = g.integers(0, H - s + 1), g.integers(0, W - s + 1)
            crops.append(im[y:y + s, x:x + s])
    Z = np.concatenate([e.embed(crops[i:i + 16]) for i in range(0, len(crops), 16)])
    np.savez(out, mu=Z.mean(0).astype(np.float32), sd=(Z.std(0) + 0.05 * Z.std(0).mean()).astype(np.float32),
             n=len(Z))
    print(f"[eyes] calibration: {len(Z)} crops from {len(image_paths)} photos -> {out}")


if __name__ == "__main__":
    e = Eyes()
    g = np.random.default_rng(0)
    crops = [g.integers(0, 255, (200, 180, 3), dtype=np.uint8) for _ in range(4)]
    for n in (1, 4):
        ts = []
        for _ in range(40):
            e.embed(crops[:n])
            ts.append(e.ms)
        z = e.embed(crops[:n])
        t = time.perf_counter()
        for _ in range(40):
            e.to_pn(z)
        print(f"{e.name}: {n} crop(s) embed {np.median(ts):.2f} ms (median), to_pn {(time.perf_counter() - t) / 40 * 1e3:.3f} ms")
    print(f"params: {e.params_total / 1e6:.2f} M total ({e.params_features / 1e6:.2f} M conv features), "
          f"ONNX file {e.model_mb:.1f} MB")
