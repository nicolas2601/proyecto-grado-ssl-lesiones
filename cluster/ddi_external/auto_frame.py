"""Automatic framing variants of docs/68. No variant reads the reference mask.

Usage: auto_frame.py split | dev | pad | confirm <variant>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/models")]
import onnxruntime as ort  # noqa: E402
import train_unified_dpt_segmenter as T  # noqa: E402
import unified_seg_preprocess as U  # noqa: E402

EXT, OUT = B / "ddi/ext", B / "ddi/auto"
TARGET, SEED, SEEDS = 0.08961206279524742, 20261215, (42, 43, 44)
VARIANTS = ("V0", "V1", "V2", "V3", "V4", "V5")
EIGHT = np.ones((3, 3))


def square(mask):
    """Square centred on the foreground box, or None when there is nothing to gain from zooming."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    h, w = mask.shape
    side = max(np.sqrt(len(ys) / TARGET), 1.3 * (np.ptp(ys) + 1), 1.3 * (np.ptp(xs) + 1), 16)
    side = int(round(side))
    if side > 0.8 * min(h, w):
        return None
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    return int(np.clip(round(cx - side / 2), 0, w - side)), int(np.clip(round(cy - side / 2), 0, h - side)), side


class Framer:
    def __init__(self, probs, gate):
        self.probs, self.gate, self.calls = probs, gate, 0

    def p(self, im):
        self.calls += 1
        return self.probs(im)

    def zoom(self, im, region):
        """Re-segment inside the square of ``region``; the region itself when no zoom applies."""
        b = square(region)
        if b is None:
            return region
        x, y, s = b
        out = np.zeros_like(region)
        out[y:y + s, x:x + s] = self.p(im.crop((x, y, x + s, y + s))) >= .5
        return out

    @staticmethod
    def regions(p0):
        lab, n = ndimage.label(p0 >= .5, EIGHT)
        score = ndimage.sum(p0, lab, np.arange(1, n + 1)) if n else []
        return [lab == i + 1 for i in np.argsort(score)[::-1]]

    def main_region(self, im, p0):
        r = self.regions(p0)
        return self.zoom(im, r[0]) if r else p0 >= .5

    def scan(self, im, p0):
        w, h = im.size
        s = min(w, h) // 2
        acc, cnt = p0.copy(), np.ones_like(p0)
        for y in sorted({*range(0, h - s + 1, max(1, s // 2)), h - s}):
            for x in sorted({*range(0, w - s + 1, max(1, s // 2)), w - s}):
                acc[y:y + s, x:x + s] += self.p(im.crop((x, y, x + s, y + s)))
                cnt[y:y + s, x:x + s] += 1
        return acc / cnt

    def run(self, v, im, p0):
        m0 = p0 >= .5
        if v == "V0":
            return m0
        if v == "V1":
            return self.zoom(im, m0)
        if v == "V2":
            return self.main_region(im, p0)
        if v == "V3":
            return self.zoom(im, self.main_region(im, p0))
        if v == "V4":
            out = np.zeros_like(m0)
            for r in self.regions(p0)[:5]:
                b = square(r)
                if b is None:
                    out |= r
                    continue
                x, y, s = b
                self.calls += 1
                if (self.gate(im.crop((x, y, x + s, y + s))) >= .5).any():
                    out |= self.zoom(im, r)
            return out
        return self.main_region(im, self.scan(im, p0))


def split():
    d = pd.read_csv(EXT / "sets.csv", dtype={"k": str})
    d = d[d.set == "full"].assign(k=lambda t: t.k.str.zfill(6)).sort_values("k").reset_index(drop=True)
    n = d.k.astype(int)
    new = (n.diff() != 1) | (d.disease != d.disease.shift()) | (d.skin_tone != d.skin_tone.shift())
    d["group"] = new.cumsum()
    d["size"] = pd.qcut(d.gt_area, 3, labels=["S", "M", "L"]).astype(str)
    g = d.groupby("group").agg(tone=("skin_tone", "first"), size=("size", "first")).sample(frac=1, random_state=SEED)
    g["half"] = np.where(g.groupby(["tone", "size"]).cumcount() % 2 == 0, "dev", "confirm")
    d["half"] = d.group.map(g.half)
    OUT.mkdir(exist_ok=True)
    d[["k", "group", "half", "size", "skin_tone", "malignant", "gt_area"]].to_csv(OUT / "split.csv", index=False)
    print(d.groupby("half").agg(n=("k", "size"), groups=("group", "nunique"), area=("gt_area", "median")))
    print(pd.crosstab(d.half, [d.skin_tone, d["size"]]))


def cases(which):
    if which == "pad":
        c = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
        c = c[(c.role == "val") & (c.domain == "clinical")]
        return [(r.img_id, r.group_id, r.image_path, r.mask_path) for r in c.itertuples()]
    d = pd.read_csv(OUT / "split.csv", dtype={"k": str})
    return [(r.k, r.group, EXT / f"full/orig/{r.k}.png", EXT / f"full/mask/{r.k}.png") for r in d[d.half == which].itertuples()]


def predict(which, variants):
    torch.set_num_threads(2)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    dev, so = torch.device("cuda"), ort.SessionOptions()
    so.intra_op_num_threads = 2
    e1 = T.build_tisage_dpt(B / "dpt/tisage", Path("/home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"), dev)
    rows = []
    for s in SEEDS:
        e1.head.load_state_dict(torch.load(B / f"dpt/e1/runs/E1/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        e1.eval()
        sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        f = Framer(lambda im: np.asarray(U.predict_image(sess, im)[0], np.float32), lambda im: T.predict_native_aspect(e1, im, dev))
        for k, g, ip, mp in cases(which):
            im = Image.open(ip).convert("RGB")
            gt = np.asarray(Image.open(mp).convert("L")) > 127
            p0 = f.probs(im)
            for v in variants:
                f.calls = 1
                m = f.run(v, im, p0)
                rows.append(dict(seed=s, k=k, group=g, v=v, calls=f.calls, **T.seg_metrics(m, gt)))
        print(which, s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / f"{which}.csv", index=False)
    report(d)


def report(d):
    x = d.groupby(["v", "k"]).agg(dice=("dice", "mean"), group=("group", "first"), calls=("calls", "mean"),
                                  miss=("zero_overlap", "mean"), prec=("precision", "mean"), sens=("sensitivity", "mean")).reset_index()
    base = x[x.v == "V0"].set_index("k")
    for v, q in x.groupby("v"):
        q = q.set_index("k")
        dd = q.dice - base.dice
        g = dd.groupby(base.group).agg(["sum", "count"]).to_numpy()
        b = g[np.random.default_rng(SEED).integers(0, len(g), (10000, len(g)))].sum(1)
        lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
        print(f"{v} dice {q.dice.mean():.4f} | diff {dd.mean():+.4f} [{lo:+.4f};{hi:+.4f}] | worse>0.10 {(dd < -.1).mean():.3f} better>0.10 {(dd > .1).mean():.3f}"
              f" | miss {q.miss.mean():.3f} prec {q.prec.mean():.3f} sens {q.sens.mean():.3f} | calls {q.calls.mean():.1f} | n {len(q)}")


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "split":
        split()
    elif a == "confirm":
        assert not (OUT / "confirm.csv").exists(), "confirmation runs once"
        predict("confirm", ("V0", sys.argv[2]))
    else:
        predict(a, VARIANTS)
