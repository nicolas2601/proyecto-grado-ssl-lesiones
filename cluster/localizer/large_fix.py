"""Fixes A (size-gated dilation) and B (mirrored context) of docs/67 section 13, with two-fold patient CV."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
SEEDS = (42, 43, 44)


def dice(m, g):
    return 2 * (m & g).sum() / max(1, m.sum() + g.sum())


def dilate(m, t, k):
    if m.mean() < t or not m.any():
        return m
    r = max(1, int(round(k * np.sqrt(m.sum() / np.pi))))
    return ndimage.binary_dilation(m, ndimage.generate_binary_structure(2, 1), iterations=r)


def touches(m):
    return bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())


def mirrored(sess, U, im, frac):
    w, h = im.size
    px, py = int(frac * w), int(frac * h)
    a = np.asarray(im)
    big = Image.fromarray(np.pad(a, ((py, py), (px, px), (0, 0)), mode="reflect"))
    return U.predict_image(sess, big)[0][py:py + h, px:px + w]


def main():
    import torch  # noqa: F401
    import onnxruntime as ort
    sys.path.insert(0, str(B / "dpt/models"))
    import unified_seg_preprocess as U
    ort.preload_dlls()
    cm = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
    cm = cm[cm.role == "val"]
    rows = []
    for s in SEEDS:
        sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        for r in cm.itertuples():
            im = Image.open(r.image_path).convert("RGB")
            g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
            p = U.predict_image(sess, im)[0]
            m = p >= .5
            row = dict(bank="PAD" if r.domain == "clinical" else "PH2", img_id=r.img_id, group=r.group_id, seed=s, area=g.mean(), base=dice(m, g))
            for t in (.10, .15):
                for k in (.03, .06, .10):
                    row[f"A_{t}_{k}"] = dice(dilate(m, t, k), g)
            for f in (.15, .30):
                q = mirrored(sess, U, im, f) >= .5
                row[f"B1_{f}"] = dice(q, g)
                row[f"B2_{f}"] = dice(q, g) if touches(m) else row["base"]
            rows.append(row)
        print("seed", s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(B / "dpt/border/large_fix.csv", index=False)
    cfg = [c for c in d.columns if c[:2] in ("A_", "B1", "B2")]
    m = d.groupby(["bank", "img_id", "group"]).mean(numeric_only=True).reset_index()
    pad, ph2 = m[m.bank == "PAD"].copy(), m[m.bank == "PH2"]
    pad["large"] = pad.area >= pad.area.quantile(2 / 3)
    print("PAD means", pad[["base"] + cfg].mean().round(4).to_dict())
    print("PAD large", pad[pad.large][["base"] + cfg].mean().round(4).to_dict())
    print("PH2 means", ph2[["base"] + cfg].mean().round(4).to_dict())
    groups = sorted(pad.group.unique())
    fold = {g: i % 2 for i, g in enumerate(np.random.default_rng(20261215).permutation(groups))}
    pad["fold"] = pad.group.map(fold)
    parts = []
    for f in (0, 1):
        tr, te = pad[pad.fold != f], pad[pad.fold == f]
        best = (tr[cfg].mean() - tr.base.mean()).idxmax()
        print("fold", f, "chosen", best, flush=True)
        parts.append(te.assign(gain=te[best] - te.base, chosen=best))
    x = pd.concat(parts)
    rng = np.random.default_rng(20261215)

    def ci(v, g):
        t = pd.Series(v.to_numpy()).groupby(g.to_numpy()).agg(["sum", "count"]).to_numpy()
        b = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
        return v.mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    tot, lg = ci(x.gain, x.group), ci(x[x.large].gain, x[x.large].group)
    ph2_drop = max(ph2[c].mean() - ph2.base.mean() for c in set(x.chosen))
    print("CV total %+.4f [%+.4f; %+.4f] | CV large %+.4f [%+.4f; %+.4f] | worst PH2 change of chosen %+.4f" % (*tot, *lg, ph2_drop))
    print("decision:", "adopt" if lg[1] > 0 and tot[1] >= -.005 and ph2_drop >= -.005 else "no fix passes")


if __name__ == "__main__":
    main()
