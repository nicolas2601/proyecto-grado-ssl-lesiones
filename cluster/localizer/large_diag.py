"""Where is the missing part of large lesions? PAD validation (cached probabilities) and PH2 validation (experts)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
D = B / "dpt/border"


def describe(p, g):
    m = p >= .5
    fn = g & ~m
    h, w = g.shape
    edge = np.zeros_like(g)
    k = max(2, int(.03 * min(h, w)))
    edge[:k], edge[-k:], edge[:, :k], edge[:, -k:] = True, True, True, True
    filled = ndimage.binary_fill_holes(m)
    rad = np.sqrt(g.sum() / np.pi)
    din = ndimage.distance_transform_edt(g) / rad
    return dict(area=g.mean(), ratio=m.sum() / g.sum(), dice=2 * (m & g).sum() / (m.sum() + g.sum() + 1e-9),
                touches=bool((g & edge).any()), fn=fn.sum() / g.sum(),
                fn_at_edge=(fn & edge).sum() / max(1, fn.sum()), fn_holes=(fn & filled).sum() / max(1, fn.sum()),
                fn_rim=(fn & (din <= .15)).sum() / max(1, fn.sum()), fn_prob=float(p[fn].mean()) if fn.any() else np.nan,
                fn_prob_low=float((p[fn] < .1).mean()) if fn.any() else np.nan,
                dice_fill=2 * (filled & g).sum() / (filled.sum() + g.sum() + 1e-9))


def main():
    rows = []
    c = pd.read_csv(D / "cases.csv")
    for r in c.itertuples():
        g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
        for s in (42, 43, 44):
            rows.append(dict(bank="PAD", img_id=r.img_id, seed=s, **describe(np.load(D / f"p{s}_{r.img_id[:-4]}.npz")["p"].astype(np.float32), g)))
    import torch  # noqa: F401
    import onnxruntime as ort
    sys.path.insert(0, str(B / "dpt/models"))
    import unified_seg_preprocess as U
    ort.preload_dlls()
    cm = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
    cm = cm[(cm.role == "val") & (cm.domain == "dermoscopy")]
    for s in (42, 43, 44):
        sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), providers=["CUDAExecutionProvider"])
        for r in cm.itertuples():
            g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
            p = U.predict_image(sess, Image.open(r.image_path).convert("RGB"))[0]
            rows.append(dict(bank="PH2", img_id=r.img_id, seed=s, **describe(p, g)))
    d = pd.DataFrame(rows).groupby(["bank", "img_id"]).mean(numeric_only=True).reset_index()
    d["touches"] = d.touches > 0
    for b, x in d.groupby("bank"):
        x = x.assign(size=pd.qcut(x.area, 3, labels=["S", "M", "L"]))
        print(f"\n{b} n={len(x)}")
        print(x.groupby("size", observed=True)[["area", "ratio", "dice", "dice_fill", "touches", "fn", "fn_at_edge", "fn_holes", "fn_rim", "fn_prob", "fn_prob_low"]].median().round(3).T.to_string())
        L = x[x["size"] == "L"]
        print("large: touching image edge %.2f | dice touching %.3f vs not %.3f | ratio touching %.3f vs not %.3f" % (
            L.touches.mean(), L[L.touches].dice.mean(), L[~L.touches].dice.mean(), L[L.touches].ratio.median(), L[~L.touches].ratio.median()))


if __name__ == "__main__":
    main()
