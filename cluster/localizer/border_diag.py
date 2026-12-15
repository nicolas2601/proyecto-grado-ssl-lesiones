"""Border diagnosis of the article DPT on PAD validation (docs/67 section 12). No test rows, no training.

Saves foreground probabilities once, then measures where the error lives and how threshold and flip
averaging change it, with a two-fold patient split so a tuned value is always judged on unseen patients.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/models")]
OUT = B / "dpt/border"
SEEDS, THR = (42, 43, 44), (0.3, 0.4, 0.5, 0.6, 0.7)


def cache():
    import torch  # noqa: F401  loads the CUDA 12 libraries that onnxruntime needs
    import onnxruntime as ort
    import unified_seg_preprocess as U
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    c = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
    c = c[(c.role == "val") & (c.domain == "clinical")]
    OUT.mkdir(exist_ok=True)
    for s in SEEDS:
        sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        for r in c.itertuples():
            f = OUT / f"p{s}_{r.img_id[:-4]}.npz"
            if f.exists():
                continue
            im = Image.open(r.image_path).convert("RGB")
            p = U.predict_image(sess, im)[0]
            q = U.predict_image(sess, im.transpose(Image.FLIP_LEFT_RIGHT))[0][:, ::-1]
            np.savez_compressed(f, p=p.astype(np.float16), q=q.astype(np.float16))
    c[["img_id", "group_id", "mask_path"]].to_csv(OUT / "cases.csv", index=False)


def surface(a):
    return a & ~ndimage.binary_erosion(a)


def metrics(m, g):
    tp = (m & g).sum()
    r = dict(dice=2 * tp / max(1, m.sum() + g.sum()), ratio=m.sum() / g.sum())
    rad = np.sqrt(g.sum() / np.pi)  # equivalent radius: tolerances scale with lesion size
    if m.any():
        dg, dm = ndimage.distance_transform_edt(~surface(g)), ndimage.distance_transform_edt(~surface(m))
        a, b = dg[surface(m)], dm[surface(g)]
        r["hd95_rel"] = np.percentile(np.r_[a, b], 95) / rad
        r["nsd10"] = ((a <= .1 * rad).sum() + (b <= .1 * rad).sum()) / (len(a) + len(b))
    else:
        r.update(hd95_rel=np.nan, nsd10=0.0)
    d_out = ndimage.distance_transform_edt(~g) / rad
    d_in = ndimage.distance_transform_edt(g) / rad
    fp, fn = m & ~g, g & ~m
    lab, n = ndimage.label(m, np.ones((3, 3)))
    off = np.isin(lab, [i for i in range(1, n + 1) if not (g & (lab == i)).any()])
    r.update(fp_px=fp.sum() / g.sum(), fn_px=fn.sum() / g.sum(), fp_off=(fp & off).sum() / g.sum(),
             fp_ring10=(fp & ~off & (d_out <= .1)).sum() / g.sum(), fp_ring30=(fp & ~off & (d_out > .1) & (d_out <= .3)).sum() / g.sum(),
             fp_far=(fp & ~off & (d_out > .3)).sum() / g.sum(), fn_ring10=(fn & (d_in <= .1)).sum() / g.sum(),
             fn_deep=(fn & (d_in > .1)).sum() / g.sum())
    return r


def analyse():
    c = pd.read_csv(OUT / "cases.csv")
    rows = []
    for s in SEEDS:
        for r in c.itertuples():
            z = np.load(OUT / f"p{s}_{r.img_id[:-4]}.npz")
            p, q = z["p"].astype(np.float32), z["q"].astype(np.float32)
            g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
            for name, pr in (("base", p), ("flip", (p + q) / 2)):
                for t in THR:
                    rows.append(dict(seed=s, img_id=r.img_id, group=r.group_id, tta=name, thr=t, area=g.mean(), **metrics(pr >= t, g)))
        print("seed", s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "border.csv", index=False)
    return d


def report(d):
    d["size"] = d.groupby(["seed", "tta", "thr"]).area.transform(lambda a: pd.qcut(a, 3, labels=["S", "M", "L"])).astype(str)
    b = d[(d.tta == "base") & (d.thr == .5)].groupby("img_id").mean(numeric_only=True)
    sz = d[(d.tta == "base") & (d.thr == .5) & (d.seed == 42)].set_index("img_id")["size"]
    cols = ["dice", "nsd10", "hd95_rel", "ratio", "fp_px", "fp_off", "fp_ring10", "fp_ring30", "fp_far", "fn_px", "fn_ring10", "fn_deep"]
    print("Where the error lives (mean over images, pixels as a share of the lesion), base threshold 0.5")
    print(b[cols].mean().round(3).to_string())
    print(b[cols].groupby(sz).median().round(3).T.to_string())
    print("ratio>1.2", (b.ratio > 1.2).mean().round(3), "ratio<0.8", (b.ratio < .8).mean().round(3))
    m = d.groupby(["tta", "thr", "img_id", "group"]).dice.mean().reset_index()
    print(m.groupby(["tta", "thr"]).dice.mean().unstack().round(4))
    groups = sorted(m.group.unique())
    fold = {g: i % 2 for i, g in enumerate(np.random.default_rng(20261215).permutation(groups))}
    m["fold"] = m.group.map(fold)
    out = []
    for f in (0, 1):
        tr, te = m[m.fold != f], m[m.fold == f]
        best = tr.groupby(["tta", "thr"]).dice.mean().idxmax()
        x = te.set_index(["tta", "thr"]).loc[best].set_index("img_id").dice
        y = te.set_index(["tta", "thr"]).loc[("base", .5)].set_index("img_id").dice
        out.append((x - y).rename(f))
        print("fold", f, "chosen on the other half:", best)
    dd = pd.concat(out)
    gg = m.drop_duplicates("img_id").set_index("img_id").group.loc[dd.index]
    s = dd.groupby(gg.to_numpy()).agg(["sum", "count"]).to_numpy()
    bs = s[np.random.default_rng(20261215).integers(0, len(s), (10000, len(s)))].sum(1)
    print("cross-validated gain over base 0.5: %+.4f [%+.4f; %+.4f] n=%d" % (dd.mean(), *np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5]), len(dd)))


if __name__ == "__main__":
    if sys.argv[1] == "cache":
        cache()
    else:
        report(analyse())
