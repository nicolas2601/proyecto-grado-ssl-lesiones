"""Two cheap border fixes on PAD validation, judged by two-fold patient cross-validation (docs/67 section 12).

adaptive: threshold chosen per tercile of the area predicted at 0.5 (fixes opposite size biases).
res: higher inference resolution with the arm C models (torch; the ONNX graph is fixed at 448).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
OUT = B / "dpt/border"
SEEDS, THR = (42, 43, 44), np.round(np.arange(.3, .76, .05), 2)


def dice(m, g):
    return 2 * (m & g).sum() / max(1, m.sum() + g.sum())


def cv(table, key):
    """table: img_id, group, config columns. Choose config on one half of patients, score on the other."""
    groups = sorted(table.group.unique())
    fold = {g: i % 2 for i, g in enumerate(np.random.default_rng(20261215).permutation(groups))}
    table = table.assign(fold=table.group.map(fold))
    gains = []
    for f in (0, 1):
        tr, te = table[table.fold != f], table[table.fold == f]
        best = key(tr)
        gains.append(te.apply(lambda r: r[best(r)] - r["base"], axis=1).rename(f))
        print("  fold", f, "chosen", best.__doc__ or best, flush=True)
    d = pd.concat(gains)
    s = d.groupby(table.group.loc[d.index].to_numpy()).agg(["sum", "count"]).to_numpy()
    b = s[np.random.default_rng(20261215).integers(0, len(s), (10000, len(s)))].sum(1)
    print("  cross-validated gain %+.4f [%+.4f; %+.4f] n=%d" % (d.mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]), len(d)))


def adaptive():
    c = pd.read_csv(OUT / "cases.csv")
    rows = []
    for r in c.itertuples():
        g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
        for s in SEEDS:
            p = np.load(OUT / f"p{s}_{r.img_id[:-4]}.npz")["p"].astype(np.float32)
            rows.append(dict(img_id=r.img_id, group=r.group_id, seed=s, a=(p >= .5).mean(), **{f"t{t}": dice(p >= t, g) for t in THR}))
    d = pd.DataFrame(rows)
    d["a"] = d.groupby("img_id").a.transform("mean")  # one bin per photo, not per seed
    cuts = d.a.quantile([1 / 3, 2 / 3]).to_numpy()
    d["bin"] = np.digitize(d.a, cuts)
    print("predicted-area cuts", cuts.round(4))
    print(d.groupby("bin")[[f"t{t}" for t in THR]].mean().round(4).to_string())
    m = d.groupby(["img_id", "group", "bin"]).mean(numeric_only=True).reset_index()
    m = m.assign(base=m["t0.5"]).set_index("img_id", drop=False)

    def key(tr):
        best = {b: tr[tr.bin == b][[f"t{t}" for t in THR]].mean().idxmax() for b in range(3)}

        def pick(r):
            return best[r.bin]
        pick.__doc__ = str(best)
        return pick
    print("size-adaptive threshold")
    cv(m, key)


def resolution():
    import torch
    sys.path[:0] = [str(B / "dpt/e1/code")]
    import train_unified_dpt_segmenter as T
    dev = torch.device("cuda")
    c = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
    c = c[(c.role == "val") & (c.domain == "clinical")]
    model = T.build_tisage_dpt(B / "dpt/tisage", Path("/home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"), dev)
    rows = []
    for s in SEEDS:
        model.head.load_state_dict(torch.load(B / f"dpt/e1/runs/C/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        model.eval()
        for r in c.itertuples():
            im = Image.open(r.image_path).convert("RGB")
            g = np.asarray(Image.open(r.mask_path).convert("L")) > 127
            rows.append(dict(img_id=r.img_id, group=r.group_id, seed=s, area=g.mean(),
                             **{f"r{k}": dice(T.predict_native_aspect(model, im, dev, max_side=k) >= .5, g) for k in (448, 560, 672)}))
        print("res seed", s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "resolution.csv", index=False)
    m = d.groupby(["img_id", "group"]).mean(numeric_only=True).reset_index()
    m["size"] = pd.qcut(m.area, 3, labels=["S", "M", "L"])
    print(m.groupby("size", observed=True)[["r448", "r560", "r672"]].mean().round(4).to_string(), "\nall", m[["r448", "r560", "r672"]].mean().round(4).to_dict())
    m = m.assign(base=m.r448).set_index("img_id", drop=False)

    def key(tr):
        best = tr[["r448", "r560", "r672"]].mean().idxmax()
        return lambda r: best
    print("inference resolution")
    cv(m, key)


if __name__ == "__main__":
    adaptive() if sys.argv[1] == "adaptive" else resolution()
