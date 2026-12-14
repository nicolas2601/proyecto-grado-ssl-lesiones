"""Evaluate the trained localizer as the first pass of V3 (docs/68 section 7).

Usage: eval_localizer.py simval | pad | ddi <L1|L2>
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/loc/code"), str(B / "ddi/code")]
import auto_frame as F  # noqa: E402
import train_localizer as L  # noqa: E402

OUT = B / "dpt/loc"


def cases(which):
    if which == "simval":
        _, _, va, _, _, nv = L.A.load(L.paths())
        jobs = L.far_jobs(va.to_dict("records"), nv[nv.clean].to_dict("records"), random.Random(20261216), 400, 999)
        for i, j in enumerate([j for j in jobs if j[0] == "far"][:300]):
            im, g = L.make_sample(j)
            yield f"sim{i}", j[1]["lesion"]["patient_id"], Image.fromarray(im), g > 0
        return
    for h in ("dev", "confirm") if which == "ddi" else ("pad",):
        for k, g, ip, mp in F.cases(h):
            yield k, g, Image.open(ip).convert("RGB"), np.asarray(Image.open(mp).convert("L")) > 127


def main(which, forms):
    out = OUT / f"eval_{which}.csv"
    assert which != "ddi" or not out.exists(), "DDI runs once"
    torch.set_num_threads(2)
    if hasattr(F.ort, "preload_dlls"):
        F.ort.preload_dlls()
    dev, so = torch.device("cuda"), F.ort.SessionOptions()
    so.intra_op_num_threads = 2
    a, T, rows = L.paths(), F.T, []
    loc = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), dev)
    data = list(cases(which))
    print(which, len(data), flush=True)
    for s in F.SEEDS:
        loc.head.load_state_dict(torch.load(OUT / f"runs/L/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        loc.eval()
        sess = F.ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        f = F.Framer(lambda im: np.asarray(F.U.predict_image(sess, im)[0], np.float32), None)
        for k, g, im, gt in data:
            p0, pl = f.probs(im), T.predict_native_aspect(loc, im, dev).astype(np.float32)
            first = {"V0": p0, "V3": p0, "L1": pl, "L2": (p0 + pl) / 2, "L0": pl}
            for v in forms:
                m = first[v] >= .5 if v in ("V0", "L0") else f.run("V3", im, first[v])
                rows.append(dict(seed=s, k=k, group=g, v=v, **T.seg_metrics(m, gt)))
        print(which, s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False)
    x = d.pivot_table(index=["k", "group"], columns="v", values="dice").reset_index("group")
    miss = d.groupby(["k", "v"]).zero_overlap.mean().unstack()
    for v in forms:
        dd = x[v] - x.V3
        g = dd.groupby(x.group).agg(["sum", "count"]).to_numpy()
        b = g[np.random.default_rng(F.SEED).integers(0, len(g), (10000, len(g)))].sum(1)
        lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
        print(f"{v} dice {x[v].mean():.4f} vs V3 {dd.mean():+.4f} [{lo:+.4f};{hi:+.4f}] worse>.1 {(dd < -.1).mean():.3f} better>.1 {(dd > .1).mean():.3f}"
              f" missed all {int((miss[v] == 1).sum())} any {int((miss[v] > 0).sum())} of {len(miss)} | seeds {d[d.v == v].groupby('seed').dice.mean().round(4).tolist()}")
    if which == "ddi":
        s = pd.read_csv(B / "ddi/auto/split.csv", dtype={"k": str}).set_index("k")
        for c in ("half", "size", "skin_tone", "malignant"):
            print(x.join(s[c]).groupby(c)[list(forms)].mean().round(4))


if __name__ == "__main__":
    main(sys.argv[1], ("V0", "V3", sys.argv[2], "L0") if sys.argv[1] == "ddi" else ("V0", "V3", "L1", "L2", "L0"))
