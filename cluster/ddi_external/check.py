"""Independent recomputation from the saved masks (not from the CSV metrics), plus failure descriptors."""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1/ddi")
ex = json.loads((B / "code/review_exclusions.json").read_text())
info = pd.read_csv(B / "ext/sets.csv", dtype={"k": str})
info["k"] = info.k.str.zfill(6)


def mask(p):
    return np.asarray(Image.open(p).convert("L")) > 127


rows = []
for s in ("full", "framed", "skin", "wide"):
    for p in sorted((B / "ext" / s / "mask").glob("*.png")):
        k, g = p.stem, mask(p)
        for m, runs in (("C", (42, 43, 44)), ("E1", (42, 43, 44)), ("ART", (42, 43, 44)), ("NN", (1, 2, 3))):
            for j, r in enumerate(runs):
                q = mask(B / f"out/masks/{m}_{r}/{s}" / (f"pad_{k}.png" if m == "NN" else p.name))
                assert q.shape == g.shape
                rows.append((s, k, m, j, q.mean(), 2 * (q & g).sum() / max(1, q.sum() + g.sum()), (q & g).any()))
d = pd.DataFrame(rows, columns=["set", "k", "m", "run", "area", "dice", "hit"])
d.to_csv(B / "out/check.csv", index=False)
for s in ("full", "framed"):
    print(s, d[d.set == s].groupby("m").dice.mean().round(4).to_dict(), "no overlap", (~d[d.set == s].set_index("m").hit).groupby(level=0).mean().round(3).to_dict())
for s in ("skin", "wide"):
    q = d[(d.set == s) & ~d.k.astype(int).isin(ex[f"{s}_excluded"])]
    print(s, q.k.nunique(), (q.area >= .005).groupby(q.m).mean().round(4).to_dict())
for s in ("full", "framed"):
    for b in ("C", "ART"):
        x = d[(d.set == s) & (d.m == b)].merge(d[(d.set == s) & (d.m == "E1")], on=["k", "run"], suffixes=("", "_e"))
        off = (x.area > 0) & (x.area_e == 0)
        ks = sorted(x[off].k.unique())
        i = info[(info.set == s) & info.k.isin(ks)]
        print(s, b, "silenced photos", len(ks), "runs", int(off.sum()), "dice lost", round(float((x.dice.where(~off, 0) - x.dice).mean()), 4),
              "| median side", i.w.median(), "vs", info[info.set == s].w.median(), "| original dice of silenced", round(float(x[off].dice.mean()), 3))
        print("  ", i.disease.value_counts().head(8).to_dict())
g = info[info.set == "framed"].set_index("k")
x = d[d.set == "framed"].groupby(["k", "m"]).dice.mean().unstack()
print(x.groupby(pd.cut(g.w.loc[x.index], [0, 100, 200, 400, 2000])).agg(["mean", "size"]).round(3).to_string())
