"""Descriptive breakdown of docs/68: share of the assisted gap recovered, by size, skin tone and malignancy."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("/home/jovyan/work/nnunet_baseline_v1/ddi")
half, v = sys.argv[1], sys.argv[2]
d = pd.read_csv(B / f"auto/{half}.csv", dtype={"k": str})
s = pd.read_csv(B / "auto/split.csv", dtype={"k": str}).set_index("k")
x = d.pivot_table(index="k", columns="v", values="dice")
x["assisted"] = pd.concat([pd.read_csv(B / f"out/ART_{r}_framed.csv").set_index("img_id").dice for r in (42, 43, 44)], axis=1).mean(axis=1).rename(lambda i: i[:-4])
x = x[["V0", v, "assisted"]].join(s)
g = x.assign(a=x[v] - x.V0, b=x.assisted - x.V0).groupby("group")[["a", "b"]].sum().to_numpy()
b = g[np.random.default_rng(20261215).integers(0, len(g), (10000, len(g)))].sum(1)
print("recovered %.3f [%.3f;%.3f]" % (g[:, 0].sum() / g[:, 1].sum(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])))
for c in ("size", "skin_tone", "malignant"):
    print(x.groupby(c)[["V0", v, "assisted"]].mean().round(3).assign(n=x.groupby(c).size()))
print("per seed", d.groupby(["v", "seed"]).dice.mean().unstack().round(4).to_dict("index"))
m = d.groupby(["k", "v"]).zero_overlap.mean().unstack()
print("photos missed in at least one seed", (m > 0).sum().to_dict(), "in all", (m == 1).sum().to_dict(), "of", len(m))
