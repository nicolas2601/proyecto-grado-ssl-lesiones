"""Decision of docs/67 section 13b: paired F - C on PAD and PH2 validation."""
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("/home/jovyan/work/nnunet_baseline_v1")
SEEDS = (42, 43, 44)


def load(root, arm, name):
    return pd.concat([pd.read_csv(root / arm / f"seed_{s}" / name).assign(seed=s) for s in SEEDS])


def per_image(d):
    return d.groupby("img_id").agg(dice=("dice", "mean"), pred=("pred_area", "mean"), garea=("gt_area", "first"), group=("patient_id", "first"))


f = per_image(load(B / "dpt/full/runs", "F", "val_clinical.csv"))
c = per_image(load(B / "dpt/e1/runs", "C", "val_clinical.csv"))
assert f.index.equals(c.index)
size = pd.qcut(c.garea, 3, labels=["S", "M", "L"])
rng = np.random.default_rng(20261215)


def ci(sel):
    d = (f.dice - c.dice)[sel]
    t = d.groupby(c.group[sel]).agg(["sum", "count"]).to_numpy()
    b = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
    return d.mean(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])


tot, lg, sm = ci(slice(None)), ci(size == "L"), ci(size == "S")
pf = load(B / "dpt/full/runs", "F", "val_derm.csv").groupby("img_id").dice.mean()
pc = load(B / "dpt/e1/runs", "C", "val_derm.csv").groupby("img_id").dice.mean()
for name, x in (("C", c), ("F", f)):
    print(name, "dice", round(x.dice.mean(), 4), "ratio by size", (x.pred / x.garea).groupby(size).median().round(3).to_dict(),
          "dice by size", x.dice.groupby(size).mean().round(4).to_dict())
print("total %+.4f [%+.4f; %+.4f] | large %+.4f [%+.4f; %+.4f] | small %+.4f [%+.4f; %+.4f] | PH2 %+.4f" % (*tot, *lg, *sm, pf.mean() - pc.mean()))
ok = lg[1] > 0 and tot[1] >= -.005 and sm[0] >= -.01 and pf.mean() - pc.mean() >= -.005
print("decision:", "adopt F" if ok else "F not adopted")
