"""Post-hoc fairness check: nnU-Net input is never upscaled by the protocol, while the DPT letterboxes to 448.

Repeats the DDI predictions with small images upscaled so the long side is 512, as in most of its training data.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path.insert(0, str(B / "repo/cluster/nnunet_baseline"))
import run_cluster as R  # noqa: E402

for s in ("framed", "full", "skin"):
    src, dst = B / "ddi/ext" / s, B / "ddi/ext_up" / s
    (dst / "images").mkdir(parents=True, exist_ok=True)
    rows = json.loads((src / "case_map.json").read_text())
    for r in rows:
        k = 512 / max(r["orig_w"], r["orig_h"])
        r["nnunet_w"], r["nnunet_h"] = (max(1, round(r[f"orig_{a}"] * k)) for a in "wh")
        Image.open(r["image_path"]).convert("RGB").resize((r["nnunet_w"], r["nnunet_h"]), Image.BILINEAR).save(
            dst / "images" / f"{r['case_key']}_0000.png")
    (dst / "case_map.json").write_text(json.dumps(rows))
    for rep in (1, 2, 3):
        csv = B / f"ddi/out/NNUP_{rep}_{s}.csv"
        if csv.is_file():
            continue
        d, pred = B / f"out/Dataset702/rep{rep}", B / f"ddi/pred/up{rep}_{s}"
        R.predict(702, dst / "images", pred, json.loads((d / "receipt.json").read_text())["chosen_checkpoint"], d)
        R.sh(R.CLI + ["evaluate", "--case-map", dst / "case_map.json", "--pred-dir", pred, "--out-csv", csv])
        shutil.rmtree(pred)


def mean(p, runs, s, c="dice"):
    return pd.concat([pd.read_csv(B / f"ddi/out/{p}_{r}_{s}.csv").set_index("img_id")[c] for r in runs], axis=1).mean(axis=1)


info = pd.read_csv(B / "ddi/ext/sets.csv", dtype={"k": str})
info["img_id"] = info.k.str.zfill(6) + ".png"
ex = json.loads((B / "ddi/code/review_exclusions.json").read_text())
out = {}
for s in ("framed", "full"):
    a, n, u = mean("ART", (42, 43, 44), s), mean("NN", (1, 2, 3), s), mean("NNUP", (1, 2, 3), s)
    t = info[info.set == s].set_index("img_id").loc[a.index]
    o = {"ART": a.mean(), "NN": n.mean(), "NN_upscaled": u.mean()}
    for name, v in (("all", np.ones(len(a), bool)), ("I-II", t.skin_tone == 12), ("III-IV", t.skin_tone == 34), ("V-VI", t.skin_tone == 56)):
        x = (a - u)[np.asarray(v)].to_numpy()
        b = x[np.random.default_rng(20261214).integers(0, len(x), (10000, len(x)))].mean(axis=1)
        o[f"ART-NN_upscaled {name}"] = [x.mean(), *np.percentile(b, [2.5, 97.5])]
    g = pd.cut(t[["w", "h"]].max(axis=1), [0, 100, 200, 512, 9999]).astype(str)
    o["by_long_side"] = pd.DataFrame(dict(ART=a, NN=n, UP=u)).groupby(g).mean().round(4).assign(n=g.value_counts()).to_dict("index")
    out[s] = o
f = []
for r in (1, 2, 3):
    q = pd.read_csv(B / f"ddi/out/NNUP_{r}_skin.csv")
    f.append((q[~q.img_id.str[:-4].astype(int).isin(ex["skin_excluded"])].pred_area >= .005).mean())
out["skin_fired_NN_upscaled"] = float(np.mean(f))
(B / "ddi/out/nnunet_upscaled.json").write_text(json.dumps(out, indent=1, default=float))
print("RESULT", json.dumps(out, indent=1, default=float))
