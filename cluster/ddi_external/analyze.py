"""Contrasts and fixed decision rule of docs/67 section 10. Written before the full DDI predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import beta

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path.insert(0, str(B / "repo/src"))
from dermssl.segmentation_baselines import nnunet_protocol as npr  # noqa: E402

OUT, N, RNG_SEED = B / "ddi/out", 10000, 20261214
SEEDS, REPS = (42, 43, 44), (1, 2, 3)
PAD_MEAN_AREA = 0.11712931654529445
BANDS = {12: "I-II", 34: "III-IV", 56: "V-VI"}


def load(prefix, runs, s, col):
    """Image x run table."""
    t = [pd.read_csv(OUT / f"{prefix}_{r}_{s}.csv").set_index("img_id")[col].rename(r) for r in runs]
    d = pd.concat(t, axis=1)
    assert not d.isna().any().any()
    return d


def ci(x):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(RNG_SEED).integers(0, len(x), (N, len(x)))].mean(1)
    return dict(mean=float(x.mean()), ci=[float(v) for v in np.percentile(b, [2.5, 97.5])], n=len(x))


def upper(k, n):
    return 1.0 if k == n else float(beta.ppf(.95, k + 1, n - k))


def main():
    meta = pd.read_csv(B / "ddi/ext/sets.csv", dtype={"k": str})
    info = meta[meta.set == "full"].assign(img_id=lambda d: d.k.str.zfill(6) + ".png").set_index("img_id")
    ex = json.loads((B / "ddi/code/review_exclusions.json").read_text())
    out = {"gate": {}, "models": {}}

    def kept(d, s):
        return d[~d.index.str[:-4].astype(int).isin(ex[f"{s}_excluded"])]

    for base in ("C", "ART"):
        g = {}
        for s in ("skin", "wide"):
            a, e = kept(load(base, SEEDS, s, "pred_area"), s), kept(load("E1", SEEDS, s, "pred_area"), s)
            f0 = (a >= .005).astype(float)
            f1 = f0 * (e > 0)
            g[s] = dict(original=ci(f0.mean(1)), gated=ci(f1.mean(1)), diff=ci((f1 - f0).mean(1)),
                        e1_alone=ci((e >= .005).mean(1)), per_seed=(f1 - f0).mean().round(4).tolist())
        for s in ("framed", "full"):
            a, e, d = (load(base, SEEDS, s, "pred_area"), load("E1", SEEDS, s, "pred_area"), load(base, SEEDS, s, "dice"))
            off = (a > 0) & (e == 0)
            anyoff = off.any(axis=1)
            i = info.loc[anyoff.index]
            g[s] = dict(dice_original=ci(d.mean(1)), dice_gated=ci(d.where(e > 0, 0).mean(1)),
                        dice_diff=ci((d.where(e > 0, 0) - d).mean(1)), original_empty=int((a == 0).any(axis=1).sum()),
                        silenced_any=int(anyoff.sum()), silenced_per_seed=off.sum().tolist(), silenced_upper95=upper(int(anyoff.sum()), len(off)),
                        silenced_with_overlap=int((off & (d > 0)).any(axis=1).sum()), silenced_malignant=f"{int((anyoff & i.malignant).sum())}/{int(i.malignant.sum())}",
                        silenced_by_band={b: f"{int(anyoff[i.skin_tone == t].sum())}/{int((i.skin_tone == t).sum())}" for t, b in BANDS.items()})
        ok = {s: g[s]["silenced_upper95"] <= .03 and g[s]["dice_diff"]["ci"][0] >= -.01 for s in ("framed", "full")}
        g["decision"] = dict(benefit=g["skin"]["diff"]["ci"][1] < 0, safe_framed=ok["framed"], safe_full=ok["full"])
        out["gate"][base] = g
    for s in ("framed", "full"):
        r = {}
        for m, runs in (("ART", SEEDS), ("C", SEEDS), ("E1", SEEDS), ("NN", REPS)):
            d = load(m, runs, s, "dice")
            x = d.mean(1)
            t = info.loc[x.index].skin_tone
            r[m] = dict(dice=ci(x), per_run=d.mean().round(4).tolist(), median=float(x.median()),
                        fail_lt_02=float((d < .2).mean().mean()), precision=float(load(m, runs, s, "precision").mean(1).mean()),
                        sensitivity=float(load(m, runs, s, "sensitivity").mean(1).mean()),
                        by_band={b: ci(x[t == k]) for k, b in BANDS.items()})
        a, n = load("ART", SEEDS, s, "dice").mean(1), load("NN", REPS, s, "dice").mean(1)
        assert a.index.equals(n.index)
        r["ART-NN"] = ci(a - n)
        r["ART-NN_by_band"] = {b: ci((a - n)[info.loc[a.index].skin_tone == k]) for k, b in BANDS.items()}
        fl = []
        for i in a.index:
            gt = np.asarray(Image.open(B / f"ddi/ext/{s}/mask/{i}")) > 127
            fl.append(npr.seg_metrics(npr.center_ellipse_mask(*gt.shape, PAD_MEAN_AREA), gt)["dice"])
        r["ellipse_floor"] = ci(fl)
        r["ART-ellipse"] = ci(a.to_numpy() - np.array(fl))
        out["models"][s] = r
    for s in ("skin", "wide"):
        out["models"][s] = {m: ci((kept(load(m, r, s, "pred_area"), s) >= .005).mean(1)) for m, r in (("ART", SEEDS), ("C", SEEDS), ("E1", SEEDS), ("NN", REPS))}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
