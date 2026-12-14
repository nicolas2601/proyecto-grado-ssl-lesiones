"""Preregistered contrasts of docs/67 section 6. Validation only; paired patient bootstrap."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS, B, RNG_SEED = (42, 43, 44), 10000, 20261214


def load(root, arm, name):
    return pd.concat([pd.read_csv(Path(root) / arm / f"seed_{s}" / name).assign(seed=s) for s in SEEDS])


def paired(a, b, key, group, col, rng):
    """Mean of (a - b) after averaging seeds per item; percentile CI resampling groups."""
    m = lambda d: d.groupby([key, group])[col].mean()  # noqa: E731
    d = (m(a) - m(b)).dropna().reset_index()
    assert len(d) == a[key].nunique() == b[key].nunique()
    g = d.groupby(group)[col].agg(["sum", "count"]).to_numpy()
    s = g[rng.integers(0, len(g), (B, len(g)))].sum(1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return dict(diff=float(d[col].mean()), ci=[float(lo), float(hi)], n=len(d), groups=len(g))


def main(root):
    rng = np.random.default_rng(RNG_SEED)
    crops = {a: load(root, a, "val_free_crops.csv") for a in ("C", "Z", "E1")}
    clin = {a: load(root, a, "val_clinical.csv") for a in crops}
    derm = {a: load(root, a, "val_derm.csv") for a in crops}
    for d in derm.values():
        d["patient_id"] = d["img_id"]
    small = clin["C"].drop_duplicates("img_id").set_index("img_id").gt_area
    small = set(small[small <= small.quantile(1 / 3)].index)
    out = {"means": {}, "contrasts": {}}
    for a in crops:
        c, p = crops[a], clin[a]
        for t in (0.005, 0.02, 0.05):
            c[f"fired_{t}"] = (c.frac >= t).astype(float)
        p["empty"] = (p.pred_area == 0).astype(float)
        out["means"][a] = {
            **{f"fired_clean_{t}": float(c[c.clean][f"fired_{t}"].mean()) for t in (0.005, 0.02, 0.05)},
            "fired_all_0.005": float(c["fired_0.005"].mean()), "dice_clinical": float(p.dice.mean()),
            "dice_ack": float(p[p.diagnostic == "ACK"].dice.mean()),
            "dice_small": float(p[p.img_id.isin(small)].dice.mean()),
            "dice_derm": float(derm[a].dice.mean()), "empty": float(p["empty"].mean())}
    for x, y in (("E1", "C"), ("E1", "Z"), ("Z", "C")):
        cx, cy, px, py = crops[x], crops[y], clin[x], clin[y]
        r = {f"fired_clean_{t}": paired(cx[cx.clean], cy[cy.clean], "n", "patient_id", f"fired_{t}", rng)
             for t in (0.005, 0.02, 0.05)}
        r["fired_all_0.005"] = paired(cx, cy, "n", "patient_id", "fired_0.005", rng)
        r["dice_clinical"] = paired(px, py, "img_id", "patient_id", "dice", rng)
        r["dice_ack"] = paired(px[px.diagnostic == "ACK"], py[py.diagnostic == "ACK"], "img_id", "patient_id", "dice", rng)
        r["dice_small"] = paired(px[px.img_id.isin(small)], py[py.img_id.isin(small)], "img_id", "patient_id", "dice", rng)
        r["dice_derm"] = paired(derm[x], derm[y], "img_id", "patient_id", "dice", rng)
        r["empty"] = paired(px, py, "img_id", "patient_id", "empty", rng)
        out["contrasts"][f"{x}-{y}"] = r
    e = out["contrasts"]["E1-C"]
    out["decision"] = {
        "primary": e["fired_clean_0.005"]["ci"][1] < 0,
        "guards": all(e[k]["diff"] >= -0.01 for k in ("dice_clinical", "dice_derm", "dice_ack")) and e["empty"]["diff"] <= 0.01,
        "beats_zoom_arm": out["contrasts"]["E1-Z"]["fired_clean_0.005"]["ci"][1] < 0}
    (Path(root) / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
