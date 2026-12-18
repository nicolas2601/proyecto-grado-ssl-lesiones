"""Decision rule of docs/67 section 13d, fixed before training.

  analyze_large.py val       every finished arm against C on PAD and PH2 validation; after the four
                             base arms writes dpt/large/combined.json (or records that no combination
                             is run); after that writes dpt/large/selection.json
  analyze_large.py confirm   chosen arm against C on PAD test and ISIC 2018 test, once
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B = Path("/home/jovyan/work/nnunet_baseline_v1")
EV = B / "dpt/large/eval"
BASE_ARMS = ("CE", "BD", "EC", "L45")
SEED, NBOOT = 20261218, 10000


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def per_photo(df, name):
    d = df[df.set == name]
    return d.groupby("img_id").agg(dice=("dice", "mean"), nsd10=("nsd10", "mean"), pred=("pred_area", "mean"),
                                   garea=("gt_area", "first"), group=("group", "first"))


def boot(diff, groups, level=95):
    """Mean difference and cluster bootstrap percentile interval (ratio of sums per group)."""
    t = diff.groupby(groups).agg(["sum", "count"]).to_numpy()
    b = t[np.random.default_rng(SEED).integers(0, len(t), (NBOOT, len(t)))].sum(1)
    q = (100 - level) / 2
    return float(diff.mean()), *[float(v) for v in np.percentile(b[:, 0] / b[:, 1], [q, 100 - q])]


def compare(c, x, size):
    """Contrasts of one arm against C on one bank; size holds the tercil label of each photo."""
    assert c.index.equals(x.index)
    r = {}
    for k in ("dice", "nsd10"):
        r[f"{k}_total"] = boot(x[k] - c[k], c.group)
        for t in ("S", "M", "L"):
            sel = size == t
            r[f"{k}_{t}"] = boot((x[k] - c[k])[sel], c.group[sel])
    r["dice_L_99"] = boot((x.dice - c.dice)[size == "L"], c.group[size == "L"], 99)
    for nm, y in (("C", c), ("arm", x)):
        r[f"ratio_{nm}"] = (y.pred / y.garea).groupby(size, observed=True).median().round(4).to_dict()
        r[f"dice_{nm}"] = y.dice.groupby(size, observed=True).mean().round(4).to_dict()
    return r


def val():
    cdf = pd.read_csv(EV / "val_C.csv")
    c, cp = per_photo(cdf, "pad_val"), per_photo(cdf, "ph2_val")
    size = pd.qcut(c.garea, 3, labels=["S", "M", "L"])  # reference area, as in sections 13 and 13b
    gm = pd.qcut(np.sqrt(c.garea * c.pred), 3, labels=["S", "M", "L"])  # sensitivity, fixed from C
    out = dict(csv={"C": sha(EV / "val_C.csv")}, arms={})
    for arm in BASE_ARMS + ("K",):
        f = EV / f"val_{arm}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        x, xp = per_photo(df, "pad_val"), per_photo(df, "ph2_val")
        r = compare(c, x, size)
        r["sensitivity_geomean_dice_L"] = boot((x.dice - c.dice)[gm == "L"], c.group[gm == "L"])
        r["ph2_dice"] = float(xp.dice.mean() - cp.dice.mean())
        small_c, small_x = abs(r["ratio_C"]["S"] - 1), abs(r["ratio_arm"]["S"] - 1)
        r["criteria"] = dict(primary=r["dice_L"][1] > 0, total=r["dice_total"][0] >= -0.01,
                             ph2=r["ph2_dice"] >= -0.01, small_ratio=small_x <= small_c + 0.02)
        r["passes"] = all(r["criteria"].values())
        out["csv"][arm] = sha(f)
        out["arms"][arm] = r
        print(f"\n{arm}: passes={r['passes']} {r['criteria']}")
        for k in ("dice_total", "dice_L", "dice_L_99", "dice_S", "nsd10_L", "sensitivity_geomean_dice_L"):
            print("  %-28s %+.4f [%+.4f; %+.4f]" % (k, *r[k]))
        print("  ph2 %+.4f | ratio C %s | ratio arm %s" % (r["ph2_dice"], r["ratio_C"], r["ratio_arm"]))
    (EV / "val_summary.json").write_text(json.dumps(out, indent=1))
    done = [a for a in BASE_ARMS if a in out["arms"]]
    if len(done) < len(BASE_ARMS):
        print("\nwaiting for", sorted(set(BASE_ARMS) - set(done)))
        return
    win = [a for a in BASE_ARMS if out["arms"][a]["passes"]]
    comb = B / "dpt/large/combined.json"
    if len(win) >= 2 and not comb.exists():
        losses = [a for a in win if a in ("CE", "BD")]
        loss = max(losses, key=lambda a: out["arms"][a]["dice_L"][0]) if losses else None
        spec = dict(loss={"CE": "ce", "BD": "bd", None: "cedice"}[loss], ec="EC" in win,
                    epochs=45 if "L45" in win else 15, components=win)
        comb.write_text(json.dumps(spec, indent=1))
        print("\ncombined arm K fixed:", spec, "-> train it, evaluate it, run val again")
        return
    if len(win) >= 2 and "K" not in out["arms"]:
        print("\nwaiting for K")
        return
    cands = [a for a in out["arms"] if out["arms"][a]["passes"]]
    chosen = max(cands, key=lambda a: out["arms"][a]["dice_L"][0]) if cands else None
    sel = dict(chosen=chosen, passing=cands, contrasts=len(out["arms"]), summary_sha256=sha(EV / "val_summary.json"))
    (B / "dpt/large/selection.json").write_text(json.dumps(sel, indent=1))
    print("\nselection:", sel)


def confirm():
    sel = json.loads((B / "dpt/large/selection.json").read_text())
    arm = sel["chosen"]
    assert arm, "no arm passed validation: there is no confirmation"
    cdf, xdf = pd.read_csv(EV / "confirm_C.csv"), pd.read_csv(EV / f"confirm_{arm}.csv")
    out = dict(chosen=arm, csv={"C": sha(EV / "confirm_C.csv"), arm: sha(EV / f"confirm_{arm}.csv")}, sets={})
    for name in ("pad_test", "isic2018_test"):
        c, x = per_photo(cdf, name), per_photo(xdf, name)
        size = pd.qcut(c.garea, 3, labels=["S", "M", "L"])
        r = compare(c, x, size)
        r["improves_large"] = r["dice_L"][1] > 0
        out["sets"][name] = r
        print(f"\n{name} n={len(c)}: improves large={r['improves_large']}")
        for k in ("dice_total", "dice_L", "dice_S", "nsd10_L"):
            print("  %-12s %+.4f [%+.4f; %+.4f]" % (k, *r[k]))
        print("  ratio C %s | ratio %s %s" % (r["ratio_C"], arm, r["ratio_arm"]))
    p, i = out["sets"]["pad_test"]["improves_large"], out["sets"]["isic2018_test"]["improves_large"]
    out["reading"] = ("generalizes to expert masks" if p and i else
                      "copies the student tracing convention" if p else
                      "improves only on ISIC 2018" if i else "not confirmed")
    print("\nreading:", out["reading"])
    (EV / "confirm_summary.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    val() if sys.argv[1] == "val" else confirm()
