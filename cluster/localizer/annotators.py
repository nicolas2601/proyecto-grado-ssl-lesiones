"""Human area variation in IMA++ and the regression-to-the-mean check (docs/67 section 13c). Descriptive."""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
IMA = Path("/home/jovyan/work/dermlip_slic_v8/ima_plusplus")
SEEDS = (42, 43, 44)


def load(p, size=None):
    im = Image.open(p).convert("L")
    if size is not None and im.size != size:
        im = im.resize(size, Image.NEAREST)
    a = np.asarray(im)
    return a > (127 if a.max() > 1 else 0)


def dice(a, b):
    return 2 * (a & b).sum() / max(1, a.sum() + b.sum())


def one(job):
    """Areas per human mask; when the image is in ISIC 2018 also the official mask and the DPT masks."""
    k, files, row = job
    size = None
    off = dpt = None
    if row is not None:
        off = load(row["mask_path"])
        size = (off.shape[1], off.shape[0])
        dpt = [load(B / f"audit/contour/dpt_{s}/isic2018/{row['case_key']}.png") for s in SEEDS]
    hs = [(a, t, load(f, size)) for a, t, f in files]
    hs = [h for h in hs if h[2].any()]
    out = []
    ars = np.array([h[2].mean() for h in hs])
    for i, (a, t, m) in enumerate(hs):
        oth = np.delete(ars, i)
        out.append(dict(k=k, who=a, tool=t, kind="human", area=ars[i], ref=float(np.median(oth)) if len(oth) else np.nan,
                        med=float(np.median(ars)), same_as_official=bool(off is not None and dice(m, off) > .999)))
    if off is not None and len(hs):
        med = float(np.median(ars))
        others = [x for (_, _, m), x in zip(hs, ars) if dice(m, off) <= .999]
        out.append(dict(k=k, who="official", kind="official", area=off.mean(), ref=float(np.median(others)) if others else np.nan, med=med))
        out.append(dict(k=k, who="DPT", kind="DPT", area=float(np.mean([d.mean() for d in dpt])), ref=med, med=med,
                        inside=bool(ars.min() <= np.mean([d.mean() for d in dpt]) <= ars.max()), below=bool(np.mean([d.mean() for d in dpt]) < ars.min())))
    return out


def q(x):
    return " ".join("%.3f" % v for v in np.nanpercentile(x, [10, 25, 50, 75, 90])) + f"  n={len(x)}"


def trend(d, name):
    r = d.pred / d.ref
    for lab, key in (("by reference", d.ref), ("by geometric mean", np.sqrt(d.pred * d.ref)), ("by prediction", d.pred)):
        t = pd.qcut(key, 3, labels=["S", "M", "L"])
        print(f"  {name:22s} {lab:18s}", r.groupby(t, observed=True).median().round(3).to_dict())


def main():
    md = pd.read_csv(IMA / "scratch_seg_metadata.csv")
    md = md[~md.annotator.isin(["ST", "MV"]) & ~md.seg_filename.str.contains("_ST_|_MV_")]
    md["path"] = [IMA / "masks" / f for f in md.seg_filename]
    md = md[[p.exists() for p in md.path]].drop_duplicates(["ISIC_id", "mask_md5"])
    n = md.groupby("ISIC_id").annotator.nunique()
    multi = md[md.ISIC_id.isin(n[n >= 2].index)]
    official = {Path(r["img_id"]).stem: r for r in json.loads((B / "work/test_images/isic2018/case_map.json").read_text())}
    jobs = [(k, list(zip(g.annotator, g.tool, g.path)), official.get(k)) for k, g in multi.groupby("ISIC_id")]
    print("multi-annotator images", len(jobs), "| in ISIC 2018", sum(j[2] is not None for j in jobs), "| masks", len(multi), flush=True)
    with Pool(6) as p:
        d = pd.DataFrame([x for r in p.imap_unordered(one, jobs, chunksize=8) for x in r])
    d.to_csv(B / "audit/annotators.csv", index=False)
    d["ratio"] = d.area / d.ref
    img = d.drop_duplicates("k").set_index("k").med
    d["size"] = d.k.map(pd.qcut(img, 3, labels=["S", "M", "L"]))
    print("\nE1: area / median of the other humans, percentiles 10 25 50 75 90")
    for s in ("S", "M", "L"):
        for kind in ("human", "official", "DPT"):
            x = d[(d["size"] == s) & (d.kind == kind)].dropna(subset=["ratio"])
            if len(x):
                print(f"  {s} {kind:9s}", q(x.ratio))
    both = set(d[d.kind == "DPT"].k)
    print("same images only (in ISIC 2018), large:", "human", q(d[(d["size"] == "L") & (d.kind == "human") & d.k.isin(both)].dropna(subset=["ratio"]).ratio))
    x = d[d.kind == "DPT"]
    print("DPT inside human range / below all humans:", x.groupby("size", observed=True)[["inside", "below"]].agg(lambda v: np.mean(v.astype(float))).round(3).to_dict())
    h = d[(d.kind == "human") & (d["size"] == "L")].dropna(subset=["ratio"])
    print("large, by tool:", {t: (round(float(v.median()), 3), len(v)) for t, v in h.groupby("tool").ratio})
    lo, hi = np.percentile(h.ratio, [25, 75])
    m = x[x["size"] == "L"].ratio.median()
    print("E1 decision: DPT median %.3f, human IQR [%.3f; %.3f] ->" % (m, lo, hi), "within human variation" if lo <= m <= hi else "outside")
    print("\nE2: predicted / reference area, terciles built three ways")
    c = pd.read_csv(B / "audit/contour/contour_parallel.csv")
    ref = c[c.dom == "isic2018"].groupby("img_id").area.first()
    r = pd.concat([pd.read_csv(f) for f in sorted((B / "frozen/tisage_clinical_v8_results/unified_50_50_protocol_a").glob("seed_*/dermoscopy_test_predictions.csv"))])
    i = r.groupby("img_id").agg(pred=("pred_area", "mean"), ref=("gt_area", "first"))
    assert len(i) == len(ref)
    trend(i[i.pred > 0], "ISIC 2018 DPT")
    v = pd.concat([pd.read_csv(B / f"dpt/e1/runs/C/seed_{s}/val_clinical.csv") for s in SEEDS]).groupby("img_id").agg(pred=("pred_area", "mean"), ref=("gt_area", "first"))
    trend(v[v.pred > 0], "PAD validation C")


if __name__ == "__main__":
    main()
