"""Build the four DDI evaluation sets of docs/67 section 10. Never loads a model."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
DDI = Path("/home/jovyan/work/ddi-20261105/images")
OUT = B / "ddi/ext"
PAD_MEDIAN_AREA = 0.08961206279524742
SEED, SKIN, MARGIN = 20261214, 4, 0.06


def window_sum(a, s):
    c = np.pad(np.cumsum(np.cumsum(a.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    return c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]


def near_lesion(g):
    return ndimage.distance_transform_edt(~g) <= MARGIN * min(g.shape)


def framed_square(g, rng):
    h, w = g.shape
    side = min(max(16, int(round(np.sqrt(g.sum() / PAD_MEDIAN_AREA)))), h, w)
    ys, xs = np.nonzero(g)
    cy = (ys.min() + ys.max()) / 2 + rng.uniform(-.15, .15) * side
    cx = (xs.min() + xs.max()) / 2 + rng.uniform(-.15, .15) * side
    return int(np.clip(round(cx - side / 2), 0, w - side)), int(np.clip(round(cy - side / 2), 0, h - side)), side


def skin_square(lab, bad, side, rng):
    ok = (window_sum(bad, side) == 0) & (window_sum(lab == SKIN, side) >= 0.9 * side * side)
    ys, xs = np.nonzero(ok)
    if not len(ys):
        return None
    i = rng.integers(len(ys))
    return int(xs[i]), int(ys[i]), side


def widest_square(bad):
    lo, hi = 0, min(bad.shape)
    while lo < hi:
        m = (lo + hi + 1) // 2
        lo, hi = (m, hi) if (window_sum(bad, m) == 0).any() else (lo, m - 1)
    if lo < 0.25 * min(bad.shape):
        return None
    ys, xs = np.nonzero(window_sum(bad, lo) == 0)
    return int(xs[0]), int(ys[0]), lo


def main():
    meta = {r["DDI_file"][:-4]: r for r in csv.DictReader(open(DDI / "ddi_metadata.csv"))}
    files = {p.stem: p for p in sorted((B / "ddi/fedd/ddi_labels").rglob("*.npy"))}
    assert len(files) == 333
    rows = []
    for k in sorted(files):
        im = Image.open(DDI / f"{k}.png").convert("RGB")
        lab = np.asarray(Image.fromarray(np.load(files[k], allow_pickle=False).astype(np.uint8)).resize(im.size, 0))
        g, rng = lab == 1, np.random.default_rng([SEED, int(k)])
        fr, bad = framed_square(g, rng), near_lesion(g)
        boxes = {"full": None, "framed": fr, "skin": skin_square(lab, bad, fr[2], rng), "wide": widest_square(bad)}
        for s, b in boxes.items():
            if b is None and s != "full":
                continue
            x, y, w, h = (0, 0, *im.size) if b is None else (b[0], b[1], b[2], b[2])
            m = g[y:y + h, x:x + w]
            assert bool(m.any()) == (s in ("full", "framed")), (k, s)
            for d, a in (("orig", im.crop((x, y, x + w, y + h))), ("mask", Image.fromarray(m.astype(np.uint8) * 255))):
                (OUT / s / d).mkdir(parents=True, exist_ok=True)
                a.save(OUT / s / d / f"{k}.png")
            rows.append(dict(set=s, k=k, x=x, y=y, w=w, h=h, gt_area=m.mean(), kept=m.sum() / g.sum(),
                             skin_tone=meta[k]["skin_tone"], malignant=meta[k]["malignant"], disease=meta[k]["disease"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "sets.csv", index=False)
    print(d.groupby("set")[["w", "gt_area", "kept"]].describe(percentiles=[.05, .5, .95]).T.round(4).to_string())
    W = 190
    for s in ("skin", "wide"):
        q = d[d.set == s].reset_index(drop=True)
        for i in range(0, len(q), 48):
            sh = Image.new("RGB", (8 * W, 6 * W))
            for j, k in enumerate(q.k[i:i + 48]):
                t = Image.open(OUT / s / "orig" / f"{k}.png").resize((W - 2, W - 2))
                dr = ImageDraw.Draw(t)
                dr.rectangle((0, 0, 40, 11), fill=0)
                dr.text((2, 0), str(int(k)), fill=(255, 255, 0))
                sh.paste(t, ((j % 8) * W, (j // 8) * W))
            sh.save(OUT / f"review_{s}_{i // 48 + 1:02d}.jpg", quality=88)


def nnunet_inputs():
    sys.path.insert(0, str(B / "repo/src"))
    from dermssl.segmentation_baselines import nnunet_protocol as npr
    for s in ("full", "framed", "skin", "wide"):
        ks = sorted(p.stem for p in (OUT / s / "orig").glob("*.png"))
        rows = [npr.convert_case(npr.Case(f"{k}.png", "clinical", OUT / s / "orig" / f"{k}.png",
                                          OUT / s / "mask" / f"{k}.png", k), OUT / s / "images", None) for k in ks]
        (OUT / s / "case_map.json").write_text(json.dumps(rows))
        print(s, len(rows))


if __name__ == "__main__":
    main()
    nnunet_inputs()
