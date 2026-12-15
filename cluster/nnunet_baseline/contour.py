"""Contour metric of docs/66 section 13f: DPT (ONNX, regenerated) against nnU-Net (saved masks) on the test sets."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
OUT = B / "audit/contour"
SEEDS = (42, 43, 44)


def surface(a):
    return a & ~ndimage.binary_erosion(a, border_value=0)


def contour(m, g):
    rad = np.sqrt(g.sum() / np.pi)
    if not m.any():
        return dict(nsd10=0.0, nsd05=0.0, hd95=np.nan, empty=True)
    sm, sg = surface(m), surface(g)
    a = ndimage.distance_transform_edt(~sg)[sm]
    b = ndimage.distance_transform_edt(~sm)[sg]
    n = len(a) + len(b)
    return dict(nsd10=((a <= .1 * rad).sum() + (b <= .1 * rad).sum()) / n,
                nsd05=((a <= .05 * rad).sum() + (b <= .05 * rad).sum()) / n,
                hd95=np.percentile(np.r_[a, b], 95) / rad, empty=False)


def predict():
    import torch  # noqa: F401  loads the CUDA 12 libraries for onnxruntime
    import onnxruntime as ort
    sys.path.insert(0, str(B / "dpt/models"))
    import unified_seg_preprocess as U
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    for dom in ("clinical", "isic2018"):
        c = json.loads((B / f"work/test_images/{dom}/case_map.json").read_text())
        for s in SEEDS:
            sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
            assert sess.get_providers()[0] == "CUDAExecutionProvider"
            d = OUT / f"dpt_{s}/{dom}"
            d.mkdir(parents=True, exist_ok=True)
            for r in c:
                f = d / f"{r['case_key']}.png"
                if not f.exists():
                    Image.fromarray(U.predict_image(sess, Image.open(r["image_path"]).convert("RGB"))[1]).save(f)
            print(dom, s, flush=True)


def one(job):
    """Rows for one test image: every DPT seed and every available nnU-Net repetition."""
    sys.path.insert(0, str(B / "repo/src"))
    from dermssl.segmentation_baselines.nnunet_protocol import load_binary_mask
    dom, reps, r = job
    g = load_binary_mask(Path(r["mask_path"]))
    k, rows = r["case_key"] + ".png", []
    for model, srcs in (("DPT", [OUT / f"dpt_{s}/{dom}/{k}" for s in SEEDS]),
                        ("NN", [B / f"out/Dataset702/rep{i}/masks_{dom}/{k}" for i in reps])):
        for j, p in enumerate(srcs):
            m = np.asarray(Image.open(p).convert("L")) > 127
            assert m.shape == g.shape, (p, m.shape, g.shape)
            rows.append(dict(dom=dom, img_id=r["img_id"], group=r.get("patient_id", r["group_id"]), model=model, run=j,
                             area=g.mean(), dice=2 * (m & g).sum() / max(1, m.sum() + g.sum()), **contour(m, g)))
    return rows


def measure():
    from multiprocessing import Pool
    jobs = [(dom, reps, r) for dom, reps in (("clinical", (1, 2, 3)), ("isic2018", (1,)))
            for r in json.loads((B / f"work/test_images/{dom}/case_map.json").read_text())]
    with Pool(6) as pool:
        rows = [x for part in pool.imap(one, jobs, chunksize=8) for x in part]
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "contour_parallel.csv", index=False)
    for dom in ("clinical", "isic2018"):
        x = d[d.dom == dom]
        print(f"\n{dom}: empty predictions", x.groupby("model").empty.sum().to_dict())
        m = x.groupby(["img_id", "group", "model"])[["dice", "nsd10", "nsd05", "hd95", "area"]].mean().unstack("model")
        for k in ("dice", "nsd10", "nsd05", "hd95"):
            dd = (m[k].DPT - m[k].NN).dropna()
            g = dd.groupby(level="group").agg(["sum", "count"]).to_numpy() if dom == "clinical" else np.c_[dd.to_numpy(), np.ones(len(dd))]
            bs = g[np.random.default_rng(20261212).integers(0, len(g), (10000, len(g)))].sum(1)
            print(f"  {k}: DPT {m[k].DPT.mean():.4f} NN {m[k].NN.mean():.4f} diff {dd.mean():+.4f} "
                  f"[{np.percentile(bs[:, 0] / bs[:, 1], 2.5):+.4f}; {np.percentile(bs[:, 0] / bs[:, 1], 97.5):+.4f}] n={len(dd)}")
        size = pd.qcut(m["area"].DPT, 3, labels=["S", "M", "L"])
        print(pd.DataFrame({k: m[k].DPT - m[k].NN for k in ("dice", "nsd10")}).groupby(size.to_numpy(), observed=True).mean().round(4).to_string())


if __name__ == "__main__":
    predict() if sys.argv[1] == "predict" else measure()
