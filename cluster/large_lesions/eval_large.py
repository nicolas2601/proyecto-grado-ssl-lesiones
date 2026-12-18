"""Per-photo Dice, NSD 10 % and area ratio for docs/67 section 13d.

  eval_large.py val ARM       PAD validation (295) and PH2 validation (39), three seeds
  eval_large.py confirm ARM   PAD test and ISIC 2018 test, only for C and the arm named in
                              dpt/large/selection.json, written after the validation decision

C is the control of section 9 (dpt/e1/runs/C). Same prediction as train_unified_dpt_segmenter
evaluate_dataframe: native aspect, longest side 448, threshold 0.5.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
SEEDS = (42, 43, 44)
OUT = B / "dpt/large/eval"


def run_dir(arm, seed):
    return (B / "dpt/e1/runs/C" if arm == "C" else B / "dpt/large/runs" / arm) / f"seed_{seed}"


def surface(a):
    return a & ~ndimage.binary_erosion(a, border_value=0)


def metrics(job):
    """Same contour definition as cluster/nnunet_baseline/contour.py (tolerance = 10 % of the equivalent radius)."""
    pred_path, mask_path = job
    m = np.asarray(Image.open(pred_path)) > 0
    g = np.asarray(Image.open(mask_path).convert("L")) > 127
    assert m.shape == g.shape, (pred_path, m.shape, g.shape)
    inter, s = (m & g).sum(), m.sum() + g.sum()
    r = dict(dice=2 * inter / s if s else 1.0, pred_area=m.mean(), gt_area=g.mean())
    rad = np.sqrt(g.sum() / np.pi)
    if m.any() and g.any():
        sm, sg = surface(m), surface(g)
        a = ndimage.distance_transform_edt(~sg)[sm]
        b = ndimage.distance_transform_edt(~sm)[sg]
        r["nsd10"] = ((a <= .1 * rad).sum() + (b <= .1 * rad).sum()) / (len(a) + len(b))
    else:
        r["nsd10"] = 0.0
    return r


def sets(mode):
    if mode == "val":
        import train_arms as A
        import train_localizer as L
        _, _, cval, dval, _, _ = A.load(L.paths())
        return {"pad_val": cval.assign(group=cval.patient_id), "ph2_val": dval.assign(group=dval.patient_id)}
    out = {}
    for dom, name in (("clinical", "pad_test"), ("isic2018", "isic2018_test")):
        d = pd.DataFrame(json.loads((B / f"work/test_images/{dom}/case_map.json").read_text()))
        d["group"] = d["patient_id"] if "patient_id" in d else d["group_id"]
        if dom == "isic2018":
            d["group"] = d["img_id"]
        out[name] = d
    return out


def main():
    mode, arm = sys.argv[1], sys.argv[2]
    assert mode in ("val", "confirm")
    if mode == "confirm":
        sel = json.loads((B / "dpt/large/selection.json").read_text())
        assert arm in ("C", sel["chosen"]), f"{arm} is not C nor the selected arm {sel['chosen']}"
    import train_arms as A
    T = A.T
    device = torch.device("cuda")
    import train_localizer as L
    a = L.paths()
    model = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), device)
    data = sets(mode)
    rows = []
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        for s in SEEDS:
            rd = run_dir(arm, s)
            assert (rd / "DONE").exists(), rd
            ck = torch.load(rd / "best.pt", map_location="cpu", weights_only=True)
            model.head.load_state_dict(ck["head"], strict=True)
            model.eval()
            for name, d in data.items():
                pdir = OUT / "masks" / arm / f"seed_{s}" / name
                pdir.mkdir(parents=True, exist_ok=True)
                jobs, meta = [], []
                for r in d.itertuples():
                    f = pdir / f"{Path(str(r.img_id)).stem}.png"
                    if not f.exists():
                        prob = T.predict_native_aspect(model, Image.open(r.image_path).convert("RGB"), device)
                        Image.fromarray(((prob >= 0.5) * 255).astype(np.uint8)).save(f)
                    jobs.append((str(f), r.mask_path))
                    meta.append(dict(set=name, arm=arm, seed=s, img_id=r.img_id, group=r.group))
                for mt, res in zip(meta, pool.map(metrics, jobs, chunksize=4)):
                    rows.append({**mt, **res})
                print(arm, s, name, len(jobs), flush=True)
    df = pd.DataFrame(rows)
    df["ratio"] = df.pred_area / df.gt_area
    f = OUT / f"{mode}_{arm}.csv"
    df.to_csv(f, index=False)
    print(f, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
