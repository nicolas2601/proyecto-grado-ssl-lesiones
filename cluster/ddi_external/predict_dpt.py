"""Predict the DDI sets of docs/67 section 10 with C, E1 and the article DPT (ONNX); saves metrics and masks."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/models"), str(B / "repo/src")]
import onnxruntime as ort  # noqa: E402
import train_unified_dpt_segmenter as T  # noqa: E402
import unified_seg_preprocess as U  # noqa: E402

EXT, OUT = B / "ddi/ext", B / "ddi/out"
SETS, SEEDS = ("full", "framed", "skin", "wide"), (42, 43, 44)


def pad_val():
    c = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
    return c[(c.role == "val") & (c.domain == "clinical")]


def check(name, predict, ref, cases):
    """Gate: reproduce the stored PAD validation Dice of this very model before touching DDI."""
    d = [T.seg_metrics(predict(Image.open(r.image_path).convert("RGB")),
                       np.asarray(Image.open(r.mask_path).convert("L")) > 127)["dice"] - ref[r.img_id] for r in cases]
    print(name, "max |dDice| on PAD validation", max(map(abs, d)), "n", len(d), flush=True)
    assert max(map(abs, d)) < 2e-3


def run(name, predict, limit):
    for s in SETS:
        (OUT / "masks" / name / s).mkdir(parents=True, exist_ok=True)
        rows = []
        for p in sorted((EXT / s / "orig").glob("*.png"))[:limit]:
            gt = np.asarray(Image.open(EXT / s / "mask" / p.name)) > 127
            m = np.asarray(predict(Image.open(p).convert("RGB")), bool)
            rows.append(dict(img_id=p.name, **T.seg_metrics(m, gt)))
            Image.fromarray(m).save(OUT / "masks" / name / s / p.name)
        pd.DataFrame(rows).to_csv(OUT / f"{name}_{s}.csv", index=False)
    print(name, "done", flush=True)


def main(limit):
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    dev, cases = torch.device("cuda"), list(pad_val().itertuples())[: limit or None]
    model = T.build_tisage_dpt(B / "dpt/tisage", Path("/home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"), dev)
    for arm in ("C", "E1"):
        for s in SEEDS:
            r = B / f"dpt/e1/runs/{arm}/seed_{s}"
            model.head.load_state_dict(torch.load(r / "best.pt", map_location="cpu", weights_only=True)["head"], strict=True)
            model.eval()

            def f(im):
                return T.predict_native_aspect(model, im, dev) >= 0.5

            check(f"{arm}_{s}", f, pd.read_csv(r / "val_clinical.csv").set_index("img_id").dice, cases)
            run(f"{arm}_{s}", f, limit)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    for s in SEEDS:
        sess = ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"

        def f(im):
            return U.predict_image(sess, im)[1]

        check(f"ART_{s}", f, pd.read_csv(B / f"dpt/out_gpu/probes_s{s}.csv").set_index("img_id").base, cases)
        run(f"ART_{s}", f, limit)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
