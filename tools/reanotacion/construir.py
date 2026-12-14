"""Build the blinded re-annotation package (docs/67, section 8). Runs on the cluster."""
import base64
import glob
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/models"), str(B / "repo/src")]
import torch  # noqa: E402,F401  (loads the CUDA libraries onnxruntime needs)
import onnxruntime as ort  # noqa: E402
import unified_seg_preprocess as U  # noqa: E402
from dermssl.segmentation_baselines import nnunet_protocol as P  # noqa: E402

SEED, MAX_SIDE, QUALITY = 20261215, 1280, 88


def choose(a, rng):
    """Return ordered (img_id, repeat) pairs and the membership sets."""
    a = a.sort_values("img_id").reset_index(drop=True)
    used, rnd = set(), {}
    for name, d in (("ACK", a[a.dx == "ACK"]), ("other", a[a.dx != "ACK"])):
        ids = []
        for i in rng.permutation(len(d)):
            r = d.iloc[i]
            if r.group not in used:
                used.add(r.group)
                ids.append(r.img_id)
            if len(ids) == 25:
                break
        rnd[name] = ids
    worst = a[["nn_gt", "dpt_gt"]].max(axis=1)
    directed = a[(a.nn_dpt >= .75) & (worst < .6)].img_id.tolist()
    assert len(directed) == 21 and all(len(v) == 25 for v in rnd.values())
    first = sorted(set(rnd["ACK"] + rnd["other"] + directed))
    first = [first[i] for i in rng.permutation(len(first))]
    early = set(first[:len(first) - 20])
    rep = []
    for v in rnd.values():
        pool = [x for x in v if x in early]
        rep += [pool[i] for i in rng.permutation(len(pool))[:4]]
    rep = [rep[i] for i in rng.permutation(8)]
    tail = first[-12:]
    mixed = [(x, False) for x in tail] + [(x, True) for x in rep]
    order = [(x, False) for x in first[:-12]] + [mixed[i] for i in rng.permutation(len(mixed))]
    return order, rnd, directed


def jpeg(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    assert im.size == Image.open(path).size
    im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=QUALITY, subsampling=0)
    return im.size, base64.b64encode(b.getvalue()).decode()


def main(template, out):
    out = Path(out)
    (out / "clave/mascaras").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    agree = pd.read_csv(B / "audit/agreement_val.csv")
    order, rnd, directed = choose(agree, rng)
    c = pd.DataFrame(json.load(open(glob.glob(str(B / "work/nnUNet_raw/Dataset702_*/case_map.json"))[0])))
    train = c[(c.role == "train") & (c.domain == "clinical")].sort_values("img_id")
    practice = train.iloc[int(rng.integers(len(train)))]
    c = c.set_index("img_id")
    items, key = [], []
    for k, (img, rep) in enumerate([(practice.img_id, False)] + order):
        (w, h), data = jpeg(c.loc[img].image_path)
        code = "practica" if k == 0 else f"F{k:03d}"
        items.append(dict(id=code, w=w, h=h, src=data))
        r = agree[agree.img_id == img]
        key.append(dict(id=code, img_id=img, patient=c.loc[img].group_id, practice=k == 0, repeat=rep,
                        stratum=None if k == 0 else ("ACK" if r.dx.iloc[0] == "ACK" else "other"),
                        random=img in rnd["ACK"] + rnd["other"], directed=img in directed))
    pid = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
    html = Path(template).read_text(encoding="utf-8")
    assert html.count("/*DATOS*/null") == 1
    html = html.replace("/*DATOS*/null", json.dumps(dict(paquete=pid, fotos=items)))
    (out / "anotar-contornos.html").write_text(html, encoding="utf-8")
    ort.preload_dlls()
    ss = {s: ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"),
                                  providers=["CUDAExecutionProvider"]) for s in (42, 43, 44)}
    save = lambda m, n: Image.fromarray(m.astype(np.uint8) * 255).convert("1").save(out / "clave/mascaras" / n)  # noqa: E731
    for img in sorted({x["img_id"] for x in key if not x["practice"]}):
        q, st = c.loc[img], Path(img).stem
        g = P.load_binary_mask(Path(q.mask_path)).astype(bool)
        pn = P.lesion_probability(B / f"audit/valpred_702_1_best/{q.case_key}.npz")
        save(g, f"{st}__ref.png")
        save(P.upsample_bilinear(pn, g.shape[1], g.shape[0]) >= .5, f"{st}__nnunet.png")
        im = Image.open(q.image_path).convert("RGB")
        for s, sess in ss.items():
            save(U.predict_image(sess, im)[1], f"{st}__dpt{s}.png")
    meta = dict(paquete=pid, seed=SEED, ack_weight=73 / 295, fotos=key)
    (out / "clave/clave.json").write_text(json.dumps(meta, indent=1))
    print(pid, len(items), "directed&random", sum(x["random"] and x["directed"] and not x["repeat"] for x in key),
          "repeats", sum(x["repeat"] for x in key), round((out / "anotar-contornos.html").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
