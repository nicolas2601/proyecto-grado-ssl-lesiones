"""Train the unified DPT with lesion-free crops (docs/67, section 6).

Arms: C (original batch), Z (C + 2 lesion zooms), E1 (C + 1 lesion-free zoom + 1 lesion zoom).
Reuses scripts/train_unified_dpt_segmenter.py unchanged. Never loads a test split.
Samples travel through pipes and every sample owns its seed, because the UNABIA container has a
64 MB /dev/shm and forbids signals.
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import multiprocessing as mp
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

import train_unified_dpt_segmenter as T

ARMS = ("C", "Z", "E1")
EXTRA_WEIGHT = 0.5


def lesion_square(gt: np.ndarray, rel_side: float, rng: random.Random):
    """Square of ``rel_side`` x short side that contains a random lesion pixel."""
    h, w = gt.shape
    side = max(16, min(int(round(rel_side * min(h, w))), min(h, w)))
    ys, xs = np.nonzero(gt)
    i = rng.randrange(len(ys))
    y = max(0, min(h - side, int(ys[i]) - rng.randrange(side)))
    x = max(0, min(w - side, int(xs[i]) - rng.randrange(side)))
    return x, y, side


def make_sample(job):
    """One augmented (uint8 HWC image, int16 mask) pair; deterministic for a given job."""
    kind, row, crop_size, seed = job
    random.seed(seed)
    np.random.seed(seed % 2**32)
    img = Image.open(row["image_path"]).convert("RGB")
    if kind == "neg":
        x, y, s = int(row["x"]), int(row["y"]), int(row["side"])
        img = img.crop((x, y, x + s, y + s))
        gt = np.zeros((s, s), np.uint8)
    else:
        gt = (np.asarray(Image.open(row["mask_path"]).convert("L")) > 127).astype(np.uint8)
        if kind == "zoom" and gt.any():
            x, y, s = lesion_square(gt, row["rel_side"], random)
            img = img.crop((x, y, x + s, y + s))
            gt = gt[y:y + s, x:x + s]
    im, m, _, _ = T.random_geo_crop(img, mask_np=gt, crop_size=crop_size)
    return np.asarray(T.mild_photometric(im), np.uint8), m.astype(np.int16)


def extra_loss(logits: torch.Tensor, target: torch.Tensor, kinds) -> torch.Tensor:
    """Mean per-image loss: cross-entropy for lesion-free crops, 0.5 CE + 0.5 Dice otherwise."""
    out = []
    for i, k in enumerate(kinds):
        lo, ta = logits[i:i + 1], target[i:i + 1]
        out.append(F.cross_entropy(lo.float(), ta, ignore_index=255) if k == "neg"
                   else T.supervised_ce_dice_loss(lo, ta))
    return torch.stack(out).mean()


def epoch_jobs(arm, seed, epoch, clin, derm, negs, a, rng):
    """Jobs per step. The six base jobs are identical across arms for the same seed."""
    bs, cs = a.batch_size, a.crop_size
    base = T.build_balanced_domain_epoch_records(clin, derm, a.steps_per_epoch, bs, rng)
    ex = random.Random(seed * 1000003 + epoch)
    rel = [n["rel_side"] for n in negs]
    steps = []
    for s in range(a.steps_per_epoch):
        sd = (seed * 100 + epoch) * 10_000_000 + s * 100
        jobs = [("base", r, cs, sd + i) for i, r in enumerate(base[s * bs:(s + 1) * bs])]
        z = [dict(ex.choice(clin), rel_side=ex.choice(rel)) for _ in range(2)]
        n = ex.choice(negs)
        if arm == "Z":
            jobs += [("zoom", z[0], cs, sd + 50), ("zoom", z[1], cs, sd + 51)]
        elif arm == "E1":
            jobs += [("zoom", z[0], cs, sd + 50), ("neg", n, cs, sd + 51)]
        steps.append(jobs)
    return steps


def stream(pool, steps, window=12):
    """Yield (kinds, samples) per step keeping ``window`` steps in flight."""
    q = collections.deque()
    it = iter(steps)

    def push():
        jobs = next(it, None)
        if jobs is not None:
            q.append((jobs, [pool.submit(make_sample, j) for j in jobs]))

    for _ in range(window):
        push()
    while q:
        jobs, fs = q.popleft()
        push()
        yield [j[0] for j in jobs], [f.result() for f in fs]


@torch.no_grad()
def free_crop_fractions(model, crops, device):
    """Predicted lesion fraction for every lesion-free validation crop."""
    model.eval()
    out = []
    for r in crops.itertuples():
        im = Image.open(r.image_path).convert("RGB").crop((r.x, r.y, r.x + r.side, r.y + r.side))
        frac = float((T.predict_native_aspect(model, im, device) >= 0.5).mean())
        out.append(dict(n=r.n, img_id=r.img_id, patient_id=r.patient_id, clean=r.clean, frac=frac))
    return pd.DataFrame(out)


def run(arm, seed, a, data, pool, device):
    out = Path(a.out) / arm / f"seed_{seed}"
    if (out / "DONE").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clin, derm, cval, dval, negs, crops_val = data
    T.seed_everything(seed)
    model = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), device)
    ema = copy.deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    total, step, best, rng, log = a.steps_per_epoch * a.epochs, 0, -1.0, random.Random(seed), []
    mean = torch.tensor(T.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(T.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    b = a.batch_size
    for ep in range(1, a.epochs + 1):
        model.train()
        ema.eval()
        lb, le = [], []
        for kinds, items in stream(pool, epoch_jobs(arm, seed, ep, clin, derm, negs, a, rng)):
            x = torch.from_numpy(np.stack([i[0] for i in items])).to(device).permute(0, 3, 1, 2)
            x = (x.float() / 255.0 - mean) / std
            y = torch.from_numpy(np.stack([i[1] for i in items]).astype(np.int64)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = model(x)
            loss = T.supervised_ce_dice_loss(p[:b], y[:b])
            lb.append(loss.item())
            if len(kinds) > b:
                e = extra_loss(p[b:], y[b:], kinds[b:])
                le.append(e.item())
                loss = loss + EXTRA_WEIGHT * e
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} s{seed} ep{ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            lr = max(1e-6, a.lr * 0.5 * (1 + math.cos(math.pi * step / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            m = min(1 - 1 / (step + 1), 0.996)
            with torch.no_grad():
                for q, qe in zip(model.parameters(), ema.parameters()):
                    if q.requires_grad:
                        qe.mul_(m).add_(q, alpha=1 - m)
        rec = dict(epoch=ep, loss_base=float(np.mean(lb)), loss_extra=float(np.mean(le)) if le else None,
                   sec=round(time.time() - t0))
        if ep % a.eval_every == 0 or ep == a.epochs:
            for name, cand in (("student", model), ("ema", ema)):
                c = float(T.evaluate_dataframe(cand, cval, device).dice.mean())
                d = float(T.evaluate_dataframe(cand, dval, device).dice.mean())
                rec[name] = dict(clinical=c, derm=d, joint=(c + d) / 2)
            src = "ema" if rec["ema"]["joint"] >= rec["student"]["joint"] else "student"
            if rec[src]["joint"] > best:
                best = rec[src]["joint"]
                head = (ema if src == "ema" else model).head.state_dict()
                torch.save({"head": head, "epoch": ep, "src": src, **rec[src]}, out / "best.pt")
        log.append(rec)
        print(arm, seed, json.dumps(rec), flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1))
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.head.load_state_dict(ck["head"], strict=True)
    T.evaluate_dataframe(model, cval, device).to_csv(out / "val_clinical.csv", index=False)
    T.evaluate_dataframe(model, dval, device).to_csv(out / "val_derm.csv", index=False)
    free_crop_fractions(model, crops_val, device).to_csv(out / "val_free_crops.csv", index=False)
    done = dict(epoch=ck["epoch"], src=ck["src"], joint=ck["joint"], sec=round(time.time() - t0))
    (out / "DONE").write_text(json.dumps(done))


def load(a):
    """Train/validation records only; asserts that no held-out patient enters training."""
    c = pd.DataFrame(json.loads(Path(a.case_map).read_text()))
    sp = pd.read_csv(a.splits)
    c["patient_id"] = c["group_id"]
    c = c.join(sp.set_index("img_id")[["diagnostic", "region"]], on="img_id")

    def sel(role, dom):
        return c[(c.role == role) & (c.domain == dom)].reset_index(drop=True)

    tr, va = sel("train", "clinical"), sel("val", "clinical")
    dtr, dva = sel("train", "dermoscopy"), sel("val", "dermoscopy")
    assert (len(tr), len(va), len(dtr), len(dva)) == (1485, 295, 156, 39)
    ex = json.loads(Path(a.exclusions).read_text())
    neg = pd.read_csv(Path(a.crops) / "train_candidates.csv")
    neg = neg[~neg.n.isin(ex["train_excluded"])].copy()
    neg["rel_side"] = [r.side / min(Image.open(r.image_path).size) for r in neg.itertuples()]
    nv = pd.read_csv(Path(a.crops) / "val_crops.csv")
    nv["clean"] = ~nv.n.isin(ex["val_excluded"])
    held = set(sp[sp.split != "train"].patient_id)
    assert not held & set(neg.patient_id) and not held & set(tr.patient_id)
    assert set(nv.img_id) <= set(va.img_id)
    print(f"neg train {len(neg)} | val crops clean {int(nv.clean.sum())}/{len(nv)}", flush=True)
    return tr.to_dict("records"), dtr.to_dict("records"), va, dva, neg.to_dict("records"), nv


def main():
    p = argparse.ArgumentParser()
    for k in ("tisage", "weights", "case-map", "splits", "exclusions", "crops", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=3)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    a.batch_size, a.crop_size, a.lr = 6, 392, 2e-4
    torch.set_num_threads(2)
    data = load(a)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as pool:
        for s in a.seeds:
            for arm in a.arms:
                run(arm, s, a, data, pool, torch.device("cuda"))


if __name__ == "__main__":
    main()
