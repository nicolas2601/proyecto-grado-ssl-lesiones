"""Arms of docs/67 section 13d: large lesions that come out short.

Every arm is the control C of section 9 (cluster/dpt_negatives/train_arms.py): same base batch
(3 clinical + 3 dermoscopy), seeds, learning rate, EMA and checkpoint rule (joint validation Dice).
Only the named change differs:

  CE   cross-entropy only (volume bias of soft Dice, Bertels et al. 2019, 2021)
  BD   (1 - a) * (0.5 CE + 0.5 Dice) + a * boundary loss (Kervadec et al. 2019, 2021),
       a ramps linearly per step from 0.01 to 0.5, signed distance in pixels of the crop
  EC   each clinical base sample, with p = 0.3, is first cut so that a photo edge crosses the lesion
  L45  control recipe with 45 epochs instead of 15
  K    combination fixed after the four arms (section 13d), built from the components above

Never loads a test split: A.load asserts the train/validation counts and patient disjointness.
"""
from __future__ import annotations

import copy
import json
import math
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
import train_arms as A  # noqa: E402
import train_localizer as L  # noqa: E402

T = A.T
BASE_SAMPLE = A.make_sample
EC_PROB, EC_CUT = 0.3, (0.10, 0.50)
ALPHA0, ALPHA1 = 0.01, 0.50
SPEC = {
    "CE": dict(loss="ce", ec=False, epochs=15),
    "BD": dict(loss="bd", ec=False, epochs=15),
    "EC": dict(loss="cedice", ec=True, epochs=15),
    "L45": dict(loss="cedice", ec=False, epochs=45),
}


def edge_cut(img: Image.Image, gt: np.ndarray, rng: random.Random):
    """Crop the photo so that one of its edges crosses the lesion, removing 10-50 % of its extent."""
    ys, xs = np.nonzero(gt)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    u = rng.uniform(*EC_CUT)
    side = rng.choice(("left", "right", "top", "bottom"))
    h, w = gt.shape
    box = [0, 0, w, h]
    if side == "left":
        box[0] = int(x0 + u * (x1 - x0))
    elif side == "right":
        box[2] = int(x1 - u * (x1 - x0))
    elif side == "top":
        box[1] = int(y0 + u * (y1 - y0))
    else:
        box[3] = int(y1 - u * (y1 - y0))
    if box[2] - box[0] < 32 or box[3] - box[1] < 32:
        return img, gt
    return img.crop(tuple(box)), gt[box[1]:box[3], box[0]:box[2]]


def make_sample(job):
    """Base sample, or, for EC jobs, an edge-cut clinical sample (deterministic per job seed)."""
    kind, row, crop_size, seed = job
    if kind != "ec":
        return BASE_SAMPLE(job)
    rng = random.Random(seed + 7)
    if rng.random() >= EC_PROB:
        return BASE_SAMPLE(("base", row, crop_size, seed))
    random.seed(seed)
    np.random.seed(seed % 2**32)
    img = Image.open(row["image_path"]).convert("RGB")
    gt = (np.asarray(Image.open(row["mask_path"]).convert("L")) > 127).astype(np.uint8)
    if gt.any():
        img, gt = edge_cut(img, gt, rng)
    im, m, _, _ = T.random_geo_crop(img, mask_np=gt, crop_size=crop_size)
    return np.asarray(T.mild_photometric(im), np.uint8), m.astype(np.int16)


def jobs_for(spec):
    def epoch_jobs(arm, seed, epoch, clin, derm, negs, a, rng):
        steps = A.epoch_jobs("C", seed, epoch, clin, derm, negs, a, rng)
        if not spec["ec"]:
            return steps
        half = a.batch_size // 2
        return [[("ec", r, cs, sd) if i < half else (k, r, cs, sd) for i, (k, r, cs, sd) in enumerate(s)] for s in steps]
    return epoch_jobs


def signed_distance(y: np.ndarray) -> np.ndarray:
    """Kervadec et al. signed distance of the lesion class: negative inside, positive outside, 0 on ignore."""
    out = np.zeros(y.shape, np.float32)
    for i, t in enumerate(y):
        pos = t == 1
        if pos.any():
            neg = ~pos
            out[i] = ndimage.distance_transform_edt(neg) * neg - (ndimage.distance_transform_edt(pos) - 1) * pos
        out[i][t == 255] = 0
    return out


def arm_loss(kind, logits, y, phi, alpha):
    if kind == "ce":
        return F.cross_entropy(logits.float(), y, ignore_index=255)
    base = T.supervised_ce_dice_loss(logits, y)
    if kind == "cedice":
        return base
    valid = (y != 255).float()
    p = F.softmax(logits.float(), dim=1)[:, 1]
    lb = (p * phi * valid).sum() / valid.sum().clamp_min(1)
    return (1 - alpha) * base + alpha * lb


def run(arm, spec, seed, a, data, pool, device, out_root):
    """Copy of train_arms.run with the loss and the epoch count of the arm."""
    out = Path(out_root) / arm / f"seed_{seed}"
    if (out / "DONE").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clin, derm, cval, dval, negs, _ = data
    T.seed_everything(seed)
    model = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), device)
    ema = copy.deepcopy(model).requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    epochs = spec["epochs"]
    total, step, best, rng, log = a.steps_per_epoch * epochs, 0, -1.0, random.Random(seed), []
    mean = torch.tensor(T.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(T.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    epoch_jobs = jobs_for(spec)
    for ep in range(1, epochs + 1):
        model.train()
        ema.eval()
        lb = []
        for _, items in A.stream(pool, epoch_jobs(arm, seed, ep, clin, derm, negs, a, rng)):
            x = torch.from_numpy(np.stack([i[0] for i in items])).to(device).permute(0, 3, 1, 2)
            x = (x.float() / 255.0 - mean) / std
            yn = np.stack([i[1] for i in items]).astype(np.int64)
            y = torch.from_numpy(yn).to(device)
            phi = torch.from_numpy(signed_distance(yn)).to(device) if spec["loss"] == "bd" else None
            alpha = ALPHA0 + (ALPHA1 - ALPHA0) * step / max(1, total - 1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p = model(x)
            loss = arm_loss(spec["loss"], p, y, phi, alpha)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{arm} s{seed} ep{ep}")
            lb.append(loss.item())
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
        rec = dict(epoch=ep, loss=float(np.mean(lb)), sec=round(time.time() - t0))
        if ep % a.eval_every == 0 or ep == epochs:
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
    (out / "DONE").write_text(json.dumps(dict(epoch=ck["epoch"], src=ck["src"], joint=ck["joint"], sec=round(time.time() - t0))))


def main():
    """usage: train_large.py ARM SEEDS [smoke]   e.g. train_large.py CE 42,43,44"""
    arm, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
    spec = dict(SPEC[arm]) if arm in SPEC else json.loads((B / "dpt/large/combined.json").read_text())
    a = L.paths()
    out_root = B / "dpt/large/runs"
    if len(sys.argv) > 3:
        spec["epochs"], a.steps_per_epoch, a.eval_every, out_root = 1, 10, 1, B / "dpt/large/smoke"
    torch.set_num_threads(2)
    A.make_sample = make_sample
    data = A.load(a)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for s in seeds:
            run(arm, spec, s, a, data, pool, torch.device("cuda"), out_root)


if __name__ == "__main__":
    main()
