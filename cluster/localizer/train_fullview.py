"""Arm F of docs/67 section 13b: arm C plus two whole-photo views per step, as seen at inference."""
import multiprocessing as mp
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
import train_arms as A  # noqa: E402
import train_localizer as L  # noqa: E402

BASE_JOBS, BASE_SAMPLE = A.epoch_jobs, A.make_sample


def full_view(row, seed, size=392):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    T = A.T
    img = Image.open(row["image_path"]).convert("RGB")
    gt = np.asarray(Image.open(row["mask_path"]).convert("L")) > 127
    k = size / max(img.size)
    w, h = max(1, round(img.width * k)), max(1, round(img.height * k))
    img, m = img.resize((w, h), Image.BILINEAR), Image.fromarray(gt.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
    ops = [Image.FLIP_LEFT_RIGHT] * (random.random() < .5) + [Image.FLIP_TOP_BOTTOM] * (random.random() < .5)
    ops += [(Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270)[random.randrange(3)]] * (random.random() < .75)
    for op in ops:
        img, m = img.transpose(op), m.transpose(op)
    canvas = Image.new("RGB", (size, size), T.PAD_FILL_RGB)
    canvas.paste(img, (0, 0))
    y = np.full((size, size), 255, np.int16)
    y[:img.height, :img.width] = (np.asarray(m) > 127).astype(np.int16)
    return np.asarray(T.mild_photometric(canvas), np.uint8), y


def make_sample(job):
    kind, row, _, seed = job
    return full_view(row, seed) if kind == "full" else BASE_SAMPLE(job)


def epoch_jobs(arm, seed, epoch, clin, derm, negs, a, rng):
    steps = BASE_JOBS("C", seed, epoch, clin, derm, negs, a, rng)
    ex = random.Random(seed * 7907 + epoch)
    return [s + [("full", ex.choice(clin), 392, (seed * 100 + epoch) * 10_000_000 + i * 100 + 60 + j) for j in range(2)]
            for i, s in enumerate(steps)]


def main():
    a = L.paths()
    a.out = B / "dpt/full/runs"
    seeds = [int(s) for s in sys.argv[1].split(",")]
    if len(sys.argv) > 2:
        a.epochs, a.steps_per_epoch, a.eval_every, a.out = 1, 10, 1, B / "dpt/full/smoke"
    torch.set_num_threads(2)
    A.epoch_jobs, A.make_sample = epoch_jobs, make_sample
    data = A.load(a)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for s in seeds:
            A.run("F", s, a, data, pool, torch.device("cuda"))


if __name__ == "__main__":
    main()
