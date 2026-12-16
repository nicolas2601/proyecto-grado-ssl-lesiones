"""Localizers with real objects (docs/68 section 18). LO replaces the distant photos of L1; LO2 adds to them.

Usage: train_localizer_obj.py preview | <LO|LO2> <seeds> [smoke]
"""
import multiprocessing as mp
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
import obj_sim  # noqa: E402
import train_localizer as L  # noqa: E402


def make_sample(job):
    kind, row, _, seed = job
    if not row.get("far"):
        return L.BASE_SAMPLE(job)
    obj_sim.far_sim.objects = obj_sim.OLD if row.get("old") else obj_sim.objects
    return obj_sim.sample((kind, row, seed), row.get("split", "train"))


def both_jobs(arm, seed, epoch, clin, derm, negs, a, rng):
    """The exact steps of L1 plus two object photos."""
    steps = L.epoch_jobs(arm, seed, epoch, clin, derm, negs, a, rng)
    obj = L.far_jobs(clin, negs, random.Random(seed * 7901 + epoch), 2 * len(steps), seed * 100 + epoch + 50)
    n = a.batch_size
    return [s[:n] + [(k, dict(r, old=True), c, sd) for k, r, c, sd in s[n:]] + obj[2 * i:2 * i + 2] for i, s in enumerate(steps)]


def preview():
    from PIL import Image
    from scipy import ndimage
    tr, _, _, _, negs, _ = L.A.load(L.paths())
    sh, a = Image.new("RGB", (8 * 196, 5 * 196)), []
    for i, j in enumerate(L.far_jobs(tr, negs, random.Random(5), 40, 3)):
        im, g = make_sample(j)
        im = im.copy()
        a.append(g.mean())
        im[ndimage.binary_dilation(g > 0, iterations=5) & ~ndimage.binary_dilation(g > 0, iterations=3)] = (0, 255, 0)
        sh.paste(Image.fromarray(im).resize((194, 194)), (i % 8 * 196, i // 8 * 196))
    sh.save(B / "dpt/loc/preview_obj.jpg", quality=92)
    print("empty", np.mean(np.array(a) == 0), "median area", np.median([x for x in a if x]))


def main():
    a = L.paths()
    a.out, arm = B / "dpt/locobj/runs", sys.argv[1]
    seeds = [int(s) for s in sys.argv[2].split(",")]
    if len(sys.argv) > 3:
        a.epochs, a.steps_per_epoch, a.eval_every, a.out = 1, 10, 1, B / "dpt/locobj/smoke"
    torch.set_num_threads(2)
    L.A.epoch_jobs, L.A.make_sample = {"LO": L.epoch_jobs, "LO2": both_jobs}[arm], make_sample
    data = L.A.load(a)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for s in seeds:
            L.A.run(arm, s, a, data, pool, torch.device("cuda"))


if __name__ == "__main__":
    preview() if sys.argv[1] == "preview" else main()
