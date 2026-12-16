"""Localizer LO: identical to train_localizer.py except that the distant photos contain real objects."""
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
    return obj_sim.sample((kind, row, seed), row.get("split", "train")) if row.get("far") else L.BASE_SAMPLE(job)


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
    a.out = B / "dpt/locobj/runs"
    seeds = [int(s) for s in sys.argv[1].split(",")]
    if len(sys.argv) > 2:
        a.epochs, a.steps_per_epoch, a.eval_every, a.out = 1, 10, 1, B / "dpt/locobj/smoke"
    torch.set_num_threads(2)
    L.A.epoch_jobs, L.A.make_sample = L.epoch_jobs, make_sample
    data = L.A.load(a)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for s in seeds:
            L.A.run("LO", s, a, data, pool, torch.device("cuda"))


if __name__ == "__main__":
    preview() if sys.argv[1] == "preview" else main()
