"""Train the localizer: arm C of docs/67 plus two simulated distant photos per step (docs/68 section 7).

Base batch, seeds, schedule and checkpoint rule are those of cluster/dpt_negatives/train_arms.py, so the
finished C runs are its paired control. No DDI image is read here.
"""
import argparse
import multiprocessing as mp
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
import far_sim  # noqa: E402
import train_arms as A  # noqa: E402

EMPTY = 0.2
BASE_JOBS, BASE_SAMPLE = A.epoch_jobs, A.make_sample


def paths():
    return argparse.Namespace(tisage=B / "dpt/tisage", weights="/home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth",
                              case_map=B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json",
                              splits=B / "frozen/tisage_clinical_v8_results/splits/pad_ufes_valid_splits.csv",
                              exclusions=B / "dpt/e1/code/review_exclusions.json", crops=B / "dpt/e1", out=B / "dpt/loc/runs",
                              batch_size=6, crop_size=392, lr=2e-4, epochs=15, steps_per_epoch=200, eval_every=3)


def far_jobs(clin, negs, rng, n, seed):
    out = []
    for i in range(n):
        kind = "neg" if rng.random() < EMPTY else "far"
        row = dict(far=True, lesion=rng.choice(clin), bg=rng.choice(negs), decoys=[rng.choice(negs) for _ in range(rng.randint(1, 4))])
        out.append((kind, row, 392, seed * 1_000_000 + i))
    return out


def make_sample(job):
    kind, row, _, seed = job
    return far_sim.far_sample((kind, row, seed)) if row.get("far") else BASE_SAMPLE(job)


def epoch_jobs(arm, seed, epoch, clin, derm, negs, a, rng):
    steps = BASE_JOBS("C", seed, epoch, clin, derm, negs, a, rng)
    far = far_jobs(clin, negs, random.Random(seed * 7919 + epoch), 2 * len(steps), seed * 100 + epoch)
    return [s + far[2 * i:2 * i + 2] for i, s in enumerate(steps)]


def main():
    a = paths()
    seeds = [int(s) for s in sys.argv[1].split(",")]
    if len(sys.argv) > 2:  # smoke
        a.epochs, a.steps_per_epoch, a.eval_every, a.out = 1, 10, 1, B / "dpt/loc/smoke"
    torch.set_num_threads(2)
    A.epoch_jobs, A.make_sample = epoch_jobs, make_sample
    data = A.load(a)
    with ProcessPoolExecutor(3, mp_context=mp.get_context("spawn")) as pool:
        for s in seeds:
            A.run("L", s, a, data, pool, torch.device("cuda"))


if __name__ == "__main__":
    main()
