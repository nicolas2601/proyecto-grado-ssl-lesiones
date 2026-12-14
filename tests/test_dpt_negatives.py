"""Guards of the lesion-free-crop experiment (docs/67, section 6)."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "cluster" / "dpt_negatives")]
import train_arms as A  # noqa: E402


@pytest.fixture
def rows(tmp_path):
    out = []
    for i in range(4):
        img, m = np.full((500, 600, 3), 150, np.uint8), np.zeros((500, 600), np.uint8)
        m[200:260, 300:380] = 255
        Image.fromarray(img).save(tmp_path / f"{i}.png")
        Image.fromarray(m).save(tmp_path / f"{i}_m.png")
        out.append(dict(image_path=str(tmp_path / f"{i}.png"), mask_path=str(tmp_path / f"{i}_m.png"),
                        x=0, y=0, side=180, rel_side=0.4))
    return out


def test_lesion_free_crop_has_no_foreground_and_zoom_has(rows):
    for s in range(20):
        _, neg = A.make_sample(("neg", rows[0], 392, s))
        assert not (neg == 1).any()
    assert np.mean([(A.make_sample(("zoom", rows[0], 392, s))[1] == 1).any() for s in range(20)]) > 0.8


def test_lesion_square_stays_inside_and_hits_lesion(rows):
    gt = np.asarray(Image.open(rows[0]["mask_path"])) > 0
    for s in range(200):
        x, y, k = A.lesion_square(gt, 0.4, random.Random(s))
        assert 0 <= x <= 600 - k and 0 <= y <= 500 - k and gt[y:y + k, x:x + k].any()


def test_base_batch_is_identical_across_arms(rows):
    a = SimpleNamespace(steps_per_epoch=5, batch_size=6, crop_size=392)
    j = {arm: A.epoch_jobs(arm, 42, 3, rows, rows, rows, a, random.Random(42)) for arm in A.ARMS}
    assert [s[:6] for s in j["C"]] == [s[:6] for s in j["Z"]] == [s[:6] for s in j["E1"]]
    assert [[k[0] for k in s[6:]] for s in j["E1"]] == [["zoom", "neg"]] * 5
    assert [s[6] for s in j["E1"]] == [s[6] for s in j["Z"]]


def test_samples_are_deterministic(rows):
    a, b = A.make_sample(("base", rows[1], 392, 7)), A.make_sample(("base", rows[1], 392, 7))
    assert all((x == y).all() for x, y in zip(a, b))
