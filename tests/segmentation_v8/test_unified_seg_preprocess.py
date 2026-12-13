"""Parity and contract tests for standalone unified 50/50 ONNX preprocessing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from dermssl.release.unified_seg_preprocess import (
    HAIR_REMOVAL,
    INPUT_NAME,
    INPUT_SIZE,
    OUTPUT_NAME,
    postprocess_logits,
    predict_image,
    preprocess_image,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train_unified_dpt_segmenter.py"


def _load_train_module():
    spec = importlib.util.spec_from_file_location("train_unified_dpt_segmenter", TRAIN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "size",
    [
        (448, 448),
        (1022, 767),
        (768, 1024),
        (333, 501),
        (1920, 1080),
    ],
)
def test_preprocess_matches_training_script_bit_for_bit(size: tuple[int, int]) -> None:
    mod = _load_train_module()
    rng = np.random.default_rng(123 + size[0] + size[1])
    w, h = size
    pil_img = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")

    # Reference path from train_unified_dpt_segmenter.py::predict_native_aspect
    rw, rh, pad_w, pad_h = mod.compute_aspect_resize_and_pad(w, h, max_side=INPUT_SIZE)
    resized = pil_img.resize((rw, rh), Image.Resampling.BILINEAR)
    ref = mod.normalize_image(resized).unsqueeze(0)
    if pad_w > 0 or pad_h > 0:
        ref = F.pad(ref, (0, pad_w, 0, pad_h), value=0.0)

    got, meta = preprocess_image(pil_img)
    assert got.shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert got.dtype == np.float32
    assert (meta["rw"], meta["rh"], meta["pad_w"], meta["pad_h"]) == (rw, rh, pad_w, pad_h)
    np.testing.assert_allclose(got, ref.numpy(), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    "size",
    [
        (448, 448),
        (1022, 767),
        (768, 1024),
        (333, 501),
    ],
)
def test_postprocess_matches_torch_softmax_and_bilinear_interpolate(size: tuple[int, int]) -> None:
    rng = np.random.default_rng(777 + size[0])
    w, h = size
    pil_img = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8), mode="RGB")
    _, meta = preprocess_image(pil_img)

    logits_np = rng.normal(0.0, 2.5, size=(1, 2, INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
    probs_np, mask_np = postprocess_logits(logits_np, meta, threshold=0.5)

    # Exact PyTorch reference
    logits_t = torch.from_numpy(logits_np)
    probs_fg = F.softmax(logits_t, dim=1)[0, 1, : meta["rh"], : meta["rw"]]
    ref_probs = F.interpolate(
        probs_fg.unsqueeze(0).unsqueeze(0),
        size=(h, w),
        mode="bilinear",
        align_corners=False,
    )[0, 0].numpy()

    assert probs_np.shape == (h, w)
    assert mask_np.shape == (h, w)
    assert mask_np.dtype == np.bool_
    np.testing.assert_allclose(probs_np, ref_probs, rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(mask_np, ref_probs >= 0.5)


def test_predict_image_contract_with_stub_session() -> None:
    assert HAIR_REMOVAL is False

    class _StubSession:
        def __init__(self) -> None:
            self.seen_shape = None

        def run(self, output_names, feeds):
            assert output_names == [OUTPUT_NAME]
            x = feeds[INPUT_NAME]
            self.seen_shape = x.shape
            logits = np.zeros((1, 2, INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
            logits[0, 0, :, :] = 1.0
            logits[0, 1, :100, :100] = 3.0
            return [logits]

    sess = _StubSession()
    img = Image.new("RGB", (800, 600), color=(180, 140, 120))
    probs, mask = predict_image(sess, img)
    assert sess.seen_shape == (1, 3, INPUT_SIZE, INPUT_SIZE)
    assert probs.shape == (600, 800)
    assert mask.shape == (600, 800)
    assert bool(mask[0, 0]) is True
    assert bool(mask[-1, -1]) is False
