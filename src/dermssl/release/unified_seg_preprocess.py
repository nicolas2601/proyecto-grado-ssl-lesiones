"""Standalone ONNX Runtime inference contract for the unified 50/50 DPT segmenter.

Reproduces the exact aspect-preserving square letterbox preprocessing and
bilinear probability postprocessing of
``scripts/train_unified_dpt_segmenter.py::predict_native_aspect`` using only
NumPy, Pillow, and (at inference time) ONNX Runtime.

Standalone on purpose: this file can be copied verbatim into a deployment
backend (e.g., VERA) without importing PyTorch, OpenCV, or the ``dermssl``
package. Do NOT apply morphological hair removal (black-hat + Telea) before
calling ``preprocess_image``.

Example:
    from PIL import Image
    from unified_seg_preprocess import load_session, predict_image

    sess = load_session("unified_dpt_vera_fp32.onnx")
    probs, mask = predict_image(sess, Image.open("lesion.jpg"))
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np
from PIL import Image

INPUT_NAME = "pixel_values"
OUTPUT_NAME = "logits"
INPUT_SIZE = 448
PATCH_MULTIPLE = 14
HAIR_REMOVAL = False
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_THRESHOLD = 0.5
CPU_PROVIDERS = ("CPUExecutionProvider",)

PREPROCESSING: Dict[str, Any] = {
    "mode": "aspect_preserving_letterbox_pad_square",
    "input_name": INPUT_NAME,
    "output_name": OUTPUT_NAME,
    "input_size": INPUT_SIZE,
    "patch_multiple": PATCH_MULTIPLE,
    "resize_interpolation": "PIL.Image.Resampling.BILINEAR",
    "hair_removal": HAIR_REMOVAL,
    "imagenet_mean": list(IMAGENET_MEAN),
    "imagenet_std": list(IMAGENET_STD),
    "pad_value_normalized": 0.0,
    "layout": "NCHW float32 (1, 3, 448, 448)",
    "output_activation": "unpad_to_valid_hw_then_bilinear_upsample_softmax_ch1_ge_0.5",
    "default_threshold": DEFAULT_THRESHOLD,
}


def compute_letterbox(
    width: int,
    height: int,
    input_size: int = INPUT_SIZE,
    multiple: int = PATCH_MULTIPLE,
) -> Tuple[int, int, int, int, int]:
    """Return ``(rw, rh, pad_w, pad_h, target)`` for aspect-preserving square padding."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: width={width}, height={height}")
    target = int(math.ceil(input_size / float(multiple)) * multiple)
    scale = float(target) / float(max(width, height))
    rw = max(1, min(target, int(round(width * scale))))
    rh = max(1, min(target, int(round(height * scale))))
    pad_w = target - rw
    pad_h = target - rh
    return rw, rh, pad_w, pad_h, target


def preprocess_image(
    image: Image.Image,
    input_size: int = INPUT_SIZE,
    multiple: int = PATCH_MULTIPLE,
) -> Tuple[np.ndarray, Dict[str, int]]:
    """Convert any RGB PIL image into a ``(1, 3, 448, 448)`` float32 letterbox tensor."""
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size
    rw, rh, pad_w, pad_h, target = compute_letterbox(
        orig_w, orig_h, input_size=input_size, multiple=multiple
    )
    resized = rgb.resize((rw, rh), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normed = np.transpose((arr - mean) / std, (2, 0, 1))

    canvas = np.zeros((1, 3, target, target), dtype=np.float32)
    canvas[0, :, :rh, :rw] = normed
    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "rw": rw,
        "rh": rh,
        "pad_w": pad_w,
        "pad_h": pad_h,
        "target": target,
    }
    return np.ascontiguousarray(canvas, dtype=np.float32), meta


def _bilinear_resize_2d_align_corners_false(
    src: np.ndarray, out_h: int, out_w: int
) -> np.ndarray:
    """Exact NumPy equivalent of ``torch.nn.functional.interpolate(..., mode='bilinear', align_corners=False)``."""
    in_h, in_w = src.shape
    if in_h == out_h and in_w == out_w:
        return src.astype(np.float32, copy=True)

    scale_y = np.float32(in_h) / np.float32(out_h)
    scale_x = np.float32(in_w) / np.float32(out_w)
    y_coords = (np.arange(out_h, dtype=np.float32) + np.float32(0.5)) * scale_y - np.float32(0.5)
    x_coords = (np.arange(out_w, dtype=np.float32) + np.float32(0.5)) * scale_x - np.float32(0.5)
    y_coords = np.clip(y_coords, np.float32(0.0), np.float32(in_h - 1))
    x_coords = np.clip(x_coords, np.float32(0.0), np.float32(in_w - 1))

    y0 = np.floor(y_coords).astype(np.int64)
    x0 = np.floor(x_coords).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)

    wy = (y_coords - y0.astype(np.float32))[:, None]
    wx = (x_coords - x0.astype(np.float32))[None, :]

    top = src[y0[:, None], x0[None, :]] * (1.0 - wx) + src[y0[:, None], x1[None, :]] * wx
    bot = src[y1[:, None], x0[None, :]] * (1.0 - wx) + src[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32, copy=False)


def postprocess_logits(
    logits: np.ndarray,
    meta: Dict[str, int],
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unpad valid region, apply foreground softmax, upsample to ``(orig_h, orig_w)``, and threshold."""
    arr = np.asarray(logits, dtype=np.float32)
    if arr.ndim != 4 or arr.shape[0] != 1 or arr.shape[1] != 2:
        raise ValueError(f"Expected logits shape (1, 2, H, W), got {arr.shape}")

    rh, rw = int(meta["rh"]), int(meta["rw"])
    orig_h, orig_w = int(meta["orig_h"]), int(meta["orig_w"])

    valid_logits = arr[0, :, :rh, :rw]
    shifted = valid_logits - np.max(valid_logits, axis=0, keepdims=True)
    exp_vals = np.exp(shifted)
    probs_fg = exp_vals[1] / np.sum(exp_vals, axis=0)

    probs_up = _bilinear_resize_2d_align_corners_false(probs_fg, orig_h, orig_w)
    mask = probs_up >= np.float32(threshold)
    return probs_up, mask


def load_session(
    onnx_path: str | Path,
    providers: Sequence[str] = CPU_PROVIDERS,
):
    """Create an ONNX Runtime inference session without importing PyTorch."""
    import onnxruntime as ort  # noqa: PLC0415

    return ort.InferenceSession(str(onnx_path), providers=list(providers))


def predict_image(
    sess: Any,
    image: Image.Image,
    threshold: float = DEFAULT_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run full aspect-preserving segmentation on one PIL image and return ``(probs_hw, mask_hw)``."""
    pixel_values, meta = preprocess_image(image)
    logits = sess.run([OUTPUT_NAME], {INPUT_NAME: pixel_values})[0]
    return postprocess_logits(logits, meta, threshold=threshold)
