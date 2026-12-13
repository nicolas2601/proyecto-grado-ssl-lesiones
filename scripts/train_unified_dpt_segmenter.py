"""Unified dual-domain (Dermoscopy + Clinical) DINOv2-Base + DPT segmenter.

Trains a frozen DINOv2-Base backbone with a trainable DPT decoder (TiSage architecture)
using 50/50 balanced mini-batches from clinical smartphone photos (PAD-UFES-20 +
Zenodo 16535327 non-expert masks) and dermoscopy (PH2 / ISIC 2018), with optional
TiSage-DermLIP semi-supervised calibration, multi-seed replication (e.g., 42/43/44),
dual-domain paired evaluation, and ONNX export with numerical parity checks.

Usage (Colab or UNABIA):
    python scripts/train_unified_dpt_segmenter.py \\
        --tisage-repo /content/tisage_clinical/vendor/TiSage \\
        --dinov2-weights /content/tisage_clinical/pretrained/dinov2_vitb14_pretrain.pth \\
        --clinical-splits-csv /content/tisage_clinical/splits/pad_ufes_valid_splits.csv \\
        --derm-splits-csv /content/tisage_clinical/splits/derm_splits.csv \\
        --output-dir /content/tisage_clinical/runs/unified_50_50 \\
        --seeds 42 43 44 \\
        --export-onnx
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PAD_FILL_RGB = (124, 116, 104)
PATCH_SIZE = 14


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_aspect_resize_and_pad(
    width: int,
    height: int,
    max_side: int = 448,
    multiple: int = PATCH_SIZE,
    pad_to_square: bool = True,
) -> Tuple[int, int, int, int]:
    """Compute aspect-preserving target size (rw, rh) and right/bottom padding.

    When ``pad_to_square=True`` (default for ONNX-identical inference), pads to a
    fixed square ``(target, target)`` where ``target`` is rounded up to ``multiple``,
    preserving native aspect ratio while keeping DINOv2 positional embeddings static.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid dimensions: width={width}, height={height}")
    target = int(math.ceil(max_side / float(multiple)) * multiple)
    scale = float(target) / float(max(width, height))
    rw = max(1, min(target, int(round(width * scale))))
    rh = max(1, min(target, int(round(height * scale))))
    if pad_to_square:
        pad_w = target - rw
        pad_h = target - rh
    else:
        pad_w = (multiple - (rw % multiple)) % multiple
        pad_h = (multiple - (rh % multiple)) % multiple
    return rw, rh, pad_w, pad_h


def validate_disjoint_splits(
    df: pd.DataFrame,
    group_col: str,
    split_col: str = "split",
    label: str = "dataset",
) -> Dict[str, int]:
    """Assert strictly zero group overlap across train, val, and test splits."""
    required = {group_col, split_col, "image_path", "mask_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} CSV missing required columns: {sorted(missing)}")

    groups: Dict[str, set] = {}
    for split_name in ("train", "val", "test"):
        sub = df[df[split_col] == split_name]
        groups[split_name] = set(sub[group_col].astype(str))

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = groups[a] & groups[b]
        if overlap:
            raise AssertionError(
                f"{label} leakage detected between {a} and {b} on '{group_col}': "
                f"{len(overlap)} overlapping groups"
            )
    return {k: len(v) for k, v in groups.items()}


def validate_unlabeled_disjoint_from_eval(
    unlab_df: pd.DataFrame,
    clinical_df: Optional[pd.DataFrame],
    derm_df: Optional[pd.DataFrame],
    clinical_group_col: str = "patient_id",
    derm_group_col: str = "case_id",
) -> Dict[str, Any]:
    """Assert zero image-ID or group overlap between unlabeled pool and any val/test split."""
    if "image_path" not in unlab_df.columns:
        raise ValueError("unlabeled CSV missing required column: image_path")

    unlab_ids = set(
        unlab_df["img_id"].astype(str)
        if "img_id" in unlab_df.columns
        else unlab_df["image_path"].map(lambda p: Path(str(p)).name)
    )
    unlab_stems = {Path(x).stem for x in unlab_ids}

    for label, eval_df, gcol in (
        ("clinical", clinical_df, clinical_group_col),
        ("dermoscopy", derm_df, derm_group_col),
    ):
        if eval_df is None:
            continue
        heldout = eval_df[eval_df["split"].isin(["val", "test"])]
        if len(heldout) == 0:
            continue
        held_ids = set(
            heldout["img_id"].astype(str)
            if "img_id" in heldout.columns
            else heldout["image_path"].map(lambda p: Path(str(p)).name)
        )
        held_stems = {Path(x).stem for x in held_ids}
        id_overlap = (unlab_ids & held_ids) | (unlab_stems & held_stems)
        if id_overlap:
            raise AssertionError(
                f"Unlabeled pool leakage detected against {label} val/test IDs: "
                f"{len(id_overlap)} overlapping IDs (e.g. {sorted(id_overlap)[:3]})"
            )
        if gcol in unlab_df.columns and gcol in heldout.columns:
            u_groups = set(unlab_df[gcol].dropna().astype(str))
            h_groups = set(heldout[gcol].dropna().astype(str))
            grp_overlap = u_groups & h_groups
            if grp_overlap:
                raise AssertionError(
                    f"Unlabeled pool leakage detected against {label} val/test '{gcol}': "
                    f"{len(grp_overlap)} overlapping groups"
                )

    train_ids: set = set()
    train_stems: set = set()
    for eval_df in (clinical_df, derm_df):
        if eval_df is None:
            continue
        tr = eval_df[eval_df["split"] == "train"]
        if len(tr) == 0:
            continue
        t_ids = set(
            tr["img_id"].astype(str)
            if "img_id" in tr.columns
            else tr["image_path"].map(lambda p: Path(str(p)).name)
        )
        train_ids |= t_ids
        train_stems |= {Path(x).stem for x in t_ids}

    counts_by_domain: Dict[str, int] = {}
    if "domain" in unlab_df.columns:
        counts_by_domain = {str(k): int(v) for k, v in unlab_df["domain"].value_counts().items()}
    return {
        "total": int(len(unlab_df)),
        "by_domain": counts_by_domain,
        "zero_overlap_verified": True,
        "overlap_with_labeled_train_n": int(len((unlab_ids & train_ids) | (unlab_stems & train_stems))),
    }


def audit_prior_coverage(unlab_df: pd.DataFrame, prior_dir: Path) -> Dict[str, Any]:
    """Verify precomputed prior `.npy` files exist for unlabeled rows and fail loudly if empty."""
    matched_total = 0
    by_domain: Dict[str, Dict[str, int]] = {}
    for _, row in unlab_df.iterrows():
        dom = str(row.get("domain", "unspecified")).lower()
        by_domain.setdefault(dom, {"total": 0, "matched": 0})
        by_domain[dom]["total"] += 1
        raw_id = row.get("img_id")
        key = (
            str(raw_id)
            if raw_id is not None and not pd.isna(raw_id) and str(raw_id).strip()
            else str(row["image_path"])
        )
        p_col = row.get("prior_path")
        cand = (
            Path(str(p_col))
            if p_col is not None and not pd.isna(p_col) and str(p_col).strip()
            else prior_dir / f"{Path(key).stem}.npy"
        )
        if cand.is_file():
            matched_total += 1
            by_domain[dom]["matched"] += 1
    total = int(len(unlab_df))
    if total > 0 and matched_total == 0:
        raise FileNotFoundError(
            f"DermLIP prior guidance requested (--prior-dir={prior_dir}) but 0/{total} prior .npy files matched"
        )
    return {
        "prior_dir": str(prior_dir),
        "matched": matched_total,
        "total": total,
        "coverage_pct": round((100.0 * matched_total / total) if total > 0 else 0.0, 2),
        "by_domain": by_domain,
    }


def apply_synthetic_shadow(pil_img: Image.Image) -> Image.Image:
    """Apply a smooth directional illumination ramp to break luminance shortcuts."""
    arr = np.asarray(pil_img, dtype=np.float32)
    h, w, _ = arr.shape
    theta = random.uniform(0.0, 2.0 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy = (yy / max(h - 1, 1)) - 0.5
    xx = (xx / max(w - 1, 1)) - 0.5
    proj = xx * math.cos(theta) + yy * math.sin(theta)
    proj = (proj - proj.min()) / max(float(proj.max() - proj.min()), 1e-6)
    strength = random.uniform(0.45, 0.78)
    cutoff = random.uniform(0.2, 0.8)
    slope = random.uniform(3.0, 8.0)
    ramp = 1.0 / (1.0 + np.exp(-slope * (proj - cutoff)))
    factor = strength + (1.0 - strength) * ramp
    out = np.clip(arr * factor[..., None], 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out)


def _apply_color_jitter(
    pil_img: Image.Image,
    brightness: float,
    contrast: float,
    saturation: float,
) -> Image.Image:
    """PIL-only color jitter avoiding any torchvision runtime dependency."""
    img = pil_img
    ops = [
        (ImageEnhance.Brightness, brightness),
        (ImageEnhance.Contrast, contrast),
        (ImageEnhance.Color, saturation),
    ]
    random.shuffle(ops)
    for enhancer_cls, strength in ops:
        if strength > 0.0:
            factor = random.uniform(max(0.0, 1.0 - strength), 1.0 + strength)
            img = enhancer_cls(img).enhance(factor)
    return img


def mild_photometric(pil_img: Image.Image) -> Image.Image:
    """Mild photometric + shadow augmentation shared across labeled arms."""
    img = pil_img.copy()
    if random.random() < 0.5:
        img = _apply_color_jitter(img, brightness=0.25, contrast=0.25, saturation=0.25)
    if random.random() < 0.3:
        img = apply_synthetic_shadow(img)
    return img


def strong_photometric(pil_img: Image.Image) -> Image.Image:
    """Strong UniMatch-V2 / TiSage photometric + synthetic shadow augmentation."""
    img = pil_img.copy()
    if random.random() < 0.8:
        img = _apply_color_jitter(img, brightness=0.5, contrast=0.5, saturation=0.5)
    if random.random() < 0.2:
        img = ImageOps.grayscale(img).convert("RGB")
    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))
    if random.random() < 0.5:
        img = apply_synthetic_shadow(img)
    return img


def normalize_image(pil_img: Image.Image) -> torch.Tensor:
    """Convert PIL RGB image to ImageNet-normalized CHW float32 tensor."""
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    normed = np.transpose((arr - mean) / std, (2, 0, 1)).copy()
    return torch.from_numpy(normed)


def make_cutmix_box(size: int, prop_min: float = 0.15, prop_max: float = 0.45) -> torch.Tensor:
    """Generate a single rectangular CutMix binary mask of shape (size, size)."""
    mask = torch.zeros((size, size), dtype=torch.long)
    target_area = random.uniform(prop_min, prop_max) * float(size * size)
    aspect = random.uniform(0.5, 2.0)
    h = max(16, min(int(round(math.sqrt(target_area * aspect))), size - 1))
    w = max(16, min(int(round(math.sqrt(target_area / aspect))), size - 1))
    y0 = random.randint(0, size - h)
    x0 = random.randint(0, size - w)
    mask[y0 : y0 + h, x0 : x0 + w] = 1
    return mask


def random_geo_crop(
    pil_img: Image.Image,
    mask_np: Optional[np.ndarray] = None,
    prior_np: Optional[np.ndarray] = None,
    crop_size: int = 392,
    lesion_crop_prob: float = 0.70,
) -> Tuple[Image.Image, Optional[np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """Aspect-preserving scale, flip/rot90, and lesion-aware random crop."""
    base_max = int(round(448 * random.uniform(0.75, 1.35)))
    rw, rh, _, _ = compute_aspect_resize_and_pad(
        pil_img.size[0], pil_img.size[1], max_side=base_max, pad_to_square=False
    )
    img = pil_img.resize((rw, rh), Image.Resampling.BILINEAR)
    m_pil = (
        Image.fromarray((mask_np.astype(np.uint8) * 255)).resize((rw, rh), Image.Resampling.NEAREST)
        if mask_np is not None
        else None
    )
    p_pil = (
        Image.fromarray(np.clip(prior_np * 255.0, 0, 255).astype(np.uint8)).resize(
            (rw, rh), Image.Resampling.BILINEAR
        )
        if prior_np is not None
        else None
    )

    if random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if m_pil is not None:
            m_pil = m_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if p_pil is not None:
            p_pil = p_pil.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if m_pil is not None:
            m_pil = m_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if p_pil is not None:
            p_pil = p_pil.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    rot_k = random.choice((0, 1, 2, 3))
    if rot_k > 0:
        rot_op = (
            Image.Transpose.ROTATE_90,
            Image.Transpose.ROTATE_180,
            Image.Transpose.ROTATE_270,
        )[rot_k - 1]
        img = img.transpose(rot_op)
        if m_pil is not None:
            m_pil = m_pil.transpose(rot_op)
        if p_pil is not None:
            p_pil = p_pil.transpose(rot_op)

    w, h = img.size
    pad_w = max(0, crop_size - w)
    pad_h = max(0, crop_size - h)
    ignore = np.zeros((h + pad_h, w + pad_w), dtype=np.uint8)
    if pad_w > 0 or pad_h > 0:
        canvas = Image.new("RGB", (w + pad_w, h + pad_h), PAD_FILL_RGB)
        canvas.paste(img, (0, 0))
        img = canvas
        ignore[h:, :] = 255
        ignore[:, w:] = 255
        if m_pil is not None:
            mc = Image.new("L", (w + pad_w, h + pad_h), 0)
            mc.paste(m_pil, (0, 0))
            m_pil = mc
        if p_pil is not None:
            pc = Image.new("L", (w + pad_w, h + pad_h), 127)
            pc.paste(p_pil, (0, 0))
            p_pil = pc

    cw, ch = img.size
    m_arr = (np.asarray(m_pil) > 127).astype(np.int64) if m_pil is not None else None
    if m_arr is not None:
        m_arr[ignore == 255] = 255

    if m_arr is not None and random.random() < lesion_crop_prob and bool((m_arr == 1).any()):
        ys, xs = np.where(m_arr == 1)
        idx = random.randint(0, len(ys) - 1)
        cy, cx = int(ys[idx]), int(xs[idx])
        y0 = max(0, min(ch - crop_size, cy - crop_size // 2 + random.randint(-crop_size // 4, crop_size // 4)))
        x0 = max(0, min(cw - crop_size, cx - crop_size // 2 + random.randint(-crop_size // 4, crop_size // 4)))
    else:
        y0 = random.randint(0, ch - crop_size)
        x0 = random.randint(0, cw - crop_size)

    img_c = img.crop((x0, y0, x0 + crop_size, y0 + crop_size))
    ign_c = ignore[y0 : y0 + crop_size, x0 : x0 + crop_size]
    m_c = m_arr[y0 : y0 + crop_size, x0 : x0 + crop_size] if m_arr is not None else None
    p_c = (
        np.asarray(p_pil, dtype=np.float32)[y0 : y0 + crop_size, x0 : x0 + crop_size] / 255.0
        if p_pil is not None
        else None
    )
    return img_c, m_c, ign_c, p_c


def build_balanced_domain_epoch_records(
    clinical_rows: Sequence[Dict[str, Any]],
    derm_rows: Sequence[Dict[str, Any]],
    steps_per_epoch: int,
    batch_size: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Build an epoch list with exact 50/50 clinical/dermoscopy composition per batch."""
    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(f"Unified 50/50 mode requires an even batch_size >= 2, got {batch_size}")
    if not clinical_rows or not derm_rows:
        raise ValueError("Both clinical_rows and derm_rows must be non-empty for unified 50/50 mode")

    half = batch_size // 2
    total_per_domain = steps_per_epoch * half

    def sample_domain(rows: Sequence[Dict[str, Any]], n_target: int) -> List[Dict[str, Any]]:
        pool = list(rows)
        out: List[Dict[str, Any]] = []
        while len(out) < n_target:
            rng.shuffle(pool)
            out.extend(pool)
        return out[:n_target]

    c_list = sample_domain(clinical_rows, total_per_domain)
    d_list = sample_domain(derm_rows, total_per_domain)

    interleaved: List[Dict[str, Any]] = []
    for step in range(steps_per_epoch):
        start = step * half
        end = start + half
        interleaved.extend(c_list[start:end])
        interleaved.extend(d_list[start:end])
    return interleaved


class LabeledSegDataset(Dataset):
    """Labeled segmentation dataset with aspect-preserving clinical/derm augmentations."""

    def __init__(self, rows: Sequence[Dict[str, Any]], crop_size: int = 392) -> None:
        self.rows = list(rows)
        self.crop_size = crop_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        gt = (np.asarray(Image.open(row["mask_path"]).convert("L")) > 127).astype(np.uint8)
        img_c, m_c, _, _ = random_geo_crop(img, mask_np=gt, crop_size=self.crop_size)
        assert m_c is not None
        img_c = mild_photometric(img_c)
        return normalize_image(img_c), torch.from_numpy(m_c.copy()).long()


class UnlabeledTiSageDataset(Dataset):
    """Unlabeled dataset with weak + dual strong views, CutMix boxes, and optional DermLIP prior."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        crop_size: int = 392,
        prior_dir: Optional[Path] = None,
    ) -> None:
        self.rows = list(rows)
        self.crop_size = crop_size
        self.prior_dir = prior_dir

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        img = Image.open(row["image_path"]).convert("RGB")
        prior_np = None
        if self.prior_dir is not None:
            raw_id = row.get("img_id")
            key = (
                str(raw_id)
                if raw_id is not None and not pd.isna(raw_id) and str(raw_id).strip()
                else str(row["image_path"])
            )
            p_col = row.get("prior_path")
            prior_path = (
                Path(str(p_col))
                if p_col is not None and not pd.isna(p_col) and str(p_col).strip()
                else self.prior_dir / f"{Path(key).stem}.npy"
            )
            if prior_path.is_file():
                prior_np = np.load(prior_path).astype(np.float32)
        img_w, _, ign_c, p_c = random_geo_crop(
            img, mask_np=None, prior_np=prior_np, crop_size=self.crop_size
        )
        img_s1 = strong_photometric(img_w)
        img_s2 = strong_photometric(img_w)
        box1 = make_cutmix_box(self.crop_size)
        box2 = make_cutmix_box(self.crop_size)
        prior_t = (
            torch.from_numpy(p_c.copy()).float().unsqueeze(0)
            if p_c is not None
            else torch.full((1, self.crop_size, self.crop_size), -1.0, dtype=torch.float32)
        )
        return (
            normalize_image(img_w),
            normalize_image(img_s1),
            normalize_image(img_s2),
            torch.from_numpy(ign_c.copy()).long(),
            box1,
            box2,
            prior_t,
        )


def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Per-sample soft Dice loss ignoring padded border pixels."""
    valid = (target != ignore_index).float()
    probs_fg = F.softmax(logits.float(), dim=1)[:, 1] * valid
    tgt_fg = (target == 1).float() * valid
    inter = (probs_fg * tgt_fg).sum(dim=(1, 2))
    denom = probs_fg.sum(dim=(1, 2)) + tgt_fg.sum(dim=(1, 2))
    return 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()


def supervised_ce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Balanced 0.5 CE + 0.5 SoftDice loss for imbalanced binary lesion masks."""
    ce = F.cross_entropy(logits.float(), target, ignore_index=255)
    dl = soft_dice_loss(logits, target, ignore_index=255)
    return 0.5 * ce + 0.5 * dl


def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, Any]:
    """Compute exact binary segmentation metrics for a single image."""
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    tp = int((pred_b & gt_b).sum())
    fp = int((pred_b & ~gt_b).sum())
    fn = int((~pred_b & gt_b).sum())
    tn = int((~pred_b & ~gt_b).sum())
    dice = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
    sen = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    acc = (tp + tn) / max(tp + fp + fn + tn, 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sen,
        "specificity": spe,
        "accuracy": acc,
        "precision": prec,
        "pred_area": float(pred_b.mean()),
        "gt_area": float(gt_b.mean()),
        "zero_overlap": tp == 0,
    }


def bootstrap_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Return (mean, ci95_low, ci95_high) via deterministic percentile bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty sequence")
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)


def build_tisage_dpt(tisage_repo: Path, dinov2_weights: Path, device: torch.device) -> nn.Module:
    """Instantiate official TiSage DPT with frozen DINOv2-Base backbone."""
    repo_str = str(tisage_repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from model.semseg.dpt import DPT  # type: ignore[import-not-found]

    model = DPT(encoder_size="base", nclass=2, features=128, out_channels=[96, 192, 384, 768])
    state_dict = torch.load(dinov2_weights, map_location="cpu", weights_only=True)
    model.backbone.load_state_dict(state_dict, strict=True)
    model.lock_backbone()
    return model.to(device)


@torch.no_grad()
def predict_native_aspect(
    model: nn.Module,
    pil_img: Image.Image,
    device: torch.device,
    max_side: int = 448,
) -> np.ndarray:
    """Run aspect-preserving inference padded to multiples of 14 without hair removal."""
    orig_w, orig_h = pil_img.size
    rw, rh, pad_w, pad_h = compute_aspect_resize_and_pad(orig_w, orig_h, max_side=max_side)
    resized = pil_img.resize((rw, rh), Image.Resampling.BILINEAR)
    x = normalize_image(resized).unsqueeze(0).to(device)
    if pad_w > 0 or pad_h > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h), value=0.0)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        logits = model(x)
    probs_fg = F.softmax(logits.float(), dim=1)[0, 1, :rh, :rw]
    probs_up = F.interpolate(
        probs_fg.unsqueeze(0).unsqueeze(0),
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    return probs_up.cpu().numpy()


@torch.no_grad()
def evaluate_dataframe(
    model: nn.Module,
    df_eval: pd.DataFrame,
    device: torch.device,
    max_side: int = 448,
) -> pd.DataFrame:
    """Evaluate a DPT model on every row of df_eval and return per-image metrics."""
    model.eval()
    rows: List[Dict[str, Any]] = []
    for _, r in df_eval.iterrows():
        img = Image.open(r["image_path"]).convert("RGB")
        gt = np.asarray(Image.open(r["mask_path"]).convert("L")) > 127
        prob = predict_native_aspect(model, img, device=device, max_side=max_side)
        metrics = seg_metrics(prob >= 0.5, gt)
        rec = {
            "img_id": str(r.get("img_id", Path(str(r["image_path"])).name)),
            **metrics,
        }
        for col in ("patient_id", "region", "diagnostic", "is_hard_region"):
            if col in r and not pd.isna(r[col]):
                rec[col] = r[col]
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize_eval_df(eval_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize overall, hard-anatomy (if present), and failure metrics with 95% CIs."""
    dice_m, dice_lo, dice_hi = bootstrap_ci(eval_df["dice"].tolist())
    iou_m, iou_lo, iou_hi = bootstrap_ci(eval_df["iou"].tolist())
    sen_m, _, _ = bootstrap_ci(eval_df["sensitivity"].tolist())
    spe_m, _, _ = bootstrap_ci(eval_df["specificity"].tolist())
    acc_m, _, _ = bootstrap_ci(eval_df["accuracy"].tolist())
    out: Dict[str, Any] = {
        "n": int(len(eval_df)),
        "dice": dice_m,
        "dice_ci95": [dice_lo, dice_hi],
        "iou": iou_m,
        "iou_ci95": [iou_lo, iou_hi],
        "sensitivity": sen_m,
        "specificity": spe_m,
        "accuracy": acc_m,
        "fail_lt20_pct": float((eval_df["dice"] < 0.20).mean()) * 100.0,
        "zero_overlap": int(eval_df["zero_overlap"].sum()),
    }
    if "is_hard_region" in eval_df.columns:
        hard = eval_df[eval_df["is_hard_region"] == 1]
        flat = eval_df[eval_df["is_hard_region"] == 0]
        if len(hard) > 0:
            hd, hlo, hhi = bootstrap_ci(hard["dice"].tolist())
            out["hard_anatomy_dice"] = hd
            out["hard_anatomy_dice_ci95"] = [hlo, hhi]
            out["hard_anatomy_n"] = int(len(hard))
        if len(flat) > 0:
            fd, flo, fhi = bootstrap_ci(flat["dice"].tolist())
            out["flat_skin_dice"] = fd
            out["flat_skin_dice_ci95"] = [flo, fhi]
            out["flat_skin_n"] = int(len(flat))
    return out


class _ONNXDPTWrapper(nn.Module):
    """Thin export wrapper exposing clean single-tensor forward for ONNX Runtime."""

    def __init__(self, dpt_model: nn.Module) -> None:
        super().__init__()
        self.dpt_model = dpt_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.dpt_model(pixel_values, comp_drop=False)


def export_verified_onnx(
    model: nn.Module,
    onnx_path: Path,
    max_side: int = 448,
    parity_atol: float = 2e-3,
) -> Dict[str, Any]:
    """Export DPT model to fixed-square letterbox ONNX and verify PyTorch/ORT parity."""
    import onnxruntime as ort  # type: ignore[import-not-found]

    target = int(math.ceil(max_side / float(PATCH_SIZE)) * PATCH_SIZE)
    model_cpu = copy.deepcopy(model).cpu().eval().float()
    wrapper = _ONNXDPTWrapper(model_cpu).eval()
    dummy = torch.randn(1, 3, target, target, dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(onnx_path),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=18,
        do_constant_folding=True,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    parity_checks = []
    # Verify exact parity across square, letterboxed landscape, and letterboxed portrait inputs
    for label, (orig_w, orig_h) in (
        ("square_1_1", (600, 600)),
        ("landscape_4_3", (1022, 767)),
        ("portrait_3_4", (768, 1024)),
    ):
        rw, rh, pad_w, pad_h = compute_aspect_resize_and_pad(
            orig_w, orig_h, max_side=target, pad_to_square=True
        )
        rng_t = torch.randn(1, 3, rh, rw, dtype=torch.float32)
        x = F.pad(rng_t, (0, pad_w, 0, pad_h), value=0.0)
        with torch.no_grad():
            pt_out = wrapper(x).numpy()
        ort_out = sess.run(["logits"], {"pixel_values": x.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        parity_checks.append(
            {
                "case": label,
                "valid_hw": [rh, rw],
                "tensor_shape": list(x.shape),
                "max_abs_diff": max_diff,
            }
        )
        if max_diff > parity_atol:
            raise RuntimeError(
                f"ONNX parity check failed for {label}: max_abs_diff={max_diff:.6f} > {parity_atol}"
            )

    manifest = {
        "onnx_path": str(onnx_path),
        "onnx_sha256": sha256_file(onnx_path),
        "opset_version": 18,
        "preprocess": {
            "mode": "aspect_preserving_letterbox_pad_square",
            "input_size": target,
            "patch_multiple": PATCH_SIZE,
            "hair_removal": False,
            "imagenet_mean": list(IMAGENET_MEAN),
            "imagenet_std": list(IMAGENET_STD),
            "output_activation": "unpad_to_valid_hw_then_bilinear_upsample_softmax_ch1_ge_0.5",
        },
        "parity_checks": parity_checks,
        "parity_verified": True,
    }
    (onnx_path.parent / "export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def train_single_seed(
    seed: int,
    args: argparse.Namespace,
    clinical_df: Optional[pd.DataFrame],
    derm_df: Optional[pd.DataFrame],
    unlab_rows: Optional[List[Dict[str, Any]]],
    device: torch.device,
) -> Dict[str, Any]:
    """Train one seed, select best checkpoint on joint/active val Dice, evaluate on test splits."""
    seed_everything(seed)
    t0 = time.time()
    seed_dir = Path(args.output_dir) / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    model = build_tisage_dpt(Path(args.tisage_repo), Path(args.dinov2_weights), device)
    model_ema = copy.deepcopy(model)
    for p in model_ema.parameters():
        p.requires_grad = False

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    clin_train = (
        clinical_df[clinical_df["split"] == "train"].to_dict("records")
        if clinical_df is not None
        else []
    )
    derm_train = (
        derm_df[derm_df["split"] == "train"].to_dict("records")
        if derm_df is not None
        else []
    )
    clin_val = (
        clinical_df[clinical_df["split"] == "val"].reset_index(drop=True)
        if clinical_df is not None
        else None
    )
    derm_val = (
        derm_df[derm_df["split"] == "val"].reset_index(drop=True)
        if derm_df is not None
        else None
    )

    unlab_clin_rows: List[Dict[str, Any]] = []
    unlab_derm_rows: List[Dict[str, Any]] = []
    unlab_balanced_50_50 = False
    unlab_loader = None
    prior_dir = Path(args.prior_dir) if args.prior_dir else None
    if unlab_rows:
        unlab_clin_rows = [r for r in unlab_rows if str(r.get("domain", "")).lower() == "clinical"]
        unlab_derm_rows = [r for r in unlab_rows if str(r.get("domain", "")).lower() == "dermoscopy"]
        if args.domain_mode == "unified_50_50" and unlab_clin_rows and unlab_derm_rows:
            unlab_balanced_50_50 = True
        else:
            ds_u = UnlabeledTiSageDataset(unlab_rows, crop_size=args.crop_size, prior_dir=prior_dir)
            unlab_loader = DataLoader(
                ds_u, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True
            )

    steps_per_epoch = args.steps_per_epoch
    total_iters = steps_per_epoch * args.epochs
    global_step = 0
    best_val_score = -1.0
    best_ckpt = seed_dir / "best.pt"
    best_meta: Dict[str, Any] = {}
    epoch_rng = random.Random(seed)
    unlab_epoch_rng = random.Random(seed + 10007)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    for epoch in range(1, args.epochs + 1):
        if args.domain_mode == "unified_50_50":
            epoch_rows = build_balanced_domain_epoch_records(
                clin_train, derm_train, steps_per_epoch, args.batch_size, epoch_rng
            )
            shuffle_l = False
        elif args.domain_mode == "clinical_only":
            epoch_rows = clin_train
            shuffle_l = True
        else:
            epoch_rows = derm_train
            shuffle_l = True

        loader_l = DataLoader(
            LabeledSegDataset(epoch_rows, crop_size=args.crop_size),
            batch_size=args.batch_size,
            shuffle=shuffle_l,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )
        if unlab_balanced_50_50:
            u_epoch_rows = build_balanced_domain_epoch_records(
                unlab_clin_rows, unlab_derm_rows, steps_per_epoch, args.batch_size, unlab_epoch_rng
            )
            active_unlab_loader: Optional[DataLoader] = DataLoader(
                UnlabeledTiSageDataset(u_epoch_rows, crop_size=args.crop_size, prior_dir=prior_dir),
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
                drop_last=True,
            )
            unlab_iter = iter(active_unlab_loader)
        else:
            active_unlab_loader = unlab_loader
            unlab_iter = iter(active_unlab_loader) if active_unlab_loader is not None else None
        u_ramp = min(1.0, epoch / 2.0)

        model.train()
        model_ema.eval()
        losses_x: List[float] = []
        losses_u: List[float] = []

        for step, (img_x, mask_x) in enumerate(loader_l):
            if step >= steps_per_epoch:
                break
            img_x = img_x.to(device, non_blocking=True)
            mask_x = mask_x.to(device, non_blocking=True)

            if unlab_iter is not None:
                try:
                    img_u_w, img_u_s1, img_u_s2, ign_u, box1, box2, prior_fg = next(unlab_iter)
                except StopIteration:
                    assert active_unlab_loader is not None
                    unlab_iter = iter(active_unlab_loader)
                    img_u_w, img_u_s1, img_u_s2, ign_u, box1, box2, prior_fg = next(unlab_iter)

                img_u_w = img_u_w.to(device, non_blocking=True)
                img_u_s1 = img_u_s1.to(device, non_blocking=True)
                img_u_s2 = img_u_s2.to(device, non_blocking=True)
                ign_u = ign_u.to(device, non_blocking=True)
                box1 = box1.to(device, non_blocking=True)
                box2 = box2.to(device, non_blocking=True)
                prior_fg = prior_fg.to(device, non_blocking=True)

                with torch.no_grad(), torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    teacher_probs = F.softmax(model_ema(img_u_w).detach().float(), dim=1)
                    conf_u_w, mask_u_w = teacher_probs.max(dim=1)

                soft_u_w = None
                if args.alpha_max > 0.0 and args.prior_dir:
                    with torch.no_grad():
                        has_prior = prior_fg[:, 0] >= 0.0
                        p_fg = prior_fg.clamp(1e-4, 1.0 - 1e-4)
                        prior_probs = torch.cat([1.0 - p_fg, p_fg], dim=1)
                        alpha_x = args.alpha_max * torch.clamp(
                            (args.gate_conf - conf_u_w) / args.gate_conf, 0.0, 1.0
                        )
                        alpha_x = (alpha_x * has_prior.float()).unsqueeze(1)
                        z_t = torch.log(teacher_probs.clamp(min=1e-7))
                        z_p = torch.log(prior_probs.clamp(min=1e-7))
                        calibrated = F.softmax((1.0 - alpha_x) * z_t + alpha_x * z_p, dim=1)
                        conf_u_w, mask_u_w = calibrated.max(dim=1)
                        soft_u_w = calibrated

                b1 = box1.unsqueeze(1).expand_as(img_u_s1) == 1
                b2 = box2.unsqueeze(1).expand_as(img_u_s2) == 1
                img_u_s1 = torch.where(b1, img_u_s1.flip(0), img_u_s1)
                img_u_s2 = torch.where(b2, img_u_s2.flip(0), img_u_s2)

                mask_cm1 = torch.where(box1 == 1, mask_u_w.flip(0), mask_u_w)
                conf_cm1 = torch.where(box1 == 1, conf_u_w.flip(0), conf_u_w)
                ign_cm1 = torch.where(box1 == 1, ign_u.flip(0), ign_u)
                mask_cm2 = torch.where(box2 == 1, mask_u_w.flip(0), mask_u_w)
                conf_cm2 = torch.where(box2 == 1, conf_u_w.flip(0), conf_u_w)
                ign_cm2 = torch.where(box2 == 1, ign_u.flip(0), ign_u)

                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    pred_x = model(img_x)
                    pred_u_s1, pred_u_s2 = model(
                        torch.cat((img_u_s1, img_u_s2), dim=0), comp_drop=True
                    ).chunk(2)

                loss_x = supervised_ce_dice_loss(pred_x, mask_x)
                v1, v2 = (ign_cm1 != 255), (ign_cm2 != 255)
                m1 = (conf_cm1 >= args.conf_thresh) & v1
                m2 = (conf_cm2 >= args.conf_thresh) & v2
                ce1 = (
                    F.cross_entropy(pred_u_s1.float(), mask_cm1, reduction="none") * m1.float()
                ).sum() / max(float(v1.sum().item()), 1.0)
                ce2 = (
                    F.cross_entropy(pred_u_s2.float(), mask_cm2, reduction="none") * m2.float()
                ).sum() / max(float(v2.sum().item()), 1.0)

                if soft_u_w is not None:
                    sb1 = box1.unsqueeze(1).expand_as(soft_u_w) == 1
                    sb2 = box2.unsqueeze(1).expand_as(soft_u_w) == 1
                    soft_cm1 = torch.where(sb1, soft_u_w.flip(0), soft_u_w)
                    soft_cm2 = torch.where(sb2, soft_u_w.flip(0), soft_u_w)
                    max_ent = math.log(2.0)
                    ent1 = -(soft_cm1 * torch.log(soft_cm1.clamp(min=1e-7))).sum(dim=1)
                    ent2 = -(soft_cm2 * torch.log(soft_cm2.clamp(min=1e-7))).sum(dim=1)
                    w1 = (1.0 - ent1 / max_ent).clamp(0.0, 1.0) * v1.float()
                    w2 = (1.0 - ent2 / max_ent).clamp(0.0, 1.0) * v2.float()
                    kl1 = (
                        F.kl_div(F.log_softmax(pred_u_s1.float(), dim=1), soft_cm1, reduction="none").sum(dim=1)
                        * w1
                    ).sum() / max(float(v1.sum().item()), 1.0)
                    kl2 = (
                        F.kl_div(F.log_softmax(pred_u_s2.float(), dim=1), soft_cm2, reduction="none").sum(dim=1)
                        * w2
                    ).sum() / max(float(v2.sum().item()), 1.0)
                    lu1 = (1.0 - args.soft_beta) * ce1 + args.soft_beta * kl1
                    lu2 = (1.0 - args.soft_beta) * ce2 + args.soft_beta * kl2
                else:
                    lu1, lu2 = ce1, ce2

                loss_u = 0.5 * (lu1 + lu2)
                loss = loss_x + 0.5 * u_ramp * loss_u
                losses_u.append(float(loss_u.item()))
            else:
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    pred_x = model(img_x)
                    loss_x = supervised_ce_dice_loss(pred_x, mask_x)
                loss = loss_x

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            losses_x.append(float(loss_x.item()))

            global_step += 1
            lr = max(1e-6, args.lr * 0.5 * (1.0 + math.cos(math.pi * global_step / total_iters)))
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            ema_m = min(1.0 - 1.0 / (global_step + 1.0), 0.996)
            with torch.no_grad():
                for p, pe in zip(model.parameters(), model_ema.parameters()):
                    if p.requires_grad:
                        pe.data.mul_(ema_m).add_(p.data, alpha=1.0 - ema_m)

        if epoch % args.eval_every == 0 or epoch == args.epochs:
            scores = {}
            for src_name, cand in (("student", model), ("ema", model_ema)):
                dom_vals = []
                detail = {}
                if clin_val is not None and len(clin_val) > 0:
                    c_dice = float(evaluate_dataframe(cand, clin_val, device, args.eval_max_side)["dice"].mean())
                    dom_vals.append(c_dice)
                    detail["clinical_val_dice"] = c_dice
                if derm_val is not None and len(derm_val) > 0:
                    d_dice = float(evaluate_dataframe(cand, derm_val, device, args.eval_max_side)["dice"].mean())
                    dom_vals.append(d_dice)
                    detail["derm_val_dice"] = d_dice
                scores[src_name] = (float(np.mean(dom_vals)), detail)

            pick_src = "ema" if scores["ema"][0] >= scores["student"][0] else "student"
            pick_score, pick_detail = scores[pick_src]
            pick_model = model_ema if pick_src == "ema" else model
            if pick_score > best_val_score:
                best_val_score = pick_score
                best_meta = {"epoch": epoch, "src": pick_src, "val_score": pick_score, **pick_detail}
                torch.save({"head": pick_model.head.state_dict(), **best_meta}, best_ckpt)
            lu_msg = f" | loss_u={np.mean(losses_u):.4f}" if losses_u else ""
            print(
                f"[seed {seed}] Ep {epoch:02d}/{args.epochs} | loss_x={np.mean(losses_x):.4f}{lu_msg} | "
                f"val_joint={pick_score:.4f} ({pick_src}: {pick_detail}) | "
                f"BEST={best_val_score:.4f} | {time.time() - t0:.0f}s",
                flush=True,
            )

    best_model = build_tisage_dpt(Path(args.tisage_repo), Path(args.dinov2_weights), device)
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    best_model.head.load_state_dict(ckpt["head"], strict=True)

    semi_enabled = bool(unlab_rows)
    dermlip_enabled = bool(semi_enabled and args.alpha_max > 0.0 and args.prior_dir)
    result: Dict[str, Any] = {
        "seed": seed,
        "domain_mode": args.domain_mode,
        "training_regime": {
            "semi_supervised_enabled": semi_enabled,
            "dermlip_slic_guidance_enabled": dermlip_enabled,
            "ema_enabled": True,
            "hair_removal": False,
            "labeled_clinical_n": len(clin_train),
            "labeled_derm_n": len(derm_train),
            "unlabeled_total_n": len(unlab_rows) if unlab_rows else 0,
            "unlabeled_clinical_n": len(unlab_clin_rows),
            "unlabeled_derm_n": len(unlab_derm_rows),
            "unlabeled_balanced_50_50": unlab_balanced_50_50,
            "alpha_max": float(args.alpha_max) if dermlip_enabled else 0.0,
            "conf_thresh": float(args.conf_thresh) if semi_enabled else None,
            "soft_beta": float(args.soft_beta) if dermlip_enabled else None,
        },
        "best_selection": best_meta,
        "elapsed_sec": round(time.time() - t0, 1),
        "test": {},
    }
    if clinical_df is not None:
        clin_test = clinical_df[clinical_df["split"] == "test"].reset_index(drop=True)
        if len(clin_test) > 0:
            cdf = evaluate_dataframe(best_model, clin_test, device, args.eval_max_side)
            cdf.to_csv(seed_dir / "clinical_test_predictions.csv", index=False)
            result["test"]["clinical"] = summarize_eval_df(cdf)
    if derm_df is not None:
        derm_test = derm_df[derm_df["split"] == "test"].reset_index(drop=True)
        if len(derm_test) > 0:
            ddf = evaluate_dataframe(best_model, derm_test, device, args.eval_max_side)
            ddf.to_csv(seed_dir / "dermoscopy_test_predictions.csv", index=False)
            result["test"]["dermoscopy"] = summarize_eval_df(ddf)

    # Persist test metrics before ONNX export so a downstream export error never loses training results
    (seed_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    if args.export_onnx:
        result["onnx_export"] = export_verified_onnx(
            best_model,
            seed_dir / f"unified_dpt_seed{seed}.onnx",
            max_side=args.eval_max_side,
        )
        (seed_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Unified 50/50 (Dermoscopy + Clinical) DINOv2-Base + DPT segmenter.")
    ap.add_argument("--tisage-repo", required=True, help="Path to cloned carlosh93/TiSage repository.")
    ap.add_argument("--dinov2-weights", required=True, help="Path to dinov2_vitb14_pretrain.pth.")
    ap.add_argument("--clinical-splits-csv", default=None, help="Patient-disjoint clinical splits CSV.")
    ap.add_argument("--clinical-group-col", default="patient_id")
    ap.add_argument("--derm-splits-csv", default=None, help="Case/patient-disjoint dermoscopy splits CSV.")
    ap.add_argument("--derm-group-col", default="case_id")
    ap.add_argument(
        "--domain-mode",
        choices=("unified_50_50", "clinical_only", "dermoscopy_only"),
        default="unified_50_50",
    )
    ap.add_argument("--unlabeled-csv", default=None, help="Optional unlabeled images CSV for TiSage SSL.")
    ap.add_argument("--prior-dir", default=None, help="Optional directory of precomputed DermLIP SLIC priors.")
    ap.add_argument("--alpha-max", type=float, default=0.25)
    ap.add_argument("--gate-conf", type=float, default=0.85)
    ap.add_argument("--soft-beta", type=float, default=0.55)
    ap.add_argument("--conf-thresh", type=float, default=0.90)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--steps-per-epoch", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--crop-size", type=int, default=392)
    ap.add_argument("--eval-max-side", type=int, default=448)
    ap.add_argument("--eval-every", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--export-onnx", action="store_true")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clinical_df = None
    derm_df = None
    provenance: Dict[str, Any] = {"domain_mode": args.domain_mode, "seeds": list(args.seeds)}

    if args.clinical_splits_csv:
        cpath = Path(args.clinical_splits_csv)
        clinical_df = pd.read_csv(cpath)
        provenance["clinical_splits_sha256"] = sha256_file(cpath)
        provenance["clinical_groups"] = validate_disjoint_splits(
            clinical_df, group_col=args.clinical_group_col, label="clinical"
        )
    if args.derm_splits_csv:
        dpath = Path(args.derm_splits_csv)
        derm_df = pd.read_csv(dpath)
        provenance["derm_splits_sha256"] = sha256_file(dpath)
        provenance["derm_groups"] = validate_disjoint_splits(
            derm_df, group_col=args.derm_group_col, label="dermoscopy"
        )

    if args.domain_mode == "unified_50_50" and (clinical_df is None or derm_df is None):
        raise ValueError("unified_50_50 requires both --clinical-splits-csv and --derm-splits-csv")

    unlab_rows = None
    if args.unlabeled_csv:
        upath = Path(args.unlabeled_csv)
        unlab_df = pd.read_csv(upath)
        provenance["unlabeled_csv_sha256"] = sha256_file(upath)
        provenance["unlabeled_audit"] = validate_unlabeled_disjoint_from_eval(
            unlab_df,
            clinical_df,
            derm_df,
            clinical_group_col=args.clinical_group_col,
            derm_group_col=args.derm_group_col,
        )
        if args.prior_dir and args.alpha_max > 0.0:
            provenance["prior_coverage"] = audit_prior_coverage(unlab_df, Path(args.prior_dir))
        unlab_rows = unlab_df.to_dict("records")
        provenance["unlabeled_count"] = len(unlab_rows)
    provenance["semi_supervised_enabled"] = bool(unlab_rows)
    provenance["dermlip_slic_guidance_enabled"] = bool(
        unlab_rows and args.alpha_max > 0.0 and args.prior_dir
    )

    seed_results = [
        train_single_seed(s, args, clinical_df, derm_df, unlab_rows, device) for s in args.seeds
    ]

    aggregate: Dict[str, Any] = {"provenance": provenance, "per_seed": seed_results, "aggregate": {}}
    for domain in ("clinical", "dermoscopy"):
        vals_dice = [r["test"][domain]["dice"] for r in seed_results if domain in r["test"]]
        vals_iou = [r["test"][domain]["iou"] for r in seed_results if domain in r["test"]]
        if vals_dice:
            aggregate["aggregate"][domain] = {
                "n_seeds": len(vals_dice),
                "dice_mean": float(np.mean(vals_dice)),
                "dice_std": float(np.std(vals_dice, ddof=1)) if len(vals_dice) > 1 else 0.0,
                "iou_mean": float(np.mean(vals_iou)),
                "iou_std": float(np.std(vals_iou, ddof=1)) if len(vals_iou) > 1 else 0.0,
            }

    summary_path = out_dir / "multi_seed_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    print(f"Saved multi-seed summary -> {summary_path}")


if __name__ == "__main__":
    main()
