"""nnU-Net v2 baseline under the frozen dual-domain splits (protocol: docs/66).

Pure Python + numpy + PIL so every step except training itself is testable without a GPU.
Torch is imported lazily and only for the bilinear upsampling that mirrors the comparator.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

EXPECTED_PAD_SPLITS_SHA256 = "2fd695b7735b19ec212b04730b6746a19f277e2122398ed3a152fd413d0dd880"
EXPECTED_ISIC2018_INPUT_SHA256 = "80f98572347a2d7a376227fa9eb2e4f7459d317cb619865b8b9910c81446675f"
EXPECTED_ISIC2018_GT_SHA256 = "99f8b2bb3c4d6af483362010715f7e7d5d122d9f6c02cac0e0d15bef77c7604c"
EXPECTED_ZENODO_MASKS_MD5 = "d7b5458e3b71a270b785f6046f64ec3d"

LONG_SIDE = 512
MASK_THRESHOLD = 127
PROB_THRESHOLD = 0.5
BOOTSTRAP_SEED = 20261212
BOOTSTRAP_RESAMPLES = 10_000
EQUIVALENCE_MARGIN = 0.02
REGIMES = {"N-FULL": "full", "N-1/8": "1_8"}

PREDICTION_COLUMNS = (
    "img_id", "dice", "iou", "sensitivity", "specificity", "accuracy", "precision",
    "pred_area", "gt_area", "zero_overlap",
    "mean_entropy", "uncertain_fraction", "n_components", "touches_border",
    "expected_area_frac", "area_sd_frac", "area_error_frac", "area_within_2sd",
)
CLINICAL_META_COLUMNS = ("patient_id", "region", "diagnostic", "is_hard_region")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def require_hash(path: Path, expected: str, algo: str = "sha256") -> str:
    """Return the digest or raise: a mismatched input must stop the run, not warn."""
    actual = sha256_file(path) if algo == "sha256" else md5_file(path)
    if actual != expected:
        raise RuntimeError(f"{algo} mismatch for {path}: {actual} != {expected}")
    return actual


# ---------------------------------------------------------------------------
# Metrics: identical to seg_metrics in scripts/train_unified_dpt_segmenter.py
# ---------------------------------------------------------------------------

def seg_metrics(pred: np.ndarray, gt: np.ndarray) -> Dict[str, object]:
    pred_b = np.asarray(pred).astype(bool)
    gt_b = np.asarray(gt).astype(bool)
    if pred_b.shape != gt_b.shape:
        raise ValueError(f"shape mismatch pred={pred_b.shape} gt={gt_b.shape}")
    tp = int((pred_b & gt_b).sum())
    fp = int((pred_b & ~gt_b).sum())
    fn = int((~pred_b & gt_b).sum())
    tn = int((~pred_b & ~gt_b).sum())
    return {
        "dice": (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0,
        "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
        "pred_area": float(pred_b.mean()),
        "gt_area": float(gt_b.mean()),
        "zero_overlap": tp == 0,
    }


def load_binary_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > MASK_THRESHOLD


# ---------------------------------------------------------------------------
# Dataset conversion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Case:
    img_id: str
    domain: str  # "clinical" | "dermoscopy"
    image_path: Path
    mask_path: Path
    group_id: str


def case_key(case: Case) -> str:
    """nnU-Net case identifier: domain prefix + sanitized id, unique and filesystem safe."""
    stem = Path(case.img_id).stem
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", stem)
    prefix = "pad" if case.domain == "clinical" else "derm"
    return f"{prefix}_{safe}"


def resized_size(width: int, height: int, long_side: int = LONG_SIDE) -> Tuple[int, int]:
    """Aspect-preserving size with the longer side equal to ``long_side`` (never upscales)."""
    scale = min(1.0, long_side / float(max(width, height)))
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def convert_case(case: Case, images_dir: Path, labels_dir: Optional[Path],
                 long_side: int = LONG_SIDE) -> Dict[str, object]:
    img = Image.open(case.image_path).convert("RGB")
    w, h = img.size
    nw, nh = resized_size(w, h, long_side)
    key = case_key(case)
    images_dir.mkdir(parents=True, exist_ok=True)
    img.resize((nw, nh), Image.Resampling.BILINEAR).save(images_dir / f"{key}_0000.png")
    if labels_dir is not None:
        gt = load_binary_mask(case.mask_path)
        if gt.shape != (h, w):
            raise ValueError(f"{case.img_id}: mask {gt.shape} != image {(h, w)}")
        lab = Image.fromarray(gt.astype(np.uint8), mode="L").resize((nw, nh), Image.Resampling.NEAREST)
        labels_dir.mkdir(parents=True, exist_ok=True)
        lab.save(labels_dir / f"{key}.png")
    return {"case_key": key, "img_id": case.img_id, "domain": case.domain,
            "group_id": case.group_id, "orig_w": w, "orig_h": h, "nnunet_w": nw, "nnunet_h": nh,
            "image_path": str(case.image_path), "mask_path": str(case.mask_path)}


def dataset_json(num_training: int) -> Dict[str, object]:
    return {
        "channel_names": {"0": "R", "1": "G", "2": "B"},
        "labels": {"background": 0, "lesion": 1},
        "numTraining": int(num_training),
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }


def assert_disjoint(train: Sequence[Case], test: Sequence[Case]) -> Dict[str, int]:
    """Zero image and zero group overlap between training and evaluation cases."""
    tr_ids = {c.img_id for c in train}
    te_ids = {c.img_id for c in test}
    tr_groups = {(c.domain, c.group_id) for c in train}
    te_groups = {(c.domain, c.group_id) for c in test}
    img_overlap = tr_ids & te_ids
    group_overlap = tr_groups & te_groups
    if img_overlap or group_overlap:
        raise RuntimeError(f"leakage: {len(img_overlap)} images, {len(group_overlap)} groups shared")
    keys = [case_key(c) for c in list(train) + list(test)]
    if len(keys) != len(set(keys)):
        raise RuntimeError("case_key collision between cases")
    return {"train": len(train), "test": len(test), "image_overlap": 0, "group_overlap": 0}


def write_training_set(cases: Sequence[Case], dataset_dir: Path, long_side: int = LONG_SIDE,
                       val_cases: Sequence[Case] = ()) -> List[Dict[str, object]]:
    """Write imagesTr/labelsTr for train + held-out val, and a one-fold splits_final.json.

    nnU-Net only takes gradients from ``train`` keys of the requested fold; the ``val`` keys feed
    the per-epoch validation loss and pseudo Dice. Training with fold 0 of this file is what makes
    the learning curves informative (fold ``all`` validates on the training images themselves).
    """
    all_cases = list(cases) + list(val_cases)
    rows = [convert_case(c, dataset_dir / "imagesTr", dataset_dir / "labelsTr", long_side)
            for c in all_cases]
    (dataset_dir / "dataset.json").write_text(json.dumps(dataset_json(len(rows)), indent=2),
                                              encoding="utf-8")
    train_ids = {(c.domain, c.img_id) for c in cases}
    for r, c in zip(rows, all_cases):
        r["role"] = "train" if (c.domain, c.img_id) in train_ids else "val"
    write_json(dataset_dir / "case_map.json", rows)
    write_json(dataset_dir / "splits_final.json", splits_final(
        [case_key(c) for c in cases], [case_key(c) for c in val_cases]))
    return rows


def splits_final(train_keys: Sequence[str], val_keys: Sequence[str]) -> List[Dict[str, List[str]]]:
    """nnU-Net custom split: a list indexed by fold, here a single fold 0."""
    if set(train_keys) & set(val_keys):
        raise RuntimeError("train and val keys overlap")
    if not val_keys:
        raise ValueError("a held-out validation set is required (protocol docs/66, deviation 2)")
    return [{"train": sorted(train_keys), "val": sorted(val_keys)}]


# ---------------------------------------------------------------------------
# Split loading (frozen artefacts from the comparator runs)
# ---------------------------------------------------------------------------

def strip_mask_suffix(stem: str) -> str:
    for suf in ("_mask", "-mask", "_seg", "_segmentation"):
        if stem.lower().endswith(suf):
            return stem[: -len(suf)]
    return stem


def index_files(root: Path, suffixes: Iterable[str]) -> Dict[str, Path]:
    allowed = {s.lower() for s in suffixes}
    return {p.name: p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in allowed}


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pad_cases(splits_rows: Sequence[Mapping[str, str]], image_index: Mapping[str, Path],
              mask_index: Mapping[str, Path], split: str,
              keep_ids: Optional[set] = None) -> List[Case]:
    masks_by_stem = {strip_mask_suffix(Path(n).stem): p for n, p in mask_index.items()}
    out: List[Case] = []
    for r in splits_rows:
        if r["split"] != split or (keep_ids is not None and r["img_id"] not in keep_ids):
            continue
        stem = r.get("stem") or Path(r["img_id"]).stem
        img, mask = image_index.get(r["img_id"]), masks_by_stem.get(stem)
        if img is None or mask is None:
            raise FileNotFoundError(f"PAD {r['img_id']}: image={img} mask={mask}")
        out.append(Case(r["img_id"], "clinical", img, mask, str(r["patient_id"])))
    if keep_ids is not None and len(out) != len(keep_ids):
        missing = sorted(keep_ids - {c.img_id for c in out})[:5]
        raise RuntimeError(f"{len(keep_ids) - len(out)} requested PAD ids not in split {split}: {missing}")
    return out


def ph2_cases(manifest: Mapping[str, object], ph2_root: Path, split: str = "train",
              verify_hashes: bool = True) -> List[Case]:
    out: List[Case] = []
    for rec in manifest["records"]:  # type: ignore[index]
        if rec["split"] != split:
            continue
        ip, mp = Path(ph2_root) / rec["image_path"], Path(ph2_root) / rec["mask_path"]
        if verify_hashes:
            require_hash(ip, rec["image_sha256"])
            require_hash(mp, rec["mask_sha256"])
        out.append(Case(str(rec["image_id"]), "dermoscopy", ip, mp, str(rec["case_group_id"])))
    return out


def isic_cases(input_dir: Path, gt_dir: Path) -> List[Case]:
    out = []
    for ip in sorted(Path(input_dir).glob("*.jpg")):
        mp = Path(gt_dir) / f"{ip.stem}_segmentation.png"
        if not mp.is_file():
            raise FileNotFoundError(mp)
        out.append(Case(ip.stem, "dermoscopy", ip, mp, ip.stem))
    return out


# ---------------------------------------------------------------------------
# Prediction -> original resolution -> metrics
# ---------------------------------------------------------------------------

def lesion_probability(npz_path: Path) -> np.ndarray:
    """Foreground probability (H, W) from an nnU-Net ``--save_probabilities`` file."""
    with np.load(npz_path) as z:
        probs = z["probabilities"]
    probs = np.asarray(probs, dtype=np.float32)
    if probs.ndim == 4:  # (C, 1, H, W) for 2D natural images
        probs = probs[:, 0]
    if probs.ndim != 3 or probs.shape[0] != 2:
        raise ValueError(f"unexpected probability shape {probs.shape} in {npz_path}")
    return probs[1]


def upsample_bilinear(prob: np.ndarray, width: int, height: int) -> np.ndarray:
    """Same interpolation as the comparator: torch bilinear, align_corners=False."""
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(prob, dtype=np.float32))[None, None]
    return F.interpolate(t, size=(height, width), mode="bilinear", align_corners=False)[0, 0].numpy()


def uncertainty_scores(prob: np.ndarray) -> Dict[str, float]:
    """Per-image uncertainty from the lesion probability map (nnU-Net resolution).

    ``mean_entropy`` is the mean binary entropy (bits) over all pixels; ``uncertain_fraction`` is
    the share of pixels with probability in (0.05, 0.95). Both are label-free, so they can act as
    a quality gate at inference time.
    """
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-7, 1 - 1e-7)
    ent = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return {"mean_entropy": float(ent.mean()),
            "uncertain_fraction": float(((p > 0.05) & (p < 0.95)).mean())}


def mask_topology(pred: np.ndarray) -> Dict[str, object]:
    """Connected components (8-connectivity) and border contact of a binary prediction."""
    from scipy import ndimage

    pred_b = np.asarray(pred, dtype=bool)
    _, n = ndimage.label(pred_b, structure=np.ones((3, 3), dtype=int))
    border = bool(pred_b[0].any() or pred_b[-1].any() or pred_b[:, 0].any() or pred_b[:, -1].any())
    return {"n_components": int(n), "touches_border": border}


def evaluate_case(prob_small: np.ndarray, case: Case, meta: Optional[Mapping[str, str]] = None,
                  save_mask_to: Optional[Path] = None) -> Dict[str, object]:
    gt = load_binary_mask(case.mask_path)
    h, w = gt.shape
    prob = upsample_bilinear(prob_small, w, h)
    pred = prob >= PROB_THRESHOLD
    rec: Dict[str, object] = {"img_id": case.img_id, **seg_metrics(pred, gt),
                              **uncertainty_scores(prob_small), **mask_topology(pred),
                              **area_uncertainty(prob_small)}
    gt_frac = float(gt.mean())
    rec["area_error_frac"] = rec["expected_area_frac"] - gt_frac
    rec["area_within_2sd"] = bool(abs(rec["area_error_frac"]) <= 2 * rec["area_sd_frac"])
    if save_mask_to is not None:
        save_mask_to.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8) * 255, mode="L").convert("1").save(save_mask_to)
    if meta:
        for col in CLINICAL_META_COLUMNS:
            if col in meta and meta[col] not in (None, ""):
                rec[col] = meta[col]
    return rec


def write_predictions_csv(rows: Sequence[Mapping[str, object]], path: Path) -> None:
    cols = list(PREDICTION_COLUMNS) + [c for c in CLINICAL_META_COLUMNS if any(c in r for r in rows)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)


# ---------------------------------------------------------------------------
# Paired statistics
# ---------------------------------------------------------------------------

def per_image_mean(csv_paths: Sequence[Path], metric: str = "dice") -> Dict[str, float]:
    """Average a metric across repetitions/seeds; every file must cover the same images."""
    tables = [{r["img_id"]: float(r[metric]) for r in read_csv_rows(p)} for p in csv_paths]
    if not tables:
        raise ValueError("no prediction files")
    ids = set(tables[0])
    for t, p in zip(tables, csv_paths):
        if set(t) != ids:
            raise RuntimeError(f"{p} covers a different image set")
    return {i: float(np.mean([t[i] for t in tables])) for i in ids}


def paired_cluster_bootstrap(a: Mapping[str, float], b: Mapping[str, float],
                             clusters: Optional[Mapping[str, str]] = None,
                             n_boot: int = BOOTSTRAP_RESAMPLES,
                             seed: int = BOOTSTRAP_SEED) -> Dict[str, float]:
    """Delta = mean(a - b). Resamples clusters (patients) or, without clusters, images."""
    if set(a) != set(b):
        raise RuntimeError(f"unpaired sets: {len(set(a) ^ set(b))} ids differ")
    ids = sorted(a)
    delta = np.array([a[i] - b[i] for i in ids], dtype=np.float64)
    groups = [clusters[i] for i in ids] if clusters is not None else ids
    uniq = sorted(set(groups))
    gidx = {g: k for k, g in enumerate(uniq)}
    g_of = np.array([gidx[g] for g in groups])
    sums = np.bincount(g_of, weights=delta, minlength=len(uniq))
    counts = np.bincount(g_of, minlength=len(uniq)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {"delta": float(delta.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "p_two_sided": min(1.0, p), "n_images": len(ids), "n_clusters": len(uniq),
            "n_boot": int(n_boot), "seed": int(seed)}


def holm(pvalues: Mapping[str, float]) -> Dict[str, float]:
    """Holm step-down adjusted p-values (monotone)."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[k]))
        out[k] = running
    return out


def verdict(ci_low: float, ci_high: float, adjusted_p: Optional[float] = None,
            alpha: float = 0.05, margin: float = EQUIVALENCE_MARGIN) -> str:
    """Reading rules fixed in docs/66 section 6, applied mechanically."""
    if ci_low > 0 and (adjusted_p is None or adjusted_p < alpha):
        return "superior"
    if ci_high < 0 and (adjusted_p is None or adjusted_p < alpha):
        return "inferior"
    if -margin <= ci_low and ci_high <= margin:
        return "equivalent"
    return "inconclusive"


# ---------------------------------------------------------------------------
# Budget gate (epoch rule of docs/66 section 4)
# ---------------------------------------------------------------------------

EPOCH_TIME_RE = re.compile(r"Epoch time:\s*([0-9.]+)\s*s")


def epoch_times_from_log(text: str) -> List[float]:
    return [float(x) for x in EPOCH_TIME_RE.findall(text)]


def choose_epochs(pilot_epoch_seconds: Sequence[float], compute_units_per_hour: float,
                  compute_units_available: float, runs: int = 6,
                  inference_overhead_hours_per_run: float = 0.5,
                  budget_fraction: float = 0.85) -> Dict[str, object]:
    """1000 epochs if the projection fits 85 % of the budget, else 250 for every run."""
    usable = list(pilot_epoch_seconds)[1:] or list(pilot_epoch_seconds)
    if not usable:
        raise ValueError("pilot produced no epoch times")
    sec = float(np.median(usable))

    def cost(epochs: int) -> float:
        hours = runs * (epochs * sec / 3600.0 + inference_overhead_hours_per_run)
        return hours * compute_units_per_hour

    limit = budget_fraction * compute_units_available
    epochs = 1000 if cost(1000) <= limit else 250
    return {"median_epoch_seconds": sec, "projected_units_1000": cost(1000),
            "projected_units_250": cost(250), "budget_limit_units": limit,
            "chosen_epochs": epochs, "fits_budget": cost(epochs) <= limit,
            "trainer": "nnUNetTrainer" if epochs == 1000 else "nnUNetTrainer_250epochs"}


def write_json(path: Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Learning curves and convergence (docs/66 section 4b)
# ---------------------------------------------------------------------------

_LOG_EPOCH = re.compile(r"^\S+ \S+: Epoch (\d+)\s*$")
_LOG_VALUE = re.compile(r"^\S+ \S+: (train_loss|val_loss) (-?[0-9.]+(?:e-?\d+)?)\s*$")
_LOG_DICE = re.compile(r"^\S+ \S+: Pseudo dice \[(?:np\.float32\()?(-?[0-9.]+)")
_LOG_LR = re.compile(r"^\S+ \S+: Current learning rate: ([0-9.eE-]+)")
EMA_ALPHA = 0.9  # nnU-Net: ema = 0.9 * ema + 0.1 * pseudo_dice


def parse_training_log(text: str) -> List[Dict[str, float]]:
    """Per-epoch train/val loss, pseudo Dice on the held-out keys and learning rate."""
    rows: Dict[int, Dict[str, float]] = {}
    current: Optional[int] = None
    for line in text.splitlines():
        line = line.rstrip()
        m = _LOG_EPOCH.match(line)
        if m:
            current = int(m.group(1))
            rows.setdefault(current, {"epoch": current})
            continue
        if current is None:
            continue
        if (m := _LOG_VALUE.match(line)):
            rows[current][m.group(1)] = float(m.group(2))
        elif (m := _LOG_DICE.match(line)):
            rows[current]["pseudo_dice"] = float(m.group(1))
        elif (m := _LOG_LR.match(line)):
            rows[current]["lr"] = float(m.group(1))
        elif (t := EPOCH_TIME_RE.search(line)):
            rows[current]["epoch_seconds"] = float(t.group(1))
    out = [rows[k] for k in sorted(rows) if {"train_loss", "val_loss", "pseudo_dice"} <= set(rows[k])]
    ema = None
    for r in out:
        ema = r["pseudo_dice"] if ema is None else EMA_ALPHA * ema + (1 - EMA_ALPHA) * r["pseudo_dice"]
        r["ema_pseudo_dice"] = ema
    return out


MIN_EPOCHS_FOR_VERDICT = 100
CONVERGENCE_WINDOW = 50


def convergence_summary(rows: Sequence[Mapping[str, float]], degradation_tol: float = 0.01,
                        loss_rise_tol: float = 0.02, window: int = CONVERGENCE_WINDOW,
                        min_epochs: int = MIN_EPOCHS_FOR_VERDICT) -> Dict[str, object]:
    """Where validation converges and whether it degrades late. Uses the held-out curve only.

    Two different signals, kept apart on purpose:
    - ``dice_overfitting``: the EMA of the validation pseudo Dice peaked BEFORE the final window and
      the final window sits more than ``degradation_tol`` below that peak.
    - ``calibration_divergence``: the validation loss (Dice + CE) in the final window is more than
      ``loss_rise_tol`` above its minimum reached BEFORE that window, while the training loss is
      still improving. It hurts probability calibration (entropy gates), not necessarily Dice.
    With fewer than ``min_epochs`` epochs both verdicts are ``None`` (insufficient evidence): a
    rising curve must not be read as a drop.
    """
    if not rows:
        raise ValueError("no epochs parsed")
    ema = np.array([r["ema_pseudo_dice"] for r in rows])
    vloss = np.array([r["val_loss"] for r in rows])
    tloss = np.array([r["train_loss"] for r in rows])
    epochs = np.array([r["epoch"] for r in rows])
    n = len(rows)
    best = int(np.argmax(ema))
    first_at = lambda frac: int(epochs[np.argmax(ema >= frac * ema.max())])  # noqa: E731
    vmin = int(np.argmin(vloss))
    out: Dict[str, object] = {
        "epochs_logged": int(n),
        "best_ema_epoch": int(epochs[best]), "best_ema_pseudo_dice": float(ema[best]),
        "final_ema_pseudo_dice": float(ema[-1]),
        "epoch_reaching_99pct_of_best": first_at(0.99),
        "epoch_reaching_995pct_of_best": first_at(0.995),
        "min_val_loss_epoch": int(epochs[vmin]), "min_val_loss": float(vloss[vmin]),
        "final_val_loss": float(vloss[-1]), "final_train_loss": float(tloss[-1]),
        "generalization_gap_final": float(vloss[-1] - tloss[-1]),
        "rule": (f"needs >= {min_epochs} epochs; dice_overfitting if the EMA peaked before the last "
                 f"{window} epochs and their mean is > {degradation_tol} below the peak; "
                 f"calibration_divergence if the val loss of the last {window} epochs is > "
                 f"{loss_rise_tol} above its earlier minimum while train loss still improves"),
    }
    if n < min_epochs:
        out.update({"late_ema_degradation": None, "late_val_loss_rise": None, "dice_overfitting": None,
                    "calibration_divergence": None, "overfitting_signature": None,
                    "verdict": "insufficient_epochs"})
        return out
    tail = slice(n - window, n)
    peaked_early = best < n - window
    degradation = float(ema[best] - ema[tail].mean()) if peaked_early else 0.0
    pre_min = float(vloss[: n - window].min())
    rise = float(vloss[tail].mean() - pre_min)
    train_improving = bool(tloss[tail].mean() < tloss[: n - window].min())
    dice_overfit = degradation > degradation_tol
    calib = rise > loss_rise_tol and train_improving
    out.update({"late_ema_degradation": degradation, "late_val_loss_rise": rise,
                "train_still_improving": train_improving, "dice_overfitting": bool(dice_overfit),
                "calibration_divergence": bool(calib), "overfitting_signature": bool(dice_overfit),
                "verdict": "dice_overfitting" if dice_overfit else (
                    "calibration_divergence" if calib else "no_overfitting")})
    return out


def plot_learning_curves(rows: Sequence[Mapping[str, float]], path: Path, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [r["epoch"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(ep, [r["train_loss"] for r in rows], label="train loss")
    a1.plot(ep, [r["val_loss"] for r in rows], label="val loss (held-out)")
    a1.set_xlabel("epoch"); a1.set_ylabel("Dice+CE loss"); a1.legend()  # noqa: E702
    a2.plot(ep, [r["pseudo_dice"] for r in rows], alpha=0.35, label="pseudo Dice (val)")
    a2.plot(ep, [r["ema_pseudo_dice"] for r in rows], label="EMA pseudo Dice (val)")
    a2.set_xlabel("epoch"); a2.set_ylabel("Dice"); a2.legend()  # noqa: E702
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def choose_checkpoint(val_dice: Mapping[str, float]) -> str:
    """Primary checkpoint = higher mean Dice on the held-out validation set (ties -> final)."""
    if val_dice["checkpoint_best"] > val_dice["checkpoint_final"]:
        return "checkpoint_best"
    return "checkpoint_final"


# ---------------------------------------------------------------------------
# "Is it learning?": trivial predictors as a floor
# ---------------------------------------------------------------------------

def center_ellipse_mask(height: int, width: int, area_fraction: float) -> np.ndarray:
    """Centred ellipse with the image aspect ratio covering ``area_fraction`` of the image."""
    yy, xx = np.mgrid[0:height, 0:width]
    s = math.sqrt(max(area_fraction, 1e-6) / math.pi) * 2.0  # radii as a fraction of the sides
    ry, rx = s * height / 2.0, s * width / 2.0
    return ((yy - (height - 1) / 2.0) / ry) ** 2 + ((xx - (width - 1) / 2.0) / rx) ** 2 <= 1.0


def otsu_mask(rgb: np.ndarray) -> np.ndarray:
    """Classic unsupervised baseline: Otsu threshold on luminance, lesion = darker class."""
    g = np.asarray(Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("L"), dtype=np.int64)
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega, mu = np.cumsum(p), np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega))
    t = int(np.nanargmax(sigma_b))
    return g <= t


# ---------------------------------------------------------------------------
# Per-case report and quality gates (risk-coverage)
# ---------------------------------------------------------------------------

def risk_coverage(dice: Sequence[float], score: Sequence[float]) -> Dict[str, object]:
    """Keep the most confident cases first (low score = confident); mean Dice per coverage."""
    d = np.asarray(dice, dtype=np.float64)
    order = np.argsort(np.asarray(score, dtype=np.float64), kind="stable")
    cum = np.cumsum(d[order]) / np.arange(1, len(d) + 1)
    cov = np.arange(1, len(d) + 1) / len(d)
    pts = {f"{int(c * 100)}%": float(cum[max(0, int(round(c * len(d))) - 1)]) for c in (0.5, 0.8, 0.9, 1.0)}
    oracle = np.cumsum(np.sort(d)[::-1]) / np.arange(1, len(d) + 1)
    return {"mean_dice_at_coverage": pts,
            "area_under_dice_coverage": float(np.trapezoid(cum, cov) if hasattr(np, "trapezoid") else np.trapz(cum, cov)),
            "oracle_area": float(np.trapezoid(oracle, cov) if hasattr(np, "trapezoid") else np.trapz(oracle, cov)),
            "spearman_score_vs_dice": spearman(score, d)}


def _average_ranks(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    sa = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation with average ranks for ties."""
    rx, ry = _average_ranks(x), _average_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def per_case_report(rows: Sequence[Mapping[str, str]], worst_n: int = 20) -> Dict[str, object]:
    """Dice by stratum (diagnosis, region, hard anatomy, lesion-size tercile) and worst cases."""
    dice = np.array([float(r["dice"]) for r in rows])
    out: Dict[str, object] = {
        "n": len(rows), "mean_dice": float(dice.mean()), "median_dice": float(np.median(dice)),
        "p10_dice": float(np.percentile(dice, 10)), "fail_lt20_pct": float((dice < 0.2).mean() * 100),
    }
    gt_area = np.array([float(r["gt_area"]) for r in rows])
    cuts = np.percentile(gt_area, [100 / 3, 200 / 3])
    size = np.where(gt_area <= cuts[0], "small", np.where(gt_area <= cuts[1], "medium", "large"))
    strata = {"lesion_size_tercile": size}
    for col in ("diagnostic", "region", "is_hard_region"):
        if rows and col in rows[0] and all(r.get(col) not in (None, "") for r in rows):
            strata[col] = np.array([str(r[col]) for r in rows])
    out["strata"] = {
        name: {str(k): {"n": int((lab == k).sum()), "mean_dice": float(dice[lab == k].mean())}
               for k in sorted(set(lab))}
        for name, lab in strata.items()}
    order = np.argsort(dice)[:worst_n]
    keep = ("img_id", "dice", "gt_area", "pred_area", "n_components", "touches_border",
            "mean_entropy", "diagnostic", "region")
    out["worst_cases"] = [{k: rows[i][k] for k in keep if k in rows[i]} for i in order]
    for score in ("mean_entropy", "uncertain_fraction"):
        if rows and score in rows[0] and rows[0][score] not in (None, ""):
            out[f"gate_{score}"] = risk_coverage(dice, [float(r[score]) for r in rows])
    if rows and "n_components" in rows[0] and rows[0]["n_components"] not in (None, ""):
        frag = np.array([int(r["n_components"]) > 1 for r in rows])
        border = np.array([str(r["touches_border"]) == "True" for r in rows])
        out["gate_fragmented"] = {"abstain_n": int(frag.sum()),
                                  "kept_mean_dice": float(dice[~frag].mean()) if (~frag).any() else None,
                                  "abstained_mean_dice": float(dice[frag].mean()) if frag.any() else None}
        out["gate_touches_border"] = {"abstain_n": int(border.sum()),
                                      "kept_mean_dice": float(dice[~border].mean()) if (~border).any() else None,
                                      "abstained_mean_dice": float(dice[border].mean()) if border.any() else None}
    return out


# ---------------------------------------------------------------------------
# First-order area uncertainty (video lesson 4: an error bar per measurement)
# ---------------------------------------------------------------------------

def area_uncertainty(prob: np.ndarray) -> Dict[str, float]:
    """Expected lesion area fraction and its first-order standard deviation.

    Treating each pixel as an independent Bernoulli(p_i): E[A] = sum p_i, Var[A] = sum p_i(1-p_i).
    Independence ignores spatial correlation, so the interval is optimistic; whether it covers the
    real error is checked empirically (``area_within_2sd``) instead of assumed.
    """
    p = np.asarray(prob, dtype=np.float64)
    n = p.size
    e = p.sum()
    sd = math.sqrt(float((p * (1 - p)).sum()))
    return {"expected_area_frac": float(e / n), "area_sd_frac": float(sd / n)}


# ---------------------------------------------------------------------------
# Label-free invariance test (video lesson 2: the output must not move with nuisances)
# ---------------------------------------------------------------------------

INVARIANCE_TRANSFORMS = ("hflip", "rot90", "brightness_0.8", "gamma_1.5", "zoom_out_0.8", "zoom_in_1.2")


def apply_transform(img: Image.Image, name: str) -> Image.Image:
    """Nuisance transforms that should not change which pixels are lesion."""
    w, h = img.size
    if name == "hflip":
        return img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if name == "rot90":
        return img.transpose(Image.Transpose.ROTATE_90)
    if name == "brightness_0.8":
        return Image.fromarray(np.clip(np.asarray(img, np.float64) * 0.8, 0, 255).astype(np.uint8))
    if name == "gamma_1.5":
        a = np.asarray(img, np.float64) / 255.0
        return Image.fromarray(np.clip(255.0 * a ** 1.5, 0, 255).astype(np.uint8))
    if name.startswith("zoom_out_"):
        s = float(name.rsplit("_", 1)[1])
        small = img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.BILINEAR)
        fill = tuple(int(v) for v in np.median(np.asarray(img).reshape(-1, 3), axis=0))
        canvas = Image.new("RGB", (w, h), fill)
        canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
        return canvas
    if name.startswith("zoom_in_"):
        s = float(name.rsplit("_", 1)[1])
        big = img.resize((round(w * s), round(h * s)), Image.Resampling.BILINEAR)
        x0, y0 = (big.width - w) // 2, (big.height - h) // 2
        return big.crop((x0, y0, x0 + w, y0 + h))
    raise ValueError(name)


def invert_transform(prob: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Map a probability map predicted on the transformed image back to the original frame.

    Returns (probability, valid) where ``valid`` marks pixels the transformed image actually saw.
    """
    p = np.asarray(prob, dtype=np.float32)
    h, w = p.shape
    valid = np.ones_like(p, dtype=bool)
    if name == "hflip":
        return p[:, ::-1].copy(), valid
    if name == "rot90":  # PIL ROTATE_90 is counter-clockwise; undo with a clockwise turn
        back = np.rot90(p, k=-1).copy()
        return back, np.ones_like(back, dtype=bool)
    if name in ("brightness_0.8", "gamma_1.5"):
        return p, valid
    if name.startswith("zoom_out_"):
        s = float(name.rsplit("_", 1)[1])
        sw, sh = max(1, round(w * s)), max(1, round(h * s))
        x0, y0 = (w - sw) // 2, (h - sh) // 2
        crop = Image.fromarray(p[y0:y0 + sh, x0:x0 + sw], mode="F").resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(crop, dtype=np.float32), valid
    if name.startswith("zoom_in_"):
        s = float(name.rsplit("_", 1)[1])
        bw, bh = round(w * s), round(h * s)
        x0, y0 = (bw - w) // 2, (bh - h) // 2
        big = np.zeros((bh, bw), dtype=np.float32)
        big[y0:y0 + h, x0:x0 + w] = p
        seen = np.zeros((bh, bw), dtype=np.float32)
        seen[y0:y0 + h, x0:x0 + w] = 1.0
        back = np.asarray(Image.fromarray(big, mode="F").resize((w, h), Image.Resampling.BILINEAR))
        vis = np.asarray(Image.fromarray(seen, mode="F").resize((w, h), Image.Resampling.NEAREST)) > 0.5
        return back.astype(np.float32), vis
    raise ValueError(name)


def invariance_metrics(base: np.ndarray, others: Mapping[str, Tuple[np.ndarray, np.ndarray]]
                       ) -> Dict[str, float]:
    """Self-consistency of one image across nuisance transforms (no ground truth needed).

    ``consistency_dice``: mean Dice between the base mask and each back-mapped mask, on the
    pixels the transformed view saw. ``area_cv``: coefficient of variation of the lesion area
    over the full-coverage views (zoom_in is excluded because it crops the frame).
    """
    b = np.asarray(base) >= PROB_THRESHOLD
    dices, areas = [], [float(b.mean())]
    for name, (prob, valid) in others.items():
        m = prob >= PROB_THRESHOLD
        dices.append(float(seg_metrics(m[valid], b[valid])["dice"]))
        if not name.startswith("zoom_in_"):
            areas.append(float(m.mean()))
    a = np.array(areas)
    cv = float(a.std() / a.mean()) if a.mean() > 0 else float("nan")
    return {"consistency_dice": float(np.mean(dices)), "min_consistency_dice": float(np.min(dices)),
            "area_cv": cv, **{f"consistency_{k}": d for k, d in zip(others, dices)}}


def case_row(case: Case, converted_image: Path) -> Dict[str, object]:
    """Case-map row for an image already converted (reads sizes without rewriting pixels)."""
    with Image.open(case.image_path) as im:
        w, h = im.size
    with Image.open(converted_image) as im:
        nw, nh = im.size
    return {"case_key": case_key(case), "img_id": case.img_id, "domain": case.domain,
            "group_id": case.group_id, "orig_w": w, "orig_h": h, "nnunet_w": nw, "nnunet_h": nh,
            "image_path": str(case.image_path), "mask_path": str(case.mask_path)}


# ---------------------------------------------------------------------------
# Per-run critical audit (docs/66 section 4d). Thresholds fixed before any test result.
# ---------------------------------------------------------------------------

AUDIT_THRESHOLDS = {
    "min_gain_over_ellipse_val": 0.05,     # learns: per-image val Dice must beat the blind ellipse
    "max_pseudo_vs_real_gap": 0.05,        # nnU-Net pseudo Dice (patches, pooled) vs per-image val Dice
    "max_empty_prediction_rate": 0.02,
    "max_full_frame_rate": 0.01,           # pred_area > 0.9
    "area_ratio_range": (0.8, 1.25),       # median pred/gt area
    "max_test_above_val": 0.05,            # test much better than val is suspicious (leakage)
    "max_test_below_val": 0.10,            # larger drop means distribution shift worth explaining
    "max_cv_across_repetitions": 0.02,
}


def _mean(rows: Sequence[Mapping[str, str]], col: str = "dice") -> float:
    return float(np.mean([float(r[col]) for r in rows]))


def infer_domain(img_id: str) -> str:
    """PAD-UFES-20 smartphone photos are named PAT_*; every other id here is dermoscopy."""
    return "clinical" if str(img_id).startswith("PAT_") else "dermoscopy"


def by_domain(rows: Sequence[Mapping[str, str]]) -> Dict[str, List[Mapping[str, str]]]:
    out: Dict[str, List[Mapping[str, str]]] = {}
    for r in rows:
        out.setdefault(r.get("domain") or infer_domain(r["img_id"]), []).append(r)
    return out


def audit_repetition(val_rows: Sequence[Mapping[str, str]], test_rows: Mapping[str, Sequence[Mapping[str, str]]],
                     floors: Mapping[str, float], convergence: Mapping[str, object],
                     thresholds: Mapping[str, object] = AUDIT_THRESHOLDS) -> Dict[str, object]:
    """Checks that must pass before a repetition's test Dice is believed.

    ``floors`` maps 'val', 'clinical', 'isic2018' to the blind-ellipse mean Dice.
    Each check returns status pass/fail/warn plus the measured value, never a bare boolean.
    """
    th = dict(thresholds)
    checks: Dict[str, Dict[str, object]] = {}

    def put(name: str, ok: bool, value: object, rule: str, warn_only: bool = False) -> None:
        checks[name] = {"status": "pass" if ok else ("warn" if warn_only else "fail"), "value": value, "rule": rule}

    val_dice = _mean(val_rows)
    gain = val_dice - floors["val"]
    put("learns_beyond_center_prior", gain >= th["min_gain_over_ellipse_val"], round(gain, 4),
        f"val Dice - ellipse floor >= {th['min_gain_over_ellipse_val']}")
    if convergence.get("overfitting_signature") is None:
        put("no_overfitting_signature", False, "insufficient_epochs", str(convergence["rule"]))
    else:
        put("no_overfitting_signature", not bool(convergence["overfitting_signature"]),
            {"late_ema_drop": convergence["late_ema_degradation"]}, str(convergence["rule"]))
        put("no_calibration_divergence", not bool(convergence.get("calibration_divergence")),
            {"late_val_loss_rise": convergence["late_val_loss_rise"]},
            "val loss rising while train loss improves: probabilities (entropy gates) less reliable",
            warn_only=True)
    pseudo_gap = float(convergence["best_ema_pseudo_dice"]) - val_dice
    put("pseudo_dice_not_misleading", pseudo_gap <= th["max_pseudo_vs_real_gap"], round(pseudo_gap, 4),
        "best EMA pseudo Dice (nnU-Net log) - per-image val Dice; large gap = the log overstates", warn_only=True)
    out: Dict[str, object] = {"val_dice": val_dice, "val_floor": floors["val"], "checks": checks, "domains": {}}
    val_floor_rows = floors.get("val_rows")
    floor_by_dom = ({d: _mean(rs) for d, rs in by_domain(val_floor_rows).items()} if val_floor_rows else {})
    out["val_by_domain"] = {}
    for d, rs in by_domain(val_rows).items():
        m = _mean(rs)
        info = {"n": len(rs), "dice": m, "floor_ellipse": floor_by_dom.get(d)}
        out["val_by_domain"][d] = info
        if d in floor_by_dom:
            put(f"val_{d}_learns_beyond_center_prior", m - floor_by_dom[d] >= th["min_gain_over_ellipse_val"],
                round(m - floor_by_dom[d], 4), f"{d} val Dice - {d} ellipse floor >= {th['min_gain_over_ellipse_val']}")
    for dom, rows in test_rows.items():
        d = np.array([float(r["dice"]) for r in rows])
        pa = np.array([float(r["pred_area"]) for r in rows])
        ga = np.array([float(r["gt_area"]) for r in rows])
        empty, full = float((pa == 0).mean()), float((pa > 0.9).mean())
        ratio = float(np.median(pa / np.maximum(ga, 1e-9)))
        lo, hi = th["area_ratio_range"]
        cuts = np.percentile(ga, [100 / 3, 200 / 3])
        small = d[ga <= cuts[0]].mean()
        rest = d[ga > cuts[0]].mean()
        cover = [r.get("area_within_2sd") for r in rows if r.get("area_within_2sd") not in (None, "")]
        info = {"mean_dice": float(d.mean()), "floor_ellipse": floors.get(dom),
                "gain_over_floor": float(d.mean() - floors[dom]) if dom in floors else None,
                "empty_prediction_rate": empty, "full_frame_rate": full, "median_area_ratio": ratio,
                "empty_ground_truth": int((ga == 0).sum()), "dice_small_tercile": float(small),
                "dice_other_terciles": float(rest),
                "area_2sd_coverage": (float(np.mean([str(c) == "True" for c in cover])) if cover else None)}
        out["domains"][dom] = info
        put(f"{dom}_no_degenerate_predictions",
            empty <= th["max_empty_prediction_rate"] and full <= th["max_full_frame_rate"],
            {"empty": round(empty, 4), "full_frame": round(full, 4)},
            f"empty <= {th['max_empty_prediction_rate']} and full-frame <= {th['max_full_frame_rate']}")
        put(f"{dom}_area_unbiased", lo <= ratio <= hi, round(ratio, 3), f"median pred/gt area in [{lo}, {hi}]",
            warn_only=True)
        put(f"{dom}_ground_truth_non_empty", int((ga == 0).sum()) == 0, int((ga == 0).sum()),
            "no empty reference masks (Dice=1 on empty/empty would inflate the mean)")
        if dom == "clinical":
            diff = float(d.mean()) - val_dice
            put("clinical_test_not_suspiciously_above_val", diff <= th["max_test_above_val"], round(diff, 4),
                f"test - val <= {th['max_test_above_val']} (larger = check leakage)")
            put("clinical_test_not_far_below_val", diff >= -th["max_test_below_val"], round(diff, 4),
                f"test - val >= -{th['max_test_below_val']} (larger drop = shift to explain)", warn_only=True)
    out["verdict"] = "fail" if any(c["status"] == "fail" for c in checks.values()) else (
        "warn" if any(c["status"] == "warn" for c in checks.values()) else "pass")
    return out


def audit_repetitions(test_means: Sequence[float], thresholds: Mapping[str, object] = AUDIT_THRESHOLDS
                      ) -> Dict[str, object]:
    """Stability across independent repetitions of the same arm."""
    a = np.asarray(test_means, dtype=np.float64)
    cv = float(a.std(ddof=1) / a.mean()) if len(a) > 1 else float("nan")
    return {"n": int(len(a)), "means": a.round(4).tolist(), "cv": cv,
            "status": "pass" if len(a) > 1 and cv <= thresholds["max_cv_across_repetitions"] else "fail",
            "rule": f"CV of test Dice across repetitions <= {thresholds['max_cv_across_repetitions']}"}


def find_checkpoint(fold_dir: Optional[Path], name: str) -> Optional[Path]:
    """Checkpoint file whatever its extension: 2.8.1 writes ``.pth``, later versions ``.safetensors``.

    Assuming one extension made a finished training look unfinished, and a relaunch would have
    retrained over it.
    """
    if fold_dir is None:
        return None
    for ext in (".pth", ".safetensors"):
        f = Path(fold_dir) / f"{name}{ext}"
        if f.is_file():
            return f
    return None
