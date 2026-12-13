"""nnU-Net v2 baseline under the frozen dual-domain splits (protocol: docs/66).

Pure Python + numpy + PIL so every step except training itself is testable without a GPU.
Torch is imported lazily and only for the bilinear upsampling that mirrors the comparator.
"""
from __future__ import annotations

import csv
import hashlib
import json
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
            "group_id": case.group_id, "orig_w": w, "orig_h": h, "nnunet_w": nw, "nnunet_h": nh}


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


def write_training_set(cases: Sequence[Case], dataset_dir: Path,
                       long_side: int = LONG_SIDE) -> List[Dict[str, object]]:
    rows = [convert_case(c, dataset_dir / "imagesTr", dataset_dir / "labelsTr", long_side)
            for c in cases]
    (dataset_dir / "dataset.json").write_text(json.dumps(dataset_json(len(rows)), indent=2),
                                              encoding="utf-8")
    write_json(dataset_dir / "case_map.json", rows)
    return rows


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


def evaluate_case(prob_small: np.ndarray, case: Case, meta: Optional[Mapping[str, str]] = None,
                  ) -> Dict[str, object]:
    gt = load_binary_mask(case.mask_path)
    h, w = gt.shape
    prob = upsample_bilinear(prob_small, w, h)
    rec: Dict[str, object] = {"img_id": case.img_id, **seg_metrics(prob >= PROB_THRESHOLD, gt)}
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
