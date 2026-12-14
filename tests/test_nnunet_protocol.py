"""Tests for the nnU-Net baseline protocol helpers (docs/66). No GPU, no nnU-Net install."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dermssl.segmentation_baselines import nnunet_protocol as npr

REPO = Path(__file__).resolve().parents[1]


def _img(path: Path, w: int, h: int, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(path)
    return path


def _mask(path: Path, w: int, h: int, box=(0.25, 0.25, 0.75, 0.75)) -> Path:
    m = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h)
    m[y0:y1, x0:x1] = 255
    Image.fromarray(m).save(path)
    return path


def test_seg_metrics_matches_comparator_implementation():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("comparator module imports torch")
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    try:
        ref = importlib.import_module("train_unified_dpt_segmenter")
    except ImportError as exc:  # optional deps of the trainer (pandas, etc.)
        pytest.skip(f"comparator not importable: {exc}")
    rng = np.random.default_rng(0)
    cases = [(rng.random((40, 50)) > 0.5, rng.random((40, 50)) > 0.6) for _ in range(20)]
    cases += [(np.zeros((8, 8), bool), np.zeros((8, 8), bool)),
              (np.ones((8, 8), bool), np.zeros((8, 8), bool))]
    for pred, gt in cases:
        assert npr.seg_metrics(pred, gt) == ref.seg_metrics(pred, gt)


def test_seg_metrics_edge_cases():
    empty = np.zeros((4, 4), bool)
    assert npr.seg_metrics(empty, empty)["dice"] == 1.0
    full = np.ones((4, 4), bool)
    r = npr.seg_metrics(full, empty)
    assert r["dice"] == 0.0 and r["zero_overlap"] is True
    with pytest.raises(ValueError):
        npr.seg_metrics(np.zeros((3, 3)), np.zeros((4, 4)))


def test_resized_size_preserves_aspect_and_never_upscales():
    assert npr.resized_size(1024, 768) == (512, 384)
    assert npr.resized_size(300, 200) == (300, 200)
    assert npr.resized_size(767, 1022)[1] == 512


def test_convert_case_writes_nnunet_layout_with_binary_labels(tmp_path):
    ip = _img(tmp_path / "PAT_1_2_3.png", 1000, 600)
    mp = _mask(tmp_path / "PAT_1_2_3_mask.png", 1000, 600)
    case = npr.Case("PAT_1_2_3.png", "clinical", ip, mp, "PAT_1")
    row = npr.convert_case(case, tmp_path / "imagesTr", tmp_path / "labelsTr")
    assert row["case_key"] == "pad_PAT_1_2_3"
    img = Image.open(tmp_path / "imagesTr" / "pad_PAT_1_2_3_0000.png")
    lab = Image.open(tmp_path / "labelsTr" / "pad_PAT_1_2_3.png")
    assert img.mode == "RGB" and img.size == (512, 307)
    assert lab.mode == "L" and lab.size == img.size
    assert set(np.unique(np.asarray(lab)).tolist()) == {0, 1}


def test_convert_case_rejects_mask_size_mismatch(tmp_path):
    ip = _img(tmp_path / "a.png", 100, 80)
    mp = _mask(tmp_path / "a_mask.png", 90, 80)
    with pytest.raises(ValueError):
        npr.convert_case(npr.Case("a.png", "clinical", ip, mp, "p"), tmp_path / "i", tmp_path / "l")


def test_dataset_json_is_natural_image_two_class():
    d = npr.dataset_json(5)
    assert d["overwrite_image_reader_writer"] == "NaturalImage2DIO"
    assert d["labels"] == {"background": 0, "lesion": 1} and d["file_ending"] == ".png"


def test_assert_disjoint_detects_patient_leakage(tmp_path):
    a = npr.Case("PAT_1_1_1.png", "clinical", tmp_path, tmp_path, "PAT_1")
    b = npr.Case("PAT_1_9_9.png", "clinical", tmp_path, tmp_path, "PAT_1")
    c = npr.Case("PAT_2_1_1.png", "clinical", tmp_path, tmp_path, "PAT_2")
    with pytest.raises(RuntimeError, match="leakage"):
        npr.assert_disjoint([a], [b])
    assert npr.assert_disjoint([a], [c])["group_overlap"] == 0


def test_pad_cases_maps_masks_and_enforces_requested_ids(tmp_path):
    imgs, masks = tmp_path / "imgs", tmp_path / "masks"
    imgs.mkdir()
    masks.mkdir()
    for i in range(3):
        _img(imgs / f"PAT_{i}_0_0.png", 20, 20)
        _mask(masks / f"PAT_{i}_0_0_mask.png", 20, 20)
    rows = [{"img_id": f"PAT_{i}_0_0.png", "stem": f"PAT_{i}_0_0", "split": s, "patient_id": f"PAT_{i}"}
            for i, s in enumerate(["train", "train", "test"])]
    ii = npr.index_files(imgs, {".png"})
    mi = npr.index_files(masks, {".png"})
    tr = npr.pad_cases(rows, ii, mi, "train", keep_ids={"PAT_0_0_0.png"})
    assert [c.img_id for c in tr] == ["PAT_0_0_0.png"]
    with pytest.raises(RuntimeError):
        npr.pad_cases(rows, ii, mi, "train", keep_ids={"PAT_0_0_0.png", "PAT_2_0_0.png"})


def test_lesion_probability_and_evaluate_case_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    assert torch is not None
    w, h = 200, 100
    mp = _mask(tmp_path / "m.png", w, h)
    nw, nh = npr.resized_size(w, h, 64)
    gt_small = np.asarray(Image.open(mp).convert("L").resize((nw, nh), Image.Resampling.NEAREST)) > 127
    probs = np.stack([1.0 - gt_small, gt_small]).astype(np.float32)[:, None]  # (C,1,H,W)
    np.savez(tmp_path / "case.npz", probabilities=probs)
    prob = npr.lesion_probability(tmp_path / "case.npz")
    assert prob.shape == (nh, nw)
    rec = npr.evaluate_case(prob, npr.Case("x", "dermoscopy", mp, mp, "x"), {"patient_id": "P"})
    assert rec["dice"] > 0.95 and rec["patient_id"] == "P"


def _write_pred(path: Path, dice: dict, patients: dict) -> Path:
    with path.open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["img_id", "dice", "patient_id"])
        wr.writeheader()
        for k, v in dice.items():
            wr.writerow({"img_id": k, "dice": v, "patient_id": patients[k]})
    return path


def test_per_image_mean_requires_identical_image_sets(tmp_path):
    pats = {"a": "P1", "b": "P2", "c": "P3"}
    p1 = _write_pred(tmp_path / "1.csv", {"a": 0.5, "b": 0.7}, pats)
    p2 = _write_pred(tmp_path / "2.csv", {"a": 0.7, "b": 0.9}, pats)
    assert npr.per_image_mean([p1, p2]) == pytest.approx({"a": 0.6, "b": 0.8})
    p3 = _write_pred(tmp_path / "3.csv", {"a": 0.5, "c": 0.7}, pats)
    with pytest.raises(RuntimeError):
        npr.per_image_mean([p1, p3])


def test_cluster_bootstrap_is_wider_than_image_bootstrap_for_correlated_clusters():
    rng = np.random.default_rng(1)
    a, b, clusters = {}, {}, {}
    for p in range(30):
        shift = rng.normal(0, 0.1)  # patient-level effect shared by its images
        for k in range(6):
            i = f"p{p}_{k}"
            b[i] = 0.7
            a[i] = 0.7 + 0.01 + shift + rng.normal(0, 0.005)
            clusters[i] = f"p{p}"
    by_img = npr.paired_cluster_bootstrap(a, b, None, n_boot=2000)
    by_pat = npr.paired_cluster_bootstrap(a, b, clusters, n_boot=2000)
    assert by_pat["n_clusters"] == 30 and by_img["n_clusters"] == 180
    assert by_pat["delta"] == pytest.approx(by_img["delta"])
    w = lambda r: r["ci95_high"] - r["ci95_low"]  # noqa: E731
    assert w(by_pat) > 1.5 * w(by_img)


def test_cluster_bootstrap_is_deterministic_and_rejects_unpaired():
    a = {"x": 0.9, "y": 0.8}
    b = {"x": 0.7, "y": 0.6}
    assert npr.paired_cluster_bootstrap(a, b) == npr.paired_cluster_bootstrap(a, b)
    with pytest.raises(RuntimeError):
        npr.paired_cluster_bootstrap(a, {"x": 0.1})


def test_holm_adjustment_is_monotone():
    adj = npr.holm({"C1": 0.01, "C2": 0.04})
    assert adj == {"C1": 0.02, "C2": 0.04}
    assert npr.holm({"C1": 0.03, "C2": 0.02}) == {"C2": 0.04, "C1": 0.04}


@pytest.mark.parametrize("lo,hi,p,expected", [
    (0.01, 0.05, 0.01, "superior"),
    (0.01, 0.05, 0.20, "inconclusive"),
    (-0.05, -0.01, None, "inferior"),
    (-0.015, 0.012, None, "equivalent"),
    (-0.03, 0.01, None, "inconclusive"),
])
def test_verdict_rules(lo, hi, p, expected):
    assert npr.verdict(lo, hi, p) == expected


def test_choose_epochs_follows_budget_rule():
    log = "Epoch time: 90.0 s\nEpoch time: 30.0 s\nEpoch time: 31.0 s\nEpoch time: 29.0 s\n"
    times = npr.epoch_times_from_log(log)
    assert times == [90.0, 30.0, 31.0, 29.0]
    cheap = npr.choose_epochs(times, compute_units_per_hour=1.0, compute_units_available=200)
    assert cheap["median_epoch_seconds"] == 30.0
    assert cheap["chosen_epochs"] == 1000  # 6*(8.33+0.5)=53 units <= 170
    costly = npr.choose_epochs(times, compute_units_per_hour=5.0, compute_units_available=200)
    assert costly["chosen_epochs"] == 250 and costly["trainer"] == "nnUNetTrainer_250epochs"


def test_cli_contrast_end_to_end(tmp_path):
    import subprocess
    import sys
    pats = {f"i{k}": f"P{k // 2}" for k in range(20)}
    rng = np.random.default_rng(3)
    a_files, b_files = [], []
    for s in range(3):
        a_files.append(str(_write_pred(tmp_path / f"a{s}.csv",
                                       {i: 0.8 + rng.normal(0, 0.01) for i in pats}, pats)))
        b_files.append(str(_write_pred(tmp_path / f"b{s}.csv",
                                       {i: 0.7 + rng.normal(0, 0.01) for i in pats}, pats)))
    spec = {"contrasts": {
        "C1": {"label": "A vs B", "domain": "clinical", "a": a_files, "b": b_files,
               "cluster_col": "patient_id"},
        "S1": {"label": "A vs B images", "domain": "isic2018", "a": a_files, "b": b_files}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(REPO / "scripts" / "nnunet_baseline.py"), "contrast",
                    "--spec", str(tmp_path / "spec.json"), "--out", str(out)], check=True)
    res = json.loads(out.read_text())["contrasts"]
    assert res["C1"]["n_clusters"] == 10 and res["C1"]["verdict"] == "superior"
    assert res["C1"]["p_holm"] is not None and res["S1"]["status"] == "secondary_unadjusted"


def test_cli_prepare_and_evaluate_end_to_end_on_synthetic_data(tmp_path):
    """prepare (train/val/test, splits_final) -> fake probabilities -> evaluate, sanity, report."""
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import subprocess
    import sys
    drive, pad_img, pad_mask = tmp_path / "drive", tmp_path / "pad_img", tmp_path / "pad_mask"
    ph2, isic_in, isic_gt = tmp_path / "ph2", tmp_path / "isic_in", tmp_path / "isic_gt"
    for d in (drive / "splits", pad_img, pad_mask, ph2, isic_in, isic_gt):
        d.mkdir(parents=True)
    rows = []
    plan = [("train", "P1"), ("train", "P2"), ("val", "P4"), ("test", "P3"), ("test", "P3")]
    for k, (split, pat) in enumerate(plan):
        iid = f"PAT_{k}_0_{k}.png"
        _img(pad_img / iid, 300, 200, seed=k)
        _mask(pad_mask / f"PAT_{k}_0_{k}_mask.png", 300, 200)
        rows.append({"img_id": iid, "stem": Path(iid).stem, "split": split, "patient_id": pat,
                     "is_hard_region": str(k % 2), "region": "FACE", "diagnostic": "BCC"})
    with (drive / "splits" / "pad_ufes_valid_splits.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (drive / "splits" / "regimes.json").write_text(json.dumps(
        {"1_8": {"labeled_ids": ["PAT_0_0_0.png"]},
         "full": {"labeled_ids": ["PAT_0_0_0.png", "PAT_1_0_1.png"]}}))
    recs = []
    for k, split in enumerate(["train", "train", "val"]):
        ip, mp = _img(ph2 / f"IMD{k}.bmp", 120, 90, seed=10 + k), _mask(ph2 / f"IMD{k}_lesion.bmp", 120, 90)
        recs.append({"image_id": f"IMD{k}", "case_group_id": f"IMD{k}", "split": split,
                     "image_path": ip.name, "mask_path": mp.name,
                     "image_sha256": npr.sha256_file(ip), "mask_sha256": npr.sha256_file(mp)})
    (drive / "ph2_156_39_manifest.json").write_text(json.dumps({"records": recs}))
    for k in range(2):
        Image.open(_img(isic_in / f"ISIC_{k}.png", 700, 500, seed=20 + k)).save(isic_in / f"ISIC_{k}.jpg")
        (isic_in / f"ISIC_{k}.png").unlink()
        _mask(isic_gt / f"ISIC_{k}_segmentation.png", 700, 500)
    out = tmp_path / "work"
    cli = [sys.executable, str(REPO / "scripts" / "nnunet_baseline.py")]
    subprocess.run(cli + ["prepare", "--arm", "N-FULL", "--dataset-id", "702", "--dataset-name", "T",
                          "--drive-root", str(drive), "--pad-images", str(pad_img), "--pad-masks", str(pad_mask),
                          "--ph2-root", str(ph2), "--isic-input", str(isic_in), "--isic-gt", str(isic_gt),
                          "--out", str(out), "--expect-clinical-test", "2", "--expect-ph2-train", "2",
                          "--expect-ph2-val", "1", "--expect-isic", "2",
                          "--pad-splits-sha256", npr.sha256_file(drive / "splits" / "pad_ufes_valid_splits.csv")],
                   check=True)
    ds = out / "nnUNet_raw" / "Dataset702_T"
    assert json.loads((ds / "dataset.json").read_text())["numTraining"] == 6  # 4 train + 2 val
    split = json.loads((ds / "splits_final.json").read_text())
    assert len(split) == 1 and len(split[0]["train"]) == 4 and len(split[0]["val"]) == 2
    assert not set(split[0]["train"]) & set(split[0]["val"])
    for name in ("val", "clinical", "isic2018"):
        cmap_path = out / "test_images" / name / "case_map.json"
        cmap = json.loads(cmap_path.read_text())
        pred = tmp_path / f"pred_{name}"
        pred.mkdir()
        for r in cmap:
            gt = np.asarray(Image.open(r["mask_path"]).convert("L").resize((r["nnunet_w"], r["nnunet_h"]),
                            Image.Resampling.NEAREST)) > 127
            np.savez_compressed(pred / f"{r['case_key']}.npz",
                                probabilities=np.stack([1.0 - gt, gt]).astype(np.float32)[:, None])
        out_csv = tmp_path / f"{name}.csv"
        subprocess.run(cli + ["evaluate", "--case-map", str(cmap_path), "--pred-dir", str(pred),
                              "--out-csv", str(out_csv), "--save-masks", str(tmp_path / "masks" / name)],
                       check=True)
        got = npr.read_csv_rows(out_csv)
        assert len(got) == 2 and all(float(r["dice"]) > 0.97 for r in got)
        assert all(r["area_within_2sd"] in ("True", "False") for r in got)
        assert len(list((tmp_path / "masks" / name).glob("*.png"))) == 2
        if name == "clinical":
            assert {r["patient_id"] for r in got} == {"P3"} and got[0]["diagnostic"] == "BCC"
    subprocess.run(cli + ["train-area", "--dataset-dir", str(ds), "--out", str(tmp_path / "area.json")], check=True)
    subprocess.run(cli + ["sanity", "--case-map", str(out / "test_images" / "clinical" / "case_map.json"),
                          "--train-area-json", str(tmp_path / "area.json"), "--name", "clinical",
                          "--out-dir", str(tmp_path / "sanity")], check=True)
    assert set(json.loads((tmp_path / "sanity" / "clinical_sanity_summary.json").read_text())) == {"ellipse", "otsu"}
    subprocess.run(cli + ["report", "--csv", str(tmp_path / "clinical.csv"), "--out", str(tmp_path / "rep.json")],
                   check=True)
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["n"] == 2 and "lesion_size_tercile" in rep["strata"] and "gate_fragmented" in rep


def test_cli_contrast_takes_clusters_from_whichever_side_has_them(tmp_path):
    import subprocess
    import sys
    pats = {f"i{k}": f"P{k // 2}" for k in range(10)}
    a = tmp_path / "a.csv"
    with a.open("w", newline="") as fh:  # side A without patient_id (e.g. the 026 export)
        wr = csv.DictWriter(fh, fieldnames=["img_id", "dice"])
        wr.writeheader()
        wr.writerows({"img_id": i, "dice": 0.6} for i in pats)
    b = _write_pred(tmp_path / "b.csv", {i: 0.7 for i in pats}, pats)
    spec = {"contrasts": {"S5": {"a": [str(a)], "b": [str(b)], "cluster_col": "patient_id"}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    out = tmp_path / "out.json"
    subprocess.run([sys.executable, str(REPO / "scripts" / "nnunet_baseline.py"), "contrast",
                    "--spec", str(tmp_path / "spec.json"), "--out", str(out)], check=True)
    res = json.loads(out.read_text())["contrasts"]["S5"]
    assert res["n_clusters"] == 5 and res["delta"] == pytest.approx(-0.1)


def _log(n, dice_fn, vloss_fn=None):
    lines = []
    for e in range(n):
        d = dice_fn(e)
        v = vloss_fn(e) if vloss_fn else -d
        lines += [f"2026-12-14 00:00:00.0: Epoch {e}",
                  f"2026-12-14 00:00:00.1: Current learning rate: 0.01",
                  f"2026-12-14 00:00:00.2: train_loss {-0.5 - e * 0.002:.4f}",
                  f"2026-12-14 00:00:00.3: val_loss {v:.4f}",
                  f"2026-12-14 00:00:00.4: Pseudo dice [np.float32({d:.4f})]",
                  f"2026-12-14 00:00:00.5: Epoch time: 57.3 s"]
    return "\n".join(lines)


def test_parse_training_log_and_convergence_detects_dice_overfitting():
    rows = npr.parse_training_log(_log(200, lambda e: min(0.9, 0.5 + e * 0.004) - max(0, e - 120) * 0.001))
    assert len(rows) == 200 and rows[0]["epoch_seconds"] == 57.3
    s = npr.convergence_summary(rows)
    assert s["dice_overfitting"] is True and s["verdict"] == "dice_overfitting"
    assert 90 <= s["best_ema_epoch"] <= 140 and s["epoch_reaching_99pct_of_best"] < s["best_ema_epoch"]


def test_convergence_rising_curve_is_not_overfitting_and_short_runs_are_inconclusive():
    """Regression: a curve still rising was flagged as a drop (seen live at epoch 9)."""
    rising = npr.parse_training_log(_log(200, lambda e: 0.6 + 0.3 * (1 - np.exp(-e / 60))))
    s = npr.convergence_summary(rising)
    assert s["dice_overfitting"] is False and s["late_ema_degradation"] == 0.0
    short = npr.convergence_summary(npr.parse_training_log(_log(9, lambda e: 0.67 + e * 0.002)))
    assert short["verdict"] == "insufficient_epochs" and short["overfitting_signature"] is None


def test_convergence_separates_calibration_divergence_from_dice_overfitting():
    rows = npr.parse_training_log(_log(200, lambda e: 0.6 + 0.2 * (1 - np.exp(-e / 40)),
                                       lambda e: -0.5 + max(0, e - 20) * 0.0005))
    s = npr.convergence_summary(rows)
    assert s["dice_overfitting"] is False and s["calibration_divergence"] is True
    assert s["verdict"] == "calibration_divergence"


def test_choose_checkpoint_prefers_validation_winner():
    assert npr.choose_checkpoint({"checkpoint_final": 0.80, "checkpoint_best": 0.82}) == "checkpoint_best"
    assert npr.choose_checkpoint({"checkpoint_final": 0.82, "checkpoint_best": 0.82}) == "checkpoint_final"


def test_trivial_predictors():
    m = npr.center_ellipse_mask(100, 200, 0.2)
    assert abs(m.mean() - 0.2) < 0.02
    img = np.full((50, 50, 3), 200, np.uint8)
    img[15:35, 15:35] = 40
    assert npr.seg_metrics(npr.otsu_mask(img), img[..., 0] < 100)["dice"] == 1.0


def test_area_uncertainty_first_order():
    p = np.full((10, 10), 0.5)
    u = npr.area_uncertainty(p)
    assert u["expected_area_frac"] == pytest.approx(0.5)
    assert u["area_sd_frac"] == pytest.approx(np.sqrt(100 * 0.25) / 100)
    assert npr.area_uncertainty(np.ones((10, 10)))["area_sd_frac"] == 0.0


@pytest.mark.parametrize("name", list(npr.INVARIANCE_TRANSFORMS))
def test_invariance_transforms_round_trip(name):
    """A perfectly equivariant segmenter must get consistency 1 after the inverse mapping."""
    h, w = 64, 96
    mask = np.zeros((h, w), np.float32)
    mask[20:44, 30:66] = 1.0
    img = Image.fromarray((np.stack([mask] * 3, -1) * 255).astype(np.uint8))
    t = np.asarray(npr.apply_transform(img, name).convert("L"), np.float32) / 255.0
    pred_t = (t > 0.5).astype(np.float32) if not name.startswith(("brightness", "gamma")) else (t > 0.3).astype(np.float32)
    back, valid = npr.invert_transform(pred_t, name)
    assert back.shape == (h, w) and valid.shape == (h, w)
    d = npr.seg_metrics(back[valid] >= 0.5, mask[valid] >= 0.5)["dice"]
    assert d > 0.93


def test_invariance_metrics_flags_unstable_prediction():
    base = np.zeros((40, 40), np.float32)
    base[10:30, 10:30] = 1
    ok = {t: (base.copy(), np.ones_like(base, bool)) for t in ("hflip", "rot90")}
    assert npr.invariance_metrics(base, ok)["consistency_dice"] == 1.0
    bad_mask = np.zeros_like(base)
    bad_mask[0:10, 0:10] = 1
    bad = dict(ok, gamma_1_5=(bad_mask, np.ones_like(base, bool)))
    r = npr.invariance_metrics(base, bad)
    assert r["min_consistency_dice"] == 0.0 and r["area_cv"] > 0.3


def test_per_case_report_gates():
    rows = [{"img_id": f"i{k}", "dice": str(0.9 if k % 4 else 0.1), "gt_area": str(0.1 + k / 100),
             "pred_area": "0.1", "n_components": "1" if k % 4 else "3", "touches_border": str(k % 4 == 0),
             "mean_entropy": str(0.05 if k % 4 else 0.4), "uncertain_fraction": "0.1",
             "diagnostic": "BCC" if k % 2 else "NEV", "region": "FACE"} for k in range(40)]
    rep = npr.per_case_report(rows)
    assert rep["gate_fragmented"]["kept_mean_dice"] == pytest.approx(0.9)
    assert rep["gate_mean_entropy"]["spearman_score_vs_dice"] < -0.5
    assert rep["worst_cases"][0]["dice"] == "0.1"


def _rows(dice, gt, pred, extra=None):
    return [{"img_id": f"i{k}", "dice": str(d), "gt_area": str(g), "pred_area": str(p), **(extra or {})}
            for k, (d, g, p) in enumerate(zip(dice, gt, pred))]


def test_audit_repetition_passes_a_healthy_run_and_fails_a_blind_one():
    rng = np.random.default_rng(0)
    gt = rng.uniform(0.02, 0.5, 120)
    conv = {"overfitting_signature": False, "late_ema_degradation": 0.0, "late_val_loss_rise": 0.0,
            "calibration_divergence": False, "best_ema_pseudo_dice": 0.82, "rule": "r"}
    floors = {"val": 0.55, "clinical": 0.52, "isic2018": 0.5}
    good = npr.audit_repetition(_rows([0.80] * 120, gt, gt * 1.02),
                                {"clinical": _rows([0.78] * 120, gt, gt), "isic2018": _rows([0.85] * 120, gt, gt)},
                                floors, conv)
    assert good["verdict"] == "pass" and good["domains"]["clinical"]["gain_over_floor"] == pytest.approx(0.26)
    blind = npr.audit_repetition(_rows([0.56] * 120, gt, gt),
                                 {"clinical": _rows([0.53] * 120, gt, gt), "isic2018": _rows([0.5] * 120, gt, gt)},
                                 floors, dict(conv, best_ema_pseudo_dice=0.95))
    assert blind["checks"]["learns_beyond_center_prior"]["status"] == "fail"
    assert blind["checks"]["pseudo_dice_not_misleading"]["status"] == "warn"
    assert blind["verdict"] == "fail"


def test_audit_flags_leakage_like_test_jump_and_degenerate_masks():
    gt = np.full(100, 0.2)
    conv = {"overfitting_signature": False, "late_ema_degradation": 0.0, "late_val_loss_rise": 0.0,
            "calibration_divergence": False, "best_ema_pseudo_dice": 0.7, "rule": "r"}
    pred = np.where(np.arange(100) < 5, 0.0, 0.2)   # 5 % empty predictions
    res = npr.audit_repetition(_rows([0.70] * 100, gt, gt),
                               {"clinical": _rows([0.80] * 100, gt, pred), "isic2018": _rows([0.8] * 100, gt, gt)},
                               {"val": 0.5, "clinical": 0.5, "isic2018": 0.5}, conv)
    assert res["checks"]["clinical_test_not_suspiciously_above_val"]["status"] == "fail"
    assert res["checks"]["clinical_no_degenerate_predictions"]["status"] == "fail"


def test_audit_repetitions_cv():
    assert npr.audit_repetitions([0.74, 0.739, 0.741])["status"] == "pass"
    assert npr.audit_repetitions([0.70, 0.76, 0.80])["status"] == "fail"


def test_audit_marks_insufficient_epochs_as_fail():
    gt = np.full(50, 0.2)
    conv = npr.convergence_summary(npr.parse_training_log(_log(9, lambda e: 0.7)))
    res = npr.audit_repetition(_rows([0.8] * 50, gt, gt), {"clinical": _rows([0.78] * 50, gt, gt),
                               "isic2018": _rows([0.8] * 50, gt, gt)},
                               {"val": 0.5, "clinical": 0.5, "isic2018": 0.5}, dict(conv, best_ema_pseudo_dice=0.8))
    assert res["checks"]["no_overfitting_signature"]["value"] == "insufficient_epochs"
    assert res["verdict"] == "fail"


def test_audit_reports_validation_by_domain_against_its_own_floor():
    conv = {"overfitting_signature": False, "late_ema_degradation": 0.0, "late_val_loss_rise": 0.0,
            "calibration_divergence": False, "best_ema_pseudo_dice": 0.8, "rule": "r"}
    val = ([{"img_id": f"PAT_{k}_1_1.png", "dice": "0.80", "gt_area": "0.2", "pred_area": "0.2"} for k in range(20)]
           + [{"img_id": f"IMD{k:03d}", "dice": "0.60", "gt_area": "0.2", "pred_area": "0.2"} for k in range(5)])
    floor_rows = ([{"img_id": f"PAT_{k}_1_1.png", "dice": "0.55"} for k in range(20)]
                  + [{"img_id": f"IMD{k:03d}", "dice": "0.58"} for k in range(5)])
    gt = np.full(30, 0.2)
    res = npr.audit_repetition(val, {"clinical": _rows([0.78] * 30, gt, gt), "isic2018": _rows([0.8] * 30, gt, gt)},
                               {"val": 0.55, "clinical": 0.5, "isic2018": 0.5, "val_rows": floor_rows}, conv)
    assert res["val_by_domain"]["clinical"]["n"] == 20 and res["val_by_domain"]["dermoscopy"]["n"] == 5
    assert res["checks"]["val_clinical_learns_beyond_center_prior"]["status"] == "pass"
    assert res["checks"]["val_dermoscopy_learns_beyond_center_prior"]["status"] == "fail"


@pytest.mark.parametrize("ext", [".pth", ".safetensors"])
def test_find_checkpoint_recognises_a_finished_training_with_either_extension(tmp_path, ext):
    """Regression: assuming .safetensors made nnU-Net 2.8.1 runs (.pth) look unfinished."""
    assert npr.find_checkpoint(None, "checkpoint_final") is None
    assert npr.find_checkpoint(tmp_path, "checkpoint_final") is None
    (tmp_path / f"checkpoint_final{ext}").write_bytes(b"x")
    assert npr.find_checkpoint(tmp_path, "checkpoint_final").name == f"checkpoint_final{ext}"
    assert npr.find_checkpoint(tmp_path, "checkpoint_best") is None
