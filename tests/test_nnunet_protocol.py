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
    """prepare -> fake nnU-Net probabilities from ground truth -> evaluate gives Dice ~1."""
    pytest.importorskip("torch")
    import subprocess
    import sys
    drive, pad_img, pad_mask = tmp_path / "drive", tmp_path / "pad_img", tmp_path / "pad_mask"
    ph2, isic_in, isic_gt = tmp_path / "ph2", tmp_path / "isic_in", tmp_path / "isic_gt"
    for d in (drive / "splits", pad_img, pad_mask, ph2, isic_in, isic_gt):
        d.mkdir(parents=True)
    rows = []
    for k, (split, pat) in enumerate([("train", "P1"), ("train", "P2"), ("test", "P3"), ("test", "P3")]):
        iid = f"PAT_{k}_0_{k}.png"
        _img(pad_img / iid, 300, 200, seed=k)
        _mask(pad_mask / f"PAT_{k}_0_{k}_mask.png", 300, 200)
        rows.append({"img_id": iid, "stem": Path(iid).stem, "split": split, "patient_id": pat,
                     "is_hard_region": str(k % 2)})
    with (drive / "splits" / "pad_ufes_valid_splits.csv").open("w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (drive / "splits" / "regimes.json").write_text(json.dumps(
        {"1_8": {"labeled_ids": ["PAT_0_0_0.png"]}, "full": {"labeled_ids": ["PAT_0_0_0.png", "PAT_1_0_1.png"]}}))
    recs = []
    for k in range(2):
        ip, mp = _img(ph2 / f"IMD{k}.bmp", 120, 90, seed=10 + k), _mask(ph2 / f"IMD{k}_lesion.bmp", 120, 90)
        recs.append({"image_id": f"IMD{k}", "case_group_id": f"IMD{k}", "split": "train",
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
                          "--expect-isic", "2",
                          "--pad-splits-sha256", npr.sha256_file(drive / "splits" / "pad_ufes_valid_splits.csv")],
                   check=True)
    ds = out / "nnUNet_raw" / "Dataset702_T"
    assert json.loads((ds / "dataset.json").read_text())["numTraining"] == 4  # 2 PAD + 2 PH2
    assert len(list((ds / "labelsTr").glob("*.png"))) == 4
    for domain, sub, extra in (
            ("clinical", "clinical", ["--splits-csv", str(drive / "splits" / "pad_ufes_valid_splits.csv"),
                                      "--pad-images", str(pad_img), "--pad-masks", str(pad_mask)]),
            ("isic2018", "isic2018", ["--isic-input", str(isic_in), "--isic-gt", str(isic_gt)])):
        cmap = json.loads((out / "test_images" / sub / "case_map.json").read_text())
        pred = tmp_path / f"pred_{domain}"
        pred.mkdir()
        src = pad_mask if domain == "clinical" else isic_gt
        for r in cmap:
            name = (f"{Path(r['img_id']).stem}_mask.png" if domain == "clinical"
                    else f"{r['img_id']}_segmentation.png")
            gt = np.asarray(Image.open(src / name).convert("L").resize((r["nnunet_w"], r["nnunet_h"]),
                            Image.Resampling.NEAREST)) > 127
            np.savez_compressed(pred / f"{r['case_key']}.npz",
                                probabilities=np.stack([1.0 - gt, gt]).astype(np.float32)[:, None])
        out_csv = tmp_path / f"{domain}.csv"
        subprocess.run(cli + ["evaluate", "--domain", domain, "--case-map",
                              str(out / "test_images" / sub / "case_map.json"), "--pred-dir", str(pred),
                              "--out-csv", str(out_csv)] + extra, check=True)
        got = npr.read_csv_rows(out_csv)
        assert len(got) == 2 and all(float(r["dice"]) > 0.97 for r in got)
        if domain == "clinical":
            assert {r["patient_id"] for r in got} == {"P3"} and "is_hard_region" in got[0]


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
