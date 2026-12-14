"""Run the nnU-Net baseline protocol (docs/66) on UNABIA with one worker per GPU.

Usage (from $BASE):
  venv/bin/python repo/cluster/nnunet_baseline/run_cluster.py prepare
  CUDA_VISIBLE_DEVICES=0 venv/bin/python repo/cluster/nnunet_baseline/run_cluster.py worker --name gpu0
  CUDA_VISIBLE_DEVICES=1 venv/bin/python repo/cluster/nnunet_baseline/run_cluster.py worker --name gpu1
  venv/bin/python repo/cluster/nnunet_baseline/run_cluster.py report

Workers claim repetitions atomically (mkdir lock) so two GPUs never run the same one, and every
step is skipped when its output already exists, so a killed worker resumes where it stopped.
It mirrors notebooks/colab/nnunet_baseline_segmentacion.ipynb section by section.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(os.environ.get("BASE", "/home/jovyan/work/nnunet_baseline_v1"))
REPO = BASE / "repo"
sys.path.insert(0, str(REPO / "src"))
from dermssl.segmentation_baselines import nnunet_protocol as npr  # noqa: E402

PY = str(BASE / "venv" / "bin" / "python")
BIN = BASE / "venv" / "bin"
CLI = [PY, str(REPO / "scripts" / "nnunet_baseline.py")]
FROZEN = BASE / "frozen" / "tisage_clinical_v8_results"
WORK = BASE / "work"
OUT = BASE / "out"
ARMS = {701: ("N-1/8", "nnUNetBaselineEighth"), 702: ("N-FULL", "nnUNetBaselineFull")}
REPETITIONS = 3
FOLD = "0"
# Deviation 3 (docs/66): 250 epochs, decided before any test result; kept unchanged on the cluster.
TRAINER = "nnUNetTrainer_250epochs"
PAD_IMAGES = BASE / "raw" / "pad_ufes_20_hf"
PAD_MASKS = BASE / "pad_masks"
PH2_ROOT = Path("/home/jovyan/work/dermlip_slic_v8/data/ph2")  # 390/390 files match the frozen manifest
ISIC_IN = BASE / "isic2018" / "ISIC2018_Task1-2_Training_Input"
ISIC_GT = BASE / "isic2018" / "ISIC2018_Task1_Training_GroundTruth"

os.environ["nnUNet_raw"] = str(WORK / "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = str(WORK / "nnUNet_preprocessed")
os.environ.setdefault("nnUNet_n_proc_DA", "4")   # 8 CPUs shared by two GPU workers
os.environ["PATH"] = f"{BIN}:{os.environ['PATH']}"


def sh(cmd, log=None):
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    with (open(log, "a") if log else open(os.devnull, "w")) as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
        if p.wait() != 0:
            raise RuntimeError(f"command failed ({p.returncode}): {' '.join(cmd)}")


def env_info() -> dict:
    import torch
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"commit": commit, "nnunetv2": "2.8.1", "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "python": platform.python_version(), "host": platform.node(), "fold": FOLD,
            "platform": "UNABIA cluster", "nnUNet_n_proc_DA": os.environ["nnUNet_n_proc_DA"]}


def cmd_prepare(_a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    npr.require_hash(FROZEN / "splits" / "pad_ufes_valid_splits.csv", npr.EXPECTED_PAD_SPLITS_SHA256)
    common = ["--drive-root", FROZEN, "--pad-images", PAD_IMAGES, "--pad-masks", PAD_MASKS, "--ph2-root", PH2_ROOT,
              "--isic-input", ISIC_IN, "--isic-gt", ISIC_GT, "--out", WORK]
    for did, (arm, name) in ARMS.items():
        ds = WORK / "nnUNet_raw" / f"Dataset{did:03d}_{name}"
        if not (OUT / f"prepare_receipt_{did:03d}.json").is_file():
            sh(CLI + ["prepare", "--arm", arm, "--dataset-id", did, "--dataset-name", name] + common)
            shutil.copy(WORK / f"prepare_receipt_{did:03d}.json", OUT / f"prepare_receipt_{did:03d}.json")
        n_cases = json.loads((ds / "dataset.json").read_text())["numTraining"]
        pre = WORK / "nnUNet_preprocessed" / ds.name / "nnUNetPlans_2d"
        if not (pre.is_dir() and len(list(pre.glob("*.pkl"))) == n_cases):
            sh([BIN / "nnUNetv2_plan_and_preprocess", "-d", did, "-c", "2d", "--verify_dataset_integrity"])
        shutil.copy(ds / "splits_final.json", WORK / "nnUNet_preprocessed" / ds.name / "splits_final.json")
        shutil.copy(ds / "splits_final.json", OUT / f"splits_final_{did:03d}.json")
        if not (OUT / f"train_area_{did:03d}.json").is_file():
            sh(CLI + ["train-area", "--dataset-dir", ds, "--out", OUT / f"train_area_{did:03d}.json"])
        for ev in ("val", "clinical", "isic2018"):
            if not (OUT / "sanity" / f"{did}_{ev}_sanity_summary.json").is_file():
                sh(CLI + ["sanity", "--case-map", WORK / "test_images" / ev / "case_map.json",
                          "--train-area-json", OUT / f"train_area_{did:03d}.json", "--name", f"{did}_{ev}",
                          "--out-dir", OUT / "sanity"])
    npr.write_json(OUT / "epoch_decision_cluster.json", {
        "trainer": TRAINER, "chosen_epochs": 250,
        "note": "Deviation 3: 250 epochs fixed on Colab before any test result; kept on the cluster although "
                "the cluster has no compute-unit budget, to avoid re-deciding after seeing learning curves."})
    print("prepare complete")


def fold_dir_of(rep_dir: Path, did: int):
    hits = list((rep_dir / "nnUNet_results").glob(f"Dataset{did:03d}_*/{TRAINER}__nnUNetPlans__2d/fold_{FOLD}"))
    return hits[0] if hits else None


def predict(did, images, out_dir, chk, rep_dir):
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    os.environ["nnUNet_results"] = str(rep_dir / "nnUNet_results")
    sh([BIN / "nnUNetv2_predict", "-i", images, "-o", out_dir, "-d", did, "-c", "2d", "-f", FOLD, "-tr", TRAINER,
        "-chk", f"{chk}.safetensors", "--save_probabilities", "--disable_tta"])


def mean_dice(csv_path: Path) -> float:
    rows = npr.read_csv_rows(csv_path)
    return sum(float(r["dice"]) for r in rows) / len(rows)


def run_repetition(did: int, rep: int, worker: str) -> None:
    arm, _ = ARMS[did]
    rep_dir = OUT / f"Dataset{did:03d}" / f"rep{rep}"
    receipt = rep_dir / "receipt.json"
    if receipt.is_file() and json.loads(receipt.read_text()).get("status") == "COMPLETE":
        return
    rep_dir.mkdir(parents=True, exist_ok=True)
    os.environ["nnUNet_results"] = str(rep_dir / "nnUNet_results")
    t0 = time.time()
    fd = fold_dir_of(rep_dir, did)
    if not (fd and (fd / "checkpoint_final.safetensors").is_file()):
        cont = ["--c"] if fd and any(fd.glob("checkpoint_latest.*")) else []
        sh([BIN / "nnUNetv2_train", did, "2d", FOLD, "-tr", TRAINER] + cont, log=rep_dir / "train.log")
        fd = fold_dir_of(rep_dir, did)
    t_train = time.time() - t0
    sh(CLI + ["curves", "--fold-dir", fd, "--out-json", rep_dir / "learning_curves.json",
              "--out-png", rep_dir / "learning_curves.png", "--title", f"{arm} rep{rep}"])
    pred_root = WORK / "pred" / worker
    val_dice = {}
    for chk in ("checkpoint_final", "checkpoint_best"):
        csv_path = rep_dir / f"val_{chk}.csv"
        if not csv_path.is_file():
            pred = pred_root / f"{did}_{rep}_val_{chk}"
            predict(did, WORK / "test_images" / "val" / "images", pred, chk, rep_dir)
            sh(CLI + ["evaluate", "--case-map", WORK / "test_images" / "val" / "case_map.json",
                      "--pred-dir", pred, "--out-csv", csv_path])
            shutil.rmtree(pred)
        val_dice[chk] = mean_dice(csv_path)
    chosen = npr.choose_checkpoint(val_dice)
    for domain in ("clinical", "isic2018"):
        csv_path = rep_dir / f"{domain}_test_predictions.csv"
        pred = pred_root / f"{did}_{rep}_{domain}"
        need_inv = domain == "clinical" and rep == 1 and not (rep_dir / "clinical_invariance.json").is_file()
        if not csv_path.is_file() or need_inv:
            predict(did, WORK / "test_images" / domain / "images", pred, chosen, rep_dir)
        if not csv_path.is_file():
            masks = ["--save-masks", rep_dir / f"masks_{domain}"] if (domain == "clinical" or rep == 1) else []
            sh(CLI + ["evaluate", "--case-map", WORK / "test_images" / domain / "case_map.json",
                      "--pred-dir", pred, "--out-csv", csv_path] + masks)
            sh(CLI + ["report", "--csv", csv_path, "--out", rep_dir / f"{domain}_report.json"])
        if need_inv:
            inv_in = WORK / "invariance_in"
            if not inv_in.is_dir():
                sh(CLI + ["invariance-prepare", "--case-map", WORK / "test_images" / "clinical" / "case_map.json",
                          "--images-dir", WORK / "test_images" / "clinical" / "images", "--out-dir", inv_in])
            inv_pred = pred_root / f"{did}_{rep}_invariance"
            for t in npr.INVARIANCE_TRANSFORMS:
                predict(did, inv_in / t, inv_pred / t, chosen, rep_dir)
            sh(CLI + ["invariance-eval", "--case-map", WORK / "test_images" / "clinical" / "case_map.json",
                      "--base-pred-dir", pred, "--pred-root", inv_pred, "--eval-csv", csv_path,
                      "--out-csv", rep_dir / "clinical_invariance.csv", "--out-json", rep_dir / "clinical_invariance.json"])
            shutil.rmtree(inv_pred)
        if pred.is_dir():
            shutil.rmtree(pred)
    conv = json.loads((rep_dir / "learning_curves.json").read_text())["summary"]
    npr.write_json(receipt, {"status": "COMPLETE", "arm": arm, "dataset_id": did, "repetition": rep,
                             "trainer": TRAINER, "fold": FOLD, "environment": env_info(), "worker": worker,
                             "validation_dice": val_dice, "chosen_checkpoint": chosen, "convergence": conv,
                             "train_seconds": t_train, "total_seconds": time.time() - t0,
                             "pad_splits_sha256": npr.EXPECTED_PAD_SPLITS_SHA256, "tta": False,
                             "long_side": npr.LONG_SIDE, "protocol": "docs/66 v2 (cluster)"})
    sh(CLI + ["audit", "--rep-dir", rep_dir, "--sanity-dir", OUT / "sanity", "--dataset-id", did,
              "--out", rep_dir / "audit.json"])


def cmd_worker(a) -> None:
    locks = OUT / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    order = [(did, rep) for did in ARMS for rep in range(1, REPETITIONS + 1)]
    for did, rep in order:
        lock = locks / f"{did}_rep{rep}"
        try:
            lock.mkdir()
        except FileExistsError:
            owner = (lock / "owner").read_text() if (lock / "owner").is_file() else ""
            if owner != a.name:
                continue
        (lock / "owner").write_text(a.name)
        print(f"[{a.name}] Dataset{did} rep{rep}", flush=True)
        run_repetition(did, rep, a.name)
    print(f"[{a.name}] no more work", flush=True)


def cmd_report(_a) -> None:
    """Status of every repetition: receipt, chosen checkpoint, audit verdict, convergence verdict."""
    for did, (arm, _) in ARMS.items():
        for rep in range(1, REPETITIONS + 1):
            rep_dir = OUT / f"Dataset{did:03d}" / f"rep{rep}"
            r = json.loads((rep_dir / "receipt.json").read_text()) if (rep_dir / "receipt.json").is_file() else {}
            au = json.loads((rep_dir / "audit.json").read_text()) if (rep_dir / "audit.json").is_file() else {}
            print(f"{arm:7s} rep{rep}: status={r.get('status', 'pending')} chosen={r.get('chosen_checkpoint')} "
                  f"audit={au.get('verdict')} convergence={(r.get('convergence') or {}).get('verdict')}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare").set_defaults(fn=cmd_prepare)
    w = sub.add_parser("worker")
    w.add_argument("--name", required=True)
    w.set_defaults(fn=cmd_worker)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
