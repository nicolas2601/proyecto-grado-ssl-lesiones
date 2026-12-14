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
NNUNET = [PY, str(REPO / "cluster" / "nnunet_baseline" / "nnunet_entry.py")]  # see its docstring
STOP_FILE = BASE / "STOP"  # touch it to stop every worker at the next epoch; signals are denied here
CLI = [PY, str(REPO / "scripts" / "nnunet_baseline.py")]
FROZEN = BASE / "frozen" / "tisage_clinical_v8_results"
WORK = BASE / "work"
SMOKE = os.environ.get("SMOKE") == "1"  # 5 epochs; every "test" step runs on validation images instead
OUT = BASE / ("smoke" if SMOKE else "out")
SANITY = BASE / "out" / "sanity"
ARMS = {701: ("N-1/8", "nnUNetBaselineEighth"), 702: ("N-FULL", "nnUNetBaselineFull")}
REPETITIONS = 1 if SMOKE else 3
FOLD = "0"
# Deviation 3 (docs/66): 250 epochs, decided before any test result; kept unchanged on the cluster.
TRAINER = "nnUNetTrainer_5epochs" if SMOKE else "nnUNetTrainer_250epochs"
PAD_IMAGES = BASE / "raw" / "pad_ufes_20_hf"
PAD_MASKS = BASE / "pad_masks"
PH2_ROOT = Path("/home/jovyan/work/dermlip_slic_v8/data/ph2")  # 390/390 files match the frozen manifest
ISIC_IN = BASE / "isic2018" / "ISIC2018_Task1-2_Training_Input"
ISIC_GT = BASE / "isic2018" / "ISIC2018_Task1_Training_GroundTruth"

os.environ["nnUNet_raw"] = str(WORK / "nnUNet_raw")
os.environ["nnUNet_preprocessed"] = str(WORK / "nnUNet_preprocessed")
os.environ.setdefault("DA_THREADS", "3")   # 8 CPUs shared by two GPU workers
os.environ.setdefault("nnUNet_def_n_proc", "8")
os.environ["STOP_FILE"] = str(STOP_FILE)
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
    commit = (REPO / "SOURCE_COMMIT").read_text().strip()  # code snapshot, never a clone on UNABIA
    return {"commit": commit, "nnunetv2": "2.8.1", "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "python": platform.python_version(), "host": platform.node(), "fold": FOLD,
            "platform": "UNABIA cluster", "da_threads": os.environ["DA_THREADS"]}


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
            sh(NNUNET + ["plan", "-d", did, "-c", "2d", "--verify_dataset_integrity"])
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


def eval_set(domain: str) -> Path:
    """Folder of an evaluation set. The smoke run never touches the test images."""
    return WORK / "test_images" / ("val" if SMOKE else domain)


def predict(did, images, out_dir, chk, rep_dir):
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    os.environ["nnUNet_results"] = str(rep_dir / "nnUNet_results")
    ckpt = npr.find_checkpoint(fold_dir_of(rep_dir, did), chk)
    if ckpt is None:
        raise FileNotFoundError(f"{chk} not found for Dataset{did} in {rep_dir}")
    sh(NNUNET + ["predict", "-i", images, "-o", out_dir, "-d", did, "-c", "2d", "-f", FOLD, "-tr", TRAINER,
        "-chk", ckpt.name, "--save_probabilities", "--disable_tta"])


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
    if npr.find_checkpoint(fd, "checkpoint_final") is None:
        cont = ["--c"] if fd and any(fd.glob("checkpoint_latest.*")) else []
        sh(NNUNET + ["train", did, "2d", FOLD, "-tr", TRAINER] + cont, log=rep_dir / "train.log")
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
            predict(did, eval_set(domain) / "images", pred, chosen, rep_dir)
        if not csv_path.is_file():
            masks = ["--save-masks", rep_dir / f"masks_{domain}"] if (domain == "clinical" or rep == 1) else []
            sh(CLI + ["evaluate", "--case-map", eval_set(domain) / "case_map.json",
                      "--pred-dir", pred, "--out-csv", csv_path] + masks)
            sh(CLI + ["report", "--csv", csv_path, "--out", rep_dir / f"{domain}_report.json"])
        if need_inv:
            inv_in = WORK / f"invariance_in_{'smoke_' if SMOKE else ''}{worker}"  # per worker: no build race
            if not inv_in.is_dir():
                sh(CLI + ["invariance-prepare", "--case-map", eval_set("clinical") / "case_map.json",
                          "--images-dir", eval_set("clinical") / "images", "--out-dir", inv_in])
            inv_pred = pred_root / f"{did}_{rep}_invariance"
            for t in npr.INVARIANCE_TRANSFORMS:
                predict(did, inv_in / t, inv_pred / t, chosen, rep_dir)
            sh(CLI + ["invariance-eval", "--case-map", eval_set("clinical") / "case_map.json",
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
    sh(CLI + ["audit", "--rep-dir", rep_dir, "--sanity-dir", SANITY, "--dataset-id", did,
              "--out", rep_dir / "audit.json"])


def cmd_worker(a) -> None:
    locks = OUT / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    order = [(did, rep) for did in ARMS for rep in range(1, REPETITIONS + 1)]
    for did, rep in order:
        if STOP_FILE.exists():
            print(f"[{a.name}] STOP file present, leaving", flush=True)
            return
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


def cmd_contrasts(_a) -> None:
    """Section 6 plus the domain-dilution check (4e). Refuses to run on unaudited repetitions."""
    ours = {}
    for did, (arm, _) in ARMS.items():
        dirs = [OUT / f"Dataset{did:03d}" / f"rep{r}" for r in range(1, REPETITIONS + 1)]
        verdicts = [json.loads((d / "audit.json").read_text())["verdict"] for d in dirs]
        if "fail" in verdicts:
            raise SystemExit(f"{arm}: audit verdicts {verdicts}; explain the failure before contrasting")
        ours[did] = {dom: [str(d / f"{dom}_test_predictions.csv") for d in dirs] for dom in ("clinical", "isic2018")}
        stab = npr.audit_repetitions([mean_dice(Path(p)) for p in ours[did]["clinical"]])
        npr.write_json(OUT / f"stability_{did}.json", stab)
        print(arm, stab, flush=True)
    semi = FROZEN / "unified_50_50_semisup_1_8"

    def theirs(folder: Path, dom: str):
        files = sorted(str(p) for p in folder.glob(f"seed_*/{dom}_test_predictions.csv"))
        if len(files) != 3:
            raise SystemExit(f"{folder}: {len(files)} files for {dom}, expected 3")
        return files

    full = FROZEN / "unified_50_50_protocol_a"
    spec = {
        "C1": ("U-FULL vs N-FULL", theirs(full, "clinical"), ours[702]["clinical"], "clinical"),
        "C2": ("U-1/8-UM vs N-1/8", theirs(semi / "unimatch_50_50", "clinical"), ours[701]["clinical"], "clinical"),
        "S1": ("U-1/8-C vs N-1/8", theirs(semi / "sup_1_8_control", "clinical"), ours[701]["clinical"], "clinical"),
        "S2": ("U-1/8-TS vs N-1/8", theirs(semi / "tisage_dermlip_50_50", "clinical"), ours[701]["clinical"], "clinical"),
        "S3": ("U-FULL vs N-FULL (ISIC)", theirs(full, "dermoscopy"), ours[702]["isic2018"], "isic2018"),
        "S4": ("U-1/8-UM vs N-1/8 (ISIC)", theirs(semi / "unimatch_50_50", "dermoscopy"), ours[701]["isic2018"], "isic2018"),
        "S5": ("Teacher 026 vs N-FULL", [str(FROZEN / "eval_baselines" / "teacher026_v10_4_1_pad_test313.csv")],
               ours[702]["clinical"], "clinical"),
        "S6": ("N-FULL vs N-1/8 (ISIC, dilution)", ours[702]["isic2018"], ours[701]["isic2018"], "isic2018"),
    }
    npr.write_json(OUT / "contrast_spec.json", {"contrasts": {
        k: {"label": lb, "domain": dom, "a": a, "b": b, **({"cluster_col": "patient_id"} if dom == "clinical" else {})}
        for k, (lb, a, b, dom) in spec.items()}})
    sh(CLI + ["contrast", "--spec", OUT / "contrast_spec.json", "--out", OUT / "contrasts_dice.json"])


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
    sub.add_parser("contrasts").set_defaults(fn=cmd_contrasts)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
