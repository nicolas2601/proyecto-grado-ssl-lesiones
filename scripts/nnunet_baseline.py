"""CLI for the nnU-Net baseline protocol (docs/66). Training itself is nnUNetv2_* commands.

Subcommands:
  prepare        build the nnU-Net training set of one regime plus the shared test images
  evaluate       turn nnU-Net probability files into a per-image CSV (comparator schema)
  contrast       paired bootstrap contrasts, Holm on the primaries, verdicts
  choose-epochs  apply the preregistered epoch rule from the pilot log
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dermssl.segmentation_baselines import nnunet_protocol as npr  # noqa: E402

PRIMARY = ("C1", "C2")


def cmd_prepare(a: argparse.Namespace) -> None:
    splits_csv = Path(a.drive_root) / "splits" / "pad_ufes_valid_splits.csv"
    npr.require_hash(splits_csv, a.pad_splits_sha256)
    regimes = json.loads((Path(a.drive_root) / "splits" / "regimes.json").read_text(encoding="utf-8"))
    ph2_manifest = json.loads((Path(a.drive_root) / "ph2_156_39_manifest.json").read_text(encoding="utf-8"))
    rows = npr.read_csv_rows(splits_csv)
    img_index = npr.index_files(Path(a.pad_images), {".png", ".jpg", ".jpeg"})
    mask_index = npr.index_files(Path(a.pad_masks), {".png", ".jpg", ".jpeg", ".bmp", ".tif"})

    regime = npr.REGIMES[a.arm]
    labeled = set(regimes[regime]["labeled_ids"])
    clin_train = npr.pad_cases(rows, img_index, mask_index, "train", keep_ids=labeled)
    clin_val = npr.pad_cases(rows, img_index, mask_index, "val")
    clin_test = npr.pad_cases(rows, img_index, mask_index, "test")
    derm_train = npr.ph2_cases(ph2_manifest, Path(a.ph2_root), "train")
    derm_val = npr.ph2_cases(ph2_manifest, Path(a.ph2_root), "val")
    isic_test = npr.isic_cases(Path(a.isic_input), Path(a.isic_gt))
    if len(derm_train) != a.expect_ph2_train or len(isic_test) != a.expect_isic:
        raise RuntimeError(f"expected {a.expect_ph2_train} PH2 train and {a.expect_isic} ISIC, "
                           f"got {len(derm_train)} / {len(isic_test)}")
    if a.expect_ph2_val and len(derm_val) != a.expect_ph2_val:
        raise RuntimeError(f"expected {a.expect_ph2_val} PH2 val, got {len(derm_val)}")
    if a.expect_clinical_test and len(clin_test) != a.expect_clinical_test:
        raise RuntimeError(f"expected {a.expect_clinical_test} clinical test images, got {len(clin_test)}")
    if not clin_val:
        raise RuntimeError("the frozen splits have no clinical 'val' rows")

    train, val = clin_train + derm_train, clin_val + derm_val
    audit = npr.assert_disjoint(train, val + clin_test + isic_test)
    audit_val = npr.assert_disjoint(val, clin_test + isic_test)
    out = Path(a.out)
    ds_dir = out / "nnUNet_raw" / f"Dataset{a.dataset_id:03d}_{a.dataset_name}"
    case_rows = npr.write_training_set(train, ds_dir, a.long_side, val_cases=val)

    eval_root = out / "test_images"
    meta = {r["img_id"]: r for r in rows}
    for name, cases in (("val", val), ("clinical", clin_test), ("isic2018", isic_test)):
        cmap = eval_root / name / "case_map.json"
        if cmap.is_file() and not a.force_test:
            old = json.loads(cmap.read_text(encoding="utf-8"))
            if old and "mask_path" in old[0] and len(old) == len(cases):
                continue
        img_dir = eval_root / name / "images"
        mrows = []
        for c in cases:
            target = img_dir / f"{npr.case_key(c)}_0000.png"
            if target.is_file() and not a.force_test:
                mrows.append(npr.case_row(c, target))
            else:
                mrows.append(npr.convert_case(c, img_dir, None, a.long_side))
            for col in npr.CLINICAL_META_COLUMNS:
                if c.domain == "clinical" and col in meta.get(c.img_id, {}):
                    mrows[-1][col] = meta[c.img_id][col]
        npr.write_json(cmap, mrows)

    npr.write_json(out / f"prepare_receipt_{a.dataset_id:03d}.json", {
        "arm": a.arm, "regime": regime, "dataset_dir": str(ds_dir), "long_side": a.long_side,
        "pad_splits_sha256": a.pad_splits_sha256,
        "n_train_clinical": len(clin_train), "n_train_dermoscopy": len(derm_train),
        "n_val_clinical": len(clin_val), "n_val_dermoscopy": len(derm_val),
        "n_test_clinical": len(clin_test), "n_test_isic2018": len(isic_test),
        "leakage_audit_train_vs_eval": audit, "leakage_audit_val_vs_test": audit_val,
        "train_case_keys": [r["case_key"] for r in case_rows if r["role"] == "train"],
        "val_case_keys": [r["case_key"] for r in case_rows if r["role"] == "val"],
    })
    print(json.dumps({"arm": a.arm, "train": len(train), "val": len(val),
                      "test": len(clin_test) + len(isic_test), "overlap": 0, "dataset_dir": str(ds_dir)}))


def _case_from_row(r: dict) -> "npr.Case":
    return npr.Case(r["img_id"], r["domain"], Path(r["image_path"]), Path(r["mask_path"]), r["group_id"])


def cmd_evaluate(a: argparse.Namespace) -> None:
    cmap = json.loads(Path(a.case_map).read_text(encoding="utf-8"))
    out_rows = []
    for r in cmap:
        prob = npr.lesion_probability(Path(a.pred_dir) / f"{r['case_key']}.npz")
        if prob.shape != (r["nnunet_h"], r["nnunet_w"]):
            raise RuntimeError(f"{r['case_key']}: probability {prob.shape} != input "
                               f"{(r['nnunet_h'], r['nnunet_w'])}; axis order changed?")
        save = Path(a.save_masks) / f"{r['case_key']}.png" if a.save_masks else None
        meta = {k: r[k] for k in npr.CLINICAL_META_COLUMNS if k in r}
        if r["domain"] == "clinical":
            meta.setdefault("patient_id", r["group_id"])
        out_rows.append(npr.evaluate_case(prob, _case_from_row(r), meta, save))
    npr.write_predictions_csv(out_rows, Path(a.out_csv))
    dice = [float(x["dice"]) for x in out_rows]
    print(json.dumps({"n": len(dice), "dice_mean": sum(dice) / len(dice), "out": a.out_csv}))


def cmd_curves(a: argparse.Namespace) -> None:
    logs = sorted(Path(a.fold_dir).glob("training_log_*.txt"))
    if not logs:
        raise FileNotFoundError(f"no training_log_*.txt in {a.fold_dir}")
    rows = npr.parse_training_log("\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs))
    summary = npr.convergence_summary(rows)
    npr.write_json(Path(a.out_json), {"summary": summary, "epochs": rows})
    npr.plot_learning_curves(rows, Path(a.out_png), a.title)
    print(json.dumps(summary, indent=2))


def cmd_sanity(a: argparse.Namespace) -> None:
    """Trivial predictors as a floor: centred ellipse (mean training area) and Otsu."""
    import numpy as np
    from PIL import Image

    train_area = json.loads(Path(a.train_area_json).read_text(encoding="utf-8"))["mean_area_fraction"]
    cmap = json.loads(Path(a.case_map).read_text(encoding="utf-8"))
    out = {"ellipse": [], "otsu": []}
    for r in cmap:
        gt = npr.load_binary_mask(Path(r["mask_path"]))
        h, w = gt.shape
        out["ellipse"].append({"img_id": r["img_id"], **npr.seg_metrics(npr.center_ellipse_mask(h, w, train_area), gt)})
        rgb = np.asarray(Image.open(r["image_path"]).convert("RGB"))
        out["otsu"].append({"img_id": r["img_id"], **npr.seg_metrics(npr.otsu_mask(rgb), gt)})
    res = {}
    for k, rows in out.items():
        npr.write_predictions_csv(rows, Path(a.out_dir) / f"{a.name}_{k}.csv")
        d = [float(x["dice"]) for x in rows]
        res[k] = {"n": len(d), "mean_dice": sum(d) / len(d)}
    npr.write_json(Path(a.out_dir) / f"{a.name}_sanity_summary.json", res)
    print(json.dumps(res))


def cmd_train_area(a: argparse.Namespace) -> None:
    """Mean lesion area fraction over the training labels (input of the ellipse prior)."""
    import numpy as np
    from PIL import Image

    cmap = json.loads((Path(a.dataset_dir) / "case_map.json").read_text(encoding="utf-8"))
    fr = [float((np.asarray(Image.open(Path(a.dataset_dir) / "labelsTr" / f"{r['case_key']}.png")) > 0).mean())
          for r in cmap if r.get("role") == "train"]
    npr.write_json(Path(a.out), {"n": len(fr), "mean_area_fraction": float(np.mean(fr))})


def cmd_report(a: argparse.Namespace) -> None:
    rows = npr.read_csv_rows(Path(a.csv))
    rep = npr.per_case_report(rows)
    npr.write_json(Path(a.out), rep)
    print(json.dumps({k: rep[k] for k in ("n", "mean_dice", "median_dice", "p10_dice", "fail_lt20_pct")}))


def cmd_invariance_prepare(a: argparse.Namespace) -> None:
    from PIL import Image

    cmap = json.loads(Path(a.case_map).read_text(encoding="utf-8"))
    src = Path(a.images_dir)
    for t in npr.INVARIANCE_TRANSFORMS:
        d = Path(a.out_dir) / t
        d.mkdir(parents=True, exist_ok=True)
        for r in cmap:
            f = src / f"{r['case_key']}_0000.png"
            npr.apply_transform(Image.open(f).convert("RGB"), t).save(d / f.name)
    print(json.dumps({"cases": len(cmap), "transforms": list(npr.INVARIANCE_TRANSFORMS)}))


def cmd_invariance_eval(a: argparse.Namespace) -> None:
    cmap = json.loads(Path(a.case_map).read_text(encoding="utf-8"))
    dice_by_id = {r["img_id"]: float(r["dice"]) for r in npr.read_csv_rows(Path(a.eval_csv))}
    rows = []
    for r in cmap:
        base = npr.lesion_probability(Path(a.base_pred_dir) / f"{r['case_key']}.npz")
        others = {t: npr.invert_transform(npr.lesion_probability(Path(a.pred_root) / t / f"{r['case_key']}.npz"), t)
                  for t in npr.INVARIANCE_TRANSFORMS}
        rows.append({"img_id": r["img_id"], "dice": dice_by_id[r["img_id"]], **npr.invariance_metrics(base, others)})
    cols = list(rows[0])
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    import csv
    with Path(a.out_csv).open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    import numpy as np
    d = [x["dice"] for x in rows]
    summ = {"n": len(rows), "mean_consistency_dice": float(np.mean([x["consistency_dice"] for x in rows])),
            "median_area_cv": float(np.nanmedian([x["area_cv"] for x in rows])),
            "gate_instability": npr.risk_coverage(d, [1 - x["consistency_dice"] for x in rows]),
            "gate_area_cv": npr.risk_coverage(d, [x["area_cv"] if x["area_cv"] == x["area_cv"] else 9.0 for x in rows])}
    npr.write_json(Path(a.out_json), summ)
    print(json.dumps({k: summ[k] for k in ("n", "mean_consistency_dice", "median_area_cv")}))


def _recomputed_convergence(rep: Path, receipt: dict) -> dict:
    """Recompute convergence from the stored per-epoch curve with the current rule (never trust a
    summary written by an older version of the rule)."""
    curves = rep / "learning_curves.json"
    if curves.is_file():
        return npr.convergence_summary(json.loads(curves.read_text(encoding="utf-8"))["epochs"])
    return receipt["convergence"]


def cmd_audit(a: argparse.Namespace) -> None:
    """Critical audit of one repetition from its Drive artefacts (val/test CSVs, curves, floors)."""
    rep = Path(a.rep_dir)
    receipt = json.loads((rep / "receipt.json").read_text(encoding="utf-8"))
    chosen = receipt["chosen_checkpoint"]
    floors = {name: json.loads((Path(a.sanity_dir) / f"{a.dataset_id}_{name}_sanity_summary.json")
                               .read_text(encoding="utf-8"))["ellipse"]["mean_dice"]
              for name in ("val", "clinical", "isic2018")}
    floors["val_rows"] = npr.read_csv_rows(Path(a.sanity_dir) / f"{a.dataset_id}_val_ellipse.csv")
    res = npr.audit_repetition(
        npr.read_csv_rows(rep / f"val_{chosen}.csv"),
        {d: npr.read_csv_rows(rep / f"{d}_test_predictions.csv") for d in ("clinical", "isic2018")},
        floors, _recomputed_convergence(rep, receipt))
    res["chosen_checkpoint"] = chosen
    npr.write_json(Path(a.out), res)
    print(json.dumps({"verdict": res["verdict"],
                      **{k: v["status"] for k, v in res["checks"].items()}}, indent=2))


def cmd_contrast(a: argparse.Namespace) -> None:
    spec = json.loads(Path(a.spec).read_text(encoding="utf-8"))
    results = {}
    for name, c in spec["contrasts"].items():
        side_a = npr.per_image_mean([Path(p) for p in c["a"]], a.metric)
        side_b = npr.per_image_mean([Path(p) for p in c["b"]], a.metric)
        clusters = None
        if c.get("cluster_col"):
            col = c["cluster_col"]
            for src in list(c["a"]) + list(c["b"]):
                rows = npr.read_csv_rows(Path(src))
                if rows and col in rows[0]:
                    clusters = {r["img_id"]: r[col] for r in rows}
                    break
            if clusters is None:
                raise RuntimeError(f"{name}: no input file carries the cluster column {col!r}")
        res = npr.paired_cluster_bootstrap(side_a, side_b, clusters)
        res.update({"label": c.get("label", name), "domain": c.get("domain"),
                    "mean_a": sum(side_a.values()) / len(side_a),
                    "mean_b": sum(side_b.values()) / len(side_b),
                    "n_files_a": len(c["a"]), "n_files_b": len(c["b"]),
                    "primary": name in PRIMARY})
        results[name] = res
    prim = {k: v["p_two_sided"] for k, v in results.items() if v["primary"]}
    adj = npr.holm(prim) if prim else {}
    for k, v in results.items():
        v["p_holm"] = adj.get(k)
        v["verdict"] = npr.verdict(v["ci95_low"], v["ci95_high"], adj.get(k) if v["primary"] else None)
        v["status"] = "primary" if v["primary"] else "secondary_unadjusted"
    npr.write_json(Path(a.out), {"metric": a.metric, "protocol": "docs/66 v1", "contrasts": results})
    for k, v in results.items():
        print(f"{k:4s} {v['label']:40s} delta={v['delta']:+.4f} "
              f"[{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] {v['verdict']}")


def cmd_choose_epochs(a: argparse.Namespace) -> None:
    times = npr.epoch_times_from_log(Path(a.log).read_text(encoding="utf-8", errors="replace"))
    res = npr.choose_epochs(times, a.units_per_hour, a.units_available, runs=a.runs)
    res["pilot_epoch_seconds"] = times
    npr.write_json(Path(a.out), res)
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--arm", choices=sorted(npr.REGIMES), required=True)
    p.add_argument("--dataset-id", type=int, required=True)
    p.add_argument("--dataset-name", required=True)
    p.add_argument("--drive-root", required=True)
    p.add_argument("--pad-images", required=True)
    p.add_argument("--pad-masks", required=True)
    p.add_argument("--ph2-root", required=True)
    p.add_argument("--isic-input", required=True)
    p.add_argument("--isic-gt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--long-side", type=int, default=npr.LONG_SIDE)
    p.add_argument("--expect-clinical-test", type=int, default=313)
    p.add_argument("--expect-ph2-train", type=int, default=156)
    p.add_argument("--expect-ph2-val", type=int, default=39)
    p.add_argument("--expect-isic", type=int, default=2594)
    p.add_argument("--pad-splits-sha256", default=npr.EXPECTED_PAD_SPLITS_SHA256,
                   help="only for synthetic tests; real runs keep the frozen value")
    p.add_argument("--force-test", action="store_true")
    p.set_defaults(fn=cmd_prepare)

    e = sub.add_parser("evaluate")
    e.add_argument("--case-map", required=True)
    e.add_argument("--pred-dir", required=True)
    e.add_argument("--out-csv", required=True)
    e.add_argument("--save-masks")
    e.set_defaults(fn=cmd_evaluate)

    cu = sub.add_parser("curves")
    cu.add_argument("--fold-dir", required=True)
    cu.add_argument("--out-json", required=True)
    cu.add_argument("--out-png", required=True)
    cu.add_argument("--title", default="")
    cu.set_defaults(fn=cmd_curves)

    ta = sub.add_parser("train-area")
    ta.add_argument("--dataset-dir", required=True)
    ta.add_argument("--out", required=True)
    ta.set_defaults(fn=cmd_train_area)

    sa = sub.add_parser("sanity")
    sa.add_argument("--case-map", required=True)
    sa.add_argument("--train-area-json", required=True)
    sa.add_argument("--name", required=True)
    sa.add_argument("--out-dir", required=True)
    sa.set_defaults(fn=cmd_sanity)

    rp = sub.add_parser("report")
    rp.add_argument("--csv", required=True)
    rp.add_argument("--out", required=True)
    rp.set_defaults(fn=cmd_report)

    ip = sub.add_parser("invariance-prepare")
    ip.add_argument("--case-map", required=True)
    ip.add_argument("--images-dir", required=True)
    ip.add_argument("--out-dir", required=True)
    ip.set_defaults(fn=cmd_invariance_prepare)

    ie = sub.add_parser("invariance-eval")
    ie.add_argument("--case-map", required=True)
    ie.add_argument("--base-pred-dir", required=True)
    ie.add_argument("--pred-root", required=True)
    ie.add_argument("--eval-csv", required=True)
    ie.add_argument("--out-csv", required=True)
    ie.add_argument("--out-json", required=True)
    ie.set_defaults(fn=cmd_invariance_eval)

    au = sub.add_parser("audit")
    au.add_argument("--rep-dir", required=True)
    au.add_argument("--sanity-dir", required=True)
    au.add_argument("--dataset-id", required=True)
    au.add_argument("--out", required=True)
    au.set_defaults(fn=cmd_audit)

    c = sub.add_parser("contrast")
    c.add_argument("--spec", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--metric", default="dice")
    c.set_defaults(fn=cmd_contrast)

    b = sub.add_parser("choose-epochs")
    b.add_argument("--log", required=True)
    b.add_argument("--units-per-hour", type=float, required=True)
    b.add_argument("--units-available", type=float, required=True)
    b.add_argument("--runs", type=int, default=6)
    b.add_argument("--out", required=True)
    b.set_defaults(fn=cmd_choose_epochs)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
