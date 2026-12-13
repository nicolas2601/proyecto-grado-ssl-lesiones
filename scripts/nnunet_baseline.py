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
    clin_test = npr.pad_cases(rows, img_index, mask_index, "test")
    derm_train = npr.ph2_cases(ph2_manifest, Path(a.ph2_root), "train")
    isic_test = npr.isic_cases(Path(a.isic_input), Path(a.isic_gt))
    if len(derm_train) != a.expect_ph2_train or len(isic_test) != a.expect_isic:
        raise RuntimeError(f"expected {a.expect_ph2_train} PH2 train and {a.expect_isic} ISIC, "
                           f"got {len(derm_train)} / {len(isic_test)}")
    if a.expect_clinical_test and len(clin_test) != a.expect_clinical_test:
        raise RuntimeError(f"expected {a.expect_clinical_test} clinical test images, got {len(clin_test)}")

    train = clin_train + derm_train
    audit = npr.assert_disjoint(train, clin_test + isic_test)
    out = Path(a.out)
    ds_dir = out / "nnUNet_raw" / f"Dataset{a.dataset_id:03d}_{a.dataset_name}"
    case_rows = npr.write_training_set(train, ds_dir, a.long_side)

    test_root = out / "test_images"
    for name, cases in (("clinical", clin_test), ("isic2018", isic_test)):
        cmap = test_root / name / "case_map.json"
        if cmap.is_file() and not a.force_test:
            continue
        mrows = [npr.convert_case(c, test_root / name / "images", None, a.long_side) for c in cases]
        npr.write_json(cmap, mrows)

    npr.write_json(out / f"prepare_receipt_{a.dataset_id:03d}.json", {
        "arm": a.arm, "regime": regime, "dataset_dir": str(ds_dir), "long_side": a.long_side,
        "pad_splits_sha256": a.pad_splits_sha256,
        "n_train_clinical": len(clin_train), "n_train_dermoscopy": len(derm_train),
        "n_test_clinical": len(clin_test), "n_test_isic2018": len(isic_test),
        "leakage_audit": audit, "train_case_keys": [r["case_key"] for r in case_rows],
    })
    print(json.dumps({"arm": a.arm, **audit, "dataset_dir": str(ds_dir)}))


def cmd_evaluate(a: argparse.Namespace) -> None:
    cmap = json.loads(Path(a.case_map).read_text(encoding="utf-8"))
    meta = {}
    if a.splits_csv:
        meta = {r["img_id"]: r for r in npr.read_csv_rows(Path(a.splits_csv))}
    sources = {}
    if a.domain == "clinical":
        rows = npr.read_csv_rows(Path(a.splits_csv))
        img_index = npr.index_files(Path(a.pad_images), {".png", ".jpg", ".jpeg"})
        mask_index = npr.index_files(Path(a.pad_masks), {".png", ".jpg", ".jpeg", ".bmp", ".tif"})
        sources = {c.img_id: c for c in npr.pad_cases(rows, img_index, mask_index, "test")}
    else:
        sources = {c.img_id: c for c in npr.isic_cases(Path(a.isic_input), Path(a.isic_gt))}
    out_rows = []
    for r in cmap:
        prob = npr.lesion_probability(Path(a.pred_dir) / f"{r['case_key']}.npz")
        if prob.shape != (r["nnunet_h"], r["nnunet_w"]):
            raise RuntimeError(f"{r['case_key']}: probability {prob.shape} != input "
                               f"{(r['nnunet_h'], r['nnunet_w'])}; axis order changed?")
        out_rows.append(npr.evaluate_case(prob, sources[r["img_id"]], meta.get(r["img_id"])))
    if len(out_rows) != len(sources):
        raise RuntimeError(f"{len(out_rows)} predictions for {len(sources)} cases")
    npr.write_predictions_csv(out_rows, Path(a.out_csv))
    dice = [float(x["dice"]) for x in out_rows]
    print(json.dumps({"n": len(dice), "dice_mean": sum(dice) / len(dice), "out": a.out_csv}))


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
    p.add_argument("--expect-isic", type=int, default=2594)
    p.add_argument("--pad-splits-sha256", default=npr.EXPECTED_PAD_SPLITS_SHA256,
                   help="only for synthetic tests; real runs keep the frozen value")
    p.add_argument("--force-test", action="store_true")
    p.set_defaults(fn=cmd_prepare)

    e = sub.add_parser("evaluate")
    e.add_argument("--domain", choices=["clinical", "isic2018"], required=True)
    e.add_argument("--case-map", required=True)
    e.add_argument("--pred-dir", required=True)
    e.add_argument("--out-csv", required=True)
    e.add_argument("--splits-csv")
    e.add_argument("--pad-images")
    e.add_argument("--pad-masks")
    e.add_argument("--isic-input")
    e.add_argument("--isic-gt")
    e.set_defaults(fn=cmd_evaluate)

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
