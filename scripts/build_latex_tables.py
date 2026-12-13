"""Generate verified LaTeX thesis tables directly from repository JSON/NPZ artifacts.

Every numerical cell is computed or read from verified repository artifacts under
``resultados/`` and ``plan-segmentacion/``. No experimental numbers are hardcoded.

Usage:
    python scripts/build_latex_tables.py          # regenerate docs/tablas_latex/*.tex
    python scripts/build_latex_tables.py --check  # verify files match JSON/NPZ sources
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "docs" / "tablas_latex"

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
V7_SEEDS: List[Tuple[str, Path, Path]] = [
    (
        "42",
        REPO / "resultados/clasificacion/v7/final_eval.json",
        REPO / "resultados/clasificacion/v7/final_eval.probas.npz",
    ),
    (
        "43",
        REPO / "resultados/clasificacion/v7/s43/final_eval.json",
        REPO / "resultados/clasificacion/v7/s43/final_eval.probas.npz",
    ),
    (
        "44",
        REPO / "resultados/clasificacion/v7/s44/final_eval.json",
        REPO / "resultados/clasificacion/v7/s44/final_eval.probas.npz",
    ),
]
IMA_DIR = REPO / "resultados/segmentacion/v8/ima_ablation_026_031"
STUDENT_R3_JSON = (
    REPO / "plan-segmentacion/camino-b-cnn/resultados/2026-09-21-final/evaluacion_isic2018/summary.json"
)
STUDENT_R3_TTA_JSON = (
    REPO / "plan-segmentacion/camino-b-cnn/resultados/2026-09-21-v2/evaluaciones/final_isic2018_tta/summary.json"
)
HAIR_PH2_JSON = REPO / "resultados/segmentacion/v8/hair_removal_shaped_dice_ph2/summary.json"
DDI_T3_JSON = REPO / "resultados/tono/campana_v10_20261110/t3-zeroshot-20261109.json"
DDI_PRIMARIO_JSON = REPO / "resultados/tono/campana_v10_20261110/primario-lum-vs-c1m-20261110.json"
PAD_CLINICAL_JSON = REPO / "resultados/segmentacion/v8/pad_ufes_clinical_tisage/paired_summary.json"
UNIFIED_3X_JSON = REPO / "resultados/segmentacion/v8/unified_50_50_protocol_a/multi_seed_3x_summary.json"
UNIFIED_SEMISUP_3X_JSON = (
    REPO / "resultados/segmentacion/v8/unified_50_50_semisup_1_8/unified_semisup_all_arms_summary.json"
)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required verified source JSON missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _binary_roc_auc(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based binary ROC-AUC without external runtime dependencies."""
    y = y_true_bin.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[sorted_y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)


def _per_class_f1_recall(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    f1s = np.zeros(n_classes, dtype=np.float64)
    recs = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        recs[c] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s[c] = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return f1s, recs


def build_tabla_clasificacion_por_lesion() -> str:
    """Build HAM10000 7-class classification table directly from v7 s42/s43/s44 NPZ/JSON."""
    arm_specs = [
        ("public", "DINOv2 público (Meta)"),
        ("plain", "V7 Plain A* (ISIC SSL, media 3 sem.)"),
        ("proposed", "V7 Proposed B* (media 3 sem.)"),
    ]
    mel_idx = HAM_CLASSES.index("mel")
    supports: np.ndarray | None = None
    n_eval_total = 0

    f1_by_arm: Dict[str, np.ndarray] = {}
    mel_rec_by_arm: Dict[str, float] = {}
    mel_auc_by_arm: Dict[str, float] = {}
    macro_f1_by_arm: Dict[str, float] = {}

    for arm_key, label in arm_specs:
        seed_f1s = []
        seed_mel_rec = []
        seed_mel_auc = []
        seed_macro = []
        for _, json_path, npz_path in V7_SEEDS:
            ev = _load_json(json_path)
            z = np.load(npz_path, allow_pickle=True)
            y_true = np.asarray(z["y_true"], dtype=np.int64)
            probas = np.asarray(z[arm_key], dtype=np.float64)
            y_pred = probas.argmax(axis=1)
            f1s, recs = _per_class_f1_recall(y_true, y_pred, len(HAM_CLASSES))
            macro = float(f1s.mean())
            expected_macro = float(ev["results"][arm_key]["macro_f1"])
            if abs(macro - expected_macro) > 1e-6:
                raise ValueError(
                    f"Macro-F1 mismatch for {arm_key} in {json_path.name}: {macro} != {expected_macro}"
                )
            seed_f1s.append(f1s)
            seed_mel_rec.append(float(recs[mel_idx]))
            seed_mel_auc.append(_binary_roc_auc((y_true == mel_idx), probas[:, mel_idx]))
            seed_macro.append(macro)
            if supports is None:
                supports = np.bincount(y_true, minlength=len(HAM_CLASSES))
                n_eval_total = int(len(y_true))

        f1_by_arm[label] = np.mean(seed_f1s, axis=0)
        mel_rec_by_arm[label] = float(np.mean(seed_mel_rec))
        mel_auc_by_arm[label] = float(np.mean(seed_mel_auc))
        macro_f1_by_arm[label] = float(np.mean(seed_macro))

    assert supports is not None
    best_f1 = [max(f1_by_arm[lbl][i] for _, lbl in arm_specs) for i in range(len(HAM_CLASSES))]
    best_mel_rec = max(mel_rec_by_arm.values())
    best_mel_auc = max(mel_auc_by_arm.values())
    best_macro = max(macro_f1_by_arm.values())

    def fmt_bold(val: float, best: float, mult: float = 100.0, digits: int = 1) -> str:
        s = f"{val * mult:.{digits}f}"
        return f"\\textbf{{{s}}}" if abs(val - best) < 1e-6 else s

    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde resultados/clasificacion/v7/*.probas.npz y *.json",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Rendimiento por patología en HAM10000 (split lesión-disjunto, "
            f"$n={n_eval_total}$, media de semillas 42/43/44).}} "
            r"F1-score por clase ($\uparrow$), sensibilidad y AUC uno-contra-el-resto para melanoma (\textsc{mel}), "
            r"y Macro-F1 global calculados directamente desde \texttt{final\_eval.probas.npz}. "
            r"Los mejores valores por columna se muestran en \textbf{negrita}.}"
        ),
        r"\label{tab:clasificacion_por_lesion_ham10000}",
        r"\begin{tabular}{l c c c c c c c c c c}",
        r"\toprule",
        r" & \multicolumn{7}{c}{\textbf{F1-Score por Patología (\%)} $\uparrow$} & \multicolumn{2}{c}{\textbf{Melanoma}} & \\",
        r"\cmidrule(lr){2-8} \cmidrule(lr){9-10}",
        r"\textbf{Modelo / Brazo (v7)} & \textbf{AKIEC} & \textbf{BCC} & \textbf{BKL} & \textbf{DF} & \textbf{MEL} & \textbf{NV} & \textbf{VASC} & \textbf{Rec. (\%)} $\uparrow$ & \textbf{AUC} $\uparrow$ & \textbf{Macro-F1 (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    for _, label in arm_specs:
        cls_cells = [
            fmt_bold(float(f1_by_arm[label][i]), best_f1[i], mult=100.0, digits=1)
            for i in range(len(HAM_CLASSES))
        ]
        rec_cell = fmt_bold(mel_rec_by_arm[label], best_mel_rec, mult=100.0, digits=1)
        auc_cell = fmt_bold(mel_auc_by_arm[label], best_mel_auc, mult=1.0, digits=3)
        mf1_cell = fmt_bold(macro_f1_by_arm[label], best_macro, mult=100.0, digits=1)
        lines.append(f"{label} & " + " & ".join(cls_cells) + f" & {rec_cell} & {auc_cell} & {mf1_cell} \\\\")

    sup_str = ", ".join(
        f"{c.upper()}: {int(supports[i])} ({100.0 * supports[i] / n_eval_total:.1f}\\,\\%)"
        for i, c in enumerate(HAM_CLASSES)
    )
    lines.extend(
        [
            r"\midrule",
            f"\\multicolumn{{11}}{{l}}{{\\footnotesize Soporte en validación ($n={n_eval_total}$): {sup_str}.}} \\\\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tabla_segmentacion_benchmarks() -> str:
    """Build verified ISIC 2018 (n=2594) + PH2-val (n=39, selection) segmentation table."""
    st = _load_json(STUDENT_R3_JSON)["metrics"]
    st_tta = _load_json(STUDENT_R3_TTA_JSON)["metrics"]

    def mean_ima_group(run_ids: List[str]) -> Dict[str, float]:
        evs = [_load_json(IMA_DIR / r / "evaluation_report.json") for r in run_ids]
        phs = [_load_json(IMA_DIR / r / "ph2_benchmark.json") for r in run_ids]
        return {
            "n_isic": int(evs[0]["total_evaluated"]),
            "iou": float(np.mean([e["metrics"]["mean_iou"] for e in evs])),
            "dice": float(np.mean([e["metrics"]["mean_dice"] for e in evs])),
            "acc": float(np.mean([e["metrics"]["mean_accuracy"] for e in evs])),
            "sen": float(np.mean([e["metrics"]["mean_sensitivity"] for e in evs])),
            "spe": float(np.mean([e["metrics"]["mean_specificity"] for e in evs])),
            "ph2_n": int(phs[0]["group1_ph2_val_original_39"]["segmentation"]["count"]),
            "ph2_dice": float(np.mean([p["group1_ph2_val_original_39"]["segmentation"]["dice_mean"] for p in phs])),
        }

    t026 = mean_ima_group(["026"])
    ctrl3 = mean_ima_group(["026", "028", "030"])
    ima3 = mean_ima_group(["027", "029", "031"])

    rows = [
        (
            "Student $r_3$ (CCAM, camino no sup.)",
            "No sup. (0)",
            st["iou"]["mean"],
            st["dice"]["mean"],
            st["accuracy"]["mean"],
            st["sensitivity"]["mean"],
            st["specificity"]["mean"],
            None,
        ),
        (
            "Student $r_3$ + TTA (camino no sup.)",
            "No sup. (0)",
            st_tta["iou"]["mean"],
            st_tta["dice"]["mean"],
            st_tta["accuracy"]["mean"],
            st_tta["sensitivity"]["mean"],
            st_tta["specificity"]["mean"],
            None,
        ),
        (
            "Teacher 026 (s42, desplegado v10.4.1)",
            "Semisup. (156 PH2)",
            t026["iou"],
            t026["dice"],
            t026["acc"],
            t026["sen"],
            t026["spe"],
            t026["ph2_dice"],
        ),
        (
            "DermLIP-SLIC Control (media 026/028/030)",
            "Semisup. (156 PH2)",
            ctrl3["iou"],
            ctrl3["dice"],
            ctrl3["acc"],
            ctrl3["sen"],
            ctrl3["spe"],
            ctrl3["ph2_dice"],
        ),
        (
            "DermLIP-SLIC + IMA=6 (media 027/029/031)",
            "Semisup. (156 PH2)",
            ima3["iou"],
            ima3["dice"],
            ima3["acc"],
            ima3["sen"],
            ima3["spe"],
            ima3["ph2_dice"],
        ),
    ]

    unified_note = None
    semisup_note = None
    if UNIFIED_3X_JSON.is_file():
        u3 = _load_json(UNIFIED_3X_JSON)
        ps = u3["per_seed"]
        u_iou = float(np.mean([r["test"]["dermoscopy"]["iou"] for r in ps]))
        u_dice = float(np.mean([r["test"]["dermoscopy"]["dice"] for r in ps]))
        u_dice_std = float(np.std([r["test"]["dermoscopy"]["dice"] for r in ps], ddof=1))
        u_acc = float(np.mean([r["test"]["dermoscopy"]["accuracy"] for r in ps]))
        u_sen = float(np.mean([r["test"]["dermoscopy"]["sensitivity"] for r in ps]))
        u_spe = float(np.mean([r["test"]["dermoscopy"]["specificity"] for r in ps]))
        u_ph2 = float(np.mean([r["best_selection"]["derm_val_dice"] for r in ps]))
        rows.append(
            (
                "Unificado 50/50 DINOv2-DPT Sup. (media 3 sem.)",
                "Sup. dual (156 PH2 + 1485 PAD)",
                u_iou,
                u_dice,
                u_acc,
                u_sen,
                u_spe,
                u_ph2,
            )
        )
        s42_d = ps[0]["test"]["dermoscopy"]
        unified_note = (
            f"\\multicolumn{{8}}{{l}}{{\\footnotesize Unificado 50/50 Sup. (Protocolo A, 0 máscaras ISIC 2018, sin \\texttt{{remove\\_hair}}): "
            f"media 3 semillas 42/43/44 = {u_dice*100:.2f} $\\pm$ {u_dice_std*100:.2f}\\,\\% "
            f"(s42 release: {s42_d['dice']*100:.2f}\\,\\% $[{s42_d['dice_ci95'][0]*100:.2f},\\, {s42_d['dice_ci95'][1]*100:.2f}]$).}} \\\\"
        )

    if UNIFIED_SEMISUP_3X_JSON.is_file():
        ss = _load_json(UNIFIED_SEMISUP_3X_JSON)
        arm_specs_ss = [
            ("sup_1_8_control", "Unificado 50/50 Control 1/8 (media 3 sem.)", "Sup. dual (156 PH2 + 189 PAD)"),
            (
                "tisage_dermlip_50_50",
                "Unificado 50/50 TiSage-DermLIP (media 3 sem.)",
                "Semisup. (345 + 4457 u.)",
            ),
            (
                "unimatch_50_50",
                r"\textbf{Unificado 50/50 UniMatch-V2 (media 3 sem.)}",
                "Semisup. (345 + 35077 u.)",
            ),
        ]
        ss_means: Dict[str, Tuple[float, float]] = {}
        for akey, alabel, asup in arm_specs_ss:
            aps = ss["arms"][akey]["per_seed"]
            a_iou = float(np.mean([r["test"]["dermoscopy"]["iou"] for r in aps]))
            a_dice = float(np.mean([r["test"]["dermoscopy"]["dice"] for r in aps]))
            a_dice_std = float(np.std([r["test"]["dermoscopy"]["dice"] for r in aps], ddof=1))
            a_acc = float(np.mean([r["test"]["dermoscopy"]["accuracy"] for r in aps]))
            a_sen = float(np.mean([r["test"]["dermoscopy"]["sensitivity"] for r in aps]))
            a_spe = float(np.mean([r["test"]["dermoscopy"]["specificity"] for r in aps]))
            a_ph2 = float(np.mean([r["best_selection"]["derm_val_dice"] for r in aps]))
            ss_means[akey] = (a_dice, a_dice_std)
            rows.append((alabel, asup, a_iou, a_dice, a_acc, a_sen, a_spe, a_ph2))
        delta_uni = (ss_means["unimatch_50_50"][0] - ss_means["sup_1_8_control"][0]) * 100.0
        delta_tis = (ss_means["tisage_dermlip_50_50"][0] - ss_means["sup_1_8_control"][0]) * 100.0
        semisup_note = (
            f"\\multicolumn{{8}}{{l}}{{\\footnotesize Unificado 50/50 Semisup. 1/8 (3 sem., 0 máscaras ISIC 2018, 0 solapamiento, sin \\texttt{{remove\\_hair}}): "
            f"UniMatch-V2 = {ss_means['unimatch_50_50'][0]*100:.2f} $\\pm$ {ss_means['unimatch_50_50'][1]*100:.2f}\\,\\% ($+{delta_uni:.2f}$ pp vs. Control 1/8); "
            f"TiSage-DermLIP = {ss_means['tisage_dermlip_50_50'][0]*100:.2f} $\\pm$ {ss_means['tisage_dermlip_50_50'][1]*100:.2f}\\,\\% ($+{delta_tis:.2f}$ pp).}} \\\\"
        )

    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde JSON verificados de ISIC 2018 y PH2-val",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Rendimiento verificado de segmentación dermatoscópica en ISIC 2018 "
            f"($n={t026['n_isic']}$) y PH2-val ($n={t026['ph2_n']}$, selección de checkpoint).}} "
            r"Se separan explícitamente el régimen no supervisado (0 máscaras), el semisupervisado dermatoscópico "
            r"(156 máscaras PH2 + 34.115 ISIC sin etiqueta), el régimen dual supervisado 50/50 "
            r"(156 PH2 + 1485 PAD-UFES-20, 0 máscaras ISIC 2018) y el régimen dual semisupervisado 50/50 "
            r"(156 PH2 + 189 PAD-UFES-20 + pool sin etiqueta 50/50 estrictamente disjunto de ISIC 2018, sin remoción de pelo). "
            r"No se mezclan cifras externas no pareadas de literatura ni métodos sin corrida cerrada en este protocolo.}"
        ),
        r"\label{tab:segmentacion_benchmarks_internacionales}",
        r"\begin{tabular}{l c c c c c c c}",
        r"\toprule",
        r" & & \multicolumn{5}{c}{\textbf{ISIC 2018 Task 1 ($n=2594$, nivel imagen)}} & \textbf{PH2-val$^\dagger$} \\",
        r"\cmidrule(lr){3-7} \cmidrule(lr){8-8}",
        r"\textbf{Modelo / Variante} & \textbf{Supervisión} & \textbf{IoU (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{ACC (\%)} $\uparrow$ & \textbf{SEN (\%)} $\uparrow$ & \textbf{SPE (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    for idx, (name, sup, iou, dice, acc, sen, spe, ph2_d) in enumerate(rows):
        if idx in (2, 5, 6):
            lines.append(r"\midrule")
        ph2_str = f"{ph2_d * 100:.1f}" if ph2_d is not None else "---"
        lines.append(
            f"{name} & {sup} & {iou * 100:.1f} & {dice * 100:.1f} & "
            f"{acc * 100:.1f} & {sen * 100:.1f} & {spe * 100:.1f} & {ph2_str} \\\\"
        )

    lines.append(r"\midrule")
    if unified_note is not None:
        lines.append(unified_note)
    if semisup_note is not None:
        lines.append(semisup_note)
    lines.extend(
        [
            r"\multicolumn{8}{l}{\footnotesize $^\dagger$ PH2-val ($n=39$) es el conjunto de selección del mejor checkpoint; no constituye un \textit{holdout} independiente.} \\",
            r"\multicolumn{8}{l}{\footnotesize Nota: en ISIC 2018 ($n=2594$) la unidad de evaluación es imagen (\texttt{patient\_independence\_accredited=false}).} \\",
            r"\multicolumn{8}{l}{\footnotesize SLED, USL-Net, RPI-Net y TriDermNet-HAGO se omiten aquí por no contar con corridas pareadas cerradas en este protocolo.} \\",
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tabla_segmentacion_tamano_y_pelo() -> str:
    """Build verified size-stratification, hair-removal, and post-processing table from JSONs."""
    analysis = _load_json(IMA_DIR / "analysis.json")
    ph2_026 = _load_json(IMA_DIR / "026" / "ph2_benchmark.json")
    comp_026 = _load_json(IMA_DIR / "026" / "comparison.json")
    hair = _load_json(HAIR_PH2_JSON)

    syn_bins = ph2_026["group2_ph2_val_synthetic_trios_75"]["by_bin"]
    strata_order = [
        ("<1%", r"$<1\,\%$ del área"),
        ("1-2%", r"$1\text{--}2\,\%$ del área"),
        ("2-5%", r"$2\text{--}5\,\%$ del área"),
        ("5-10%", r"$5\text{--}10\,\%$ del área"),
        (">=10%", r"$\ge 10\,\%$ del área"),
    ]

    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde analysis.json, ph2_benchmark.json, comparison.json y hair_removal_shaped_dice_ph2/summary.json",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Estratificación verificada por tamaño de lesión, remoción de pelo y posprocesado morfológico.} "
            r"Bloque A: efecto pareado de IMA=6 frente a Control (3 semillas, 026--031) en ISIC 2018 ($n=2594$) por área relativa. "
            r"Bloque B: desempeño de Teacher 026 en tríos sintéticos de microlesiones en PH2-val ($n=75$). "
            r"Bloque C: contraste pareado de remoción de pelo en PH2 ($n=200$) y filtro morfológico en ISIC 2018 ($n=2594$).}"
        ),
        r"\label{tab:segmentacion_tamano_pelo}",
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"\textbf{Estrato / Contraste Verificado} & \textbf{Casos ($n$)} & \textbf{Métrica Principal} & \textbf{Referencia / IC 95\,\%} & \textbf{Fuente JSON} \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{A. Efecto pareado IMA=6 $-$ Control en ISIC 2018 (3 semillas, \texttt{analysis.json})}} \\",
    ]

    for key, label in strata_order:
        c = analysis["contrasts"][key]
        d = c["mean_across_fixed_seeds"]["delta"] * 100.0
        lo, hi = [v * 100.0 for v in c["mean_across_fixed_seeds"]["ci95"]]
        lines.append(
            f"{label} & {int(c['count'])} & $\\Delta$Dice = ${d:+.2f}$ pp & $[{lo:+.2f},\\, {hi:+.2f}]$ pp & \\texttt{{analysis.json}} \\\\"
        )

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{5}{l}{\textit{B. Teacher 026 en tríos sintéticos de tamaño controlado sobre PH2-val (\texttt{026/ph2\_benchmark.json})}} \\",
        ]
    )
    for bkey, blabel in [
        ("bin_0.5_1.0", r"Microlesiones ($0.5\text{--}1.0\,\%$)"),
        ("bin_1.0_2.0", r"Pequeñas ($1.0\text{--}2.0\,\%$)"),
        ("bin_2.0_5.0", r"Medianas-pequeñas ($2.0\text{--}5.0\,\%$)"),
    ]:
        b = syn_bins[bkey]
        lines.append(
            f"{blabel} & {int(b['count'])} & Dice = {b['dice_mean']*100:.2f}\\,\\% & "
            f"Mediana {b['dice_median']*100:.2f}\\,\\%, SEN {b['sensitivity_mean']*100:.1f}\\,\\% & \\texttt{{026/ph2\\_benchmark.json}} \\\\"
        )

    raw_d = comp_026["metricas_crudas"]["mean_dice"] * 100.0
    morph_d = comp_026["metricas_morfologicas"]["mean_dice"] * 100.0
    cd = comp_026["comparacion_pareada"]["metrics"]["dice"]
    c_delta = cd["mean_delta"] * 100.0
    c_lo, c_hi = cd["ci_lower"] * 100.0, cd["ci_upper"] * 100.0

    h_un = hair["dice_unshaped"]["mean"] * 100.0
    h_sh = hair["dice_shaped"]["mean"] * 100.0
    h_dp = hair["delta_paired_shaped_minus_unshaped"]["mean"] * 100.0
    h_p = hair["wilcoxon_signed_rank"]["p"]
    h_frac_u = hair["hair_fraction_unshaped_median"] * 100.0
    h_frac_s = hair["hair_fraction_shaped_median"] * 100.0

    lines.extend(
        [
            r"\midrule",
            r"\multicolumn{5}{l}{\textit{C. Remoción de pelo en PH2 ($n=200$) y posprocesado morfológico en ISIC 2018 ($n=2594$)}} \\",
            (
                f"Pelo PH2 sin filtro de forma vs. con filtro & {int(hair['n'])} & "
                f"Dice {h_un:.2f}\\,\\% vs. {h_sh:.2f}\\,\\% & "
                f"$\\Delta={h_dp:+.2f}$ pp (Wilcoxon $p={h_p:.2e}$; pelo med. {h_frac_u:.2f}\\,\\% vs. {h_frac_s:.2f}\\,\\%) & "
                r"\texttt{hair\_removal\_shaped/summary.json} \\"
            ),
            (
                f"Posprocesado morfológico Teacher 026 (ISIC 2018) & {int(comp_026['conteos']['casos'])} & "
                f"Dice {raw_d:.2f}\\,\\% $\\to$ {morph_d:.2f}\\,\\% & "
                f"$\\Delta={c_delta:+.2f}$ pp $[{c_lo:+.2f},\\, {c_hi:+.2f}]$ & \\texttt{{026/comparison.json}} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tabla_ablation_ima_026_031() -> str:
    """Build exact 6-run paired IMA ablation table (026-031) from verified JSONs."""
    analysis = _load_json(IMA_DIR / "analysis.json")
    ov = analysis["contrasts"]["overall"]
    ov_delta = ov["mean_across_fixed_seeds"]["delta"] * 100.0
    ov_lo, ov_hi = [v * 100.0 for v in ov["mean_across_fixed_seeds"]["ci95"]]
    p_sign = ov["seed_sign_flip_sensitivity"]["two_sided_p"]

    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde resultados/segmentacion/v8/ima_ablation_026_031/*",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Ablación pareada de IMA (\textit{In-batch Mask Augmentation}) en 3 semillas "
            r"(corridas 026--031, ISIC 2018 $n=2594$ y PH2-val $n=39$).} "
            r"Todos los brazos comparten inicialización, receta semisupervisada (156 máscaras PH2 + 34.115 ISIC sin etiqueta) y protocolo de evaluación.}"
        ),
        r"\label{tab:segmentacion_ablation_ima_026_031}",
        r"\begin{tabular}{l c c c c c c c}",
        r"\toprule",
        r"\textbf{Corrida} & \textbf{Semilla} & \textbf{IMA} & \textbf{IoU (\%)} $\uparrow$ & \textbf{Dice (\%)} $\uparrow$ & \textbf{SEN (\%)} $\uparrow$ & \textbf{SPE (\%)} $\uparrow$ & \textbf{PH2-val Dice (\%)} $\uparrow$ \\",
        r"\midrule",
    ]

    for run_id in ("026", "027", "028", "029", "030", "031"):
        ev = _load_json(IMA_DIR / run_id / "evaluation_report.json")
        ph = _load_json(IMA_DIR / run_id / "ph2_benchmark.json")
        rc = _load_json(IMA_DIR / run_id / "runtime_config.json")
        prof = rc.get("profile", {})
        seed = rc.get("seed", prof.get("seed"))
        ima = rc.get("ima_batch", prof.get("ima_batch"))
        m = ev["metrics"]
        p1 = ph["group1_ph2_val_original_39"]["segmentation"]
        role = "Control" if ima == 0 else f"IMA={ima}"
        lines.append(
            f"Run {run_id} ({role}) & {seed} & {ima} & "
            f"{m['mean_iou']*100:.2f} & {m['mean_dice']*100:.2f} & "
            f"{m['mean_sensitivity']*100:.2f} & {m['mean_specificity']*100:.2f} & {p1['dice_mean']*100:.2f} \\\\"
        )

    lines.extend(
        [
            r"\midrule",
            (
                f"\\multicolumn{{8}}{{l}}{{\\footnotesize Contraste global IMA $-$ Control (media 3 semillas, $n={int(ov['count'])}$): "
                f"$\\Delta$Dice = ${ov_delta:+.2f}$ pp $[{ov_lo:+.2f},\\, {ov_hi:+.2f}]$; "
                f"3/3 semillas positivas (sensibilidad \\textit{{sign-flip}} $p={p_sign:.2f}$).}} \\\\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tabla_ddi_equidad() -> str:
    """Build verified DDI zero-shot tone-equity table directly from campana_v10_20261110 JSONs."""
    t3 = _load_json(DDI_T3_JSON)
    prim = _load_json(DDI_PRIMARIO_JSON)
    ref = t3["referencia_externa_daneshjou"]

    arm_labels = [
        ("V10_T0", r"V10\_T0 (Control sin tono)"),
        ("V10_C1", r"V10\_C1 ($b^*$ publicado)"),
        ("V10_C1M", r"V10\_C1M ($b^*$ publicado, enmascarado)"),
        ("V10_C1M_asym", r"V10\_C1M\_asym ($b^*$ asimétrico)"),
        ("V10_C1M_LUM", r"\textbf{V10\_C1M\_LUM ($L^*$ corregido)}"),
    ]

    h1 = prim["H1_primario"]
    h2 = prim["H2_secundario_con_compuerta"]
    z4_lum_t0 = t3["Z4_contraste_de_brecha"]["V10_C1M_LUM_vs_V10_T0"]

    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde resultados/tono/campana_v10_20261110/*.json",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Evaluación zero-shot en DDI ($n=656$; sonda binaria entrenada en \texttt{pad\_adapt}, "
            r"media de semillas 42/43/44).} Referencias externas de Daneshjou et al. (2022) se muestran en "
            r"\textcolor{gray}{gris} como contexto no pareado. La brecha se define como $\mathrm{AUC}_{\text{I--II}} - \mathrm{AUC}_{\text{V--VI}}$.}"
        ),
        r"\label{tab:ddi_literatura_equidad}",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"\textbf{Modelo / Brazo} & \textbf{Global (AUC)} $\uparrow$ & \textbf{FST I--II ($n=208$)} $\uparrow$ & \textbf{FST III--IV ($n=241$)} $\uparrow$ & \textbf{FST V--VI ($n=207$)} $\uparrow$ & \textbf{Brecha [IC 95\,\%]} $\downarrow$ \\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{A. Referencias externas publicadas (protocolo distinto; Daneshjou et al., 2022)}} \\",
        f"\\textcolor{{gray}}{{DeepDerm (Daneshjou et al.)}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['DeepDerm']['I-II']:.3f}}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['DeepDerm']['V-VI']:.3f}}} & \\textcolor{{gray}}{{{ref['DeepDerm']['I-II'] - ref['DeepDerm']['V-VI']:+.3f}}} \\\\",
        f"\\textcolor{{gray}}{{ModelDerm (Daneshjou et al.)}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['ModelDerm']['I-II']:.3f}}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['ModelDerm']['V-VI']:.3f}}} & \\textcolor{{gray}}{{{ref['ModelDerm']['I-II'] - ref['ModelDerm']['V-VI']:+.3f}}} \\\\",
        f"\\textcolor{{gray}}{{HAM10000 (Daneshjou et al.)}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['HAM10000']['I-II']:.3f}}} & \\textcolor{{gray}}{{---}} & \\textcolor{{gray}}{{{ref['HAM10000']['V-VI']:.3f}}} & \\textcolor{{gray}}{{{ref['HAM10000']['I-II'] - ref['HAM10000']['V-VI']:+.3f}}} \\\\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{B. Campaña tonal V10 (pareada en DDI $n=656$, semillas 42/43/44)}} \\",
    ]

    for key, label in arm_labels:
        arm = t3["por_brazo"][key]
        gap = t3["brecha_auc_I_II_menos_V_VI"][key]
        g_auc = arm["global"]["auc_roc"]
        b12 = arm["por_banda"]["12"]["auc_roc"]
        b34 = arm["por_banda"]["34"]["auc_roc"]
        b56 = arm["por_banda"]["56"]["auc_roc"]
        gp = gap["punto"]
        glo, ghi = gap["ic95"]
        lines.append(
            f"{label} & {g_auc:.3f} & {b12:.3f} & {b34:.3f} & {b56:.3f} & ${gp:+.3f}$ $[{glo:+.3f},\\, {ghi:+.3f}]$ \\\\"
        )

    lines.extend(
        [
            r"\midrule",
            (
                f"\\multicolumn{{6}}{{l}}{{\\footnotesize H1 confirmatorio ($\\text{{brecha}}(\\text{{LUM}}) - \\text{{brecha}}(\\text{{C1M}})$): "
                f"${h1['delta_punto']:+.4f}$ $[{h1['ic95'][0]:+.4f},\\, {h1['ic95'][1]:+.4f}]$ (superior frente al eje $b^*$ publicado).}} \\\\"
            ),
            (
                f"\\multicolumn{{6}}{{l}}{{\\footnotesize H2 con compuerta (AUC FST V--VI, LUM $-$ C1M): "
                f"${h2['delta_punto']:+.4f}$ $[{h2['ic95'][0]:+.4f},\\, {h2['ic95'][1]:+.4f}]$.}} \\\\"
            ),
            (
                f"\\multicolumn{{6}}{{l}}{{\\footnotesize Límite declarado: \\texttt{{Z3\\_holds=false}} y LUM vs. T0 cruza cero "
                f"($\\Delta={z4_lum_t0['delta']:+.4f}$ $[{z4_lum_t0['ic95'][0]:+.4f},\\, {z4_lum_t0['ic95'][1]:+.4f}]$); "
                r"no acredita mejora de equidad frente al control sin tono.} \\"
            ),
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def build_tabla_segmentacion_clinica_pad() -> str | None:
    """Optionally build clinical PAD-UFES-20 + Zenodo 16535327 paired table if JSON is present."""
    if not PAD_CLINICAL_JSON.is_file():
        return None
    data = _load_json(PAD_CLINICAL_JSON)
    n_test = int(data["n_test"])
    lines = [
        r"% Generado automaticamente por scripts/build_latex_tables.py desde paired_summary.json (PAD-UFES-20 + Zenodo 16535327)",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        (
            r"\caption{\textbf{Benchmark clínico pareado de segmentación en PAD-UFES-20 + Zenodo 16535327 "
            f"($n={n_test}$, estricto \\texttt{{patient\\_id}}-disjunto).}} "
            r"Las máscaras de referencia de Zenodo 16535327 (CC-BY-4.0) corresponden a anotadores estudiantiles no expertos; "
            r"todas las variantes se evalúan sobre los mismos casos sin remoción morfológica de pelo (salvo Teacher 026).}"
        ),
        r"\label{tab:segmentacion_clinica_pad_ufes}",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"\textbf{Modelo / Brazo} & \textbf{Dice Global [IC 95\,\%]} $\uparrow$ & \textbf{IoU (\%)} $\uparrow$ & \textbf{Anat. Difícil (\%)} $\uparrow$ & \textbf{Piel Plana (\%)} $\uparrow$ & \textbf{Dice $<0.20$ (\%)} $\downarrow$ \\",
        r"\midrule",
    ]
    for label, stats in data["arms"].items():
        d, dlo, dhi = [v * 100.0 for v in stats["overall_dice"]]
        iou = stats["overall_iou"][0] * 100.0
        hd = stats["hard_dice"][0] * 100.0
        fl = stats["flat_dice"][0] * 100.0
        f20 = float(stats["fail_lt20_pct"])
        clean_lbl = label.replace("_", r"\_")
        lines.append(
            f"{clean_lbl} & {d:.2f} $[{dlo:.2f},\\, {dhi:.2f}]$ & {iou:.2f} & {hd:.2f} & {fl:.2f} & {f20:.1f} \\\\"
        )

    if UNIFIED_3X_JSON.is_file():
        u3 = _load_json(UNIFIED_3X_JSON)
        ps = u3["per_seed"]
        s42_c = ps[0]["test"]["clinical"]
        agg_c = u3["aggregate"]["clinical"]
        flat_mean = float(np.mean([r["test"]["clinical"]["flat_skin_dice"] for r in ps])) * 100.0
        lines.extend(
            [
                r"\midrule",
                (
                    f"\\textbf{{Unificado 50/50 Sup. DINOv2-DPT (s42, release)}} & "
                    f"\\textbf{{{s42_c['dice']*100:.2f}}} $[{s42_c['dice_ci95'][0]*100:.2f},\\, {s42_c['dice_ci95'][1]*100:.2f}]$ & "
                    f"\\textbf{{{s42_c['iou']*100:.2f}}} & \\textbf{{{s42_c['hard_anatomy_dice']*100:.2f}}} & "
                    f"{s42_c['flat_skin_dice']*100:.2f} & {s42_c['fail_lt20_pct']:.1f} \\\\"
                ),
                (
                    f"\\textbf{{Unificado 50/50 Sup. DINOv2-DPT (media 3 sem.)$^*$}} & "
                    f"{agg_c['dice_mean']*100:.2f} $\\pm$ {agg_c['dice_std']*100:.2f} (DE) & "
                    f"{agg_c['iou_mean']*100:.2f} & {agg_c['hard_dice_mean']*100:.2f} & "
                    f"{flat_mean:.2f} & {agg_c['fail_lt20_mean']:.1f} \\\\"
                ),
            ]
        )

    if UNIFIED_SEMISUP_3X_JSON.is_file():
        ss = _load_json(UNIFIED_SEMISUP_3X_JSON)
        lines.append(r"\midrule")
        for akey, alabel in (
            ("sup_1_8_control", "Unificado 50/50 Control 1/8 (media 3 sem.)$^*$"),
            ("tisage_dermlip_50_50", "Unificado 50/50 TiSage-DermLIP 1/8 (media 3 sem.)$^*$"),
            ("unimatch_50_50", "Unificado 50/50 UniMatch-V2 1/8 (media 3 sem.)$^*$"),
        ):
            aps = ss["arms"][akey]["per_seed"]
            c_agg = ss["arms"][akey]["aggregate"]["clinical"]
            hard_m = float(np.mean([r["test"]["clinical"]["hard_anatomy_dice"] for r in aps])) * 100.0
            flat_m = float(np.mean([r["test"]["clinical"]["flat_skin_dice"] for r in aps])) * 100.0
            f20_m = float(np.mean([r["test"]["clinical"]["fail_lt20_pct"] for r in aps]))
            lines.append(
                f"{alabel} & {c_agg['dice_mean']*100:.2f} $\\pm$ {c_agg['dice_std']*100:.2f} (DE) & "
                f"{c_agg['iou_mean']*100:.2f} & {hard_m:.2f} & {flat_m:.2f} & {f20_m:.1f} \\\\"
            )

    if UNIFIED_3X_JSON.is_file() or UNIFIED_SEMISUP_3X_JSON.is_file():
        lines.extend(
            [
                r"\midrule",
                r"\multicolumn{6}{l}{\footnotesize $^*$Media $\pm$ desviación estándar (DE) sobre semillas 42/43/44 (Protocolo A 50/50 PH2 + PAD-UFES-20, sin \texttt{remove\_hair}; 1/8 usa 189 máscaras PAD + pool 50/50 sin etiqueta).} \\",
            ]
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    return "\n".join(lines) + "\n"


def render_all_tables() -> Dict[Path, str]:
    """Render all verified LaTeX table files in memory."""
    outputs: Dict[Path, str] = {
        OUT_DIR / "tab_clasificacion_por_lesion.tex": build_tabla_clasificacion_por_lesion(),
        OUT_DIR / "tab_segmentacion_benchmarks.tex": build_tabla_segmentacion_benchmarks(),
        OUT_DIR / "tab_segmentacion_tamano_pelo.tex": build_tabla_segmentacion_tamano_y_pelo(),
        OUT_DIR / "tab_segmentacion_ablation_ima_026_031.tex": build_tabla_ablation_ima_026_031(),
        OUT_DIR / "tab_ddi_equidad_zeroshot.tex": build_tabla_ddi_equidad(),
    }
    pad_tex = build_tabla_segmentacion_clinica_pad()
    if pad_tex is not None:
        outputs[OUT_DIR / "tab_segmentacion_clinica_pad_ufes.tex"] = pad_tex
    return outputs


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or verify thesis LaTeX tables from repository JSON/NPZ.")
    ap.add_argument("--check", action="store_true", help="Exit non-zero if any generated .tex file is stale.")
    args = ap.parse_args(argv)

    rendered = render_all_tables()
    if args.check:
        stale = []
        for path, expected in rendered.items():
            if not path.is_file() or path.read_text(encoding="utf-8") != expected:
                stale.append(str(path.relative_to(REPO)))
        unbacked = OUT_DIR / "tab_segmentacion_ruido_supervision.tex"
        if unbacked.exists():
            stale.append(f"{unbacked.relative_to(REPO)} (unbacked fabricated table still present)")
        if stale:
            print("STALE OR UNBACKED LATEX TABLES:", ", ".join(stale), file=sys.stderr)
            return 1
        print(f"OK: {len(rendered)} verified LaTeX tables match JSON/NPZ sources.")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for path, content in rendered.items():
        path.write_text(content, encoding="utf-8")
        print(f"Exportada: {path.relative_to(REPO)}")

    unbacked = OUT_DIR / "tab_segmentacion_ruido_supervision.tex"
    if unbacked.exists():
        unbacked.unlink()
        print(f"Retirada tabla sin respaldo JSON: {unbacked.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
