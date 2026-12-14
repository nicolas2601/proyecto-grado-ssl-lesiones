"""Predict the DDI sets with the three full-label nnU-Net repetitions and their already chosen checkpoint."""
import json
import shutil
import sys
from pathlib import Path

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path.insert(0, str(B / "repo/cluster/nnunet_baseline"))
import run_cluster as R  # noqa: E402

for rep in (1, 2, 3):
    d = B / f"out/Dataset702/rep{rep}"
    chk = json.loads((d / "receipt.json").read_text())["chosen_checkpoint"]
    for s in ("full", "framed", "skin", "wide"):
        csv = B / f"ddi/out/NN_{rep}_{s}.csv"
        if csv.is_file():
            continue
        e, pred = B / "ddi/ext" / s, B / f"ddi/pred/{rep}_{s}"
        R.predict(702, e / "images", pred, chk, d)
        R.sh(R.CLI + ["evaluate", "--case-map", e / "case_map.json", "--pred-dir", pred, "--out-csv", csv,
                      "--save-masks", B / f"ddi/out/masks/NN_{rep}/{s}"])
        shutil.rmtree(pred)
print("ALL DONE")
