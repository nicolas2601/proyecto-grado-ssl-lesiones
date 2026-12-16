"""Rule 1 of docs/68 section 18: LO against L1 as first pass of V3, without MoleMapper or DDI."""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/loc/code"), str(B / "ddi/code")]
import auto_frame as F  # noqa: E402
import eval_localizer as EV  # noqa: E402
import obj_sim  # noqa: E402
import train_localizer as L  # noqa: E402


def sim_objects(n=300):
    _, _, va, _, _, nv = L.A.load(L.paths())
    jobs = L.far_jobs(va.to_dict("records"), nv[nv.clean].to_dict("records"), random.Random(20261220), 400, 998)
    for i, (k, row, _, s) in enumerate([j for j in jobs if j[0] == "far"][:n]):
        im, g = obj_sim.sample((k, row, s), "val")
        yield f"obj{i}", row["lesion"]["patient_id"], Image.fromarray(im), g > 0


def main():
    arm = sys.argv[1]
    torch.set_num_threads(2)
    F.ort.preload_dlls()
    sets = {"simobj": list(sim_objects())}
    obj_sim.far_sim.objects = obj_sim.OLD  # section 9 photos must be rebuilt exactly as they were
    sets.update(simold=list(EV.cases("simval")), pad=list(EV.cases("pad")))
    dev, T, a, rows = torch.device("cuda"), F.T, L.paths(), []
    loc = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), dev)
    for s in F.SEEDS:
        sess = F.ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        fr = F.Framer(lambda im: np.asarray(F.U.predict_image(sess, im)[0], np.float32), None)
        for v, run in (("L1", "loc/runs/L"), ("LO", f"locobj/runs/{arm}")):
            loc.head.load_state_dict(torch.load(B / f"dpt/{run}/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
            loc.eval()
            for name, data in sets.items():
                for k, g, im, gt in data:
                    m = fr.run("V3", im, T.predict_native_aspect(loc, im, dev).astype(np.float32))
                    rows.append(dict(set=name, seed=s, v=v, k=k, group=g, dice=T.seg_metrics(m, gt)["dice"], hit=bool((m & gt).any())))
        print("seed", s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(B / f"dpt/locobj/eval_{arm}.csv", index=False)
    rng, ok = np.random.default_rng(20261215), {}
    for name in sets:
        m = d[d.set == name].groupby(["k", "group", "v"])[["dice", "hit"]].mean().unstack("v")
        for c in ("dice", "hit"):
            x = (m[c].LO - m[c].L1).groupby(level="group").agg(["sum", "count"]).to_numpy()
            b = x[rng.integers(0, len(x), (10000, len(x)))].sum(1)
            lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
            mean = x[:, 0].sum() / x[:, 1].sum()
            print(f"{name} {c}: L1 {m[c].L1.mean():.4f} LO {m[c].LO.mean():.4f} diff {mean:+.4f} [{lo:+.4f}; {hi:+.4f}] n={len(m)}")
            if c == "dice":
                ok[name] = bool(lo > 0 if name == "simobj" else mean >= (-.02 if name == "simold" else -.005))
    print(arm, "rule 1", ok, "PASS" if all(ok.values()) else "STOP")


if __name__ == "__main__":
    main()
