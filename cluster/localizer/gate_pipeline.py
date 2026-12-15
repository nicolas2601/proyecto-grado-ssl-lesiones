"""E1 presence gate on the L1 -> V3 pipeline (docs/68 section 12). Simulated photos and PAD validation; no DDI."""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import beta

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/loc/code"), str(B / "ddi/code")]
import auto_frame as F  # noqa: E402
import eval_localizer as EV  # noqa: E402
import train_localizer as L  # noqa: E402

OUT = B / "dpt/loc"


def sim_negatives(n=300):
    _, _, va, _, _, nv = L.A.load(L.paths())
    jobs = L.far_jobs(va.to_dict("records"), nv[nv.clean].to_dict("records"), random.Random(20261217), 3000, 777)
    for i, j in enumerate([j for j in jobs if j[0] == "neg"][:n]):
        im, g = L.make_sample(j)
        yield f"neg{i}", j[1]["bg"]["patient_id"], Image.fromarray(im), g > 0


def main():
    torch.set_num_threads(2)
    if hasattr(F.ort, "preload_dlls"):
        F.ort.preload_dlls()
    dev, so = torch.device("cuda"), F.ort.SessionOptions()
    so.intra_op_num_threads = 2
    a, T = L.paths(), F.T
    sets = {"simneg": list(sim_negatives()), "simpos": list(EV.cases("simval")), "pad": list(EV.cases("pad"))}
    assert len(sets["simneg"]) == 300 and all(not g.any() for *_, g in sets["simneg"])
    loc, e1 = (T.build_tisage_dpt(Path(a.tisage), Path(a.weights), dev) for _ in range(2))
    rows = []
    for s in F.SEEDS:
        loc.head.load_state_dict(torch.load(OUT / f"runs/L/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        e1.head.load_state_dict(torch.load(B / f"dpt/e1/runs/E1/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        loc.eval()
        e1.eval()
        sess = F.ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), so, providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        f = F.Framer(lambda im: np.asarray(F.U.predict_image(sess, im)[0], np.float32), None)
        for name, data in sets.items():
            for k, g, im, gt in data:
                m = f.run("V3", im, T.predict_native_aspect(loc, im, dev).astype(np.float32))
                b = F.square(m)
                x, y, side = b if b is not None else (0, 0, None)
                crop = im if side is None else im.crop((x, y, x + side, y + side))
                fires = bool(m.any()) and bool((T.predict_native_aspect(e1, crop, dev) >= .5).any())
                gated = m if fires else np.zeros_like(m)
                rows.append(dict(set=name, seed=s, k=k, group=g, out=bool(m.any()), out_gated=bool(gated.any()),
                                 dice=T.seg_metrics(m, gt)["dice"], dice_gated=T.seg_metrics(gated, gt)["dice"]))
            print(name, s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "gate_pipeline.csv", index=False)
    rng = np.random.default_rng(20261215)

    def ci(v, grp):
        t = pd.Series(v).groupby(np.asarray(grp)).agg(["sum", "count"]).to_numpy()
        bs = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
        return "%+.4f [%+.4f; %+.4f]" % (np.mean(v), *np.percentile(bs[:, 0] / bs[:, 1], [2.5, 97.5]))
    ok = {}
    n = d[d.set == "simneg"].groupby(["k", "group"])[["out", "out_gated"]].mean().reset_index()
    ok["benefit"] = n.out_gated.mean() < n.out.mean()
    print(f"simneg any output: {n.out.mean():.3f} -> {n.out_gated.mean():.3f}  diff", ci(n.out_gated - n.out, n.group))
    for name in ("simpos", "pad"):
        q = d[d.set == name]
        off = q.out & ~q.out_gated
        per = off.groupby(q.k).any()
        up = 1.0 if per.sum() == len(per) else float(beta.ppf(.95, per.sum() + 1, len(per) - per.sum()))
        m = q.groupby(["k", "group"])[["dice", "dice_gated"]].mean().reset_index()
        lo = float(ci(m.dice_gated - m.dice, m.group).split("[")[1].split(";")[0])
        ok[name] = up <= .03 and lo >= -.01
        print(f"{name}: silenced photos {int(per.sum())}/{len(per)} (per seed {off.groupby(q.seed).sum().tolist()}), upper95 {up:.4f}; "
              f"dice {m.dice.mean():.4f} -> {m.dice_gated.mean():.4f} diff", ci(m.dice_gated - m.dice, m.group))
    bounds = ci(n.out_gated - n.out, n.group)
    ok["benefit"] = float(bounds.split(";")[1].strip(" ]")) < 0
    print("decision", ok, "-> candidate" if all(ok.values()) else "-> discarded on this pipeline")


if __name__ == "__main__":
    main()
