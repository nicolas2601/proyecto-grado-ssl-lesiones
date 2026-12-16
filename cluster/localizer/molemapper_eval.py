"""Frozen evaluation of docs/68 section 17 on the account holder's laptop. Only aggregate numbers leave the folder.

Usage: molemapper_eval.py <private folder> gate | smoke | shard <i> <n> | report | arm <LO|LO2> <dev|confirm> <i> <n> | compare <arm> <half>
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

P, REPO = Path(sys.argv[1]), Path(__file__).resolve().parents[2]
M = P / "model"
sys.path[:0] = [str(M), str(REPO / "scripts"), *(str(REPO / "cluster" / d) for d in ("localizer", "ddi_external", "dpt_negatives"))]
SEEDS, SEED = (42, 43, 44), 20261215


def tables():
    """Zone photos with valid mole squares (coordinate-check photos removed) and the random skin crops."""
    z = pd.read_csv(P / "data/zones.csv")
    mo, sk = pd.read_csv(P / "data/moles.csv"), pd.read_csv(P / "data/skin.csv")
    who = z.set_index("zone_curation_id").health_code

    def paths(name, frame, col):
        f = pd.read_csv(P / f"data/files_{name}.tsv", sep="\t", header=None, names=["fh", "path"]).astype({"fh": str})
        return frame.dropna(subset=[col]).assign(fh=lambda d: d[col].astype(float).astype("int64").astype(str)).merge(f, on="fh")
    z = paths("zone_image", z, "zone_image")
    mo = mo.dropna(subset=["x_center", "y_center", "side_size"])
    mo = mo[(mo.side_size > 0) & (mo.x_center >= 0) & (mo.y_center >= 0)]
    sq = {k: g[["x_center", "y_center", "side_size"]].to_numpy(float) for k, g in mo.groupby("zone_curation_id")}
    check = set(pd.read_csv(P / "data/coordinate_check.csv").zone_curation_id)
    z = z[z.zone_curation_id.isin(sq)]
    zone = [("zone", r.zone_curation_id, r.health_code, r.path, sq[r.zone_curation_id]) for r in z.itertuples()]
    skin = [("skin", r.skin_id, who[r.zone_curation_id], r.path, None) for r in paths("skin_image", sk, "skin_image").itertuples()]
    return [x for x in zone if x[1] not in check] + skin, [x for x in zone if x[1] in check]


class Models:
    def __init__(self, seed, threads, loc="loc"):
        import onnxruntime as ort
        import torch
        import unified_seg_preprocess as U

        import auto_frame
        import presence as PR
        import train_unified_dpt_segmenter as T
        torch.set_num_threads(threads)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.T, self.PR, self.dev = T, PR, torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.loc = T.build_tisage_dpt(M / "tisage", M / "dinov2_vitb14_pretrain.pth", self.dev)
        self.loc.head.load_state_dict(torch.load(M / f"{loc}_{seed}.pt", map_location="cpu", weights_only=True)["head"])
        self.loc.eval()
        h = torch.load(M / f"head_{seed}.pt", map_location="cpu", weights_only=True)
        self.head, self.thr = PR.Head(1536).to(self.dev), float(h["threshold"])
        self.head.load_state_dict(h["head"])
        self.head.eval()
        sess = ort.InferenceSession(str(M / f"unified_dpt_seed{seed}.onnx"), so, providers=["CPUExecutionProvider"])
        self.fr = auto_frame.Framer(lambda im: np.asarray(U.predict_image(sess, im)[0], np.float32), None)
        self.torch = torch

    def score(self, im):
        """P1 score from the same frozen layers and bfloat16 autocast used on UNABIA."""
        T, nn = self.T, self.torch.nn
        rw, rh, pw, ph = T.compute_aspect_resize_and_pad(*im.size, max_side=448)
        x = nn.functional.pad(T.normalize_image(im.resize((rw, rh), Image.BILINEAR)), (0, pw, 0, ph))[None].to(self.dev)
        with self.torch.no_grad(), self.torch.autocast(self.dev.type, dtype=self.torch.bfloat16):
            f = self.loc.backbone.get_intermediate_layers(x, self.PR.LAYERS)
        with self.torch.no_grad():
            return float(self.head(self.torch.cat([t[0] if isinstance(t, tuple) else t for t in f], -1)))

    def masks(self, im, base=True):
        out = {"L1": self.fr.run("V3", im, self.T.predict_native_aspect(self.loc, im, self.dev).astype(np.float32))}
        if base:
            p0 = self.fr.probs(im)
            out.update(V0=p0 >= .5, V3=self.fr.run("V3", im, p0))
        return out


def squares(sq, shape):
    g = np.zeros(shape, bool)
    for x, y, s in sq:
        g[max(0, int(y - s / 2)):int(y + s / 2) + 1, max(0, int(x - s / 2)):int(x + s / 2) + 1] = True
    return g


def evaluate(items, out, threads=4, arm=None):
    rows, t0 = [], time.time()
    for seed in SEEDS:
        mod = Models(seed, threads, arm or "loc")
        for n, (kind, k, who, path, sq) in enumerate(items):
            im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
            s = mod.score(im)
            base = dict(kind=kind, k=k, who=who, seed=seed, keep=s >= mod.thr, score=s)
            g = None if sq is None else squares(sq, im.size[::-1])
            for v, m in mod.masks(im, base=sq is not None and arm is None).items():
                v = arm or v
                r = dict(base, v=v, any=bool(m.any()), area=float(m.mean()))
                if g is not None:
                    c = [bool(m[min(int(y), m.shape[0] - 1), min(int(x), m.shape[1] - 1)]) for x, y, _ in sq]
                    r.update(hit=bool((m & g).any()), mirror=bool((m[:, ::-1] & g).any()), center=any(c),
                             inside=float((m & g).sum() / max(1, m.sum())), moles=len(sq), target=float(g.mean()))
                rows.append(r)
            if n % 25 == 0:
                print(seed, n, len(items), round(time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


def gate():
    """Reproduce UNABIA scores and Dice on PAD validation photos before touching MoleMapper."""
    ref = pd.read_csv(P / "gate/ref.csv")
    for seed in SEEDS:
        mod, r = Models(seed, 12), ref[ref.seed == seed]
        ds, dd = [], []
        for q in r.itertuples():
            im = Image.open(P / "gate" / q.k).convert("RGB")
            gt = np.asarray(Image.open(P / f"gate/mask_{q.k}").convert("L")) > 127
            a = mod.score(im)
            ds.append(abs(a - q.s1))
            assert (a >= mod.thr) == q.keep1
            print("   %.3f %.3f" % (a, q.s1))
            dd.append(abs(mod.T.seg_metrics(mod.masks(im, False)["L1"], gt)["dice"] - q.dice))
        print(seed, "max score diff %.4f | max dice diff %.5f | n %d | threshold %.3f" % (max(ds), max(dd), len(ds), mod.thr), flush=True)
        assert max(ds) < .2 and max(dd) < .005


def report():
    from scipy.stats import beta
    d = pd.concat([pd.read_csv(f) for f in sorted((P / "out").glob("shard_*.csv"))])
    assert not d.duplicated(["kind", "k", "seed", "v"]).any()
    rng = np.random.default_rng(SEED)

    def ci(v, g):
        t = pd.Series(np.asarray(v, float)).groupby(np.asarray(g)).agg(["sum", "count"]).to_numpy()
        b = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
        return "%+.4f [%+.4f; %+.4f]" % (np.mean(v), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]))

    def up(x):
        return f"{int(x.sum())}/{len(x)} (upper95 {1.0 if x.all() else beta.ppf(.95, x.sum() + 1, len(x) - x.sum()):.4f})"
    z, s = d[d.kind == "zone"], d[d.kind == "skin"]
    print("zone photos", z.k.nunique(), "participants", z.who.nunique(), "| skin crops", s.k.nunique(), "participants", s.who.nunique())
    print("\n1. P1 safety on L1 -> V3")
    q = z[z.v == "L1"].assign(lost=lambda t: t["any"] & ~t.keep, rej=lambda t: ~t.keep, hitlost=lambda t: t.hit & ~t.keep)
    for c in ("lost", "rej", "hitlost"):
        print(f"  {c}: photos {up(q.groupby('k')[c].any())} participants {up(q.groupby('who')[c].any())} per seed {q.groupby('seed')[c].sum().tolist()}")
    print("\n2. P1 benefit on skin crops")
    a = s.assign(after=s["any"] & s.keep).groupby(["k", "who"])[["any", "after"]].mean().reset_index()
    print("  any output %.4f -> %.4f diff" % (a["any"].mean(), a.after.mean()), ci(a.after - a["any"], a.who))
    print("\n3. Localization, mean of seeds")
    m = z.groupby(["v", "k", "who"])[["any", "hit", "mirror", "center", "area", "inside"]].mean().reset_index()
    print(m.groupby("v")[["any", "hit", "mirror", "center", "area", "inside"]].mean().round(4).to_string())
    w = m.pivot(index=["k", "who"], columns="v", values=["hit", "center", "mirror", "area"]).reset_index()
    for x, y in (("L1", "V3"), ("L1", "V0"), ("V3", "V0")):
        print(f"  hit {x}-{y}", ci(w["hit"][x] - w["hit"][y], w.who), "| center", ci(w["center"][x] - w["center"][y], w.who))
    print("  hit minus mirrored, L1", ci(w["hit"]["L1"] - w["mirror"]["L1"], w.who))
    info = z.drop_duplicates("k").set_index("k")
    for name, g in (("moles", pd.cut(info.moles, [0, 1, 3, 99], labels=["1", "2-3", "4+"])), ("square", pd.qcut(info.target / info.moles, 3, labels=["S", "M", "L"]))):
        print(m.assign(g=m.k.map(g)).pivot_table(index="g", columns="v", values="hit", observed=True).round(3).assign(n=g.value_counts()).to_string())
    print("per seed hit", z.groupby(["v", "seed"]).hit.mean().unstack().round(4).to_dict("index"))


def half(name):
    return set(pd.read_csv(P / "data/lo_split.csv").query("half == @name").k)


def compare(arm, name):
    """Rules 2 and 3 of docs/68 section 18 against the stored L1 run."""
    old = pd.concat([pd.read_csv(f) for f in sorted((P / "out").glob("shard_*.csv"))])
    new = pd.concat([pd.read_csv(f) for f in sorted((P / "out").glob(f"{arm}_{name}_*.csv"))])
    ks = half(name)
    assert set(new.k) == ks and (new.groupby("k").seed.nunique() == 3).all()
    d = pd.concat([old[(old.kind == "zone") & old.k.isin(ks)], new])
    m = d.groupby(["v", "k", "who"])[["any", "hit", "mirror", "center", "area", "inside"]].mean().reset_index()
    print(arm, name, "photos", len(ks), "participants", m.who.nunique())
    print(m.groupby("v")[["any", "hit", "mirror", "center", "area", "inside"]].mean().round(4).to_string())
    w, rng = m.pivot(index=["k", "who"], columns="v", values=["hit", "center", "mirror"]).reset_index(), np.random.default_rng(SEED)

    def ci(v):
        t = pd.Series(np.asarray(v, float)).groupby(w.who.to_numpy()).agg(["sum", "count"]).to_numpy()
        b = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
        return "%+.4f [%+.4f; %+.4f]" % (np.mean(v), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]))
    for c in ("hit", "center"):
        print(c, f"{arm}-L1", ci(w[c][arm] - w[c]["L1"]), f"| {arm}-V3", ci(w[c][arm] - w[c]["V3"]))
    print("hit minus mirrored", ci(w["hit"][arm] - w["mirror"][arm]), "| per seed hit", new.groupby("seed").hit.mean().round(4).to_dict())


if __name__ == "__main__":
    mode = sys.argv[2]
    (P / "out").mkdir(exist_ok=True)
    if mode == "gate":
        gate()
    elif mode == "smoke":
        evaluate(tables()[1][:3], P / "out/smoke.csv", 4)
    elif mode == "shard":
        i, n = int(sys.argv[3]), int(sys.argv[4])
        evaluate(tables()[0][i::n], P / f"out/shard_{i}.csv", 4)
    elif mode == "arm":
        a, h, i, n = sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
        out, ks = P / f"out/{a}_{h}_{i}.csv", half(h)
        assert h == "dev" or not out.exists(), "confirmation runs once"
        evaluate([x for x in tables()[0] if x[1] in ks][i::n], out, 4, a)
    elif mode == "compare":
        compare(sys.argv[3], sys.argv[4])
    else:
        report()
