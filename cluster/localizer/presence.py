"""Photo-level lesion presence detector on frozen DINOv2 patches (docs/68 section 13). No DDI, no test rows."""
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import beta
from torch import nn

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/loc/code"), str(B / "ddi/code")]
import train_localizer as L  # noqa: E402

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
OUT = B / ("dpt/presence_smoke" if SMOKE else "dpt/presence")
SEEDS, TOPK, LAYERS = (42, 43, 44), 8, [5, 11]
SENS = 0.99


def render(job):
    """uint8 RGB image of one training job: far simulation, whole photo, lesion zoom or clean skin crop."""
    kind, row, seed = job
    rng = random.Random(seed)
    if kind in ("far", "neg"):
        return L.far_sim.far_sample((kind, row, seed))[0]
    im = Image.open(row["image_path"]).convert("RGB")
    if kind == "zoom":
        gt = (np.asarray(Image.open(row["mask_path"]).convert("L")) > 127).astype(np.uint8)
        x, y, s = L.A.lesion_square(gt, row["rel_side"], rng)
        im = im.crop((x, y, x + s, y + s))
    elif kind == "skin":
        x, y, s = int(row["x"]), int(row["y"]), int(row["side"])
        im = im.crop((x, y, x + s, y + s))
    im.thumbnail((448, 448))
    for op in (Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM):
        if rng.random() < .5:
            im = im.transpose(op)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    return np.asarray(L.A.T.mild_photometric(im), np.uint8)


def jobs(clin, negs, n, seed):
    rng, rel, out = random.Random(seed), [r["rel_side"] for r in negs], []
    plan = [("far", .33), ("photo", .085), ("zoom", .085), ("neg", .40), ("skin", .10)]
    for kind, share in plan:
        for _ in range(round(n * share)):
            if kind in ("far", "neg"):
                row = dict(lesion=rng.choice(clin), bg=rng.choice(negs), decoys=[rng.choice(negs) for _ in range(rng.randint(1, 4))])
            elif kind == "skin":
                row = rng.choice(negs)
            else:
                row = dict(rng.choice(clin), rel_side=rng.choice(rel))
            out.append((kind, row, rng.randrange(2**31)))
    return out, torch.tensor([float(k in ("far", "photo", "zoom")) for k, *_ in out])


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(.2), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x.float())[..., 0].topk(TOPK, 1).values.mean(1)


def features(T, backbone, images, dev, store="cuda"):
    """Frozen patch tokens for a list of RGB arrays, letterboxed exactly as the segmenter does at inference."""
    out = torch.empty((len(images), 1024, 1536), dtype=torch.float16, device=store)  # preallocated: cat would need twice the memory
    for i in range(0, len(images), 16):
        xs = []
        for a in images[i:i + 16]:
            im = Image.fromarray(a) if isinstance(a, np.ndarray) else a
            rw, rh, pw, ph = T.compute_aspect_resize_and_pad(*im.size, max_side=448)
            xs.append(nn.functional.pad(T.normalize_image(im.resize((rw, rh), Image.BILINEAR)), (0, pw, 0, ph)))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            f = backbone.get_intermediate_layers(torch.stack(xs).to(dev), LAYERS)
        f = torch.cat([t[0] if isinstance(t, tuple) else t for t in f], -1)
        assert f.shape[1:] == (1024, 1536), f.shape
        out[i:i + 16] = f.to(torch.float16)
    return out


def auc(score, y):
    r = pd.Series(score).rank().to_numpy()
    y = np.asarray(y) > 0
    return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def main():
    import auto_frame as F
    import eval_localizer as EV
    import gate_pipeline as G
    torch.set_num_threads(2)
    F.ort.preload_dlls()
    OUT.mkdir(exist_ok=True)
    dev, T, a = torch.device("cuda"), F.T, L.paths()
    tr, _, va, _, negs, nv = L.A.load(a)
    pats = sorted({r["patient_id"] for r in tr} | {r["patient_id"] for r in negs})
    cal = set(random.Random(20261218).sample(pats, round(.2 * len(pats))))

    def part(rows, inside):
        return [r for r in rows if (r["patient_id"] in cal) == inside]
    n_tr, n_cal = (80, 40) if SMOKE else (4000, 800)
    jt, yt = jobs(part(tr, False), part(negs, False), n_tr, 1)
    jc, yc = jobs(part(tr, True), part(negs, True), n_cal, 2)
    assert not {r["patient_id"] for r in part(tr, False)} & set(va.patient_id)
    with ProcessPoolExecutor(6, mp_context=get_context("spawn")) as pool:  # Pool needs signals, denied on UNABIA
        it, ic = list(pool.map(render, jt, chunksize=8)), list(pool.map(render, jc, chunksize=8))
    print("rendered", len(it), len(ic), "positives", yt.mean().item(), yc.mean().item(), flush=True)
    loc = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), dev)
    loc.eval()
    xt, xc = features(T, loc.backbone, it, dev), features(T, loc.backbone, ic, dev)
    sets = {"simneg": list(G.sim_negatives()), "simpos": list(EV.cases("simval")), "pad": list(EV.cases("pad")),
            "skin": [(f"skin{r.n}", r.patient_id, Image.open(r.image_path).convert("RGB").crop((r.x, r.y, r.x + r.side, r.y + r.side)),
                      np.zeros((r.side, r.side), bool)) for r in nv[nv.clean].itertuples()]}
    if SMOKE:
        sets = {k: v[:6] for k, v in sets.items()}
    xv = {k: features(T, loc.backbone, [c[2] for c in v], dev, "cpu") for k, v in sets.items()}
    kinds, rows = np.array([j[0] for j in jc]), []
    for s in SEEDS:
        torch.manual_seed(s)
        head, yd = Head(xt.shape[-1]).to(dev), yt.to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=.05)
        for _ in range(15):
            head.train()
            for i in torch.randperm(len(xt), device=dev).split(64):
                loss = nn.functional.binary_cross_entropy_with_logits(head(xt[i]), yd[i])
                opt.zero_grad()
                loss.backward()
                opt.step()
        head.eval()

        def score(x):
            with torch.no_grad():
                return torch.cat([head(b.to(dev)) for b in x.split(64)]).cpu().numpy()
        loc.head.load_state_dict(torch.load(B / f"dpt/loc/runs/L/seed_{s}/best.pt", map_location="cpu", weights_only=True)["head"])
        loc.eval()

        def lmax(im):
            p = T.predict_native_aspect(loc, im, dev)
            return p, float(p.max())
        c1, c0 = score(xc), np.array([lmax(Image.fromarray(i))[1] for i in ic])
        pos = yc.numpy() > 0
        t1, t0 = (float(np.quantile(c[pos], 1 - SENS)) for c in (c1, c0))
        print(f"seed {s} loss {loss.item():.4f} | calibration AUC P1 {auc(c1, yc):.4f} P0 {auc(c0, yc):.4f} | far only P1 "
              f"{auc(c1[np.isin(kinds, ['far', 'neg'])], yc.numpy()[np.isin(kinds, ['far', 'neg'])]):.4f} | thresholds {t1:.3f} {t0:.4f}", flush=True)
        torch.save(dict(head=head.state_dict(), threshold=t1), OUT / f"head_{s}.pt")
        sess = F.ort.InferenceSession(str(B / f"dpt/models/unified_dpt_seed{s}.onnx"), providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0] == "CUDAExecutionProvider"
        fr = F.Framer(lambda im: np.asarray(F.U.predict_image(sess, im)[0], np.float32), None)
        for name, data in sets.items():
            for (k, g, im, gt), s1 in zip(data, score(xv[name])):
                p, s0 = lmax(im)
                m = fr.run("V3", im, p.astype(np.float32))
                dice, empty = T.seg_metrics(m, gt)["dice"], T.seg_metrics(np.zeros_like(m), gt)["dice"]
                rows.append(dict(set=name, seed=s, k=k, group=g, out=bool(m.any()), s1=s1, s0=s0, keep1=s1 >= t1, keep0=s0 >= t0, dice=dice,
                                 dice1=dice if s1 >= t1 else empty, dice0=dice if s0 >= t0 else empty))
        print("evaluated", s, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "presence.csv", index=False)
    report(d)


def report(d):
    rng = np.random.default_rng(20261215)

    def ci(v, g):
        t = pd.Series(np.asarray(v, float)).groupby(np.asarray(g)).agg(["sum", "count"]).to_numpy()
        b = t[rng.integers(0, len(t), (10000, len(t)))].sum(1)
        return float(np.mean(v)), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    for p in ("1", "0"):
        ok = {}
        print(f"\n=== P{p}")
        for a, b in (("simpos", "simneg"), ("pad", "skin")):
            print(f"AUC {a} vs {b}", [round(auc(d[(d.seed == s) & d.set.isin([a, b])]["s" + p], d[(d.seed == s) & d.set.isin([a, b])].set == a), 4) for s in SEEDS])
        for name in ("simneg", "skin"):
            q = d[d.set == name].assign(after=lambda t: t.out & t["keep" + p])
            m = q.groupby(["k", "group"])[["out", "after"]].mean().reset_index()
            r = ci(m.after - m.out, m.group)
            print(f"{name}: any output {m.out.mean():.3f} -> {m.after.mean():.3f} diff %+.3f [%+.3f; %+.3f] n={len(m)}" % r)
            if name == "simneg":
                ok["benefit"] = r[0] <= -.10 and r[2] < 0
        for name in ("simpos", "pad"):
            q = d[d.set == name]
            off = q.out & ~q["keep" + p]
            per = off.groupby(q.k).any()
            up = float(beta.ppf(.95, per.sum() + 1, len(per) - per.sum())) if per.sum() < len(per) else 1.0
            m = q.groupby(["k", "group"])[["dice", "dice" + p]].mean().reset_index()
            r = ci(m["dice" + p] - m.dice, m.group)
            ok[name] = up <= .03 and r[1] >= -.01
            print(f"{name}: silenced {int(per.sum())}/{len(per)} per seed {off.groupby(q.seed).sum().tolist()} upper95 {up:.4f} | dice {m.dice.mean():.4f} diff %+.4f [%+.4f; %+.4f]" % r)
        print("rule", ok, "-> candidate" if all(ok.values()) else "-> not a candidate")


if __name__ == "__main__":
    main()
