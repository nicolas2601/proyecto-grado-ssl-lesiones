"""Analyse returned re-annotations (docs/67, section 8): analizar.py <clave_dir> <json> [<json> ...]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

B, SEED = 10000, 20261215


def dice(a, b):
    return float(2 * (a & b).sum() / max(1, a.sum() + b.sum()))


def raster(regions, size, kinds):
    """Union of the polygons whose kind is in ``kinds`` (normalised coordinates)."""
    im = Image.new("1", size)
    for r in regions:
        if r["tipo"] in kinds and len(r["pts"]) >= 3:
            ImageDraw.Draw(im).polygon([(x * size[0], y * size[1]) for x, y in r["pts"]], fill=1, outline=1)
    return np.asarray(im, bool)


def boot(rows, col, rng):
    """Stratum-weighted mean and patient bootstrap CI (patients are unique within the random group)."""
    v = [np.array([r[col] for r in rows if r["stratum"] == s]) for s in ("ACK", "other")]
    w = [np.array([r["w"] for r in rows if r["stratum"] == s]) for s in ("ACK", "other")]
    if not len(v[0]) and not len(v[1]):
        return None
    use = [i for i in (0, 1) if len(v[i])]
    tot = sum(w[i][0] for i in use)
    est = sum(w[i][0] / tot * v[i].mean() for i in use)
    bs = sum(w[i][0] / tot * v[i][rng.integers(0, len(v[i]), (B, len(v[i])))].mean(1) for i in use)
    return dict(mean=round(float(est), 4), ci=[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                n=sum(len(v[i]) for i in use))


def analyse(clave_dir, files):
    root = Path(clave_dir)
    key = json.loads((root / "clave.json").read_text())
    info = {f["id"]: f for f in key["fotos"]}
    first = {f["img_id"]: f["id"] for f in key["fotos"] if not f["repeat"]}
    load = lambda img, n: np.asarray(Image.open(root / "mascaras" / f"{Path(img).stem}__{n}.png"), bool)  # noqa: E731
    masks, out = {}, {}
    for fn in files:
        ann = json.loads(Path(fn).read_text(encoding="utf-8"))
        assert ann["paquete"] == key["paquete"], f"{fn}: wrong package"
        who, rows, intra, counts = ann["anotador"]["codigo"], [], [], {}
        for pid, a in ann["fotos"].items():
            f = info[pid]
            if f["practice"] or not a.get("estado"):
                continue
            counts[a["estado"]] = counts.get(a["estado"], 0) + 1
            if a["estado"] != "contorno":
                continue
            ref = load(f["img_id"], "ref")
            size = (ref.shape[1], ref.shape[0])
            e = raster(a["regiones"], size, ("principal", "otra"))
            masks[who, pid] = e
            if f["repeat"]:
                continue
            p = raster(a["regiones"], size, ("principal",))
            dpt = [load(f["img_id"], f"dpt{s}") for s in (42, 43, 44)]
            nn = load(f["img_id"], "nnunet")
            r = dict(f, dudoso=a.get("borde") == "dudoso", expert_ref=dice(e, ref),
                     dpt_expert=np.mean([dice(d, e) for d in dpt]), dpt_ref=np.mean([dice(d, ref) for d in dpt]),
                     dpt_principal=np.mean([dice(d, p) for d in dpt]), nn_expert=dice(nn, e), nn_ref=dice(nn, ref),
                     w=key["ack_weight"] if f["stratum"] == "ACK" else 1 - key["ack_weight"])
            r["dpt_gain"], r["nn_gain"] = r["dpt_expert"] - r["dpt_ref"], r["nn_expert"] - r["nn_ref"]
            rows.append(r)
        for f in key["fotos"]:
            pair = (who, f["id"]), (who, first[f["img_id"]])
            if f["repeat"] and all(k in masks for k in pair):
                intra.append(dice(masks[pair[0]], masks[pair[1]]))
        rng = np.random.default_rng(SEED)
        cols = ("dpt_gain", "expert_ref", "dpt_expert", "dpt_ref", "dpt_principal", "nn_gain", "nn_expert", "nn_ref")
        groups = dict(random=[r for r in rows if r["random"]],
                      random_ACK=[r for r in rows if r["random"] and r["stratum"] == "ACK"],
                      directed=[dict(r, w=1, stratum="other") for r in rows if r["directed"]])
        out[who] = dict(estados=counts, intra=dict(n=len(intra), mean=round(float(np.mean(intra)), 4) if intra else None),
                        dudosos=sum(r["dudoso"] for r in rows),
                        **{g: {c: boot(v, c, rng) for c in cols} for g, v in groups.items()})
    people = list(out)
    for i, x in enumerate(people):
        for y in people[i + 1:]:
            ids = [f["id"] for f in key["fotos"] if f["random"] and not f["repeat"] and (x, f["id"]) in masks and (y, f["id"]) in masks]
            out[f"{x}~{y}"] = dict(n=len(ids), mean=round(float(np.mean([dice(masks[x, k], masks[y, k]) for k in ids])), 4) if ids else None)
    return out


if __name__ == "__main__":
    print(json.dumps(analyse(sys.argv[1], sys.argv[2:]), indent=1, ensure_ascii=False))
