"""Compact bank of real object cut-outs and scene crops from COCO val2017 for docs/68 section 18.

COCO images are split 80/20 by image id, so validation simulations show objects never seen in training.
"""
import io
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PER_CLASS, MIN_SIDE, MAX_SIDE = 150, 48, 320


def main():
    ann = json.loads(zipfile.ZipFile(SRC / "annotations_trainval2017.zip").read("annotations/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    files = {i["id"]: i["file_name"] for i in ann["images"]}
    ids = sorted(files)
    val = set(random.Random(20261219).sample(ids, len(ids) // 5))
    zf, count = zipfile.ZipFile(SRC / "val2017.zip"), Counter()
    for s in ("train", "val"):
        for d in ("obj", "scene"):
            (OUT / s / d).mkdir(parents=True, exist_ok=True)
    order = sorted(ann["annotations"], key=lambda a: a["id"])
    random.Random(1).shuffle(order)
    cache = {}

    def image(i):
        if i not in cache:
            if len(cache) > 400:
                cache.clear()
            cache[i] = Image.open(io.BytesIO(zf.read(f"val2017/{files[i]}"))).convert("RGB")
        return cache[i]
    keep = []
    for a in order:
        s = "val" if a["image_id"] in val else "train"
        x, y, w, h = a["bbox"]
        if a["iscrowd"] or min(w, h) < MIN_SIDE or count[s, a["category_id"]] >= PER_CLASS:
            continue
        count[s, a["category_id"]] += 1
        keep.append((a["image_id"], s, a))
    for i, s, a in sorted(keep, key=lambda t: t[0]):
        im = image(i)
        m = Image.new("L", im.size)
        d = ImageDraw.Draw(m)
        for p in a["segmentation"]:
            d.polygon(p, fill=255)
        x, y, w, h = a["bbox"]
        b = (int(x), int(y), int(min(im.width, x + w + 1)), int(min(im.height, y + h + 1)))
        o = Image.merge("RGBA", (*im.crop(b).split(), m.crop(b)))
        if np.asarray(o)[..., 3].mean() < 40:
            continue
        o.thumbnail((MAX_SIDE, MAX_SIDE))
        o.save(OUT / s / "obj" / f"{names[a['category_id']].replace(' ', '_')}_{a['id']}.png")
    for i in ids:
        im = image(i).copy()
        im.thumbnail((480, 480))
        im.save(OUT / ("val" if i in val else "train") / "scene" / f"{i}.jpg", quality=88)
    idx = {f"{s}/{d}": sorted(p.name for p in (OUT / s / d).iterdir()) for s in ("train", "val") for d in ("obj", "scene")}
    (OUT / "index.json").write_text(json.dumps(idx))
    print({k: len(v) for k, v in idx.items()}, "classes", len({n.rsplit("_", 1)[0] for n in idx["train/obj"]}))


if __name__ == "__main__":
    main()
