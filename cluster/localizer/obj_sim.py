"""Distant-photo simulation with real objects of any kind (docs/68 section 18).

Replaces only the ``objects`` step of far_sim: lesion, decoys and blending are unchanged. Objects never cover
the lesion and are never labelled, so the model must learn that a salient object is not a lesion.
"""
import functools
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

import far_sim

BANK = Path("/home/jovyan/work/nnunet_baseline_v1/dpt/objects")
SPLIT = "train"
SIZE, OLD = far_sim.SIZE, far_sim.objects


@functools.lru_cache(1)
def index():
    return json.loads((BANK / "index.json").read_text())


def pick(kind, rng):
    return Image.open(BANK / SPLIT / kind / rng.choice(index()[f"{SPLIT}/{kind}"]))


def scene(rng, w, h):
    im = pick("scene", rng).convert("RGB")
    k = max(w / im.width, h / im.height) * rng.uniform(1.0, 1.8)
    im = im.resize((int(im.width * k) + 1, int(im.height * k) + 1), Image.BILINEAR)
    x, y = rng.randint(0, im.width - w), rng.randint(0, im.height - h)
    return im.crop((x, y, x + w, y + h))


def coin(rng, d):
    """Metal disc whose relief comes from an embossed real photo, so no two coins look alike."""
    s = 3 * d
    r = scene(rng, s, s).convert("L").filter(ImageFilter.GaussianBlur(s / 90)).filter(ImageFilter.EMBOSS)
    e = (np.asarray(r, np.float32) - 128) * rng.uniform(1.0, 2.6)
    yy, xx = (np.mgrid[:s, :s] - s / 2) / (s / 2)
    rad, ang = np.hypot(yy, xx), rng.uniform(0, 2 * np.pi)
    e += 45 * np.exp(-(((rad - .91) / .035) ** 2)) * np.cos(np.arctan2(yy, xx) - ang)
    sheen = rng.uniform(15, 60) * (np.cos(ang) * xx + np.sin(ang) * yy)
    tint = np.array(rng.choice([(190, 190, 188), (150, 150, 150), (176, 112, 74), (120, 72, 48), (200, 168, 96), (95, 90, 88)]), np.float32)
    a = np.clip(tint * rng.uniform(.6, 1.2) + (e + sheen)[..., None], 0, 255).astype(np.uint8)
    m = Image.fromarray(((rad <= .98) * 255).astype(np.uint8))
    return Image.merge("RGBA", (*Image.fromarray(a).split(), m)).resize((d, d), Image.LANCZOS)


def cutout(rng, d):
    u = rng.random()
    if u < .30:
        return coin(rng, d)
    if u < .42:  # round piece of anything: buttons, lids, stickers
        o, m = scene(rng, d, d), Image.new("L", (d, d))
        ImageDraw.Draw(m).ellipse((0, 0, d - 1, d - 1), fill=255)
        return Image.merge("RGBA", (*o.split(), m))
    o = pick("obj", rng).convert("RGBA")
    k = d / max(o.size)
    return o.resize((max(4, round(o.width * k)), max(4, round(o.height * k))), Image.LANCZOS)


def objects(im, used, rng):
    if rng.random() < .15:
        return OLD(im, used, rng)
    if rng.random() < .4:  # part of the frame is a real scene instead of skin
        ang, off = rng.uniform(0, 2 * np.pi), rng.uniform(.12, .42) * SIZE
        yy, xx = np.mgrid[:SIZE, :SIZE] - SIZE / 2
        band = np.cos(ang) * xx + np.sin(ang) * yy + rng.uniform(5, 25) * np.sin((yy - xx) / rng.uniform(40, 120)) > off
        if not (used & band).any():
            m = Image.fromarray((band * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
            im = Image.composite(scene(rng, SIZE, SIZE), im, m)
    for _ in range(rng.choice((1, 1, 1, 2, 2, 3))):
        d = int(SIZE * np.exp(rng.uniform(np.log(.03), np.log(.35))))
        o = cutout(rng, max(8, d)).rotate(rng.uniform(0, 360), expand=True, resample=Image.BICUBIC)
        g = rng.uniform(.65, 1.2)
        o = Image.merge("RGBA", (*[c.point(lambda v: min(255, int(v * g))) for c in o.split()[:3]], o.split()[3]))
        for _ in range(25):
            x, y = rng.randint(-o.width // 3, SIZE - 2 * o.width // 3), rng.randint(-o.height // 3, SIZE - 2 * o.height // 3)
            al = Image.new("L", (SIZE, SIZE))
            al.paste(o.split()[3], (x, y))
            hard = np.asarray(al) > 40
            if hard.any() and not (used & hard).any():
                if rng.random() < .6:  # soft contact shadow
                    sh = ImageChops.offset(al, rng.randint(-4, 4), rng.randint(1, 5)).filter(ImageFilter.GaussianBlur(rng.uniform(2, 5)))
                    im = Image.composite(Image.new("RGB", im.size, (25, 18, 15)), im, sh.point(lambda v: int(v * .4)))
                im.paste(o, (x, y), o)
                used |= hard
                break
    return im


far_sim.objects = objects


def sample(job, split="train"):
    global SPLIT
    SPLIT = split
    random.seed(job[2])
    return far_sim.far_sample(job)
