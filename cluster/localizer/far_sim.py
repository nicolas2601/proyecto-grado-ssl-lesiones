"""Simulated distant clinical photos built only from PAD (docs/68 section 7).

A shrunken lesion is blended into lesion-free skin. Lesion-free decoys are blended with the very same
procedure, so the blending seam cannot reveal where the lesion is. Deterministic for a given job.
"""
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

import train_unified_dpt_segmenter as T

SIZE = 392
AREA = (0.0005, 0.05)  # lesion share of the canvas, log-uniform


def crop(r):
    im = Image.open(r["image_path"]).convert("RGB")
    return im.crop((int(r["x"]), int(r["y"]), int(r["x"]) + int(r["side"]), int(r["y"]) + int(r["side"])))


def tone(a, m=None):
    return np.median(a[m] if m is not None and m.sum() > 20 else a.reshape(-1, 3), axis=0) + 1.0


def blend(canvas, patch, alpha, cy, cx):
    """Alpha-blend a patch centred at (cy, cx); the centre is assumed to keep the patch inside."""
    h, w = alpha.shape
    y, x = int(cy - h / 2), int(cx - w / 2)
    a = alpha[..., None]
    canvas[y:y + h, x:x + w] = canvas[y:y + h, x:x + w] * (1 - a) + patch * a
    return y, x


def feather(core, width):
    d = ndimage.distance_transform_edt(~core)
    return np.clip(1 - d / max(width, 1.0), 0, 1) ** 1.5


def lesion_patch(row, share, rng):
    """Shrunken lesion with surrounding skin, its mask, and the tone of that skin."""
    im = Image.open(row["image_path"]).convert("RGB")
    g = np.asarray(Image.open(row["mask_path"]).convert("L")) > 127
    ys, xs = np.nonzero(g)
    k = min(1.0, np.sqrt(share * SIZE * SIZE / len(ys)))
    box = max(np.ptp(ys), np.ptp(xs)) + 1
    k = min(k, 0.7 * SIZE / (1.6 * box))
    pad = 0.3 * box
    h, w = g.shape
    b = (int(max(0, xs.min() - pad)), int(max(0, ys.min() - pad)), int(min(w, xs.max() + pad + 1)), int(min(h, ys.max() + pad + 1)))
    size = (max(3, round((b[2] - b[0]) * k)), max(3, round((b[3] - b[1]) * k)))
    p = np.asarray(im.crop(b).resize(size, Image.BOX if k < 1 else Image.BILINEAR), np.float32)
    m = np.asarray(Image.fromarray(g[b[1]:b[3], b[0]:b[2]].astype(np.uint8) * 255).resize(size, Image.BOX)) > 127
    if not m.any():
        m[np.unravel_index(np.argmax(np.asarray(Image.fromarray(g[b[1]:b[3], b[0]:b[2]].astype(np.uint8) * 255).resize(size, Image.BOX))), m.shape)] = True
    if rng.random() < .5:
        p, m = p[:, ::-1], m[:, ::-1]
    if rng.random() < .5:
        p, m = p[::-1], m[::-1]
    return p, m, tone(p, ~m)


def free_place(used, size, rng):
    h, w = size
    for _ in range(40):
        cy, cx = rng.uniform(h / 2 + 2, SIZE - h / 2 - 2), rng.uniform(w / 2 + 2, SIZE - w / 2 - 2)
        y, x = int(cy - h / 2), int(cx - w / 2)
        if not used[max(0, y - 4):y + h + 4, max(0, x - 4):x + w + 4].any():
            return cy, cx
    return None


def objects(im, used, rng):
    """Rulers, pen strokes and cloth-like bands, never over the lesion."""
    d, probe = ImageDraw.Draw(im), None
    if rng.random() < .4:  # ruler
        w, h = rng.randint(90, 260), rng.randint(22, 60)
        r = Image.new("RGBA", (w, h), (*[rng.randint(205, 250)] * 3, 255))
        q = ImageDraw.Draw(r)
        for i, x in enumerate(range(6, w, rng.randint(5, 9))):
            q.line((x, 0, x, h * (.45 if i % 5 == 0 else .25)), fill=(30, 30, 30, 255))
        r = r.rotate(rng.uniform(0, 360), expand=True, resample=Image.BILINEAR)
        for _ in range(20):
            x, y = rng.randint(-r.width // 3, SIZE - r.width // 2), rng.randint(-r.height // 3, SIZE - r.height // 2)
            probe = Image.new("L", (SIZE, SIZE))
            probe.paste(r.split()[3], (x, y))
            if not (used & (np.asarray(probe) > 0)).any():
                im.paste(r, (x, y), r)
                used |= np.asarray(probe) > 0
                break
    if rng.random() < .25:  # pen stroke
        x, y = rng.randint(20, SIZE - 20), rng.randint(20, SIZE - 20)
        pts = [(x + rng.randint(-22, 22), y + rng.randint(-22, 22)) for _ in range(4)]
        probe = Image.new("L", (SIZE, SIZE))
        ImageDraw.Draw(probe).line(pts, fill=255, width=6)
        if not (used & (np.asarray(probe) > 0)).any():
            d.line(pts, fill=(rng.randint(50, 100), rng.randint(30, 70), rng.randint(110, 160)), width=rng.randint(2, 4))
    if rng.random() < .35:  # background or cloth on one side
        ang, off = rng.uniform(0, 2 * np.pi), rng.uniform(.2, .42) * SIZE
        yy, xx = np.mgrid[:SIZE, :SIZE] - SIZE / 2
        band = np.cos(ang) * xx + np.sin(ang) * yy + 12 * np.sin(yy / rng.uniform(40, 120)) > off
        if not (used & band).any():
            a = np.asarray(im, np.float32).copy()
            c = np.array([rng.randint(10, 245) for _ in range(3)], np.float32)
            c = c * .5 + c.mean() * .5
            n = ndimage.gaussian_filter(np.random.default_rng(rng.randrange(2**31)).normal(0, 1, (SIZE, SIZE)), rng.uniform(.6, 3))
            s = ndimage.gaussian_filter(band.astype(np.float32), 1.2)[..., None]
            a = a * (1 - s) + (c + 12 * n[..., None] / (n.std() + 1e-6)) * s
            im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return im


def far_sample(job):
    """``job`` = (kind, row, seed); row holds lesion, background and decoy records. kind 'neg' has no lesion."""
    kind, row, seed = job
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed % 2**32)
    bg = np.asarray(crop(row["bg"]).resize((SIZE, SIZE), Image.BILINEAR), np.float32)
    low = np.stack([ndimage.gaussian_filter(bg[..., c], 40) for c in range(3)], -1)
    share = float(np.exp(rng.uniform(*np.log(AREA))))
    p, m, t = lesion_patch(row["lesion"], share, rng)
    canvas = np.clip(bg * (t / tone(bg)), 0, 255)
    local = low * (t / tone(bg))
    gt, used = np.zeros((SIZE, SIZE), bool), np.zeros((SIZE, SIZE), bool)

    def put(patch, core, ptone):
        place = free_place(used, core.shape, rng)
        if place is None:
            return None
        cy, cx = place
        h, w = core.shape
        gy, gx = np.mgrid[:h, :w]
        edge = np.minimum(np.minimum(gy, h - 1 - gy), np.minimum(gx, w - 1 - gx))
        al = feather(core, .22 * max(core.shape)) * np.clip(edge / max(1.0, .08 * max(core.shape)), 0, 1)
        al = np.where(core, np.maximum(al, np.clip((edge + 1) / 2, 0, 1)), al)
        gain = (local[int(cy), int(cx)] + 1) / ptone
        y, x = blend(canvas, np.clip(patch * gain, 0, 255), al, cy, cx)
        used[y:y + core.shape[0], x:x + core.shape[1]] = True
        return y, x

    if kind != "neg":
        y, x = put(p, m, t)
        gt[y:y + m.shape[0], x:x + m.shape[1]] = m
    for r in row["decoys"]:  # same blending, lesion-free skin
        side = int(np.clip(1.5 * np.sqrt(np.exp(rng.uniform(*np.log(AREA)))) * SIZE, 5, .5 * SIZE))
        q = np.asarray(crop(r).resize((side, side), Image.BOX), np.float32)
        yy, xx = (np.mgrid[:side, :side] - side / 2) / side
        put(q, (yy / rng.uniform(.2, .32)) ** 2 + (xx / rng.uniform(.2, .32)) ** 2 <= 1, tone(q))
    im = objects(Image.fromarray(canvas.astype(np.uint8)), used, rng)
    if rng.random() < .5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.2, .9)))
    return np.asarray(T.mild_photometric(im), np.uint8), gt.astype(np.int16)
