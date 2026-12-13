import sys, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_seg as L
root = sys.argv[1]
sess, pp = L.load(os.path.join(root, 'model'))
orig_rh = pp.remove_hair

def stats(m):
    b = int(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
    return f"a={m.mean():.2f} b={b}"

def overlay(img, m, label):
    a = np.array(img.convert('RGB'))
    ring = m & ~ndi.binary_erosion(m, iterations=max(2, img.size[0] // 200))
    a[ring] = [0, 255, 0]
    t = Image.fromarray(a).resize((300, 300))
    ImageDraw.Draw(t).text((5, 5), label, fill=(255, 255, 0))
    return t

def center_crop_prob(img, frac):
    w, h = img.size; cw, ch = int(w * frac), int(h * frac); x0, y0 = (w - cw) // 2, (h - ch) // 2
    p = np.zeros((h, w), np.float32)
    p[y0:y0 + ch, x0:x0 + cw] = L.prob_map(sess, pp, img.crop((x0, y0, x0 + cw, y0 + ch)))
    return p

def tiles_prob(img, n=2, overlap=0.25):
    """Average of full-frame and overlapping n x n tiles."""
    w, h = img.size; acc = L.prob_map(sess, pp, img).copy(); cnt = np.ones((h, w), np.float32)
    tw, th = int(w / (n - (n - 1) * overlap)), int(h / (n - (n - 1) * overlap))
    for i in range(n):
        for j in range(n):
            x0 = int(round(i * (w - tw) / (n - 1))); y0 = int(round(j * (h - th) / (n - 1)))
            acc[y0:y0 + th, x0:x0 + tw] += L.prob_map(sess, pp, img.crop((x0, y0, x0 + tw, y0 + th)))
            cnt[y0:y0 + th, x0:x0 + tw] += 1
    return acc / cnt

rows = []
for l in open(os.path.join(root, 'data', 'pick.txt')):
    if not l.strip(): continue
    f, reg, dx = l.strip().split(',')
    p = os.path.join(root, 'data', f)
    if not os.path.exists(os.path.join(root, 'out', f[:-4] + '.json')): continue
    img = Image.open(p).convert('RGB')
    v = {}
    v['full'] = L.prob_map(sess, pp, img) >= 0.5
    pp.remove_hair = lambda x: x.copy()
    v['nohair'] = L.prob_map(sess, pp, img) >= 0.5
    pp.remove_hair = orig_rh
    v['crop60'] = center_crop_prob(img, 0.6) >= 0.5
    v['tiles'] = tiles_prob(img) >= 0.5
    print(f"{f[:-4]:20s} {reg:8s} " + ' | '.join(f"{k} {stats(m)}" for k, m in v.items()))
    rows.append([overlay(img, m, f"{reg} {k} {stats(m)}") for k, m in v.items()])
sheet = Image.new('RGB', (4 * 300, len(rows) * 300))
for r, row in enumerate(rows):
    for c, t in enumerate(row):
        sheet.paste(t, (c * 300, r * 300))
sheet.save(os.path.join(root, 'out', 'variants.jpg'), quality=72)
