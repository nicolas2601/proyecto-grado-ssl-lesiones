import sys, json, base64, io, os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
root = sys.argv[1]
picks = [l.strip().split(',') for l in open(os.path.join(root, 'data', 'pick.txt')) if l.strip()]
tiles = []
for f, reg, dx in picks:
    jp = os.path.join(root, 'out', f[:-4] + '.json')
    if not os.path.exists(jp):
        continue
    j = json.load(open(jp))
    s = j['segmentation']; c = j['classification']
    img = Image.open(os.path.join(root, 'data', f)).convert('RGB')
    line = f"{f[:-4]:22s} {reg:8s} dx={dx:4s} pred={c.get('pred'):6s} conf={c.get('confidence'):.2f} seg={s['status']}"
    if s['status'] == 'ok':
        m = np.array(Image.open(io.BytesIO(base64.b64decode(s['mask_png_base64']))).convert('L')) > 127
        lab, n = ndi.label(m)
        sizes = np.sort(np.bincount(lab.ravel())[1:])[::-1]
        tot = m.sum()
        sig = int((sizes >= 0.005 * tot).sum())
        H, W = m.shape
        border = int(m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum())
        ys, xs = np.nonzero(m)
        line += f" area={tot/m.size:.3f} comps={n} sig={sig} lcc={sizes[0]/tot:.2f} border_px={border} cx={xs.mean()/W:.2f} cy={ys.mean()/H:.2f}"
        mm = Image.fromarray((m * 255).astype('uint8')).resize(img.size, Image.NEAREST)
        edge = np.array(mm) > 127
        er = ndi.binary_erosion(edge, iterations=max(2, img.size[0] // 200))
        ring = edge & ~er
        a = np.array(img); a[ring] = [0, 255, 0]
        img = Image.fromarray(a)
    else:
        line += f" reason={s.get('reason')}"
    print(line)
    t = img.resize((360, 360))
    ImageDraw.Draw(t).text((6, 6), f"{reg} {dx}", fill=(255, 255, 0))
    tiles.append(t)
cols = 3; rows = (len(tiles) + cols - 1) // cols
sheet = Image.new('RGB', (cols * 360, rows * 360))
for i, t in enumerate(tiles):
    sheet.paste(t, ((i % cols) * 360, (i // cols) * 360))
sheet.save(os.path.join(root, 'out', 'sheet.jpg'), quality=80)
