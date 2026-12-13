import sys, os, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import local_seg as L
root = sys.argv[1]
sess, pp = L.load(os.path.join(root, 'model'))
rows = [json.loads(l) for l in open(os.path.join(root, 'out', 'prevalence300.jsonl'))]
random.seed(7)
groups = {'flag': random.sample([r for r in rows if r['border_frac'] > 0], 24),
          'pass': random.sample([r for r in rows if r['border_frac'] == 0 and r['area'] > 0], 24)}
for name, g in groups.items():
    sheet = Image.new('RGB', (6 * 230, 4 * 230))
    for i, r in enumerate(g):
        img = Image.open(os.path.join(root, 'data300', r['img_id'])).convert('RGB')
        img.thumbnail((460, 460))
        m = L.prob_map(sess, pp, img) >= 0.5
        a = np.array(img); a[m & ~ndi.binary_erosion(m, iterations=3)] = [0, 255, 0]
        t = Image.fromarray(a).resize((230, 230))
        ImageDraw.Draw(t).text((4, 4), f"{i+1} {r['region'][:5]} a={r['area']:.2f} n={r['n_sig']}", fill=(255, 255, 0))
        sheet.paste(t, ((i % 6) * 230, (i // 6) * 230))
    sheet.save(os.path.join(root, 'out', f'review_{name}.jpg'), quality=78)
    print(name, [r['img_id'][:-4] for r in g])
