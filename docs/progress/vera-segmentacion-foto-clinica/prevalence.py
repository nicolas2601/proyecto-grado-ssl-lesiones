import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import local_seg as L
root = sys.argv[1]
sess, pp = L.load(os.path.join(root, 'model'))

def describe(p224):
    m = p224 >= 0.5
    tot = int(m.sum())
    if tot == 0:
        return dict(area=0.0, border_frac=0.0, n_sig=0, lcc_share=None, mean_prob=None, soft=None)
    lab, n = ndi.label(m)
    sizes = np.sort(np.bincount(lab.ravel())[1:])[::-1]
    per = np.concatenate([m[0], m[-1], m[1:-1, 0], m[1:-1, -1]])
    # share of mask pixels with an undecided probability (0.2-0.8), relative to mask size
    soft = float(((p224 > 0.2) & (p224 < 0.8)).sum() / tot)
    return dict(area=float(m.mean()), border_frac=float(per.mean()), n_sig=int((sizes >= 0.005 * tot).sum()),
                lcc_share=float(sizes[0] / tot), mean_prob=float(p224[m].mean()), soft=soft)

out = open(os.path.join(root, 'out', 'prevalence300.jsonl'), 'w')
for line in open(os.path.join(root, 'data', 'sample300.csv')):
    f, reg, dx, fst, d1, d2 = line.strip().split(',')
    img = Image.open(os.path.join(root, 'data300', f)).convert('RGB')
    logits = sess.run(['logits'], {'pixel_values': pp.preprocess(img)})[0]
    p = 1.0 / (1.0 + np.exp(-logits.reshape(224, 224).astype(np.float32)))
    row = dict(img_id=f, region=reg, diagnostic=dx, fitzpatrick=fst, width=img.size[0], height=img.size[1], **describe(p))
    out.write(json.dumps(row) + '\n')
out.close()
rows = [json.loads(l) for l in open(os.path.join(root, 'out', 'prevalence300.jsonl'))]
n = len(rows)
def rate(f): k = sum(1 for r in rows if f(r)); se = (k / n * (1 - k / n) / n) ** 0.5; return f"{k}/{n} = {k/n:.3f} (+-{1.96*se:.3f})"
print('empty mask          ', rate(lambda r: r['area'] == 0))
print('border_frac > 0     ', rate(lambda r: r['border_frac'] > 0))
print('border_frac >= 0.05 ', rate(lambda r: r['border_frac'] >= 0.05))
print('area >= 0.30        ', rate(lambda r: r['area'] >= 0.30))
print('area >= 0.50        ', rate(lambda r: r['area'] >= 0.50))
print('n_sig > 1           ', rate(lambda r: r['n_sig'] > 1))
print('border>0 or area>=.3', rate(lambda r: r['border_frac'] > 0 or r['area'] >= 0.30))
print('border>0 or n_sig>1 ', rate(lambda r: r['border_frac'] > 0 or r['n_sig'] > 1))
print('clean: border=0, n_sig=1, area<.3', rate(lambda r: r['border_frac'] == 0 and r['n_sig'] == 1 and 0 < r['area'] < 0.30))
a = np.array([r['area'] for r in rows]); print('area quantiles 10/25/50/75/90:', np.round(np.quantile(a, [.1, .25, .5, .75, .9]), 3))
import collections
by = collections.defaultdict(list)
for r in rows: by[r['region']].append(r['border_frac'] > 0)
print('border>0 by region:', {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by.items(), key=lambda kv: -len(kv[1]))})
