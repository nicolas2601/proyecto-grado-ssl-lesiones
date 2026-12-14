"""Contact sheet of simulated distant photos (training records only) and quick sanity statistics."""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/e1/code"), str(B / "dpt/loc/code")]
import train_localizer as L  # noqa: E402

tr, _, _, _, negs, _ = L.A.load(L.paths())
jobs = L.far_jobs(tr, negs, random.Random(1), 40, 1)
sh, ar = Image.new("RGB", (8 * 196, 5 * 196)), []
for i, j in enumerate(jobs):
    im, g = L.make_sample(j)
    ar.append(g.mean())
    e = ndimage.binary_dilation(g > 0, iterations=5) & ~ndimage.binary_dilation(g > 0, iterations=3)
    im = im.copy()
    if i % 2 == 0:
        im[e] = (0, 255, 0)
    sh.paste(Image.fromarray(im).resize((194, 194)), (i % 8 * 196, i // 8 * 196))
sh.save(B / "dpt/loc/preview.jpg", quality=92)
print(len(jobs), "empty", np.mean(np.array(ar) == 0), np.quantile([a for a in ar if a], [0, .25, .5, .75, 1]).round(5))
