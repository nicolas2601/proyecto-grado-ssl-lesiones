"""Where do wrongly marked pixels live: separate regions or the lesion border? Validation and DDI masks."""
import json,glob,numpy as np,pandas as pd
from pathlib import Path
from PIL import Image
from scipy import ndimage
B=Path("ddi");S=np.ones((3,3))
R=[]
L=lambda p:np.asarray(Image.open(p).convert("L"))>127
for s in ("framed","full"):
    for p in sorted((B/"ext"/s/"mask").glob("*.png")):
        g=L(p)
        for r in (42,43,44):
            m=L(B/f"out/masks/ART_{r}/{s}/{p.name}");l,n=ndimage.label(m,S)
            hit=set(np.unique(l[g&m]))-{0};on=np.isin(l,list(hit));off=m&~on
            d=lambda a:2*(a&g).sum()/max(1,a.sum()+g.sum())
            R.append(dict(s=s,k=p.stem,r=r,dice=d(m),sel=d(on),perfect=d(m&g),fp=(m&~g).sum()/g.sum(),fp_off=off.sum()/g.sum(),fn=(g&~m).sum()/g.sum(),has_off=off.any(),n=n))
d=pd.DataFrame(R);print(d.groupby("s")[["dice","sel","fp","fp_off","fn","has_off","n"]].mean().round(3));print(d.groupby("s").apply(lambda t:pd.Series(dict(share_off_total=t.fp_off.sum()/t.fp.sum(),median_share_off=(t.fp_off/t.fp).median()))).round(3))
f=d[d.s=="full"];print("full, only photos with off regions: dice",f[f.has_off].dice.mean().round(3),"after oracle removal",f[f.has_off].sel.mean().round(3))
for x in (42,43,44):
    q=pd.read_csv(f"dpt/out_gpu/probes_s{x}.csv");q=q[q.domain=="clinical"];print("PAD val",x,"dice",q.base.mean().round(4),"oracle keep only regions touching lesion",q.oracle.mean().round(4),"off share of FP",(q.fp_off.sum()/q.fp.sum()).round(3),"photos with off",(q.off_n>0).mean().round(3),"gain where off",(q.oracle-q.base)[q.off_n>0].mean().round(4))
