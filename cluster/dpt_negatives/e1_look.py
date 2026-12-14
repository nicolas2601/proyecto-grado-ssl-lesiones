"""Exploratory look at the E1 guard failure (docs/67). Validation only."""
import pandas as pd, numpy as np
R="dpt/e1/runs"; S=(42,43,44)
L=lambda a,f:pd.concat([pd.read_csv(f"{R}/{a}/seed_{s}/{f}").assign(seed=s) for s in S])
C={a:L(a,"val_clinical.csv") for a in ("C","Z","E1")}; K={a:L(a,"val_free_crops.csv") for a in C}
print(list(C["C"])); print(list(K["C"]))
for a in C:
    c=K[a][K[a].clean]; p=C[a]; k=p[p.diagnostic=="ACK"]
    print(a,"fired/seed",(c.frac>=.005).groupby(c.seed).mean().round(3).tolist(),"clin",p.groupby("seed").dice.mean().round(4).tolist(),"ACK",k.groupby("seed").dice.mean().round(4).tolist())
m=lambda a,col:C[a].groupby(["img_id","patient_id","diagnostic"])[col].mean().reset_index().set_index("img_id")
g=np.random.default_rng(3)
def ci(d,pid):
    t=pd.DataFrame(dict(d=d.values,p=pid.values)).groupby("p").d.agg(["sum","count"]).to_numpy(); x=t[g.integers(0,len(t),(10000,len(t)))].sum(1); return "%+.4f [%+.4f,%+.4f]"%(d.mean(),*np.percentile(x[:,0]/x[:,1],[2.5,97.5]))
B=m("C","dice")
for col in ("dice","sensitivity","precision","pred_area"):
    if col not in C["C"]: continue
    d=m("E1",col)[col]-m("C",col)[col]
    if col=="pred_area": d=(m("E1",col)[col]+1)/(m("C",col)[col]+1)-1
    print(col,"| all",ci(d,B.patient_id),"|",{x:ci(d[B.diagnostic==x],B.patient_id[B.diagnostic==x])+" n%d"%(B.diagnostic==x).sum() for x in sorted(B.diagnostic.unique())})
d=(m("E1","dice").dice-B.dice); k=d[B.diagnostic=="ACK"].sort_values()
print("ACK median",k.median(),"share worse",(k<0).mean()); print(pd.DataFrame(dict(d=k,C=B.dice[k.index])).round(3).iloc[list(range(8))+list(range(-5,0))])
print("ACK diff without 3 worst",k.iloc[3:].mean(), "trim 3+3",k.iloc[3:-3].mean())
try:
    q=pd.read_csv("audit/agreement_val.csv"); print(list(q)[:20])
except Exception as e: print(e)
