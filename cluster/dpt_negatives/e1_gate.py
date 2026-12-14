"""Post-hoc, exploratory: keep the control mask, use E1 only as a lesion-present gate. Validation only."""
import pandas as pd, numpy as np
R="dpt/e1/runs"; S=(42,43,44); g=np.random.default_rng(5)
rd=lambda a,f:pd.concat([pd.read_csv(f"{R}/{a}/seed_{s}/{f}").assign(seed=s) for s in S])
def ci(d,p):
    t=pd.DataFrame(dict(d=np.asarray(d,float),p=np.asarray(p))).groupby("p").d.agg(["sum","count"]).to_numpy(); x=t[g.integers(0,len(t),(10000,len(t)))].sum(1); return "%+.4f [%+.4f,%+.4f]"%(np.mean(d),*np.percentile(x[:,0]/x[:,1],[2.5,97.5]))
c,e=rd("C","val_clinical.csv"),rd("E1","val_clinical.csv"); m=c.merge(e,on=["img_id","seed"],suffixes=("","_e"))
cc,ec=rd("C","val_free_crops.csv"),rd("E1","val_free_crops.csv"); k=cc.merge(ec,on=["n","seed"],suffixes=("","_e")); k=k[k.clean]
print("pred_area range",c.pred_area.min(),c.pred_area.max(),"gt",c.gt_area.min(),c.gt_area.max())
for t in (0.0,.001,.0025,.005,.01):
    off=m.pred_area_e<=t if t==0 else m.pred_area_e<t
    d=np.where(off,0,m.dice); b=k.frac>=.005; a=b&(k.frac_e>=max(t,1e-9))
    print("gate",t,"| lesion photos silenced %d of %d"%(off.sum(),len(m)),"| dDice",ci(d-m.dice,m.patient_id),"| crops fired C %.3f gated %.3f d"%(b.mean(),a.mean()),ci(a.astype(float)-b.astype(float),k.patient_id))
q=pd.read_csv("audit/agreement_val.csv").set_index("img_id")
d=(m.assign(d=m.dice_e-m.dice).groupby("img_id").d.mean()); w=d[m[m.diagnostic=="ACK"].img_id.unique()].sort_values().index[:6]
print(q.loc[[i for i in w if i in q.index],["dx","region","nn_gt","dpt_gt","nn_dpt","seeds"]].assign(d=d[w]).round(3))
