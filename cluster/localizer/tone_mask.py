"""How much does the mask change the skin-tone estimate, and how much lesion would be recoloured as skin? No test rows."""
import json,sys,numpy as np,pandas as pd,torch
from pathlib import Path
from PIL import Image
B=Path("/home/jovyan/work/nnunet_baseline_v1");sys.path[:0]=[str(B/"repo/src"),str(B/"dpt/models")]
from dermssl import fitzpatrick as F
import onnxruntime as ort, unified_seg_preprocess as U
if hasattr(ort,"preload_dlls"): ort.preload_dlls()
so=ort.SessionOptions();so.intra_op_num_threads=1
S=ort.InferenceSession(str(B/"dpt/models/unified_dpt_seed42.onnx"),so,providers=["CUDAExecutionProvider"]);print(S.get_providers()[0])
c=pd.DataFrame(json.load(open(B/"work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json")));c=c[c.domain=="clinical"].assign(s=lambda d:d.img_id.str[:-4]).set_index("s")
rows=[]
for l in open("/home/jovyan/work/seg_masks_026_20261102/full/masks.pad_adapt.jsonl"):
    r=json.loads(l)
    if r["image_id"] not in c.index or not r["eligible"]: continue
    q=c.loc[r["image_id"]];im=Image.open(q.image_path).convert("RGB");N=(224,224)
    g=np.asarray(Image.open(q.mask_path).convert("L").resize(N,0))>127
    a=np.asarray(im.resize(N,Image.BILINEAR),np.float32)/255
    ms={"gt":g,"m026":np.asarray(Image.open(r["mask_path"]).convert("L").resize(N,0))>127}
    if q.role=="val": ms["dpt"]=np.asarray(Image.fromarray(U.predict_image(S,im)[1].astype(np.uint8)*255).resize(N,0))>127
    d=dict(id=r["image_id"],role=q.role,area=g.mean())
    for k,m in ms.items():
        e=F.estimate_fst(a,mask=m);d[k+"_ita"]=e.ita if e.status=="ok" else np.nan;d[k+"_L"]=e.L_median;d[k+"_ok"]=e.status=="ok"
        d[k+"_dice"]=2*(m&g).sum()/max(1,m.sum()+g.sum());d[k+"_missed"]=1-(m&g).sum()/max(1,g.sum());d[k+"_skin_in"]=(m&~g).sum()/max(1,(~g).sum())
    w=F.estimate_fst_whole_image(a);d["none_ita"]=w.ita if w.status=="ok" else np.nan;d["none_ok"]=w.status=="ok"
    rows.append(d)
d=pd.DataFrame(rows);d.to_csv(B/"audit/tone_mask.csv",index=False)
for name,t,ks in (("train+val",d,("m026","none")),("val",d[d.role=="val"],("m026","dpt","none"))):
    print(name,len(t),"gt ITA defined",t.gt_ok.mean().round(3),"IQR ITA gt",np.nanpercentile(t.gt_ita,[25,75]).round(1))
    for k in ks:
        e=(t[k+"_ita"]-t.gt_ita).dropna().abs();o=dict(n=len(e),med=e.median(),p90=e.quantile(.9),over5=(e>5).mean(),over10=(e>10).mean(),status_flip=(t[k+"_ok"]!=t.gt_ok).mean())
        if k!="none": o.update(dice=t[k+"_dice"].mean(),lesion_missed=t[k+"_missed"].mean(),missed_over_half=(t[k+"_missed"]>.5).mean(),skin_in_mask=t[k+"_skin_in"].mean())
        print("  ",k,{a:round(float(b),3) for a,b in o.items()})
v=d.assign(e=(d.m026_ita-d.gt_ita).abs());print(v.groupby(pd.cut(v.m026_dice,[-.01,.2,.5,.8,1])).e.agg(["median",lambda x:x.quantile(.9),"size"]).round(2))
