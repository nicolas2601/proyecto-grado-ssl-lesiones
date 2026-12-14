import sys,json,glob
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image,ImageDraw
from scipy import ndimage
B=Path("/home/jovyan/work/nnunet_baseline_v1"); sys.path[:0]=[str(B/"dpt/models"),str(B/"repo/src")]
import torch  # noqa: F401  (loads the CUDA libraries onnxruntime needs)
import onnxruntime as ort,unified_seg_preprocess as U
from dermssl.segmentation_baselines import nnunet_protocol as P
ort.preload_dlls(); so=ort.SessionOptions(); so.intra_op_num_threads=1
ss=[ort.InferenceSession(str(B/f"dpt/models/unified_dpt_seed{s}.onnx"),so,providers=["CUDAExecutionProvider"]) for s in (42,43,44)]
c=pd.DataFrame(json.load(open(glob.glob(str(B/"work/nnUNet_raw/Dataset702_*/case_map.json"))[0]))); v=c[(c.role=="val")&(c.domain=="clinical")]
meta=pd.read_csv(B/"frozen/tisage_clinical_v8_results/splits/pad_ufes_valid_splits.csv").set_index("img_id")
D=lambda a,b:float(2*(a&b).sum()/max(1,a.sum()+b.sum()))
R=[];K={}
for q in v.itertuples():
    im=Image.open(q.image_path).convert("RGB");g=P.load_binary_mask(Path(q.mask_path)).astype(bool);h,w=g.shape
    pn=P.upsample_bilinear(P.lesion_probability(B/f"audit/valpred_702_1_best/{q.case_key}.npz"),w,h)
    pd_=[U.predict_image(s,im)[0] for s in ss]; n=pn>=.5; ds=[x>=.5 for x in pd_]; d=np.mean(pd_,0)>=.5
    R.append(dict(img_id=q.img_id,group=q.group_id,dx=meta.loc[q.img_id,"diagnostic"],region=meta.loc[q.img_id,"region"],gt=g.mean(),nn_gt=D(n,g),dpt_gt=np.mean([D(x,g) for x in ds]),ens_gt=D(d,g),nn_dpt=np.mean([D(n,x) for x in ds]),seeds=np.mean([D(ds[0],ds[1]),D(ds[0],ds[2]),D(ds[1],ds[2])]),both_gt=D(((pn+np.mean(pd_,0))/2)>=.5,g)))
    K[q.img_id]=[np.array(Image.fromarray(x.astype(np.uint8)*255).resize((280,280),0))>0 for x in (g,n,d)]
r=pd.DataFrame(R); r.to_csv(B/"audit/agreement_val.csv",index=False)
r["size"]=pd.qcut(r["gt"],3,labels=["small","medium","large"]).astype(str); cols=["nn_gt","dpt_gt","ens_gt","both_gt","nn_dpt","seeds"]
pd.set_option("display.width",200); print(r[cols].mean().round(3).to_dict()); print(r.groupby("dx")[cols].mean().round(3)); print(r.groupby("size")[cols].mean().round(3))
r["model"]=r[["nn_gt","dpt_gt"]].max(axis=1)
sus=r[(r.nn_dpt>=.75)&(r.model<.6)]; amb=r[(r.nn_dpt<.6)&(r.model<.6)]; bad=r[r.model<.6]
print("ambos<0.6:",len(bad),"| coinciden entre si>=.75:",len(sus),"| discrepan<.6:",len(amb)); print("sus dx",sus.dx.value_counts().to_dict(),"size",sus["size"].value_counts().to_dict())
def ci(x,g,n=5000):
    rng=np.random.default_rng(1);t=pd.DataFrame(dict(x=x,g=g)).groupby("g").x.agg(["sum","count"]).values;b=t[rng.integers(0,len(t),(n,len(t)))].sum(1);b=b[:,0]/b[:,1];return round(float(x.mean()),4),np.percentile(b,[2.5,97.5]).round(4).tolist()
print("DPT-nnUNet",ci(r.dpt_gt-r.nn_gt,r.group)); print("modelo-modelo menos DPT-mascara",ci(r.nn_dpt-r.dpt_gt,r.group)); a=r[r.dx=="ACK"]; print(" idem ACK",ci(a.nn_dpt-a.dpt_gt,a.group)); print("ensamble mixto - DPT",ci(r.both_gt-r.dpt_gt,r.group)," vs ens3 ",ci(r.both_gt-r.ens_gt,r.group)); print("ens3 - DPT",ci(r.ens_gt-r.dpt_gt,r.group))
for s in ("nn_dpt","seeds"):
    o=r.sort_values(s,ascending=False); print("compuerta",s,"spearman",round(r[s].corr(r.dpt_gt,method="spearman"),3),{f"{k}%":round(o.dpt_gt[:int(len(o)*k/100)].mean(),3) for k in (50,80,90,100)})
sus=sus.sort_values("model"); W=280;m=sus.head(15);sh=Image.new("RGB",(5*W,3*W)); cc=c.set_index("img_id")
for i,x in enumerate(m.itertuples()):
    im=np.array(Image.open(cc.loc[x.img_id].image_path).convert("RGB").resize((W,W)))
    for k,col in zip(K[x.img_id],((0,255,0),(255,0,0),(0,120,255))): im[ndimage.binary_dilation(k)^ndimage.binary_erosion(k)]=col
    t=Image.fromarray(im);ImageDraw.Draw(t).text((4,4),f"{i+1} {x.dx} GT={x.model:.2f} entre={x.nn_dpt:.2f}",fill=(255,255,0));sh.paste(t,((i%5)*W,(i//5)*W))
sh.save(B/"audit/suspect.jpg",quality=85)
