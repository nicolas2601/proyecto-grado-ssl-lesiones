"""Independent re-computation of the doc 66 contrasts plus descriptive strata (no new inference on the primaries)."""
import csv, json, itertools, numpy as np
S=json.load(open("out/contrast_spec.json"))["contrasts"]
rd=lambda p:list(csv.DictReader(open(p)))
R0=rd(S["C1"]["a"][0]); N0=rd(S["C1"]["b"][0])
print("A cols",list(R0[0])); print("B cols",list(N0[0]))
key=next(k for k in ("sample_id","image_id","img_id","case_id","image") if k in R0[0] and k in N0[0]); print("key",key)
def load(fs,col="dice"):
    T=[{r[key]:float(r[col]) for r in rd(f)} for f in fs]
    assert all(set(t)==set(T[0]) for t in T) and all(len(t)==len(rd(f)) for t,f in zip(T,fs))
    return T
def ci(d,cl,n=10000,seed=7):
    u,ix=np.unique(cl,return_inverse=True); s=np.bincount(ix,d); c=np.bincount(ix); g=np.random.default_rng(seed)
    o=np.array([(lambda j:s[j].sum()/c[j].sum())(g.integers(0,len(u),len(u))) for _ in range(n)])
    return d.mean(),*np.percentile(o,[2.5,97.5])
for c in ("C1","C2","S3","S4"):
    A,B=load(S[c]["a"]),load(S[c]["b"]); ids=sorted(A[0]); assert set(ids)==set(B[0])
    a=np.array([[t[i] for i in ids] for t in A]); b=np.array([[t[i] for i in ids] for t in B])
    meta={r[key]:r for r in rd(S[c]["a"][0])}; mb={r[key]:r for r in rd(S[c]["b"][0])}
    get=lambda i,k:(meta[i].get(k) or mb[i].get(k))
    clin=S[c]["domain"]=="clinical"
    cl=np.array([get(i,"patient_id") if clin else i for i in ids]); d=a.mean(0)-b.mean(0)
    print("\n==",c,S[c]["label"],"check %+.4f [%+.4f,%+.4f]"%ci(d,cl))
    print("seed means A",a.mean(1).round(4),"B",b.mean(1).round(4),"| min pairwise diff %+.4f"%(a.mean(1).min()-b.mean(1).max()))
    print("median A %.4f B %.4f | A better in %.1f%% of images | dice<0.2 A %.1f%% B %.1f%%"%(np.median(a.mean(0)),np.median(b.mean(0)),100*(d>0).mean(),100*(a<.2).mean(),100*(b<.2).mean()))
    st={}
    if clin:
        for k in ("diagnostic","diagnosis","is_hard_region"):
            if get(ids[0],k) is not None:
                v=np.array([get(i,k) for i in ids])
                for x in sorted(set(v)): st[f"{k}={x}"]=v==x
    ak=next((k for k in ("gt_area","gt_area_frac","gt_fraction","gt_frac","area_gt") if get(ids[0],k)),None)
    if ak:
        ar=np.array([float(get(i,ak)) for i in ids]); q=np.quantile(ar,[1/3,2/3]); st["small"]=ar<=q[0]; st["mid"]=(ar>q[0])&(ar<=q[1]); st["large"]=ar>q[1]
    for k,m in st.items():
        print("  %-22s n=%4d A %.3f B %.3f d %+.3f [%+.3f,%+.3f]"%((k,m.sum(),a.mean(0)[m].mean(),b.mean(0)[m].mean())+ci(d[m],cl[m],2000)))
    for col in ("iou","sensitivity","specificity","precision"):
        if col in R0[0] and col in N0[0]:
            x=np.mean([[t[i] for i in ids] for t in load(S[c]["a"],col)],0); y=np.mean([[t[i] for i in ids] for t in load(S[c]["b"],col)],0)
            print("  %-12s A %.4f B %.4f d %+.4f [%+.4f,%+.4f]"%((col,x.mean(),y.mean())+ci(x-y,cl,2000)))
