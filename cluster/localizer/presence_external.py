"""Piloto externo, solo lectura. Ejecutar desde nnunet_baseline_v1, entorno original de P1."""
import sys, csv, io, json, hashlib, zipfile, urllib.request
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.fft import dctn
from scipy.stats import beta

B = Path.cwd()
assert B.name == "nnunet_baseline_v1"
models = {
    "dpt/presence/head_42.pt":"9cdce55a202ad59ac309c398677523248b36e324c63ea49e46789989dd8ce52e",
    "dpt/presence/head_43.pt":"38837a4b663b018ebf8bd817d35e5ddc2cc4b8eab196a9a727dcb0eb3ef30d82",
    "dpt/presence/head_44.pt":"b1c2edfeb213afbbc86e10832f48aee079fbbf9990627001678ae47d11fab509",
    "dpt/loc/runs/L/seed_42/best.pt":"c22af19cedac059013f88f56727b2b0dad7ccbc07f126a70553c874bec043923",
    "dpt/loc/runs/L/seed_43/best.pt":"52b8448e29ba4e47f0aca99139e6465f547ccb35addbf1a6bcbaa0da7ac0d7c0",
    "dpt/loc/runs/L/seed_44/best.pt":"31f660ac23466ff01abc89a1ff60b16600def38491f3cd4dfcd4eb5aba5fe1d5",
    "dpt/models/unified_dpt_seed42.onnx":"434feb29c13b427d9ffd45f742b0a7650debfea4e2355ee3e3b3f94fda51f0de",
    "dpt/models/unified_dpt_seed43.onnx":"de7b0bf89ffd33e3f87d6234ac7079c6effce9abdcf903645c600879271db574",
    "dpt/models/unified_dpt_seed44.onnx":"1769d0948a359af8881096fdca4cf5ab9a405b05c760aa22f06f92fb31a2fea3",
    "dpt/loc/code/presence.py":"57ad9cb616911482dfccc840f01a6670f2b6cf4f6b6a0f69c50e755146da1cf5",
    "ddi/code/auto_frame.py":"e80954a4dd4ec40236c6873f679411ed494e6937e9b49674df14b962adbc3220",
    "/home/jovyan/work/.torch/hub/checkpoints/dinov2_vitb14_pretrain.pth":"0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73",
}
urls = {
    "MED":"https://www.cs.rug.nl/~imaging/databases/melanoma_naevi/complete_mednode_dataset.zip",
    "MCSI":"https://zenodo.org/records/8360076/files/MCSI.zip?download=1"
}
def fetch(name):
    with urllib.request.urlopen(urls[name], timeout=90) as r:
        raw=r.read(150_000_000)
    digest=hashlib.sha256(raw).hexdigest()
    if name=="MED":
        assert digest=="e2dde3d04fee3402e821d2dbc343344685fe2acc63248d3b246986ad54f89dc6"
    else:
        assert hashlib.md5(raw).hexdigest()=="e8e490856d0a7e4871ae9e2dc15e81fe"
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if name=="MED":
            items=[(Path(f).parent.name,f) for f in sorted(z.namelist()) if f.lower().endswith(".jpg") and not f.startswith("__MACOSX")]
            assert Counter(t for t,_ in items)=={"melanoma":70,"naevus":100}
        else:
            md=csv.DictReader(io.StringIO(z.read("metadata.csv").decode("utf-8-sig")))
            items=sorted([("normal","images/"+r["img_id"]) for r in md if r["diagnostic"].strip().lower()=="normal"])
            assert len(items)==len(set(items))==100
        data=[(t,z.read(f)) for t,f in items]
    print(name,len(data),digest,flush=True)
    return data

def fingerprint(data):
    im=Image.open(io.BytesIO(data))
    im.draft("L",(128,128))
    pix=np.asarray(im.convert("L").resize((32,32),Image.Resampling.LANCZOS),float)
    low=dctn(pix,type=2)[:8,:8]
    return hashlib.sha256(data).digest(), int.from_bytes(np.packbits(low>np.median(low)).tobytes(),"big")

def references():
    maps=["work/nnUNet_raw/Dataset702_nnUNetBaselineFull","work/test_images/clinical","work/test_images/isic2018"]
    files=[Path(r["image_path"]) for m in maps for r in json.loads((B/m/"case_map.json").read_text())]
    files+=sorted((B/"ddi/ext/full/orig").glob("*"))
    assert len(files)==5215
    with ThreadPoolExecutor(3) as pool:
        refs=list(pool.map(lambda p:fingerprint(p.read_bytes()),files))
    print("references",len(refs),flush=True)
    return refs

def screen(items, refs):
    exact=set(x[0] for x in refs)
    ph=[x[1] for x in refs]
    seen=[]
    kept=[]
    reasons=Counter()
    for label,data in items:
        sha,h=fingerprint(data)
        if sha in exact:
            reasons[label+"_reference_sha"]+=1
        elif any((h^r).bit_count()<=4 for r in ph):
            reasons[label+"_reference_phash"]+=1
        elif any(sha==s or (h^r).bit_count()<=4 for s,r in seen):
            reasons[label+"_repeat"]+=1
        else:
            seen.append((sha,h))
            kept.append((label,data))
    print("screen",dict(reasons),Counter(t for t,_ in kept),flush=True)
    return kept

def evaluate(items):
    sys.path[:0]=[str(B/"dpt/loc/code"),str(B/"ddi/code")]
    import presence as P
    import auto_frame as F
    torch=P.torch
    torch.set_num_threads(2)
    F.ort.preload_dlls()
    dev=torch.device("cuda")
    print("runtime",torch.__version__,F.ort.__version__,torch.cuda.get_device_name(),flush=True)
    assert torch.cuda.mem_get_info()[0]>8*1024**3
    T=F.T
    loc=T.build_tisage_dpt(Path(P.L.paths().tisage),Path(P.L.paths().weights),dev)
    loc.eval()
    labels=np.array([l for l,_ in items])
    allrows=[]
    for s in (42,43,44):
        loc.head.load_state_dict(torch.load(B/f"dpt/loc/runs/L/seed_{s}/best.pt",map_location="cpu",weights_only=True)["head"])
        loc.eval()
        saved=torch.load(B/f"dpt/presence/head_{s}.pt",map_location="cpu",weights_only=True)
        head=P.Head(1536).to(dev)
        head.load_state_dict(saved["head"])
        head.eval()
        threshold=float(saved["threshold"])
        assert np.isfinite(threshold)
        sess=F.ort.InferenceSession(str(B/f"dpt/models/unified_dpt_seed{s}.onnx"),providers=["CUDAExecutionProvider"])
        assert sess.get_providers()[0]=="CUDAExecutionProvider"
        frame=F.Framer(lambda im:np.asarray(F.U.predict_image(sess,im)[0],np.float32),None)  # noqa: F821  (false positive: sess is deleted at the end of the loop)
        vals=[]
        with torch.no_grad():
            for j in range(0,len(items),16):
                imgs=[Image.open(io.BytesIO(x)).convert("RGB") for _,x in items[j:j+16]]
                scores=head(P.features(T,loc.backbone,imgs,dev)).cpu().numpy()
                assert len(scores)==len(imgs) and np.isfinite(scores).all()
                for im,score in zip(imgs,scores):
                    p=T.predict_native_aspect(loc,im,dev).astype(np.float32)
                    assert p.shape==im.size[::-1] and np.isfinite(p).all()
                    m=frame.run("V3",im,p)
                    assert m.shape==p.shape
                    vals.append((bool(m.any()),bool(score>=threshold)))
        allrows.append(vals)
        print("complete",s,threshold,len(vals),flush=True)
        del sess,frame
    pre,keep=np.asarray(allrows,dtype=bool).transpose(2,1,0)
    post=pre & keep
    results={}
    for label in ["MED","melanoma","naevus","normal"]:
        use=np.isin(labels,["melanoma","naevus"]) if label=="MED" else labels==label
        n=int(use.sum())
        if not n:continue
        a,b,c=pre[use],post[use],keep[use]
        lost=int((a & ~b).any(1).sum())
        diff=b.mean(1)-a.mean(1)
        bs=np.random.default_rng(20261215).choice(diff,(10000,n)).mean(1)
        results[label]=dict(n=n,base_per_seed=a.sum(0).tolist(),post_per_seed=b.sum(0).tolist(),
             rejected_per_seed=(~c).sum(0).tolist(),any_reject=int((~c).any(1).sum()),
             base_empty_any=int((~a).any(1).sum()),post_empty_any=int((~b).any(1).sum()),
             base_empty_all=int((~a).all(1).sum()),post_empty_all=int((~b).all(1).sum()),
             lost_any=lost,lost_upper95=float(beta.ppf(.95,lost+1,n-lost)) if lost<n else 1.,
             before=float(a.mean()),after=float(b.mean()),delta=float(diff.mean()),ci=np.quantile(bs,[.025,.975]).tolist())
    print("RESULT",json.dumps(results),flush=True)

if __name__=="__main__":
    with ThreadPoolExecutor(3) as ex:
        futures={k:ex.submit(fetch,k) for k in urls}
        ref=ex.submit(references)
        for file,digest in models.items():
            with open(file,"rb") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==digest,file
        print("verified",len(models),flush=True)
        items=[]
        for key,job in futures.items():
            try:items+=job.result()
            except Exception as exc:print("excluded",key,type(exc).__name__,str(exc)[:100],flush=True)
        assert items
        items=screen(items,ref.result())
    evaluate(items)
