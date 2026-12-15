"""Wall time per photo of the deployed pieces on UNABIA (PAD validation photos only, no test, no DDI)."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

B = Path("/home/jovyan/work/nnunet_baseline_v1")
sys.path[:0] = [str(B / "dpt/loc/code"), str(B / "ddi/code")]
import auto_frame as F  # noqa: E402
import train_localizer as L  # noqa: E402

c = pd.DataFrame(json.loads((B / "work/nnUNet_raw/Dataset702_nnUNetBaselineFull/case_map.json").read_text()))
ims = [Image.open(p).convert("RGB") for p in c[(c.role == "val") & (c.domain == "clinical")].image_path[:40]]
a, T, out = L.paths(), F.T, {}
torch.set_num_threads(4)
for dev_name, prov in (("cuda", "CUDAExecutionProvider"), ("cpu", "CPUExecutionProvider")):
    so = F.ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = F.ort.InferenceSession(str(B / "dpt/models/unified_dpt_seed42.onnx"), so, providers=[prov])
    assert sess.get_providers()[0] == prov
    dev = torch.device(dev_name)
    loc = T.build_tisage_dpt(Path(a.tisage), Path(a.weights), dev)
    loc.head.load_state_dict(torch.load(B / "dpt/loc/runs/L/seed_42/best.pt", map_location="cpu", weights_only=True)["head"])
    loc.eval()
    f = F.Framer(lambda im: np.asarray(F.U.predict_image(sess, im)[0], np.float32), None)
    n = 40 if dev_name == "cuda" else 12

    def timed(fn):
        fn(ims[0])
        t = []
        for im in ims[:n]:
            t0 = time.perf_counter()
            fn(im)
            t.append(time.perf_counter() - t0)
        return round(1000 * float(np.median(t)), 1)
    out[dev_name] = dict(dpt_only=timed(f.probs), v3=timed(lambda im: f.run("V3", im, f.probs(im))),
                         l1_v3=timed(lambda im: f.run("V3", im, T.predict_native_aspect(loc, im, dev).astype(np.float32))), n=n)
    print(dev_name, out[dev_name], flush=True)
out["note"] = "median ms per photo, Xeon w7-2495X (4 threads) and RTX PRO 4000; includes resizing, excludes disk reads"
(B / "dpt/loc/latency.json").write_text(json.dumps(out, indent=1))
