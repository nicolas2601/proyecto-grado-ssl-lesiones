"""Local harness around the released v10.4.1 segmenter (ONNX, CPU)."""
import sys, os, json, io, base64
import numpy as np
from PIL import Image
import onnxruntime as ort

def load(model_dir):
    sys.path.insert(0, os.path.join(model_dir, 'runtime'))
    import preprocess as pp
    o = ort.SessionOptions(); o.intra_op_num_threads = 4
    s = ort.InferenceSession(os.path.join(model_dir, 'v10.4.1-segmenter.onnx'), sess_options=o,
                             providers=['CPUExecutionProvider'])
    return s, pp

def prob_map(sess, pp, image):
    """PIL image -> float32 probability map at the image's own size."""
    logits = sess.run(['logits'], {'pixel_values': pp.preprocess(image)})[0]
    p = 1.0 / (1.0 + np.exp(-logits.reshape(224, 224).astype(np.float32)))
    w, h = image.size
    pil = Image.fromarray((p * 255).astype(np.uint8), mode='L').resize((w, h), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32) / 255.0

if __name__ == '__main__':
    root = sys.argv[1]
    sess, pp = load(os.path.join(root, 'model'))
    for l in open(os.path.join(root, 'data', 'pick.txt')):
        if not l.strip(): continue
        f = l.split(',')[0]; jp = os.path.join(root, 'out', f[:-4] + '.json')
        if not os.path.exists(jp): continue
        img = Image.open(os.path.join(root, 'data', f))
        m = prob_map(sess, pp, img) >= 0.5
        s = json.load(open(jp))['segmentation']
        api = np.array(Image.open(io.BytesIO(base64.b64decode(s['mask_png_base64']))).convert('L')) > 127
        loc = np.array(Image.fromarray((m * 255).astype(np.uint8)).resize(api.shape[::-1], Image.NEAREST)) > 127
        iou = (loc & api).sum() / max(1, (loc | api).sum())
        print(f"{f[:-4]:22s} local_area={m.mean():.4f} api_area={s['area_fraction']:.4f} iou_local_vs_api={iou:.4f}")
