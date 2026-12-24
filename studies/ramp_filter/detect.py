"""Low-floor peaks of the released RampNet and one DINOv3 RampNet (seed 1) on a list of panoramas.

--panos: CSV with columns key,path. Output <out>/peaks_<shard>.jsonl: {key, rel: [[x, y, score], ...], s1: [...]}.
Resumable: keys already written are skipped. Run from a RampNet checkout that has the backbone option (PR 302).
"""
import argparse, csv, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch
from PIL import Image
from skimage.feature import peak_local_max
from torchvision import transforms
sys.path.insert(0, os.getcwd())
from rampnet.loading import load_checkpoint
from rampnet.model import BACKBONE_NAME, DINOV3_CONVNEXT_BASE, IMAGENET_MEAN, IMAGENET_STD, KeypointModel
Image.MAX_IMAGE_PIXELS = None
PRE = transforms.Compose([transforms.Resize((2048, 4096)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def peaks(h, floor=0.05):
    pk = peak_local_max(np.clip(h, 0, 1), min_distance=10, threshold_abs=floor, exclude_border=False, num_peaks=150)
    H, W = h.shape
    return [[round(float(c / W), 6), round(float(r / H), 6), round(float(h[r, c]), 6)] for r, c in pk]


ap = argparse.ArgumentParser(); ap.add_argument("--panos"); ap.add_argument("--rel"); ap.add_argument("--s1")
ap.add_argument("--out"); ap.add_argument("--shard", type=int); ap.add_argument("--n", type=int)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
rows = list(csv.DictReader(open(a.panos)))[a.shard::a.n]
out = f"{a.out}/peaks_{a.shard:02d}.jsonl"; done = set(); good = []
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["key"]); good.append(l)
        except ValueError: pass
    open(out + ".tmp", "w").writelines(good); os.replace(out + ".tmp", out)
todo = [r for r in rows if r["key"] not in done]; print(len(rows), len(todo), flush=True)
M = {"rel": load_checkpoint(KeypointModel(backbone_name=BACKBONE_NAME), a.rel).eval().cuda(),
     "s1": load_checkpoint(KeypointModel(backbone_name=DINOV3_CONVNEXT_BASE), a.s1).eval().cuda()}


def load(r):
    try: return r, PRE(Image.open(r["path"]).convert("RGB"))
    except Exception as e: return r, repr(e)


t0 = time.time(); n = 0
with ThreadPoolExecutor(8) as ex, open(out, "a") as f:
    for i in range(0, len(todo), 32):
        for r, t in ex.map(load, todo[i:i + 32]):
            if isinstance(t, str): print("SKIP", r["key"], t, flush=True); continue
            x = t[None].cuda(); rec = {"key": r["key"]}
            with torch.no_grad():
                for k, m in M.items():
                    h = m(x).float()[0, 0]; assert torch.isfinite(h).all(), r["key"]
                    rec[k] = peaks(h.cpu().numpy())
            f.write(json.dumps(rec) + "\n"); n += 1
        f.flush()
        if i % 320 == 0: print(n, f"{(time.time() - t0) / max(n, 1):.2f} s/pano", flush=True)
print("DONE", n)
