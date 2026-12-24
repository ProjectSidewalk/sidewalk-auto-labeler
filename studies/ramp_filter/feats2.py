"""Production crop (or a stored crop when x < 0) -> frozen DINOv3 ViT-L/16 features at 512 px: CLS, mean patch, central 4x4 mean.
Resumes by chunk of images. Usage: feats2.py --points CSV --out DIR --dav2 DIR --ckpt PTH --dino DIR --shard i --n N"""
import argparse, os, sys
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "analysis"))
import validator_score_258 as V
ap = argparse.ArgumentParser()
for k in "points out dav2 ckpt dino".split(): ap.add_argument("--" + k)
ap.add_argument("--shard", type=int); ap.add_argument("--n", type=int); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
from transformers import AutoModel
M = AutoModel.from_pretrained(a.dino, dtype=torch.float32).cuda().eval(); R = 1 + getattr(M.config, "num_register_tokens", 0)
sys.path.append(os.path.join(a.dav2, "metric_depth"))
from depth_anything_v2.dpt import DepthAnythingV2
D = DepthAnythingV2(**{**V.DAV2_CONFIG, "max_depth": V.MAX_DEPTH}); D.load_state_dict(torch.load(a.ckpt, map_location="cuda")); D.cuda().eval()
mu, sd = (torch.tensor(v).view(1, 3, 1, 1).cuda() for v in ([.485, .456, .406], [.229, .224, .225]))


def read(p):
    im = cv2.imread(p)
    if im is None: raise FileNotFoundError(p)
    return p, im


def crop(im, x, y):
    if x < 0: return im, 0.
    th, ph = V.get_perspective_center_params_from_equi_point(x * V.PANO_W, y * V.PANO_H, V.PANO_W, V.PANO_H)
    v = V.equirectangular_to_perspective(im, V.FOV, th, ph, V.PANO_W // 4, V.PANO_W // 4)
    d = D.infer_image(v)[v.shape[0] // 2, v.shape[1] // 2]; x0, y0, x1, y1, _ = V.crop_box(d, *v.shape[:2]); return v[y0:y1, x0:x1], float(d)


@torch.no_grad()
def feats(cs):
    b = np.stack([cv2.resize(cv2.resize(c, (640, 640), interpolation=cv2.INTER_CUBIC), (512, 512), interpolation=cv2.INTER_AREA)[..., ::-1] for c in cs])
    b = (torch.from_numpy(b.copy()).cuda().permute(0, 3, 1, 2).float() / 255 - mu) / sd
    with torch.autocast("cuda", dtype=torch.bfloat16): h = M(pixel_values=b).last_hidden_state.float()
    p = h[:, R:]; assert p.shape[1] == 1024, p.shape; g = p.view(len(cs), 32, 32, -1)
    return torch.cat([h[:, 0], p.mean(1), g[:, 14:18, 14:18].mean((1, 2))], 1).half().cpu().numpy()


pts = pd.read_csv(a.points); by = {k: g for k, g in pts.groupby("path")}; paths = sorted(by)[a.shard::a.n]
C = 128
with ThreadPoolExecutor(7) as ex:
    for i in range(0, len(paths), C):
        o = f"{a.out}/{a.shard:02d}_{i:06d}.npz"
        if os.path.exists(o): continue
        U, F, Z, buf = [], [], [], []
        for j in range(i, min(i + C, len(paths)), 14):
            for p, im in ex.map(read, paths[j:min(j + 14, i + C)]):
                g = by[p]
                if g.x.iloc[0] >= 0: im = cv2.resize(im, (V.PANO_W, V.PANO_H), interpolation=cv2.INTER_LINEAR)
                for u, x, y in zip(g.uid, g.x, g.y):
                    c, d = crop(im, x, y); U.append(u); Z.append(d); buf.append(c)
                    if len(buf) == 16: F.append(feats(buf)); buf = []
        if buf: F.append(feats(buf))
        np.savez(o + ".tmp.npz", uid=np.array(U), f=np.concatenate(F), depth=np.array(Z)); os.replace(o + ".tmp.npz", o); print(i, len(paths), len(U), flush=True)
print("DONE", len(paths))
