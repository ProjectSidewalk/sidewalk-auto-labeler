"""Cut the production validator's crop (sidewalk-ai-api main.py, via RampNet's validator_score_258.py) at each point,
and one crop twice as wide. Points are in the rig frame, as detections are, so no tilt correction.

--points: CSV uid,path,x,y (normalized). Writes <out>/<shard>.tar holding <uid>.jpg and <uid>.wide.jpg (':' -> '_'),
plus <out>/<shard>.jsonl with depth and crop size. A finished shard is skipped; an unfinished one restarts.
"""
import argparse, csv, io, json, os, sys, tarfile, types
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, torch
sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "analysis"))
import validator_score_258 as V

ap = argparse.ArgumentParser(); ap.add_argument("--points"); ap.add_argument("--out"); ap.add_argument("--dav2"); ap.add_argument("--ckpt")
ap.add_argument("--shard", type=int); ap.add_argument("--n", type=int); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); stem = f"{a.out}/{a.shard:02d}"
if os.path.exists(stem + ".jsonl"): sys.exit(print("already done"))
by = {}
for r in csv.DictReader(open(a.points)): by.setdefault(r["path"], []).append(r)
paths = sorted(by)[a.shard::a.n]
sys.path.append(os.path.join(a.dav2, "metric_depth"))
from depth_anything_v2.dpt import DepthAnythingV2
D = DepthAnythingV2(**{**V.DAV2_CONFIG, "max_depth": V.MAX_DEPTH}); D.load_state_dict(torch.load(a.ckpt, map_location="cuda")); D.cuda().eval()


def read(p):
    im = cv2.imread(p)
    return p, None if im is None else cv2.resize(im, (V.PANO_W, V.PANO_H), interpolation=cv2.INTER_LINEAR)


def cut(persp, half):
    c = persp.shape[0] // 2
    s, e = max(0, c - half), min(persp.shape[0], c + half)
    c = cv2.resize(persp[s:e, s:e], (640, 640), interpolation=cv2.INTER_CUBIC if e - s < 640 else cv2.INTER_AREA)
    return cv2.imencode(".jpg", c, [1, 92])[1].tobytes()


log = []
with tarfile.open(stem + ".tar.tmp", "w") as tar, ThreadPoolExecutor(6) as ex:
    for i in range(0, len(paths), 12):
        for p, im in ex.map(read, paths[i:i + 12]):
            if im is None: print("SKIP", p, flush=True); continue
            for r in by[p]:
                x, y = float(r["x"]), float(r["y"])
                th, ph = V.get_perspective_center_params_from_equi_point(x * V.PANO_W, y * V.PANO_H, V.PANO_W, V.PANO_H)
                v = V.equirectangular_to_perspective(im, V.FOV, th, ph, V.PANO_W // 4, V.PANO_W // 4)
                d = float(D.infer_image(v)[v.shape[0] // 2, v.shape[1] // 2]); half = max(int(V.CROP_K / d), 16)
                for suffix, h in ((".jpg", half), (".wide.jpg", half * 2)):
                    b = cut(v, h); t = tarfile.TarInfo(r["uid"].replace(":", "_") + suffix); t.size = len(b); tar.addfile(t, io.BytesIO(b))
                log.append(json.dumps(dict(uid=r["uid"], depth=round(d, 3), half=half)))
        if i % 240 == 0: print(i, len(paths), flush=True)
os.replace(stem + ".tar.tmp", stem + ".tar"); open(stem + ".jsonl", "w").write("\n".join(log) + "\n"); print("DONE", len(log))
