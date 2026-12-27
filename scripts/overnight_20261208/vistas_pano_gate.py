"""E1 (overnight 2026-12-08): our own Vistas segmenter as a crosswalk gate, any imagery source.

Runs `facebook/mask2former-swin-large-mapillary-vistas-semantic` (the RampNet Phase 0 probe's checkpoint,
RampNet `scripts/analysis/crosswalk_phase0_274/vistas_crosswalk_probe.py`) on the same 1024 parity rig:
6 yaws, 90x90 deg views pitched -30 deg, 1024x1024, source capped at 4096 px wide. Unlike the probe, which
keeps component centroids, this script projects every view pixel of the crosswalk classes (8 "Crosswalk -
Plain", 23 "Lane Marking - Crosswalk") back into a pano-frame mask (2048x1024, OR over views), so a query
point's distance to the nearest crosswalk pixel can be measured exactly as the Mapillary-polygon gate is:
Euclidean in normalized pano coordinates (x/W, y/H), with x wrapped at the seam.

Per pano it writes <out>/panos/<pano_id>.json with
  - each query point's distance to the nearest crosswalk pixel (None when > MAX_D), and whether the point
    lies on a Vistas sidewalk or ego-vehicle/car-mount pixel;
  - the crosswalk mask's 8-connected components in the pano frame (seam-merged): centroid, bbox, area,
    plus the view-pixel count, for propose-then-verify (E3);
and <masks>/<pano_id>.npz with the packed 2048x1024 crosswalk and coverage masks (reuse without the GPU).

Resumable (a pano with a JSON is skipped). Query points come from a CSV with columns
pano_id,point_id,x,y (normalized). Images: <store>/<pano_id[:2]>/<pano_id>.jpg.

Usage (labeler `sal` env on klone, GPU node):
  python vistas_pano_gate.py --points points.csv --store <dir> --out <dir> --masks <dir>

Mapillary panos not yet in the store can be fetched on the way (day 2, 2026-12-08): `--fetch-mapillary <repo>`
imports the labeler's own `sources.mapillary` from <repo> (Graph metadata, then the signed original, resized to
the detector's 4096x2048 exactly as main.py does) and saves it to the store as JPEG q95, downloading
ahead of the GPU (`--fetch-threads`, default 1, each at most one Graph call per second). The token is read from `--env` (MAPILLARY_ACCESS_TOKEN=...) into this process only and is
never printed. The segmentation and the per-point measurements are unchanged.

GSV panos (2026-12-08, St. Louis / Teaneck test): `--fetch-gsv <repo>` does the same with the labeler's GSV path
(sources.gsv metadata, panorama.fetch_panorama -> 4096x2048). Segmentation and measurements unchanged.
NOT USED for any reported number: that test's Amendment 2 replaced this path with the merged
scripts/build_crosswalk_gate.py (docs/crosswalk_gsv_test_20261208/PREREGISTRATION.md).
"""
import argparse
import csv
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
from PIL import Image

CHECKPOINT = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
XW_IDS = (8, 23)
XW_NAMES = {8: "Crosswalk - Plain", 23: "Lane Marking - Crosswalk"}
EXTRA_NAMES = {"sidewalk": ("Sidewalk",), "ego": ("Ego Vehicle", "Car Mount")}
SOURCE_W = 4096
VIEW = 1024
YAWS = [i * 60.0 for i in range(6)]
PITCH, FOV = -30.0, 90.0
GW, GH = 2048, 1024          # pano-frame mask grid
MAX_D = 0.05                 # distances beyond this are reported as None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def view_maps(yaw_deg):
    """For one view: pano-normalized (X, Y) of every view pixel centre, shape (VIEW, VIEW) each.
    Same math as RampNet equirect_tiling.equirect_to_perspective (gnomonic, roll-free)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(PITCH)
    cp = math.cos(pitch)
    f = np.array([cp * math.sin(yaw), math.sin(pitch), cp * math.cos(yaw)])
    r = np.cross([0.0, 1.0, 0.0], f); r /= np.linalg.norm(r)
    up = np.cross(f, r)
    t = math.tan(math.radians(FOV) / 2.0)
    uu = ((np.arange(VIEW) + 0.5) / VIEW * 2.0 - 1.0) * t
    vv = (1.0 - (np.arange(VIEW) + 0.5) / VIEW * 2.0) * t
    a, b = uu[None, :], vv[:, None]
    d = [f[i] + a * r[i] + b * up[i] for i in range(3)]
    n = np.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    lon = np.arctan2(d[0] / n, d[2] / n)
    lat = np.arcsin(np.clip(d[1] / n, -1, 1))
    X = (lon / (2 * math.pi) + 0.5) % 1.0
    Y = np.clip(0.5 - lat / math.pi, 0.0, 1.0 - 1e-9)
    return X, Y


class Segmenter:
    def __init__(self, path=CHECKPOINT):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(path)
        self.processor.size = {"height": VIEW, "width": VIEW}
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(path).eval().half().to("cuda")
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        for cid, name in XW_NAMES.items():
            if id2label.get(cid) != name:
                raise RuntimeError(f"class {cid} is {id2label.get(cid)!r}, expected {name!r}")
        self.extra = {k: [i for i, n in id2label.items() if n in names] for k, names in EXTRA_NAMES.items()}
        self.revision = getattr(self.model.config, "_commit_hash", None) or os.path.basename(os.path.normpath(path))
        log("extra classes", self.extra, "revision", self.revision)

    def seg(self, image):
        torch = self.torch
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: (v.to("cuda").half() if v.is_floating_point() else v.to("cuda")) for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        mask_probs = out.masks_queries_logits.float().sigmoid()
        class_probs = out.class_queries_logits.float().softmax(-1)[..., :-1]
        semantic = torch.einsum("bqc,bqhw->bchw", class_probs, mask_probs)[0]
        seg = semantic.argmax(0)
        seg = torch.nn.functional.interpolate(seg[None, None].float(), size=(VIEW, VIEW), mode="nearest")[0, 0]
        return seg.to(torch.int64).cpu().numpy()


def load_pano(path):
    im = Image.open(path)
    im.draft("RGB", (SOURCE_W, SOURCE_W // 2))
    im = im.convert("RGB")
    if im.width > SOURCE_W:
        im = im.resize((SOURCE_W, SOURCE_W // 2), Image.BILINEAR)
    return im


def render(src, X, Y):
    sh, sw = src.shape[:2]
    sx = np.clip((X * sw).astype(np.int64), 0, sw - 1)
    sy = np.clip((Y * sh).astype(np.int64), 0, sh - 1)
    return Image.fromarray(src[sy, sx])


def components(mask):
    """8-connected components of the pano mask, merged across the x seam."""
    from scipy import ndimage
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n == 0:
        return []
    parent = list(range(n + 1))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for yy in range(GH):
        a, b = lab[yy, 0], lab[yy, GW - 1]
        if a and b:
            parent[find(a)] = find(b)
    ys, xs = np.nonzero(lab)
    roots = np.array([find(v) for v in range(n + 1)])[lab[ys, xs]]
    out = []
    for rt in np.unique(roots):
        sel = roots == rt
        cx, cy = (xs[sel] + 0.5) / GW, (ys[sel] + 0.5) / GH
        ang = cx * 2 * math.pi
        mx = (math.atan2(np.sin(ang).mean(), np.cos(ang).mean()) / (2 * math.pi)) % 1.0
        out.append({"x": round(mx, 5), "y": round(float(cy.mean()), 5), "area": int(sel.sum()),
                    "ymin": round(float(cy.min()), 4), "ymax": round(float(cy.max()), 4),
                    "x_span": round(float(min(1.0, (np.ptp(cx) if np.ptp(cx) < 0.5 else 1 - np.ptp(cx)))), 4)})
    return out


def point_dist(mask, x, y):
    """Distance in normalized (x/W, y/H) units from (x, y) to the nearest mask pixel centre, x wrapped."""
    px, py = int(x * GW) % GW, min(GH - 1, int(y * GH))
    rx, ry = int(math.ceil(MAX_D * GW)) + 1, int(math.ceil(MAX_D * GH)) + 1
    cols = np.arange(px - rx, px + rx + 1) % GW
    rows = np.arange(max(0, py - ry), min(GH, py + ry + 1))
    win = mask[np.ix_(rows, cols)]
    if not win.any():
        return None
    yy, xx = np.nonzero(win)
    gx = (cols[xx] + 0.5) / GW
    gy = (rows[yy] + 0.5) / GH
    dx = np.abs(gx - x); dx = np.minimum(dx, 1 - dx)
    d = float(np.sqrt(dx ** 2 + (gy - y) ** 2).min())
    return round(d, 5) if d <= MAX_D else None


def mapillary_fetcher(repo, env_path, store):
    """Returns fetch(pid) -> status string; saves <store>/<pid[:2]>/<pid>.jpg (4096x2048, JPEG q95)."""
    import re
    import sys
    sys.path.insert(0, os.path.abspath(repo))
    for line in open(env_path, encoding="utf-8"):
        m = re.match(r"\s*MAPILLARY_ACCESS_TOKEN\s*=\s*(.+)", line)
        if m:
            os.environ["MAPILLARY_ACCESS_TOKEN"] = m.group(1).strip().strip("\"'")
    if not os.environ.get("MAPILLARY_ACCESS_TOKEN"):
        raise SystemExit("no MAPILLARY_ACCESS_TOKEN in --env")
    from sources import mapillary as M

    def fetch(pid):
        path = os.path.join(store, pid[:2], pid + ".jpg")
        if os.path.exists(path):
            return "cached"
        t0 = time.time()
        meta, gone = M.fetch_image_metadata(pid)
        if gone:
            return "gone"
        if not meta or not meta.get("thumb_original_url"):
            return "no_metadata"
        image, _, detail = M._download_image(meta["thumb_original_url"])
        if image is None:
            return "download_failed"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        image.save(tmp, "JPEG", quality=95)
        os.replace(tmp, path)
        time.sleep(max(0.0, 1.0 - (time.time() - t0)))   # politeness: <= 1 Graph call/s per fetch thread
        return "fetched"
    return fetch


def gsv_fetcher(repo, store):
    """GSV counterpart of mapillary_fetcher (added 2026-12-08 for the St. Louis / Teaneck test): the labeler's own
    path, streetlevel metadata by id (sources.gsv.fetch_metadata_with_retry) then panorama.fetch_panorama, which
    returns the detector's 4096x2048 image exactly as main.py feeds it. Saved as JPEG q95. No token needed."""
    import sys
    sys.path.insert(0, os.path.abspath(repo))
    from sources import gsv as G
    from panorama import fetch_panorama

    def fetch(pid):
        path = os.path.join(store, pid[:2], pid + ".jpg")
        if os.path.exists(path):
            return "cached"
        meta, _ = G.fetch_metadata_with_retry(pid)
        if meta is None:
            return "no_metadata"
        image = fetch_panorama(meta)
        if image is None:
            return "download_failed"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        image.save(tmp, "JPEG", quality=95)
        os.replace(tmp, path)
        return "fetched"
    return fetch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", default=CHECKPOINT,
                    help="HF id or a local snapshot dir (an offline cache without refs/main needs the dir)")
    ap.add_argument("--fetch-mapillary", metavar="REPO", help="fetch missing panos with <repo>/sources/mapillary.py")
    ap.add_argument("--fetch-gsv", metavar="REPO", help="fetch missing GSV panos with <repo>'s sources.gsv (superseded; not used for any reported number)")
    ap.add_argument("--env", help="file holding MAPILLARY_ACCESS_TOKEN= (with --fetch-mapillary)")
    ap.add_argument("--shard", default="0/1", help="i/n: run only panos whose sorted index %% n == i")
    ap.add_argument("--fetch-only", action="store_true", help="fetch into the store, no GPU (light I/O)")
    ap.add_argument("--fetch-threads", type=int, default=1, help="concurrent fetches (each <= 1 Graph call/s)")
    a = ap.parse_args()
    pts = defaultdict(list)
    for r in csv.DictReader(open(a.points, encoding="utf-8")):
        pts[r["pano_id"]].append((r["point_id"], float(r["x"]), float(r["y"])))
    os.makedirs(os.path.join(a.out, "panos"), exist_ok=True)
    os.makedirs(a.masks, exist_ok=True)
    si, sn = (int(v) for v in a.shard.split("/"))
    todo = [p for k, p in enumerate(sorted(pts)) if k % sn == si
            and not os.path.exists(os.path.join(a.out, "panos", p + ".json"))]
    if a.limit:
        todo = todo[:a.limit]
    log(f"{len(pts)} panos with points, shard {si}/{sn}: {len(todo)} to run")
    if not todo:
        return
    futures, fetch_status = {}, defaultdict(int)
    if a.fetch_mapillary and a.fetch_gsv:
        raise SystemExit("--fetch-mapillary and --fetch-gsv are exclusive")
    if a.fetch_mapillary or a.fetch_gsv:
        from concurrent.futures import ThreadPoolExecutor
        fetch = (mapillary_fetcher(a.fetch_mapillary, a.env, a.store) if a.fetch_mapillary
                 else gsv_fetcher(a.fetch_gsv, a.store))
        pool = ThreadPoolExecutor(a.fetch_threads)
        futures = {pid: pool.submit(fetch, pid) for pid in todo}
        if a.fetch_only:
            for i, pid in enumerate(todo, 1):
                fetch_status[futures[pid].result()] += 1
                if i % 25 == 0 or i == len(todo):
                    log(f"fetched [{i}/{len(todo)}] {dict(fetch_status)}")
            return
    seg = Segmenter(a.checkpoint)
    json.dump({"checkpoint": CHECKPOINT, "revision": seg.revision, "views": {"yaws": YAWS, "pitch": PITCH,
               "fov": FOV, "size": VIEW}, "source_w": SOURCE_W, "grid": [GW, GH], "xw_ids": XW_IDS,
               "extra": seg.extra, "max_d": MAX_D},
              open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    maps = {yaw: view_maps(yaw) for yaw in YAWS}
    for i, pid in enumerate(todo, 1):
        if pid in futures:
            st = futures[pid].result()
            fetch_status[st] += 1
        t0 = time.time()
        path = os.path.join(a.store, pid[:2], pid + ".jpg")
        rec = {"pano_id": pid}
        if pid in futures:
            rec["fetch"] = st
        if not os.path.exists(path):
            rec["missing"] = True
        else:
            src = np.asarray(load_pano(path))
            xw = np.zeros((GH, GW), bool); cov = np.zeros((GH, GW), bool)
            extra = {k: np.zeros((GH, GW), bool) for k in seg.extra}
            for yaw in YAWS:
                X, Y = maps[yaw]
                s = seg.seg(render(src, X, Y))
                gx = (X * GW).astype(np.int64) % GW; gy = (Y * GH).astype(np.int64)
                cov[gy, gx] = True
                sel = np.isin(s, XW_IDS)
                xw[gy[sel], gx[sel]] = True
                for k, ids in seg.extra.items():
                    se = np.isin(s, ids)
                    extra[k][gy[se], gx[se]] = True
            np.savez_compressed(os.path.join(a.masks, pid + ".npz"), xw=np.packbits(xw), cov=np.packbits(cov),
                                shape=np.array([GH, GW]))
            rec["components"] = components(xw)
            rec["points"] = []
            for point_id, x, y in pts[pid]:
                px, py = int(x * GW) % GW, min(GH - 1, int(y * GH))
                rec["points"].append({"point_id": point_id, "x": x, "y": y, "xw_dist": point_dist(xw, x, y),
                                      "covered": bool(cov[py, px]),
                                      **{f"in_{k}": bool(m[py, px]) for k, m in extra.items()}})
            rec["seconds"] = round(time.time() - t0, 2)
        tmp = os.path.join(a.out, "panos", pid + ".json.tmp")
        json.dump(rec, open(tmp, "w"))
        os.replace(tmp, os.path.join(a.out, "panos", pid + ".json"))
        if i % 25 == 0 or i == len(todo):
            log(f"[{i}/{len(todo)}] {pid} {rec.get('seconds')} s, {len(rec.get('components', []))} components"
                + (f", fetch {dict(fetch_status)}" if futures else ""))


if __name__ == "__main__":
    main()
