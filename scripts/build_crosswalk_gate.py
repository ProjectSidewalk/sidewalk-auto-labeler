"""Build the Crosswalk send gate for a results file (GPU step): crosswalk_gate.json beside it.

For every pano with a Crosswalk candidate (a stored Crosswalk detection at or above the
type's operating point, 0.23; --min-confidence lowers it), run the rule's segmenter
(crosswalk_gate.SEGMENTER: Mask2Former swin-large Mapillary Vistas at a pinned revision, six
90-degree views pitched -30 degrees, 1024 x 1024) and measure each candidate's distance to
the nearest crosswalk pixel in the pano frame. crosswalk_gate.build_gate turns those
distances into per-detection verdicts, bound to the results file's sha256 and byte length.
send_to_ps.py refuses a Crosswalk send without it.

Pixels come from --store (a local pano store, `<id[:2]>/<id>.jpg` or `<id>.jpg`) when the
pano is there, otherwise from the run's own imagery source (sources.get_source(...).fetch_pano,
the call main.py makes; Mapillary reads MAPILLARY_ACCESS_TOKEN from the environment or
./.env). --no-fetch uses the store only. A retryable fetch failure (status `failure`, or
an exception) is retried --fetch-retries times with backoff; a deterministic skip (gone, not
a 360 pano) is not. A pano still without pixels is listed in the gate file's `no_pixels` with
the reason, its detections are dropped, and send_to_ps.py refuses the gate unless
--drop-ungated is given. The run ends by saying how many panos and sendable labels it could
not gate. A pano without pixels is never reused from the cache, so a re-run (with fetching
allowed, or a completed --store) tries every one again. Pixels are not kept.

The gate file records the software and device the distances came from (`environments`), and
is tracked in git beside the run's submission records.

Resumable: each pano's measurement is appended to `<gate file>.cache.jsonl` as it finishes;
a re-run reuses every cached pano that was measured and whose candidate points and rule
identity match, so a pure append to the results file (a gap fill) only measures the new panos,
and the panos already judged keep their verdicts (which is what lets a started campaign resume
under the rebuilt gate; see send_to_ps.check_send_gate_on_resume).

A store file that is not the whole panorama (store_frame.py, #238) or does not decode is never
measured: the pano is fetched, or listed in `no_pixels`. Each cache entry records where its pixels
came from (`pixels`: store or source, `native_size` for a store file), and a rebuild reuses it
whatever the store holds by then. An entry cached before that was recorded is measured again, once,
if the pano's recorded size is one those files occur at (16384x8192 or 13312x6656, so every
full-size GSV pano, or 3328x1664); without pixels it becomes `no_pixels`. Entries on the lines a started, gated
campaign is bound to are kept instead, a test server's campaign included; the log names the
endpoints, and --remeasure-despite ENDPOINT gives one up. The gate file counts all of this in
`pixel_origins` (and `remeasured_despite`).

Usage (GPU; klone `sal` env, or any CUDA box):

    python scripts/build_crosswalk_gate.py runs/rio_linda_crosswalk
    python scripts/build_crosswalk_gate.py runs/juneau_crosswalk/results.jsonl --store /path/to/store --no-fetch

Torch and transformers are imported only inside Segmenter, so the helpers here import
without them.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import crosswalk_gate as cg  # noqa: E402
from store_frame import can_be_wrong_frame, is_wrong_frame  # noqa: E402

VIEW = cg.SEGMENTER['views']['size']
PITCH = cg.SEGMENTER['views']['pitch']
FOV = cg.SEGMENTER['views']['fov']
YAWS = cg.SEGMENTER['views']['yaws']
SOURCE_W = cg.SEGMENTER['source_w']
GW, GH = cg.SEGMENTER['grid']
CLASS_IDS = tuple(sorted(cg.SEGMENTER['classes']))


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def view_maps(yaw_deg):
    """Pano-normalized (X, Y) of every pixel centre of one view, each (VIEW, VIEW): a
    gnomonic, roll-free view at yaw_deg pitched PITCH (RampNet equirect_tiling's math)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(PITCH)
    cp = math.cos(pitch)
    f = np.array([cp * math.sin(yaw), math.sin(pitch), cp * math.cos(yaw)])
    r = np.cross([0.0, 1.0, 0.0], f)
    r /= np.linalg.norm(r)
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


def render(src, X, Y):
    """Nearest-neighbour sample of an (H, W, 3) pano array at normalized (X, Y)."""
    sh, sw = src.shape[:2]
    sx = np.clip((X * sw).astype(np.int64), 0, sw - 1)
    sy = np.clip((Y * sh).astype(np.int64), 0, sh - 1)
    return Image.fromarray(src[sy, sx])


def mask_distance(mask, x, y, max_d=cg.MAX_DISTANCE):
    """Distance in normalized (x, y) from (x, y) to the nearest True pixel centre of a
    (GH, GW) pano-frame mask, x wrapped at the seam; None when none lies within max_d.

        >>> m = np.zeros((GH, GW), bool); m[512, 0] = True
        >>> mask_distance(m, 1.0 - 0.5 / GW, 512.5 / GH)    # across the seam: one pixel
        0.00049
    """
    gh, gw = mask.shape
    px, py = int(x * gw) % gw, min(gh - 1, int(y * gh))
    rx, ry = int(math.ceil(max_d * gw)) + 1, int(math.ceil(max_d * gh)) + 1
    cols = np.arange(px - rx, px + rx + 1) % gw
    rows = np.arange(max(0, py - ry), min(gh, py + ry + 1))
    win = mask[np.ix_(rows, cols)]
    if not win.any():
        return None
    yy, xx = np.nonzero(win)
    gx = (cols[xx] + 0.5) / gw
    gy = (rows[yy] + 0.5) / gh
    dx = np.abs(gx - x)
    dx = np.minimum(dx, 1 - dx)
    d = float(np.sqrt(dx ** 2 + (gy - y) ** 2).min())
    return round(d, 5) if d <= max_d else None


class Segmenter:
    """The rule's segmenter at its pinned revision, fp16 on CUDA (as the rule was frozen)."""

    def __init__(self, checkpoint=None):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        if not torch.cuda.is_available():
            raise SystemExit('the gate is built on a CUDA GPU (fp16, as the rule was frozen)')
        self.torch = torch
        # A local snapshot directory (an offline HF cache without refs/main) is named by its
        # commit; otherwise the hub id is loaded at the pinned revision.
        path, kw = ((checkpoint, {}) if checkpoint else
                    (cg.SEGMENTER_ID, {'revision': cg.SEGMENTER_REVISION}))
        self.processor = AutoImageProcessor.from_pretrained(path, **kw)
        self.processor.size = {'height': VIEW, 'width': VIEW}
        self.model = (Mask2FormerForUniversalSegmentation.from_pretrained(path, **kw)
                      .eval().half().to('cuda'))
        self.revision = getattr(self.model.config, '_commit_hash', None)
        if not self.revision and checkpoint:
            self.revision = Path(checkpoint).name
        import transformers
        self.environment = {'torch': torch.__version__, 'transformers': transformers.__version__,
                            'cuda': torch.version.cuda, 'device': torch.cuda.get_device_name(0),
                            'dtype': 'float16'}
        if self.revision != cg.SEGMENTER_REVISION:
            raise SystemExit(f'segmenter revision {self.revision!r} is not the rule\'s '
                             f'{cg.SEGMENTER_REVISION!r} (crosswalk_gate.SEGMENTER_REVISION)')
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        for cid, name in cg.SEGMENTER['classes'].items():
            if id2label.get(cid) != name:
                raise SystemExit(f'class {cid} is {id2label.get(cid)!r}, expected {name!r}')

    def segment(self, image):
        """(VIEW, VIEW) int64 class map of one view image."""
        torch = self.torch
        inputs = self.processor(images=image, return_tensors='pt')
        inputs = {k: (v.to('cuda').half() if v.is_floating_point() else v.to('cuda'))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model(**inputs)
        mask_probs = out.masks_queries_logits.float().sigmoid()
        class_probs = out.class_queries_logits.float().softmax(-1)[..., :-1]
        semantic = torch.einsum('bqc,bqhw->bchw', class_probs, mask_probs)[0]
        seg = semantic.argmax(0)
        seg = torch.nn.functional.interpolate(seg[None, None].float(), size=(VIEW, VIEW),
                                              mode='nearest')[0, 0]
        return seg.to(torch.int64).cpu().numpy()

    def crosswalk_mask(self, image, maps):
        """(GH, GW) bool pano-frame mask of the crosswalk classes, OR over the six views."""
        im = image.convert('RGB')
        if im.width > SOURCE_W:
            im = im.resize((SOURCE_W, SOURCE_W // 2), Image.BILINEAR)
        src = np.asarray(im)
        xw = np.zeros((GH, GW), bool)
        for yaw in YAWS:
            X, Y = maps[yaw]
            sel = np.isin(self.segment(render(src, X, Y)), CLASS_IDS)
            gx = (X * GW).astype(np.int64) % GW
            gy = (Y * GH).astype(np.int64)
            xw[gy[sel], gx[sel]] = True
        return xw


def store_file(store, pano_id):
    """The pano's JPEG path in a local store (sharded or flat layout), or None."""
    if store is None:
        return None
    for p in (Path(store) / pano_id[:2] / f'{pano_id}.jpg', Path(store) / f'{pano_id}.jpg'):
        if p.is_file():
            return p
    return None


def store_image(store, pano):
    """(image, native size, None) from a local store, or (None, None, why it cannot be used):
    no file, one that is not the whole panorama (#238), or one that does not decode. The pano is
    then fetched instead. One open per pano; the frame check reads the header only."""
    p = store_file(store, pano['panorama_id'])
    if p is None:
        return None, None, 'not in --store'
    try:
        with Image.open(p) as im:
            native = im.size
            if is_wrong_frame(native, recorded_size(pano)):
                return None, None, 'wrong frame in --store'
            im.draft('RGB', (SOURCE_W, SOURCE_W // 2))
            im.load()
            return im, native, None
    except OSError:      # UnidentifiedImageError included
        return None, None, 'unreadable in --store'


def recorded_size(pano):
    return pano.get('width'), pano.get('height')


def unknown_origin(entry, pano):
    """Whether a cached measurement may have been made on a wrong-frame store file (#238): it was
    cached before entries recorded their pixels' origin, and the pano's recorded size is one such
    files occur at. What the store holds now cannot clear it."""
    return 'pixels' not in entry and can_be_wrong_frame(recorded_size(pano))


def keeps(entry):
    """{detection index: keep?} of a cache entry, under the rule."""
    return {str(i): cg.verdict(entry['seg_dist'].get(str(i)), entry.get('no_pixels'))
            for i, _, _ in entry['points']}


def source_name(pano):
    """The sources/ module for a pano block (legacy GSV records store streetlevel's string)."""
    src = pano.get('source')
    return src if src in ('mapillary', 'panoramax') else 'gsv'


def fetch_with_retries(source, pano, retries, backoff):
    """(image or None, no_pixels reason or None, retryable). Retries a `failure` status or an
    exception up to `retries` times, sleeping backoff[k] (the last value repeats) between
    tries; a `skipped` status is deterministic and returned at once."""
    reason = None
    for attempt in range(retries + 1):
        try:
            got = source.fetch_pano(pano['panorama_id'], pano['lat'], pano['lng'])
        except Exception as e:   # a network or decode error: as retryable as a failure status
            got = {'status': 'failure', 'reason': f'{type(e).__name__}: {e}'}
        if got.get('status') == 'success':
            return got['image'], None, False
        reason = f"{got.get('status')}: {got.get('reason')}"
        if got.get('status') == 'skipped':
            return None, reason, False
        if attempt < retries:
            time.sleep(backoff[min(attempt, len(backoff) - 1)])
    return None, f'{reason} (after {retries + 1} tries)', True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('results', help='a run directory (its results.jsonl) or a results file')
    ap.add_argument('--store', help='local pano store read before fetching')
    ap.add_argument('--no-fetch', action='store_true',
                    help='never fetch from the imagery source; panos missing from --store '
                         'are recorded as no_pixels')
    ap.add_argument('--fetch-retries', type=int, default=3,
                    help='retries of a retryable fetch failure (default 3)')
    ap.add_argument('--fetch-backoff', type=float, nargs='+', default=[15.0, 60.0, 240.0],
                    help='seconds between retries (the last value repeats)')
    ap.add_argument('--min-confidence', type=float, default=None,
                    help='judge Crosswalk detections at or above this (default: the type\'s '
                         'operating point); a send may not reach below it')
    ap.add_argument('--checkpoint', help='local snapshot directory of the segmenter (offline '
                                         'cache); default: the hub id at the pinned revision')
    ap.add_argument('--remeasure-despite', action='append', default=[], metavar='ENDPOINT',
                    help='measure again the legacy entries this endpoint\'s started campaign is '
                         'bound to (repeatable; for a disposable campaign, e.g. a test server). '
                         'If a verdict changes that campaign cannot resume. Recorded in the gate '
                         'file; entries another endpoint is bound to are still kept')
    a = ap.parse_args(argv)

    results = Path(a.results)
    if results.is_dir():
        results = results / 'results.jsonl'
    if not results.is_file():
        raise SystemExit(f'{results}: no such results file')
    floor = cg.default_min_confidence() if a.min_confidence is None else a.min_confidence
    gate_path = cg.gate_path_for(results)
    cache_path = gate_path.with_name(gate_path.name + '.cache.jsonl')
    identity = cg.identity_sha256()

    with open(results, encoding='utf-8') as f:
        records = [json.loads(line) for line in f if line.strip()]
    try:
        campaigns = cg.started_campaigns(results)
    except ValueError as e:
        raise SystemExit(str(e))
    released = {e.rstrip('/') for e in a.remeasure_despite}
    if released - set(campaigns):
        raise SystemExit(f'--remeasure-despite {", ".join(sorted(released - set(campaigns)))}: no '
                         f'started, gated campaign there. The record has: '
                         f'{", ".join(sorted(campaigns)) or "none"}')

    def bound_panos(endpoints):
        n = max((campaigns[e] for e in endpoints), default=0)
        return {rec['pano']['panorama_id'] for rec in records[:n]}
    keeping = sorted(set(campaigns) - released)
    bound, given_up = bound_panos(keeping), bound_panos(released)
    todo, points, panos = [], {}, {}
    for rec in records:
        cands = cg.candidates(rec, floor)
        if cands:
            pid = rec['pano']['panorama_id']
            points[pid] = [[i, d['x_normalized'], d['y_normalized']] for i, d in cands]
            panos[pid] = rec['pano']
            todo.append(rec)

    cached = {}
    if cache_path.exists():
        with open(cache_path, encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    cached[e['pano_id']] = e

    def reusable(pano):
        pid = pano['panorama_id']
        e = cached.get(pid)
        # A pano without pixels is never reused: whether pixels can be had depends on the
        # store, --no-fetch and the source's mood, not on the pano, so every run tries again.
        if (e is None or e['points'] != points[pid] or e.get('no_pixels')
                or e.get('identity') != identity):
            return False
        # The entry's own origin decides, never the store's present state (#238). Store pixels
        # are checked before they are measured, so the size test is only a guard.
        if e.get('pixels') == 'store':
            return not is_wrong_frame(e['native_size'], recorded_size(pano))
        # An unknown origin is measured again, once, unless a started campaign is bound to the
        # verdict (PS already holds labels sent under it) and was not named in
        # --remeasure-despite.
        return pid in bound or not unknown_origin(e, pano)
    todo = [rec for rec in todo if not reusable(rec['pano'])]
    legacy = {pid for pid, e in cached.items() if pid in panos and e['points'] == points[pid]
              and not e.get('no_pixels') and e.get('identity') == identity
              and unknown_origin(e, panos[pid])}
    if legacy - bound:
        log(f'{len(legacy - bound)} cached measurement(s) do not say where their pixels came from '
            f'and may be of a store file that is not the whole panorama (#238): measuring them '
            f'again, once')
    if legacy & bound:
        log(f'{len(legacy & bound)} such measurement(s) KEPT, unverified: bound by '
            f'{", ".join(f"{e} ({campaigns[e]} line(s))" for e in keeping)}. If every one of those '
            f'campaigns is disposable (a test server), pass --remeasure-despite <endpoint> for each '
            f'before sending anywhere else')
    replacing = (legacy & given_up) - bound
    if replacing:
        log(f'WARNING: measuring again {len(replacing)} pano(s) whose verdicts the started '
            f'campaign(s) at {", ".join(sorted(released))} are bound to. If any verdict changes, '
            f'those campaigns cannot resume, and labels already sent there stay as they are')
    log(f'{results}: {len(points)} panos with Crosswalk candidates at >= {floor}; '
        f'{len(points) - len(todo)} cached, {len(todo)} to measure')

    if todo:
        from dotenv import load_dotenv
        load_dotenv()
        from sources import get_source
        prepared = set()
        seg = Segmenter(a.checkpoint)
        maps = {yaw: view_maps(yaw) for yaw in YAWS}
        status = {}
        with open(cache_path, 'a', encoding='utf-8', newline='\n') as cache:
            for k, rec in enumerate(todo, 1):
                pano = rec['pano']
                pid = pano['panorama_id']
                t0 = time.time()
                image, native, unusable = store_image(a.store, pano)
                pixels, no_pixels, retryable = 'store', None, False
                if image is None and a.no_fetch:
                    no_pixels = f'{unusable} (--no-fetch)'
                elif image is None:
                    pixels = 'source'
                    name = source_name(pano)
                    source = get_source(name)
                    if name not in prepared:
                        source.prepare()
                        prepared.add(name)
                    image, no_pixels, retryable = fetch_with_retries(
                        source, pano, a.fetch_retries, a.fetch_backoff)
                if no_pixels and pid in legacy:
                    no_pixels = (f'legacy measurement of unknown pixel origin, and no pixels to '
                                 f'measure it again: {no_pixels}')
                old = cached.get(pid) or {}
                entry = {'pano_id': pid, 'points': points[pid], 'identity': identity,
                         'pixels': None if image is None else pixels,
                         'native_size': None if native is None else list(native),
                         'revision': seg.revision, 'environment': seg.environment,
                         'no_pixels': no_pixels, 'retryable': retryable, 'seg_dist': {}}
                if image is not None:
                    xw = seg.crosswalk_mask(image, maps)
                    entry['seg_dist'] = {str(i): mask_distance(xw, x, y) for i, x, y in points[pid]}
                # What --remeasure-despite gave up, carried along so that no later rebuild loses it.
                if pid in replacing:
                    entry['replaced'] = {'endpoints': sorted(released), 'keep': keeps(old)}
                elif 'replaced' in old and (old['points'], old['identity']) == (points[pid], identity):
                    entry['replaced'] = old['replaced']
                kind = 'measured' if image is not None else 'retryable' if retryable else 'no_pixels'
                status[kind] = status.get(kind, 0) + 1
                cache.write(json.dumps(entry) + '\n')
                cache.flush()
                cached[pid] = entry
                if k % 25 == 0 or k == len(todo):
                    log(f'[{k}/{len(todo)}] {pid} {time.time() - t0:.2f} s; {status}')

    distances = {pid: {'no_pixels': cached[pid].get('no_pixels'),
                       'seg_dist': {int(i): d for i, d in cached[pid]['seg_dist'].items()}}
                 for pid in points}
    envs = {}
    for pid in points:
        key = json.dumps(cached[pid].get('environment'), sort_keys=True)
        envs[key] = envs.get(key, 0) + 1
    environments = [dict(json.loads(k) or {}, panos=n) for k, n in sorted(envs.items())]
    origins = {}
    for pid, pano in panos.items():
        e = cached[pid]
        if not e.get('no_pixels'):
            origin = e.get('pixels') or ('legacy_kept_started' if unknown_origin(e, pano)
                                         else 'legacy')
            origins[origin] = origins.get(origin, 0) + 1
    doc = cg.build_gate(results, records, distances, floor, cg.SEGMENTER_REVISION, environments,
                        origins)
    replaced = [cached[pid] for pid in panos if 'replaced' in cached[pid]]
    if replaced:
        changed = sum(k != e['replaced']['keep'][i] for e in replaced for i, k in keeps(e).items())
        doc['remeasured_despite'] = {
            'endpoints': sorted({x for e in replaced for x in e['replaced']['endpoints']}),
            'panos': len(replaced), 'verdicts_changed': changed}
        log(f'WARNING: {len(replaced)} pano(s) were measured again despite the campaign(s) at '
            f'{", ".join(doc["remeasured_despite"]["endpoints"])}: {changed} verdict(s) changed '
            f'(recorded in the gate file)')
    cg.write_gate(gate_path, doc)
    log(f'wrote {gate_path}: {json.dumps(doc["counts"])}')
    if doc['no_pixels']:
        transient = sum(1 for pid in doc['no_pixels'] if cached[pid].get('retryable'))
        log(f'NOT GATED: {len(doc["no_pixels"])} pano(s) without pixels ({transient} after '
            f'transient fetch failures, {len(doc["no_pixels"]) - transient} skipped by the source '
            f'or missing from --store), carrying {doc["counts"].get("sendable_no_pixels", 0)} '
            f'sendable Crosswalk label(s) at or above {floor}; their labels are dropped, and '
            f'send_to_ps.py refuses this gate unless --drop-ungated is given. A re-run tries '
            f'every one of them again (they are never reused from the cache), so retry before '
            f'the first send: {", ".join(list(doc["no_pixels"])[:5])}'
            f'{", ..." if len(doc["no_pixels"]) > 5 else ""}')
    return doc


if __name__ == '__main__':
    main()
