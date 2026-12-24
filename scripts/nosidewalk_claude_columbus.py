"""Does the Sonnet 5.5 NoSidewalk teacher (#220, PR 230) hold up on Columbus, OH? Amendment A2.

docs/nosidewalk-claude-rural.md (amendment A2) holds the pre-registration and the results. A
STUDY, not production: Claude is a teacher, never part of the shipped pipeline (#220).

Truth is the Central Ohio Sidewalks inventory (MORPC, ``RegionalLayers/MapServer/3``), matched to
PS Columbus street sides by #221's join (``scripts/nosidewalk_columbus_inventory.py`` on branch
``220-nosidewalk-phase0``, its committed ``columbus/faces.csv``): STATUS S/MUP = present, X and WP
(worn path) = NoSidewalk. A side is absent when X/WP samples are the majority of its hits.

Everything that decides a score is reused, not reimplemented:

- the request, the batch path, the budget guard, the cache, the ledger and the answers export are
  ``nosidewalk_claude_rural``'s (run ``columbus``), hence PR 230's ``request_params('sonnet')``
  with P1 byte for byte;
- the parser, ``p_present``, q75 face pooling and ``absent()`` are ``nosidewalk_gemini``'s;
- the metric blocks, dev tau, non-inferiority, tau transfer and verdict are
  ``nosidewalk_claude_rural``'s, so the bars and margins are Laurens's;
- AUC, threshold, precision/recall and the stratified street bootstrap are
  ``nosidewalk_zeroshot``'s; pano selection is ``nosidewalk_zeroshot.select_panos`` and view
  specs ``nosidewalk_zeroshot.view_rows_for_pano`` (heading along the side's outward normal);
- the street split is ``nosidewalk_laurens.split_streets`` (#209: per stratum, seed 20261208,
  30% dev).

Views are rendered on recycle by ``scripts/nosidewalk_columbus_render.py`` (numpy + Pillow only:
the view geometry is vendored, and ``selftest`` proves it renders the same bytes).

Score direction: ``p_present`` is the model's probability that a sidewalk is PRESENT. NoSidewalk
(absent) is the positive class, so a LOWER score means absent, AUC is P(score_absent <
score_present), and a face or view is called absent when its score is <= tau.

Subcommands, in order::

    python scripts/nosidewalk_claude_columbus.py selftest            # vendored renderer == repo's
    python scripts/nosidewalk_claude_columbus.py build --panos <adminapi panos.json> \\
        --store-list <store_list.txt> --ns220 <worktree of 220-nosidewalk-phase0>
    # recycle: nosidewalk_columbus_render.py over render_jobs.csv; tar the views back
    python scripts/nosidewalk_claude_columbus.py register --render-log <render_log.csv>
    python scripts/nosidewalk_claude_columbus.py batch              # ANTHROPIC_API_KEY scoped
    python scripts/nosidewalk_claude_columbus.py score
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402

import geo  # noqa: E402
import nosidewalk_claude as nc  # noqa: E402
import nosidewalk_claude_rural as ncr  # noqa: E402
import nosidewalk_gemini as ng  # noqa: E402
import nosidewalk_zeroshot as nsz  # noqa: E402

CITY = 'columbus-oh'                  # face uids are columbus-oh:<edge>:<side> (per-city ids)
SERVER = 'https://sidewalk-columbus.cs.washington.edu'
OUT = ncr.DATA_DIR / 'columbus'
VIEWS = ncr.VIEWS_COLUMBUS            # D:/data/nosidewalk_zeroshot/views/columbus/views/*.jpg
NS220_COMMIT = '5598bab'              # #221's Columbus inventory join (faces.csv)
LAYER = 'https://maps2.columbus.gov/arcgis/rest/services/Schemas/RegionalLayers/MapServer/3'

# --- pre-registered constants (doc, amendment A2) ----------------------------------------------
SEED = 20261208                       # #209's split seed, also the A/P street draw
DEV_FRACTION = 0.30                   # #209
MAX_PANOS_PER_STREET = 3              # select_panos max_n (Seattle 5); more streets per view
MIN_PANOS_PER_STREET = 2              # q75 needs >= 2 observed views of a face
MIN_PANO_WIDTH = 4096                 # never upsample a pano to 4096 x 2048
N_STREETS_A = 145                     # concordant absent streets drawn (all D, W, M streets kept)
N_STREETS_P = 145                     # concordant present streets drawn
FULL_ABSENT_FRAC = 0.8                # absent share of a side's hits: >= 0.8 full, else partial
MIXED_LOW, MIXED_HIGH = 0.2, 0.8      # #221's mixed-side band
EDGE_BAND_MAX = 0.05                  # a pano with > 5% exact black in an edge band is dropped
# #221's join, reused for the per-view local truth
RADIUS_M, MAX_ANGLE_DEG, MIN_OFFSET_M = 25.0, 30.0, 2.0
LOCAL_OFFSETS_M = (-5.0, 0.0, 5.0)    # samples along the street around the pano's foot
LOCAL_MIN_HITS = 2
PRESENT, ABSENT = {'S', 'MUP'}, {'X', 'WP'}
SIDES = ('left', 'right')


def face_uid(edge_id, side):
    return f'{CITY}:{int(edge_id)}:{side}'


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- selftest ---------------------------------------------------------------------------------

def cmd_selftest(args):
    """The vendored renderer and image prep against the repo's own, on a synthetic 16384 x 8192
    pano and on a real local GSV pano if given: identical arrays and identical JPEG bytes."""
    import io
    from PIL import Image
    import nosidewalk_columbus_render as rr
    from panorama import normalize_image
    rng = np.random.default_rng(1)
    imgs = {'synthetic': Image.fromarray(rng.integers(0, 256, (8192 // 4, 16384 // 4, 3),
                                                      dtype=np.uint8)).resize((16384, 8192))}
    if args.pano:
        imgs['local'] = Image.open(args.pano).convert('RGB')
    specs = [('a', 0.0), ('b', 91.234), ('c', 271.5), ('d', 359.9)]
    for name, img in imgs.items():
        a = np.asarray(normalize_image(img))
        b = np.asarray(rr.normalize_image(img))
        assert (a == b).all(), f'{name}: image prep differs'
        va, vb = nsz.render_views(a, specs), rr.render_views(b, specs)
        for k in va:
            assert (va[k] == vb[k]).all(), f'{name}/{k}: views differ'
            ba, bb = io.BytesIO(), io.BytesIO()
            Image.fromarray(va[k]).save(ba, format='JPEG', quality=95)
            Image.fromarray(vb[k]).save(bb, format='JPEG', quality=95)
            assert ba.getvalue() == bb.getvalue(), f'{name}/{k}: JPEG bytes differ'
        print(f'{name}: prep, {len(specs)} views and their JPEG bytes identical')


# --- build --------------------------------------------------------------------------------------

def load_inventory(inv_dir):
    """{OBJECTID: (attributes, paths)} from #221's cached pages, each checked against the sha256
    #221 recorded when it fetched them."""
    meta = json.loads((inv_dir / 'fetch_meta.json').read_text(encoding='utf-8'))
    feats = {}
    for pg in meta['pages']:
        p = inv_dir / pg['file']
        if sha256_file(p) != pg['sha256']:
            sys.exit(f'{p}: sha256 differs from fetch_meta.json')
        for f in json.loads(p.read_text(encoding='utf-8'))['features']:
            feats[f['attributes']['OBJECTID']] = (f['attributes'],
                                                  (f.get('geometry') or {}).get('paths') or [])
    return meta, feats


class InventorySegments:
    """Every present/absent inventory line segment as lat/lng endpoint arrays plus STATUS."""

    def __init__(self, feats):
        rows, st = [], []
        for att, paths in feats:
            for path in paths:
                for (x0, y0), (x1, y1) in zip(path[:-1], path[1:]):
                    rows.append((y0, x0, y1, x1))
                    st.append(att['STATUS'])
        self.ll = np.array(rows, dtype=float)
        self.status = np.array(st)


class LocalInventory:
    """Inventory lines near one street, in that street's local frame, for #221's join rule."""

    def __init__(self, segs, geom, coords, pad_m=60.0):
        lats = [c[1] for c in coords]
        lngs = [c[0] for c in coords]
        dlat = pad_m / geo.METERS_PER_DEG_LAT
        dlng = pad_m / geom.frame._m_per_deg_lng
        ll = segs.ll
        lat_lo, lat_hi = np.minimum(ll[:, 0], ll[:, 2]), np.maximum(ll[:, 0], ll[:, 2])
        lng_lo, lng_hi = np.minimum(ll[:, 1], ll[:, 3]), np.maximum(ll[:, 1], ll[:, 3])
        m = (lat_hi >= min(lats) - dlat) & (lat_lo <= max(lats) + dlat) \
            & (lng_hi >= min(lngs) - dlng) & (lng_lo <= max(lngs) + dlng)
        f = geom.frame

        def enu(lat, lng):
            return np.stack([(lng - f.lng0) * f._m_per_deg_lng,
                             (lat - f.lat0) * geo.METERS_PER_DEG_LAT], axis=-1)
        self.a = enu(ll[m, 0], ll[m, 1]).reshape(-1, 2)
        self.b = enu(ll[m, 2], ll[m, 3]).reshape(-1, 2)
        self.status = segs.status[m]
        self.geom = geom

    def hit(self, s, side):
        """STATUS of the nearest qualifying line at distance s along the street on `side`, or
        None: within RADIUS_M, within MAX_ANGLE_DEG of the street, >= MIN_OFFSET_M to that side."""
        g = self.geom
        if not len(self.a):
            return None
        s = min(max(s, 0.0), g.length)
        k = min(max(int(np.searchsorted(g.cum, s, side='right') - 1), 0), len(g.seg_len) - 1)
        while g.seg_len[k] == 0 and k > 0:
            k -= 1
        t = (g.xy[k + 1] - g.xy[k]) / max(g.seg_len[k], 1e-9)
        q0 = g.point_at(s)
        AB = self.b - self.a
        L2 = (AB ** 2).sum(1)
        u = np.clip(((q0 - self.a) * AB).sum(1) / np.where(L2 > 0, L2, 1), 0, 1)
        Q = self.a + AB * u[:, None]
        dist = np.hypot(*(Q - q0).T)
        cosang = np.abs((AB * t).sum(1)) / np.sqrt(np.where(L2 > 0, L2, 1))
        lat = (Q - q0) @ np.array([-t[1], t[0]])
        ok = (dist <= RADIUS_M) & (cosang >= math.cos(math.radians(MAX_ANGLE_DEG))) \
            & (np.abs(lat) >= MIN_OFFSET_M) & ((lat > 0) if side == 'left' else (lat < 0))
        if not ok.any():
            return None
        return str(self.status[np.flatnonzero(ok)[np.argmin(dist[ok])]])


def local_truth(statuses):
    """Per-view truth from the inventory hits around the pano's foot (LOCAL_OFFSETS_M):
    'present' / 'absent' when >= LOCAL_MIN_HITS samples hit and all agree, 'mixed' when they
    disagree, 'nohit' otherwise. WP is flagged separately (absent either way)."""
    hits = [s for s in statuses if s is not None]
    if len(hits) < LOCAL_MIN_HITS:
        return 'nohit', False
    cls = {'absent' if h in ABSENT else 'present' for h in hits}
    t = cls.pop() if len(cls) == 1 else 'mixed'
    return t, (t == 'absent' and hits.count('WP') > len(hits) / 2)


def face_tier(call, frac):
    if call == 'absent':
        return 'full' if frac >= FULL_ABSENT_FRAC else 'partial'
    return 'present_mixed' if frac > MIXED_LOW else 'present_clean'


def street_stratum(fs):
    """D: one side absent, one present (discordant); W: any worn-path hit; M: any mixed side
    (absent share of hits strictly between 0.2 and 0.8); else A (both absent) or P (both
    present). Assigned in that order."""
    calls = [f['inv_call'] for f in fs]
    if set(calls) == {'absent', 'present'}:
        return 'D'
    if any(int(f['inv_WP']) > 0 for f in fs):
        return 'W'
    if any(MIXED_LOW < float(f['inv_absent_frac_of_hits']) < MIXED_HIGH for f in fs):
        return 'M'
    return 'A' if calls[0] == 'absent' else 'P'


def cmd_build(args):  # noqa: C901  (one linear pipeline)
    import nosidewalk_laurens as nl
    ns = Path(args.ns220)
    phase0 = ns / 'docs' / 'nosidewalk-phase0'
    streets_gz = phase0 / 'census_cache' / 'ps' / CITY / 'streets.geojson.gz'
    faces_csv = phase0 / 'columbus' / 'faces.csv'
    inv_dir = phase0 / 'columbus' / 'cache' / 'inventory'
    inv_meta, inv = load_inventory(inv_dir)
    feats = {int(f['properties']['street_edge_id']): f
             for f in json.load(gzip.open(streets_gz))['features']
             if f['properties'].get('status') == 'open' and f['geometry']
             and f['geometry']['type'] == 'LineString'}
    faces221 = {r['face_uid']: r for r in csv.DictReader(open(faces_csv, encoding='utf-8'))}
    store = {ln.split()[0][:-4] for ln in open(args.store_list, encoding='utf-8') if ln.strip()}
    plist = json.loads(Path(args.panos).read_text(encoding='utf-8'))
    panos = {p['pano_id']: p for p in plist if p['pano_id'] in store and p.get('source') == 'gsv'
             and p.get('camera_heading') is not None and (p.get('width') or 0) >= MIN_PANO_WIDTH}
    geoms = {e: nsz.EdgeGeom(f['geometry']['coordinates']) for e, f in feats.items()}
    gidx = nsz.grid_index({k: (p['lat'], p['lng']) for k, p in panos.items()})

    # 1. eligible streets: way type, length, both sides called by the inventory, >= 2 panos
    eligible = {}
    for e, g in sorted(geoms.items()):
        pr = feats[e]['properties']
        if pr.get('way_type') not in nsz.ELIGIBLE_WAY_TYPES or g.length < nsz.MIN_EDGE_LEN_M:
            continue
        fs = [faces221[face_uid(e, s)] for s in SIDES]
        if not all(f['inv_call'] in ('absent', 'present') for f in fs):
            continue
        cands = []
        for pid in nsz.ids_near_edge(gidx, feats[e]['geometry']['coordinates']):
            s, c, _ = g.project(panos[pid]['lat'], panos[pid]['lng'])
            cands.append({'pano_id': pid, 's_m': s, 'cross_m': c, 'date': ''})
        sel = nsz.select_panos(cands, g.length, max_n=MAX_PANOS_PER_STREET)
        if len(sel) < MIN_PANOS_PER_STREET:
            continue
        eligible[e] = {'stratum': street_stratum(fs), 'panos': [c['pano_id'] for c in sel]}
    by = defaultdict(list)
    for e, v in eligible.items():
        by[v['stratum']].append(e)
    # 2. sample: every D, W, M street; seeded draws of A and P streets
    rng = random.Random(SEED)
    take = {'D': by['D'], 'W': by['W'], 'M': by['M'],
            'A': sorted(rng.sample(sorted(by['A']), min(N_STREETS_A, len(by['A'])))),
            'P': sorted(rng.sample(sorted(by['P']), min(N_STREETS_P, len(by['P']))))}
    sample = {e: h for h, es in take.items() for e in es}
    weight = {h: len(by[h]) / len(es) for h, es in take.items() if es}
    # 3. split: #209's per-stratum street split, unchanged
    split = nl.split_streets(sample, seed=SEED, frac=DEV_FRACTION)
    # 4. faces
    face_rows = []
    for e in sorted(sample):
        for side in SIDES:
            f = faces221[face_uid(e, side)]
            frac = float(f['inv_absent_frac_of_hits'])
            wp = f['inv_call'] == 'absent' and int(f['inv_WP']) > int(f['inv_X'])
            face_rows.append({
                'face_uid': face_uid(e, side), 'street_edge_id': e, 'street_side': side,
                'way_type': f['way_type'], 'region': f['region'], 'len_m': f['len_m'],
                'stratum': sample[e], 'split': split[e], 'weight': round(weight[sample[e]], 6),
                'truth': f['inv_call'], 'tier': face_tier(f['inv_call'], frac),
                'truth3': 'WP' if wp else ('X' if f['inv_call'] == 'absent' else 'S'),
                'inv_S': f['inv_S'], 'inv_MUP': f['inv_MUP'], 'inv_X': f['inv_X'],
                'inv_WP': f['inv_WP'], 'inv_absent_frac_of_hits': frac,
                'hit_frac': f['hit_frac'], 'expert_truth': f['expert_truth'],
                'ps_presence': f['ps_presence'], 'n_lab': f['n_lab'], 'n_exp': f['n_exp']})
    # 5. views, with the per-view local truth; and a check that this file's join reproduces
    # #221's side calls (same rule, sampled every 10 m from 5 m)
    segs = InventorySegments([(a, paths) for a, paths in inv.values()
                              if a.get('STATUS') in PRESENT | ABSENT])
    view_rows, recheck = [], Counter()
    for e in sorted(sample):
        g = geoms[e]
        li = LocalInventory(segs, g, feats[e]['geometry']['coordinates'])
        for side in SIDES:
            ds = np.arange(5.0, g.length, 10.0) if g.length > 10 else np.array([g.length / 2])
            h = Counter(li.hit(float(d), side) for d in ds)
            nh = len(ds) - h[None]
            call = None
            if nh / len(ds) >= 0.5:
                call = 'absent' if h['X'] + h['WP'] > nh / 2 else 'present'
            recheck['agree' if call == faces221[face_uid(e, side)]['inv_call'] else 'differ'] += 1
        for pid in eligible[e]['panos']:
            p = panos[pid]
            pano = {'source': 'gsv', 'pano_id': pid, 'lat': p['lat'], 'lng': p['lng'],
                    'heading_deg': float(p['camera_heading']), 'date': ''}
            for r in nsz.view_rows_for_pano(e, g, pano):
                r['face_uid'] = face_uid(e, r['street_side'])
                r['view_id'] = f"gsv_{pid}_{e}_{r['street_side']}"
                st = [li.hit(r['s_m'] + o, r['street_side']) for o in LOCAL_OFFSETS_M]
                lt, lwp = local_truth(st)
                r.update({'pano_w': p['width'], 'pano_h': p['height'],
                          'local_hits': ';'.join(x or '-' for x in st), 'local_truth': lt,
                          'local_wp': lwp})
                view_rows.append(r)
    assert len({r['view_id'] for r in view_rows}) == len(view_rows)
    assert len({r['face_uid'] for r in face_rows}) == len(face_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    nsz.write_csv(OUT / 'faces_columbus.csv', face_rows, list(face_rows[0]))
    vf = [k for k in view_rows[0] if k != 'date']
    nsz.write_csv(OUT / 'views_spec_columbus.csv', [{k: r[k] for k in vf} for r in view_rows], vf)
    nsz.write_csv(OUT / 'render_jobs.csv', [{'pano_id': r['pano_id'], 'view_id': r['view_id'],
                                             'view_heading_deg': r['view_heading_deg']}
                                            for r in view_rows],
                  ['pano_id', 'view_id', 'view_heading_deg'])
    fr_test = [f for f in face_rows if f['split'] == 'test']
    summary = {
        'inputs': {
            'ps_panos': {'url': f'{SERVER}/adminapi/panos', 'sha256': sha256_file(args.panos),
                         'n_listed': len(plist), 'n_usable_in_store': len(panos)},
            'store_list': {'sha256': sha256_file(args.store_list), 'n_files': len(store)},
            'ps_streets': {'file': 'census_cache/ps/columbus-oh/streets.geojson.gz (#221)',
                           'sha256': sha256_file(streets_gz), 'n_open': len(feats)},
            'faces_221': {'file': f'docs/nosidewalk-phase0/columbus/faces.csv @ {NS220_COMMIT}',
                          'sha256': sha256_file(faces_csv)},
            'inventory': {'layer': LAYER, 'envelope_wgs84': inv_meta['envelope_wgs84'],
                          'fetched_at': inv_meta['fetched_at'], 'count': inv_meta['count'],
                          'pages_sha256_checked': len(inv_meta['pages'])}},
        'eligible_streets': {h: len(v) for h, v in sorted(by.items())},
        'sampled_streets': {h: len(v) for h, v in take.items()},
        'stratum_weight': weight,
        'split_streets': dict(Counter(f"{sample[e]}:{s}" for e, s in split.items())),
        'faces': len(face_rows), 'views': len(view_rows), 'panos': len({r['pano_id'] for r in view_rows}),
        'faces_by_split_truth': dict(Counter(f"{f['split']}:{f['truth']}" for f in face_rows)),
        'faces_by_split_tier': dict(Counter(f"{f['split']}:{f['tier']}" for f in face_rows)),
        'faces_wp': dict(Counter(f"{f['split']}:{f['truth3']}" for f in face_rows
                                 if f['truth3'] == 'WP')),
        'test_faces_by_way_type': dict(Counter(f['way_type'] for f in fr_test)),
        'views_by_local_truth': dict(Counter(r['local_truth'] for r in view_rows)),
        'views_local_wp': sum(bool(r['local_wp']) for r in view_rows),
        'local_vs_face_truth': dict(Counter(
            f"{r['local_truth']}|{faces221[r['face_uid']]['inv_call']}" for r in view_rows)),
        'join_recheck_vs_221': dict(recheck),
        'panos_on_two_sampled_streets': sum(v > 1 for v in Counter(
            (r['pano_id']) for r in view_rows if r['street_side'] == 'left').values()),
    }
    ng.write_json(OUT / 'build_summary.json', summary)
    print(json.dumps(summary, indent=1, default=str))


# --- register ----------------------------------------------------------------------------------

def cmd_register(args):
    """The rendered views, checked: one file per view spec, panos that failed or carry an edge
    black band over EDGE_BAND_MAX dropped (pre-registered); sha256 and bytes recorded. A view cut
    from a file that is not the pano's recorded size is mis-aimed and is dropped too; that check was
    added 2026-12-24, after the published run (632 of its 2,980 views, see the doc's correction)."""
    spec = nsz.read_csv(OUT / 'views_spec_columbus.csv')
    log = {r['pano_id']: r for r in nsz.read_csv(args.render_log)}
    nsz.write_csv(OUT / 'render_log.csv', sorted(log.values(), key=lambda r: r['pano_id']),
                  list(next(iter(log.values()))))
    rows, drop = [], Counter()
    for v in spec:
        lg = log.get(v['pano_id'])
        if lg is None or lg['status'] != 'ok':
            drop['render_failed'] += 1
            continue
        if (int(lg['src_w']), int(lg['src_h'])) != (int(v['pano_w']), int(v['pano_h'])):
            drop['source_size_mismatch'] += 1
            continue
        if max(float(lg['black_bottom']), float(lg['black_right'])) > EDGE_BAND_MAX:
            drop['edge_black_band'] += 1
            continue
        path = VIEWS / 'views' / f"{v['view_id']}.jpg"
        if not path.exists():
            drop['missing_file'] += 1
            continue
        data = path.read_bytes()
        rows.append({'view_id': v['view_id'], 'source': 'gsv', 'pano_id': v['pano_id'],
                     'street_edge_id': v['street_edge_id'], 'street_side': v['street_side'],
                     'face_uid': v['face_uid'], 'arm': 'columbus', 'source_w': lg['src_w'],
                     'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
                     'source_path': f"columbus-oh/{v['pano_id'][:2]}/{v['pano_id']}.jpg",
                     'local_truth': v['local_truth'], 'local_wp': v['local_wp']})
    nsz.write_csv(OUT / 'views_columbus.csv', rows, list(rows[0]))
    print(f'{len(rows)} of {len(spec)} views registered; dropped {dict(drop)}')


# --- batch -------------------------------------------------------------------------------------

def cmd_batch(args):
    ncr.RUN = 'columbus'
    ncr.cmd_batch(args)


def cmd_export(args):
    ncr.RUN = 'columbus'
    ncr.cmd_export(args)


# --- score -------------------------------------------------------------------------------------

def columbus_faces(variant='primary'):
    """{face_uid: row} as nosidewalk_claude_rural.analyse expects (truth2 'none' = absent)."""
    out = {}
    for r in nsz.read_csv(OUT / 'faces_columbus.csv'):
        t, w = r['truth'], 1.0
        if variant == 'truth_full':
            t = t if r['tier'] in ('full', 'present_clean', 'present_mixed') else None
        elif variant == 'truth_partial':
            t = t if r['tier'] in ('partial', 'present_clean', 'present_mixed') else None
        elif variant == 'no_wp':
            t = None if r['truth3'] == 'WP' else t
        elif variant == 'wp_only':
            t = t if r['truth3'] in ('WP', 'S') else None
        elif variant == 'residential':
            t = t if r['way_type'] == 'residential' else None
        elif variant == 'arterial':
            t = t if r['way_type'] in ('primary', 'secondary', 'tertiary') else None
        elif variant == 'expert_truth':
            t = r['expert_truth'] or None
        elif variant == 'ps_presence':
            t = r['ps_presence'] or None
        elif variant == 'weighted':
            w = float(r['weight'])
        if t not in ('absent', 'present'):
            continue
        out[r['face_uid']] = {'face_uid': r['face_uid'], 'split': r['split'],
                              'street_edge_id': int(r['street_edge_id']),
                              'stratum': r['stratum'], 'truth2': 'none' if t == 'absent' else 'present',
                              'weight': w, 'tier': r['tier'], 'truth3': r['truth3']}
    return out


def col_answers():
    ncr.RUN = 'columbus'
    return ncr.answers(arms=('columbus',), sources=('gsv',))


def view_local(ans, faces, tau_dom, n_boot, seattle_view, within=None):
    """Per-view metrics against the view's own local inventory truth (present / absent; mixed
    and nohit dropped), test split: AUC, P/R at 0.28 and at the Columbus tau, with the same
    street bootstrap, and the difference to Seattle's view AUC. `within`: restrict to views of
    faces in these tiers."""
    lt = {r['view_id']: r['local_truth'] for r in nsz.read_csv(OUT / 'views_columbus.csv')}
    allf = columbus_faces()
    rows = []
    for a in ans:
        f = allf.get(a['face_uid'])
        if f is None or f['split'] != 'test' or a['p_present'] is None:
            continue
        if lt.get(a['view_id']) not in ('absent', 'present'):
            continue
        if within and f['tier'] not in within:
            continue
        rows.append({**f, 'truth2': 'none' if lt[a['view_id']] == 'absent' else 'present',
                     'score': a['p_present'], 'weight': 1.0})

    def fn(rr):
        out = ncr.block(rr, ncr.SEATTLE_TAU, 'view')
        if tau_dom is not None:
            out.update({k.replace('view_', 'view_dom_'): v
                        for k, v in ncr.block(rr, tau_dom, 'view').items()
                        if k in ('view_precision', 'view_recall')})
        return out
    if not rows:
        return {'n': 0}
    pt, reps = fn(rows), nsz.bootstrap(rows, fn, n_boot)
    sv_point, sv_reps = seattle_view
    return {'n_views': len(rows), 'n_absent': sum(r['truth2'] == 'none' for r in rows),
            'point': pt, 'ci95': {k: nsz.ci(reps, k) for k in pt if isinstance(pt[k], float)},
            'view_auc_diff_vs_seattle': (pt['view_auc'] - sv_point['view_auc']
                                         if pt.get('view_auc') is not None else None),
            'view_auc_diff_ci': ncr.diff_ci(reps, sv_reps, 'view_auc')}


def tier_descriptive(ans, tau_dom):
    """Test faces by tier: n, median face score, share called absent at 0.28 and the Columbus
    tau; and test views by face tier x local truth: n, median view score, share <= 0.28."""
    fs = ng.face_scores(ans)
    faces = {r['face_uid']: r for r in nsz.read_csv(OUT / 'faces_columbus.csv')}
    lt = {r['view_id']: r['local_truth'] for r in nsz.read_csv(OUT / 'views_columbus.csv')}
    per = defaultdict(list)
    for fu, f in faces.items():
        s = (fs.get(fu) or {}).get('score')
        if f['split'] == 'test' and s is not None:
            per[f['tier']].append(s)
            if f['truth3'] == 'WP':
                per['wp'].append(s)
    out = {'faces': {t: {'n': len(v), 'median': float(np.median(v)),
                         'absent_at_0.28': sum(ng.absent(x, ncr.SEATTLE_TAU) for x in v) / len(v),
                         'absent_at_columbus_tau': (sum(ng.absent(x, tau_dom) for x in v) / len(v)
                                                    if tau_dom is not None else None)}
                     for t, v in per.items()}}
    pv = defaultdict(list)
    for a in ans:
        f = faces.get(a['face_uid'])
        if f and f['split'] == 'test' and a['p_present'] is not None:
            pv[f"{f['tier']}|{lt.get(a['view_id'])}"].append(a['p_present'])
    out['views'] = {k: {'n': len(v), 'median': float(np.median(v)),
                        'absent_at_0.28': sum(ng.absent(x, ncr.SEATTLE_TAU) for x in v) / len(v)}
                    for k, v in sorted(pv.items())}
    return out


def wp_descriptive(ans):
    """Worn path, all splits (too few for a test-only number): WP faces' and WP-local views'
    scores against present faces / views. Descriptive."""
    fs = ng.face_scores(ans)
    faces = {r['face_uid']: r for r in nsz.read_csv(OUT / 'faces_columbus.csv')}
    vs = {r['view_id']: r for r in nsz.read_csv(OUT / 'views_columbus.csv')}
    f_wp = [fs[fu]['score'] for fu, f in faces.items() if f['truth3'] == 'WP'
            and (fs.get(fu) or {}).get('score') is not None]
    f_s = [fs[fu]['score'] for fu, f in faces.items() if f['truth3'] == 'S'
           and (fs.get(fu) or {}).get('score') is not None]
    v_wp = [a['p_present'] for a in ans if a['p_present'] is not None
            and vs.get(a['view_id'], {}).get('local_wp') == 'True']
    v_s = [a['p_present'] for a in ans if a['p_present'] is not None
           and vs.get(a['view_id'], {}).get('local_truth') == 'present']
    return {'faces_wp': len(f_wp), 'faces_wp_scores': sorted(round(x, 4) for x in f_wp),
            'face_auc_wp_vs_present': nsz.weighted_auc(f_wp + f_s, [1] * len(f_wp) + [0] * len(f_s)),
            'faces_wp_absent_at_0.28': sum(ng.absent(x, ncr.SEATTLE_TAU) for x in f_wp),
            'views_local_wp': len(v_wp),
            'view_auc_local_wp_vs_local_present': nsz.weighted_auc(
                v_wp + v_s, [1] * len(v_wp) + [0] * len(v_s)),
            'views_local_wp_absent_at_0.28': sum(ng.absent(x, ncr.SEATTLE_TAU) for x in v_wp)}


def cmd_score(args):
    ncr.RUN = 'columbus'
    seattle = ncr.seattle_reps(args.n_boot)
    ans = col_answers()
    out = {'seattle_sonnet_test': {'face': seattle[0][0], 'view': seattle[1][0]},
           'analyses': {}, 'n_boot': args.n_boot, 'seed': nsz.SEED,
           'margins': {'ni_auc': ncr.NI_MARGIN_AUC, 'teacher_auc': ncr.TEACHER_AUC,
                       'teacher_precision': ncr.TEACHER_PRECISION,
                       'unfit_auc_upper': ncr.UNFIT_AUC_UPPER,
                       'transfer_recall': ncr.TRANSFER_RECALL}}
    for name in ('primary', 'truth_full', 'truth_partial', 'no_wp', 'residential', 'arterial',
                 'weighted', 'expert_truth', 'ps_presence'):
        out['analyses'][name] = ncr.analyse(ans, columbus_faces(name), args.n_boot, seattle)
    tau = out['analyses']['primary']['tau_domain']
    out['view_local'] = view_local(ans, None, tau, args.n_boot, seattle[1])
    out['view_local_within_partial_and_mixed'] = view_local(
        ans, None, tau, args.n_boot, seattle[1], within=('partial', 'present_mixed'))
    out['view_local_within_full_and_clean'] = view_local(
        ans, None, tau, args.n_boot, seattle[1], within=('full', 'present_clean'))
    out['tier_descriptive'] = tier_descriptive(ans, tau)
    out['worn_path'] = wp_descriptive(ans)
    a = nsz.read_csv(ncr.DATA_DIR / ncr.run_cfg()['answers'])
    out['failures'] = {'views': len(a), 'stop_reasons': dict(Counter(r['stop_reason'] for r in a)),
                       'cannot_tell': sum(r['answer'] == 'cannot_tell' for r in a),
                       'unparsed_end_turn': sum(r['stop_reason'] == 'end_turn' and r['answer'] == ''
                                                for r in a)}
    rows = [r for r in nc.read_ledger(ncr.LEDGER_PATH) if r.get('split') == 'columbus']
    calls = [r for r in rows if r.get('kind') == 'call']
    out['cost'] = {'calls': len(calls), 'usd_total': nc.spent(rows),
                   'usd_per_1000_views': 1000 * nc.spent(rows) / len(calls) if calls else None}
    ng.write_json(OUT / 'metrics_columbus.json', out)
    fs = ng.face_scores(ans)
    frows = [{**f, 'score': (fs.get(fu) or {}).get('score'),
              'n_views': (fs.get(fu) or {}).get('n_views', 0)}
             for fu, f in {r['face_uid']: r for r in nsz.read_csv(OUT / 'faces_columbus.csv')}.items()]
    nsz.write_csv(OUT / 'face_scores_columbus.csv', frows,
                  ['face_uid', 'split', 'stratum', 'truth', 'tier', 'truth3', 'way_type', 'n_views',
                   'score'])
    print(json.dumps(ng._round({k: {kk: v[kk] for kk in ('tau_domain', 'n_test_faces',
                                                          'n_test_views', 'tau_transfer',
                                                          'verdict', 'non_inferiority')}
                                for k, v in out['analyses'].items()}), indent=1))


def cmd_ledger(args):
    ncr.cmd_ledger(args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('selftest')
    p.add_argument('--pano', default='', help='a local GSV pano JPEG to test on as well')
    p = sub.add_parser('build')
    p.add_argument('--panos', required=True, help=f'{SERVER}/adminapi/panos, saved')
    p.add_argument('--store-list', required=True, help='"<pano_id>.jpg <bytes>" per store file')
    p.add_argument('--ns220', required=True, help='a worktree of branch 220-nosidewalk-phase0')
    p = sub.add_parser('register')
    p.add_argument('--render-log', required=True)
    sub.add_parser('batch')
    sub.add_parser('export')
    p = sub.add_parser('score')
    p.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    sub.add_parser('ledger')
    args = ap.parse_args(argv)
    {'selftest': cmd_selftest, 'build': cmd_build, 'register': cmd_register,
     'batch': cmd_batch, 'export': cmd_export, 'score': cmd_score,
     'ledger': cmd_ledger}[args.cmd](args)


if __name__ == '__main__':
    main()
