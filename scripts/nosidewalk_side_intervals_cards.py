"""Blind gallery cards for Jon's stretch review (amendment B1 of docs/nosidewalk-side-intervals-eval.md, #220).

Builds ``cards.json`` (what the gallery page shows), ``cards_key.json`` (group, face, pano and street ids:
never shown) and ``img/<card_id>_<k>.jpg`` (each view downscaled to 640 px, JPEG quality 80) in an output
directory that must be OUTSIDE the repo: the imagery stays out of git. Zero spend, no network.

Groups (Columbus test sides; pre-registered): D1 present_mixed sides with a readout interval, D2
present_clean sides with one, C1 20 random partial sides with one, C2 20 random present_clean sides with no
interval and >= 50% observed, each given a control stretch with a D1-like length. Seed 20261212.

Historical: the B1 cards Jon rated were built at 41099c1, from that commit's ``face_readout.csv`` and the readout
of 58a3006. The PR 234 review re-ran the eval with the readout's tie fix, so this script now stops at its
"does not reproduce face_readout.csv" check. To rebuild the rated cards, check out 41099c1. Every present side
the fixed readout flags was in that build's D1/D2 (it only drops sides), so the ratings still cover them.

Usage::

    python scripts/nosidewalk_side_intervals_cards.py \\
        --rural-data <wt-rural>/docs/overnight/data/nosidewalk_claude_rural \\
        --ns220 <ns220-root> \\
        --views <columbus-views-dir> \\
        --out <scratchpad>/ns_gallery

``--key-only`` writes ``cards_key.json`` alone (no images, no ``--views``); for B1's draw it is byte-identical
to the key the full run writes. ``--practice`` (design J6, docs/nosidewalk-review-sheet-design.md) draws the
stretch sheet's 6 practice stretches instead: the same pools and stretch rules on the **dev** split (never in
B1), seed 20261213, 3 D1-pool sides, 1 D2, 1 C1 and 1 C2 (B1's mix, scaled to 6), ids ``p001``-``p006``, key
marked ``"practice": true``. It implies ``--key-only``; the review sheet renders its own photos.
"""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import geo  # noqa: E402
import ground_grid as gg  # noqa: E402
import side_intervals as si  # noqa: E402
import nosidewalk_side_intervals_eval as ev  # noqa: E402

SEED = 20261212
N_C1, N_C2 = 20, 20
PRACTICE_SEED = 20261213
PRACTICE_N = {'D1': 3, 'D2': 1, 'C1': 1, 'C2': 1}
IMG_W, IMG_Q = 640, 80
D_MID = 6.5
CARDINAL = ['north', 'east', 'south', 'west']


def bearing(a, b):
    """Compass bearing from ENU point a to b."""
    return math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360.0


def side_label(ref, edge, sg, s_mid):
    pts = ref.coords[edge]
    f = geo.LocalFrame(*pts[0])
    a = f.to_enu(*si.point_at(ref, edge, max(s_mid - 1.0, 0.0), 0.0))
    b = f.to_enu(*si.point_at(ref, edge, s_mid + 1.0, 0.0))
    normal = (bearing(a, b) + (-90.0 if sg == 1 else 90.0)) % 360.0
    return CARDINAL[int(((normal + 45.0) % 360.0) // 90.0)] + ' side', round(normal, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rural-data', required=True, type=Path)
    ap.add_argument('--ns220', required=True, type=Path)
    ap.add_argument('--views', type=Path, help='view images (required unless --key-only or --practice)')
    ap.add_argument('--readout-csv', type=Path,
                    default=REPO_ROOT / 'docs/overnight/data/nosidewalk_side_intervals_eval/face_readout.csv')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--key-only', action='store_true', help='write cards_key.json only: no images, no cards.json')
    ap.add_argument('--practice', action='store_true', help='the review sheet\'s 6 dev-split practice stretches')
    args = ap.parse_args(argv)
    key_only = args.key_only or args.practice
    if not key_only and args.views is None:
        ap.error('--views is required unless --key-only or --practice')
    split, seed = ('dev', PRACTICE_SEED) if args.practice else ('test', SEED)
    n_c1, n_c2 = (PRACTICE_N['C1'], PRACTICE_N['C2']) if args.practice else (N_C1, N_C2)
    if REPO_ROOT.resolve() in [args.out.resolve(), *args.out.resolve().parents]:
        sys.exit('--out must be outside the repo (imagery stays out of git)')
    views, faces, streets, _ = ev.load_city('columbus', args.rural_data, None, args.ns220)
    fr = {r['face_uid']: r for r in ev.read_csv(args.readout_csv)
          if r['city'] == 'columbus' and r['split'] == split}
    flagged = lambda r: r['R_call'] == '1'
    d1 = sorted(u for u, r in fr.items() if r['tier'] == 'present_mixed' and flagged(r))
    d2 = sorted(u for u, r in fr.items() if r['tier'] == 'present_clean' and flagged(r))
    c1_pool = sorted(u for u, r in fr.items() if r['tier'] == 'partial' and flagged(r))
    c2_pool = sorted(u for u, r in fr.items() if r['tier'] == 'present_clean' and not flagged(r)
                     and float(r['span_m']) > 0 and float(r['observed_m']) / float(r['span_m']) >= 0.5)
    print(f'pools: D1 {len(d1)}, D2 {len(d2)}, C1 {len(c1_pool)}, C2 {len(c2_pool)}')
    rng = random.Random(seed)
    if args.practice:      # B1's D1 and D2 are every pool side; practice samples them first (B1's draw is unchanged)
        d1 = sorted(rng.sample(d1, PRACTICE_N['D1']))
        d2 = sorted(rng.sample(d2, PRACTICE_N['D2']))
    c1 = rng.sample(c1_pool, n_c1)
    c2 = rng.sample(c2_pool, n_c2)
    groups = {**{u: 'D1' for u in d1}, **{u: 'D2' for u in d2}, **{u: 'C1' for u in c1}, **{u: 'C2' for u in c2}}

    # re-run the readout for the needed streets (same code as section 2) and check it reproduces
    by_edge = {}
    for v in views:
        by_edge.setdefault(v['edge'], []).append(v)
    state, dropped = {}, []
    for uid in sorted(groups):
        edge, side = int(uid.split(':')[1]), uid.split(':')[2]
        sg = ev.SIDES[side]
        if edge not in state:
            grid, ref, fps, _ = ev.street_grid(edge, streets, by_edge[edge])
            out = si.readout_side_intervals([grid], ref, ev.PARAMS)
            prof = gg.side_profiles([grid], ref, ev.PARAMS.channel, d_range=ev.PARAMS.d_range, ds=ev.PARAMS.ds,
                                    max_dist_m=ev.PARAMS.max_dist_m)
            state[edge] = (grid, ref, fps, out, prof)
        r = state[edge][3].get((edge, sg))
        exp = fr[uid]
        if r is None or r['verdict'] != exp['verdict'] or len(r['intervals']) != int(exp['n_intervals']):
            sys.exit(f'{uid}: readout does not reproduce face_readout.csv')
    # intervals for D1/D2/C1 (longest, ties to the smallest s0)
    stretch = {}
    for uid, g in sorted(groups.items()):
        if g == 'C2':
            continue
        edge, sg = int(uid.split(':')[1]), ev.SIDES[uid.split(':')[2]]
        ivs = state[edge][3][(edge, sg)]['intervals']
        if not ivs:
            dropped.append((uid, g, 'flagged by verdict absent but no interval'))
            continue
        iv = sorted(ivs, key=lambda x: (-x['length_m'], x['s0']))[0]
        stretch[uid] = {'s0': iv['s0'], 's1': iv['s1'], 'source': 'readout_interval',
                        'n_intervals': len(ivs), 'mean_ratio': iv['mean_ratio']}
    d1_lengths = sorted(stretch[u]['s1'] - stretch[u]['s0'] for u in d1 if u in stretch)
    # control stretches for C2, in sorted face order
    for uid in sorted(c2):
        edge, sg = int(uid.split(':')[1]), ev.SIDES[uid.split(':')[2]]
        p = state[edge][4][(edge, sg)]
        ratio = np.asarray(p['ratio'], dtype=float)
        obs = (p['observed'] >= gg.OBSERVED_EPS) & ~np.isnan(ratio) & (p['n_panos'] >= ev.PARAMS.min_n_panos)
        L = int(round(rng.choice(d1_lengths) / ev.PARAMS.ds))
        n = len(p['s'])
        L_eff = min(L, n)
        shares = np.array([obs[i:i + L_eff].mean() for i in range(n - L_eff + 1)])
        cand = np.flatnonzero(shares >= shares.max() - 1e-12)
        i = int(cand[rng.randrange(len(cand))])
        ds = ev.PARAMS.ds
        stretch[uid] = {'s0': float(p['s'][i] - ds / 2), 's1': float(p['s'][i + L_eff - 1] + ds / 2),
                        'source': 'control', 'drawn_length_m': L * ds, 'observed_share': float(shares[i]),
                        'truncated_to_profile': L_eff < L}
    uids = [u for u in sorted(groups) if u in stretch]
    rng.shuffle(uids)

    img_dir = args.out / 'img'
    (args.out if key_only else img_dir).mkdir(parents=True, exist_ok=True)
    cards, key = [], {}
    for k, uid in enumerate(uids, start=1):
        cid = f'{"p" if args.practice else "c"}{k:03d}'
        edge, side = int(uid.split(':')[1]), uid.split(':')[2]
        sg = ev.SIDES[side]
        grid, ref, fps, out, prof = state[edge]
        st = stretch[uid]
        s0, s1 = st['s0'], st['s1']
        smid = (s0 + s1) / 2
        label, normal = side_label(ref, edge, sg, smid)
        clat, clng = si.point_at(ref, edge, smid, 0.0)
        frame = geo.LocalFrame(clat, clng)
        tgt = ref.ids.index(edge)
        side_views = sorted((v for v in by_edge[edge] if v['face_uid'] == uid), key=lambda v: float(v['s_m']))
        vcards, vkey = [], []
        for j, v in enumerate(side_views, start=1):
            fp = fps.get(v['view_id'])
            overl = False
            if fp is not None and len(fp):
                e, n_ = grid._enu(fp.lat, fp.lng)
                lk = ref.lookup_enu(grid.frame, e, n_)
                ad = np.abs(lk['d'])
                overl = bool(np.any((lk['seg'] == tgt) & (lk['side'] == sg) & (ad >= ev.PARAMS.d_range[0])
                                    & (ad <= ev.PARAMS.d_range[1]) & (lk['s'] >= s0) & (lk['s'] <= s1)))
            name = f'{cid}_{j}.jpg'
            if not key_only:
                src = args.views / f"{v['view_id']}.jpg"
                if not src.exists():
                    sys.exit(f'missing view image {src}')
                im = Image.open(src).convert('RGB')
                im = im.resize((IMG_W, round(im.height * IMG_W / im.width)), Image.LANCZOS)
                im.save(img_dir / name, quality=IMG_Q)
            pe, pn = frame.to_enu(float(v['pano_lat']), float(v['pano_lng']))
            vcards.append({'k': j, 'img': f'img/{name}', 'along_street_m': round(float(v['s_m']), 1),
                           'overlaps_stretch': overl,
                           'pano_xy_m': [round(pe, 2), round(pn, 2)],
                           'view_heading_deg': round(float(v['face_bearing_deg']) % 360.0, 1)})
            vkey.append({'k': j, 'view_id': v['view_id'], 'pano_id': v['pano_id']})
        street = [[round(x, 2) for x in frame.to_enu(lat, lng)] for lat, lng in ref.coords[edge]]
        ss = np.r_[np.arange(s0, s1, 1.0), s1]
        sline = [[round(x, 2) for x in frame.to_enu(*si.point_at(ref, edge, float(s), sg * D_MID))] for s in ss]
        length = float(ref._own['ln'][[i for i, (si_, _) in enumerate(ref._piece_ix) if si_ == tgt]].sum())
        cards.append({'card_id': cid, 'side_label': label, 'street_length_m': round(length, 1),
                      'stretch': {'s0_m': round(s0, 1), 's1_m': round(s1, 1), 'length_m': round(s1 - s0, 1)},
                      'views': vcards,
                      'diagram': {'frame': 'local metres, x east, y north, origin at the stretch midpoint on the '
                                           'street centreline',
                                  'street_polyline': street, 'street_direction': 's increases along the polyline',
                                  'stretch_polyline': sline, 'stretch_offset_m': D_MID,
                                  'side_normal_deg': normal}})
        key[cid] = {'group': groups[uid], 'face_uid': uid, 'street_edge_id': edge, 'street_side': side,
                    'tier': fr[uid]['tier'], 'readout_verdict': fr[uid]['verdict'], 'q75': float(fr[uid]['q75']),
                    'stretch': st, 'views': vkey}
    if not key_only:
        (args.out / 'cards.json').write_text(json.dumps(cards, indent=1), encoding='utf-8')
    head = {'seed': seed, 'dropped': dropped}
    if args.practice:
        head = {'seed': seed, 'practice': True, 'split': split, 'dropped': dropped}
    (args.out / 'cards_key.json').write_text(json.dumps({**head, 'cards': key}, indent=1), encoding='utf-8')
    from collections import Counter
    print('cards', len(cards), dict(Counter(v['group'] for v in key.values())), 'dropped', dropped)


if __name__ == '__main__':
    main()
