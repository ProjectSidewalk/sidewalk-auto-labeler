"""Crosswalk harvest label set L2 (#247): scripts/harvest_promote.py, the post-pass that turns the
Opus-confirmed, paint-backed `crosswalk_no_inventory` cards of a finished harvest_labels build into
positives.

Each test builds a small synthetic harvest root, runs the merged builder on it to get a base build
(L1), then runs the post-pass. Synthetic Vistas grids only (512 x 1024, classes 1 and 2 are
crosswalk paint), no network. Column c has centre x = (c + 0.5) / 1024, row r has centre
y = (r + 0.5) / 512; the sendable band is rows 272..395.
"""
import csv
import hashlib
import json
import pathlib
import random

import numpy as np
import pytest
from PIL import Image

import geo
import harvest_labels as hl
import harvest_promote as hp
import harvest_review_sheet as hrs
import review_sheet

H, W = 512, 1024
POSE = {'lat': 40.0, 'lng': -75.0, 'camera_heading': 30.0, 'camera_pitch': None, 'camera_roll': None,
        'source': 'mapillary', 'capture_date': '2021-01'}

#: a build must name both duplicate radii; the plain split is 0 0
PLAIN = ('--merge-radius', '0', '--l1-positive-radius', '0')

#: sha256 of scripts/harvest_labels.py as merged in 15aa053 (PR 245). The post-pass must never edit it:
#: every existing build's MANIFEST.json records this hash, so any edit fails their --check.
BUILDER_SHA256_AT_MERGE = '10636e89b679dc620b9052d0cc887c27b935af4da11b12fef379dea8d4d7a2ef'


def cx(c):
    return (c % W + 0.5) / W


def ry(r):
    return (r + 0.5) / H


def grid():
    return np.zeros((H, W), np.uint8)


def paint(g, rows, cols, cls=1):
    for r in rows:
        for c in cols:
            g[r, c % W] = cls
    return g


def det(cid, col, row, verdict='crosswalk', reason='none', kind='det'):
    return {'id': cid, 'kind': kind, 'x': cx(col), 'y': ry(row), 'verdict': verdict, 'reason': reason}


def vis(cid, col, row, verdict='crosswalk', reason='none'):
    return det(cid, col, row, verdict, reason, kind='vis')


def inv(cid, col, row, feature, verdict='crosswalk', reason='none'):
    return {'id': cid, 'kind': 'inv', 'x': cx(col), 'y': ry(row), 'verdict': verdict, 'reason': reason,
            'feature': feature}


def pano(pid, g, cards=(), uncarded=(), area='areaa', empty_ok=0, stratum='C'):
    return {'pid': pid, 'grid': g, 'cards': list(cards), 'uncarded': list(uncarded), 'area': area,
            'empty_ok': empty_ok, 'stratum': stratum}


# --- fixture: a harvest root, its base build (L1) and sheet B ---------------------------------


def _write_root(tmp_path, panos):
    """A harvest root in the builder's layout. Inventory points are placed so that they project onto
    the requested (x, y); every pano sits 1.1 km from the next so no feature reaches two panos."""
    root = tmp_path / 'root'
    for d in ('opus/results', 'train/vistas/train', 'selection', 'train/store'):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / 'PLAN.md').write_text('plan\n')
    (root / 'selection/sealed_ids.txt').write_text('9999\n')
    recs, dets_rows, cards, panos_rows, results = [], [], [], [], []
    feats = {}
    for i, p in enumerate(sorted(panos, key=lambda q: q['pid'])):
        pose = dict(POSE, panorama_id=p['pid'], lat=40.0 + 0.01 * i)
        gpose = geo.pano_pose(pose)
        n_proj = 0
        for kind_list in (p['cards'], [{'kind': 'unc', 'x': x, 'y': y, 'feature': f} for x, y, f in p['uncarded']]):
            for c in kind_list:
                if c['kind'] not in ('inv', 'unc'):
                    continue
                gp = geo.detection_ground_point(gpose, c['x'], c['y'], camera_height=2.6, apply_pose=False)
                q = geo.ground_point_to_pano(gpose, gp.lat, gp.lng)
                c['x'], c['y'] = q.x_norm % 1.0, q.y_norm
                feats.setdefault(p['area'], []).append(
                    {'type': 'Feature', 'id': c['feature'],
                     'geometry': {'type': 'Point', 'coordinates': [gp.lng, gp.lat]}, 'properties': {}})
                n_proj += 1
        recs.append({'pano_id': p['pid'], 'split': 'train', 'area': p['area'], 'rig': 'Make|Model|x',
                     'seq': 's' + p['pid'], 'stratum': p['stratum'], 'pano': pose})
        Image.fromarray(p['grid']).save(root / 'train/vistas/train' / f"{p['pid']}.png")
        dets_rows.append({'pano_id': p['pid'], 'detections': []})
        for c in p['cards']:
            cards.append({'n': c['id'][-5:], 'card_id': c['id'], 'pano_id': p['pid'], 'kind': c['kind'],
                          'x': c['x'], 'y': c['y'], 'conf': 0.5 if c['kind'] == 'det' else '',
                          'feature': c.get('feature', ''), 'vistas_xw_002': hl.paint_near(p['grid'], c['x'], c['y']),
                          'area': p['area'], 'rig': 'Make|Model|x', 'seq': 's' + p['pid']})
            results.append({'id': c['id'], 'type': 'succeeded', 'verdict': c['verdict'],
                            'reason_category': c['reason'], 'reason': '...'})
        panos_rows.append({'pano_id': p['pid'], 'area': p['area'], 'rig': 'Make|Model|x', 'seq': 's' + p['pid'],
                           'stratum': p['stratum'], 'n_inv_proj': n_proj, 'n_det_send': 0, 'n_paint_pieces': 0,
                           'empty_ok': p['empty_ok']})
    for area in {p['area'] for p in panos}:
        (root / 'vectors' / area).mkdir(parents=True, exist_ok=True)
        (root / 'vectors' / area / 'inventory.geojson').write_text(
            json.dumps({'type': 'FeatureCollection', 'features': feats.get(area, [])}))
    cards.sort(key=lambda c: c['card_id'])
    with open(root / 'opus/cards.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['n', 'card_id', 'pano_id', 'kind', 'x', 'y', 'conf', 'feature',
                                          'vistas_xw_002', 'area', 'rig', 'seq'])
        w.writeheader()
        w.writerows(cards)
    with open(root / 'opus/panos.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(panos_rows[0]))
        w.writeheader()
        w.writerows(panos_rows)
    (root / 'opus/results/r.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in results))
    (root / 'train/records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs))
    (root / 'train/dets_s4.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in dets_rows))
    return root


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Fx:
    """A root, its base build and sheet B files, plus a runner for the post-pass."""

    def __init__(self, tmp_path, panos, verdicts=None):
        self.tmp = tmp_path
        self.root = _write_root(tmp_path, panos)
        self.base = tmp_path / 'base'
        hl.main(['--root', str(self.root), '--opus-results', str(self.root / 'opus/results/r.jsonl'),
                 '--out', str(self.base)])
        self.write_sheet_b(verdicts or {})
        self.amend = tmp_path / 'AMENDMENT.md'
        self.amend.write_text('amendment\n')
        self.clar = tmp_path / 'DECISIONS.md'
        self.clar.write_text('clarifications\n')

    def pool(self):
        with open(self.base / 'next_stage_candidates.csv', newline='') as f:
            return [r['card_id'] for r in csv.DictReader(f) if r['why'] == 'crosswalk_no_inventory']

    def write_sheet_b(self, verdicts, extra_ids=()):
        pool = self.pool()
        ids = hrs.draw_j4(pool, n=len(pool))                  # every pool card is on the synthetic sheet
        self.draw = self.tmp / 'draw_j4.json'
        self.draw.write_text(json.dumps({'sheet': hrs.SHEET_B, 'seed': hrs.J4_SEED, 'n': len(ids),
                                         'pool_size': len(set(pool)),
                                         'pool_items_sha256_16': review_sheet.items_sha(pool), 'ids': ids},
                                        indent=1) + '\n')
        v = {i: verdicts.get(i, 'crosswalk') for i in list(ids) + list(extra_ids)}
        self.sheet_b = self.tmp / 'sheet_b.json'
        self.sheet_b.write_text(json.dumps({'sheet': hrs.SHEET_B, 'items_sha256_16': review_sheet.items_sha(v),
                                            'verdicts': v}))

    def args(self, *extra, pins=None):
        p = {'base': _sha(self.base / 'SHA256SUMS'), 'sheet_b': _sha(self.sheet_b), 'sheet_b_draw': _sha(self.draw),
             'amendment': _sha(self.amend), 'clarifications': _sha(self.clar)}
        p.update(pins or {})
        a = ['--base-build', str(self.base), '--root', str(self.root), '--sheet-b', str(self.sheet_b),
             '--sheet-b-draw', str(self.draw), '--amendment', str(self.amend), '--clarifications', str(self.clar)]
        for k, v in p.items():
            a += ['--expect-sha256', f'{k}={v}']
        return a + list(extra)

    def run(self, out='l2', *extra, window=('1', '50'), pins=None):
        o = self.tmp / out
        if '--merge-radius' not in extra and '--l1-positive-radius' not in extra:
            extra = (*PLAIN, *extra)
        hp.main(self.args('--out', str(o), '--count-window', *window, *extra, pins=pins))
        return o


def labels(build):
    return {json.loads(x)['pano_id']: json.loads(x) for x in (build / 'labels.jsonl').read_text().splitlines()}


def by_card(rec):
    out = {}
    for f in ('positives', 'negatives', 'ignores'):
        for e in rec[f]:
            if 'card_id' in e:
                out[e['card_id']] = (f, e)
    return out


def outcomes(build):
    with open(build / 'promotion_outcomes.csv', newline='') as f:
        return {r['card_id']: r for r in csv.DictReader(f)}


def pieces(build, pid):
    return np.array(Image.open(build / 'pieces' / f'{pid}.png'))


# --- scenario A: lone components ------------------------------------------------------------------


def _scenario_a():
    g1 = paint(grid(), range(330, 340), range(100, 131))       # L1 positive's component
    paint(g1, range(300, 304), range(400, 441))                 # B: a det card's own paint
    paint(g1, range(320, 324), range(600, 641))                 # C: a vis card's own paint
    paint(g1, range(350, 353), range(900, 905))                 # D: 15 cells
    p1 = pano('2001', g1, [inv('mlyh_00001', 102, 334, 'f1'),
                           det('mlyh_00002', 135, 334),           # 0.032 from the projection, disc on L1 paint
                           det('mlyh_00003', 420, 301),
                           vis('mlyh_00004', 620, 321),
                           det('mlyh_00005', 800, 330),           # flag 0: no paint
                           det('mlyh_00006', 902, 351)])          # under 16 cells
    g2 = paint(grid(), range(310, 314), range(200, 241))
    p2 = pano('2002', g2, [det('mlyh_00007', 220, 311)])        # a `none` pano in L1
    p3 = pano('2003', paint(grid(), [100], [5]), empty_ok=1, stratum='E')          # empty, untouched
    p4 = pano('2004', grid(), [det('mlyh_00008', 500, 330, 'not_crosswalk', 'car_roof')])   # sparse, untouched
    return [p1, p2, p3, p4]


def test_builder_is_byte_identical_to_the_merged_file():
    assert hashlib.sha256((hl.REPO / 'scripts/harvest_labels.py').read_bytes()).hexdigest() == BUILDER_SHA256_AT_MERGE


def test_lone_components_promote_and_the_rest_stays(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    base_l = labels(fx.base)
    assert base_l['2002']['supervision'] == 'none'
    out = fx.run()
    l2 = labels(out)
    r1 = by_card(l2['2001'])
    assert [e['card_id'] for e in l2['2001']['positives']] == ['mlyh_00001', 'mlyh_00003', 'mlyh_00004']
    assert r1['mlyh_00003'][1]['why'] == r1['mlyh_00004'][1]['why'] == 'opus_no_inventory'
    assert [e['piece'] for e in l2['2001']['positives']] == [1, 2, 3]
    for cid in ('mlyh_00002', 'mlyh_00005', 'mlyh_00006'):
        assert r1[cid][0] == 'ignores' and r1[cid][1]['why'] == 'crosswalk_no_inventory'
    oc = outcomes(out)
    assert set(oc) == {'mlyh_00003', 'mlyh_00004', 'mlyh_00006', 'mlyh_00007'}      # (a)-(c) only
    assert oc['mlyh_00006']['outcome'] == 'paint_no_piece'
    assert l2['2002']['supervision'] == 'sparse' and by_card(l2['2002'])['mlyh_00007'][0] == 'positives'
    assert (out / 'rampnet/2002.json').exists() and (out / 'pieces/2002.png').exists()
    pc = pieces(out, '2001')
    assert pc[301, 420] == 2 and pc[321, 620] == 3 and pc[334, 110] == 1 and pc[351, 902] == 255
    # untouched panos are byte-identical, every file
    for f in ('rampnet/2003.json', 'pieces/2003.png', 'rampnet/2004.json', 'pieces/2004.png', 'VISTAS_SHA256SUMS'):
        assert (out / f).read_bytes() == (fx.base / f).read_bytes(), f
    base_lines = (fx.base / 'labels.jsonl').read_text().splitlines()
    out_lines = (out / 'labels.jsonl').read_text().splitlines()
    assert [a == b for a, b in zip(base_lines, out_lines)] == [False, False, True, True]
    man = json.loads((out / 'MANIFEST.json').read_text())
    assert man['label_set'] == 'L2'
    assert man['counts']['supervision'] == {'empty': 1, 'sparse': 3}
    assert man['counts']['promotion']['promoted_cards'] == 3
    ns = (out / 'next_stage_candidates.csv').read_text()
    assert 'mlyh_00003' not in ns and 'mlyh_00007' not in ns and 'mlyh_00006' in ns and 'mlyh_00002' in ns
    # the base build still verifies with its own pinned code after the post-pass ran beside it
    hl.main(['--root', str(fx.root), '--opus-results', str(fx.root / 'opus/results/r.jsonl'),
             '--out', str(fx.base), '--check'])
    # and the L2 build verifies too
    hp.main(fx.args('--out', str(out), '--count-window', '1', '50', *PLAIN, '--check'))


def test_manifest_records_code_pins_and_rule(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    out = fx.run()
    man = json.loads((out / 'MANIFEST.json').read_text())
    code = man['promoter']['code_sha256']
    assert {'scripts/harvest_promote.py', 'scripts/harvest_labels.py', 'geo.py'} <= set(code)
    assert code['scripts/harvest_labels.py'] == BUILDER_SHA256_AT_MERGE
    assert man['base']['sha256sums_sha256'] == _sha(fx.base / 'SHA256SUMS')
    assert {'sheet_b', 'sheet_b_draw', 'amendment', 'clarifications', 'cards', 'records'} <= set(man['inputs'])
    rule = man['rule']
    assert rule['merge_radius'] == 0 and rule['l1_positive_radius'] == 0
    assert rule['duplicate_rule'] == 'provisional'
    assert 'PROMOTE_WHY' in rule['constants'] and 'R_OPUS' not in rule['constants']
    assert man['constants'] == json.loads((fx.base / 'MANIFEST.json').read_text())['constants']
    sums = dict(reversed(line.split('  ', 1)) for line in (out / 'SHA256SUMS').read_text().splitlines())
    assert set(sums) == {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()} - {'SHA256SUMS'}


def test_det_card_id_sorting_before_the_inv_card_keeps_l1_order(tmp_path):
    g = paint(grid(), range(330, 340), range(100, 111))
    paint(g, range(330, 340), range(250, 261))
    paint(g, range(300, 304), range(600, 641))
    p = pano('2010', g, [det('mlyh_00100', 620, 301), inv('mlyh_00101', 105, 334, 'f1'),
                         inv('mlyh_00102', 255, 334, 'f2')])
    fx = Fx(tmp_path, [p])
    base_rec = labels(fx.base)['2010']
    out = fx.run()
    rec = labels(out)['2010']
    assert [e['card_id'] for e in rec['positives']] == ['mlyh_00101', 'mlyh_00102', 'mlyh_00100']
    assert rec['positives'][:2] == base_rec['positives']
    bp, op = pieces(fx.base, '2010'), pieces(out, '2010')
    for n in (1, 2):
        assert ((bp == n) == (op == n)).all()
    assert op[301, 620] == 3
    js = json.loads((out / 'rampnet/2010.json').read_text())
    assert js['supervision']['point_ids'] == ['mlyh:mlyh_00101', 'mlyh:mlyh_00102', 'mlyh:mlyh_00100']


def _scenario_rejected(with_projections):
    g = paint(grid(), range(300, 304), range(300, 701))                 # one long bar
    cards = [det('mlyh_00200', 400, 301), det('mlyh_00201', 500, 301)]   # eligible, rejected
    unc = []
    if with_projections:
        cards.append(inv('mlyh_00202', 301, 301, 'f1'))                   # L1: paint_no_piece (share < 16)
        unc = [(cx(303), ry(301), 'f2')]                                   # an uncarded projection beside it
    return [pano('2020', g, cards, unc)]


@pytest.mark.parametrize('with_projections,verdict', [(False, 'not_crosswalk'), (True, 'not_crosswalk'),
                                                      (False, 'cant_tell')])
def test_rejected_seed_keeps_its_share_and_nobody_inherits_it(tmp_path, with_projections, verdict):
    fx = Fx(tmp_path, _scenario_rejected(with_projections))
    base_rec = labels(fx.base)['2020']
    if with_projections:
        assert by_card(base_rec)['mlyh_00202'][1]['why'] == 'paint_no_piece'
    fx.write_sheet_b({'mlyh_00201': verdict})
    out = fx.run()
    rec = labels(out)['2020']
    assert [e['card_id'] for e in rec['positives']] == ['mlyh_00200']
    piece = pieces(out, '2020') == 1
    cols = np.flatnonzero(piece.any(axis=0))
    assert cols.max() <= 451 and piece[301, 440]                      # the rejected card's share is not taken
    if with_projections:
        assert cols.min() >= 340                                        # the projections were seeds too
    else:
        assert cols.min() < 340
    oc = outcomes(out)
    assert oc['mlyh_00201']['outcome'] == hp.REJECT_WHYS[verdict]
    rej = by_card(rec)['mlyh_00201'][1]
    assert rej['why'] == 'crosswalk_no_inventory' and rej['on_promoted_component'] is True
    diag = json.loads((out / 'MANIFEST.json').read_text())['counts']['promotion']['diagnostics']
    assert diag['candidates_sharing_component_with_rejected_seed'] == 1
    assert diag['components_split_among_2plus_candidate_seeds'] == 1


def _bar_negative(shift):
    """A bar whose piece point lies 0.043 above a negative that is 0.064 from the card point."""
    g = paint(grid(), range(330, 334), range(400 + shift, 501 + shift))
    return [pano('2030', g, [det('mlyh_00300', 402 + shift, 331),
                             det('mlyh_00301', 450 + shift, 375, 'not_crosswalk', 'car_roof')])]


@pytest.mark.parametrize('shift', [0, -450])                        # -450 puts the piece point on the seam
def test_negative_near_the_piece_point_keeps_the_card_ignore(tmp_path, shift):
    fx = Fx(tmp_path, _bar_negative(shift))
    base_rec = labels(fx.base)['2030']
    neg = base_rec['negatives']
    assert [e['card_id'] for e in neg] == ['mlyh_00301']               # L1 keeps the negative
    assert hl.dist_w(cx(402 + shift), ry(331), cx(450 + shift), ry(375)) > hl.R_OPUS
    out = fx.run(window=('0', '50'))
    assert outcomes(out)['mlyh_00300']['outcome'] == 'promotion_near_negative'
    rec = labels(out)['2030']
    assert rec['negatives'] == neg and rec['positives'] == []
    assert (out / 'labels.jsonl').read_text() == (fx.base / 'labels.jsonl').read_text()


def test_negative_whose_disc_reaches_the_piece_across_the_seam(tmp_path):
    g = paint(grid(), range(330, 334), range(940, 1024))
    fx = Fx(tmp_path, [pano('2031', g, [det('mlyh_00310', 950, 331),
                                        det('mlyh_00311', 20, 331, 'not_crosswalk', 'car_roof')])])
    assert [e['card_id'] for e in labels(fx.base)['2031']['negatives']] == ['mlyh_00311']
    out = fx.run(window=('0', '50'))
    oc = outcomes(out)['mlyh_00310']
    assert oc['outcome'] == 'promotion_near_negative'
    assert hl.dist_w(float(oc['x']), float(oc['y']), cx(20), ry(331)) > hl.R_OPUS   # only the wrapped disc


def test_unsure_card_on_a_promoted_component_adds_no_ignore_point(tmp_path):
    g = paint(grid(), range(300, 304), range(400, 481))
    fx = Fx(tmp_path, [pano('2040', g, [det('mlyh_00400', 410, 301),
                                        det('mlyh_00401', 470, 301, 'unsure', 'other'),
                                        det('mlyh_00402', 440, 340, 'unsure', 'other')])])
    base_u = by_card(labels(fx.base)['2040'])['mlyh_00401'][1]
    assert base_u['on_positive_component'] is False
    out = fx.run()
    rec = labels(out)['2040']
    u = by_card(rec)['mlyh_00401'][1]
    assert u['on_positive_component'] is False and u['on_promoted_component'] is True
    assert by_card(rec)['mlyh_00402'][1]['on_promoted_component'] is False
    js = json.loads((out / 'rampnet/2040.json').read_text())
    assert js['supervision']['ignore_points'] == [[round(cx(440), 6), round(ry(340), 6)]]


def _scenario_duplicates():
    g = paint(grid(), range(300, 304), range(380, 461))
    p1 = pano('2050', g, [det('mlyh_00500', 400, 301), vis('mlyh_00501', 441, 301)])
    g2 = paint(grid(), range(330, 340), range(300, 311))
    paint(g2, range(330, 340), range(336, 347))
    p2 = pano('2051', g2, [inv('mlyh_00510', 305, 334, 'f1'), det('mlyh_00511', 341, 334)])
    g3 = paint(grid(), range(330, 340), range(600, 611))
    paint(g3, range(330, 340), range(636, 647))                  # two components 0.035 apart: never merged
    p3 = pano('2052', g3, [det('mlyh_00520', 605, 334), vis('mlyh_00521', 641, 334)])
    return [p1, p2, p3]


def test_duplicates_plain_split_and_the_provisional_merge(tmp_path):
    fx = Fx(tmp_path, _scenario_duplicates())
    plain = fx.run('plain')
    lp = labels(plain)
    assert [e['card_id'] for e in lp['2050']['positives']] == ['mlyh_00500', 'mlyh_00501']
    assert [e['card_id'] for e in lp['2051']['positives']] == ['mlyh_00510', 'mlyh_00511']
    d = json.loads((plain / 'MANIFEST.json').read_text())['counts']['promotion']
    assert d['diagnostics']['promoted_pairs_within_r_opus'] == 2
    assert d['diagnostics']['promoted_pairs_within_r_opus_same_component'] == 1
    assert d['diagnostics']['promoted_points_within_r_opus_of_l1_positive'] == 1
    merged = fx.run('merged', '--merge-radius', '0.05', '--l1-positive-radius', '0.05')
    lm = labels(merged)
    pos = lm['2050']['positives']
    assert len(pos) == 1 and pos[0]['card_id'] == 'mlyh_00500'
    assert pos[0]['merged_card_ids'] == ['mlyh_00500', 'mlyh_00501']
    assert pos[0]['piece_px'] == 81 * 4 and abs(pos[0]['x'] - cx(420)) < 0.5 / W     # the union's point
    assert [e['card_id'] for e in lm['2052']['positives']] == ['mlyh_00520', 'mlyh_00521']
    assert [e['card_id'] for e in lm['2051']['positives']] == ['mlyh_00510']
    oc = outcomes(merged)
    assert oc['mlyh_00511']['outcome'] == 'promotion_near_l1_positive'
    assert oc['mlyh_00501']['outcome'] == 'promoted' and oc['mlyh_00501']['merged_into'] == 'mlyh_00500'
    items = [json.loads(x) for x in (merged / 'items_mlyh.jsonl').read_text().splitlines()]
    assert {i['key']: i['n_merged'] for i in items}['mlyh:2050'] == [2]
    m = json.loads((merged / 'MANIFEST.json').read_text())['counts']['promotion']
    assert m['promoted_cards'] == 4 and m['promoted_positives'] == 3 and m['merged_groups'] == 1
    # both readings are reported whichever is applied, so the pending rule can be decided on counts
    assert set(m['scenarios']) == set(d['scenarios']) == {'plain', 'proposed'}
    assert m['scenarios'] == d['scenarios']
    assert d['scenarios']['plain']['promoted_positives'] == 5
    assert d['scenarios']['proposed']['promoted_positives'] == 3


def test_seam_component_split_between_two_cards(tmp_path):
    g = paint(grid(), range(300, 304), range(980, 1081))
    fx = Fx(tmp_path, [pano('2060', g, [det('mlyh_00600', 1000, 301), det('mlyh_00601', 1064, 301)])])
    out = fx.run()
    pc = pieces(out, '2060')
    assert pc[301, 1020] == 1 and pc[301, 3] == 1 and pc[301, 40] == 2
    pos = labels(out)['2060']['positives']
    assert all(0.0 <= e['x'] < 1.0 for e in pos)
    assert pos[0]['x'] > 0.9


def test_order_of_cards_and_panos_does_not_matter(tmp_path):
    # column 740 is equally far from both cards, so the watershed's tie rule (earlier seed) decides it
    tie = pano('2070', paint(grid(), range(300, 304), range(700, 781)),
               [det('mlyh_00701', 760, 301), det('mlyh_00700', 720, 301)])
    fx = Fx(tmp_path, _scenario_a() + _scenario_duplicates() + [tie])
    ctx = hp.load_context(hp.parse_args(fx.args('--counts-only')))
    want = hp.canonical(hp.plan_all(ctx.work, ctx.rejected))
    rng = random.Random(3)
    shuffles = [lambda xs: list(reversed(xs))] + [lambda xs: rng.sample(xs, len(xs))] * 3
    for mix in shuffles:
        work = [dict(w, cands=mix(w['cands']), projections=mix(w['projections']), negatives=mix(w['negatives']))
                for w in mix(ctx.work)]
        assert hp.canonical(hp.plan_all(work, ctx.rejected)) == want


def test_two_runs_are_byte_identical(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    a, b = fx.run('a'), fx.run('b')
    fa = sorted(p.relative_to(a).as_posix() for p in a.rglob('*') if p.is_file())
    assert fa == sorted(p.relative_to(b).as_posix() for p in b.rglob('*') if p.is_file())
    for f in fa:
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


# --- refusals -----------------------------------------------------------------------------------


def test_sheet_b_with_a_changed_verdict_is_refused_by_the_file_pin(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    pins = fx.args()
    fx.write_sheet_b({'mlyh_00003': 'not_crosswalk'})                   # same ids, one verdict changed
    with pytest.raises(SystemExit, match='sheet_b'):
        hp.main(pins + ['--out', str(tmp_path / 'o'), '--count-window', '1', '50', *PLAIN])


def test_sheet_b_id_outside_the_pool_is_refused(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    fx.write_sheet_b({}, extra_ids=['mlyh_00001'])                       # an inv card, not in the pool
    with pytest.raises(SystemExit, match='crosswalk_no_inventory'):
        fx.run()


def test_sheet_b_draw_must_come_from_this_base(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    d = json.loads(fx.draw.read_text())
    d['pool_items_sha256_16'] = '0' * 16
    fx.draw.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match='pool'):
        fx.run()


def test_a_changed_base_file_is_refused_before_anything_is_read(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    pins = fx.args()
    p = fx.base / 'labels.jsonl'
    p.write_text(p.read_text() + ' ')
    with pytest.raises(SystemExit, match='labels.jsonl does not match its SHA256SUMS'):
        hp.main(pins + ['--out', str(tmp_path / 'o'), '--count-window', '1', '50', *PLAIN])


def test_missing_pin_and_sealed_path_are_refused(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    a = fx.args('--out', str(tmp_path / 'o'), *PLAIN)
    i = a.index('--expect-sha256')
    with pytest.raises(SystemExit, match='amendment|base|sheet_b|clarifications'):
        hp.main(a[:i] + a[i + 2:])
    with pytest.raises(SystemExit, match='sealed'):
        hp.main(fx.args('--out', str(tmp_path / 'sealed' / 'o'), *PLAIN))


def test_count_window_stops_the_build(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    with pytest.raises(SystemExit, match='window'):
        hp.main(fx.args('--out', str(tmp_path / 'o'), *PLAIN))         # the hashed 900 to 1,208
    assert not (tmp_path / 'o').exists() and not (tmp_path / 'o.partial').exists()


def test_counts_only_writes_nothing_and_reports_both_readings(tmp_path, capsys):
    fx = Fx(tmp_path, _scenario_duplicates())
    before = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*'))
    capsys.readouterr()                                                  # drop the base builder's output
    hp.main(fx.args('--counts-only'))
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob('*')) == before
    rep = json.loads(capsys.readouterr().out)
    assert set(rep['scenarios']) == {'plain', 'proposed'}
    assert rep['window_ok'] is False and rep['promoted_cards'] == 5
    assert rep['diagnostics']['promoted_pairs_within_r_opus'] == 2


def test_identity_check_refuses_a_moved_l1_positive():
    base = {'pano_id': 'p', 'supervision': 'sparse', 'negatives': [], 'ignores': [],
            'positives': [{'card_id': 'a', 'x': 0.1, 'y': 0.6, 'piece': 1, 'piece_px': 20, 'why': 'inventory_paint'}]}
    png = np.zeros((H, W), np.uint8)
    png[300:305, 100:104] = 1
    new = json.loads(json.dumps(base))
    new['positives'].insert(0, {'card_id': 'b', 'x': 0.5, 'y': 0.6, 'piece': 1, 'piece_px': 20,
                                'why': 'opus_no_inventory'})
    with pytest.raises(SystemExit, match='L1 positive'):
        hp.check_pano_identity(base, new, png, png, {'b'})
    new = json.loads(json.dumps(base))
    moved = png.copy()
    moved[300, 104] = 1
    with pytest.raises(SystemExit, match='mask'):
        hp.check_pano_identity(base, new, png, moved, set())
    new['ignores'] = [{'card_id': 'z', 'kind': 'det', 'why': 'unsure', 'x': 0.3, 'y': 0.6}]
    with pytest.raises(SystemExit, match='z'):
        hp.check_pano_identity(base, new, png, png, set())


# --- review 1 ---------------------------------------------------------------------------------------


def _work(g, cands, projections=(), negatives=(), l1=()):
    return {'pid': 'p', 'area': 'a', 'grid': g, 'cands': list(cands), 'projections': list(projections),
            'negatives': list(negatives), 'l1_points': list(l1)}


def _cand(cid, x, y, kind='det'):
    return {'card_id': cid, 'kind': kind, 'x': x, 'y': y}


@pytest.mark.parametrize('rows,cols,col,row,extra', [
    (range(272, 396), [500], 500, 330, None),               # the 9 m cap cuts the stripe
    (range(272, 301), [500], 500, 272, None),               # sliver fallback
    (range(250, 301), [500], 500, 272, None),               # sliver fallback, clipped to the band
    (range(272, 276), range(495, 505), 500, 292, None),     # emptied cap: the whole piece
    (range(262, 283), range(495, 506), 500, 276, None),     # the cap keeps cells above the gate: the clip cuts them
    (range(300, 305), range(503, 506), 500, 302, (range(300, 320), range(512, 520))),   # largest, not nearest
])
def test_piece_rule_equals_the_builders(rows, cols, col, row, extra):
    """The post-pass's localisation is the builder's: one card point as an inv projection through
    harvest_labels.build_pano and as a det card through plan_pano give the same piece."""
    g = paint(grid(), rows, cols)
    if extra:
        paint(g, *extra)
    x, y = cx(col), ry(row)
    c = {'card_id': 'mlyh_1', 'kind': 'inv', 'x': x, 'y': y, 'conf': '', 'feature': 'f',
         'vistas_xw_002': hl.paint_near(g, x, y), 'verdict': 'crosswalk', 'reason_category': 'none'}
    res = hl.build_pano('p', g, [{'x': x, 'y': y, 'feature': 'f', 'card_id': 'mlyh_1'}], [c])
    want = res.pieces == 1
    assert want.any()
    got = hp.plan_pano(_work(g, [_cand('mlyh_2', x, y)]), {})['res']['mlyh_2']
    assert got['outcome'] == 'promoted' and (got['piece'] == want).all()


def test_projections_seed_before_cards():
    # column 740 is as far from the projection (720) as from the card (760): the tie goes to the projection
    g = paint(grid(), range(300, 304), range(700, 781))
    r = hp.plan_pano(_work(g, [_cand('c', cx(760), ry(301))], projections=[(cx(720), ry(301), 'f')]), {})
    piece = r['res']['c']['piece']
    assert not piece[301, 740] and piece[301, 741]


def test_negative_distance_wraps_the_seam():
    # piece point near x = 1, negative at x ~ 0.01: 0.040 apart only across the seam, disc off the piece
    g = paint(grid(), range(330, 340), range(1004, 1024))
    neg = (cx(10), ry(370), 'n')
    piece = g.astype(bool)
    px, py = hl.piece_point(piece)
    assert hl.dist_w(px, py, neg[0], neg[1]) < hl.R_OPUS and not hp.disc_touches(neg[0], neg[1], piece)
    r = hp.plan_pano(_work(g, [_cand('c', cx(1013), ry(334))], negatives=[neg]), {})
    assert r['res']['c']['outcome'] == 'promotion_near_negative'


def _merge_plan(l1=(), negatives=()):
    a = np.zeros((H, W), bool)
    a[300:304, 400:421] = True
    b = np.zeros((H, W), bool)
    b[300:304, 421:442] = True
    res = {k: {'outcome': 'promoted', 'comp': 1, 'piece': m, 'x': hl.piece_point(m)[0], 'y': hl.piece_point(m)[1]}
           for k, m in (('a', a), ('b', b))}
    return {'pid': 'p', 'res': res, 'negatives': list(negatives), 'l1_points': list(l1), 'diag': {}}, a | b


def test_merged_point_near_an_l1_positive_or_a_negative_is_counted():
    plan, union = _merge_plan()
    ux, uy = hl.piece_point(union)
    near = (ux, uy + 2 * 0.0495)                                  # 0.0495 from the union's point
    plan, _ = _merge_plan(l1=[near])
    for k in ('a', 'b'):                                          # but more than 0.05 from each card's
        assert hl.dist_w(plan['res'][k]['x'], plan['res'][k]['y'], *near) > 0.05
    sc = hp.scenario_counts({'p': plan}, 0.05, 0.05)
    assert sc['merged_groups'] == 1 and sc['merged_points_near_l1_positive'] == 1
    assert hp.scenario_counts({'p': plan}, 0.0, 0.0)['merged_points_near_l1_positive'] == 0
    assert hp.scenario_counts({'p': plan}, 0.05, 0.04)['merged_points_near_l1_positive'] == 0   # its own radius
    plan, _ = _merge_plan(negatives=[(near[0], near[1], 'n')])
    assert hp.scenario_counts({'p': plan}, 0.05, 0.05)['merged_points_near_negative'] == 1


@pytest.mark.parametrize('flag', ['near_negative', 'near_l1_positive'])
def test_build_refuses_a_merged_point_the_rule_does_not_settle(tmp_path, monkeypatch, flag):
    fx = Fx(tmp_path, _scenario_duplicates())
    real = hp.apply_duplicates

    def fake(plan, m, l1):
        o, groups = real(plan, m, l1)
        for g in groups:
            g[flag] = len(g['members']) > 1
        return o, groups

    monkeypatch.setattr(hp, 'apply_duplicates', fake)
    ctx = hp.load_context(hp.parse_args(fx.args('--counts-only')))
    promo = hp.promotion_counts(ctx, hp.plan_all(ctx.work, ctx.rejected), 0.05, 0.05, (1, 50))
    assert promo['outcomes']['merged_points_' + flag] >= 1
    with pytest.raises(SystemExit, match='does not settle'):
        fx.run('m', '--merge-radius', '0.05', '--l1-positive-radius', '0.05')


def test_a_build_needs_both_radii_explicitly(tmp_path, capsys):
    fx = Fx(tmp_path, _scenario_a())
    for extra in ((), ('--merge-radius', '0'), ('--l1-positive-radius', '0')):
        with pytest.raises(SystemExit):
            hp.main(fx.args('--out', str(tmp_path / 'o'), '--count-window', '1', '50', *extra))
        assert 'explicitly' in capsys.readouterr().err
    assert not (tmp_path / 'o').exists()
    for flag in ('--merge-radius', '--l1-positive-radius'):
        for bad in ('nan', 'inf', '-0.1'):
            with pytest.raises(SystemExit):
                hp.main(fx.args('--counts-only', flag, bad))
            assert 'finite' in capsys.readouterr().err
    a = hp.parse_args(fx.args('--counts-only', '--merge-radius', '-0.0', '--l1-positive-radius', '-0.0'))
    assert str(a.merge_radius) == str(a.l1_positive_radius) == '0.0'
    with pytest.raises(SystemExit):
        hp.main(fx.args('--out', '', *PLAIN))
    assert 'must name a directory' in capsys.readouterr().err


@pytest.mark.parametrize('what', ['builder_code', 'constants', 'cards', 'records', 'sealed_ids', 'grid', 'draw',
                                  'unrated', 'draw_n', 'draw_n_big'])
def test_input_refusals(tmp_path, monkeypatch, what):
    fx = Fx(tmp_path, _scenario_a())
    match = {'builder_code': 'geo.py', 'constants': 'constants', 'cards': 'cards', 'grid': 'Vistas',
             'draw': 'seeded draw', 'unrated': 'unrated', 'draw_n': 'draw size', 'draw_n_big': 'draw size',
             'records': 'input records', 'sealed_ids': 'input sealed_ids'}[what]
    if what == 'builder_code':
        real = hl._code_hashes
        monkeypatch.setattr(hl, '_code_hashes', lambda: dict(real(), **{'geo.py': '0' * 64}))
    elif what == 'constants':
        monkeypatch.setitem(hl.CONSTANTS, 'R_OPUS', 0.06)
    elif what in ('cards', 'records', 'sealed_ids'):
        p = fx.root / {'cards': 'opus/cards.csv', 'records': 'train/records.jsonl',
                       'sealed_ids': 'selection/sealed_ids.txt'}[what]
        p.write_text(p.read_text() + '\n')
    elif what == 'grid':
        p = fx.root / 'train/vistas/train/2002.png'
        g = np.array(Image.open(p))
        g[0, 0] = 1
        Image.fromarray(g).save(p)
    elif what == 'draw':
        d = json.loads(fx.draw.read_text())
        d['ids'] = list(reversed(d['ids']))
        fx.draw.write_text(json.dumps(d))
    elif what == 'unrated':
        fx.write_sheet_b({'mlyh_00003': None})
    elif what in ('draw_n', 'draw_n_big'):
        d = json.loads(fx.draw.read_text())
        if what == 'draw_n':
            del d['n']
        else:
            d['n'] = d['pool_size'] + 1
        fx.draw.write_text(json.dumps(d))
    with pytest.raises(SystemExit, match=match):
        fx.run()


def test_an_existing_partial_is_refused_not_deleted(tmp_path):
    fx = Fx(tmp_path, _scenario_a())
    (tmp_path / 'o.partial').write_text('not mine')
    with pytest.raises(SystemExit, match='partial'):
        fx.run('o')
    assert (tmp_path / 'o.partial').read_text() == 'not mine'
    (tmp_path / 'd.partial').mkdir()                                     # a plain directory, outside sealed/
    (tmp_path / 'd.partial' / 'f').write_text('x')
    with pytest.raises(SystemExit, match='partial'):
        fx.run('d')
    assert (tmp_path / 'd.partial' / 'f').read_text() == 'x'
    (tmp_path / 'link').symlink_to(tmp_path / 'nowhere')                # a dangling link at --out
    with pytest.raises(SystemExit, match='exists; pick a new --out'):
        fx.run('link')
    sealed = tmp_path / 'sealed'
    (sealed / 'o.partial').mkdir(parents=True)
    with pytest.raises(SystemExit, match='refusing a path inside a sealed directory'):
        hp.main(fx.args('--out', str(sealed / 'o'), *PLAIN))
    assert (sealed / 'o.partial').is_dir()


def test_a_partial_that_appears_during_the_run_is_not_deleted(tmp_path, monkeypatch):
    # another build creates o.partial between this run's existence check and its own mkdir
    fx = Fx(tmp_path, _scenario_a())
    real_mkdir = pathlib.Path.mkdir

    def mkdir(self, *a, **k):
        if self == tmp_path and k.get('exist_ok'):
            real_mkdir(tmp_path / 'o.partial')
            (tmp_path / 'o.partial' / 'theirs').write_text('x')
        return real_mkdir(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, 'mkdir', mkdir)
    with pytest.raises(SystemExit, match='appeared meanwhile'):
        fx.run('o')
    assert (tmp_path / 'o.partial' / 'theirs').read_text() == 'x'


def test_build_acts_on_the_rule1_rerun(tmp_path, monkeypatch):
    # with step 3 switched off, the near-negative card is promoted and the build's rule-1 re-run refuses
    fx = Fx(tmp_path, _bar_negative(0))
    monkeypatch.setattr(hp, 'near_negative', lambda *a: False)
    with pytest.raises(SystemExit, match='negative_near_positive'):
        fx.run(window=('0', '50'))


def test_near_negative_uses_the_builders_margin():
    piece = np.zeros((H, W), bool)
    piece[300:304, 500:504] = True
    px, py = hl.piece_point(piece)
    assert hp.near_negative(px, py, piece, [(px + 0.0500015, py, 'n')])
    assert not hp.near_negative(px, py, piece, [(px + 0.0501, py, 'n')])


def test_held_hash_and_next_stage_are_asserted(tmp_path, monkeypatch):
    held = pano('2005', paint(grid(), range(330, 340), range(100, 111)),
                [inv('mlyh_00050', 105, 334, 'f5', 'not_crosswalk', 'lane_marking')])     # held for sheet A
    fx = Fx(tmp_path, _scenario_a() + [held])
    assert list((fx.base / 'held').iterdir())
    with monkeypatch.context() as m:
        m.setattr(hp, 'next_stage_lines', lambda lines, promoted: lines[:1])
        with pytest.raises(SystemExit, match='next_stage_candidates'):
            fx.run('n1')
    with monkeypatch.context() as m:
        m.setattr(hl, 'piece_hash', lambda mask: '0' * 12)
        with pytest.raises(SystemExit, match='held pieces'):
            fx.run('n2')


def test_rule1_rerun_uses_the_builders_margin():
    img = np.zeros((H, W), np.uint8)
    img[300:304, 500:504] = 1
    px, py = hl.piece_point(img == 1)
    ctx = types_ns(cards={'n': {'x': str(px + 0.0500015), 'y': str(py)}})
    rec = {'positives': [{'x': px, 'y': py}], 'negatives': [{'card_id': 'n'}]}
    assert hp.rule1_demotes(ctx, rec, img) == ['n']
    ctx.cards['n']['x'] = str(px + 0.0501)
    assert hp.rule1_demotes(ctx, rec, img) == []
    # the trainer-disc half: 0.054 from the point, but 25 px from the end of a long piece
    img[300:304, 504:561] = 1
    px, py = hl.piece_point(img == 1)
    rec = {'positives': [{'x': px, 'y': py}], 'negatives': [{'card_id': 'n'}]}
    ctx.cards['n'] = {'x': str(cx(585)), 'y': str(ry(301))}
    assert hl.dist_w(cx(585), ry(301), px, py) > hl.R_OPUS + hl.DEMOTE_EPS
    assert hp.rule1_demotes(ctx, rec, img) == ['n']


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def test_identity_check_refuses_changed_negatives_and_supervision():
    base = {'pano_id': 'p', 'supervision': 'sparse', 'positives': [], 'ignores': [],
            'negatives': [{'card_id': 'n', 'x': 0.2, 'y': 0.6, 'why': 'opus_not_crosswalk'}]}
    png = np.zeros((H, W), np.uint8)
    new = json.loads(json.dumps(base))
    new['negatives'][0]['x'] = 0.21
    with pytest.raises(SystemExit, match='negatives'):
        hp.check_pano_identity(base, new, png, png, set())
    new = dict(json.loads(json.dumps(base)), supervision='empty')
    with pytest.raises(SystemExit, match='supervision'):
        hp.check_pano_identity(base, new, png, png, set())
