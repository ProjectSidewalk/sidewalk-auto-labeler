"""scripts/corner_labels.py (issue #169) on synthetic corners: the NA-read rule, pano choice
(range, the opt-in view test, newest date), the projection round trip through geo, the exported record
and its PS payload, the registry's rule-produced NoCurbRamp spec, the ranked-CSV join, the
seeded sample, and the pre-registered score. CPU only, no network, no torch."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import pytest

import corner_inventory as ci
import corner_labels as cl
import geo
import send_to_ps
from detectors import NADIR_MASK_Y, ps_pixel
from detectors import registry

LAT0, LNG0 = 45.6, -122.6
EMPTY = {'Available': 0, 'NA_noramp': 0, 'NA_typed': 0, 'RMV': 0, 'Expired/Removed': 0,
         'other': 0}
STATE_KEYS = [f'{a}/{v}' for a in ci.ARMS for v in ci.VARIANTS]


def at(e, n, lat0=LAT0, lng0=LNG0):
    """(lat, lng) e metres east and n metres north of (lat0, lng0)."""
    return geo.LocalFrame(lat0, lng0).to_latlng(e, n)


def pano(heading, e=0.0, n=0.0, date='2020-01', run='base'):
    lat, lng = at(e, n)
    return {'lat': lat, 'lng': lng, 'heading': heading, 'capture_date': date,
            'width': 16384, 'height': 8192, 'source': 'gsv', 'run': run}


def args(**kw):
    base = dict(arm='fusion', variant='primary', na_read='discount', max_range_m=25.0,
                min_view_m=3.0, top_k=3, camera_height_m=2.5, hemisphere_deg=None)
    base.update(kw)
    return SimpleNamespace(**base)


def corner(idx, e, n, state='absent', inv=None, panos=()):
    lat, lng = at(e, n)
    return {'corner': idx, 'lat': lat, 'lng': lng, 'start_deg': 0.0, 'width_deg': 90.0,
            'wide': False, 'state': dict.fromkeys(STATE_KEYS, state),
            'inv_counts': dict(EMPTY, **(inv or {})), 'inventory': [],
            'pano_ids_25': list(panos), 'n_panos_25': len(panos), 'n_panos_15': len(panos),
            'nearest_pano_m': 5.0}


class NoSites:
    def nearest(self, lat, lng):
        return None


# ------------------------------------------------------------------------ the rule

@pytest.mark.parametrize('inv, discount, count', [
    ({}, False, False),
    ({'NA_noramp': 3}, False, True),
    ({'NA_typed': 1}, True, True),
    ({'Available': 1}, True, True),
    ({'RMV': 1}, True, True),
    ({'Expired/Removed': 1, 'NA_noramp': 1}, True, True),
    ({'other': 1}, True, True),
])
def test_inventory_excludes_under_both_reads(inv, discount, count):
    counts = dict(EMPTY, **inv)
    assert cl.inventory_excludes(counts, 'discount') is discount
    assert cl.inventory_excludes(counts, 'count') is count


def test_inventory_excludes_refuses_an_unknown_read():
    with pytest.raises(ValueError):
        cl.inventory_excludes(EMPTY, 'clean')


def test_na_read_is_required_on_the_cli():
    with pytest.raises(SystemExit):
        cl.main(['build', '--corners', 'x', '--run-dir', 'y', '--out', 'z'])


# ---------------------------------------------------------------------- pano choice

def _view_panos():
    return {
        'ok': pano(0.0),                     # at the origin facing north: dead ahead
        'side': pano(90.0, e=0, n=0),        # facing east: point at 90 deg
        'behind': pano(180.0),               # facing south: point dead behind
        'near': pano(0.0, n=8.5),            # 1.5 m away
        'far': pano(0.0, n=-20.0),           # 30 m away
        'nopose': dict(pano(0.0), heading=None),
    }


def test_candidate_views_range_and_no_view_test_by_default():
    """Since 2026-11-05 a pano facing away is a candidate: a GSV equirect sees behind the car
    as well as ahead, and PS's pixel key wraps x."""
    lat, lng = at(0, 10)               # the corner point, 10 m north of the origin
    panos = _view_panos()
    cands, rej = cl.candidate_views(lat, lng, list(panos) + ['missing'], panos)
    assert sorted(c['pano_id'] for c in cands) == ['behind', 'ok', 'side']
    assert rej == {'no_pose': 2, 'too_far': 1, 'too_near': 1, 'behind': 0}
    ok = next(c for c in cands if c['pano_id'] == 'ok')
    assert ok['dist_m'] == pytest.approx(10.0, abs=1e-6) and ok['off_axis_deg'] < 1e-6
    back = next(c for c in cands if c['pano_id'] == 'behind')
    assert back['off_axis_deg'] == pytest.approx(180.0, abs=1e-6)
    # ...and it projects: the point lands on the seam, x 0 or 1 (PS wraps it modulo width)
    proj = cl.project(panos['behind'], lat, lng)
    assert min(proj.x_norm, 1.0 - proj.x_norm) == pytest.approx(0.0, abs=1e-6)


def test_candidate_views_opt_in_hemisphere_rejects_a_rear_pano():
    lat, lng = at(0, 10)
    panos = _view_panos()
    cands, rej = cl.candidate_views(lat, lng, list(panos), panos, hemisphere_deg=90.0)
    assert sorted(c['pano_id'] for c in cands) == ['ok', 'side']      # 90 deg is still forward
    assert rej['behind'] == 1
    cands, rej = cl.candidate_views(lat, lng, list(panos), panos, hemisphere_deg=45.0)
    assert [c['pano_id'] for c in cands] == ['ok'] and rej['behind'] == 2


def test_build_refuses_a_bad_hemisphere():
    with pytest.raises(SystemExit, match='hemisphere'):
        cl.cmd_build(SimpleNamespace(max_range_m=25.0, hemisphere_deg=0.0))


def test_choose_pano_prefers_newest_among_top_k():
    c = [{'pano_id': 'a', 'dist_m': 4.0, 'capture_date': '2014-08'},
         {'pano_id': 'b', 'dist_m': 9.0, 'capture_date': '2014-08'},
         {'pano_id': 'c', 'dist_m': 12.0, 'capture_date': '2022-07'},
         {'pano_id': 'd', 'dist_m': 20.0, 'capture_date': '2024-01'}]
    chosen, runners = cl.choose_pano(c, top_k=3)
    assert chosen['pano_id'] == 'c'                    # newest of a, b, c; d is not top-3
    assert [r['pano_id'] for r in runners] == ['a', 'b', 'd']
    assert cl.choose_pano(c, top_k=1)[0]['pano_id'] == 'a'
    assert cl.choose_pano(c, top_k=4)[0]['pano_id'] == 'd'
    # same date: nearest wins
    same = [dict(x, capture_date='2020-01') for x in c]
    assert cl.choose_pano(same)[0]['pano_id'] == 'a'
    assert cl.choose_pano([]) == (None, [])


def test_min_view_excludes_near_panos_from_the_choice():
    lat, lng = at(0, 10)
    panos = {'near': pano(0.0, n=8.0, date='2024-01'), 'far': pano(0.0, date='2010-01')}
    cands, rej = cl.candidate_views(lat, lng, panos, panos, min_view_m=3.0)
    assert cl.choose_pano(cands)[0]['pano_id'] == 'far' and rej['too_near'] == 1


# ----------------------------------------------------------------------- projection

@pytest.mark.parametrize('heading, x, y', [(0.0, 0.5, 0.6), (123.4, 0.31, 0.55),
                                           (300.0, 0.7, 0.58)])
def test_projection_round_trips_through_geo(heading, x, y):
    p = pano(heading, e=3.0, n=-2.0)
    pose = geo.pano_pose({'lat': p['lat'], 'lng': p['lng'], 'camera_heading': heading,
                          'camera_pitch': None, 'camera_roll': None, 'source': 'gsv'})
    g = geo.detection_ground_point(pose, x, y, camera_height=2.5, apply_pose=False)
    proj = cl.project(p, g.lat, g.lng, camera_height_m=2.5)
    assert (proj.x_norm, proj.y_norm) == (pytest.approx(x, abs=1e-9), pytest.approx(y, abs=1e-9))


# ----------------------------------------------------------------------------- build

def unit(corners, typ='residential', name='vancouver:res:n1'):
    return {'unit': name, 'type': typ, 'corners': corners}


def test_build_proposals_counts_every_reason():
    panos = {'p': pano(0.0)}
    units = [unit([
        corner(0, 0, 10, panos=['p']),                                  # proposed
        corner(1, 0, 12, inv={'NA_noramp': 1}, panos=['p']),            # proposed under discount
        corner(2, 0, 14, inv={'Available': 1}, panos=['p']),            # excluded
        corner(3, 0, -10, panos=['p']),                                 # behind: proposed
        corner(5, 0, 40, panos=['p']),                                  # 40 m -> no candidate
        corner(4, 5, 10, state='present', panos=['p']),                 # not absent
    ]), unit([corner(0, 0, 8, panos=['p'])], typ='mid_block', name='vancouver:mid:m000001')]
    props, unl, counts = cl.build_proposals(units, panos, NoSites(), args())
    assert [p['key'] for p in props] == ['vancouver:res:n1#0', 'vancouver:res:n1#1',
                                         'vancouver:res:n1#3']
    assert counts['residential'] == {'corners': 6, 'absent': 5, 'excluded_inventory': 1,
                                     'dropped_no_sidewalk': 0, 'no_candidate': 1,
                                     'dropped_projection': 0, 'proposed': 3}
    assert [(r['corner'], r['reason']) for r in unl] == [(2, 'inventory'), (5, 'no_candidate')]
    p = props[0]
    assert p['pano']['pano_id'] == 'p' and p['label_type'] == 'NoCurbRamp'
    assert p['x_normalized'] == pytest.approx(0.5, abs=1e-6)
    assert p['source']['inventory']['status'] == 'none'
    assert p['rule']['na_read'] == 'discount'

    props, _unl, counts = cl.build_proposals(units, panos, NoSites(), args(na_read='count'))
    assert [p['key'] for p in props] == ['vancouver:res:n1#0', 'vancouver:res:n1#3']
    assert counts['residential']['excluded_inventory'] == 2

    # the opt-in forward hemisphere turns the rear corner back into no_candidate
    props, unl, counts = cl.build_proposals(units, panos, NoSites(), args(hemisphere_deg=90.0))
    assert [p['corner'] for p in props] == [0, 1]
    assert [(r['corner'], r['reason']) for r in unl] == [(2, 'inventory'), (3, 'no_candidate'),
                                                         (5, 'no_candidate')]


def test_build_proposals_applies_a_sidewalk_layer():
    class Walks:
        def has_sidewalk(self, lat, lng):
            return lat < at(0, 11)[0]
    panos = {'p': pano(0.0)}
    units = [unit([corner(0, 0, 10, panos=['p']), corner(1, 0, 12, panos=['p'])])]
    props, unl, counts = cl.build_proposals(units, panos, NoSites(), args(), Walks())
    assert [p['corner'] for p in props] == [0]
    assert unl[0]['reason'] == 'no_sidewalk' and counts['residential']['dropped_no_sidewalk'] == 1


def test_sidewalk_presence_reads_geojson(tmp_path):
    a, b = at(-20, 5), at(20, 5)          # an east-west sidewalk 5 m north of the origin
    gj = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'properties': {},
          'geometry': {'type': 'LineString', 'coordinates': [[a[1], a[0]], [b[1], b[0]]]}}]}
    path = tmp_path / 'walks.geojson'
    path.write_text(json.dumps(gj), encoding='utf-8')
    sp = cl.SidewalkPresence(path, radius_m=10.0)
    assert sp.has_sidewalk(*at(0, 12)) and not sp.has_sidewalk(*at(0, 20))


def test_sidewalk_presence_keeps_only_the_named_statuses(tmp_path):
    """A city layer that digitizes street sides without a sidewalk (Vancouver WA STATUS 'NA')
    must not count those as sidewalk: --sidewalk-keep filters them out."""
    def line(n, status):
        a, b = at(-20, n), at(20, n)
        return {'type': 'Feature', 'properties': {'STATUS': status},
                'geometry': {'type': 'LineString', 'coordinates': [[a[1], a[0]], [b[1], b[0]]]}}
    gj = {'type': 'FeatureCollection', 'features': [line(5, 'Available'), line(40, 'NA')]}
    path = tmp_path / 'walks.geojson'
    path.write_text(json.dumps(gj), encoding='utf-8')
    assert cl.SidewalkPresence(path).has_sidewalk(*at(0, 40))
    keep = cl.parse_keep(['STATUS=Available,Pathway'])
    sp = cl.SidewalkPresence(path, keep=keep)
    assert (sp.n_features_in_file, sp.n_features) == (2, 1)
    assert sp.has_sidewalk(*at(0, 5)) and not sp.has_sidewalk(*at(0, 40))
    with pytest.raises(SystemExit, match='no sidewalk geometry'):
        cl.SidewalkPresence(path, keep={'STATUS': {'RMV'}})
    with pytest.raises(SystemExit, match='FIELD=V1,V2'):
        cl.parse_keep(['STATUS'])


# ---------------------------------------------------------------------------- export

PROV = {'model_id': 'corner-rule@0123456789ab', 'model_training_date': '11-05-2026',
        'api_version': '1.0.0', 'model_repo': cl.RULE_REPO, 'model_revision': '0' * 40}


def block(pid, heading=0.0):
    p = pano(heading)
    return {'panorama_id': pid, 'lat': p['lat'], 'lng': p['lng'], 'camera_heading': heading,
            'width': 16384, 'height': 8192, 'source': 'launch', 'links': [], 'history': []}


def proposal(key, pid, x, y, rank=None):
    u, c = key.split('#')
    return {'key': key, 'unit': u, 'corner': int(c), 'stratum': 'residential',
            'pano': {'pano_id': pid, 'width': 16384, 'height': 8192},
            'x_normalized': x, 'y_normalized': y, 'rank': rank, 'source': {'k': key}}


def test_export_one_line_per_pano_and_its_payload():
    props = [proposal('u1#1', 'P', 0.4, 0.6), proposal('u1#0', 'P', 0.6, 0.8),
             proposal('u2#0', 'Q', 0.5, 0.55)]
    lines = cl.export_lines(props, {(None, 'P'): block('P'), (None, 'Q'): block('Q')}, PROV)
    assert [ln['pano']['panorama_id'] for ln in lines] == ['P', 'Q']
    line = lines[0]
    assert line['label_type'] == 'NoCurbRamp' and line['label_types'] == ['NoCurbRamp']
    assert line['models']['NoCurbRamp']['model_training_date'] == '11-05-2026'
    assert line['models']['NoCurbRamp']['model_id'].startswith('corner-rule@')
    assert [d['corner'] for d in line['detections']] == ['u1#0', 'u1#1']
    assert all(d['label_type'] == 'NoCurbRamp' and d['confidence'] == 1.0
               for d in line['detections'])
    assert registry.record_types(line) == ['NoCurbRamp']

    parts = send_to_ps.split_record(line)
    assert [t for t, _ in parts] == ['NoCurbRamp']
    payload = parts[0][1]
    assert payload['label_type'] == 'NoCurbRamp'
    assert payload['model_training_date'] == '11-05-2026'
    # y 0.8 is past the nadir mask; the rule's spec does not mask (mask_rig False)
    assert 0.8 > NADIR_MASK_Y
    assert payload['labels'] == [
        {'pano_x': ps_pixel(0.6, 0.8, 16384, 8192)[0], 'pano_y': ps_pixel(0.6, 0.8, 16384, 8192)[1],
         'confidence': 1.0},
        {'pano_x': ps_pixel(0.4, 0.6, 16384, 8192)[0], 'pano_y': ps_pixel(0.4, 0.6, 16384, 8192)[1],
         'confidence': 1.0}]
    assert 'source' not in json.dumps(payload['labels'])
    assert send_to_ps.transform_record(line, label_type='NoCurbRamp')['labels'] == payload['labels']


def test_export_orders_lines_by_best_rank():
    props = [proposal('a#0', 'P', .5, .6, rank=None), proposal('b#0', 'Q', .5, .6, rank=2),
             proposal('c#0', 'R', .5, .6, rank=1)]
    lines = cl.export_lines(props, {(None, k): block(k) for k in 'PQR'}, PROV)
    assert [ln['pano']['panorama_id'] for ln in lines] == ['R', 'Q', 'P']
    assert [ln['detections'][0]['rank'] for ln in lines] == [1, 2, None]


def test_rule_provenance_needs_a_commit():
    good = {'tool': {'git_sha': 'a' * 40}, 'rule_version_date': '2026-11-05'}
    p = cl.rule_provenance(good)
    assert p['model_id'] == 'corner-rule@' + 'a' * 12 and p['model_training_date'] == '11-05-2026'
    assert set(p) == set(registry.PROVENANCE_KEYS)
    with pytest.raises(SystemExit):
        cl.rule_provenance({'tool': {'git_sha': 'unknown'}})


# -------------------------------------------------------------------------- registry

def test_registry_no_curb_ramp_is_rule_produced():
    s = registry.spec_for('NoCurbRamp')
    assert s.module is None and s.mask_rig is False
    assert s.operational_confidence <= cl.CONFIDENCE
    assert registry.parse_types('CurbRamp,NoCurbRamp') == ['CurbRamp', 'NoCurbRamp']
    with pytest.raises(registry.NoDetectorError, match='scripts/corner_labels.py'):
        registry.load_detectors(['NoCurbRamp'])
    with pytest.raises(registry.NoDetectorError):
        registry.load_detectors(['CurbRamp', 'NoCurbRamp'])   # refused before any import


# ------------------------------------------------------------------------------ rank

def test_rank_joins_on_the_ps_pixel(tmp_path):
    props = [proposal('a#0', 'P', 0.25, 0.6), proposal('b#0', 'P', 0.75, 0.55),
             proposal('c#0', 'Q', 0.5, 0.6)]
    xa, ya = ps_pixel(0.25, 0.6, 16384, 8192)
    xb, yb = ps_pixel(0.75, 0.55, 16384, 8192)
    csv_path = tmp_path / 'ranked.csv'
    csv_path.write_text(f'pano_id,pano_x,pano_y,score\nP,{xa},{ya},0.2\nP,{xb},{yb},0.9\n'
                        f'Q,1,1,0.5\n', encoding='utf-8')
    ranked = cl.rank_proposals(props, cl.read_ranked_csv(csv_path))
    assert [(p['key'], p['rank'], p['rank_score']) for p in ranked] == [
        ('a#0', 2, 0.2), ('b#0', 1, 0.9), ('c#0', None, None)]


def test_ranked_csv_refuses_conflicting_rows(tmp_path):
    p = tmp_path / 'r.csv'
    p.write_text('pid,x,y,s\nP,1,2,0.5\nP,1,2,0.6\n', encoding='utf-8')
    with pytest.raises(SystemExit):
        cl.read_ranked_csv(p, 'pid', 'x', 'y', 's')
    with pytest.raises(SystemExit):
        cl.read_ranked_csv(p)                       # default columns missing


# ----------------------------------------------------------------------- sample/score

def test_sample_is_seeded_and_refuses_a_short_population():
    props = [{'key': f'u{i}#0'} for i in range(150)]
    a, b = cl.draw_sample(props, 100, 169), cl.draw_sample(list(reversed(props)), 100, 169)
    assert a == b and len(set(a)) == 100
    with pytest.raises(SystemExit):
        cl.draw_sample(props[:50], 100, 169)


def _verdicts(rows):
    units = {}
    for u, c, v, kind in rows:
        units.setdefault(u, {'blind': {}})['blind'][str(c)] = {'verdict': v, 'absent_kind': kind}
    return {'units': units}


def test_score_not_scored_below_100_or_without_a_drawn_sample():
    props = [{'key': f'u{i}#0', 'unit': f'u{i}', 'corner': 0, 'stratum': 'residential'}
             for i in range(10)]
    v = _verdicts([(f'u{i}', 0, 'absent', None) for i in range(8)] +
                  [('u8', 0, 'cant_tell', None)])
    res = cl.score(props, v)
    assert res['n'] == 8 and res['cant_tell'] == 1 and res['n_rated'] == 9
    assert res['verdict'].startswith('NOT SCORED') and 'sample not drawn' in res['verdict']
    res = cl.score(props, v, sample_keys=[p['key'] for p in props])
    assert res['verdict'].startswith('NOT SCORED (n = 8 < 100)')


def test_score_wilson_on_a_drawn_100_corner_sample():
    props = [{'key': f'u{i}#0', 'unit': f'u{i}', 'corner': 0, 'stratum': 'arterial'}
             for i in range(110)]
    rows = ([(f'u{i}', 0, 'absent', 'curb_no_ramp') for i in range(93)] +
            [(f'u{i}', 0, 'absent', 'no_sidewalk') for i in range(93, 95)] +
            [(f'u{i}', 0, 'present', None) for i in range(95, 100)] +
            [(f'u{i}', 0, 'cant_tell', None) for i in range(100, 110)])
    res = cl.score(props, _verdicts(rows), sample_keys=[p['key'] for p in props])
    lo, hi = ci.wilson(95, 100)
    assert res['n'] == 100 and res['precision'] == 0.95
    assert res['wilson95'] == [round(lo, 4), round(hi, 4)]
    assert res['wilson95'][0] == pytest.approx(0.8882, abs=1e-4)
    assert res['cant_tell_share'] == round(10 / 110, 4)
    assert res['label_precision'] == 0.93 and res['absent_kinds']['no_sidewalk'] == 2
    assert res['verdict'].startswith('PASS')
    rows[0:10] = [(f'u{i}', 0, 'present', None) for i in range(10)]
    res = cl.score(props, _verdicts(rows), sample_keys=[p['key'] for p in props])
    assert res['precision'] == 0.85 and res['verdict'].startswith('FAIL')


# ------------------------------------------- reserve and sequential stop rule (#183)

def _rate(keys, reads):
    """A verdicts file whose blind reads are `reads`, in sample order (None = unrated)."""
    return _verdicts([(k.rsplit('#', 1)[0], int(k.rsplit('#', 1)[1]), v, None)
                      for k, v in zip(keys, reads) if v])


def test_sample_records_the_reserve_and_the_look_design(tmp_path):
    (tmp_path / 'p.jsonl').write_text(''.join(json.dumps({'key': f'u{i:03d}#0'}) + '\n'
                                              for i in range(300)), encoding='utf-8')

    def sample(name, *flags):
        with redirect_stdout(io.StringIO()):
            cl.main(['sample', '--proposals', str(tmp_path / 'p.jsonl'), '--out',
                     str(tmp_path / name / 'sample.csv'), *flags])
        return json.loads((tmp_path / name / 'sample.json').read_text(encoding='utf-8'))
    legacy = sample('a')                            # no new flag: the #169 record, unchanged
    assert legacy['schema'].endswith('/1') and set(legacy) == {
        'schema', 'drawn_at', 'seed', 'n', 'population', 'proposals', 'rule', 'sample'}
    seq = sample('b', '--looks', '40,60,80,100', '--reserve', '15')
    assert seq['schema'].endswith('/2') and (seq['n'], seq['reserve'], seq['drawn']) == (100, 15, 115)
    drawn = cl.read_sample(tmp_path / 'b' / 'sample.csv')
    # 115 distinct corners, and the first 100 are the reserve-free draw at the same seed
    assert len(set(drawn)) == 115 and drawn[:100] == cl.read_sample(tmp_path / 'a' / 'sample.csv')
    d = seq['design']
    assert [(b['n'], b['pass_min_absent'], b['fail_max_absent']) for b in d['looks']] == [
        (40, 39, 32), (60, 58, 52), (80, 76, 72), (100, 93, 92)]
    assert d['z'] == 2.192
    assert d['operating_characteristics'][0] == {'p': 0.85, 'p_pass': 0.0234, 'expected_n': 52.6}
    # the issue's 0.912 / 0.871 are z = 1.96; at the calibrated z 39 of 40 still passes
    assert ci.wilson(40, 40)[0] == pytest.approx(0.9124, abs=1e-4)
    assert ci.wilson(39, 40)[0] == pytest.approx(0.8712, abs=1e-4)
    assert cl.rule_passes(39, 40, d['z']) and not cl.rule_passes(38, 40, d['z'])
    assert cl.check_design(seq, tmp_path / 'b' / 'sample.csv') == []
    seq['design']['looks'][0]['pass_min_absent'] = 38             # edited after the draw
    assert any('looks' in p for p in cl.check_design(seq, tmp_path / 'b' / 'sample.csv'))
    with pytest.raises(SystemExit, match='exists'):               # a sample is drawn once
        sample('b', '--looks', '40,60,80,100', '--reserve', '15')
    (tmp_path / 'b' / 'sample.csv').unlink()                       # either file alone refuses
    with pytest.raises(SystemExit, match='sample.json exists'):
        sample('b', '--looks', '40,60,80,100', '--reserve', '15')
    (tmp_path / 'a' / 'sample.json').unlink()
    with pytest.raises(SystemExit, match='sample.csv exists'):
        sample('a')
    with pytest.raises(SystemExit, match='only 300 proposals; cannot draw 315'):
        sample('c', '--looks', '100,200,300', '--reserve', '15')
    with pytest.raises(SystemExit, match='final look'):           # no design lowers n below 100
        sample('c', '--looks', '40,60,80', '--reserve', '15')
    with pytest.raises(SystemExit, match='final look'):
        sample('c', '--n', '40', '--reserve', '3')
    for flags, match in [(('--looks', '40,100', '--n', '100'), 'do not pass --n'),
                         (('--reserve', '-1'), 'reserve must be >= 0'),
                         (('--looks', '40,40,100'), 'strictly increasing'),
                         (('--n', '0', '--reserve', '15'), 'n must be >= 1'),
                         (('--n', '0'), 'n must be >= 1')]:
        with pytest.raises(SystemExit, match=match):
            sample('c', *flags)
    assert not (tmp_path / 'c').exists()


def test_a_sequential_sample_json_is_checked_before_scoring(tmp_path):
    """score's sample_design -> check_design on a real 40/60/80/100 draw: every field a hand
    edit could change is caught, as a refusal and not a traceback."""
    (tmp_path / 'p.jsonl').write_text(''.join(json.dumps({'key': f'u{i:03d}#0'}) + '\n'
                                              for i in range(300)), encoding='utf-8')
    csv_path, sj_path = tmp_path / 'sample.csv', tmp_path / 'sample.json'
    with redirect_stdout(io.StringIO()):
        cl.main(['sample', '--proposals', str(tmp_path / 'p.jsonl'), '--out', str(csv_path),
                 '--looks', '40,60,80,100', '--reserve', '15'])
    good, good_csv = sj_path.read_bytes(), csv_path.read_bytes()

    def design(edit=None, bundle='b'):
        sj = json.loads(good)
        if edit:
            edit(sj)
        sj_path.write_text(json.dumps(sj), encoding='utf-8')
        return cl.sample_design(SimpleNamespace(sample=str(csv_path), bundle=bundle))

    assert design()['json_sha256'] == ci.sha256_file(sj_path)
    assert design(lambda sj: sj['design'].update(correction='reworded'))   # prose, not the rule
    assert design(lambda sj: sj.update(design=None)) is None                 # read as legacy
    for edit, match in [
            (lambda sj: sj['design'].update(z=2.191), 'design z'),
            (lambda sj: sj['design']['rule'].update(precision_min=0.8), 'design rule'),
            (lambda sj: sj['design']['looks'][1].update(fail_max_absent=51), 'design looks'),
            (lambda sj: sj.update(drawn=114), '115 sample rows'),
            (lambda sj: sj.update(reserve=14), '115 sample rows'),        # n + reserve alone
            (lambda sj: sj.pop('n'), 'n must be'),
            (lambda sj: sj.update(n=None), 'n must be'),
            (lambda sj: sj.update(n='100'), 'n must be'),
            (lambda sj: sj.update(n=80, drawn=95), 'final look'),
            (lambda sj: sj.update(reserve=-50, n=165), 'reserve must be'),
            (lambda sj: sj.pop('reserve'), 'reserve must be'),
            (lambda sj: sj.update(reserve=None), 'reserve must be')]:
        with pytest.raises(SystemExit, match=match):
            design(edit)
    with pytest.raises(SystemExit, match='only with --bundle'):
        design(bundle=None)
    rows = good_csv.split(b'\n')
    csv_path.write_bytes(b'\n'.join(rows[:1] + rows[2:3] + rows[1:2] + rows[3:]))  # 2 rows swapped
    with pytest.raises(SystemExit, match='not the sample its sample.json recorded'):
        design()
    csv_path.write_bytes(good_csv)
    sj_path.unlink()
    with pytest.raises(SystemExit, match='does not exist'):
        cl.sample_design(SimpleNamespace(sample=str(csv_path), bundle='b'))


def test_a_bundle_must_serve_a_sequential_sample_in_sample_order(tmp_path):
    csv_path = tmp_path / 'sample.csv'
    csv_path.write_text('unit,corner\nu2,0\nu1,0\nu2,1\n', encoding='utf-8')
    sj_path = csv_path.with_suffix('.json')
    sj_path.write_text(json.dumps({'design': {'z': 1.96}}), encoding='utf-8')
    snap = {'sample': {'json_sha256': ci.sha256_file(sj_path)}}
    in_order = [{'unit': 'u2'}, {'unit': 'u1'}]
    assert cl.design_bundle_problems(snap, in_order, csv_path) == []
    assert any('sample order' in p for p in
               cl.design_bundle_problems(snap, in_order[::-1], csv_path))
    for bad in ({}, {'sample': None}):                  # a problem, not a KeyError
        assert any('not the one the bundle was built from' in p
                   for p in cl.design_bundle_problems(bad, in_order, csv_path))


def test_cant_tell_is_absorbed_by_the_reserve():
    design = cl.make_design([100])                  # one look at 100: the #169 rule, z = 1.96
    keys = [f'u{i:03d}#0' for i in range(103)]      # reserve 3
    reads = ['absent'] * 103
    reads[10] = reads[50] = 'cant_tell'
    seq = cl.sequential_read(keys, _rate(keys, reads[:102]), design)   # last reserve unrated
    assert (seq['decision'], seq['n'], seq['absent']) == ('PASS', 100, 100)
    assert seq['last_sample_position'] == 102 and seq['cant_tell_keys'] == [keys[10], keys[50]]
    assert seq['worst_case']['n'] == 102 and seq['worst_case']['binding'] is False
    assert seq['worst_case']['absent'] == 100 and seq['worst_case']['rule_holds'] is True
    assert seq['worst_case']['precision'] == round(100 / 102, 4)
    # 92 of 100 passes at z = 1.96 by a hair; its two can't-tells counted present do not, and a
    # can't-tell after the stop is outside the window
    edge = ['absent'] * 50 + ['cant_tell'] + ['present'] * 8 + ['absent'] * 42 + ['cant_tell'] * 2
    seq = cl.sequential_read(keys, _rate(keys, edge), design)
    assert (seq['decision'], seq['absent'], seq['last_sample_position']) == ('PASS', 92, 101)
    assert seq['cant_tell_in_window'] == 1 and seq['rated_beyond_stop'] == 2
    assert (seq['worst_case']['n'], seq['worst_case']['rule_holds']) == (101, False)
    reads[70] = reads[102] = 'cant_tell'            # four can't-tells, the last one at the end
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    # ...but 99 absent of 99 decided passes whatever the 100th would have been (review 1)
    assert (seq['decision'], seq['stop'], seq['n'], seq['look_n']) == (
        'PASS', 'reserve exhausted', 99, 100)
    assert seq['precision'] == 0.99 and seq['last_sample_position'] == 103
    # worst case: the 4 can't-tells counted present make 103 decided, and the 1 missing corner
    # is not counted again on top (review 2, H1)
    assert seq['cant_tell_in_window'] == 4 and seq['worst_case']['n'] == 103
    k100 = keys[:100]                               # no reserve: 95 absent, 5 can't-tell
    seq = cl.sequential_read(k100, _rate(k100, ['absent'] * 95 + ['cant_tell'] * 5), design)
    assert (seq['decision'], seq['stop'], seq['precision']) == ('PASS', 'reserve exhausted', 0.95)
    assert (seq['worst_case']['n'], seq['worst_case']['rule_holds']) == (100, True)
    reads[:8] = ['present'] * 8                     # 91 of 99: the 100th decides, so no verdict
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert seq['decision'] is None
    assert seq['verdict'].startswith('NOT SCORED (reserve exhausted: 99 decided')


def test_a_skipped_ahead_rating_is_refused():
    design = cl.make_design([40, 60, 80, 100])
    keys = [f'u{i:03d}#0' for i in range(115)]
    reads = ['absent'] * 5 + [None] * 110
    reads[3] = None
    with pytest.raises(SystemExit, match=r'rate the 1 unit\(s\) before them'):
        cl.sequential_read(keys, _rate(keys, reads), design)
    # u0's second corner (position 6) is served with its first (position 1): rating both is no
    # skip, but position 6 counts only once positions 2-5 are rated
    keys = ['u0#0', 'u1#0', 'u2#0', 'u3#0', 'u4#0', 'u0#1'] + [f'v{i}#0' for i in range(109)]
    reads = ['absent'] + [None] * 4 + ['absent'] + [None] * 109
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert seq['decided_in_prefix'] == 1 and seq['verdict'].startswith('CONTINUE: look 1 of 4')
    # u0 half rated: CONTINUE names u0 (the next unit to rate), not u1
    keys = ['u0#0', 'u1#0', 'u0#1'] + [f'v{i}#0' for i in range(112)]
    seq = cl.sequential_read(keys, _rate(keys, ['absent']), design)
    assert seq['verdict'].endswith('from unit u0')
    # draft verdicts (the unit's `corners` map, before the blind pass is saved) never count
    draft = {'units': {'u0': {'corners': {'0': {'verdict': 'absent'}, '1': {'verdict': 'absent'}}},
                       'u1': {'corners': {'0': {'verdict': 'absent'}}}}}
    seq = cl.sequential_read(keys, draft, design)
    assert (seq['rated'], seq['decided_in_prefix']) == (0, 0)


def test_stop_at_an_early_look():
    design = cl.make_design([40, 60, 80, 100])
    keys = [f'u{i:03d}#0' for i in range(115)]
    reads = ['absent'] * 40 + ['present'] * 5 + ['absent'] * 15 + [None] * 55
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert (seq['decision'], seq['look'], seq['n'], seq['rated_beyond_stop']) == ('PASS', 1, 40, 20)
    reads[:40] = ['absent'] * 32 + ['present'] * 8      # 32 of 40: no later look can pass
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert (seq['decision'], seq['look'], seq['n'], seq['stop']) == ('FAIL', 1, 40, 'look')
    # neither boundary at look 1 (38 of 40), then 58 of 60: PASS at look 2
    reads[:60] = ['absent'] * 38 + ['present'] * 2 + ['absent'] * 20
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert (seq['decision'], seq['look'], seq['n'], seq['absent']) == ('PASS', 2, 60, 58)
    # 36 of 40 continues; four more presents by sample position 48 settle FAIL at look 2
    reads[:60] = ['absent'] * 36 + ['present'] * 4 + ['absent'] * 4 + ['present'] * 4 + \
        ['absent'] * 12
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    # ...at the 8th present (sample position 48), not at 60: no look can pass from there
    assert (seq['decision'], seq['look'], seq['present']) == ('FAIL', 2, 8)
    assert (seq['stop'], seq['n'], seq['last_sample_position']) == ('curtailed', 48, 48)
    assert seq['verdict'].startswith('FAIL before look 2 of 4: 8 present in the first 48')
    # curtailed inside look 1 too, and the stop does not move when rating goes on
    reads[:60] = ['present'] * 8 + ['absent'] * 52
    for cut in (8, 60):
        seq = cl.sequential_read(keys, _rate(keys, reads[:cut]), design)
        assert (seq['decision'], seq['look'], seq['n'], seq['stop']) == ('FAIL', 1, 8, 'curtailed')
    assert seq['rated_beyond_stop'] == 52
    # one present short of curtailment: no verdict until the look
    reads[:60] = ['present'] * 7 + ['absent'] * 25 + [None] * 28
    assert cl.sequential_read(keys, _rate(keys, reads), design)['decision'] is None
    # 39 of 39 decided with corners still unrated: CONTINUE, not a reserve-exhausted PASS
    reads[:60] = ['absent'] * 39 + [None] * 21
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert seq['decision'] is None and seq['verdict'].startswith('CONTINUE: look 1 of 4')
    reads[:60] = ['absent'] * 60
    reads[:40] = ['absent'] * 36 + ['present'] * 4      # neither boundary at look 1
    reads[40:] = [None] * 75
    seq = cl.sequential_read(keys, _rate(keys, reads), design)
    assert seq['decision'] is None and 'look 2 of 4 needs 60' in seq['verdict']


def test_a_look_no_count_can_settle_is_printed_as_such():
    text = cl.design_text(cl.make_design([10, 20, 100]))
    assert 'look 1: n = 10, no count passes, FAIL at <= 2' in text and 'None' not in text
    # ...and in a verdict (review 2, H2): 8 presents first settle FAIL before look 1
    keys = [f'u{i:03d}#0' for i in range(100)]
    seq = cl.sequential_read(keys, _rate(keys, ['present'] * 8), cl.make_design([10, 20, 100]))
    assert seq['stop'] == 'curtailed' and 'no count passes, FAIL <= 2' in seq['verdict']
    assert 'None' not in seq['verdict']
    assert 'look 1: n = 40, no count passes, no count fails yet' in cl.design_text(
        {'z': 2.0, 'correction': '-', 'operating_characteristics': [],
         'looks': [{'look': 1, 'n': 40, 'pass_min_absent': None, 'fail_max_absent': -1}]})
    # a large look step does not overflow (no binomial coefficient in design_oc)
    p_pass, e_n = cl.design_oc(cl.look_boundaries([1050], cl.Z_FIXED), 0.85)
    assert p_pass < 1e-5 and e_n > 0


def test_legacy_169_score_is_unchanged():
    """The committed #169 score through score() (proposals.jsonl is git-ignored, so the
    strata come from the bundle's items). A named subset of keys, so #184's tags block can be
    added without touching this pin."""
    root = cl.REPO_ROOT / 'runs' / 'vancouver'
    b, d = root / 'corner_gallery169_split', root / 'corner_labels169_split' / 'na_discount_sw'
    props = [{'key': c['proposal']['key'], 'unit': i['unit'], 'corner': c['corner'],
              'stratum': i['type']} for i in ci.read_jsonl(b / 'items.jsonl') for c in i['corners']]
    verdicts = json.loads((b / 'verdicts__jonf.json').read_text(encoding='utf-8'))
    res = cl.score(props, verdicts, cl.read_sample(d / 'sample.csv'))
    want = json.loads((d / 'score_gallery169.json').read_text(encoding='utf-8'))
    for k in ('n_rated', 'n', 'present', 'absent', 'cant_tell', 'cant_tell_share', 'precision',
              'wilson95', 'absent_kinds', 'label_precision', 'label_wilson95', 'by_stratum',
              'verdict', 'rated_keys'):
        assert res[k] == want[k], k
    assert json.loads((d / 'sample.json').read_text(encoding='utf-8'))['schema'].endswith('/1')


# ------------------------------------------------------------------ end to end (tmp)

def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def test_build_export_and_dry_run_end_to_end(tmp_path):
    run = tmp_path / 'run'
    _write_jsonl(run / 'results.jsonl', [
        {'detections': [], 'label_type': 'CurbRamp', 'pano': block('P')},
        {'detections': [], 'label_type': 'CurbRamp', 'pano': block('Q', heading=180.0)}])
    _write_jsonl(run / 'sites.jsonl', [{'site_id': 7, 'lat': at(3, 3)[0], 'lng': at(3, 3)[1],
                                        'n_operational': 1,
                                        'members': [{'pano_id': 'P', 'confidence': 0.9}]}])
    (run / 'sites_meta.json').write_text(json.dumps({'params': {'min_confidence': 0.3}}),
                                         encoding='utf-8')
    _write_jsonl(tmp_path / 'corners_full.jsonl', [
        unit([corner(0, 0, 10, panos=['P', 'Q']), corner(1, 6, 10, panos=['P', 'Q'])])])
    out = tmp_path / 'out'
    with redirect_stdout(io.StringIO()):
        cl.main(['build', '--city', 'testcity', '--na-read', 'discount',
                 '--corners', str(tmp_path / 'corners_full.jsonl'), '--run-dir', str(run),
                 '--out', str(out)])
    build = json.loads((out / 'build.json').read_text(encoding='utf-8'))
    assert build['counts']['proposed'] == 2 and build['sidewalk_rule'] == 'not applied'
    assert build['outputs']['proposals']['lines'] == 2 and build['pins'] == 'unpinned city'
    props = ci.read_jsonl(out / 'proposals.jsonl')
    assert build['params']['hemisphere_deg'] is None
    # P and Q stand at the same spot; Q faces away and is still a candidate (tie -> P)
    assert {p['pano']['pano_id'] for p in props} == {'P'}
    assert all(p['source']['n_candidates'] == 2 for p in props)
    assert props[0]['source']['runner_ups'][0]['pano_id'] == "Q"
    assert props[0]['source']['nearest_site']['site_id'] == '7'
    assert (out / 'proposals.jsonl').read_bytes().count(b'\r') == 0

    # with a sidewalk layer: the file's sha256 and the keep filter land in build.json
    a, b = at(-20, 10), at(-1, 10)       # reaches corner 0 (0, 10), not corner 1 (6, 10)
    walks = tmp_path / 'walks.geojson'
    walks.write_text(json.dumps({'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'properties': {'STATUS': s},
         'geometry': {'type': 'LineString', 'coordinates': [[a[1], a[0]], [b[1] + d, b[0]]]}}
        for s, d in (('Available', 0.0), ('NA', 0.001))]}), encoding='utf-8')
    out_sw = tmp_path / 'out_sw'
    with redirect_stdout(io.StringIO()):
        cl.main(['build', '--city', 'testcity', '--na-read', 'discount',
                 '--corners', str(tmp_path / 'corners_full.jsonl'), '--run-dir', str(run),
                 '--out', str(out_sw), '--sidewalk-presence', str(walks),
                 '--sidewalk-radius-m', '3', '--sidewalk-keep', 'STATUS=Available',
                 '--na-read-settled'])
    bsw = json.loads((out_sw / 'build.json').read_text(encoding='utf-8'))
    assert build['params']['na_read_settled'] is False and 'na_read_settlement' not in build['params']
    assert bsw['params']['na_read_settled'] is True and bsw['params']['na_read_is_primary'] is True
    assert bsw['params']['na_read_settlement']['score_json_sha256'] ==         cl.NA_READ_SETTLEMENT['score_json_sha256']
    rule = bsw['sidewalk_rule']
    assert rule['sha256'] == bsw['inputs']['sidewalk_presence']['sha256'] == ci.sha256_file(walks)
    assert rule['keep'] == {'STATUS': ['Available']}
    assert (rule['n_features_in_file'], rule['n_features']) == (2, 1)
    assert bsw['counts']['proposed'] == 1 and bsw['counts']['dropped_no_sidewalk'] == 1

    build['tool']['git_sha'] = 'b' * 40          # the test tree may be uncommitted
    build['tool']['dirty'] = False
    (out / 'build.json').write_text(json.dumps(build), encoding='utf-8')
    with redirect_stdout(io.StringIO()):
        cl.main(['export', '--dir', str(out)])
    lines = ci.read_jsonl(out / 'results.jsonl')
    assert len(lines) == 1 and len(lines[0]['detections']) == 2
    assert send_to_ps.file_label_types(out / 'results.jsonl') == ['NoCurbRamp']
    buf = io.StringIO()
    with redirect_stdout(buf):
        send_to_ps.process_jsonl_file(str(out / 'results.jsonl'), 'https://ps.example/ai/x',
                                      dry_run=True)
    assert '"label_type": "NoCurbRamp"' in buf.getvalue() or 'NoCurbRamp' in buf.getvalue()

    # an edited proposals file is refused
    with open(out / 'proposals.jsonl', 'a', encoding='utf-8') as f:
        f.write('{}\n')
    with pytest.raises(SystemExit, match='rebuild'):
        cl.main(['export', '--dir', str(out)])


def test_build_refuses_a_range_past_the_table():
    with pytest.raises(SystemExit, match='pano_ids_25'):
        cl.cmd_build(SimpleNamespace(max_range_m=30.0))


def test_check_pins():
    rec = {r: {'sha256': s[0] if isinstance(s, tuple) else s}
           for r, s in cl.PINNED_SHA256['vancouver'].items()}
    assert cl.check_pins('vancouver', rec, False) == 'pinned'
    # the #169 revision: the --split-wide corners_full is pinned beside the #241 one
    split = dict(rec, corners_full={'sha256': cl.CORNERS_FULL_SPLIT})
    assert cl.check_pins('vancouver', split, False) == 'pinned'
    assert cl.PINNED_SHA256['vancouver']['corners_full'] == (cl.CORNERS_FULL_241,
                                                            cl.CORNERS_FULL_SPLIT)
    other = dict(rec, corners_full={'sha256': '1' * 64})
    with pytest.raises(SystemExit, match='corners_full'):
        cl.check_pins('vancouver', other, False)
    bad = dict(rec, results={'sha256': '0' * 64})
    with pytest.raises(SystemExit, match='results'):
        cl.check_pins('vancouver', bad, False)
    assert cl.check_pins('vancouver', bad, True).startswith('overridden')


def test_tool_version_names_the_repo_head():
    """Review of #177: provenance names HEAD (the whole tree that built the labels), not the
    last commit touching corner_labels.py."""
    import subprocess
    want = subprocess.run(['git', '-C', str(cl.REPO_ROOT), 'log', '-1', '--format=%H'],
                          capture_output=True, text=True).stdout.strip()
    tv = cl.tool_version()
    assert tv['file'] == 'scripts/corner_labels.py' and tv['git_sha'] == want


def _two_run_setup(tmp_path):
    """Pano P in run A (width 8192) and run B (width 16384); corners seen only from P."""
    runs = {}
    for name, width in (('runA', 8192), ('runB', 16384)):
        d = tmp_path / name
        b = dict(block('P'), width=width, height=width // 2)
        if name == 'runB':
            b = dict(b, panorama_id='P')
        _write_jsonl(d / 'results.jsonl', [{'detections': [], 'label_type': 'CurbRamp',
                                            'pano': b}])
        _write_jsonl(d / 'sites.jsonl', [])
        (d / 'sites_meta.json').write_text(json.dumps({'params': {'min_confidence': 0.3}}),
                                           encoding='utf-8')
        runs[name] = d
    return runs


def _fake_build(out, inputs, proposals_path):
    rec = cl.file_record(proposals_path)
    build = {'schema': cl.BUILD_SCHEMA, 'tool': {'git_sha': 'c' * 40, 'dirty': False},
             'rule_version_date': '2026-11-05',
             'inputs': {role: {'path': str(path), 'sha256': ci.sha256_file(path)}
                        for role, path in inputs.items()},
             'outputs': {'proposals': rec}}
    (out / 'build.json').write_text(json.dumps(build), encoding='utf-8')
    return build


def test_export_takes_the_pano_block_from_the_proposals_run(tmp_path):
    runs = _two_run_setup(tmp_path)
    out = tmp_path / 'out'
    prop = dict(proposal('u#0', 'P', 0.25, 0.6), pano={'pano_id': 'P', 'run': 'runB',
                                                        'width': 16384, 'height': 8192})
    _write_jsonl(out / 'proposals.jsonl', [prop])
    # base run is runA (role `results`); runB is an extra -- first-wins would pick runA
    _fake_build(out, {'results': runs['runA'] / 'results.jsonl',
                      'extra:runB:results': runs['runB'] / 'results.jsonl'},
                out / 'proposals.jsonl')
    with redirect_stdout(io.StringIO()):
        cl.main(['export', '--dir', str(out)])
    line = ci.read_jsonl(out / 'results.jsonl')[0]
    assert line['pano']['width'] == 16384
    payload = send_to_ps.split_record(line)[0][1]
    assert (payload['labels'][0]['pano_x'], payload['labels'][0]['pano_y']) == \
        ps_pixel(0.25, 0.6, 16384, 8192)

    # a run build.json does not record is refused
    prop['pano']['run'] = 'runC'
    _write_jsonl(out / 'proposals.jsonl', [prop])
    _fake_build(out, {'results': runs['runA'] / 'results.jsonl'}, out / 'proposals.jsonl')
    with pytest.raises(SystemExit, match="runC"):
        cl.main(['export', '--dir', str(out)])


def test_rank_then_export_ranked_and_the_mismatch_refusal(tmp_path):
    runs = _two_run_setup(tmp_path)
    out = tmp_path / 'out'
    props = [dict(proposal(f'u{i}#0', 'P', x, 0.6), pano={'pano_id': 'P', 'run': 'runA',
                                                           'width': 8192, 'height': 4096})
             for i, x in enumerate((0.25, 0.75))]
    _write_jsonl(out / 'proposals.jsonl', props)
    _fake_build(out, {'results': runs['runA'] / 'results.jsonl'}, out / 'proposals.jsonl')
    x1, y1 = ps_pixel(0.75, 0.6, 8192, 4096)
    (tmp_path / 'r.csv').write_text(f'pano_id,pano_x,pano_y,score\nP,{x1},{y1},0.9\n',
                                    encoding='utf-8')
    with redirect_stdout(io.StringIO()):
        cl.main(['rank', '--dir', str(out), '--ranked-csv', str(tmp_path / 'r.csv')])
        cl.main(['export', '--dir', str(out), '--proposals',
                 str(out / 'proposals.ranked.jsonl')])
    rank = json.loads((out / 'rank.json').read_text(encoding='utf-8'))
    assert (rank['matched'], rank['unmatched']) == (1, 1)
    dets = ci.read_jsonl(out / 'results.jsonl')[0]['detections']
    assert {d['corner']: d['rank'] for d in dets} == {'u0#0': None, 'u1#0': 1}

    # proposals rebuilt after ranking: rank.json no longer ties the ranked file to build.json
    _write_jsonl(out / 'proposals.jsonl', props[:1])
    _fake_build(out, {'results': runs['runA'] / 'results.jsonl'}, out / 'proposals.jsonl')
    with pytest.raises(SystemExit, match='ranks other proposals'):
        cl.main(['export', '--dir', str(out), '--proposals',
                 str(out / 'proposals.ranked.jsonl')])
    # and an edited ranked file is refused by its own hash
    rank_ok = dict(rank, proposals_sha256=ci.sha256_file(out / 'proposals.jsonl'))
    (out / 'rank.json').write_text(json.dumps(rank_ok), encoding='utf-8')
    with open(out / 'proposals.ranked.jsonl', 'a', encoding='utf-8') as f:
        f.write('{}\n')
    with pytest.raises(SystemExit, match='rebuild'):
        cl.main(['export', '--dir', str(out), '--proposals',
                 str(out / 'proposals.ranked.jsonl')])


def test_load_detectors_refuses_no_curb_ramp_before_any_import(monkeypatch):
    import importlib

    def boom(name, *a, **kw):
        raise AssertionError(f'import of {name} attempted')
    monkeypatch.setattr(importlib, 'import_module', boom)
    with pytest.raises(registry.NoDetectorError):
        registry.load_detectors(['CurbRamp', 'NoCurbRamp'])


def test_points_sort_with_a_null_unit_id():
    c = corner(0, 0, 10, inv={'NA_noramp': 2}, panos=['p'])
    c['inventory'] = [{'unit_id': None, 'class': 'NA_noramp'},
                      {'unit_id': 'CR1', 'class': 'NA_noramp'}]
    props, _u, _c = cl.build_proposals([unit([c])], {'p': pano(0.0)}, NoSites(), args())
    assert props[0]['source']['inventory']['points'] == [[None, 'NA_noramp'],
                                                         ['CR1', 'NA_noramp']]


def test_score_reports_sample_keys_not_in_the_proposals():
    props = [{'key': 'u0#0', 'unit': 'u0', 'corner': 0, 'stratum': 'residential'}]
    res = cl.score(props, _verdicts([('u0', 0, 'absent', None)]),
                   sample_keys=['u0#0', 'zz#1'])
    assert res['n_proposals'] == 1 and res['sample_keys_not_in_proposals'] == ['zz#1']


def test_tag_counts_by_stratum_are_descriptive():
    """#184: blind and final tag tallies per stratum over the corners score() counts, zeros
    listed; None without a tag set; score() itself is unchanged by tags; an unknown id stops."""
    ids = ['unsafe_crossing', 'nothing_to_cross_to']
    props = [{'key': f'u{i}#0', 'unit': f'u{i}', 'corner': 0,
              'stratum': 'arterial' if i < 2 else 'residential'} for i in range(4)]
    v = _verdicts([('u0', 0, 'absent', None), ('u1', 0, 'present', None),
                   ('u2', 0, 'cant_tell', None)])                      # u3 never rated
    plain = cl.score(props, v)
    v['units']['u0']['blind']['0']['tags'] = ['unsafe_crossing']
    v['units']['u1']['blind']['0']['tags'] = ['nothing_to_cross_to', 'unsafe_crossing']
    for u in ('u0', 'u1', 'u2'):
        v['units'][u]['corners'] = json.loads(json.dumps(v['units'][u]['blind']))
    v['units']['u2']['corners']['0']['tags'] = ['nothing_to_cross_to']   # added after the reveal
    assert cl.tag_counts(props, _verdicts([('u0', 0, 'absent', None)])) is None   # no tag set
    with pytest.raises(SystemExit, match='no tag_set_version'):   # fix round 1, nit 8: not silent
        cl.tag_counts(props, v)
    v.update(tag_set_version=1, tag_set=[{'id': t} for t in ids])
    assert cl.score(props, v) == plain                                     # never in precision
    tc = cl.tag_counts(props, v)
    assert tc['tag_ids'] == ids and tc['corners'] == {'all': 3, 'arterial': 2, 'residential': 1}
    assert tc['blind'] == {'all': {'unsafe_crossing': 2, 'nothing_to_cross_to': 1},
                           'arterial': {'unsafe_crossing': 2, 'nothing_to_cross_to': 1},
                           'residential': {'unsafe_crossing': 0, 'nothing_to_cross_to': 0}}
    assert tc['final']['residential'] == {'unsafe_crossing': 0, 'nothing_to_cross_to': 1}
    assert cl.tag_counts(props, v, sample_keys=['u0#0'])['corners'] == {'all': 1, 'arterial': 1}
    # fix round 1, nit 8: without --bundle no validator runs first; a duplicate counts once and
    # a non-list stops. Nit 11: a stratum named 'all' would double-count, so it stops.
    v['units']['u0']['blind']['0']['tags'] = ['unsafe_crossing', 'unsafe_crossing']
    assert cl.tag_counts(props, v)['blind']['all']['unsafe_crossing'] == 2       # u0 once, u1 once
    for bad in (True, False, '', 0, {}, None):          # review 2, nit 4: falsy ones too
        v['units']['u0']['blind']['0']['tags'] = bad
        with pytest.raises(SystemExit, match='not a list of strings'):
            cl.tag_counts(props, v)
    v['units']['u0']['blind']['0']['tags'] = ['unsafe_crossing']
    with pytest.raises(SystemExit, match="stratum named 'all'"):
        cl.tag_counts([dict(props[0], stratum='all')], v)
    v['units']['u0']['blind']['0']['tags'] = ['made_up']
    with pytest.raises(SystemExit, match='made_up'):
        cl.tag_counts(props, v)


def test_na_read_settled_flag_records_the_settlement():
    """Without the flag build.json says what it always said; with it, the gallery 243
    settlement (PR #180) and whether this build's read is the primary one."""
    assert cl.na_read_params(args(na_read='discount')) == {'na_read_settled': False}
    d = cl.na_read_params(args(na_read='discount', na_read_settled=True))
    assert d['na_read_settled'] is True and d['na_read_primary'] == 'discount'
    assert d['na_read_is_primary'] is True
    s = d['na_read_settlement']
    assert s['pr'].endswith('#180') and len(s['score_json_sha256']) == 64
    assert s == cl.NA_READ_SETTLEMENT and s is not cl.NA_READ_SETTLEMENT
    c = cl.na_read_params(args(na_read='count', na_read_settled=True))
    assert c['na_read_settled'] is True and c['na_read_is_primary'] is False


def test_sector_record_phantom_flags_only_from_a_split_inventory():
    old = {'start_deg': 270.0, 'width_deg': 180.0, 'wide': True}
    assert cl.sector_record(old) == old
    new = dict(old, width_deg=90.0, wide=False, phantom_start=False, phantom_end=True)
    assert cl.sector_record(new) == {'start_deg': 270.0, 'width_deg': 90.0, 'wide': False,
                                     'phantom_start': False, 'phantom_end': True}
