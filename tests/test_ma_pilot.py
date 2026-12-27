"""Massachusetts pilot (#220): the pure functions in scripts/ma_pilot_core.py, and the committed Cambridge files.

Offline. The side geometry matters most: a swapped left and right would send every rater to the wrong
side of the street, and nothing downstream would show it."""
import hashlib
import json
import math
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, Point

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'scripts'))
import ma_pilot_core as mp  # noqa: E402

DATA = REPO / 'docs/data/ma_pilot/cambridge'


# ------------------------------------------------------------ geometry, hand-worked

@pytest.mark.parametrize('end, bearing, left, right', [
    ((0, 100), 0, 270, 90),        # northbound: west is on the left, east on the right
    ((100, 0), 90, 0, 180),        # eastbound: north, south
    ((0, -100), 180, 90, 270),     # southbound: east, west
    ((-100, 0), 270, 180, 0),      # westbound: south, north
    ((100, 100), 45, 315, 135),
    ((-100, 100), 315, 225, 45),
])
def test_left_and_right_of_a_street(end, bearing, left, right):
    line = LineString([(0, 0), end])
    b = mp.bearing_at(line, Point(end[0] / 2 + 2, end[1] / 2 - 1))
    assert b == pytest.approx(bearing)
    assert (mp.side_heading(b, True, 'L'), mp.side_heading(b, True, 'R')) == (left, right)
    # Measures falling along the drawn line: the street runs the other way, so the sides swap.
    assert (mp.side_heading(b, False, 'L'), mp.side_heading(b, False, 'R')) == (right, left)


def test_side_heading_points_at_the_side_not_only_a_number():
    """Walk 10 m from the street along the heading: the point is left of the direction of travel."""
    line = LineString([(5, 5), (35, 45)])
    for m_increasing, sign in ((True, 1), (False, -1)):
        h = math.radians(mp.side_heading(mp.bearing_at(line, Point(20, 25)), m_increasing, 'L'))
        px, py = 20 + 10 * math.sin(h), 25 + 10 * math.cos(h)
        cross = 30 * (py - 5) - 40 * (px - 5)      # > 0 is left of (5,5) -> (35,45)
        assert cross * sign > 0


@pytest.mark.parametrize('bearing, m', [(None, True), (float('nan'), True), (10.0, None), (10.0, float('nan'))])
def test_unknown_direction_gives_no_heading(bearing, m):
    assert mp.side_heading(bearing, m, 'L') is None


def test_numpy_false_also_flips():
    assert mp.side_heading(10.0, np.bool_(False), 'L') == 100
    with pytest.raises(ValueError):
        mp.side_heading(10.0, True, 'Left')


def test_bearing_is_local_and_uses_the_nearest_part():
    bend = LineString([(0, 0), (0, 100), (100, 100)])            # north, then east
    assert mp.bearing_at(bend, Point(3, 40)) == pytest.approx(0)
    assert mp.bearing_at(bend, Point(60, 97)) == pytest.approx(90)
    assert mp.bearing_at(bend, Point(0, -5)) == pytest.approx(0)      # clamped at the start
    assert mp.bearing_at(bend, Point(105, 100)) == pytest.approx(90)  # and at the end
    parts = MultiLineString([[(0, 0), (0, 100)], [(200, 0), (100, 0)]])   # one north, one west
    assert mp.bearing_at(parts, Point(2, 50)) == pytest.approx(0)
    assert mp.bearing_at(parts, Point(150, 4)) == pytest.approx(270)
    assert mp.bearing_at(LineString([(1, 1), (1, 1)]), Point(0, 0)) is None


def test_esri_measure_direction():
    def path(*ms, x0=0):
        return [[x0 + i, 0, m] for i, m in enumerate(ms)]
    f = mp.esri_paths_to_geom
    assert f({'paths': [path(1.0, 1.5, 2.0)]})[1] is True
    assert f({'paths': [path(2.0, 1.5, 1.0)]})[1] is False
    geom, m = f({'paths': [path(1.0, 2.0), path(2.0, 3.0, x0=5)]})
    assert geom.geom_type == 'MultiLineString' and m is True
    assert f({'paths': [path(2.0, 1.0), path(4.0, 3.0, x0=5)]})[1] is False
    # Parts that disagree have no single left side, even when one part's span is longer.
    assert f({'paths': [path(0.0, 9.0), path(2.0, 1.0, x0=5)]})[1] is None
    assert f({'paths': [[[0, 0], [1, 0]]]})[1] is None
    assert f({'paths': [[[0, 0, 1.0]]]}) == (None, None) == f(None)


def _pano(pid, route, lat, lon, bearing, m=True):
    return {'pano_id': pid, 'route_id': route, 'pano_lat': lat, 'pano_lon': lon, 'seg_bearing_deg': bearing,
            'm_increasing': m}


def test_opposite_carriageway():
    lat, lon = 42.37, -71.11
    east = 20 / (111_320 * math.cos(math.radians(lat)))
    nb, sb = _pano('n', 'US3 NB', lat, lon, 0.0), _pano('s', 'US3 SB', lat, lon - east, 180.0)
    assert mp.opposite_carriageway([nb, sb]) == {'n': 'L', 's': 'L'}     # traffic keeps right
    # Same places, the northbound line drawn against its measures: still the left of its direction.
    assert mp.opposite_carriageway([{**nb, 'seg_bearing_deg': 180.0, 'm_increasing': False}, sb])['n'] == 'L'
    assert mp.opposite_carriageway([nb, {**sb, 'pano_lon': lon + east}])['n'] == 'R'
    for other in ({**sb, 'route_id': 'US1 SB'}, {**sb, 'seg_bearing_deg': 20.0}, {**sb, 'pano_lon': lon - 3 * east},
                  {**sb, 'pano_lat': lat + 0.0003}, {**sb, 'pano_lon': lon}, {**sb, 'm_increasing': None}):
        assert mp.opposite_carriageway([nb, other]) == {}


# ------------------------------------------------------------ join, class, coding

def _ri(lo, hi, route='A'):
    return {**dict.fromkeys(mp.ROADINV_FIELDS), 'route_id': route, 'from_measure': lo, 'to_measure': hi,
            '_m_increasing': True}


def _event(lo, hi, oid, lt=0.0, rt=5.0, route='A'):
    return {**dict.fromkeys(mp.LAYER4_FIELDS), 'Route_ID': route, 'From_Measure': lo, 'To_Measure': hi,
            'OBJECTID': oid, 'Lt_Sidewlk': lt, 'Rt_Sidewlk': rt}


def test_join_takes_the_largest_overlap_on_the_same_route():
    events = [_event(0.0, 0.2, 1), _event(0.2, 1.0, 2, lt=6.0, rt=7.0), _event(0.0, 1.0, 3, route='B')]
    got, = mp.join_layer4([_ri(0.1, 1.0)], events)
    assert (got['OBJECTID'], got['Lt_Sidewlk'], got['Rt_Sidewlk']) == (2, 6.0, 7.0)     # Lt stays left
    assert got['l4_overlap_frac'] == pytest.approx(0.889)


def test_join_needs_the_event_to_cover_half_the_row():
    def join(event_hi, **k):
        got, = mp.join_layer4([_ri(0.0, 1.0)], [_event(-5.0, event_hi, 7)], **k)
        return got['OBJECTID'], got['l4_overlap_frac'], mp.coding(got['Lt_Sidewlk'], got['Rt_Sidewlk'])
    assert join(1e-12) == (None, 0.0, 'not_coded')      # an event that only touches the row's end
    assert join(0.49) == (None, 0.49, 'not_coded')
    assert join(0.5) == (7, 0.5, 'one_0')
    assert join(0.0) == (None, 0.0, 'not_coded')
    assert join(0.49, min_overlap=0.4)[0] == 7
    assert mp.join_layer4([_ri(0.0, 1.0, route='none')], [_event(0, 1, 7)])[0]['OBJECTID'] is None


def test_road_class():
    def cls(**k):
        base = {'F_F_Class': 7.0, 'Facility': 1.0, 'Control': 0.0, 'Route_System': 'L', 'Jurisdictn': '2'}
        return mp.road_class({'ri_' + f: v for f, v in {**base, **k}.items()})
    assert cls() == cls(Jurisdictn=None) == 'local_public'
    assert cls(Jurisdictn='0') == cls(Jurisdictn=0) == cls(Jurisdictn='H') == cls(Facility=14.0) == 'local_private'
    assert cls(F_F_Class=3.0) == cls(F_F_Class=4.0, Jurisdictn='0') == 'arterial'
    assert cls(F_F_Class=5.0) == cls(F_F_Class=6.0) == 'collector'
    assert {cls(F_F_Class=2.0), cls(F_F_Class=3.0, Control=1.0), cls(Facility=8.0),
            cls(Route_System='R')} == {'limited_or_ramp'}
    assert cls(Route_System='B', F_F_Class=None) == cls(Facility=12.0) == 'ped_bike_path'
    assert cls(F_F_Class=None) == cls(F_F_Class=float('nan'), Route_System='R') == 'unknown'


def test_coding():
    assert [mp.coding(*w) for w in ((0, 0), (0, 5), (5, 0), (5, 5), (None, 0), (0, float('nan')))] == \
        ['both_0', 'one_0', 'one_0', 'both_present', 'not_coded', 'not_coded']


def test_side_views_keep_each_width_on_its_own_side():
    base = {'pano_id': 'p', 'seg_bearing_deg': 90.0, 'm_increasing': True}
    left, right = mp.side_views([{**base, 'lt_sidewlk': 0.0, 'rt_sidewlk': 5.0, 'coding': 'one_0'}])
    assert (left['side'], left['side_width_ft'], left['side_coding'], left['side_heading_deg']) == \
        ('L', 0.0, 'zero_on_one_0', 0.0)
    assert (right['side'], right['side_width_ft'], right['side_coding'], right['side_heading_deg']) == \
        ('R', 5.0, 'present_on_one_0', 180.0)
    assert mp.side_views([{**base, 'lt_sidewlk': None, 'rt_sidewlk': 0.0, 'coding': 'not_coded'}]) == []


def test_nearest_across_chunks():
    q, ref = np.array([[0., 0.], [10., 0.], [3., 3.]]), np.array([[3., 4.], [10., 1.]])
    d, i = mp.nearest(q, ref, chunk=2)
    assert d.tolist() == [5.0, 1.0, 1.0] and i.tolist() == [0, 1, 0]


# ------------------------------------------------------------ the committed files

@pytest.fixture(scope='module')
def cam():
    names = ('segments', 'panos_sidecar', 'calibration_sample', 'panos_crosswalk_fill', 'crosswalk_shortfall')
    files = {n: mp.read_rows(DATA / f'cambridge_{n}.csv') for n in names}
    for n in ('counts', 'overlap_correction', 'crosswalk_cover'):
        files[n] = json.loads((DATA / f'cambridge_{n}.json').read_text(encoding='utf-8'))
    return files


def test_segments_follow_from_their_columns(cam):
    segs = cam['segments']
    assert len({r['segment_id'] for r in segs}) == len(segs)
    for r in segs:
        assert r['coding'] == mp.coding(r['Lt_Sidewlk'], r['Rt_Sidewlk']), r['segment_id']
        assert r['road_class'] == mp.road_class(r), r['segment_id']
        assert (r['OBJECTID'] is None) == (r['l4_overlap_frac'] < mp.MIN_OVERLAP), r['segment_id']


def test_counts_follow_from_the_files(cam):
    counts = cam['counts']['counts']
    for k, v in mp.count_tables(cam['segments'], cam['panos_sidecar']).items():
        assert counts[k] == v, k
    assert counts['after_thinning_12m'] == len(cam['panos_sidecar'])
    assert counts['calibration_by_stratum'] == Counter(
        f"{v['road_class']}|{v['side_coding']}" for v in cam['calibration_sample'])


def test_sidecar_agrees_with_its_segments(cam):
    segs = {r['segment_id']: r for r in cam['segments']}
    pairs = {'route_id': 'Route_ID', 'lt_sidewlk': 'Lt_Sidewlk', 'rt_sidewlk': 'Rt_Sidewlk', 'coding': 'coding',
             'road_class': 'road_class', 'ri_Jurisdictn': 'ri_Jurisdictn', 'm_increasing': '_m_increasing'}
    for p in cam['panos_sidecar']:
        s = segs[p['segment_id']]
        assert {a: p[a] for a in pairs} == {a: s[b] for a, b in pairs.items()}, p['pano_id']
        assert p['dist_m'] <= 25 and p['along_m'] <= s['length_m'] + 0.2


def test_sample_sides_and_headings(cam):
    panos = {p['pano_id']: p for p in cam['panos_sidecar']}
    sample = cam['calibration_sample']
    assert len(sample) == len({v['pano_id'] for v in sample}) == len({v['segment_id'] for v in sample}) == 150
    assert sum(v['side_width_ft'] == 0 for v in sample) == 98
    for v in sample:
        both = {s['side']: s for s in mp.side_views([panos[v['pano_id']]])}
        assert {k: v[k] for k in v if k not in ('view_id', 'refill_for')} == \
            {k: both[v['side']][k] for k in v if k not in ('view_id', 'refill_for')}
        assert v['view_id'] == f"{v['pano_id']}_{v['side']}" and v['dist_m'] <= 12


def test_segment_bearings_agree_with_where_the_panos_are(cam):
    """The panos' own coordinates, which the bearing was not computed from: going from a sampled pano
    to its nearest neighbour further along the segment must not run against the stated bearing."""
    by_seg = {}
    for p in cam['panos_sidecar']:
        by_seg.setdefault(p['segment_id'], []).append(p)
    off = []
    for v in cam['calibration_sample']:
        me = next(p for p in by_seg[v['segment_id']] if p['pano_id'] == v['pano_id'])
        near = [p for p in by_seg[v['segment_id']] if p is not me and abs(p['along_m'] - me['along_m']) < 60]
        if near:
            a, b = sorted((me, min(near, key=lambda p: abs(p['along_m'] - me['along_m']))), key=lambda p: p['along_m'])
            (x, y), = mp.local_xy([b['pano_lat']], [b['pano_lon']], 42.37) - \
                mp.local_xy([a['pano_lat']], [a['pano_lon']], 42.37)
            off.append(abs((math.degrees(math.atan2(x, y)) - v['seg_bearing_deg'] + 180) % 360 - 180))
    assert len(off) == 139 and max(off) < 90 and sorted(off)[len(off) // 2] < 2


def test_sample_is_the_seeded_draw(cam):
    """The 150 views were drawn before the overlap correction. Undo it, and the draw gives them back."""
    was = {r['segment_id']: r['was'] for r in cam['overlap_correction']['rows']}
    panos = []
    for p in cam['panos_sidecar']:
        if p['segment_id'] in was:
            w = was[p['segment_id']]
            p = {**p, 'lt_sidewlk': float(w['Lt_Sidewlk']), 'rt_sidewlk': float(w['Rt_Sidewlk']), 'coding': w['coding']}
        panos.append(p)
    views = mp.side_views(panos)
    for order in (views, views[::-1]):
        got, unfilled = mp.calibration_sample(order, mp.CLASSES, 220, 12.0)
        assert unfilled == {}
        assert sorted(got, key=lambda v: v['view_id']) == sorted(
            ({k: v[k] for k in v} | {k: g[k] for g in got if g['view_id'] == v['view_id'] for k in g if k not in v}
             for v in cam['calibration_sample']), key=lambda v: v['view_id'])
    assert not {v['segment_id'] for v in cam['calibration_sample']} & set(was)


def test_overlap_correction_record(cam):
    rec, segs = cam['overlap_correction'], {r['segment_id']: r for r in cam['segments']}
    assert (rec['segments'], rec['panos'], rec['min_overlap']) == (13, 44, mp.MIN_OVERLAP)
    assert len(rec['rows']) == 13 and sum(r['panos'] for r in rec['rows']) == 44
    for r in rec['rows']:
        s = segs[r['segment_id']]
        assert s['coding'] == 'not_coded' and r['was']['coding'] != 'not_coded' and r['l4_overlap_frac'] <= 0.001
        assert r['panos'] == sum(p['segment_id'] == r['segment_id'] for p in cam['panos_sidecar'])


def test_lists_follow_from_the_files_and_a_rewrite_changes_nothing(cam, tmp_path):
    for f in DATA.glob('cambridge_*.csv'):
        shutil.copy(f, tmp_path)
    assert mp.write_lists(tmp_path, 'cambridge') == {'list': 11717, 'calibration': 150}
    for f in DATA.glob('cambridge_*.csv'):
        assert (tmp_path / f.name).read_bytes() == f.read_bytes(), f.name
    small = mp.read_rows(DATA / 'cambridge_calibration_panos_dl.csv')
    assert list(small[0]) == ['pano_id', 'source', 'lat', 'lng'] and {r['source'] for r in small} == {'gsv'}
    assert {r['pano_id'] for r in small} == {v['pano_id'] for v in cam['calibration_sample']}


def test_crosswalk_fill_reaches_every_filled_centroid(cam):
    short, cover = cam['crosswalk_shortfall'], cam['crosswalk_cover']
    assert (len(short), sum(r['filled'] for r in short), len(cam['panos_crosswalk_fill'])) == \
        (cover['short'], cover['filled_from_snapshot'], cover['panos_added']) == (182, 122, 118)
    def xy(rows, lat, lon):
        return mp.local_xy([r[lat] for r in rows], [r[lon] for r in rows], 42.375)
    d_side, _ = mp.nearest(xy(short, 'lat', 'lon'), xy(cam['panos_sidecar'], 'pano_lat', 'pano_lon'))
    d_fill, _ = mp.nearest(xy(short, 'lat', 'lon'), xy(cam['panos_crosswalk_fill'], 'lat', 'lng'))
    assert np.abs(d_side - [r['nearest_list_m'] for r in short]).max() < 0.1
    for r, d in zip(short, d_fill):
        assert not r['filled'] or d == pytest.approx(r['nearest_snapshot_m'], abs=0.1)


def test_doc_hashes_are_the_committed_files():
    text = (REPO / 'docs/ma-pilot.md').read_text(encoding='utf-8')
    rows = dict(re.findall(r'^\| `(cambridge_\w+\.csv)` \| `([0-9a-f]{64})`', text, flags=re.M))
    assert rows == {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in DATA.glob('cambridge_*.csv')}


def test_crosswalk_cover_can_run_twice(tmp_path, monkeypatch):
    """Needs pandas (analysis-only), so CI skips it. The cache is pre-filled, so no request is made."""
    pd = pytest.importorskip('pandas')
    import ma_pilot_crosswalk_cover as cover
    town = tmp_path / 't'
    (town / 'cache').mkdir(parents=True)

    def lat(m):
        return 42.37 + m / 110_574.0
    (town / 'cache/crosswalk_centroids.json').write_text(json.dumps(
        [{'OBJECTID': k, 'XLoc': 'Midblock', 'lon': -71.11, 'lat': lat(100 * k)} for k in range(3)]))
    pd.DataFrame([{'pano_id': i, 'status': 'OK', 'copyright_info': c, 'capture_date': '2026-07-01',
                   'pano_lat': lat(m), 'pano_lon': -71.11}
                  for i, c, m in (('listed', '© Google', 2), ('near', '© Google', 105), ('other', '© X', 201))]
                 ).to_csv(town / 'cache/x_step_20_y.csv.gz', index=False)
    mp.write_rows(town / 't_panos_sidecar.csv', ['pano_id', 'pano_lat', 'pano_lon', 'route_id', 'seg_bearing_deg',
                                                 'm_increasing'],
                  [_pano('listed', 'A NB', lat(2), -71.11, 0.0)])
    (town / 't_calibration_sample.csv').write_text('view_id,pano_id,side,pano_lat,pano_lon\n')
    monkeypatch.setattr(sys, 'argv', ['x', '--town', 't', '--massdot-town', 'T', '--out-root', str(tmp_path)])
    seen = []
    for _ in range(2):
        cover.main()
        seen.append({f.name: f.read_bytes() for f in town.glob('t_*')})
    assert seen[0] == seen[1]
    assert [r['pano_id'] for r in mp.read_rows(town / 't_panos_dl.csv')] == ['listed', 'near']
    assert json.loads(seen[1]['t_crosswalk_cover.json'])['uncovered'] == 1
