"""Pure functions of the Massachusetts pilot (#220): joining, coding, side geometry, the sample, the lists.

No pandas, geopandas or network here, so `tests/test_ma_pilot.py` runs under requirements-test.txt.
Rows are plain dicts. `ma_pilot_panolist.py` and `ma_pilot_crosswalk_cover.py` do the fetching and call this.

Side convention, an ASSUMPTION until photos confirm it: MassDOT's Lt/Rt are left/right when facing the
direction of increasing measure.

`python scripts/ma_pilot_core.py docs/data/ma_pilot/cambridge cambridge` rewrites the derived lists
(`write_lists`) from the committed files alone.
"""
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString

USER_AGENT = 'sidewalk-auto-labeler/ma-pilot (+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)'
GOOGLE_COPYRIGHT = '© Google'      # streetscape-tracker analysis.GOOGLE_COPYRIGHT: exact match, never substring
ROADINV_FIELDS = ['route_id', 'from_measure', 'to_measure', 'Route_System', 'Facility', 'F_F_Class',
                  'Jurisdictn', 'Control', 'Curb', 'Lt_Sidewlk', 'Rt_Sidewlk', 'City', 'St_Name',
                  'Num_Lanes', 'Operation', 'Urban_Type']
LAYER4_FIELDS = ('OBJECTID', 'Event_ID', 'Lt_Sidewlk', 'Rt_Sidewlk', 'Pd_Fc_Type', 'PedestrianFac', 'From_Date')
FFC = {1: 'Interstate', 2: 'Freeway/Expressway', 3: 'Principal Arterial', 4: 'Minor Arterial',
       5: 'Major Collector', 6: 'Minor Collector', 7: 'Local'}
RAMP_FACILITY = {7, 8, 9, 10, 11}  # simple ramp/turn lane, ramps NB/EB and SB/WB, C-D road, tunnel ramp
PRIVATE_JURIS = {'0', 'H'}         # unaccepted by the city, private
# Smallest share of a Road Inventory row a layer-4 event must cover to give the row its widths. In
# Cambridge the shares are 0.000-0.001 (13 rows, events that only touch the row's end) or 0.991 and up
# (3,081 rows), so any value between gives the same join; one half means "covers most of the row".
MIN_OVERLAP = 0.5


def missing(v):
    """None, NaN or an empty CSV cell."""
    return v is None or v == '' or v != v


# ---------------------------------------------------------------- joining and coding

def esri_paths_to_geom(geom):
    """Esri JSON polyline (with M) -> (shapely 2-D geometry, m_increasing or None).

    m_increasing says whether M rises along the vertex order, i.e. whether the drawn direction is the
    route's measure direction, which the Lt/Rt sides refer to. It is None when no part has measures or
    when the parts disagree: one flag cannot then say which side is left.
    """
    lines, rising = [], set()
    for p in (geom or {}).get('paths') or []:
        if len(p) < 2:
            continue
        lines.append(LineString([(v[0], v[1]) for v in p]))
        ms = [v[2] for v in p if len(v) > 2 and not missing(v[2])]
        if len(ms) >= 2 and ms[0] != ms[-1]:
            rising.add(ms[-1] > ms[0])
    if not lines:
        return None, None
    g = lines[0] if len(lines) == 1 else MultiLineString(lines)
    return g, (rising.pop() if len(rising) == 1 else None)


def join_layer4(ri, sw, min_overlap=MIN_OVERLAP):
    """The unit is one Road Inventory row of the town (the inventory is cut at town lines and at
    every attribute change). Attach the current layer-4 sidewalk event on the same route with the
    largest measure overlap: its widths, ids and pedestrian fields. An event covering less than
    `min_overlap` of the row is not attached, and the row has no width. `l4_overlap_frac` is the best
    share found either way. Returns a list of dicts, one per row of `ri`, in order.

    Joining the other way (each layer-4 event to its best town row) is wrong: a long layer-4
    event that only touches the town would carry its whole geometry into it.
    """
    by_route = defaultdict(list)
    for e in sw:
        by_route[e['Route_ID']].append(e)
    rows = []
    for r in ri:
        lo, hi = r['from_measure'], r['to_measure']
        best, ov = None, 0.0
        for e in by_route.get(r['route_id'], ()):
            o = min(hi, e['To_Measure']) - max(lo, e['From_Measure'])
            if o > ov:
                best, ov = e, o
        frac = min(ov / max(hi - lo, 1e-9), 1.0)
        if frac < min_overlap:
            best = None
        rec = {'ri_' + f: r[f] for f in ROADINV_FIELDS[3:]}
        rec.update({'Route_ID': r['route_id'], 'From_Measure': lo, 'To_Measure': hi,
                    '_m_increasing': r['_m_increasing'], 'l4_overlap_frac': round(frac, 3)})
        rec.update({f: None if best is None else best[f] for f in LAYER4_FIELDS})
        rows.append(rec)
    return rows


def road_class(r):
    """Coarse road class used for strata. Paths first, then rows with no functional class, then
    limited access and ramps, then FFC groups."""
    ffc, fac, ctl = r['ri_F_F_Class'], r['ri_Facility'], r['ri_Control']
    if r['ri_Route_System'] == 'B' or fac == 12:
        return 'ped_bike_path'
    if missing(ffc):
        return 'unknown'
    if ffc in (1, 2) or ctl == 1 or fac in RAMP_FACILITY or r['ri_Route_System'] == 'R':
        return 'limited_or_ramp'
    if ffc in (3, 4):
        return 'arterial'
    if ffc in (5, 6):
        return 'collector'
    if str(r['ri_Jurisdictn']) in PRIVATE_JURIS or fac == 14:
        return 'local_private'
    return 'local_public'


def coding(lt, rt):
    """Segment sidewalk coding from the two widths."""
    if missing(lt) or missing(rt):
        return 'not_coded'      # no width on file (no layer-4 event, or a null width)
    if lt == 0 and rt == 0:
        return 'both_0'
    if lt == 0 or rt == 0:
        return 'one_0'
    return 'both_present'


# ---------------------------------------------------------------- side geometry

def bearing_at(line, pt):
    """Compass bearing (deg, 0 = north, 90 = east) of `line` (projected metres, x east, y north) at
    the point nearest `pt`, in the line's vertex order. On a multi-part line the nearest part is used.
    Grid north, which is within 0.3 deg of true north in Cambridge."""
    if isinstance(line, MultiLineString):
        line = min(line.geoms, key=lambda g: g.distance(pt))
    d = line.project(pt)
    a = line.interpolate(max(d - 3, 0))
    b = line.interpolate(min(d + 3, line.length))
    if a.equals(b):
        return None
    return (math.degrees(math.atan2(b.x - a.x, b.y - a.y)) + 360) % 360


def side_heading(seg_bearing_deg, m_increasing, side):
    """Compass heading to look at for `side` ('L' or 'R'): 90 deg to the left or right of the direction
    of increasing measure. None when the bearing or the measure direction is unknown."""
    if side not in ('L', 'R'):
        raise ValueError(f'side must be L or R, not {side!r}')
    if missing(seg_bearing_deg) or missing(m_increasing):
        return None
    along = seg_bearing_deg if m_increasing else seg_bearing_deg + 180
    return round((along + (-90 if side == 'L' else 90)) % 360, 1) % 360


def side_views(panos):
    """One row per (pano, side) with that side's width and its stratum labels."""
    out = []
    for r in panos:
        for side, w in (('L', r['lt_sidewlk']), ('R', r['rt_sidewlk'])):
            if r['coding'] == 'both_0':
                sc = 'zero_on_both_0'
            elif r['coding'] == 'one_0':
                sc = 'zero_on_one_0' if w == 0 else 'present_on_one_0'
            elif r['coding'] == 'both_present':
                sc = 'present_on_both'
            else:
                continue
            out.append({**r, 'side': side, 'side_width_ft': w, 'side_coding': sc,
                        'side_heading_deg': side_heading(r['seg_bearing_deg'], r['m_increasing'], side)})
    return out


OPPOSITE = {'NB': 'SB', 'SB': 'NB', 'EB': 'WB', 'WB': 'EB'}


def same_number(a, b):
    """Are these the two directions of one route number, such as `US3 NB` and `US3 SB`?"""
    (na, _, wa), (nb, _, wb) = a.rpartition(' '), b.rpartition(' ')
    return na == nb and OPPOSITE.get(wa) == wb


def roadways_beside(panos, targets, max_m=40.0, min_m=3.0, along_m=15.0, min_turn=135.0):
    """{pano_id: {'L': {route_id: metres}, 'R': {...}}} for `targets`: the other routes with a road pano on
    each side, and how far to the side the nearest one is.

    It counts when its segment runs at least `min_turn` deg from this one (both in rising measure), and it
    is `min_m` to `max_m` to the side and within `along_m` along the street. Paths are not roads.

    This shows that another roadway lies on that side, no more. When it is the same route number the other
    way (`same_number`), it is the far half of a divided road. Otherwise it may be a ramp or a separate
    street: the turn compares measure directions, not traffic. And only listed panos are searched, so an
    empty side is "none seen", not "none there".
    """
    k_lat = 110_574.0
    k_lon = 111_320.0 * math.cos(math.radians(sum(p['pano_lat'] for p in panos) / max(len(panos), 1)))

    def place(p):
        return p['pano_lon'] * k_lon, p['pano_lat'] * k_lat, p['seg_bearing_deg'] + (0 if p['m_increasing'] else 180)

    def known(p):
        return not missing(p['seg_bearing_deg']) and not missing(p['m_increasing'])

    size = math.hypot(max_m, along_m)
    cells = defaultdict(list)
    for q in panos:
        if known(q) and q['road_class'] != 'ped_bike_path':
            x, y, way = place(q)
            cells[int(x // size), int(y // size)].append((x, y, way, q['route_id']))
    out = {}
    for p in targets:
        seen = out[p['pano_id']] = {'L': {}, 'R': {}}
        if not known(p):
            continue
        x, y, way = place(p)
        s, c = math.sin(math.radians(way)), math.cos(math.radians(way))
        cx, cy = int(x // size), int(y // size)
        for qx, qy, qway, route in (q for i in (-1, 0, 1) for j in (-1, 0, 1) for q in cells.get((cx + i, cy + j), ())):
            ahead, right = (qx - x) * s + (qy - y) * c, (qx - x) * c - (qy - y) * s
            if route != p['route_id'] and abs(ahead) <= along_m and min_m <= abs(right) <= max_m and \
                    abs((qway - way + 180) % 360 - 180) >= min_turn:
                there = seen['R' if right > 0 else 'L']
                there[route] = min(abs(right), there.get(route, max_m))
    return out


def view_sides(sample, panos):
    """Per sample view, whether another roadway lies on the side it looks at. It does when `roadways_beside`
    sees one there from the view's own pano, or from at least half of the listed panos on its segment.
    `same_route_other_way` asks the same of the view's own route number only (`same_number`)."""
    rows = defaultdict(list)
    for p in panos:
        rows[p['segment_id']].append(p)
    beside = roadways_beside(panos, [p for v in sample for p in rows[v['segment_id']]])
    out = []
    for v in sample:
        own = beside[v['pano_id']][v['side']]
        row = [beside[p['pano_id']][v['side']] for p in rows[v['segment_id']]]

        def lies_there(match):
            return any(map(match, own)) or 2 * sum(any(map(match, s)) for s in row) >= len(row)
        near = min(((m, r) for s in ([own] if own else row) for r, m in s.items()), default=(None, None))
        out.append({**{k: v[k] for k in ('view_id', 'side', 'side_coding', 'road_class')},
                    'other_roadway_on_side': lies_there(lambda r: True) or 'none seen',
                    'same_route_other_way': lies_there(lambda r: same_number(v['route_id'], r)) or 'none seen',
                    'seen_from_own_pano': bool(own), 'segment_panos_seeing_one': sum(map(bool, row)),
                    'segment_panos': len(row), 'nearest_route': near[1],
                    'nearest_m': None if near[0] is None else round(near[0], 1)})
    return out


STAGE_ONE_CLASSES = ('arterial', 'local_public')


def stage_one(sample, sides, panos):
    """The first stage of the photo check: every `arterial` and `local_public` view, kept or set aside, and why.

    Set aside: all arterial one-sided zeros, and any view with another roadway on its side. Then come the
    other sides of the one-sided `local_public` views that are kept (`extra_side`): the same panos, so no new
    photo, and each pair tests which side MassDOT calls left."""
    roadway = {s['view_id']: s['other_roadway_on_side'] is True for s in sides}
    by_id = {p['pano_id']: p for p in panos}
    views, extra = [], []
    for v in sample:
        if v['road_class'] not in STAGE_ONE_CLASSES:
            continue
        why = []
        if v['road_class'] == 'arterial' and v['side_coding'] == 'zero_on_one_0':
            why.append('arterial_one_sided_zero')
        if roadway[v['view_id']]:
            why.append('other_roadway_on_side')
        views.append({**v, 'status': 'set_aside' if why else 'kept', 'reason': '+'.join(why)})
        if not why and v['road_class'] == 'local_public' and v['coding'] == 'one_0':
            other, = (s for s in side_views([by_id[v['pano_id']]]) if s['side'] != v['side'])
            extra.append({**other, 'view_id': f"{other['pano_id']}_{other['side']}", 'status': 'extra_side',
                          'reason': 'left_right_pair'})
    return views + extra


# ---------------------------------------------------------------- calibration sample

CLASSES = ['arterial', 'collector', 'local_public', 'local_private', 'limited_or_ramp']   # sampled strata
# Side views per (road class, side coding); 150 in all, 98 of them on a side coded 0, because the
# question is whether 0 means "no sidewalk". Present-side cells are the control (does a width mean
# a sidewalk?), and present_on_one_0 also tests the Lt/Rt convention: its zero side is the other side
# of the same street. Collectors have almost no zero-coded segments in Cambridge (1 both_0, 1 one_0),
# so they get mostly controls. Ped/bike paths (Route_System B) are not sampled: a path is not a street.
SAMPLE_PLAN = {
    'arterial':        {'zero_on_both_0': 15, 'zero_on_one_0': 15, 'present_on_one_0': 8, 'present_on_both': 6},
    'collector':       {'zero_on_both_0': 1, 'zero_on_one_0': 1, 'present_on_one_0': 1, 'present_on_both': 10},
    'local_public':    {'zero_on_both_0': 15, 'zero_on_one_0': 12, 'present_on_one_0': 6, 'present_on_both': 8},
    'local_private':   {'zero_on_both_0': 15, 'zero_on_one_0': 10, 'present_on_one_0': 5, 'present_on_both': 4},
    'limited_or_ramp': {'zero_on_both_0': 12, 'zero_on_one_0': 2, 'present_on_one_0': 2, 'present_on_both': 2},
}
REFILL_FROM = ['local_public', 'arterial']   # where a short cell's remainder goes, same side coding


def calibration_sample(views, classes, seed, max_dist):
    """Stratified sample: road class x side coding, at most one side view per segment, panos
    within max_dist of their segment. Shortfall in a cell moves to the same coding in REFILL_FROM
    classes, then is left unfilled (reported). The order of `views` does not matter."""
    rng = np.random.default_rng(seed)
    pool = sorted((v for v in views if v['dist_m'] <= max_dist and not missing(v['side_heading_deg'])),
                  key=lambda v: (v['pano_id'], v['side']))
    pool = [pool[i] for i in np.argsort(rng.random(len(pool)))]
    picked, used, short = [], set(), {}

    def take(match, n, **extra):
        for v in pool:
            if n == 0:
                break
            if v['segment_id'] not in used and match(v):
                picked.append({**v, 'refill_for': None, **extra})
                used.add(v['segment_id'])
                n -= 1
        return n

    for cls in classes:
        for sc, n in SAMPLE_PLAN[cls].items():
            left = take(lambda v: v['road_class'] == cls and v['side_coding'] == sc, n)
            if left:
                short[(cls, sc)] = left
    for (cls, sc), n in short.items():
        short[(cls, sc)] = take(lambda v: v['side_coding'] == sc and v['road_class'] in REFILL_FROM, n,
                                refill_for=cls)
    for v in picked:
        v['view_id'] = f"{v['pano_id']}_{v['side']}"
    return picked, {f'{c}|{s}': n for (c, s), n in short.items() if n}


# ---------------------------------------------------------------- crosswalk fill

def local_xy(lat, lon, lat0):
    """Equirectangular metres; fine at town scale."""
    k = 111_320.0
    return np.column_stack([np.asarray(lon) * k * math.cos(math.radians(lat0)), np.asarray(lat) * 110_574.0])


def nearest(q, ref, chunk=512):
    """Distance and index of the nearest ref point for each q point (brute force, chunked; no scipy)."""
    d, i = np.empty(len(q)), np.empty(len(q), dtype=int)
    for s in range(0, len(q), chunk):
        dd = np.sqrt(((q[s:s + chunk, None, :] - ref[None, :, :]) ** 2).sum(-1))
        i[s:s + chunk] = dd.argmin(1)
        d[s:s + chunk] = dd[np.arange(len(dd)), i[s:s + chunk]]
    return d, i


# ---------------------------------------------------------------- counts

def count_tables(segs, panos):
    """The counts in `<town>_counts.json` that follow from the segment and sidecar rows alone."""
    def key(v):
        return 'none' if missing(v) else str(v)

    def km(rows):
        return round(sum(r['length_m'] for r in rows) / 1000, 2)

    def groups(rows, *cols):
        g = defaultdict(list)
        for r in rows:
            g['|'.join(key(r[c]) for c in cols)].append(r)
        return dict(sorted(g.items()))

    def n(rows, *cols):
        return {k: len(v) for k, v in groups(rows, *cols).items()}

    def kms(rows, *cols):
        return {k: km(v) for k, v in groups(rows, *cols).items()}

    zero = [r for r in segs if r['coding'] == 'both_0']
    unnamed = [r for r in segs if missing(r['ri_St_Name']) or not r['ri_St_Name'].strip()]
    both = [r for r in segs if not any(missing(r[c]) for c in
                                       ('Lt_Sidewlk', 'Rt_Sidewlk', 'ri_Lt_Sidewlk', 'ri_Rt_Sidewlk'))]
    widths = Counter(r[c] for r in segs for c in ('Lt_Sidewlk', 'Rt_Sidewlk') if not missing(r[c]))
    return {
        'town_rows_with_layer4_match': sum(not missing(r['OBJECTID']) for r in segs),
        'town_rows_layer4_overlap_ge_0.99': sum(r['l4_overlap_frac'] >= 0.99 for r in segs),
        'segments_in_town': len(segs),
        'km_in_town': km(segs),
        'segments_m_increasing': n(segs, '_m_increasing'),
        'widths_comparable_layer4_vs_roadinv': len(both),
        'widths_agree_layer4_vs_roadinv': sum(r['Lt_Sidewlk'] == r['ri_Lt_Sidewlk'] and
                                              r['Rt_Sidewlk'] == r['ri_Rt_Sidewlk'] for r in both),
        'roadinv_coding_where_layer4_null': dict(sorted(Counter(
            coding(r['ri_Lt_Sidewlk'], r['ri_Rt_Sidewlk']) for r in segs if missing(r['Lt_Sidewlk'])).items())),
        'panos_by_road_class': n(panos, 'road_class'),
        'panos_by_coding': n(panos, 'coding'),
        'panos_by_class_x_coding': n(panos, 'road_class', 'coding'),
        'panos_by_ffc': n(panos, 'ffc_name'),
        'segments_by_road_class': n(segs, 'road_class'),
        'km_by_road_class': kms(segs, 'road_class'),
        'segments_by_coding': n(segs, 'coding'),
        'km_by_coding': kms(segs, 'coding'),
        'segments_by_class_x_coding': n(segs, 'road_class', 'coding'),
        'km_by_class_x_coding': kms(segs, 'road_class', 'coding'),
        'segments_by_facility': n(segs, 'ri_Facility'),
        'segments_by_jurisdiction': n(segs, 'ri_Jurisdictn'),
        'segments_by_jurisdiction_x_coding': n(segs, 'ri_Jurisdictn', 'coding'),
        'both_0_unnamed_segments': sum(r['coding'] == 'both_0' for r in unnamed),
        'both_0_unnamed_km': km([r for r in unnamed if r['coding'] == 'both_0']),
        'unnamed_segments_by_coding': n(unnamed, 'coding'),
        'both_0_segments_by_facility': n(zero, 'ri_Facility'),
        'both_0_segments_by_jurisdiction': n(zero, 'ri_Jurisdictn'),
        'both_0_km_by_jurisdiction': kms(zero, 'ri_Jurisdictn'),
        'both_0_segments_by_curb': n(zero, 'ri_Curb'),
        'segments_by_pd_fc_type': n(segs, 'Pd_Fc_Type'),
        'segments_by_pedestrianfac': n(segs, 'PedestrianFac'),
        'width_values_ft': {str(k): widths[k] for k in sorted(widths)},
        'capture_year_of_kept': dict(sorted(Counter(p['capture_date'][:4] for p in panos
                                                    if not missing(p['capture_date'])).items())),
        'side_views_available': len(side_views(panos)),
    }


# ---------------------------------------------------------------- files

NUMERIC = {'pano_lat', 'pano_lon', 'lat', 'lng', 'lon', 'lt_sidewlk', 'rt_sidewlk', 'Lt_Sidewlk', 'Rt_Sidewlk',
           'ri_Lt_Sidewlk', 'ri_Rt_Sidewlk', 'ri_F_F_Class', 'ri_Facility', 'ri_Control', 'ri_Curb', 'Pd_Fc_Type',
           'dist_m', 'along_m', 'seg_bearing_deg', 'side_heading_deg', 'side_width_ft', 'From_Measure',
           'To_Measure', 'OBJECTID', 'l4_overlap_frac', 'length_m', 'nearest_list_m', 'nearest_snapshot_m'}
BOOLEAN = {'m_increasing', '_m_increasing', 'filled'}


def read_rows(path):
    """A committed CSV as typed dicts; an empty cell is None."""
    def cell(k, v):
        if v == '':
            return None
        if k in NUMERIC:
            return float(v)
        return {'True': True, 'False': False}[v] if k in BOOLEAN else v
    with open(path, newline='', encoding='utf-8') as f:
        return [{k: cell(k, v) for k, v in r.items()} for r in csv.DictReader(f)]


def write_rows(path, cols, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, cols, lineterminator='\n', extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


DL_COLS = ['pano_id', 'source', 'lat', 'lng']
VIEW_SIDE_COLS = ['view_id', 'side', 'side_coding', 'road_class', 'other_roadway_on_side',
                  'same_route_other_way', 'seen_from_own_pano', 'segment_panos_seeing_one', 'segment_panos',
                  'nearest_route', 'nearest_m']
STAGE_ONE_COLS = ['view_id', 'pano_id', 'side', 'side_heading_deg', 'side_width_ft', 'side_coding', 'road_class',
                  'status', 'reason']


def dl_row(pano_id, lat, lon):
    return {'pano_id': pano_id, 'source': 'gsv', 'lat': round(lat, 7), 'lng': round(lon, 7)}


def write_lists(out, town):
    """Write the four files that follow from the sidecar, the crosswalk fill and the sample:

    - `<town>_panos_dl.csv`, the full `-c` list: the sidecar's panos, then the fill's;
    - `<town>_calibration_panos_dl.csv`, the `-c` list of the sample's panos only;
    - `<town>_calibration_view_sides.csv`, per sample view, whether another roadway lies on its side;
    - `<town>_calibration_stage_one.csv`, the views of the first stage, kept or set aside.

    Both scripts end with this call, so neither can drop the other's rows and a re-run changes nothing.
    Returns the number of rows in each list.
    """
    out = Path(out)
    side = read_rows(out / f'{town}_panos_sidecar.csv')
    fill_path = out / f'{town}_panos_crosswalk_fill.csv'
    fill = read_rows(fill_path) if fill_path.exists() else []
    sample = read_rows(out / f'{town}_calibration_sample.csv')
    listed = {p['pano_id'] for p in side}
    full = [dl_row(p['pano_id'], p['pano_lat'], p['pano_lon']) for p in side] + \
           [dl_row(p['pano_id'], p['lat'], p['lng']) for p in fill if p['pano_id'] not in listed]
    small = {v['pano_id']: dl_row(v['pano_id'], v['pano_lat'], v['pano_lon']) for v in sample}
    write_rows(out / f'{town}_panos_dl.csv', DL_COLS, full)
    write_rows(out / f'{town}_calibration_panos_dl.csv', DL_COLS, sorted(small.values(), key=lambda r: r['pano_id']))
    sides = view_sides(sample, side)
    write_rows(out / f'{town}_calibration_view_sides.csv', VIEW_SIDE_COLS, sides)
    write_rows(out / f'{town}_calibration_stage_one.csv', STAGE_ONE_COLS, stage_one(sample, sides, side))
    return {'list': len(full), 'calibration': len(small)}


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: python scripts/ma_pilot_core.py <docs/data/ma_pilot/town> <town>')
    print(write_lists(sys.argv[1], sys.argv[2]))
