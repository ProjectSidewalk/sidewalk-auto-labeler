"""DC ray-caster for whole-face sidewalk truth from planimetric polygons (issue 246, B5 / C4).

Plan 2.2 (docs/data/whole_face/multicity_dc_houston/plan_dc_houston_gt.md) and build plan C4. Kept apart from
gis_face_truth.py (which imports it for the `raycast` subcommand and its selftest) because it is self-contained
geometry. All geometry is metric (EPSG:26985 for DC).

One station every 1 m on a face's trimmed interior casts a ray perpendicular to the +-10 m chord, on that side:

- The ray's origin Q is the PS centerline station P when P lies in the dissolved carriageway R; otherwise P snaps
  to the nearest boundary of R within 4 m (beyond that the station is unobserved). A probe R.contains(Q + eps*u)
  decides whether Q sits on the target-side curb (not inside: c = 0) or the ray must cross the carriageway
  (inside: c = the exit of that first interval).
- c is the exit of the FIRST contiguous carriageway interval along the ray from Q; c > 30 m is unobserved. Rays
  are cast geometrically to 42 m, so the [c, c + 12] window is never truncated.
- The station's class is the first feature met past c within [c, c + window]: sidewalk -> built; a drive / alley /
  parking lot open at the curb (its interval starts within 1 m of c) or another carriageway -> crossing; nothing ->
  absent. Ties at the same distance resolve to crossing. Obstructed areas void a station only on positive-length
  overlap (> 1e-3 m) with [c, d_sw] (built), [c, d_crossing] (crossing) or [c, c + window] (no hit); the
  `window` obstruction mode (r1's rule, a sensitivity run) voids on any overlap with [c, c + window].
- Distances are along the ray from Q; only far_curb uses P: (C - P).u > 13 m with C = Q + c*u.
"""
import math

import numpy as np

STATION_STEP_M = 1.0
CHORD_HALF_M = 10.0
SNAP_MAX_M = 4.0
CURB_MAX_M = 30.0
RAY_LEN_M = 42.0
OPEN_AT_CURB_M = 1.0
EPS_PROBE_M = 1e-3
EPS_OVERLAP_M = 1e-3
FAR_CURB_M = 13.0
FAR_CURB_FACE_SHARE = 0.5     # a face is far_curb when > half its curb-found stations are (build note, not in the plan)
SEAM_CLOSE_M = 0.05
WINDOWS_M = {'primary': 8.0, 'w5': 5.0, 'w12': 12.0}
UNOBSERVED_MAX, OBSERVED_MIN = 0.2, 0.5
FULL_PRESENT, FULL_ABSENT, ABSENT_EVIDENCE = 0.9, 0.1, 0.5

# DC Planimetrics FEATURECODEs (plan 2.2)
CARRIAGEWAY_CODES = (1050, 1090, 1091, 1093)
MEDIAN_CODES = (1055, 1058, 1092)
DRIVE_CODES = (1060, 1065, 1070)
SIDEWALK_CODES = (1480, 1481)
STAIRS_CODES = (1482,)


def ray_intervals(ray, geom):
    """Sorted, merged (start, end) distances along `ray` (a 2-point LineString from its origin) where
    it lies inside `geom`.

    >>> from shapely.geometry import LineString, box
    >>> ray_intervals(LineString([(0, 0), (40, 0)]), box(5, -1, 10, 1).union(box(10, -1, 12, 1)))
    [(5.0, 12.0)]
    >>> ray_intervals(LineString([(0, 0), (40, 0)]), box(50, -1, 60, 1))
    []
    >>> ray_intervals(LineString([(0, 0), (40, 0)]), [box(5, -1, 9, 1), box(8, -1, 12, 1)])   # overlapping list
    [(5.0, 12.0)]
    """
    if geom is None:
        return []
    parts = geom if isinstance(geom, (list, tuple)) else [geom]   # a list = un-dissolved polygons
    out = []
    for p in parts:
        if p.is_empty or not ray.intersects(p):
            continue
        for g in _flat_lines(ray.intersection(p)):
            a, b = ray.project(_point(g.coords[0])), ray.project(_point(g.coords[-1]))
            out.append((min(a, b), max(a, b)))
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(round(a, 6), round(b, 6)) for a, b in merged]


def _flat_lines(g):
    if g.is_empty:
        return []
    if g.geom_type == 'LineString':
        return [g]
    return [x for part in getattr(g, 'geoms', []) for x in _flat_lines(part)]


def _point(c):
    from shapely.geometry import Point
    return Point(c[0], c[1])


def overlap_len(iv, lo, hi):
    """Length of [lo, hi] covered by intervals iv.

    >>> overlap_len([(0, 2), (5, 9)], 1, 6)
    2.0
    """
    return float(sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in iv))


def curb_origin(P, u, carriageway):
    """(Q, c) for a station P casting along unit vector u, or (None, reason).

    >>> from shapely.geometry import Point, box
    >>> R = box(-20, -5, 20, 5)                      # a 10 m wide road along x, centerline y = 0
    >>> q, c = curb_origin(Point(0, 0), (0, 1), R); round(c, 3)
    5.0
    >>> q, c = curb_origin(Point(0, 7), (0, 1), R); (round(q.y, 3), c)    # offset toward the face: snap, c = 0
    (5.0, 0.0)
    >>> q, c = curb_origin(Point(0, -7), (0, 1), R); (round(q.y, 3), round(c, 3))   # offset away: cross the road
    (-5.0, 10.0)
    >>> curb_origin(Point(0, 12), (0, 1), R)
    (None, 'no_carriageway_within_4m')
    """
    from shapely.geometry import LineString, Point
    from shapely.ops import nearest_points
    if carriageway is None or carriageway.is_empty:
        return None, 'no_carriageway_within_4m'
    if carriageway.contains(P):
        Q = P
        inside = True
    else:
        if carriageway.distance(P) > SNAP_MAX_M:
            return None, 'no_carriageway_within_4m'
        Q = nearest_points(carriageway.boundary, P)[0]
        inside = carriageway.contains(Point(Q.x + EPS_PROBE_M * u[0], Q.y + EPS_PROBE_M * u[1]))
        if not inside:
            return Q, 0.0
    ray = LineString([(Q.x, Q.y), (Q.x + RAY_LEN_M * u[0], Q.y + RAY_LEN_M * u[1])])
    iv = ray_intervals(ray, carriageway)
    first = next((b for a, b in iv if a <= 1e-6), None)
    if first is None:
        return Q, 0.0
    return Q, first


def classify_station(c, iv, window=8.0, stairs=False, obstruction='symmetric'):
    """Class of one station from its curb distance c and per-layer intervals along the ray (from Q):
    iv = {'sidewalk', 'stairs', 'drive', 'road', 'obstructed'} -> [(a, b)]. 'road' is the carriageway itself.

    >>> classify_station(5, {'sidewalk': [(7, 9)]})
    'built'
    >>> classify_station(5, {'sidewalk': [(7, 9)], 'drive': [(5, 15)]})     # drive open at the curb, before the walk
    'crossing'
    >>> classify_station(5, {'sidewalk': [(5, 7)], 'drive': [(5, 9)]})      # tie at c: crossing
    'crossing'
    >>> classify_station(5, {'drive': [(9, 20)]})                            # lot behind a lawn
    'absent'
    >>> classify_station(5, {'sidewalk': [(7, 9)], 'obstructed': [(9, 30)]})   # lean touching the back edge only
    'built'
    >>> classify_station(5, {'sidewalk': [(7, 9)], 'obstructed': [(6, 8)]})    # canopy over the walk
    'unobserved'
    >>> classify_station(5, {'sidewalk': [(7, 9)], 'obstructed': [(7.2, 9)]})  # canopy over the walk only
    'unobserved'
    >>> classify_station(5, {'sidewalk': [(5, 7)], 'drive': [(5.000002, 9)]})  # near-tie: crossing
    'crossing'
    >>> classify_station(5, {'obstructed': [(10, 12)]})                      # canopy over grass, no hit
    'unobserved'
    >>> classify_station(5, {'drive': [(5, 15)], 'obstructed': [(8, 14)]})   # tree beyond a crossing at c
    'crossing'
    >>> classify_station(5, {'sidewalk': [(7, 9)], 'obstructed': [(6, 9)]}, obstruction='asymmetric')
    'built'
    >>> classify_station(5, {'obstructed': [(10, 12)]}, obstruction='asymmetric')
    'unobserved'
    >>> classify_station(5, {'drive': [(5, 15)], 'obstructed': [(0, 42)]})     # canopy over the crossing point
    'unobserved'
    >>> classify_station(5.0004, {'drive': [(5.0004, 15)], 'obstructed': [(5.0004, 15)]})
    'unobserved'
    >>> classify_station(5, {'stairs': [(6, 8)]}), classify_station(5, {'stairs': [(6, 8)]}, stairs=True)
    ('absent', 'built')
    >>> classify_station(5, {'road': [(0, 5), (11, 20)]})                    # another carriageway within 8 m
    'crossing'
    """
    lo, hi = c, c + window
    obs = iv.get('obstructed', [])
    walks = list(iv.get('sidewalk', [])) + (list(iv.get('stairs', [])) if stairs else [])
    cands = []
    for a, b in walks:
        if b > lo + 1e-9 and a <= hi:
            cands.append((_q(max(a, lo)), 1, 'built', min(b, hi)))   # index 3: raw end used by the obstruction test
    for a, b in iv.get('drive', []):
        if b > lo + 1e-9 and a <= lo + OPEN_AT_CURB_M:
            cands.append((_q(max(a, lo)), 0, 'crossing', max(a, lo)))
    for a, b in iv.get('road', []):
        if a > lo + 1e-9 and a <= hi:
            cands.append((_q(a), 0, 'crossing', a))
    if not cands:
        return 'unobserved' if overlap_len(obs, lo, hi) > EPS_OVERLAP_M else 'absent'
    _, _, cls, end = min(cands, key=lambda k: k[:2])     # rounded distance only breaks ties
    if cls == 'built':
        if obstruction == 'asymmetric':      # r1's rule (sensitivity run): a sidewalk hit is never voided
            return 'built'
        # [c, d_sw] runs up to and including the sidewalk hit (its far edge inside the window)
        return 'unobserved' if overlap_len(obs, lo, end) > EPS_OVERLAP_M else 'built'
    # crossing: obstruction before it, or covering the crossing point itself, voids it; beyond it does not
    covers = any(oa <= end + 1e-9 and ob > end + EPS_OVERLAP_M for oa, ob in obs)
    return 'unobserved' if covers or overlap_len(obs, lo, end) > EPS_OVERLAP_M else 'crossing'


def _q(d):
    """Distances compared at EPS_OVERLAP_M resolution, so a near-tie still resolves to crossing."""
    return round(d / EPS_OVERLAP_M) * EPS_OVERLAP_M


def stations(edge, length_m=None):
    """[(dist, P, tangent unit)] every 1 m on [t, L - t], t = min(10, L/4); tangent = the +-10 m chord.

    >>> from shapely.geometry import LineString
    >>> st = stations(LineString([(0, 0), (100, 0)]))
    >>> len(st), st[0][0], st[-1][0], st[0][2]
    (81, 10.0, 90.0, (1.0, 0.0))
    """
    L = edge.length if length_m is None else length_m
    t = min(10.0, L / 4)
    out = []
    n = int(math.floor((L - 2 * t) / STATION_STEP_M + 1e-9)) + 1
    for k in range(max(n, 0)):
        d = t + k * STATION_STEP_M
        a = edge.interpolate(max(d - CHORD_HALF_M, 0))
        b = edge.interpolate(min(d + CHORD_HALF_M, L))
        dx, dy = b.x - a.x, b.y - a.y
        h = math.hypot(dx, dy)
        if h == 0:
            continue
        out.append((d, edge.interpolate(d), (dx / h, dy / h)))
    return out


def side_normal(tangent, side):
    """Unit normal toward a side (#5222: 'left' = left of the digitized direction).

    >>> side_normal((1.0, 0.0), 'left'), side_normal((1.0, 0.0), 'right')
    ((-0.0, 1.0), (0.0, -1.0))
    """
    tx, ty = tangent
    return (-ty, tx) if side == 'left' else (ty, -tx)


def cast_face(edge, side, layers, variants=None):
    """Classify every station of one face. layers: {'carriageway', 'sidewalk', 'stairs', 'drive',
    'obstructed'} -> shapely geometry (local unions). variants: {name: classify_station kwargs}.
    Returns {'n': stations, 'classes': {variant: Counter}, 'far_curb_share': share of curb-found
    stations with (C - P).u > 13 m, 'reasons': Counter of unobserved-before-classification reasons}.
    """
    from collections import Counter
    from shapely.geometry import LineString
    variants = variants or {'primary': {}}
    layers = dict(layers)
    cw = layers.get('carriageway')
    if cw is not None and not cw.is_empty:
        layers['carriageway'] = cw.buffer(SEAM_CLOSE_M).buffer(-SEAM_CLOSE_M)   # close un-noded seam slivers
    classes = {v: Counter() for v in variants}
    first = next(iter(variants))
    reasons = Counter()
    far, found = 0, 0
    for _, P, tan in stations(edge):
        u = side_normal(tan, side)
        Q, c = curb_origin(P, u, layers.get('carriageway'))
        if Q is None or c > CURB_MAX_M:
            reasons['no_carriageway_within_4m' if Q is None else 'curb_beyond_30m'] += 1
            for v in variants:
                classes[v]['unobserved'] += 1
            continue
        found += 1
        if (Q.x + c * u[0] - P.x) * u[0] + (Q.y + c * u[1] - P.y) * u[1] > FAR_CURB_M:
            far += 1
        ray = LineString([(Q.x, Q.y), (Q.x + RAY_LEN_M * u[0], Q.y + RAY_LEN_M * u[1])])
        iv = {'road': ray_intervals(ray, layers.get('carriageway'))}
        for k in ('sidewalk', 'stairs', 'drive', 'obstructed'):
            iv[k] = ray_intervals(ray, layers.get(k))
        for v, kw in variants.items():
            k = classify_station(c, iv, **kw)
            classes[v][k] += 1
            if v == first and k == 'unobserved':
                reasons['obstructed'] += 1
    n = sum(classes[next(iter(variants))].values())
    return {'n': n, 'classes': classes, 'far_curb_share': far / found if found else None, 'reasons': reasons}


def face_from_counts(cnt):
    """Plan 2.2 face values from station counts. Returns (built_frac, absent_evidence_frac, class).

    >>> face_from_counts({'built': 95, 'absent': 5})[2]
    'full_present'
    >>> face_from_counts({'absent': 60, 'crossing': 40})[2]
    'full_absent'
    >>> face_from_counts({'absent': 5, 'crossing': 95})[2]           # mostly crossings: never full absent
    'unknown'
    >>> face_from_counts({'built': 70, 'unobserved': 30})[2]          # > 20% unobserved
    'unknown'
    >>> face_from_counts({})[2]
    'unknown'
    """
    b, a = cnt.get('built', 0), cnt.get('absent', 0)
    n = sum(cnt.values())
    if not n or (b + a) / n < OBSERVED_MIN or cnt.get('unobserved', 0) / n > UNOBSERVED_MAX:
        bf = b / (b + a) if b + a else None
        return bf, (a / n if n else None), 'unknown'
    bf, ae = b / (b + a), a / n
    if bf >= FULL_PRESENT:
        return bf, ae, 'full_present'
    if bf < FULL_ABSENT and ae >= ABSENT_EVIDENCE:
        return bf, ae, 'full_absent'
    if FULL_ABSENT <= bf < FULL_PRESENT:
        return bf, ae, 'partial'
    return bf, ae, 'unknown'


def vintage_changed(faces):
    """Plan 2.2 change rule over {year: (built_frac, class)}: opposite full classes in some pair, or
    built_frac differing by > 0.15 between any two vintages; unknown classes and None fractions don't count.

    >>> vintage_changed({2019: (0.65, 'partial'), 2023: (0.92, 'full_present')})
    True
    >>> vintage_changed({2019: (0.88, 'partial'), 2023: (0.92, 'full_present')})
    False
    >>> vintage_changed({2019: (None, 'unknown'), 2023: (0.0, 'full_absent')})
    False
    """
    known = [(bf, cl) for bf, cl in faces.values() if cl != 'unknown' and bf is not None]
    cls = {cl for _, cl in known}
    if {'full_present', 'full_absent'} <= cls:
        return True
    bfs = [bf for bf, _ in known]
    return bool(bfs) and max(bfs) - min(bfs) > 0.15


def median_side_drop(edge, side, medians, within_m=15.0):
    """Plan 2.1 DC rule: drop a face when a median polygon (1055/1058/1092, union of vintages) lies within
    15 m on THAT side (the side of the edge segment nearest the polygon's nearest point).

    >>> from shapely.geometry import LineString, box
    >>> e = LineString([(0, 0), (100, 0)])
    >>> median_side_drop(e, 'left', box(10, 3, 90, 5)), median_side_drop(e, 'right', box(10, 3, 90, 5))
    (True, False)
    >>> median_side_drop(e, 'left', box(10, -1, 90, 1)), median_side_drop(e, 'right', box(10, -1, 90, 1))
    (True, True)
    """
    if medians is None or medians.is_empty or edge.distance(medians) > within_m:
        return False
    # shapely: a positive single-sided buffer lies left of the line's direction, a negative one right
    zone = edge.buffer(within_m if side == 'left' else -within_m, single_sided=True, cap_style='flat')
    return medians.intersection(zone).area > 1e-6


SENSITIVITY_VARIANTS = {
    'primary': {},
    'w5': {'window': 5.0},
    'w12': {'window': 12.0},
    'stairs': {'stairs': True},
    'canopy_asym': {'obstruction': 'asymmetric'},
}


def selftest_scenes():
    """G1b(1) constructed scenes (build plan C4). Returns a list of failure names."""
    from collections import Counter
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    fails = []

    def check(name, cond):
        if not cond:
            fails.append('raycast ' + name)

    e = LineString([(0, 0), (100, 0)])
    road = box(-50, -5, 150, 5)
    walk_l = box(-50, 7, 150, 9)
    base = {'carriageway': road, 'sidewalk': walk_l}

    def cls(layers, side='left', v='primary', edge=e):
        r = cast_face(edge, side, layers, SENSITIVITY_VARIANTS)
        return face_from_counts(r['classes'][v])[2], r

    # 1 seam between two road polygons (dissolved first)
    seam = {'carriageway': unary_union([box(-50, -5, 50, 5), box(50, -5, 150, 5)]), 'sidewalk': walk_l}
    check('seam', cls(seam)[0] == 'full_present')
    sliver = {'carriageway': unary_union([box(-50, -5, 150, 0), box(-50, 0.01, 150, 5)]), 'sidewalk': walk_l}
    check('seam sliver closed', cls(sliver)[0] == 'full_present')
    # canopy over the walk only (from its near edge on)
    check('canopy over walk only', cls(dict(base, obstructed=box(-50, 7.2, 150, 9)))[0] == 'unknown')
    # 2 centerline offset 1-3 m toward and away from the target face
    for dy in (1, 3, -1, -3):
        check(f'offset {dy}', cls(base, edge=LineString([(0, dy), (100, dy)]))[0] == 'full_present')
    far = cls(base, edge=LineString([(0, -7.5), (100, -7.5)]))  # far-side snap: cross the road, c = 10
    check('far-side snap', far[0] == 'full_present')
    off = cls(base, edge=LineString([(0, 7.5), (100, 7.5)]))  # station on the walk, 2.5 m from the curb
    check('offset snap c=0', off[0] == 'full_present')
    # 3 high-rise lean behind a clear sidewalk
    check('lean behind walk', cls(dict(base, obstructed=box(-50, 9, 150, 40)))[0] == 'full_present')
    # 4 driveway open at the curb crossing a continuous sidewalk: those stations are crossings
    r = cls(dict(base, drive=box(40, 5, 46, 30)))[1]['classes']['primary']
    check('driveway crossing', r['crossing'] in (6, 7) and r['built'] >= 73)
    # 5 parking lot behind a lawn, no sidewalk: absent
    check('lot behind lawn', cls({'carriageway': road, 'drive': box(-50, 15, 150, 40)})[0] == 'full_absent')
    # 6 canopy over a sidewalk / over grass: unobserved -> unknown
    check('canopy over walk', cls(dict(base, obstructed=box(-50, 6, 150, 20)))[0] == 'unknown')
    check('canopy over grass', cls({'carriageway': road, 'obstructed': box(-50, 8, 150, 20)})[0] == 'unknown')
    # 7 a stoop: excluded in the primary run, built in the stairs run
    stoop = {'carriageway': road, 'stairs': box(-50, 6, 150, 8)}
    check('stoop primary', cls(stoop)[0] == 'full_absent')
    check('stoop stairs run', cls(stoop, v='stairs')[0] == 'full_present')
    # 8 a curved edge (quarter circle) with a concentric walk
    arc = LineString([(60 * math.cos(t), 60 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 60)])
    ring_road = Point(0, 0).buffer(65).difference(Point(0, 0).buffer(55))
    ring_walk = Point(0, 0).buffer(54).difference(Point(0, 0).buffer(52))
    check('curved edge', cls({'carriageway': ring_road, 'sidewalk': ring_walk}, side='left', edge=arc)[0]
          == 'full_present')
    check('curved edge other side absent', cls({'carriageway': ring_road, 'sidewalk': ring_walk}, side='right',
                                               edge=arc)[0] == 'full_absent')
    # 9 a face that is 95% crossings never becomes full absent
    check('95% crossings', cls({'carriageway': road, 'drive': box(-50, 5, 77, 30)})[0] == 'unknown')
    # driveway tie at c with the sidewalk -> crossing
    r = cls({'carriageway': road, 'sidewalk': box(-50, 5, 150, 7), 'drive': box(40, 5, 46, 30)})[1]
    check('tie crossing', r['classes']['primary']['crossing'] in (6, 7))
    # obstruction touching the sidewalk's back edge only: built
    check('touching back edge', cls(dict(base, obstructed=box(-50, 9, 150, 12)))[0] == 'full_present')
    # 42 m ray: a road 50 m wide (curb at 25 m) is observed; the far_curb flag is set
    wide = {'carriageway': box(-50, -25, 150, 25), 'sidewalk': box(-50, 27, 150, 29)}
    c, r = cls(wide)
    check('wide road observed', c == 'full_present' and r['far_curb_share'] == 1.0)
    check('curb beyond 30 m unobserved', cls({'carriageway': box(-50, -31, 150, 31)})[0] == 'unknown')
    # tree-shaded driveway crossing: canopy beyond the crossing point doesn't void it
    r = cls(dict(base, drive=box(40, 5, 46, 30), obstructed=box(38, 6, 48, 30)))[1]['classes']['primary']
    check('tree-shaded crossing', r['crossing'] in (6, 7))
    # per-side median and vintage change are doctests (median_side_drop, vintage_changed)
    check('counter type', isinstance(cast_face(e, 'left', base)['classes']['primary'], Counter))
    return fails
