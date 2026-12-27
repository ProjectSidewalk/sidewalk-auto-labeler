"""From per-view "no sidewalk" probabilities to Project Sidewalk NoSidewalk labels (#220). PROPOSAL.

Input: views, each one answer P(no sidewalk) for one (panorama, street, side) at a known place ``s``
along the street. Output: label points, each with the one panorama that hosts it and the pixel there.
stdlib + numpy; no imagery, no network. ``scripts/emit_nosidewalk.py`` is the command; the design and
its limits are in ``docs/nosidewalk-labels.md``.

1. ``plan_views``: which panoramas look at which street sides, and in which direction.
2. ``side_profile``: per 1 m of street side, the distance-weighted mean answer of the views near it.
   **Never one score per side**: a 75th-percentile pool hides a side whose sidewalk ends partway.
3. ``side_intervals.side_intervals`` (the merged PR 233 readout, unchanged rules) turns the profile
   into stretches with no sidewalk.
4. ``label_points``: points about every ``spacing_m`` along each stretch, on the ground where a sidewalk
   would run, dropped near other streets (corners) and in the median of a divided road.
5. ``assign_hosts``: each point goes to exactly ONE panorama, so panoramas cannot duplicate each other.

Example:
    >>> ref = gg.RefSegments({'a': [(47.0, -122.0), (47.0, -121.998)]})          # 152 m, due east
    >>> views = [{'pano_id': str(i), 'seg': 'a', 'side': 1, 's': s, 'p': p} for i, (s, p) in
    ...          enumerate([(20, .1), (30, .1), (40, .1), (60, .9), (70, .9), (80, .9), (90, .9)])]
    >>> pts = label_points(ref, {('a', 1): side_profile(views, 152)}, EmitParams(tau=0.5))
    >>> [round(p['s']) for p in pts]
    [58, 70, 80, 92]
"""
import math
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

import geo
import ground_grid as gg
import ps_placement
import side_intervals as si

HALF_VIEW_DEG = 45.0
FRAME = 'side_profile_v1'   # models.NoSidewalk.detection_decode: how these points were placed


@dataclass(frozen=True)
class EmitParams:
    tau: float = 0.5               # a metre lacks a sidewalk when its mean P(no sidewalk) exceeds this
    # views
    max_cross_m: float = 12.0      # the panorama must be this close to the street's centreline
    min_junction_m: float = 10.0   # and this far from any OTHER street, or its side view looks down it
    # profile
    kernel_m: float = 4.0          # Gaussian weight of a view along the street ...
    reach_m: float = 8.0           # ... cut here: at 6 m to the side a 90-degree view sees about +-7 m
    ds: float = 1.0
    # stretches (side_intervals' defaults)
    min_absent_m: float = 10.0
    max_gap_m: float = 5.0
    # points
    spacing_m: float = 12.0        # experts: about 12 m
    offset_m: float = 6.0          # distance from the centreline of a two-lane street
    clear_m: float = 8.0           # no point this close to another street's centreline
    min_apart_m: float = 6.0       # no two points this close, whatever streets they came from
    # hosts
    host_reach_m: float = 8.0      # along the street, from the panorama to the point
    host_range_m: tuple = (2.5, 15.0)


def expected(tags):
    """The expectation layer, as Jon set it on #220 (2026-12-12): labels go on every street, rural ones
    too; the only hard exclusions are limited-access roads and streets where walking is banned."""
    hw = tags.get('highway') or ''
    return not (hw.startswith('motorway') or tags.get('motorroad') == 'yes' or tags.get('foot') == 'no')


def hold_reason(point, tags):
    """Why this label stays in the file but is not sent, or None. An expressway passes ``expected`` (Jon's rule names
    only motorways), but whether to label one is his call, so its labels wait."""
    if point.get('ground') is None:             # no segmenter ran: about half such dots land on a wall or plants
        return 'ground not checked'
    if point['ground'] == 'flagged':
        return 'no visible ground'
    if tags.get('expressway') == 'yes':
        return 'expressway'
    return None


HOLD_UNSURE = {'min_confidence': 0.7, 'min_stretch_m': 20.0}      # emit_nosidewalk.py --hold-unsure


def unsure_reason(point, rule=HOLD_UNSURE):
    """Why the optional rule would hold this label, or None. OFF by default: Jon has not decided on it.
    Picked on Laurens, checked once on Madison: it cut false labels by 59% and lost 0.041 of the missing sidewalk
    covered, over the 0.03 allowed beforehand (docs/nosidewalk-labels.md, "Hold-back rule").

        >>> [unsure_reason({'confidence': c, 's0': 0., 's1': m}) for c, m in ((.69, 40.), (.7, 19.9), (.7, 20.))]
        ['low confidence', 'short stretch', None]
    """
    if point['confidence'] < rule['min_confidence']:
        return 'low confidence'
    if point['s1'] - point['s0'] < rule['min_stretch_m']:
        return 'short stretch'
    return None


def usable_pose(pano):
    """False for a Mapillary panorama with no real reconstruction (missing, failed, or the exactly level
    placeholder): those images can be rolled by up to 90 degrees, and a side view of one is not a side view."""
    if pano.get('source') != 'mapillary':
        return True
    r = (pano.get('source_metadata') or {}).get('computed_rotation')
    return geo.mapillary_pose_status(r) == geo.POSE_OK and not geo.is_placeholder_pose(r)


def side_offset_m(tags, params):
    """Where a sidewalk would run, from the centreline: ``offset_m`` for up to two lanes, 1.75 m more
    for each further lane, at most 12 m. Missing or odd ``lanes`` tags read as two."""
    try:
        lanes = float(tags.get('lanes') or 2)
    except ValueError:
        lanes = 2.0
    return min(12.0, params.offset_m + 1.75 * max(0.0, lanes - 2))


def streets_from_osm(payload):
    """({way id: [(lat, lng), ...]}, {way id: tags}) from a position_check Overpass payload."""
    coords, tags = {}, {}
    for w in payload['elements']:
        if w.get('type') == 'way' and len(w.get('geometry') or ()) > 1:
            k = str(w['id'])
            coords[k] = [(p['lat'], p['lon']) for p in w['geometry']]
            tags[k] = w.get('tags') or {}
    return coords, tags


def _length(ref, seg):
    ix = ref.ids.index(seg)
    m = np.array([i == ix for i, _ in ref._piece_ix])
    return float(ref._own['ln'][m].sum())


def level(tags):
    """A way's height level: its ``layer`` tag, else 1 for a bridge and -1 for a tunnel, else 0."""
    try:
        return int(tags['layer'])
    except (KeyError, ValueError):
        return 1 if tags.get('bridge') not in (None, 'no') else -1 if tags.get('tunnel') == 'yes' else 0


OWN_LEG_M = 20.0        # a street's own leg counts as another street when it is this far away along the street


class OtherStreets:
    """Distance from a point to the nearest street that is not the given one. Two ways that meet end to
    end along one road are the same road there, so a way sharing an endpoint and direction is not other.
    A street over or under this one (another ``level``, no shared node) is not other either; this
    street's own far leg (a loop, a lollipop, a hairpin) is, given the place ``s`` along it."""

    def __init__(self, ref, frame, tags=None, max_turn_deg=30.0):
        ax, ay, ux, uy, ln, seg = ref._pieces(frame)
        self.level = np.array([level((tags or {}).get(k, {})) for k in ref.ids])
        self.nodes = [set(ref.coords[k]) for k in ref.ids]
        self.s0, self.total = ref._own['s0'], np.zeros(len(ref.ids))
        np.add.at(self.total, seg, ref._own['ln'])
        self._ln = ref._own['ln']
        self._apart = {}
        self.frame, self.p, self.ref, self.turn = frame, (ax, ay, ux, uy, ln, seg), ref, max_turn_deg
        self.dirs = np.degrees(np.arctan2(ux, uy)) % 180

    def _over_or_under(self, ix):
        """Per street index: passes over or under street ``ix`` without meeting it."""
        if ix not in self._apart:
            self._apart[ix] = np.array([lv != self.level[ix] and not (self.nodes[ix] & nd)
                                        for lv, nd in zip(self.level, self.nodes)])
        return self._apart[ix]

    def distance(self, lat, lng, seg_id, bearing_deg, crossing_only=False, s=None):
        """Metres to the nearest piece of another street (``crossing_only``: of one not parallel to it). A continuation (a piece nearly parallel and
        in line with this one) does not count; a parallel piece off to the side (a twin carriageway) does."""
        ax, ay, ux, uy, ln, seg = self.p
        e, n = self.frame.to_enu(lat, lng)
        t = np.clip((e - ax) * ux + (n - ay) * uy, 0, ln)
        d = np.hypot(e - ax - t * ux, n - ay - t * uy)
        ix = self.ref.ids.index(seg_id)
        other = (seg != ix) & ~self._over_or_under(ix)[seg]
        if s is not None:
            own = seg == ix
            gap = np.maximum(0, np.maximum(self.s0 - s, s - self.s0 - self._ln))
            c = self.ref.coords[seg_id]
            if c[0] == c[-1]:           # closed: the short way round
                gap = np.minimum(gap, np.maximum(0, self.total[ix] - np.maximum(s - self.s0, self.s0 + self._ln - s)))
            other |= own & (gap > OWN_LEG_M)
        turn = np.abs((self.dirs - bearing_deg + 90) % 180 - 90)
        end = (t <= 0) | (t >= ln)      # nearest at an endpoint: the piece lies ahead or behind, not beside
        ok = other & ~((turn <= self.turn) & (end | crossing_only))
        return float(d[ok].min()) if ok.any() else math.inf


ONEWAY = {'yes': 1, 'true': 1, '1': 1, '-1': -1, 'reverse': -1}     # OSM values -> travel along the way


def faces_median(near, tags, seg, lat, lng, bearing_deg, side, max_m=30.0):
    """True when that side of the street is an island: the inside of a roundabout, or the median of a
    divided road (a one-way street running the other way lies within ``max_m`` on that side; names are not
    needed, and separate one-way streets a block apart are farther than that)."""
    t = tags.get(seg, {})
    if t.get('junction') in ('roundabout', 'circular'):
        pts = [near.frame.to_enu(*p) for p in near.ref.coords[seg]]
        e, n = near.frame.to_enu(lat, lng)
        ce, cn = np.mean([p[0] for p in pts]) - e, np.mean([p[1] for p in pts]) - n
        b = math.radians(bearing_deg)
        return (math.sin(b) * cn - math.cos(b) * ce) * side > 0
    way = ONEWAY.get(t.get('oneway'))
    if way is None:
        return False
    ax, ay, ux, uy, ln, si_ = near.p
    e, n = near.frame.to_enu(lat, lng)
    along = np.clip((e - ax) * ux + (n - ay) * uy, 0, ln)
    de, dn = ax + along * ux - e, ay + along * uy - n
    be, bn = math.sin(math.radians(bearing_deg)), math.cos(math.radians(bearing_deg))
    hit = (np.hypot(de, dn) <= max_m) & (np.abs(ux * be + uy * bn) > 0.8) & ((be * dn - bn * de) * side > 0)
    return any(ONEWAY.get(tags.get(near.ref.ids[si_[i]], {}).get('oneway'), 0) * way * (ux[i] * be + uy[i] * bn) < 0
               for i in np.flatnonzero(hit))


def plan_views(records, ref, tags, params):
    """One dict per (panorama, side): the street, ``s`` there, and ``yaw`` (degrees right of the centre
    column) looking straight at that side. Panoramas off the street, beside a junction or without a usable pose get no view."""
    recs = [r for r in records if r['pano'].get('camera_heading') is not None and usable_pose(r['pano'])]
    if not recs:
        return []
    frame = geo.LocalFrame(recs[0]['pano']['lat'], recs[0]['pano']['lng'])
    near = OtherStreets(ref, frame, tags)
    en = np.array([frame.to_enu(r['pano']['lat'], r['pano']['lng']) for r in recs])
    lk = ref.lookup_enu(frame, en[:, 0], en[:, 1])
    out = []
    for i, r in enumerate(recs):
        seg, p = ref.ids[lk['seg'][i]], r['pano']
        b = float(lk['dir_deg'][i])
        if lk['dist'][i] > params.max_cross_m or not expected(tags.get(seg, {})):
            continue
        if near.distance(p['lat'], p['lng'], seg, b, crossing_only=True, s=float(lk['s'][i])) < params.min_junction_m:
            continue
        for side in (1, -1):                      # +1 left of the polyline's direction, as RefSegments
            out.append({'pano_id': p['panorama_id'], 'seg': seg, 'side': side, 's': float(lk['s'][i]),
                        'cross': float(lk['d'][i]), 'yaw': geo.norm_deg(b - 90 * side - p['camera_heading'])})
    return out


def side_profile(views, length_m, params=EmitParams()):
    """The ``side_intervals`` profile of one side from its views. ``ratio`` is P(sidewalk present), the
    weighted mean of ``1 - p``; a metre with no view within ``reach_m`` is unobserved, never absent."""
    s = (np.arange(max(1, math.ceil(length_m / params.ds))) + 0.5) * params.ds
    at = np.array([v['s'] for v in views], dtype=float)
    p = np.array([v['p'] for v in views], dtype=float)
    gap = np.abs(s[:, None] - at[None])
    w = np.where(gap <= params.reach_m, np.exp(-0.5 * (gap / params.kernel_m) ** 2), 0.0)
    obs = w.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(obs > 0, (w * (1 - p)).sum(1) / obs, np.nan)
    return {'s': s, 'observed': obs, 'n_panos': (w > 0).sum(1), 'ratio': ratio}


def profiles(views, ref, params):
    """{(street, side): side_profile} for every side with a scored view."""
    g = defaultdict(list)
    for v in views:
        g[(v['seg'], v['side'])].append(v)
    return {k: side_profile(v, _length(ref, k[0]), params) for k, v in g.items()}


def stretches(profile, params):
    """The stretches with no sidewalk on one side: side_intervals' intervals under this module's tau."""
    return si.side_intervals(profile, si.SideIntervalParams(
        tau=1 - params.tau, ds=params.ds, min_absent_m=params.min_absent_m, max_gap_m=params.max_gap_m))


def short_stretches(profile, params, least_m=5.0):
    """How many stretches of ``least_m`` up to ``min_absent_m`` get no label. On Laurens (tuning half) labelling them
    added 13 labels of which about 5 were right, so they are counted, not labelled."""
    kept = [(iv['s0'], iv['s1']) for iv in stretches(profile, params)['intervals']]
    more = stretches(profile, replace(params, min_absent_m=least_m))['intervals']
    return sum(not any(a <= iv['s0'] and iv['s1'] <= b for a, b in kept) for iv in more)


def label_points(ref, profs, params, tags=None):
    """Label points: ``n = round(length / spacing)`` (at least one) evenly spaced per stretch, each moved
    to the nearest metre that itself lacks a sidewalk."""
    tags = tags or {}
    any_pt = next(iter(ref.coords.values()))[0]
    frame = geo.LocalFrame(*any_pt)
    near = OtherStreets(ref, frame, tags)
    out = []
    for (seg, side), prof in sorted(profs.items(), key=str):
        off = side_offset_m(tags.get(seg, {}), params)
        res = stretches(prof, params)
        absent = prof['s'][(prof['observed'] > 0) & si.ratio_is_absent(prof['ratio'], 1 - params.tau)]
        for iv in res['intervals']:
            here = absent[(absent > iv['s0']) & (absent < iv['s1'])]
            n = max(1, round(iv['length_m'] / params.spacing_m))
            want = iv['s0'] + (np.arange(n) + 0.5) * iv['length_m'] / n
            for s in sorted({float(here[np.argmin(np.abs(here - w))]) for w in want}):
                lat, lng = si.point_at(ref, seg, s, side * off)
                a, b = (si.point_at(ref, seg, s + k, 0) for k in (-1, 1))
                (e0, n0), (e1, n1) = frame.to_enu(*a), frame.to_enu(*b)
                bearing = math.degrees(math.atan2(e1 - e0, n1 - n0))
                if (near.distance(lat, lng, seg, bearing, s=s) < params.clear_m
                        or faces_median(near, tags, seg, *si.point_at(ref, seg, s, 0), bearing, side)):
                    continue
                i = int(np.argmin(np.abs(prof['s'] - s)))
                out.append({'seg': seg, 'side': side, 's': s, 'lat': lat, 'lng': lng,
                            'confidence': float(1 - prof['ratio'][i]), 'verdict': res['verdict'],
                            's0': iv['s0'], 's1': iv['s1']})
    # Two ways can describe one road side (twin carriageways, a way split in two): keep the surer point.
    kept, index = [], defaultdict(list)
    for p in sorted(out, key=lambda q: (-q['confidence'], q['seg'], q['side'], q['s'])):
        e, n = frame.to_enu(p['lat'], p['lng'])
        c = (int(e // params.min_apart_m), int(n // params.min_apart_m))
        if any(math.hypot(e - x, n - y) < params.min_apart_m
               for i in (-1, 0, 1) for j in (-1, 0, 1) for x, y in index[(c[0] + i, c[1] + j)]):
            continue
        index[c].append((e, n))
        kept.append(p)
    return sorted(kept, key=lambda q: (q['seg'], q['side'], q['s']))


def assign_hosts(points, views, panos, params, settle=None):
    """(hosted points, unhosted points). A point's host is a panorama whose own view of that side also
    says "no sidewalk" and whose view (90 degrees wide) contains the point, within reach: the newest capture month, then the nearest along the street.

    The pixel is the inverse of the SERVER's placement (``ps_placement``: its camera height, not ours),
    so the label lands on the map where the point is. ``panos``: {pano_id: pano block}.

    ``settle(view, rel_deg, range_m)`` (``nosidewalk_ground.Settler``), when given, returns (range or None, status):
    the first host in that order showing usable ground takes the label there, else the first showing a road edge
    ('edge'), and a label whose hosts all show neither stays where it was with ``ground`` = 'flagged'."""
    by = defaultdict(list)
    for v in views:
        by[(v['seg'], v['side'])].append(v)
    hosted, lost = [], []
    for p in points:
        hosts = []
        for v in by[(p['seg'], p['side'])]:
            gap = abs(v['s'] - p['s'])
            if gap > params.host_reach_m or v['p'] <= params.tau:
                continue
            pano = panos[v['pano_id']]
            pr = geo.ground_point_to_pano(geo.pano_pose(pano), p['lat'], p['lng'],
                                          camera_height=ps_placement.CAMERA_HEIGHT_M)
            if pr is None or not params.host_range_m[0] <= pr.range_m <= params.host_range_m[1]:
                continue
            rel = geo.norm_deg((pr.x_norm - 0.5) * 360 - v['yaw'])
            if abs(rel) > HALF_VIEW_DEG:
                continue
            hosts.append((str(pano.get('capture_date') or ''), -round(gap, 3), v['pano_id'], v, pr, rel))
        if not hosts:
            lost.append(p)
            continue
        hosts.sort(key=lambda h: h[:3], reverse=True)

        def label(h, **extra):
            return {**p, 'pano_id': h[2], 'x': h[4].x_norm % 1.0, 'y': h[4].y_norm, 'range_m': h[4].range_m, **extra}
        if settle is None:
            hosted.append(label(hosts[0]))
            continue
        found = None
        for h in hosts:
            d, status = settle(h[3], h[5], h[4].range_m)
            if d is not None and (found is None or status != 'edge'):
                found = h, d, status
                if status != 'edge':
                    break
        if found is None:
            hosted.append(label(hosts[0], ground='flagged', host_changed=False))
            continue
        h, d, status = found
        q = label(h, ground=status, host_changed=h is not hosts[0])
        if d != h[4].range_m:
            pano = panos[h[2]]
            b = math.radians(pano['camera_heading'] + (q['x'] - 0.5) * 360)
            q['lat'], q['lng'] = geo.LocalFrame(pano['lat'], pano['lng']).to_latlng(d * math.sin(b), d * math.cos(b))
            q['y'], q['range_m'] = 0.5 + math.atan2(ps_placement.CAMERA_HEIGHT_M, d) / math.pi, d
        hosted.append(q)
    return hosted, lost
