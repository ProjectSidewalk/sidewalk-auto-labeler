"""Hold back a NoSidewalk label that a person already placed (#220). PROPOSAL, off by default.

Untagged labels of ours beside people's labels cancel the tags people chose, and so move a block's access score. On
Gainesville's marked blocks, in a test frozen beforehand, sending everything on top of people's labels moved the score by
.085 on average; holding ours within 25 m of a person's, on the same side of the same block, cut that to .004. Paterson,
labelled sparsely, did not confirm it (.054 to .047). See docs/nosidewalk-labels.md, "Labels people already placed".

Input is a SAVED raw-labels export of one city (Project Sidewalk's ``rawLabels`` CSV). Nothing here calls a server.
A label is only ever held, never moved, added or dropped. ``scripts/emit_nosidewalk.py --people-labels`` is the command.

    >>> street = {'type': 'way', 'id': 7, 'nodes': [1, 2], 'tags': {}, 'geometry': [
    ...     {'lat': 47.0, 'lon': -122.0}, {'lat': 47.0, 'lon': -121.998}]}          # 152 m, due east
    >>> person = {'uid': 'town-xx:12', 'way': '7', 'lat': 47.00005, 'lng': -121.999}
    >>> ours = [{'seg': '7', 'lat': 47.00005, 'lng': -121.999 + d} for d in (0.0002, 0.0006)]    # 15 and 46 m on
    >>> people, missed = place({'elements': [street]}, [person])
    >>> [near_person(p, people) for p in ours]
    ['town-xx:12', None]
"""
import csv
import math
from collections import Counter, defaultdict

import numpy as np

import geo
import ground_grid as gg
from detectors import registry

WITHIN_M = 25.0         # chosen on Laurens, tested once on Gainesville
CENTRE_M = 1.0          # a person's label this close to the centreline has no side: it counts for both
MAX_OFF_M = 30.0        # and one farther than this from its street is on no block of it
REASON = 'a person labelled it'
COLUMNS = ('label_id', 'label_source', 'label_type', 'osm_way_id', 'latitude', 'longitude', 'correct', 'high_quality_user')


def counted(row):
    """Whether the server's clustering counts this label: voted right, or not voted and by a trusted user."""
    voted = row['correct'].strip().lower()
    return voted == 'true' or (not voted and row['high_quality_user'].strip().lower() == 'true')


def read_export(path, city):
    """(people's counted NoSidewalk labels, Counter of what was read) from one city's raw-labels CSV.

    ``uid`` is ``city:label_id``: a label_id alone is not unique across cities. Raises ValueError for a file that is not
    such an export or that holds one label twice, since a wrong file would silently hold nothing."""
    if not city or ':' in city:
        raise ValueError(f'bad city name {city!r}')
    csv.field_size_limit(10 ** 9)           # one row can carry thousands of votes
    out, n, seen = [], Counter(), set()
    with open(path, encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        gone = [c for c in COLUMNS if c not in (rows.fieldnames or ())]
        if gone:
            raise ValueError(f'{path} is not a raw-labels export: no column {", ".join(gone)}')
        for r in rows:
            if None in r.values():          # fewer cells than the header: the file stops half-way through a row
                raise ValueError(f'{path}: row {rows.line_num - 1} is cut short, so the export is not whole')
            uid = f"{city}:{r['label_id']}"
            if uid in seen:
                raise ValueError(f'{path} holds {uid} twice')
            seen.add(uid)
            n['rows'] += 1
            if r['label_type'] != registry.NO_SIDEWALK or r['label_source'] != 'human':
                continue
            n['people'] += 1
            if not counted(r):
                continue
            n['counted'] += 1
            if not (r['latitude'] and r['longitude'] and r['osm_way_id']):
                n['no_place'] += 1
                continue
            lat, lng = float(r['latitude']), float(r['longitude'])
            if not (math.isfinite(lat) and math.isfinite(lng)):         # `nan` parses, and is nowhere
                n['no_place'] += 1
                continue
            out.append({'uid': uid, 'way': r['osm_way_id'], 'lat': lat, 'lng': lng})
    if not n['rows']:
        raise ValueError(f'{path} holds no labels')
    return out, n


def _cuts(ways):
    """{way id: [s of every place the way is cut]}: its ends, and each node where three or more street ends meet."""
    ends = Counter()
    for w in ways:
        for i, node in enumerate(w['nodes']):
            ends[node] += 1 if i in (0, len(w['nodes']) - 1) else 2
    out = {}
    for w in ways:
        f = geo.LocalFrame(w['geometry'][0]['lat'], w['geometry'][0]['lon'])
        xy = [f.to_enu(p['lat'], p['lon']) for p in w['geometry']]
        s = np.concatenate([[0.0], np.cumsum([math.dist(a, b) for a, b in zip(xy, xy[1:])])])
        inner = [float(s[i]) for i in range(1, len(xy) - 1) if ends[w['nodes'][i]] >= 3]
        out[str(w['id'])] = [0.0, *inner, float(s[-1])]
    return out


class People:
    """People's labels by block side. A block is a street between two intersections."""

    def __init__(self, payload):
        ways = [w for w in payload['elements'] if w.get('type') == 'way' and len(w.get('geometry') or ()) > 1]
        if any(len(w.get('nodes') or ()) != len(w['geometry']) for w in ways):
            raise ValueError('the OSM streets file has no node ids, so streets cannot be cut at intersections')
        self.coords = {str(w['id']): [(p['lat'], p['lon']) for p in w['geometry']] for w in ways}
        self.cuts, self._ref, self.at = _cuts(ways), {}, defaultdict(list)

    def foot(self, way, lat, lng):
        """(block, s, signed offset) on that way; + is left of its direction."""
        if way not in self._ref:
            self._ref[way] = gg.RefSegments({way: self.coords[way]}), geo.LocalFrame(*self.coords[way][0])
        ref, f = self._ref[way]
        e, n = f.to_enu(lat, lng)
        q = ref.lookup_enu(f, np.array([e]), np.array([n]))
        s, d = float(q['s'][0]), float(q['d'][0])
        return (way, sum(s > c for c in self.cuts[way][1:-1])), s, d


def place(payload, labels):
    """(People, uids of the labels that could not be put on a street). ``payload``: the run's OSM streets."""
    people, missed = People(payload), []
    for h in labels:
        block = None
        if h['way'] in people.coords:
            block, s, d = people.foot(h['way'], h['lat'], h['lng'])
        if block is None or not abs(d) <= MAX_OFF_M:       # `not <=`: a position that is no number is on no street
            missed.append(h['uid'])
            continue
        for side in ((1, -1) if abs(d) < CENTRE_M else (1,) if d > 0 else (-1,)):
            people.at[block, side].append((s, h['uid']))
    return people, missed


def near_person(point, people, within_m=WITHIN_M):
    """The uid of the nearest person's label under ``within_m`` along the same side of the same block, or None.
    The label's own final map position decides its side and block, as for the person's."""
    block, s, d = people.foot(point['seg'], point['lat'], point['lng'])
    gap, uid = min(((abs(s - t), u) for t, u in people.at.get((block, 1 if d > 0 else -1), ())), default=(math.inf, None))
    return uid if gap < within_m else None
