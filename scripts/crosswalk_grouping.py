"""One label per crosswalk (issue #210): narrow a Crosswalk paint gate to one detection per crossing.

The Crosswalk detector fires several times on one crosswalk, in every panorama that passes it.
This CPU step runs after scripts/build_crosswalk_gate.py. It groups the detections that gate keeps
into crossings, picks one stored detection per crossing, and writes crosswalk_grouped_gate.json:
the same gate document with every other detection set to keep = false. `send_to_ps.py
--one-per-crossing` sends through it. No pixel is moved.

Method (arm H of the #228 study, settings frozen 2026-12-24 in crosswalk_gate.GROUP_SETTINGS):
every detection votes on the ground for candidate points along the street centrelines, and, at a
discount, for points off them. The strongest candidate becomes a crossing, takes its votes and
blocks its neighbours; repeat. Each crossing then sends the detection Project Sidewalk will place
nearest to it, avoiding pairs the server would merge.

No mark is dropped silently. `grouping_build.marks` in the written file counts every Crosswalk
detection of the results file once, as `sent` or under the reason it is not (DROPPED), and the
command prints the same list. The gate must have been built at the cut-off of the model that made
the detections (`cut_off` in its detectors.checkpoints.KNOWN_CHECKPOINTS row); any other is refused,
because weaker detections would be missing, or extra ones would vote.

Streets come from position_check's cached Overpass answer, osm_streets.json. If that file is
missing or unusable it is fetched from Overpass and written. A partial one cannot be detected
beyond Overpass's own `remark` and the query box. Build once and commit the result before sending:
the picks reproduce only bit for bit.

    python scripts/crosswalk_grouping.py runs/<city>_crosswalk
    python scripts/crosswalk_grouping.py runs/<city>_crosswalk --second-view

Needs numpy and scipy.
"""
import argparse
import hashlib
import heapq
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
import crosswalk_gate as gate  # noqa: E402
import geo  # noqa: E402
import position_check  # noqa: E402
import ps_placement  # noqa: E402
from detectors.checkpoints import cut_off_for  # noqa: E402
from detectors.registry import detections_of_type, provenance_for, record_types  # noqa: E402

S = gate.GROUP_SETTINGS
# Half the street width a crosswalk may span, by OSM class (m). Every other class is ignored.
HALF_WIDTH_M = {'trunk': 7, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'residential': 4,
                'unclassified': 4, 'living_street': 4}
STEP_M = 0.5            # spacing of the candidate points along a street
VOTE_M = 12.0           # a detection votes for candidates this close
PANO_M = 30.0           # street farther than this from every pano is ignored
SEE_M = 15.0            # a pano this close to a crossing could have seen it
SERVER_MERGE_M = 10.5   # labels of different panos closer than this may be merged by the server
SERVER_MERGE_COST = 6.0
STREET_PAD_DEG = 0.003  # position_check.fetch_osm_streets pads its query box by this
# Why a detection is not sent, in the order the reasons are tried: each one is counted once.
DROPPED = {
    'under_cut_off': "below the model's confidence cut-off",
    'held': 'held back in the file',
    'on_vehicle': 'on the capture vehicle (rig mask)',
    'too_far': 'beyond the range gate',
    'no_pixels': 'on a pano whose pixels the paint gate could not read',
    'no_paint': 'no crosswalk paint there (paint gate)',
    'appended': 'on a pano added after the grouping',
    'no_crossing': 'in no crossing: too little support',
    'one_view': 'in a crossing only one pano detected (--second-view)',
    'same_crossing': 'another detection of the same crossing is sent',
}


def ground_range(dip_deg, height_m):
    """ps_placement.estimate_distance_m for an array of dips, at another camera height."""
    blend = math.radians(ps_placement.BLEND_DEG)
    tail = height_m / math.tan(blend) + height_m * math.pi / 180 / math.sin(blend) ** 2 * (
        ps_placement.BLEND_DEG - np.maximum(dip_deg, 0))
    return np.where(np.asarray(dip_deg) >= ps_placement.BLEND_DEG,
                    height_m / np.tan(np.radians(np.maximum(dip_deg, 0.1))), tail)


class Town:
    """Panos [(lat, lng, heading)] and detections [(pano row, x, y, confidence)] in a flat frame."""

    def __init__(self, panos, dets):
        lat, lng, heading = np.array(panos, float).T
        self.frame = geo.LocalFrame(float(np.mean(lat)), float(np.mean(lng)))
        self.pano_xy = self.xy(lat, lng)
        self.tree = cKDTree(self.pano_xy)
        d = np.array(dets, float).reshape(-1, 4)
        self.own, self.conf = d[:, 0].astype(int), d[:, 3]
        self.dip = (d[:, 2] - 0.5) * 180
        b = np.radians(heading[self.own] + (d[:, 1] - 0.5) * 360)
        self.ray = np.column_stack([np.sin(b), np.cos(b)])

    def xy(self, lat, lng):
        return np.column_stack(self.frame.to_enu(np.asarray(lat, float), np.asarray(lng, float)))


class Streets:
    """Candidate points every STEP_M along the centrelines near a pano, and the junctions."""

    def __init__(self, town, payload):
        ways, ends = [], Counter()
        for w in payload['elements']:
            cls = ((w.get('tags') or {}).get('highway') or '').replace('_link', '')
            if w.get('type') != 'way' or cls not in HALF_WIDTH_M:
                continue
            ids, points = w.get('nodes') or [], w.get('geometry') or []
            if not ids or len(ids) != len(points) or None in points:
                raise ValueError(f'way {w.get("id")} has no complete `nodes` + `geometry`, so its '
                                 f'junctions are unknown: fetch the streets with `out geom`')
            ways.append((ids, points, HALF_WIDTH_M[cls]))
            for i, n in enumerate(ids):
                ends[n] += 1 if i in (0, len(ids) - 1) else 2
        x, t, half, at = [], [], [], {}
        for ids, points, width in ways:
            q = town.xy([p['lat'] for p in points], [p['lon'] for p in points])
            at.update(zip(ids, q))
            for a, v in zip(q[:-1], np.diff(q, axis=0)):
                m = math.hypot(*v)
                if m < 1e-6:
                    continue
                u = np.arange(STEP_M / 2, m, STEP_M) if m > STEP_M else np.array([m / 2])
                x.append(a + u[:, None] * v / m)
                t.append(np.repeat((v / m)[None], len(u), 0))
                half.append(np.full(len(u), float(width)))
        if not x:
            raise ValueError('the street file holds no street a crosswalk could cross')
        x, t, half = np.vstack(x), np.vstack(t), np.concatenate(half)
        keep = town.tree.query(x)[0] < PANO_M
        self.xy, self.tangent, self.half = x[keep], t[keep], half[keep]
        self.junctions = cKDTree(np.array([at[n] for n, c in ends.items() if c >= 3]).reshape(-1, 2))


def group(town, streets):
    """The crossings, [{'xy', 'dets' (detection rows), 't' (street direction, 0 off-street)}]."""
    if not len(town.own):
        return []
    r, u = ground_range(town.dip, S['h']), town.ray
    q = town.pano_xy[town.own] + r[:, None] * u
    wt = np.clip(town.conf / 0.6, 0.3, 1.3)
    for p in np.unique(town.own):                      # one pano, one vote per crossing
        k = np.flatnonzero(town.own == p)
        wt[k] = wt[k] / (np.hypot(*(q[k][:, None] - q[k][None]).transpose(2, 0, 1)) <= 3.0).sum(1)
    free = np.unique(np.round(q / 1.5), axis=0) * 1.5  # candidates off the streets
    ns = len(streets.xy)
    x = np.vstack([streets.xy, free])
    t = np.vstack([streets.tangent, np.zeros_like(free)])
    half = np.r_[streets.half, np.zeros(len(free))]
    views = np.array([len(v) for v in town.tree.query_ball_point(x, SEE_M)])
    need = np.maximum(S['tau'], S['rho'] * np.minimum(views, 30))
    hits = cKDTree(q).query_ball_point(x, VOTE_M)
    zi = np.repeat(np.arange(len(x)), [len(k) for k in hits])
    ki = np.fromiter((k for v in hits for k in v), int, len(zi))
    n = np.column_stack([-t[:, 1], t[:, 0]])
    d = q[ki] - x[zi]
    e = d - np.clip((d * n[zi]).sum(1), -half[zi], half[zi])[:, None] * n[zi]  # across the street is free
    s_along, s_across = np.hypot(S['a0'], S['a1'] * r ** 2), np.hypot(0.8, 0.05 * r)
    m2 = ((e * u[ki]).sum(1) / s_along[ki]) ** 2 + (
        (e[:, 0] * u[ki, 1] - e[:, 1] * u[ki, 0]) / s_across[ki]) ** 2
    dj = streets.junctions.query(x)[0]
    prior = np.where(np.arange(len(x)) < ns,
                     np.interp(dj, [S['jmin'] - 1, S['jmin'] + 1, 12, 16], [0, 1, 1, S['far']]),
                     S['free_weight'] * np.interp(dj, [1, 4], [0.5, 1]))
    val = np.exp(-m2 / 2) * wt[ki] * (m2 < S['gate']) * prior[zi]
    ok = val > 1e-4
    by_x = coo_matrix((val[ok], (zi[ok], ki[ok])), shape=(len(x), len(q))).tocsr()
    by_det = by_x.tocsc()
    score = np.asarray(by_x.sum(1)).ravel()
    alive, blocked = np.ones(len(q), bool), np.zeros(len(x), bool)
    heap = [(-v, i) for i, v in enumerate(score) if v >= need[i]]
    heapq.heapify(heap)
    tree, out = cKDTree(x), []
    while heap:
        v, z = heapq.heappop(heap)
        if blocked[z] or score[z] < need[z]:
            continue
        if -v > score[z] + 1e-9:                       # it lost votes since: back in the queue
            heapq.heappush(heap, (-score[z], z))
            continue
        k = by_x.indices[by_x.indptr[z]:by_x.indptr[z + 1]]
        k = k[alive[k]]
        w = wt[k] / (s_along[k] ** 2 + s_across[k] ** 2)
        if z < ns:
            along = float(np.clip((((q[k] - x[z]) @ t[z]) * w).sum() / w.sum(), -3, 3))
            xy = x[z] + _toward_junction(streets, x[z], t[z], along, w.sum()) * t[z]
        else:
            xy = (q[k] * w[:, None]).sum(0) / w.sum()
        out.append({'xy': xy, 'dets': k, 't': t[z]})
        alive[k] = False
        for j in k:
            i = slice(by_det.indptr[j], by_det.indptr[j + 1])
            score[by_det.indices[i]] -= by_det.data[i]
        near = np.array(tree.query_ball_point(x[z], max(S['sep'], S['sep_free'])))
        d = np.hypot(*(x[near] - x[z]).T)
        is_free = near >= ns
        blocked[near[d <= S['sep_free'] if z >= ns else (
            ((d <= S['sep_free']) & is_free)
            | ((d <= S['sep']) & ~is_free & (np.abs(t[near] @ t[z]) > 0.8)))]] = True
    return _merge_carriageways(out)


def _toward_junction(streets, x, t, along, precision):
    """Pull the along-street offset toward d0 metres from the nearest junction."""
    d, j = streets.junctions.query(x)
    if d > 20:
        return along
    al = float((x - streets.junctions.data[j]) @ t)
    want = math.sqrt(max(S['d0'] ** 2 - max(d * d - al * al, 0.0), 0.0)) * (1 if al >= 0 else -1) - al
    p, g = min(precision, S['capn']), 1 / S['snap'] ** 2
    return (along * p + want * g) / (p + g)


def _merge_carriageways(slots, along_m=4.0):
    """Two crossings side by side on parallel ways (a divided street) become one, halfway."""
    if len(slots) < 2:
        return slots
    c = np.array([o['xy'] for o in slots])
    pairs = cKDTree(c).query_pairs(math.hypot(S['merge'], along_m))
    used, out = set(), []
    for i, j in sorted(pairs, key=lambda p: (math.dist(c[p[0]], c[p[1]]), p)):
        t, d = slots[i]['t'], c[j] - c[i]
        if i in used or j in used or abs(t @ slots[j]['t']) < 0.94:
            continue
        if abs(d @ t) <= along_m and abs(d[0] * t[1] - d[1] * t[0]) <= S['merge']:
            used |= {i, j}
            out.append({'xy': (c[i] + c[j]) / 2, 't': t,
                        'dets': np.concatenate([slots[i]['dets'], slots[j]['dets']])})
    return out + [o for k, o in enumerate(slots) if k not in used]


def second_view(town, slots):
    """Without the crossings one pano detected although GROUP_SECOND_VIEW_N or more were near."""
    return [o for o in slots if len(set(town.own[o['dets']])) > 1
            or len(town.tree.query_ball_point(o['xy'], SEE_M)) < gate.GROUP_SECOND_VIEW_N]


def choose(town, slots, sweeps=6):
    """One detection row per crossing: the one the server places nearest, avoiding server merges."""
    if not slots:
        return []
    opts = []
    for o in slots:
        k = np.asarray(o['dets'])
        pos = town.pano_xy[town.own[k]] + ground_range(
            town.dip[k], ps_placement.CAMERA_HEIGHT_M)[:, None] * town.ray[k]
        cost = np.hypot(*(pos - o['xy']).T) + 0.02 * np.hypot(*(o['xy'] - town.pano_xy[town.own[k]]).T)
        i = np.argsort(cost, kind='stable')[:30]
        opts.append((k[i], pos[i], cost[i]))
    c = np.array([o['xy'] for o in slots])
    near, sel = cKDTree(c).query_ball_point(c, 24.0), [0] * len(opts)
    for _ in range(sweeps):
        changed = False
        for i, (k, pos, cost) in enumerate(opts):
            total = cost.copy()
            for j in near[i]:
                if j != i:
                    kj, pj, _ = opts[j]
                    total += SERVER_MERGE_COST * (
                        (np.hypot(*(pos - pj[sel[j]]).T) < SERVER_MERGE_M)
                        & (town.own[k] != town.own[kj[sel[j]]]))
            best = int(np.argmin(total))
            if total[best] < total[sel[i]] - 1e-9:
                sel[i], changed = best, True
        if not changed:
            break
    return [int(opts[i][0][j]) for i, j in enumerate(sel)]


def held(slots):
    """How many detections the crossings hold. ValueError if two crossings hold the same one."""
    rows = [int(k) for o in slots for k in o['dets']]
    if len(set(rows)) < len(rows):
        raise ValueError(f'{len(rows) - len(set(rows))} detection(s) are in more than one crossing')
    return len(rows)


def pick(panos, dets, streets, need_second_view=False):
    """(rows of `dets` to send, {crossings, on_street, free, origin, marks}) for a whole town.
    `marks` counts every row of `dets`: sent, or why not (DROPPED)."""
    town = Town(panos, dets)
    slots = group(town, Streets(town, streets))
    grouped = held(slots)
    # A step that joins crossings belongs here: slots in, slots out, each {'xy', 'dets', 't'}, with
    # the joined crossing holding the detections of all its parts, so that `marks` stays right (one
    # it lost would be counted as one_view). It changes the picks, so it needs a new GROUP_RULE.
    if need_second_view:
        slots = second_view(town, slots)
    kept, rows = held(slots), choose(town, slots)
    free = sum(not o['t'].any() for o in slots)
    return rows, {'crossings': len(slots), 'on_street': len(slots) - free,
                  'free': free, 'origin': [town.frame.lat0, town.frame.lng0],
                  'marks': {'sent': len(rows), 'no_crossing': len(dets) - grouped,
                            'one_view': grouped - kept, 'same_crossing': kept - len(rows)}}


# ---------------------------------------------------------------- the grouped gate file

def check_box(streets, panos):
    """ValueError unless the street file's own query box covers every pano."""
    box = (streets.get('_query') or {}).get('bbox')
    if not box:
        raise ValueError('the street file does not say which box it covers (no _query.bbox)')
    lat, lng = np.array([p[:2] for p in panos], float).T
    pad = STREET_PAD_DEG
    out = ((lng < box[0] - pad) | (lat < box[1] - pad) | (lng > box[2] + pad) | (lat > box[3] + pad)).sum()
    if out:
        raise ValueError(f'{out} pano(s) lie outside the box the street file covers')


def check_cut_off(paint, records):
    """ValueError unless the paint gate was built at the cut-off of the one model that made these
    detections. A gate built higher holds no verdict on the marks in between, so they would be lost."""
    models = {(p['model_id'], p['model_revision'])
              for p in (provenance_for(r, gate.LABEL_TYPE) for r in records
                        if gate.LABEL_TYPE in record_types(r))}
    if not models:
        raise ValueError(f'no {gate.LABEL_TYPE} detector ran on these panos')
    if unknown := sorted(f'{name} ({revision})' for name, revision in models
                            if cut_off_for(revision) is None):
        raise ValueError(f'no confidence cut-off is known for {", ".join(unknown)}: add `cut_off` to '
                         f'its row in detectors.checkpoints.KNOWN_CHECKPOINTS')
    if len(models) > 1:
        raise ValueError(f'the detections come from {len(models)} models '
                         f'({", ".join(sorted(f"{name}, {revision}" for name, revision in models))}); '
                         f'group one model\'s run at a time')
    (name, revision), = models
    cut = cut_off_for(revision)
    if paint.min_confidence != cut:
        raise ValueError(f'{paint.path.name} was built at confidence {paint.min_confidence}, but the '
                         f'cut-off of {name} is {cut}. Rebuild it: python '
                         f'scripts/build_crosswalk_gate.py <run> --min-confidence {cut}')


def usable_marks(paint, records):
    """([(pano row, Crosswalk index, detection)] that would be sent without grouping, and a Counter
    of why each of the others would not)."""
    usable, dropped = [], Counter()
    for row, rec in enumerate(records):
        pid = rec['pano']['panorama_id']
        for i, d in enumerate(detections_of_type(rec, gate.LABEL_TYPE)):
            if not d['confidence'] >= paint.min_confidence:
                why = 'under_cut_off'
            else:
                why = gate.unsendable(d)
                if not why and not paint.keeps(pid, i, d):
                    why = 'no_pixels' if pid in paint.no_pixels else 'no_paint'
            if why:
                dropped[why] += 1
            else:
                usable.append((row, i, d))
    return usable, dropped


def grouped_keeps(usable, records, streets, need_second_view):
    """({(pano id, Crosswalk index)} to send, facts): the usable marks, grouped."""
    panos = [(r['pano']['lat'], r['pano']['lng'], r['pano']['camera_heading']) for r in records]
    check_box(streets, panos)
    rows, facts = pick(panos, [(row, d['x_normalized'], d['y_normalized'], d['confidence'])
                               for row, _, d in usable], streets, need_second_view)
    return {(records[usable[k][0]]['pano']['panorama_id'], usable[k][1]) for k in rows}, facts


def carried_keeps(old_path, raw, paint, results, need_second_view):
    """({(pano id, index)} the existing grouped file keeps, its `grouping_build`), when the results
    file is that file's own or a pure append of it and the paint gate judges the covered lines as
    it did then. Otherwise ValueError: a started campaign must never see its picks change."""
    old = json.loads(old_path.read_text(encoding='utf-8'))
    size, facts = old['results_bytes'], old['grouping_build']
    if 'marks' not in facts:
        raise ValueError(f'{old_path.name} was written by an older version of this script, which did '
                         f'not count the marks it dropped. If nothing was sent through it, delete it '
                         f'and run this again; if a campaign has started, finish it with that version.')
    if hashlib.sha256(raw[:size]).hexdigest() != old['results_sha256'] or (
            len(raw) > size and raw[size - 1:size] != b'\n'):
        why = 'the results lines it covers were changed'
    elif {k: old.get(k) for k in gate.rule_identity(need_second_view)} != gate.rule_identity(
            need_second_view) or old['min_confidence'] != paint.min_confidence:
        why = 'it was built under other settings (--second-view, or the confidence floor)'
    elif paint.verdict_digest(results, facts['lines']) != facts['paint_verdicts_sha256']:
        why = 'the paint gate now judges some of those lines differently'
    else:
        return {(pid, r[0]) for pid, e in old['panos'].items() for r in e['dets'] if r[4]}, facts
    raise ValueError(f'{old_path.name} exists, but {why}. If nothing was sent through it, delete '
                     f'it and run this again to group the whole town afresh. If a campaign has '
                     f'started, restore the files it started with: new picks would add second '
                     f'labels to crosswalks that already have one.')


def build(results, need_second_view=False, osm=None, allow_source=False):
    """Write the grouped gate beside `results` and return its document."""
    results = Path(results)
    raw = results.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    ids = [r['pano']['panorama_id'] for r in records]
    if len(set(ids)) < len(ids):
        raise ValueError(f'{len(ids) - len(set(ids))} pano(s) are on more than one line')
    paint = gate.load_for_send(results, sha, len(raw), math.inf)     # at whatever floor it has
    doc = json.loads(json.dumps(paint.doc))
    if set(doc.get('sources') or ['unknown']) - {'mapillary'} and not allow_source:
        raise ValueError(f'sources {doc.get("sources")}: grouping was measured on Mapillary only '
                         f'(--allow-source overrides, recorded)')
    check_cut_off(paint, records)
    usable, dropped = usable_marks(paint, records)
    path = gate.gate_path_for(results, grouped=True)
    if path.exists():
        if osm is not None:
            raise ValueError(f'--osm would change nothing: the picks are carried over from '
                             f'{path.name}. If nothing was sent through it, delete it and run this '
                             f'again to group the whole town with those streets. If a campaign has '
                             f'started, leave --osm out: its picks must not change.')
        try:
            keeps, facts = carried_keeps(path, raw, paint, results, need_second_view)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError, LookupError, TypeError,
                AttributeError) as e:
            raise ValueError(f'{path.name} is malformed or unreadable ({type(e).__name__}: {e}). Restore it from '
                             f'git, or, if nothing was sent through it, delete it and run this '
                             f'again.') from None
    else:
        area = json.loads((results.parent / 'area.geojson').read_text(encoding='utf-8'))
        streets, street_path, _ = position_check.load_or_fetch_streets(results.parent, area, osm)
        keeps, facts = grouped_keeps(usable, records, streets, need_second_view)
        facts.update(grouped_lines=len(records), streets_sha256=gate.file_digest(street_path)[0],
                     streets_date=(streets.get('osm3s') or {}).get('timestamp_osm_base'),
                     streets_query=streets['_query'], source_override=bool(allow_source))
    counts = dict(paint.counts, keep=len(keeps), sendable_keep=len(keeps))
    # Usable marks on panos appended after the grouping: never sent, only counted.
    late = sum(row >= facts['grouped_lines'] for row, _, _ in usable)
    by_grouping = ('sent', 'no_crossing', 'one_view', 'same_crossing')    # as they were grouped
    marks = {k: facts['marks'][k] if k in by_grouping else dropped[k] for k in ('sent', *DROPPED)}
    marks['appended'] = late
    total = sum(len(detections_of_type(r, gate.LABEL_TYPE)) for r in records)
    if sum(marks.values()) != total or marks['sent'] != len(keeps):
        raise ValueError(f'the marks do not add up ({marks}, {len(keeps)} picks, {total} in the '
                         f'file): a bug in this script, nothing was written')
    facts = dict(facts, lines=len(records), marks=marks,
                 paint_verdicts_sha256=paint.verdict_digest(results, len(records)),
                 appended_not_sent=late)
    for pid, entry in doc['panos'].items():
        for r in entry['dets']:
            r[4] = (pid, r[0]) in keeps
    doc.update(gate.rule_identity(need_second_view), paint_gate_sha256=paint.sha256, counts=counts,
               grouping_build=facts, built_utc=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    gate.write_gate(path, doc)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('results', type=Path, help='a run directory (its results.jsonl) or a results file')
    ap.add_argument('--second-view', action='store_true',
                    help=f'drop a crossing only one pano detected although {gate.GROUP_SECOND_VIEW_N} '
                         f'or more were within {SEE_M:g} m')
    ap.add_argument('--osm', type=Path, help='a street file to use instead of osm_streets.json '
                                             '(refused once a grouped file exists)')
    ap.add_argument('--allow-source', action='store_true',
                    help='group a run that is not Mapillary (never measured; recorded)')
    a = ap.parse_args(argv)
    results = a.results / 'results.jsonl' if a.results.is_dir() else a.results
    try:
        doc = build(results, a.second_view, a.osm, a.allow_source)
    except (OSError, ValueError) as e:
        raise SystemExit(f'Error: {e}')
    f = doc['grouping_build']
    print(f'{gate.gate_path_for(results, grouped=True)}: {doc["counts"]["keep"]} label(s), one per '
          f'crossing ({f["on_street"]} on a street, {f["free"]} off it); streets of '
          f'{f["streets_date"]}. {f["appended_not_sent"]} detection(s) on panos added after the '
          f'grouping will not be sent.')
    print(f'Every Crosswalk detection in the file ({sum(f["marks"].values())}):')
    for why, text in {'sent': 'sent', **DROPPED}.items():
        print(f'  {f["marks"][why]:7}  {text}')
    if f['free'] > f['on_street']:
        print('WARNING: most crossings lie on no known street. Check that the street file is whole '
              'and of this town.')


if __name__ == '__main__':
    main()
