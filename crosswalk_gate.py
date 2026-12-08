"""The Crosswalk send-path gate: the torch-free half (rule, static flags, gate file, verdicts).

crosswalk_s4 fires on things that look like zebra paint: the capture vehicle's own roof,
brick and paver sidewalks, stop text and stripes, shadows. A second, independent model removes
most of them: keep a Crosswalk label only when a semantic segmenter also sees crosswalk paint
right where the label sits. Two halves:

- **Build** (GPU, offline, once per results file): ``scripts/build_crosswalk_gate.py`` runs the
  segmenter over every pano that has a Crosswalk candidate and writes ``crosswalk_gate.json``
  beside the results file (``<stem>.crosswalk_gate.json`` beside any other file name).
- **Send**: ``send_to_ps.py`` loads it (``load_for_send``), refuses a missing, stale or
  other-rule gate, drops the detections the gate says to drop (``SendGate.keeps``, applied in
  ``send_to_ps.transform_record``), and records the rule in the submission record.

The rule (``RULE`` = crosswalk_gate_v1; frozen on Juneau on 2026-12-08 and applied unchanged to
the Rio Linda and Richmond rating pages, docs/crosswalk-send-gate.md):

- Segmenter: ``SEGMENTER_ID`` at ``SEGMENTER_REVISION``, Mapillary Vistas classes 8
  ("Crosswalk - Plain") and 23 ("Lane Marking - Crosswalk"); six 90-degree views at yaws
  0..300 pitched -30 degrees, 1024 x 1024 each, from the pano capped at 4096 px wide; every
  crosswalk pixel of every view projected into one 2048 x 1024 pano-frame mask.
- Keep a Crosswalk detection iff a crosswalk mask pixel lies within ``RADIUS`` = 0.02 of it,
  Euclidean in normalized (x, y), with x wrapped at the 360-degree seam.
- No pixels (the pano could not be fetched or read): fall back to the static rule, on
  Mapillary only (``STATIC['sources']``). A detection there is kept unless it is static.
  On any other source a no-pixels detection is dropped, because nothing vouches for it.
- Static (a capture-vehicle part, fixed in the camera frame): across the detection's
  sequence, thinned to frames ``thin_m`` = 20 m apart in capture order, at least
  ``min_hits`` = 3 other frames, and at least ``min_share`` = 10% of them, hold a stored
  Crosswalk detection within ``radius`` = 0.010 of the same (x, y).

The gate file is bound to the results file it was built from (sha256 and byte length), so a
gate cannot vouch for a file edited after it ran. The rule identity (``rule_identity``) binds
a campaign: a campaign sent under one rule is never resumed under another.

Stdlib only: send_to_ps.py and the tests import it without torch or numpy.

Example::

    >>> verdict(0.004, None, None)
    True
    >>> verdict(0.03, None, None), verdict(None, None, None)
    (False, False)
    >>> verdict(None, 'fetch failed', False), verdict(None, 'fetch failed', True)
    (True, False)
    >>> verdict(None, 'fetch failed', None)     # no static flag (not Mapillary): drop
    False
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import geo
from detectors.registry import CROSSWALK, detections_of_type, spec_for

RULE = 'crosswalk_gate_v1'
LABEL_TYPE = CROSSWALK
GATE_FILE_VERSION = 1
RADIUS = 0.02
SEGMENTER_ID = 'facebook/mask2former-swin-large-mapillary-vistas-semantic'
SEGMENTER_REVISION = '4772b6bf101d91f2534c106dc524d906aeb3c68a'
SEGMENTER = {
    'id': SEGMENTER_ID,
    'revision': SEGMENTER_REVISION,
    'classes': {8: 'Crosswalk - Plain', 23: 'Lane Marking - Crosswalk'},
    'views': {'yaws': [0.0, 60.0, 120.0, 180.0, 240.0, 300.0], 'pitch': -30.0, 'fov': 90.0,
              'size': 1024},
    'source_w': 4096,
    'grid': [2048, 1024],
}
STATIC = {'sources': ['mapillary'], 'radius': 0.010, 'min_share': 0.10, 'min_hits': 3,
          'thin_m': 20.0}
# Distances beyond this are stored as null: only "within RADIUS" decides anything.
MAX_DISTANCE = 0.05
DET_FIELDS = ['index', 'x', 'y', 'seg_dist', 'static', 'keep']


def rule_identity():
    """What a campaign is bound to: two gates with equal identities apply the same rule.

    The segmenter's class map is written with string keys, as JSON stores it, so the
    identity read back from a file or a submission record compares equal to this one.
    """
    segmenter = dict(SEGMENTER, classes={str(k): v for k, v in SEGMENTER['classes'].items()})
    return {'rule': RULE, 'radius': RADIUS, 'segmenter': segmenter, 'static_fallback': STATIC}


def gate_path_for(results_path):
    """crosswalk_gate.json beside results.jsonl, <stem>.crosswalk_gate.json beside any other
    file (the position_check.check_path_for convention), so a gate built for a derived file
    never overwrites the run's own."""
    results_path = Path(results_path)
    prefix = '' if results_path.name == 'results.jsonl' else results_path.stem + '.'
    return results_path.parent / f'{prefix}crosswalk_gate.json'


def file_digest(path):
    """(sha256 hex, byte length) of a file."""
    digest, size = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def verdict(seg_dist, no_pixels, static):
    """Keep one Crosswalk detection? (See the module docstring for the rule.)

    seg_dist: distance to the nearest crosswalk mask pixel, None when none lies within
    MAX_DISTANCE. no_pixels: None when the segmenter ran, else why it could not.
    static: the static flag (True/False), or None where it is not computed.
    """
    if no_pixels:
        return static is False
    return seg_dist is not None and seg_dist <= RADIUS


def candidates(record, min_confidence):
    """[(index, detection)] of the record's Crosswalk detections at or above min_confidence,
    indexed in stored order (registry.detections_of_type), which is the order
    send_to_ps.transform_record walks them in."""
    return [(i, d) for i, d in enumerate(detections_of_type(record, LABEL_TYPE))
            if d['confidence'] >= min_confidence]


def _wrapped_distance(x1, y1, x2, y2):
    dx = abs(x1 - x2)
    dx = min(dx, 1.0 - dx)
    return math.hypot(dx, y1 - y2)


def static_flags(records, min_confidence, params=None):
    """{(pano_id, index): bool} for every Crosswalk candidate on a static-rule source.

    Candidates on other sources get no entry (their flag is None). Every stored Crosswalk
    detection counts toward a hotspot, at any confidence; only candidates are flagged.

    Usage::

        flags = static_flags(records, 0.23)
        flags[('1026849740504774', 0)]   # True: on the capture vehicle
    """
    p = dict(STATIC, **(params or {}))
    r = p['radius']
    panos = {}
    for rec in records:
        pano = rec['pano']
        if pano.get('source') not in p['sources']:
            continue
        sm = pano.get('source_metadata') or {}
        panos[pano['panorama_id']] = {
            'seq': pano.get('sequence_id') or sm.get('sequence') or '?',
            't': sm.get('captured_at') or 0, 'lat': pano['lat'], 'lng': pano['lng'],
            'dets': [(d['x_normalized'], d['y_normalized'])
                     for d in detections_of_type(rec, LABEL_TYPE)],
            'cands': candidates(rec, min_confidence)}
    by_seq = defaultdict(list)
    for pid, v in panos.items():
        by_seq[v['seq']].append(pid)
    # Grid buckets one cell wide in each direction (cell >= r), x wrapped, so a query only
    # looks at its 3 x 3 neighbourhood.
    n = max(1, int(1.0 / r))
    flags = {}
    for pids in by_seq.values():
        pids.sort(key=lambda q: (panos[q]['t'], q))
        frames = []
        for q in pids:
            if not frames or geo.haversine_m(panos[frames[-1]]['lat'], panos[frames[-1]]['lng'],
                                             panos[q]['lat'], panos[q]['lng']) >= p['thin_m']:
                frames.append(q)
        index = {q: k for k, q in enumerate(frames)}
        grid = defaultdict(list)
        for k, q in enumerate(frames):
            for x, y in panos[q]['dets']:
                grid[(int(x * n) % n, min(n - 1, int(y * n)))].append((k, x, y))
        for pid in pids:
            own = index.get(pid)
            n_other = len(frames) - (1 if own is not None else 0)
            for i, d in panos[pid]['cands']:
                x, y = d['x_normalized'], d['y_normalized']
                hit = set()
                cx, cy = int(x * n) % n, min(n - 1, int(y * n))
                cells = {((cx + a) % n, cy + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
                for cell in cells:
                    for k, hx, hy in grid.get(cell, ()):
                        if k != own and _wrapped_distance(x, y, hx, hy) <= r:
                            hit.add(k)
                h = len(hit)
                flags[(pid, i)] = (n_other > 0 and h >= p['min_hits']
                                   and h / n_other >= p['min_share'])
    return flags


def build_gate(results_path, records, distances, min_confidence, segmenter_revision):
    """The gate document for a results file.

    distances: {pano_id: {'no_pixels': None or reason, 'seg_dist': {index: float or None}}}
    for every pano with a candidate (scripts/build_crosswalk_gate.py measures them).
    Raises ValueError when a candidate pano has no measurement or the segmenter revision is
    not the rule's.
    """
    if segmenter_revision != SEGMENTER_REVISION:
        raise ValueError(f'segmenter revision {segmenter_revision!r} is not the rule\'s '
                         f'{SEGMENTER_REVISION!r}')
    sha, size = file_digest(results_path)
    flags = static_flags(records, min_confidence)
    panos, sources = {}, set()
    counts = defaultdict(int)
    for rec in records:
        cands = candidates(rec, min_confidence)
        if not cands:
            continue
        pid = rec['pano']['panorama_id']
        sources.add(rec['pano'].get('source'))
        if pid not in distances:
            raise ValueError(f'pano {pid} has Crosswalk candidates but no segmenter result')
        m = distances[pid]
        no_pixels = m.get('no_pixels')
        rows = []
        for i, d in cands:
            dist = None if no_pixels else m['seg_dist'].get(i)
            static = flags.get((pid, i))
            keep = verdict(dist, no_pixels, static)
            rows.append([i, d['x_normalized'], d['y_normalized'], dist, static, keep])
            counts['candidates'] += 1
            counts['keep'] += keep
            counts['static'] += bool(static)
            counts['no_pixels_candidates'] += bool(no_pixels)
        counts['panos'] += 1
        counts['no_pixels_panos'] += bool(no_pixels)
        panos[pid] = {'no_pixels': no_pixels, 'dets': rows}
    return {
        'version': GATE_FILE_VERSION,
        **rule_identity(),
        'label_type': LABEL_TYPE,
        'min_confidence': min_confidence,
        'results_file': Path(results_path).name,
        'results_sha256': sha,
        'results_bytes': size,
        'sources': sorted(s for s in sources if s),
        'built_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'counts': dict(counts),
        'det_fields': DET_FIELDS,
        'panos': panos,
    }


def write_gate(path, doc):
    """Write a gate document whole-or-not-at-all (a truncated gate would refuse the send)."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(doc, f, separators=(',', ':'))
        f.write('\n')
    os.replace(tmp, path)


class SendGate:
    """A loaded, verified gate: per-detection verdicts and what the submission record keeps."""

    def __init__(self, doc, path, sha256):
        self.path, self.sha256 = Path(path), sha256
        self.min_confidence = doc['min_confidence']
        self.counts = doc.get('counts') or {}
        self._panos = doc['panos']

    def keeps(self, pano_id, index, detection):
        """Whether the gate keeps this Crosswalk detection. Raises ValueError when the gate
        holds no verdict for it, or holds one for a different point: a gate that cannot
        vouch for a detection must not let it through or silently drop it."""
        entry = self._panos.get(pano_id)
        row = None
        if entry is not None:
            row = next((r for r in entry['dets'] if r[0] == index), None)
        if row is None:
            raise ValueError(
                f'{self.path.name} holds no verdict for Crosswalk detection {index} of pano '
                f'{pano_id} (confidence {detection["confidence"]}); it covers detections at or '
                f'above {self.min_confidence}. Rebuild it: python scripts/build_crosswalk_gate.py')
        if (row[1], row[2]) != (detection['x_normalized'], detection['y_normalized']):
            raise ValueError(
                f'{self.path.name}: detection {index} of pano {pano_id} sits at '
                f'({detection["x_normalized"]}, {detection["y_normalized"]}) but the gate '
                f'judged ({row[1]}, {row[2]}). Rebuild the gate.')
        return bool(row[5])

    def record_value(self):
        """The submission record's `crosswalk_gate` entry for a campaign sent under this gate."""
        return {**rule_identity(), 'gate_file': self.path.name, 'gate_sha256': self.sha256,
                'counts': self.counts}


def load_for_send(results_path, results_sha256, results_bytes, min_confidence):
    """The SendGate for a results file, or ValueError saying why it cannot gate a send:
    missing, unreadable, built from another version of the file (sha256 or length),
    under another rule, or covering fewer detections than this send's threshold reaches."""
    path = gate_path_for(results_path)
    rebuild = f'python scripts/build_crosswalk_gate.py {Path(results_path).as_posix()}'
    if not path.exists():
        raise ValueError(f'no Crosswalk gate beside {Path(results_path).name} ({path.name} '
                         f'missing). Build it: {rebuild}')
    try:
        raw = path.read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as e:
        raise ValueError(f'{path.name} is unreadable ({e}). Rebuild it: {rebuild}') from None
    if doc.get('version') != GATE_FILE_VERSION:
        raise ValueError(f'{path.name} has format version {doc.get("version")!r}, not '
                         f'{GATE_FILE_VERSION}. Rebuild it: {rebuild}')
    if (doc.get('results_sha256'), doc.get('results_bytes')) != (results_sha256, results_bytes):
        raise ValueError(
            f'{path.name} describes a different version of {Path(results_path).name} (sha256 '
            f'{str(doc.get("results_sha256"))[:12]}..., {doc.get("results_bytes")} bytes; the '
            f'file is {results_sha256[:12]}..., {results_bytes} bytes): the file changed after '
            f'the gate was built. Rebuild it: {rebuild}')
    found = {k: doc.get(k) for k in rule_identity()}
    if found != rule_identity():
        raise ValueError(f'{path.name} was built under another rule ({found.get("rule")!r}, '
                         f'segmenter revision {(found.get("segmenter") or {}).get("revision")!r}, '
                         f'radius {found.get("radius")!r}); this code applies {RULE}. '
                         f'Rebuild it: {rebuild}')
    if min_confidence < doc.get('min_confidence', math.inf):
        raise ValueError(f'{path.name} judges Crosswalk detections at or above '
                         f'{doc.get("min_confidence")}, but this send reaches down to '
                         f'{min_confidence}. Rebuild it with --min-confidence {min_confidence}.')
    return SendGate(doc, path, hashlib.sha256(raw).hexdigest())


def same_rule(recorded, current):
    """Do two `crosswalk_gate` record values (None = ungated: a campaign sent before the gate
    existed, or under --no-crosswalk-gate) apply the same rule? The gate file's sha256 is not
    part of it: a gate rebuilt after a pure append judges the old lines the same way."""
    def ident(v):
        if not v or v.get('overridden'):
            return None
        return {k: v.get(k) for k in rule_identity()}
    return ident(recorded) == ident(current)


def default_min_confidence():
    """The Crosswalk operating point, the gate's default coverage."""
    return spec_for(LABEL_TYPE).operational_confidence
