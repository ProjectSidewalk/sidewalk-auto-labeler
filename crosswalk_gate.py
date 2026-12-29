"""The Crosswalk send-path gate: the torch-free half (rule, gate file, verdicts).

crosswalk_s4 fires on things that look like zebra paint: the capture vehicle's own roof,
brick and paver sidewalks, stop text and stripes, shadows. A second, independent model removes
most of them: keep a Crosswalk label only when a semantic segmenter also sees crosswalk paint
right where the label sits. Two halves:

- **Build** (GPU, offline, once per results file): ``scripts/build_crosswalk_gate.py`` runs the
  segmenter over every pano that has a Crosswalk candidate and writes ``crosswalk_gate.json``
  beside the results file (``<stem>.crosswalk_gate.json`` beside any other file name).
- **Send**: ``send_to_ps.py`` loads it (``load_for_send``), refuses a missing, stale, malformed
  or other-rule gate, drops the detections the gate says to drop (``SendGate.keeps``, applied in
  ``send_to_ps.transform_record``), and records the gate in the submission record.

The rule (``RULE`` = crosswalk_gate_v1; frozen on Juneau on 2026-12-08 and applied unchanged to
the Rio Linda and Richmond rating pages, docs/crosswalk-send-gate.md):

- Segmenter: ``SEGMENTER_ID`` at ``SEGMENTER_REVISION``, Mapillary Vistas classes 8
  ("Crosswalk - Plain") and 23 ("Lane Marking - Crosswalk"); six 90-degree views at yaws
  0..300 pitched -30 degrees, 1024 x 1024 each, from the pano capped at 4096 px wide; every
  crosswalk pixel of every view projected into one 2048 x 1024 pano-frame mask.
- Keep a Crosswalk detection iff a crosswalk mask pixel lies within ``RADIUS`` = 0.02 of it,
  Euclidean in normalized (x, y), with x wrapped at the 360-degree seam.
- No pixels (the pano could not be fetched or read, after retries): the detection is DROPPED,
  on every source (Jon, 2026-12-08). The gate file lists every such pano, and send_to_ps.py
  refuses a gate that has any unless --drop-ungated is given, which it records.

The gate file is bound to the results file it was built from (sha256 and byte length), so a
gate cannot vouch for a file edited after it ran. A campaign is bound to the rule
(``rule_identity``) and to the verdicts of its gate (``SendGate.verdict_digest``) over every
line the results file had when the record was last written, sent or not: a rebuilt gate resumes
the campaign only if it judges all of those lines the same way.

Stdlib only: send_to_ps.py and the tests import it without torch or numpy.

Example::

    >>> verdict(0.004, None), verdict(0.02, None)
    (True, True)
    >>> verdict(0.02001, None), verdict(None, None)
    (False, False)
    >>> verdict(None, 'failure: Graph API metadata unavailable')   # no pixels: dropped
    False
"""
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from detectors import beyond_range_gate, on_camera_rig
from detectors.registry import CROSSWALK, HOLD_KEY, detections_of_type, spec_for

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
NO_PIXELS = 'drop'
# Distances beyond this are stored as null: only "within RADIUS" decides anything.
MAX_DISTANCE = 0.05
# One label per crosswalk (#210, scripts/crosswalk_grouping.py): a gate whose keeps are narrowed to
# one detection per crossing. Its settings are part of the rule a campaign is bound to; frozen
# 2026-12-24 (#228). Change one, or a constant of that script, and the rule needs a new name.
GROUP_RULE = RULE + '+one_per_crossing_h1'
GROUP_SETTINGS = {'h': 2.6, 'a0': 0.8, 'a1': 0.03, 'gate': 7.0, 'tau': 0.45, 'rho': 0.05,
                  'sep': 8.0, 'sep_free': 9.0, 'jmin': 5.0, 'far': 0.6, 'snap': 1.0, 'capn': 1.0,
                  'd0': 9.0, 'merge': 12.0, 'free_weight': 0.3}
GROUP_SECOND_VIEW_N = 5
DET_FIELDS = ['index', 'x', 'y', 'seg_dist', 'keep']


class GateRefused(ValueError):
    """The gate cannot gate this send. `short` is the reason without the rebuild hint (what a
    submission record keeps, so no local path lands in a tracked file)."""

    def __init__(self, short, hint=''):
        super().__init__(short + (f' {hint}' if hint else ''))
        self.short = short


class MissingVerdict(ValueError):
    """The gate holds no verdict for a sendable detection, or one for another point. The send
    stops: a gate that cannot vouch for a detection must neither pass nor silently drop it."""


def rule_identity(second_view=None):
    """What a campaign is bound to: two gates with equal identities apply the same rule.
    second_view None is the paint gate; True or False is one label per crossing (#210), with or
    without the second-view rule.

    The segmenter's class map is written with string keys, as JSON stores it, so the
    identity read back from a file or a submission record compares equal to this one.
    """
    segmenter = dict(SEGMENTER, classes={str(k): v for k, v in SEGMENTER['classes'].items()})
    identity = {'rule': RULE, 'radius': RADIUS, 'segmenter': segmenter,
                'no_pixels_policy': NO_PIXELS}
    if second_view is not None:
        identity.update(rule=GROUP_RULE, grouping={
            'settings': GROUP_SETTINGS, 'second_view': GROUP_SECOND_VIEW_N if second_view else None})
    return identity


def identity_sha256():
    """sha256 of the rule identity (the build step's cache key, beside the candidate points)."""
    return hashlib.sha256(json.dumps(rule_identity(), sort_keys=True).encode()).hexdigest()


def gate_path_for(results_path, grouped=False):
    """crosswalk_gate.json beside results.jsonl, <stem>.crosswalk_gate.json beside any other
    file (the position_check.check_path_for convention), so a gate built for a derived file
    never overwrites the run's own. grouped: crosswalk_grouped_gate.json, the same way."""
    results_path = Path(results_path)
    prefix = '' if results_path.name == 'results.jsonl' else results_path.stem + '.'
    return results_path.parent / f'{prefix}crosswalk_{"grouped_" if grouped else ""}gate.json'


def file_digest(path):
    """(sha256 hex, byte length) of a file."""
    digest, size = hashlib.sha256(), 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def verdict(seg_dist, no_pixels):
    """Keep one Crosswalk detection? seg_dist: distance to the nearest crosswalk mask pixel,
    None when none lies within MAX_DISTANCE. no_pixels: None when the segmenter ran, else why
    it could not (then the detection is dropped)."""
    if no_pixels:
        return False
    return seg_dist is not None and seg_dist <= RADIUS


def candidates(record, min_confidence):
    """[(index, detection)] of the record's Crosswalk detections at or above min_confidence,
    indexed in stored order (registry.detections_of_type), which is the order
    send_to_ps.transform_record walks them in."""
    return [(i, d) for i, d in enumerate(detections_of_type(record, LABEL_TYPE))
            if d['confidence'] >= min_confidence]


def unsendable(detection):
    """Why send_to_ps would not send this candidate even if the gate kept it: 'held' (marked
    HOLD_KEY in the file), 'on_vehicle' (the type's rig mask), 'too_far' (its range gate), or None."""
    if HOLD_KEY in detection:
        return 'held'
    spec = spec_for(LABEL_TYPE)
    y = detection['y_normalized']
    if spec.mask_rig and on_camera_rig(y):
        return 'on_vehicle'
    return 'too_far' if beyond_range_gate(y, spec.min_depression_deg) else None


def sendable(detection):
    """Would send_to_ps send this candidate if the gate kept it? Only for the counts: the gate
    judges every candidate."""
    return unsendable(detection) is None


def started_campaigns(results_path):
    """{endpoint: how many leading non-blank lines of the results file its gated campaign is bound
    to the verdicts of} (`verdicts_lines`), from the submission record, for the endpoints that
    hold sent lines (the endpoint entry, or its types.Crosswalk). A campaign sent ungated binds
    nothing. Raises ValueError when the record cannot be read."""
    path = Path(f'{results_path}.submission.json')
    if not path.exists():
        return {}
    bound = {}
    try:
        endpoints = json.loads(path.read_text(encoding='utf-8')).get('endpoints', {})
        for name, endpoint in endpoints.items():
            for entry in (endpoint, (endpoint.get('types') or {}).get(LABEL_TYPE) or {}):
                gate = entry.get('crosswalk_gate') or {}
                lines = gate.get('verdicts_lines') or 0
                if ((entry.get('submitted_lines') or gate.get('grouping'))
                        and not gate.get('overridden') and lines > 0):
                    bound[name] = max(lines, bound.get(name, 0))
    except (OSError, ValueError, AttributeError, TypeError) as e:
        raise ValueError(f'{path.name} is unreadable ({e}), so the verdicts a started campaign is '
                         f'bound to are unknown. Restore it before rebuilding the gate.') from None
    return bound


def build_gate(results_path, records, distances, min_confidence, segmenter_revision,
               environments=None, pixel_origins=None):
    """The gate document for a results file.

    distances: {pano_id: {'no_pixels': None or reason, 'seg_dist': {index: float or None}}}
    for every pano with a candidate (scripts/build_crosswalk_gate.py measures them).
    environments: the software and device the distances came from (recorded, not checked).
    pixel_origins: {origin: panos}, where the measured pixels came from (recorded, not checked).
    Raises ValueError when a candidate pano has no measurement or the segmenter revision is
    not the rule's.
    """
    if segmenter_revision != SEGMENTER_REVISION:
        raise ValueError(f'segmenter revision {segmenter_revision!r} is not the rule\'s '
                         f'{SEGMENTER_REVISION!r}')
    sha, size = file_digest(results_path)
    panos, no_pixels, sources = {}, {}, set()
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
        reason = m.get('no_pixels')
        rows = []
        for i, d in cands:
            dist = None if reason else m['seg_dist'].get(i)
            keep = verdict(dist, reason)
            rows.append([i, d['x_normalized'], d['y_normalized'], dist, keep])
            counts['candidates'] += 1
            counts['keep'] += keep
            if sendable(d):
                counts['sendable'] += 1
                counts['sendable_keep'] += keep
                counts['sendable_no_pixels'] += bool(reason)
        counts['panos'] += 1
        if reason:
            no_pixels[pid] = reason
        panos[pid] = {'no_pixels': reason, 'dets': rows}
    counts['no_pixels_panos'] = len(no_pixels)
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
        'environments': environments or [],
        'pixel_origins': pixel_origins or {},
        'counts': dict(counts),
        'no_pixels': dict(sorted(no_pixels.items())),
        'det_fields': DET_FIELDS,
        'panos': panos,
    }


def write_gate(path, doc):
    """Write a gate document whole-or-not-at-all (a truncated gate would refuse the send).
    One pano per line, so the tracked file diffs pano by pano when it is rebuilt."""
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    head = {k: v for k, v in doc.items() if k != 'panos'}
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(head, separators=(',', ':'))[:-1] + ',"panos":{\n')
        items = list(doc['panos'].items())
        for n, (pid, entry) in enumerate(items):
            sep = ',' if n < len(items) - 1 else ''
            f.write(f'{json.dumps(pid)}:{json.dumps(entry, separators=(",", ":"))}{sep}\n')
        f.write('}}\n')
    os.replace(tmp, path)


class SendGate:
    """A loaded, verified gate: per-detection verdicts and what the submission record keeps."""

    def __init__(self, doc, path, sha256):
        self.path, self.sha256, self.doc = Path(path), sha256, doc
        self.identity = {k: doc[k] for k in rule_identity(
            False if doc['rule'] == GROUP_RULE else None)}
        self.min_confidence = doc['min_confidence']
        self.counts = doc.get('counts') or {}
        self.no_pixels = dict(doc.get('no_pixels') or {})
        self._panos = doc['panos']

    def keeps(self, pano_id, index, detection):
        """Whether the gate keeps this Crosswalk detection. Raises MissingVerdict when the
        gate holds no verdict for it, or holds one for a different point."""
        entry = self._panos.get(pano_id)
        row = None
        if entry is not None:
            row = next((r for r in entry['dets'] if r[0] == index), None)
        if row is None:
            raise MissingVerdict(
                f'{self.path.name} holds no verdict for Crosswalk detection {index} of pano '
                f'{pano_id} (confidence {detection["confidence"]}); it covers detections at or '
                f'above {self.min_confidence}. Rebuild it: python scripts/build_crosswalk_gate.py')
        if (row[1], row[2]) != (detection['x_normalized'], detection['y_normalized']):
            raise MissingVerdict(
                f'{self.path.name}: detection {index} of pano {pano_id} sits at '
                f'({detection["x_normalized"]}, {detection["y_normalized"]}) but the gate '
                f'judged ({row[1]}, {row[2]}). Rebuild the gate.')
        return bool(row[4])

    def verdict_digest(self, input_file, n_lines):
        """sha256 of the keep/drop verdicts on the first n_lines non-blank lines of the
        results file (pano id, index, point, keep), sent or not. Two gates with equal digests
        over those lines put the same labels on the server from any of them."""
        out = []
        with open(input_file, encoding='utf-8') as f:
            seen = 0
            for line in f:
                if not line.strip():
                    continue
                seen += 1
                if seen > n_lines:
                    break
                pid = (json.loads(line).get('pano') or {}).get('panorama_id')
                entry = self._panos.get(pid)
                if entry is not None:
                    out.append([pid, [[r[0], r[1], r[2], bool(r[4])] for r in entry['dets']]])
        return hashlib.sha256(json.dumps(out, separators=(',', ':')).encode()).hexdigest()

    def record_value(self, input_file, total_lines, drop_ungated=False):
        """The submission record's `crosswalk_gate` entry for a campaign sent under this gate."""
        value = {**self.identity, 'gate_file': self.path.name, 'gate_sha256': self.sha256,
                 'verdicts_sha256': self.verdict_digest(input_file, total_lines),
                 'verdicts_lines': total_lines, 'counts': self.counts}
        if self.no_pixels:
            value['ungated_dropped'] = {'flag': '--drop-ungated' if drop_ungated else None,
                                        'labels': self.counts.get('sendable_no_pixels', 0),
                                        'panos': sorted(self.no_pixels)}
        return value


def load_for_send(results_path, results_sha256, results_bytes, min_confidence, grouped=False):
    """The SendGate for a results file, or GateRefused saying why it cannot gate a send:
    missing, unreadable or malformed, built from another version of the file (sha256 or
    length), under another rule, or covering fewer detections than this send's threshold
    reaches. A gate with panos it could not judge (no pixels) loads; the caller decides.

    grouped: load the one-label-per-crossing file (#210) instead. It must also name the paint gate
    now beside it, and have been built at exactly this threshold: a higher one would drop a
    crossing whose chosen detection is weaker."""
    path = gate_path_for(results_path, grouped)
    script = 'crosswalk_grouping' if grouped else 'build_crosswalk_gate'
    hint = f'Rebuild it: python scripts/{script}.py {Path(results_path).as_posix()}'
    if not path.exists():
        raise GateRefused(f'no Crosswalk gate beside {Path(results_path).name} ({path.name} '
                          f'missing).', hint.replace('Rebuild', 'Build'))
    try:
        raw = path.read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as e:
        raise GateRefused(f'{path.name} is unreadable ({e}).', hint) from None
    if not isinstance(doc, dict) or doc.get('version') != GATE_FILE_VERSION:
        version = doc.get('version') if isinstance(doc, dict) else type(doc).__name__
        raise GateRefused(f'{path.name} has format version {version!r}, not '
                          f'{GATE_FILE_VERSION}.', hint)
    if (doc.get('results_sha256'), doc.get('results_bytes')) != (results_sha256, results_bytes):
        raise GateRefused(
            f'{path.name} describes a different version of {Path(results_path).name} (sha256 '
            f'{str(doc.get("results_sha256"))[:12]}..., {doc.get("results_bytes")} bytes; the '
            f'file is {results_sha256[:12]}..., {results_bytes} bytes): the file changed after '
            f'the gate was built.', hint)
    grouping = doc.get('grouping')
    expected = rule_identity(isinstance(grouping, dict) and bool(grouping.get('second_view'))
                             if grouped else None)
    found = {k: doc.get(k) for k in expected}
    if found != expected:
        seg = found.get('segmenter') if isinstance(found.get('segmenter'), dict) else {}
        raise GateRefused(f'{path.name} was built under another rule ({found.get("rule")!r}, '
                          f'segmenter revision {seg.get("revision")!r}, radius '
                          f'{found.get("radius")!r}); this code applies {expected["rule"]}.', hint)
    floor, panos = doc.get('min_confidence'), doc.get('panos')
    malformed = [k for k, ok in (('min_confidence', isinstance(floor, (int, float))),
                                 ('panos', isinstance(panos, dict)),
                                 ('no_pixels', isinstance(doc.get('no_pixels', {}), dict)))
                 if not ok]
    if not malformed and not all(isinstance(e, dict) and isinstance(e.get('dets'), list)
                                 and all(isinstance(r, list) and len(r) == len(DET_FIELDS)
                                         for r in e['dets']) for e in panos.values()):
        malformed = ['panos']
    if malformed:
        raise GateRefused(f'{path.name} is malformed ({", ".join(malformed)}).', hint)
    if grouped:
        paint = gate_path_for(results_path)
        try:
            paint_sha256 = file_digest(paint)[0]
        except OSError as e:
            raise GateRefused(f'{paint.name} beside {path.name} cannot be read ({e.strerror}).',
                              'Restore it: the two are sent together.') from None
        if doc.get('paint_gate_sha256') != paint_sha256:
            raise GateRefused(f'{path.name} was not built from the {paint.name} now beside it.', hint)
        if min_confidence != floor:
            raise GateRefused(f'{path.name} was built at confidence {floor}, but this send uses '
                              f'{min_confidence}.', f'Send with --min-confidence {floor}.')
    if min_confidence < floor:
        raise GateRefused(f'{path.name} judges Crosswalk detections at or above {floor}, but '
                          f'this send reaches down to {min_confidence}.',
                          f'Rebuild it with --min-confidence {min_confidence}.')
    return SendGate(doc, path, hashlib.sha256(raw).hexdigest())


def same_rule(recorded, current):
    """Do two `crosswalk_gate` record values (None = ungated: a campaign sent before the gate
    existed, or under --no-crosswalk-gate) apply the same rule? Whether they hold the same
    verdicts is a separate question (send_to_ps.check_send_gate_on_resume)."""
    def ident(v):
        if not v or v.get('overridden'):
            return None
        return {k: v.get(k) for k in (*rule_identity(), 'grouping')}
    return ident(recorded) == ident(current)


def default_min_confidence():
    """The Crosswalk operating point, the gate's default coverage."""
    return spec_for(LABEL_TYPE).operational_confidence
