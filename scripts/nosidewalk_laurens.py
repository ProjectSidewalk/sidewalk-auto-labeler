"""NoSidewalk step zero on Laurens, IA (issue #208): the #201 segmentation arm, unchanged,
scored against expert labels on Mapillary (headline) and GSV (paired comparison).

A STUDY, not production: nothing here is wired into main.py or send_to_ps.py. The
pre-registration, results and replication recipe are in docs/nosidewalk-laurens.md.

What this adds to scripts/nosidewalk_zeroshot.py (imported as `nz`; none of its files are
edited, and `score` refuses to run if that file or its Seattle threshold changed):

- Truth from a frozen, dated snapshot: expert NoSidewalk labels (Jon, Mikey) on streets an
  expert completed by the cutoff T. absent = a sided expert label on the face; unknown = no
  sided label but a sideless one on the street; present = neither. A full-face tier and
  several truth sensitivities are fixed in faces.csv before any score exists.
- Panos from the recorded runs (runs/laurens raw GPS, runs/laurens_gsv), selected with
  nz.select_panos unchanged, rendered with nz.render_views, segmented and banded with #201's
  klone script.
- City-scoped ids: every face uid is laurens:<edge>:<side>. nz.CITY is never changed.

Subcommands, in order:

    # local: validate and freeze the pulled files (no network)
    python scripts/nosidewalk_laurens.py snapshot --pull-dir <pull> --cutoff 2026-12-09T04:30:00Z
    # local: truth, tiers, sensitivities, eligibility, dev/test split
    python scripts/nosidewalk_laurens.py faces --mly-run-dir runs/laurens
    # local: pano selection from the run records (no network)
    python scripts/nosidewalk_laurens.py panos --mly-run-dir runs/laurens --gsv-run-dir runs/laurens_gsv
    # klone CPU jobs (scripts/nosidewalk_laurens_klone.sh): fetch by id, render views
    python scripts/nosidewalk_laurens.py views --source gsv --work <W>/work
    # klone GPU job: #201's klone script unchanged (STEP=segment), then copy results back
    # local: metrics, CIs, readings, gallery (first-snapshot expert-complete streets only)
    python scripts/nosidewalk_laurens.py score
    # anywhere: every figure from committed CSV/JSON only
    python scripts/nosidewalk_laurens.py figures

Stdlib + numpy; Pillow for views; streetlevel/requests on klone for views; matplotlib for
figures.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import nosidewalk_zeroshot as nz  # noqa: E402

DATA_DIR = REPO_ROOT / 'docs' / 'data' / 'nosidewalk_laurens'
FIG_DIR = REPO_ROOT / 'docs' / 'figures' / 'nosidewalk-laurens'
NZ_PATH = REPO_ROOT / 'scripts' / 'nosidewalk_zeroshot.py'
NZ_DATA = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_zeroshot'
NZ_METRICS = NZ_DATA / 'metrics.json'

# --- pre-registered constants (docs/nosidewalk-laurens.md, "Pre-registration") ------------
CITY = 'laurens'
SCHEMA = 'sidewalk_laurens_ia'
SERVER = 'https://sidewalk-laurens.cs.washington.edu'
EXPERTS = {'549187e0-82c9-4014-a48d-31f18083d575': 'jon',
           '18b26a38-24ab-402d-a64e-158fc0bb8a8a': 'mikey'}
SEED = 20261208
DEV_FRACTION = 0.30            # provisional (plan, Decisions)
N_BOOT = 2000
SIDES = nz.SIDES

# The arm, pinned: #201 at b90b8c1. sha256 over LF-normalised bytes, so a CRLF checkout agrees.
PIN_COMMIT = 'b90b8c1'
PIN_NZ_SHA256 = '493bc85cb2f8acd44a920dbcf3b4ab821ac48a6f8ed2cad45c2606e1d7607feb'
SEATTLE_TAU_GSV = 0.030465444287729196       # #201 metrics.json tau_dev
SEATTLE_TAU_MLY = 0.0019746121297602257      # #201 variants["mly/q75/all/walk_share"].tau_dev
MLY_VARIANT_KEY = 'mly/q75/all/walk_share'

# Truth rules
TAG_ENDS = 'ends abruptly'                   # on the face's own labels -> partial
TAG_OTHER_SIDE = 'other side has a sidewalk'  # on the opposite face's labels -> partial
DIR_MAX_CROSS_M = 4.0                        # direction rule: pano within 4 m of the centerline
DIR_MIN_SIN = 0.5                            # ... and looking clearly sideways
SIDE_ALIGN_MIN = 0.99                        # faces refuses below this geometric agreement

# Readings (no CONTINUE/STOP verdict; provisional framing)
R1_AUC = nz.CONTINUE_DISC_AUC                # 0.80: #201's bar on DISCORDANT AUC, here on overall AUC (C1)
R2_RECALL = 0.50
R2_SPECIFICITY = 0.90
DISC_CI_MIN_STREETS = 10                     # descriptive only: no discordant CI below this

TRUTHS = ('truth', 'truth_full', 'truth_dir', 'truth_unk_absent', 'truth_unk_present',
          'truth_mid', 'truth_2lab', 'truth_dropdis')
SOURCES = ('mly', 'gsv')


# --- io helpers ---------------------------------------------------------------------------

def lf_sha256(path):
    """sha256 of a text file's bytes with CRLF folded to LF (checkout-independent)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def gzip_bytes_deterministic(data, path):
    """gzip `data` to `path` with mtime 0 and no file name, so the bytes are reproducible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as gz:
            gz.write(data)


def parse_time(s):
    """A timestamp from the rawLabels CSV ('...Z') or psql ('... +00'), as aware UTC.

    A naive value is read as UTC (snapshot.json records pg_typeof for the check).

        >>> parse_time('2026-11-01 10:00:00.5+00').isoformat()
        '2026-11-01T10:00:00.500000+00:00'
    """
    if s is None:
        return None
    s = str(s).strip()
    if not s:
        return None
    s = s.replace(' ', 'T', 1)
    if s.endswith('Z'):
        s = s[:-1] + '+00:00'
    if re.search(r'[+-]\d\d$', s):
        s = s + ':00'                           # psql's '+00' -> '+00:00'
    d = datetime.fromisoformat(s)
    return d.replace(tzinfo=timezone.utc) if d.tzinfo is None else d.astimezone(timezone.utc)


def _bool(v):
    return str(v).strip().lower() in ('t', 'true', '1', 'yes')


# --- truth ----------------------------------------------------------------------------------

def expert_complete(tasks, cutoff):
    """Street ids with an audit task completed by an expert and ended by `cutoff`."""
    out = set()
    for t in tasks:
        if t['user_id'] not in EXPERTS or not _bool(t['completed']):
            continue
        end = parse_time(t.get('task_end'))
        if end is not None and end <= cutoff:
            out.add(int(t['street_edge_id']))
    return out


def street_audit_status(tasks, cutoff):
    """{edge: expert_complete | expert_started | nonexpert_complete | nonexpert_started}."""
    by = defaultdict(set)
    for t in tasks:
        start = parse_time(t.get('task_start'))
        if start is not None and start > cutoff:
            continue
        end = parse_time(t.get('task_end'))
        done = _bool(t['completed']) and end is not None and end <= cutoff
        who = 'expert' if t['user_id'] in EXPERTS else 'nonexpert'
        by[int(t['street_edge_id'])].add((who, done))
    out = {}
    for e, s in by.items():
        if ('expert', True) in s:
            out[e] = 'expert_complete'
        elif ('expert', False) in s:
            out[e] = 'expert_started'
        elif ('nonexpert', True) in s:
            out[e] = 'nonexpert_complete'
        else:
            out[e] = 'nonexpert_started'
    return out


def expert_ns_labels(rows, cutoff):
    """Expert NoSidewalk labels created by `cutoff`, from rawLabels CSV rows, normalised.

    `side` is street_side as Project Sidewalk stores it, or None (a sideless label)."""
    out = []
    for r in rows:
        if r['label_type'] != 'NoSidewalk' or r['user_id'] not in EXPERTS:
            continue
        t = parse_time(r['time_created'])
        if t is None or t > cutoff:
            continue
        side = (r.get('street_side') or '').strip() or None
        if side is not None and side not in SIDES:
            raise ValueError(f"label laurens:{r['label_id']}: street_side {side!r}")

        def fl(k):
            v = r.get(k)
            return float(v) if v not in (None, '') else None
        out.append({'label_id': int(r['label_id']), 'street_edge_id': int(r['street_edge_id']),
                    'side': side, 'tags': frozenset(json.loads(r.get('tags') or '[]')),
                    'user': EXPERTS[r['user_id']], 'correct': r.get('correct') or '',
                    'lat': fl('latitude'), 'lng': fl('longitude'), 'pano_id': r.get('pano_id'),
                    'camera_heading': fl('camera_heading'), 'pano_x': fl('pano_x'),
                    'pano_width': fl('pano_width'), 'time_created': t})
    out.sort(key=lambda x: x['label_id'])
    return out


def other_side(side):
    return 'right' if side == 'left' else 'left'


def is_mid_block(label, geom, end_buffer=nz.END_BUFFER_M):
    """True when the label's foot is more than end_buffer from either end of its edge."""
    if label['lat'] is None or geom is None:
        return None
    s, _, _ = geom.project(label['lat'], label['lng'])
    return end_buffer < s < geom.length - end_buffer


def build_truth(study_edges, labels, geoms=None):
    """({(edge, side): face dict}, number of labels on streets outside the study).

    Face dict: truth (absent | present | unknown), tier (full | partial | '' unless
    absent), and per-face counts. Sideless labels never make a face absent; they make each
    label-free face of their street unknown."""
    study = set(study_edges)
    sided = defaultdict(list)
    sideless = defaultdict(list)
    n_ignored = 0
    for lab in labels:
        e = lab['street_edge_id']
        if e not in study:
            n_ignored += 1
            continue
        (sided[(e, lab['side'])] if lab['side'] else sideless[e]).append(lab)
    faces = {}
    for e in sorted(study):
        for side in SIDES:
            own = sided[(e, side)]
            opp = sided[(e, other_side(side))]
            if own:
                truth = 'absent'
            elif sideless[e]:
                truth = 'unknown'
            else:
                truth = 'present'
            tier = ''
            if truth == 'absent':
                partial = (any(TAG_ENDS in x['tags'] for x in own)
                           or any(TAG_OTHER_SIDE in x['tags'] for x in opp))
                tier = 'partial' if partial else 'full'
            g = (geoms or {}).get(e)
            mids = [is_mid_block(x, g) for x in own]
            faces[(e, side)] = {
                'truth': truth, 'tier': tier, 'n_labels': len(own),
                'n_mid_block': (sum(bool(m) for m in mids) if g is not None else None),
                'n_jon': sum(x['user'] == 'jon' for x in own),
                'n_mikey': sum(x['user'] == 'mikey' for x in own),
                'n_tag_ends_abruptly': sum(TAG_ENDS in x['tags'] for x in own),
                'n_tag_other_side_opposite': sum(TAG_OTHER_SIDE in x['tags'] for x in opp),
                'n_tag_street_has_no_sidewalks': sum('street has no sidewalks' in x['tags']
                                                     for x in own),
                'n_validated_incorrect': sum(x['correct'] == 'false' for x in own),
                'n_sideless_street': len(sideless[e]),
                'label_ids': [x['label_id'] for x in own]}
    return faces, n_ignored


def street_pattern(t_left, t_right):
    """Order-free street pattern: AA, PP, AP (discordant), AU, PU, UU."""
    code = {'absent': 'A', 'present': 'P', 'unknown': 'U'}
    a, b = sorted((code[t_left], code[t_right]))
    return a + b


# --- side geometry and the direction rule ------------------------------------------------

def geometric_side(geom, lat, lng):
    """'left' when the point is left of the edge's digitized direction (#201's convention)."""
    _, cross, _ = geom.project(lat, lng)
    return 'left' if cross > 0 else 'right'


def check_side_alignment(labels, geoms, min_frac=SIDE_ALIGN_MIN):
    """Refuse (SystemExit) if fewer than min_frac of sided labels sit on their stored side."""
    n = agree = 0
    bad = []
    for lab in labels:
        g = geoms.get(lab['street_edge_id'])
        if not lab['side'] or g is None or lab['lat'] is None:
            continue
        n += 1
        if geometric_side(g, lab['lat'], lab['lng']) == lab['side']:
            agree += 1
        else:
            bad.append(f"{CITY}:{lab['label_id']}")
    if n and agree / n < min_frac:
        raise SystemExit(f'side alignment {agree}/{n} below {min_frac}: e.g. {bad[:5]}')
    return {'n': n, 'agree': agree, 'disagree_label_uids': bad}


def label_bearing(label):
    """Compass bearing the label was placed at: camera_heading + (pano_x / width - 0.5) 360."""
    return (label['camera_heading']
            + (label['pano_x'] / label['pano_width'] - 0.5) * 360.0) % 360.0


def direction_side(label, pano, geom, max_cross=DIR_MAX_CROSS_M, min_sin=DIR_MIN_SIN):
    """The face a label looks toward, or None when the pano is off the street or the
    viewing direction is not clearly sideways. `pano` has lat, lng (raw GPS)."""
    if None in (label.get('camera_heading'), label.get('pano_x'), label.get('pano_width')):
        return None
    _, cross, tangent = geom.project(pano['lat'], pano['lng'])
    if abs(cross) > max_cross:
        return None
    lateral = -math.sin(math.radians(label_bearing(label) - tangent))   # + = toward left
    if abs(lateral) < min_sin:
        return None
    return 'left' if lateral > 0 else 'right'


def apply_direction_rule(labels, panos, geoms):
    """Copies of `labels` with sideless ones assigned a side where the rule decides."""
    out = []
    for lab in labels:
        lab = dict(lab)
        if lab['side'] is None:
            p = panos.get(lab['pano_id'])
            g = geoms.get(lab['street_edge_id'])
            if p is not None and g is not None:
                s = direction_side(lab, p, g)
                if s is not None:
                    lab['side'] = s
                    lab['side_from'] = 'direction'
        out.append(lab)
    return out


def drop_direction_disagreeing(labels, panos, geoms):
    """(kept labels, dropped uids): sided labels whose viewing direction, under the same
    rule, points at the other face are dropped."""
    kept, dropped = [], []
    for lab in labels:
        if lab['side'] is not None:
            p = panos.get(lab['pano_id'])
            g = geoms.get(lab['street_edge_id'])
            if p is not None and g is not None:
                s = direction_side(lab, p, g)
                if s is not None and s != lab['side']:
                    dropped.append(f"{CITY}:{lab['label_id']}")
                    continue
        kept.append(lab)
    return kept, dropped


# --- city-scoped ids ------------------------------------------------------------------------

def face_uid(edge_id, side):
    return f'{CITY}:{int(edge_id)}:{side}'


def check_uids(rows):
    bad = [r['face_uid'] for r in rows if not str(r['face_uid']).startswith(f'{CITY}:')]
    if bad:
        raise ValueError(f'{len(bad)} rows are not {CITY}: uids, e.g. {bad[0]}')


def laurens_view_rows(edge_id, geom, pano):
    """nz.view_rows_for_pano with the face uid rewritten to laurens: (nz.CITY untouched)."""
    rows = nz.view_rows_for_pano(edge_id, geom, pano)
    for r in rows:
        r['face_uid'] = face_uid(r['street_edge_id'], r['street_side'])
    check_uids(rows)
    return rows


# --- split, confirmation, pin, bootstrap ---------------------------------------------------

def split_streets(patterns, seed=SEED, frac=DEV_FRACTION):
    """{edge: dev | test}: a seeded, per-pattern sample of streets as dev."""
    rng = random.Random(seed)
    dev = set()
    by = defaultdict(list)
    for e, p in patterns.items():
        by[p].append(e)
    for p in sorted(by):
        streets = sorted(by[p])
        dev |= set(rng.sample(streets, round(frac * len(streets))))
    return {e: ('dev' if e in dev else 'test') for e in sorted(patterns)}


def face_rows_with_split(faces, split):
    rows = []
    for (e, side), f in sorted(faces.items()):
        rows.append(dict(f, face_uid=face_uid(e, side), street_edge_id=e, street_side=side,
                         split=split.get(e, '')))
    return rows


def confirmation_rows(first_rows, new_rows):
    """Faces of streets in the study in the new snapshot and not in the first."""
    first = {int(r['street_edge_id']) for r in first_rows if _bool(r['in_study'])}
    return [r for r in new_rows if _bool(r['in_study'])
            and int(r['street_edge_id']) not in first]


def confirm_taus(metrics):
    """The thresholds fixed by the first scoring; refuse if any is missing."""
    t = metrics.get('frozen_taus') or {}
    need = ('seattle_gsv', 'seattle_mly', 'refit_gsv', 'refit_mly')
    missing = [k for k in need if t.get(k) is None]
    if missing:
        raise SystemExit(f'confirm: frozen taus missing from metrics.json: {missing}')
    return {k: t[k] for k in need}


def check_pin(nz_path=NZ_PATH, metrics_path=NZ_METRICS):
    """Refuse unless #201's script and Seattle thresholds are the pinned ones."""
    got = lf_sha256(nz_path)
    if got != PIN_NZ_SHA256:
        raise SystemExit(f'pin: {nz_path} sha256 {got} != pinned {PIN_NZ_SHA256} (#201 at '
                         f'{PIN_COMMIT}); a changed arm is a dated amendment, not a re-run')
    m = json.loads(Path(metrics_path).read_text(encoding='utf-8'))
    taus = (m.get('tau_dev'), ((m.get('variants') or {}).get(MLY_VARIANT_KEY) or {}).get('tau_dev'))
    if taus != (SEATTLE_TAU_GSV, SEATTLE_TAU_MLY):
        raise SystemExit(f'pin: Seattle taus {taus} != pinned '
                         f'{(SEATTLE_TAU_GSV, SEATTLE_TAU_MLY)}')
    return True


def paired_bootstrap(rows, fn, n_boot=N_BOOT, seed=SEED):
    """nz.bootstrap with this study's seed: one street resample feeds both sources."""
    return nz.bootstrap(rows, fn, n_boot, seed)


# --- snapshot -----------------------------------------------------------------------------

def parse_db_sections(text):
    """{name: [csv rows as dicts]} from the batched psql output ('### name' headers)."""
    out, name, buf = {}, None, []

    def flush():
        if name is not None:
            lines = [ln for ln in buf if ln.strip()]
            out[name] = list(csv.DictReader(io.StringIO('\n'.join(lines))))
    for line in text.splitlines():
        if line.startswith('### '):
            flush()
            name, buf = line[4:].strip(), []
        else:
            buf.append(line)
    flush()
    return out


def cmd_snapshot(args):
    pull = Path(args.pull_dir)
    cutoff = parse_time(args.cutoff)
    out = Path(args.out) if args.out else DATA_DIR / f'snapshot_{cutoff.date().isoformat()}'
    meta = json.loads((pull / 'pull.json').read_text(encoding='utf-8'))
    if parse_time(meta['cutoff']) != cutoff:
        raise SystemExit(f"snapshot: --cutoff {args.cutoff} != pull.json {meta['cutoff']}")
    for k in ('db_started', 'raw_labels_started', 'streets_started'):
        if parse_time(meta[k]) < cutoff:
            raise SystemExit(f'snapshot: {k} {meta[k]} is before the cutoff')
    raw_bytes = (pull / 'raw_labels.csv').read_bytes()
    rows = list(csv.DictReader(io.StringIO(raw_bytes.decode('utf-8'))))
    need = {'label_id', 'user_id', 'label_type', 'street_edge_id', 'street_side', 'tags',
            'time_created', 'latitude', 'longitude', 'pano_id', 'camera_heading', 'pano_x',
            'pano_width', 'correct'}
    if not rows or need - set(rows[0]):
        raise SystemExit(f'snapshot: rawLabels CSV lacks {sorted(need - set(rows[0] if rows else ()))}')
    streets_bytes = (pull / 'streets.geojson').read_bytes()
    streets = nz.load_streets(pull / 'streets.geojson')
    db = parse_db_sections((pull / 'db.txt').read_text(encoding='utf-8'))
    for k in ('meta', 'pg_typeof', 'audit_task', 'expert_ns_labels', 'pano_data'):
        if k not in db or not db[k]:
            raise SystemExit(f'snapshot: db.txt section {k!r} missing or empty')
    if db['meta'][0].get('transaction_read_only') != 'on':
        raise SystemExit('snapshot: the database session was not read-only')
    tasks = db['audit_task']
    # cross-check: DB expert NoSidewalk labels (not deleted, not tutorial, by T) == CSV's
    db_ids = {int(r['label_id']) for r in db['expert_ns_labels']
              if not _bool(r.get('deleted')) and not _bool(r.get('tutorial'))
              and parse_time(r['time_created']) <= cutoff}
    csv_ids = {x['label_id'] for x in expert_ns_labels(rows, cutoff)}
    only_db, only_csv = sorted(db_ids - csv_ids), sorted(csv_ids - db_ids)
    if (only_db or only_csv) and not args.allow_label_mismatch:
        raise SystemExit(f'snapshot: expert NoSidewalk labels differ: only in DB '
                         f'{[f"{CITY}:{i}" for i in only_db[:10]]}, only in CSV '
                         f'{[f"{CITY}:{i}" for i in only_csv[:10]]}')
    after = sum(parse_time(r['time_created']) > cutoff for r in rows)
    if (out / 'snapshot.json').exists():
        raise SystemExit(f'snapshot: {out} already holds a snapshot; a snapshot is written once. '
                         'Pass a fresh --out (a later pull on the same UTC date would otherwise '
                         'replace the study snapshot)')
    out.mkdir(parents=True, exist_ok=True)
    gzip_bytes_deterministic(raw_bytes, out / 'raw_labels.csv.gz')
    (out / 'streets.geojson').write_bytes(streets_bytes)
    nz.write_csv(out / 'audit_tasks.csv', tasks,
                 ['audit_task_id', 'street_edge_id', 'user_id', 'completed', 'task_start',
                  'task_end'])
    pano_rows = sorted(db['pano_data'], key=lambda r: r['pano_id'])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(pano_rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(pano_rows)
    gzip_bytes_deterministic(buf.getvalue().encode('utf-8'), out / 'ps_panos.csv.gz')
    by_user = Counter(EXPERTS.get(r['user_id'], 'other') for r in rows
                      if r['label_type'] == 'NoSidewalk')
    by_user_t = Counter(EXPERTS.get(r['user_id'], 'other') for r in rows
                        if r['label_type'] == 'NoSidewalk'
                        and parse_time(r['time_created']) <= cutoff)
    nz.write_json(out / 'label_counts.json', {
        'csv_rows': len(rows), 'csv_rows_after_cutoff': after,
        'csv_nosidewalk_by_user': dict(sorted(by_user.items())),
        'csv_nosidewalk_by_user_at_cutoff': dict(sorted(by_user_t.items())),
        'db_expert_nosidewalk_rows': len(db['expert_ns_labels']),
        'db_expert_nosidewalk_live_at_cutoff': len(db_ids),
        'csv_expert_nosidewalk_at_cutoff': len(csv_ids),
        'only_in_db': [f'{CITY}:{i}' for i in only_db],
        'only_in_csv': [f'{CITY}:{i}' for i in only_csv]})
    files = sorted(p.name for p in out.iterdir() if p.is_file() and p.name != 'snapshot.json')
    nz.write_json(out / 'snapshot.json', {
        'city': CITY, 'schema': SCHEMA, 'cutoff': cutoff.isoformat(),
        'pulls': meta, 'db_meta': db['meta'][0], 'pg_typeof': db['pg_typeof'],
        'queries': (pull / 'db_query.sh').read_text(encoding='utf-8')
        if (pull / 'db_query.sh').exists() else None,
        'row_counts': {'raw_labels': len(rows), 'streets': len(streets),
                       'audit_tasks': len(tasks), 'ps_panos': len(pano_rows)},
        'raw_sha256': {'raw_labels.csv': hashlib.sha256(raw_bytes).hexdigest(),
                       'streets.geojson': hashlib.sha256(streets_bytes).hexdigest()},
        'files_sha256': {f: nz.sha256_file(out / f) for f in files}})
    print(f'snapshot: {len(rows)} labels ({after} after T), {len(streets)} streets, '
          f'{len(tasks)} tasks, {len(pano_rows)} PS panos -> {out}')


def load_snapshot(snap):
    snap = Path(snap)
    meta = json.loads((snap / 'snapshot.json').read_text(encoding='utf-8'))
    cutoff = parse_time(meta['cutoff'])
    with gzip.open(snap / 'raw_labels.csv.gz', 'rt', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    streets = nz.load_streets(snap / 'streets.geojson')
    tasks = nz.read_csv(snap / 'audit_tasks.csv')
    return meta, cutoff, rows, streets, tasks


def _snapshot_dirs(data):
    return sorted(p for p in Path(data).glob('snapshot_*') if p.is_dir())


def study_snapshot(data=DATA_DIR):
    """The study's snapshot: the FIRST snapshot_* directory under `data` (later ones only
    confirm)."""
    snaps = _snapshot_dirs(data)
    if not snaps:
        raise SystemExit(f'no snapshot_* directory under {data}; pass --snapshot')
    return snaps[0]


def snapshot_for(args):
    """--snapshot if given, else the first snapshot under --out. A fresh confirmation --out
    holds none, so it must name its snapshot instead of silently getting the study's."""
    snap = Path(args.snapshot) if args.snapshot else study_snapshot(args.out)
    guard_frozen_out(snap, args.out)
    return snap


def guard_frozen_out(snap, out):
    """Refuse to write a later snapshot's faces or panos over the frozen study files: `out`
    holds a study snapshot and `snap` is not it. Write a later snapshot to its own --out."""
    snaps = _snapshot_dirs(out)
    if snaps and Path(snap).resolve() != snaps[0].resolve():
        raise SystemExit(f'{out} holds the frozen study files of {snaps[0].name}; write '
                         f'{Path(snap).name} to its own --out (it is a confirmation set)')


# --- run records ---------------------------------------------------------------------------

def load_run_panos(path, source):
    """{pano_id: pano dict} from a run's results JSONL (the pano blocks only)."""
    out = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = json.loads(line)['pano']
            sm = p.get('source_metadata') or {}
            out[p['panorama_id']] = {
                'pano_id': p['panorama_id'], 'source': source, 'lat': p['lat'], 'lng': p['lng'],
                'date': p.get('capture_date'), 'heading_deg': float(p['camera_heading']),
                'sequence_id': p.get('sequence_id'), 'captured_at': sm.get('captured_at'),
                'raw_source': p.get('source')}
    return out


def eligibility(street, geom):
    """(eligible, reason): #201's way types, open, at least nz.MIN_EDGE_LEN_M long."""
    if street['way_type'] not in nz.ELIGIBLE_WAY_TYPES:
        return False, f"way_type {street['way_type']}"
    if street['status'] != 'open':
        return False, f"status {street['status']}"
    if geom.length < nz.MIN_EDGE_LEN_M:
        return False, f'length {geom.length:.1f} m'
    return True, ''


# --- faces ---------------------------------------------------------------------------------

def truth_variants(f, f_dir, f_dd):
    """The pre-registered truth columns of one face (see the doc's Pre-registration)."""
    t = f['truth']
    absent = t == 'absent'
    return {
        'truth': t,
        'truth_full': ('absent' if absent and f['tier'] == 'full' else
                       'excluded' if absent else t),
        'truth_dir': f_dir['truth'],
        'truth_unk_absent': 'absent' if t == 'unknown' else t,
        'truth_unk_present': 'present' if t == 'unknown' else t,
        'truth_mid': ('excluded' if absent and not f['n_mid_block'] else t),
        'truth_2lab': ('excluded' if absent and f['n_labels'] < 2 else t),
        'truth_dropdis': f_dd['truth'],
    }


def cmd_faces(args):
    snap = snapshot_for(args)
    meta, cutoff, rows, streets, tasks = load_snapshot(snap)
    geoms = {e: nz.EdgeGeom(s['coords']) for e, s in streets.items()}
    labels = expert_ns_labels(rows, cutoff)
    align = check_side_alignment(labels, geoms)
    complete = expert_complete(tasks, cutoff)
    status = street_audit_status(tasks, cutoff)
    elig = {e: eligibility(streets[e], geoms[e]) for e in streets}
    study = sorted(e for e in complete if e in streets and elig[e][0])
    mly = load_run_panos(Path(args.mly_run_dir) / 'results.raw.jsonl', 'mly')
    faces, n_ignored = build_truth(study, labels, geoms)
    labels_dir = apply_direction_rule(labels, mly, geoms)
    faces_dir, _ = build_truth(study, labels_dir, geoms)
    labels_dd, dropped = drop_direction_disagreeing(labels, mly, geoms)
    faces_dd, _ = build_truth(study, labels_dd, geoms)
    patterns = {e: street_pattern(faces[(e, 'left')]['truth'], faces[(e, 'right')]['truth'])
                for e in study}
    split = split_streets(patterns)
    out_rows = []
    for e in sorted(streets):
        g = geoms[e]
        for side in SIDES:
            row = {'face_uid': face_uid(e, side), 'city': CITY, 'street_edge_id': e,
                   'street_side': side, 'way_type': streets[e]['way_type'],
                   'status': streets[e]['status'], 'len_m': round(g.length, 2),
                   'eligible': elig[e][0], 'audit_status': status.get(e, 'unaudited'),
                   'in_study': e in study, 'pattern': patterns.get(e, ''),
                   'split': split.get(e, '')}
            if e in study:
                f = faces[(e, side)]
                row.update(truth_variants(f, faces_dir[(e, side)], faces_dd[(e, side)]))
                row.update({k: f[k] for k in (
                    'tier', 'n_labels', 'n_mid_block', 'n_jon', 'n_mikey',
                    'n_tag_ends_abruptly', 'n_tag_other_side_opposite',
                    'n_tag_street_has_no_sidewalks', 'n_validated_incorrect',
                    'n_sideless_street')})
                row['label_ids'] = ' '.join(map(str, f['label_ids']))
            out_rows.append(row)
    check_uids(out_rows)
    fields = (['face_uid', 'city', 'street_edge_id', 'street_side', 'way_type', 'status',
               'len_m', 'eligible', 'audit_status', 'in_study', 'pattern', 'split']
              + list(TRUTHS) + ['tier', 'n_labels', 'n_mid_block', 'n_jon', 'n_mikey',
                                'n_tag_ends_abruptly', 'n_tag_other_side_opposite',
                                'n_tag_street_has_no_sidewalks', 'n_validated_incorrect',
                                'n_sideless_street', 'label_ids'])
    out = Path(args.out)
    nz.write_csv(out / 'faces.csv', out_rows, fields)
    st_rows = [{'street_edge_id': e, 'city': CITY, 'way_type': streets[e]['way_type'],
                'status': streets[e]['status'], 'len_m': round(geoms[e].length, 2),
                'eligible': elig[e][0], 'exclusion_reason': elig[e][1],
                'audit_status': status.get(e, 'unaudited'), 'in_study': e in study,
                'n_expert_ns': sum(x['street_edge_id'] == e for x in labels),
                'n_expert_ns_sideless': sum(x['street_edge_id'] == e and not x['side']
                                            for x in labels)}
               for e in sorted(streets)]
    nz.write_csv(out / 'streets_status.csv', st_rows)
    study_faces = [r for r in out_rows if r['in_study']]
    n_dir = sum(1 for x in labels_dir if x.get('side_from') == 'direction')
    summary = {
        'snapshot': snap.name, 'cutoff': cutoff.isoformat(),
        'streets': len(streets), 'expert_complete': len(complete),
        'expert_complete_ineligible': {f'{CITY}:{e}': elig[e][1]
                                       for e in sorted(complete) if e in streets and not elig[e][0]},
        'study_streets': len(study),
        'study_km': round(sum(geoms[e].length for e in study) / 1000, 2),
        'audit_status_counts': dict(Counter(status.get(e, 'unaudited') for e in streets)),
        'eligible_streets': sum(v[0] for v in elig.values()),
        'expert_ns_labels_at_cutoff': len(labels),
        'expert_ns_sideless': sum(not x['side'] for x in labels),
        'expert_ns_on_streets_outside_study': n_ignored,
        'side_alignment': {'n': align['n'], 'agree': align['agree'],
                           'disagree_label_uids': align['disagree_label_uids']},
        'direction_rule_assigned_labels': n_dir,
        'direction_disagreeing_dropped': dropped,
        'patterns': dict(sorted(Counter(patterns.values()).items())),
        'split_streets': dict(sorted(Counter(split.values()).items())),
        'truth_counts': {k: dict(sorted(Counter(r[k] for r in study_faces).items()))
                         for k in TRUTHS},
        'tier_counts': dict(sorted(Counter(r['tier'] for r in study_faces).items())),
        'seed': SEED, 'dev_fraction': DEV_FRACTION,
        'mly_run_records_sha256': nz.sha256_file(Path(args.mly_run_dir) / 'results.raw.jsonl'),
    }
    nz.write_json(out / 'faces_summary.json', summary)
    print(json.dumps({k: summary[k] for k in ('study_streets', 'truth_counts', 'patterns',
                                              'split_streets')}, indent=1))


# --- panos -----------------------------------------------------------------------------------

def select_for_streets(panos, streets, geoms, edges):
    """{edge: [selected candidate dicts]} with nz.select_panos over run-record panos."""
    pts = {pid: (p['lat'], p['lng']) for pid, p in panos.items()}
    gidx = nz.grid_index(pts)
    out = {}
    for e in edges:
        cands = []
        for pid in sorted(set(nz.ids_near_edge(gidx, streets[e]['coords']))):
            p = panos[pid]
            s, cross, _ = geoms[e].project(p['lat'], p['lng'])
            cands.append(dict(p, s_m=s, cross_m=cross))
        sel = nz.select_panos(cands, geoms[e].length)
        out[e] = [dict(c, n_candidates=len(cands)) for c in sel]
    return out


def heading_diagnostic(panos, min_step_m=2.0):
    """|camera_heading - GPS track bearing| over each Mapillary sequence (truth-blind)."""
    by = defaultdict(list)
    for p in panos.values():
        if p.get('sequence_id') and p.get('captured_at') is not None:
            by[p['sequence_id']].append(p)
    diffs = []
    from geo import LocalFrame
    for seq in by.values():
        seq.sort(key=lambda p: p['captured_at'])
        for a, b, c in zip(seq, seq[1:], seq[2:]):
            fr = LocalFrame(b['lat'], b['lng'])
            x0, y0 = fr.to_enu(a['lat'], a['lng'])
            x1, y1 = fr.to_enu(c['lat'], c['lng'])
            if math.hypot(x1 - x0, y1 - y0) < 2 * min_step_m:
                continue
            track = nz.bearing_deg(x1 - x0, y1 - y0)
            diffs.append(abs((b['heading_deg'] - track + 180) % 360 - 180))
    d = np.array(diffs)
    if not len(d):
        return {}
    return {'n': int(len(d)), 'median_deg': round(float(np.median(d)), 2),
            'p90_deg': round(float(np.percentile(d, 90)), 2), 'n_over_30': int((d > 30).sum())}


def cmd_panos(args):
    snap = snapshot_for(args)
    meta, cutoff, rows, streets, tasks = load_snapshot(snap)
    geoms = {e: nz.EdgeGeom(s['coords']) for e, s in streets.items()}
    faces = nz.read_csv(Path(args.out) / 'faces.csv')
    study = {int(r['street_edge_id']) for r in faces if _bool(r['in_study'])}
    elig = sorted(e for e in streets if eligibility(streets[e], geoms[e])[0])
    rec = {'mly': Path(args.mly_run_dir) / 'results.raw.jsonl',
           'gsv': Path(args.gsv_run_dir) / 'results.jsonl'}
    summary = {'snapshot': snap.name, 'eligible_streets': len(elig), 'study_streets': len(study),
               'run_records': {s: {'path': f'runs/{p.parent.name}/{p.name}',
                                   'sha256': nz.sha256_file(p)} for s, p in rec.items()}}
    out = Path(args.out)
    all_panos, sels = {}, {}
    for src in SOURCES:
        panos = load_run_panos(rec[src], src)
        all_panos[src] = panos
        sel = select_for_streets(panos, streets, geoms, elig)
        sels[src] = sel
        prow, vrows = [], []
        for e in elig:
            for c in sel[e]:
                prow.append({'street_edge_id': e, 'city': CITY, 'source': src,
                             'pano_id': c['pano_id'], 'lat': c['lat'], 'lng': c['lng'],
                             'date': c['date'], 'heading_deg': round(c['heading_deg'], 4),
                             's_m': round(c['s_m'], 2), 'cross_m': round(c['cross_m'], 2),
                             'n_candidates': c['n_candidates'], 'in_study': e in study})
                vrows += laurens_view_rows(e, geoms[e], c)
        check_uids(vrows)
        nz.write_csv(out / f'panos_{src}.csv', prow)
        nz.write_csv(out / f'views_{src}.csv', vrows)
        n_by = Counter(len(sel[e]) for e in elig)
        summary[src] = {
            'run_panos': len(panos), 'selected_panos': len(prow),
            'unique_panos': len({r['pano_id'] for r in prow}), 'views': len(vrows),
            'streets_ge2_panos': sum(len(sel[e]) >= 2 for e in elig),
            'study_streets_ge2_panos': sum(len(sel[e]) >= 2 for e in study),
            'study_streets_no_pano': sum(len(sel[e]) == 0 for e in study),
            'streets_by_n_panos': {str(k): v for k, v in sorted(n_by.items())},
            'dates': dict(sorted(Counter(r['date'] for r in prow).items()))}
    summary['study_streets_ge2_both'] = sum(
        1 for e in study if len(sels['mly'][e]) >= 2 and len(sels['gsv'][e]) >= 2)
    summary['mly_heading_vs_track'] = heading_diagnostic(all_panos['mly'])
    # diagnostic: panos Project Sidewalk holds that the run records lack (adds no candidates)
    with gzip.open(snap / 'ps_panos.csv.gz', 'rt', encoding='utf-8') as f:
        ps = list(csv.DictReader(f))
    known = set(all_panos['mly']) | set(all_panos['gsv'])
    missing = [r for r in ps if r['pano_id'] not in known]
    near = 0
    for r in missing:
        try:
            lat, lng = float(r['lat']), float(r['lng'])
        except (TypeError, ValueError):
            continue
        for e in study:
            s, cross, _ = geoms[e].project(lat, lng)
            if nz.END_BUFFER_M < s < geoms[e].length - nz.END_BUFFER_M and \
                    abs(cross) <= nz.MAX_CROSS_TRACK_M:
                near += 1
                break
    labels = expert_ns_labels(rows, cutoff)
    summary['ps_pano_diagnostic'] = {
        'ps_panos': len(ps), 'ps_by_source': dict(Counter(r.get('source') for r in ps)),
        'not_in_run_records': len(missing),
        'not_in_run_records_by_source': dict(Counter(r.get('source') for r in missing)),
        'not_in_run_records_midblock_on_study_streets': near,
        'expert_ns_labels_on_panos_not_in_run_records':
            sum(x['pano_id'] not in known for x in labels),
        'their_pano_ids': len({x['pano_id'] for x in labels if x['pano_id'] not in known})}
    nz.write_json(out / 'panos_summary.json', summary)
    print(json.dumps({s: summary[s] for s in SOURCES}, indent=1))


# --- views (klone) ---------------------------------------------------------------------------

def image_sha256(img):
    """sha256 of the normalised 4096x2048 RGB pixels (not of an encoding)."""
    a = np.ascontiguousarray(np.asarray(img.convert('RGB')))
    h = hashlib.sha256(f'{a.shape}'.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def cmd_views(args):
    from PIL import Image
    src = args.source
    data = Path(args.data)
    work = Path(args.work)
    vdir = work / 'views' / src
    vdir.mkdir(parents=True, exist_ok=True)
    views = nz.read_csv(data / f'views_{src}.csv')
    check_uids(views)
    by_pano = defaultdict(list)
    for v in views:
        by_pano[v['pano_id']].append(v)
    log = work / f'fetched_{src}.jsonl'
    done = {}
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['status'] == 'ok':
                done[r['pano_id']] = r
    todo = [pid for pid in sorted(by_pano)
            if pid not in done or not all((vdir / f"{v['view_id']}.jpg").exists()
                                          for v in by_pano[pid])]
    print(f'views {src}: {len(by_pano)} panos, {len(views)} views, {len(todo)} to fetch',
          flush=True)
    if src == 'gsv':
        import sources.gsv as gsv          # first: it stubs pyexiv2 where glibc is too old
        from panorama import fetch_panorama

        def fetch(pid):
            m, _ = gsv.fetch_metadata_with_retry(pid)
            if m is None:
                return None, 'metadata', {}
            img = fetch_panorama(m)
            return img, (None if img is not None else 'image'), \
                {'live_heading_deg': math.degrees(m.heading)}
    else:
        from dotenv import load_dotenv
        import sources.mapillary as mly
        load_dotenv(args.env_file)
        mly.prepare()

        def fetch(pid):
            m, gone = mly.fetch_image_metadata(pid)
            if m is None:
                return None, 'gone' if gone else 'metadata', {}
            url = m.get('thumb_original_url')
            img = mly._download_image(url)[0] if url else None   # 4096x2048 RGB or None
            return img, (None if img is not None else 'image'), \
                {'live_compass_deg': mly._compass_angle(m)}

    def job(pid):
        img, err, extra = fetch(pid)
        rec = {'pano_id': pid, 'source': src, 'status': err or 'ok', **extra}
        if img is None:
            return rec
        rec['image_sha256'] = image_sha256(img)
        rec['image_size'] = list(img.size)
        specs = [(v['view_id'], float(v['view_heading_deg'])) for v in by_pano[pid]]
        for name, arr in nz.render_views(np.asarray(img.convert('RGB')), specs).items():
            Image.fromarray(arr).save(vdir / f'{name}.jpg', quality=95)
        return rec
    with open(log, 'a', encoding='utf-8') as f, ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(job, pid) for pid in todo]
        for i, fu in enumerate(as_completed(futs)):
            rec = fu.result()
            f.write(json.dumps(rec, sort_keys=True) + '\n')
            f.flush()
            if rec['status'] == 'ok':
                done[rec['pano_id']] = rec
            if (i + 1) % 100 == 0:
                print(f'  {src} {i + 1}/{len(todo)}', flush=True)
    last = {}
    for line in log.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r['status'] == 'ok' or last.get(r['pano_id'], {}).get('status') != 'ok':
            last[r['pano_id']] = r
    rows = [last.get(pid, {'pano_id': pid, 'source': src, 'status': 'not_tried'})
            for pid in sorted(by_pano)]
    nz.write_csv(work / f'fetched_{src}.csv', rows,
                 ['pano_id', 'source', 'status', 'image_sha256', 'image_size',
                  'live_heading_deg', 'live_compass_deg'])
    n_ok = sum(r['status'] == 'ok' for r in rows)
    print(f'views {src}: {n_ok}/{len(rows)} panos ok; '
          f"{dict(Counter(r['status'] for r in rows))}")


# --- score -----------------------------------------------------------------------------------

def _f(v):
    return None if v in (None, '') else float(v)


def load_bands(path):
    bands = {}
    with nz.open_text(path) as f:
        for line in f:
            b = json.loads(line)
            bands[b['view_id']] = b
    return bands


def rendered_views(data, src):
    """views_<src>.csv rows whose pano was fetched (fetched_<src>.csv status ok)."""
    ok = {r['pano_id'] for r in nz.read_csv(data / f'fetched_{src}.csv') if r['status'] == 'ok'}
    return [v for v in nz.read_csv(data / f'views_{src}.csv') if v['pano_id'] in ok]


def metric_block(rows, truth_key, score_key, tau=None, prevalence=None):
    """Unweighted AUC and, at tau, recall of absent, specificity and precision, over rows
    with a score and truth absent/present."""
    rr = [r for r in rows if r.get(score_key) is not None
          and r[truth_key] in ('absent', 'present')]
    y = [r[truth_key] == 'absent' for r in rr]
    out = {'n': len(rr), 'n_absent': sum(y), 'n_present': len(y) - sum(y)}
    if not rr:
        return out
    s = [r[score_key] for r in rr]
    out['auc'] = nz.weighted_auc(s, y)
    out['baseline_precision'] = sum(y) / len(y)
    if tau is not None:
        pred = [x <= tau for x in s]
        prec, rec = nz.precision_recall(pred, y)
        neg = [not yy for yy in y]
        spec = (sum(1 for p, n in zip(pred, neg) if n and not p) / sum(neg)) if any(neg) else None
        out.update(recall=rec, specificity=spec, precision=prec)
        if prevalence is not None and rec is not None and spec is not None:
            den = rec * prevalence + (1 - spec) * (1 - prevalence)
            out['precision_at_seattle_prevalence'] = (rec * prevalence / den) if den > 0 else None
    return out


def seattle_prevalence():
    """Absent share of #201's eligible Seattle population: (A + D/2) / (A + D + P)."""
    pop = json.loads((NZ_DATA / 'population.json').read_text(encoding='utf-8'))
    p = pop['population_by_stratum']
    return (p['A'] + p['D'] / 2) / (p['A'] + p['D'] + p['P'])


def reading_r1(ci_auc):
    if ci_auc is None:
        return 'undetermined'
    if ci_auc[0] >= R1_AUC:
        return 'transfers'
    if ci_auc[1] < R1_AUC:
        return 'does not'
    return 'undetermined'


def reading_r2(at_seattle, refit_on_test):
    def ok(m):
        return (m.get('recall') is not None and m.get('specificity') is not None
                and m['recall'] >= R2_RECALL and m['specificity'] >= R2_SPECIFICITY)
    if ok(at_seattle):
        return 'transfers'
    if refit_on_test and ok(refit_on_test):
        return 'shifted'
    return 'fails'


def reading_r3(ci_diff):
    """ci_diff is AUC(GSV) - AUC(Mapillary)."""
    if ci_diff is None:
        return 'no detectable gap at this n'
    if ci_diff[0] > 0:
        return 'GSV better'
    if ci_diff[1] < 0:
        return 'Mapillary better'
    return 'no detectable gap at this n'


def score_faces(face_rows, data, prior):
    """Attach per-source scores (primary + #201's variants) and the controls to faces."""
    bmeta = json.loads((data / 'bands_meta.json').read_text(encoding='utf-8'))
    id2label = {int(k): v for k, v in bmeta['id2label'].items()}
    bands = load_bands(data / 'view_bands.jsonl.gz')
    variants = {}
    views_by = {}
    for src in SOURCES:
        vv = rendered_views(data, src)
        check_uids(vv)
        views_by[src] = vv
        for how in nz.POOLS:
            variants[(src, how, 'all', 'walk_share')] = nz.face_scores_from_views(
                vv, bands, id2label, how)
        for share in ('sidewalk_share', 'curb_share', 'walkcurb_share'):
            variants[(src, nz.POOL_PRIMARY, 'all', share)] = nz.face_scores_from_views(
                vv, bands, id2label, nz.POOL_PRIMARY, share=share)
        for band in ('near', 'far'):
            variants[(src, nz.POOL_PRIMARY, band, 'walk_share')] = nz.face_scores_from_views(
                vv, bands, id2label, nz.POOL_PRIMARY, band=band)
        variants[(src, nz.POOL_PRIMARY, 'all', 'walk_share_vegocc')] = nz.face_scores_from_views(
            vv, bands, id2label, nz.POOL_PRIMARY,
            occluders=nz.OCCLUDER_CLASSES + nz.VEGETATION_OCCLUDER)
    rows = []
    for r in face_rows:
        row = dict(r)
        row['street_edge_id'] = int(r['street_edge_id'])
        row['stratum'] = 'D' if r['pattern'] == 'AP' else 'O'
        row['prior_score'] = -prior.get(r['way_type'], float('nan'))
        for src in SOURCES:
            prim = variants[(src, nz.POOL_PRIMARY, 'all', 'walk_share')]
            f = prim.get(r['face_uid'], {})
            o = prim.get(nz.other_face(r['face_uid']), {})
            row[f'score_{src}'] = f.get('score')
            row[f'n_views_{src}'] = f.get('n_views', 0)
            row[f'n_observed_{src}'] = f.get('n_observed', 0)
            row[f'occluded_mean_{src}'] = f.get('occluded_mean')
            row[f'swap_{src}'] = o.get('score')
            row[f'street_mean_{src}'] = (None if f.get('score') is None or o.get('score') is None
                                         else (f['score'] + o['score']) / 2)
        for key, var in variants.items():
            row['v_' + '_'.join(key)] = (var.get(r['face_uid']) or {}).get('score')
        rows.append(row)
    return rows, variants, views_by, bmeta


def population_metrics(rows, taus, prev):
    """Every number one bootstrap rep needs, for one set of rows (both sources)."""
    out = {}
    for tk in TRUTHS:
        for src in SOURCES:
            m = metric_block(rows, tk, f'score_{src}', taus[src], prev)
            for k, v in m.items():
                out[f'{tk}|{src}|{k}'] = v
            if src == 'mly':
                m2 = metric_block(rows, tk, 'score_mly', taus['mly_seattle_mly'], prev)
                for k in ('recall', 'specificity', 'precision',
                          'precision_at_seattle_prevalence'):
                    out[f'{tk}|mly@mlytau|{k}'] = m2.get(k)
        both = [r for r in rows if r['score_gsv'] is not None and r['score_mly'] is not None]
        g = metric_block(both, tk, 'score_gsv', taus['gsv'])
        m = metric_block(both, tk, 'score_mly', taus['mly'])
        out[f'{tk}|paired|n'] = g['n']
        for k in ('auc', 'recall', 'specificity'):
            if g.get(k) is not None and m.get(k) is not None:
                out[f'{tk}|paired|{k}_gsv_minus_mly'] = g[k] - m[k]
            out[f'{tk}|paired|{k}_gsv'] = g.get(k)
            out[f'{tk}|paired|{k}_mly'] = m.get(k)
    known = [r for r in rows if r['truth'] in ('absent', 'present')]
    for src in SOURCES:
        out[f'coverage|{src}'] = (sum(r[f'score_{src}'] is not None for r in known) / len(known)
                                  if known else None)
        for ctl in ('swap', 'street_mean'):
            out[f'control|{ctl}_{src}|auc'] = metric_block(rows, 'truth', f'{ctl}_{src}').get('auc')
    out['coverage|both'] = (sum(r['score_gsv'] is not None and r['score_mly'] is not None
                                for r in known) / len(known) if known else None)
    out['control|waytype_prior|auc'] = metric_block(
        [r for r in rows if not math.isnan(r['prior_score'])], 'truth', 'prior_score').get('auc')
    return out


def readings(point, cis, refit_test, tag):
    """R1-R3 for one population tag ('all' or 'test'), on the primary truth and the tier."""
    out = {}
    for tk in ('truth', 'truth_full'):
        r = {}
        for src in SOURCES:
            r[f'R1_{src}'] = reading_r1(cis.get(f'{tk}|{src}|auc'))
            at = {k: point.get(f'{tk}|{src}|{k}') for k in ('recall', 'specificity')}
            rf = {k: (refit_test or {}).get(f'{tk}|{src}@refit|{k}') for k in
                  ('recall', 'specificity')}
            r[f'R2_{src}'] = reading_r2(at, rf)
        at2 = {k: point.get(f'{tk}|mly@mlytau|{k}') for k in ('recall', 'specificity')}
        r['R2_mly_at_seattle_mly_tau'] = reading_r2(at2, None)
        r['R3'] = reading_r3(cis.get(f'{tk}|paired|auc_gsv_minus_mly'))
        out[tk] = r
    return {tag: out}


def refit_taus(rows):
    """Per source: nz.threshold_for_recall on the dev streets, primary truth, unweighted."""
    out = {}
    for src in SOURCES:
        rr = [r for r in rows if r['split'] == 'dev' and r[f'score_{src}'] is not None
              and r['truth'] in ('absent', 'present')]
        out[src] = nz.threshold_for_recall([r[f'score_{src}'] for r in rr],
                                           [r['truth'] == 'absent' for r in rr]) if rr else None
    return out


def refit_on(rows, refit, prev):
    """Metrics at the refit taus, for every truth (used by R2 'shifted')."""
    out = {}
    for tk in TRUTHS:
        for src in SOURCES:
            if refit.get(src) is None:
                continue
            m = metric_block(rows, tk, f'score_{src}', refit[src], prev)
            for k in ('recall', 'specificity', 'precision', 'auc', 'n'):
                out[f'{tk}|{src}@refit|{k}'] = m.get(k)
    return out


def descriptive(rows, variants, taus, n_boot=N_BOOT):
    """Pre-declared descriptive numbers: discordant streets, partial faces, variants, slices.

    On a discordant street the swap score of each face is the other face's score, so
    swap_auc = 1 - auc by construction; the null for auc is 0.5. auc_ci95 (added 2026-12-08,
    review 1 of #209) is a street-cluster bootstrap over the discordant streets alone, and is
    null below DISC_CI_MIN_STREETS streets (a bootstrap over one to a few streets is degenerate;
    the study has 18, so its CI is unaffected)."""
    out = {}
    disc = [r for r in rows if r['pattern'] == 'AP']
    n_disc = len({r['street_edge_id'] for r in disc})
    disc_reps = paired_bootstrap(disc, lambda smp: {
        src: metric_block(smp, 'truth', f'score_{src}').get('auc') for src in SOURCES},
        n_boot) if n_disc >= DISC_CI_MIN_STREETS else []
    for src in SOURCES:
        out[f'discordant|{src}'] = {
            'n_streets': n_disc,
            'auc': metric_block(disc, 'truth', f'score_{src}').get('auc'),
            'auc_ci95': nz.ci(disc_reps, src),
            'swap_auc': metric_block(disc, 'truth', f'swap_{src}').get('auc'),
            'n_observed': metric_block(disc, 'truth', f'score_{src}')['n']}
        groups = {'absent_full': [r for r in rows if r['truth'] == 'absent' and r['tier'] == 'full'],
                  'absent_partial': [r for r in rows if r['truth'] == 'absent'
                                     and r['tier'] == 'partial'],
                  'present': [r for r in rows if r['truth'] == 'present'],
                  'unknown': [r for r in rows if r['truth'] == 'unknown']}
        dist = {}
        for g, rr in groups.items():
            s = [r[f'score_{src}'] for r in rr if r[f'score_{src}'] is not None]
            dist[g] = {'n': len(s), 'q25': _q(s, 25), 'median': _q(s, 50), 'q75': _q(s, 75),
                       'share_at_or_below_tau': (sum(x <= taus[src] for x in s) / len(s))
                       if s else None}
        out[f'score_distribution|{src}'] = dist
    out['variants_auc'] = {}
    for key in variants:
        name = 'v_' + '_'.join(key)
        m = metric_block(rows, 'truth', name)
        out['variants_auc']['/'.join(key)] = {'auc': m.get('auc'), 'n': m['n']}

    def slice_by(src, keyfn):
        groups = defaultdict(list)
        for r in rows:
            groups[keyfn(r)].append(r)
        res = {}
        for g, rr in sorted(groups.items(), key=lambda kv: str(kv[0])):
            m = metric_block(rr, 'truth', f'score_{src}', taus[src])
            m['n_faces'] = len(rr)
            res[str(g)] = m
        return res
    out['slices'] = {}
    for src in SOURCES:
        out['slices'][src] = {
            'way_type': slice_by(src, lambda r: r['way_type']),
            'occlusion': slice_by(src, lambda r: 'n/a' if r[f'occluded_mean_{src}'] is None else
                                  ('<0.2' if r[f'occluded_mean_{src}'] < 0.2 else
                                   ('0.2-0.4' if r[f'occluded_mean_{src}'] < 0.4 else '>=0.4'))),
            'n_observed': slice_by(src, lambda r: min(r[f'n_observed_{src}'], 5))}
    return out


def _q(v, q):
    return float(np.percentile(v, q)) if v else None


def gallery_rows(rows, views_by, taus, k=20):
    """A seeded list of errors at the Seattle tau, per source: ids and links, no images."""
    rng = random.Random(SEED)
    out = []
    vby = {src: defaultdict(list) for src in SOURCES}
    for src in SOURCES:
        for v in views_by[src]:
            vby[src][v['face_uid']].append(v)
    for src in SOURCES:
        obs = [r for r in rows if r[f'score_{src}'] is not None]
        kinds = {'false_absent': [r for r in obs if r['truth'] == 'present'
                                  and r[f'score_{src}'] <= taus[src]],
                 'false_present': [r for r in obs if r['truth'] == 'absent'
                                   and r[f'score_{src}'] > taus[src]]}
        for kind, rr in kinds.items():
            rr = sorted(rr, key=lambda r: r['face_uid'])
            pick = sorted(rng.sample(rr, min(k, len(rr))), key=lambda r: r['face_uid'])
            for r in pick:
                for v in vby[src][r['face_uid']]:
                    link = (f"https://www.mapillary.com/app/?pKey={v['pano_id']}&focus=photo"
                            if src == 'mly' else
                            'https://www.google.com/maps/@?api=1&map_action=pano'
                            f"&pano={v['pano_id']}&heading={float(v['face_bearing_deg']):.0f}"
                            '&pitch=-20')
                    out.append({'source': src, 'kind': kind, 'face_uid': r['face_uid'],
                                'truth': r['truth'], 'tier': r['tier'],
                                'face_score': round(r[f'score_{src}'], 5),
                                'pano_id': v['pano_id'], 'date': v['date'],
                                'face_bearing_deg': v['face_bearing_deg'], 'link': link,
                                'view_id': v['view_id']})
    return out


def cmd_score(args):  # noqa: C901  (one linear report)
    check_pin()
    data = Path(args.data)
    faces_all = nz.read_csv(data / 'faces.csv')
    confirm = None
    if args.confirm:
        cdir = Path(args.confirm)
        if (cdir / 'metrics_confirm.json').exists():
            raise SystemExit(f'confirm: {cdir / "metrics_confirm.json"} exists; the '
                             'confirmation set is scored once')
        first_metrics = json.loads((data / 'metrics.json').read_text(encoding='utf-8'))
        frozen = confirm_taus(first_metrics)
        confirm = confirmation_rows(faces_all, nz.read_csv(cdir / 'faces.csv'))
    pop = json.loads((NZ_DATA / 'population.json').read_text(encoding='utf-8'))
    prior = {k: v['p_absent'] for k, v in pop['waytype_prior'].items()}
    prev = seattle_prevalence()
    study = [r for r in faces_all if _bool(r['in_study'])]
    rows, variants, views_by, bmeta = score_faces(confirm if confirm is not None else study,
                                                  data, prior)
    taus = {'gsv': SEATTLE_TAU_GSV, 'mly': SEATTLE_TAU_GSV, 'mly_seattle_mly': SEATTLE_TAU_MLY}
    if confirm is not None:
        refit = {'gsv': frozen['refit_gsv'], 'mly': frozen['refit_mly']}
    else:
        refit = refit_taus(rows)
    pops = {'all': rows, 'test': [r for r in rows if r['split'] == 'test']}
    if confirm is not None:
        first_rows, _, _, _ = score_faces([r for r in study if r['split'] == 'test'], data, prior)
        pops = {'confirm': rows, 'confirm_plus_test': rows + first_rows}
    result = {'pre_registered': {
        'seed': SEED, 'n_boot': args.n_boot, 'pin_commit': PIN_COMMIT,
        'pin_nz_sha256_lf': PIN_NZ_SHA256, 'seattle_tau_gsv': SEATTLE_TAU_GSV,
        'seattle_tau_mly': SEATTLE_TAU_MLY, 'seattle_prevalence': prev,
        'r1_auc': R1_AUC, 'r2_recall': R2_RECALL, 'r2_specificity': R2_SPECIFICITY,
        'dev_fraction': DEV_FRACTION, 'target_recall': nz.TARGET_RECALL},
        'frozen_taus': {'seattle_gsv': SEATTLE_TAU_GSV, 'seattle_mly': SEATTLE_TAU_MLY,
                        'refit_gsv': refit['gsv'], 'refit_mly': refit['mly']},
        'model': {k: bmeta.get(k) for k in ('model_id', 'model_revision', 'segment_device')},
        'populations': {}, 'readings': {}}
    for tag, rr in pops.items():
        point = population_metrics(rr, taus, prev)
        reps = paired_bootstrap(rr, lambda smp: population_metrics(smp, taus, prev),
                                args.n_boot)
        cis = {k: nz.ci(reps, k) for k in point}
        test_rows = [r for r in rr if r.get('split') == 'test'] if tag in ('all', 'test') else rr
        refit_test = refit_on(test_rows, refit, prev)
        result['populations'][tag] = {
            'n_faces': len(rr), 'n_streets': len({r['street_edge_id'] for r in rr}),
            'point': point, 'ci95': cis, 'refit_on_test_streets': refit_test,
            'seattle_tau_on_same_test_faces': {
                k: v for k, v in population_metrics(test_rows, taus, prev).items()
                if k.startswith('truth|')}}
        result['readings'].update(readings(point, cis, refit_test, tag))
        print(f'score: {tag} done ({len(rr)} faces)', flush=True)
    result['descriptive'] = descriptive(rows, variants, taus, args.n_boot)
    gal = gallery_rows(rows, views_by, taus)
    result['gallery_rows'] = {f'{a}|{b}': n for (a, b), n in
                               sorted(Counter((g['source'], g['kind']) for g in gal).items())}
    keep = (['face_uid', 'city', 'street_edge_id', 'street_side', 'way_type', 'len_m',
             'pattern', 'split', 'tier'] + list(TRUTHS)
            + [f'{k}_{s}' for s in SOURCES for k in ('score', 'n_views', 'n_observed',
                                                       'occluded_mean', 'swap', 'street_mean')]
            + ['prior_score'] + sorted(k for k in rows[0] if k.startswith('v_')))
    fmt = [{k: (round(r.get(k), 6) if isinstance(r.get(k), float) else r.get(k)) for k in keep}
           for r in rows]
    if confirm is not None:
        out = Path(args.confirm)
        nz.write_json(out / 'metrics_confirm.json', result)
        nz.write_csv(out / 'face_scores_confirm.csv', fmt, keep)
    else:
        nz.write_json(data / 'metrics.json', result)
        nz.write_csv(data / 'face_scores.csv', fmt, keep)
        nz.write_csv(data / 'gallery.csv', gal)
    print(json.dumps({'readings': result['readings'], 'frozen_taus': result['frozen_taus']},
                     indent=1))


# --- main ------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('snapshot')
    s.add_argument('--pull-dir', required=True)
    s.add_argument('--cutoff', required=True, help='UTC, e.g. 2026-12-09T04:30:00Z')
    s.add_argument('--out', default=None)
    s.add_argument('--allow-label-mismatch', action='store_true')
    s = sub.add_parser('faces')
    s.add_argument('--snapshot', default=None)
    s.add_argument('--mly-run-dir', required=True)
    s.add_argument('--out', default=str(DATA_DIR))
    s = sub.add_parser('panos')
    s.add_argument('--snapshot', default=None)
    s.add_argument('--mly-run-dir', required=True)
    s.add_argument('--gsv-run-dir', required=True)
    s.add_argument('--out', default=str(DATA_DIR))
    s = sub.add_parser('views')
    s.add_argument('--source', choices=SOURCES, required=True)
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--work', required=True)
    s.add_argument('--env-file', default=str(REPO_ROOT / '.env'))
    s.add_argument('--workers', type=int, default=8)
    s = sub.add_parser('score')
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--confirm', default=None, help='a later faces dir to score once')
    s.add_argument('--n-boot', type=int, default=N_BOOT)
    s = sub.add_parser('figures')
    s.add_argument('--data', default=str(DATA_DIR))
    s.add_argument('--out', default=str(FIG_DIR))
    args = ap.parse_args(argv)
    {'snapshot': cmd_snapshot, 'faces': cmd_faces, 'panos': cmd_panos, 'views': cmd_views,
     'score': cmd_score, 'figures': cmd_figures}[args.cmd](args)


# --- figures (anywhere; committed files only) -------------------------------------------------

FIG_PRESENT, FIG_ABSENT, FIG_PARTIAL = '#257de0', '#f47230', '#00b894'   # slots 1-3
FIG_INK, FIG_INK2, FIG_GRID = '#191919', '#666666', '#e6e6e6'
SRC_NAME = {'mly': 'Mapillary (2025-11)', 'gsv': 'GSV (2024-09)'}
SYMLOG = 1e-3                                   # linear below 0.001 walkway share


def seattle_reference():
    """#201's population-weighted test-set point estimates at the Seattle GSV tau, from its
    committed face_scores.csv (Laurens is a census, so weighted is the comparable figure)."""
    rows = [r for r in nz.read_csv(NZ_DATA / 'face_scores.csv')
            if r['split'] == 'test' and r['score'] not in ('', None)]
    s = np.array([float(r['score']) for r in rows])
    y = np.array([r['truth2'] == 'none' for r in rows])
    w = np.array([float(r['weight']) for r in rows])
    pred = s <= SEATTLE_TAU_GSV
    m = json.loads(NZ_METRICS.read_text(encoding='utf-8'))
    return {'auc': nz.weighted_auc(s, y, w),
            'recall': float((w * (pred & y)).sum() / w[y].sum()),
            'specificity': float((w * (~pred & ~y)).sum() / w[~y].sum()),
            'mly_auc': m['variants'][MLY_VARIANT_KEY]['auc']}


def _fig_style(plt):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': FIG_INK2, 'xtick.color': FIG_INK2,
                         'ytick.color': FIG_INK2, 'text.color': FIG_INK,
                         'axes.labelcolor': FIG_INK, 'svg.hashsalt': 'nosidewalk-laurens',
                         'svg.fonttype': 'none'})


CRLF, LF = bytes([13, 10]), bytes([10])


def _save(fig, out, stem):
    fig.savefig(out / f'{stem}.png', dpi=200, metadata={'Software': None})
    svg = out / f'{stem}.svg'
    fig.savefig(svg, metadata={'Date': None, 'Creator': None})
    svg.write_bytes(svg.read_bytes().replace(CRLF, LF))   # LF on every platform
    return [out / f'{stem}.png', out / f'{stem}.svg']


def _tau_lines(ax, src, horizontal=False):
    lines = [(SEATTLE_TAU_GSV, '--', 'Seattle tau')]
    if src == 'mly':
        lines.append((SEATTLE_TAU_MLY, ':', 'Seattle Mapillary tau'))
    for t, ls, name in lines:
        (ax.axhline if horizontal else ax.axvline)(t, color=FIG_INK, linewidth=1, linestyle=ls,
                                                   label=f'{name} = {t:.4f}')


def cmd_figures(args):  # noqa: C901
    """Four figures, one question each, from face_scores.csv and metrics.json only."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _fig_style(plt)
    dd = Path(args.data)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = nz.read_csv(dd / 'face_scores.csv')
    for r in rows:
        for src in SOURCES:
            r[f'score_{src}'] = _f(r[f'score_{src}'])
    met = json.loads((dd / 'metrics.json').read_text(encoding='utf-8'))
    rng = np.random.default_rng(SEED)
    written = []

    # 1. score_by_truth: does the Seattle tau fall between absent and present faces?
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True)
    classes = [('absent', FIG_ABSENT, 'absent'), ('present', FIG_PRESENT, 'present')]
    for ax, src in zip(axes, SOURCES):
        for i, (t, color, name) in enumerate(classes):
            v = np.array([r[f'score_{src}'] for r in rows
                          if r['truth'] == t and r[f'score_{src}'] is not None])
            yj = i + rng.uniform(-0.28, 0.28, len(v))
            ax.scatter(v, yj, s=14, color=color, alpha=0.75, linewidths=0.5,
                       edgecolors='white', label=f'{name} (n={len(v)})')
        _tau_lines(ax, src)
        ax.set_xscale('symlog', linthresh=SYMLOG)
        ax.set_xlim(-0.0002, 1.0)
        ax.set_yticks([0, 1], ['absent', 'present'])
        ax.set_title(SRC_NAME[src], loc='left', fontsize=10)
        ax.set_xlabel('face score: q75 walkway share (symlog; linear below 0.001)')
        ax.grid(axis='x', color=FIG_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(0, -0.22), ncol=2)
    fig.suptitle('Study faces by expert truth; absent is predicted at or left of the tau line',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    written += _save(fig, out, 'score_by_truth')
    plt.close(fig)

    # 2. transfer_forest: how far is each source from Seattle?
    ref = seattle_reference()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    combos = [(src, tk) for src in SOURCES for tk in ('truth', 'truth_full')]
    labels = [f"{'Mapillary' if s == 'mly' else 'GSV'}, {'primary' if t == 'truth' else 'full-face'}"
              for s, t in combos]
    panels = [('auc', 'AUC', R1_AUC, 'R1 bar 0.80'),
              ('recall', 'recall of absent at Seattle tau', R2_RECALL, 'R2 bar 0.50'),
              ('specificity', 'specificity at Seattle tau', R2_SPECIFICITY, 'R2 bar 0.90')]
    for ax, (k, title, bar, barname) in zip(axes, panels):
        for j, (src, tk) in enumerate(combos):
            color = FIG_INK           # source is named on the y axis; hue means truth elsewhere
            for pop_name, dy, fill in (('all', -0.13, True), ('test', 0.13, False)):
                P = met['populations'][pop_name]
                v = P['point'].get(f'{tk}|{src}|{k}')
                c = P['ci95'].get(f'{tk}|{src}|{k}')
                if v is None:
                    continue
                if c:
                    ax.plot(c, [j + dy] * 2, color=color, linewidth=2, solid_capstyle='round')
                ax.plot([v], [j + dy], marker='o', markersize=6, color=color,
                        markerfacecolor=color if fill else 'white', markeredgewidth=1.5,
                        linestyle='none')
        box = {'facecolor': 'white', 'edgecolor': 'none', 'pad': 1}
        ax.axvline(bar, color=FIG_INK, linewidth=1, linestyle='--')
        ax.text(bar - 0.01, len(combos) - 0.45, barname, fontsize=7.5, ha='right',
                color=FIG_INK, bbox=box)
        ax.axvline(ref[k], color=FIG_INK2, linewidth=1, linestyle=':')
        ax.text(ref[k] + 0.01, -0.75, f"Seattle GSV {ref[k]:.2f}", fontsize=7.5, ha='left'
                if ref[k] < 0.8 else 'right', color=FIG_INK2, bbox=box)
        if k == 'auc':
            ax.axvline(ref['mly_auc'], color=FIG_INK2, linewidth=1, linestyle=(0, (1, 3)))
            ax.text(ref['mly_auc'] - 0.01, -1.1, f"Seattle Mapillary {ref['mly_auc']:.2f}",
                    fontsize=7.5, ha='right', color=FIG_INK2, bbox=box)
        ax.set_xlim(0.5 if k == 'auc' else 0, 1.02)   # AUC below 0.5 is not a ranking
        ax.set_ylim(len(combos) - 0.2, -1.35)
        ax.set_yticks(range(len(combos)), labels)
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.grid(axis='x', color=FIG_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle('Laurens vs Seattle: point and 95% street-bootstrap CI; filled = all study '
                 'streets, open = test split', x=0.01, ha='left', fontsize=10)
    fig.tight_layout()
    written += _save(fig, out, 'transfer_forest')
    plt.close(fig)

    # 3. source_paired: do Mapillary and GSV score the same face alike?
    both = [r for r in rows if r['score_mly'] is not None and r['score_gsv'] is not None
            and r['truth'] in ('absent', 'present')]
    fig, ax = plt.subplots(figsize=(5.6, 5.8))
    for t, color in (('present', FIG_PRESENT), ('absent', FIG_ABSENT)):
        rr = [r for r in both if r['truth'] == t]
        ax.scatter([r['score_gsv'] for r in rr], [r['score_mly'] for r in rr], s=18,
                   color=color, alpha=0.8, linewidths=0.5, edgecolors='white',
                   label=f'{t} (n={len(rr)})')
    ax.axvline(SEATTLE_TAU_GSV, color=FIG_INK, linewidth=1, linestyle='--')
    ax.axhline(SEATTLE_TAU_GSV, color=FIG_INK, linewidth=1, linestyle='--',
               label=f'Seattle tau = {SEATTLE_TAU_GSV:.4f}')
    ax.axhline(SEATTLE_TAU_MLY, color=FIG_INK, linewidth=1, linestyle=':',
               label=f'Seattle Mapillary tau = {SEATTLE_TAU_MLY:.4f}')
    for setter in (ax.set_xscale, ax.set_yscale):
        setter('symlog', linthresh=SYMLOG)
    ax.set_xlim(-0.0002, 1.0)
    ax.set_ylim(-0.0002, 1.0)
    rho = _spearman([r['score_gsv'] for r in both], [r['score_mly'] for r in both])
    ax.set_xlabel('GSV face score (symlog)')
    ax.set_ylabel('Mapillary face score (symlog)')
    ax.set_title(f'Faces both sources observe (n={len(both)}), Spearman rho = {rho:.2f}',
                 loc='left', fontsize=10)
    ax.grid(color=FIG_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(0, -0.22), ncol=2)
    fig.tight_layout()
    written += _save(fig, out, 'source_paired')
    plt.close(fig)

    # 4. partial_faces: do partial faces sit between full absent and present faces?
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.0), sharey=True)
    groups = [('absent, full', FIG_ABSENT, lambda r: r['truth'] == 'absent' and r['tier'] == 'full'),
              ('absent, partial', FIG_PARTIAL,
               lambda r: r['truth'] == 'absent' and r['tier'] == 'partial'),
              ('present', FIG_PRESENT, lambda r: r['truth'] == 'present')]
    for ax, src in zip(axes, SOURCES):
        for name, color, keep in groups:
            v = np.sort([r[f'score_{src}'] for r in rows if keep(r)
                         and r[f'score_{src}'] is not None])
            if not len(v):
                continue
            ax.step(np.concatenate([[v[0]], v]), np.concatenate([[0], np.arange(1, len(v) + 1)
                                                                 / len(v)]),
                    where='post', color=color, linewidth=2, label=f'{name} (n={len(v)})')
        _tau_lines(ax, src)
        ax.set_xscale('symlog', linthresh=SYMLOG)
        ax.set_xlim(-0.0002, 1.0)
        ax.set_ylim(0, 1.02)
        ax.set_title(SRC_NAME[src], loc='left', fontsize=10)
        ax.set_xlabel('face score (symlog)')
        ax.grid(color=FIG_GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(0, -0.22), ncol=2)
    axes[0].set_ylabel('share of faces at or below score')
    fig.suptitle('Cumulative face scores: full absent, partial absent and present faces',
                 x=0.01, ha='left', fontsize=10.5)
    fig.tight_layout()
    written += _save(fig, out, 'partial_faces')
    plt.close(fig)
    man = {p.name: nz.sha256_file(p) for p in written}
    nz.write_json(out / 'figures_manifest.json', {'files_sha256': man,
                                                  'matplotlib': matplotlib.__version__})
    print(f'figures: {len(written)} files -> {out}')


def _avg_ranks(v):
    """Ranks with ties given their average rank (many faces score exactly 0)."""
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind='mergesort')
    ranks = np.empty(len(v))
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def _spearman(a, b):
    """Spearman rank correlation with average ranks for ties.

        >>> round(_spearman([0, 0, 1, 2], [0, 1, 1, 3]), 3)
        0.833
    """
    if len(a) < 3:
        return float('nan')
    return float(np.corrcoef(_avg_ranks(a), _avg_ranks(b))[0, 1])


if __name__ == '__main__':
    main()
