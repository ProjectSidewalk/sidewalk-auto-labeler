"""Supervision census for SurfaceProblem and Obstacle (issue 246, step R0).

A STUDY, not production. Write-up: docs/surface-census.md.

How much crowd supervision exists for the next two label types, and how much of it could a
street-level detector see? Per deployment and label type: counts by vote state (the human
majority of agree_rate.human_status: agreed / disagreed / unvalidated), tag, severity, image
source, capture year, and **flat-ground range** from the label's pano_y (geo's flat raycast at
DEFAULT_CAMERA_HEIGHT_M, no pose: a lower-bound-quality estimate, since GSV human labels sit
in a slightly different frame, #113). AI-placed labels (the SidewalkAI account, label_source
!= 'human') are counted apart and never in the human tiers.

Labels are keyed on label_uid = "<city>:<label_id>" (label_id is per city schema).

    # klone CPU job (the pull stays there; ~hundreds of MB): every deployment's rawLabels
    python scripts/surface_census.py fetch --cache <dir>
    # anywhere: reduce the cache to small tables in docs/data/surface_census/
    python scripts/surface_census.py report --cache <dir>

Stdlib only (plus geo).
"""
import argparse
import csv
import gzip
import json
import math
import sys
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import geo  # noqa: E402
from agree_rate import fetch, human_status  # noqa: E402

LABEL_TYPES = ('SurfaceProblem', 'Obstacle')
CITIES_API = 'https://sidewalk-sea.cs.washington.edu/v3/api/cities?filetype=json&utm_source=team'
API_LABELS = '/v3/api/rawLabels?labelType={}&filetype=geojson&utm_source=team'
USER_AGENT = ('sidewalk-auto-labeler surface_census '
              '(+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)')
#: Deployments the cities API lists without a URL, reached by hostname. Copied from RampNet
#: scripts/analysis/ps_supervision_audit.py PRIVATE_HOSTS (probed there 2026-09-21).
PRIVATE_HOSTS = (
    'dc', 'validation-study', 'zurich', 'zurich-infra3d', 'taipei', 'new-taipei', 'keelung',
    'auckland', 'cuenca', 'burnaby', 'walla-walla', 'la', 'kaohsiung', 'taichung', 'columbia',
    'west-chester', 'tainan', 'la-piedad-old', 'winterthur-infra3d',
)
SIDEWALK_AI_USER = '51b0b927-3c8a-45b2-93de-bd878d1e5cf4'
#: Range bins (m) for the "can a detector see it" question; R1 stratifies on the same bins.
RANGE_BINS = ((0, 5), (5, 8), (8, 12), (12, 20), (20, 1e9))
_FLAT = geo.Pose(0.0, 0.0, 0.0, 0.0, 0.0, False, 'census')


def label_uid(city, label_id):
    return f'{city}:{int(label_id)}'


def flat_range_m(pano_y, pano_height):
    """Flat-ground range of a label pixel at geo.DEFAULT_CAMERA_HEIGHT_M, or None at or above
    the horizon. Same ray as geo.detection_ground_point's flat path, without its 25 m drop."""
    if pano_y is None or not pano_height:
        return None
    g = geo.detection_ground_point(_FLAT, 0.5, float(pano_y) / float(pano_height),
                                   max_range_m=1e9, apply_pose=False)
    return None if g is None else g.range_m


def range_bin(r):
    if r is None:
        return 'n/a'
    for lo, hi in RANGE_BINS:
        if lo <= r < hi:
            return f'{lo}-{hi:g}' if hi < 1e9 else f'{lo}+'
    return 'n/a'


def label_row(city, props):
    """One slim census row from a rawLabels feature's properties."""
    user = str(props.get('user_id'))
    ai = props.get('label_source') != 'human' or user == SIDEWALK_AI_USER
    r = flat_range_m(props.get('pano_y'), props.get('pano_height'))
    cap = props.get('image_capture_date') or ''
    return {
        'label_uid': label_uid(city, props['label_id']), 'city': city,
        'label_type': props.get('label_type'), 'ai': ai,
        'status': 'ai' if ai else human_status(props.get('validations'), user),
        'severity': props.get('severity'), 'tags': props.get('tags') or [],
        'pano_source': props.get('pano_source'), 'capture_year': cap[:4] or None,
        'range_m': None if r is None else round(r, 2), 'range_bin': range_bin(r),
        'centerline_offset_m': props.get('centerline_offset_m'),
        'street_side': props.get('street_side'),
    }


# --- fetch (klone) -----------------------------------------------------------------------------

def deployments():
    """(city_id, base_url) for every deployment: the public list plus PRIVATE_HOSTS."""
    req = urllib.request.Request(CITIES_API, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310 (https, fixed host)
        cities = json.loads(r.read())['cities']
    out = {c['city_id']: c['url'].rstrip('/') for c in cities if c.get('url')}
    for h in PRIVATE_HOSTS:
        out.setdefault(f'private:{h}', f'https://sidewalk-{h}.cs.washington.edu')
    return sorted(out.items())


def cmd_fetch(args):
    cache = Path(args.cache)
    deps = deployments()
    hosts = {}
    for city, base in deps:      # private aliases of a public deployment: keep the public id
        hosts.setdefault(base, city)
    jobs = [(city, base, t) for base, city in sorted(hosts.items()) for t in LABEL_TYPES]
    status = {}

    def one(job):
        city, base, t = job
        dest = cache / city.replace(':', '_') / f'{t}.geojson'
        try:
            fetch(base + API_LABELS.format(t), dest, args.refresh, user_agent=USER_AGENT)
            return job, 'ok'
        except SystemExit as e:             # zero features or not GeoJSON: recorded, not hidden
            return job, f'refused: {e}'
        except Exception as e:  # noqa: BLE001 (a dead host is a census fact)
            return job, f'error: {type(e).__name__}: {e}'

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for (city, base, t), s in ex.map(one, jobs):
            status[f'{city}|{t}'] = {'base': base, 'status': s}
            print(f'{city:28s} {t:15s} {s}', flush=True)
    (cache / 'fetch_status.json').write_text(json.dumps(status, indent=1), encoding='utf-8')


# --- report -------------------------------------------------------------------------------------

def iter_rows(cache):
    for f in sorted(Path(cache).glob('*/*.geojson')):
        city = f.parent.name.replace('private_', '')
        for feat in json.loads(f.read_text(encoding='utf-8'))['features']:
            yield label_row(city, feat['properties'])


def cmd_report(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    n_by = Counter()
    tag_by = Counter()
    sev_by = Counter()
    rng_by = Counter()
    src_by = Counter()
    year_by = Counter()
    per_city = defaultdict(Counter)
    slim = gzip.open(Path(args.cache) / 'labels_slim.csv.gz', 'wt', newline='', encoding='utf-8')
    w = csv.DictWriter(slim, fieldnames=['label_uid', 'city', 'label_type', 'status', 'severity',
                                         'tags', 'pano_source', 'capture_year', 'range_m',
                                         'range_bin', 'centerline_offset_m', 'street_side'])
    w.writeheader()
    for r in iter_rows(args.cache):
        if r['label_uid'] in seen:
            raise SystemExit(f'duplicate label_uid {r["label_uid"]}')
        seen.add(r['label_uid'])
        t, s = r['label_type'], r['status']
        n_by[(t, s)] += 1
        per_city[(r['city'], t)][s] += 1
        sev_by[(t, s, r['severity'])] += 1
        rng_by[(t, s, r['pano_source'], r['range_bin'])] += 1
        src_by[(t, s, r['pano_source'])] += 1
        year_by[(t, s, r['capture_year'])] += 1
        for tag in r['tags']:
            tag_by[(t, s, tag)] += 1
        w.writerow({k: (';'.join(v) if k == 'tags' else v) for k, v in r.items()
                    if k in w.fieldnames})
    slim.close()

    def dump(name, counter, keys):
        with open(out / name, 'w', newline='', encoding='utf-8') as f:
            cw = csv.writer(f)
            cw.writerow(list(keys) + ['n'])
            for k, n in sorted(counter.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
                cw.writerow(list(k) + [n])

    dump('by_status.csv', n_by, ('label_type', 'status'))
    dump('by_tag.csv', tag_by, ('label_type', 'status', 'tag'))
    dump('by_severity.csv', sev_by, ('label_type', 'status', 'severity'))
    dump('by_range.csv', rng_by, ('label_type', 'status', 'pano_source', 'range_bin'))
    dump('by_source.csv', src_by, ('label_type', 'status', 'pano_source'))
    dump('by_capture_year.csv', year_by, ('label_type', 'status', 'capture_year'))
    with open(out / 'by_city.csv', 'w', newline='', encoding='utf-8') as f:
        cw = csv.writer(f)
        cw.writerow(['city', 'label_type', 'agreed', 'disagreed', 'unvalidated', 'ai'])
        for (city, t), c in sorted(per_city.items()):
            cw.writerow([city, t, c['agreed'], c['disagreed'], c['unvalidated'], c['ai']])
    status_file = Path(args.cache) / 'fetch_status.json'
    if status_file.exists():
        (out / 'fetch_status.json').write_text(status_file.read_text(encoding='utf-8'),
                                               encoding='utf-8')
    print(f'report: {len(seen)} labels -> {out}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('fetch')
    s.add_argument('--cache', required=True)
    s.add_argument('--refresh', action='store_true')
    s.add_argument('--workers', type=int, default=4)
    s = sub.add_parser('report')
    s.add_argument('--cache', required=True)
    s.add_argument('--out', default=str(REPO_ROOT / 'docs' / 'data' / 'surface_census'))
    args = ap.parse_args(argv)
    {'fetch': cmd_fetch, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()
