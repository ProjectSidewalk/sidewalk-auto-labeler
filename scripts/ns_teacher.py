"""Sonnet 5.5 teacher labels for NoSidewalk option B (#220 Phase 1), and the Columbus re-frame fix.

docs/ns-teacher-220.md holds the plan, the split rule and the results. Claude is a teacher, never
part of the shipped pipeline (#220, #227).

Everything that decides a label is reused, not reimplemented:

- the request is ``nosidewalk_claude.request_params('sonnet', ...)`` (#203's frozen P1, structured
  output, effort low, max_tokens), checked with ``nosidewalk_claude.check_prompt``; records and USD
  come from ``nosidewalk_claude.record_from_message`` (list batch price);
- views are PR 231's: ``nosidewalk_zeroshot.select_panos`` (max 3 panos per street, at least 2)
  and ``view_rows_for_pano`` (heading along each side's outward normal), rendered on recycle by
  ``ns_teacher_render.py`` with ``nosidewalk_columbus_render``'s selftested geometry;
- the answer parser and ``p_present`` are ``nosidewalk_gemini``'s.

New here: truncated store files (the top-left 13/16 of a 16384 x 8192 pano) are padded, never read
as a whole sphere (PR 236's finding); views more than 25% black are skipped.

Subcommands::

    # Part 1: the Columbus views PR 231 rendered from truncated store files
    python scripts/ns_teacher.py fix-plan        # jobs for the mis-framed views
    #   recycle: ns_teacher_render.py over the jobs; tar the views back
    python scripts/ns_teacher.py register --run fix --render-log <render_log.csv>
    python scripts/ns_teacher.py batch --run fix  # needs ANTHROPIC_API_KEY_CLAUDE20
    python scripts/ns_teacher.py fix-score       # PR 231's Columbus metrics, old vs corrected

    # Part 2: the teacher batch
    python scripts/ns_teacher.py fetch-panos     # each city's /adminapi/panos (public)
    python scripts/ns_teacher.py plan --store-list <city pano_id per line> --target 40000 --oversample 1.2
    #   recycle: ns_teacher_render.py; tar back
    python scripts/ns_teacher.py register --run main --render-log <render_log.csv>
    python scripts/ns_teacher.py batch --run main --order-seed 20261214 --limit 500 --no-wait   # the pilot
    python scripts/ns_teacher.py collect --run main
    python scripts/ns_teacher.py batch --run main --order-seed 20261214 --max-usd <cap> --no-wait
    python scripts/ns_teacher.py export --run main

Private data (pano ids, coordinates, views, answers) stays under WORK (gitignored ``runs/_teacher``);
the repo gets code, the rule, the batch-level ledger and aggregate counts only.
"""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import nosidewalk_claude as nc  # noqa: E402
import nosidewalk_gemini as ng  # noqa: E402
import nosidewalk_zeroshot as nsz  # noqa: E402

WORK = Path(os.environ.get('NS_TEACHER_WORK', 'D:/Git/sidewalk-auto-labeler/runs/_teacher'))
CENSUS = Path(os.environ.get('NS220_CENSUS',
                             'D:/Git/labeler-wt/ns220/docs/nosidewalk-phase0/census_cache'))
DATA = REPO_ROOT / 'docs' / 'data' / 'ns_teacher_220'
COLUMBUS = REPO_ROOT / 'docs' / 'overnight' / 'data' / 'nosidewalk_claude_rural' / 'columbus'
MK = 'sonnet'
API_KEY_VAR = 'ANTHROPIC_API_KEY_CLAUDE20'   # Jon, 2026-12-14: the claude20 credit, up to $100

# --- pre-registered constants (docs/ns-teacher-220.md) -----------------------------------------
HARD_CAP_USD = 87.0                 # all spend of this task (fix + pilot + main), measured
                                    # (2026-12-14: $95 less the $7.23 another session spent of
                                    # the same claude20 credit, rounded down)
SPLIT_SALT = 'ns-teacher-220'       # split = f(sha256(salt:city:street_edge_id))
SPLIT_EDGES = (('train', 0.80), ('val', 0.90), ('test', 1.0))
SAMPLE_SEED = 20261214              # per-city street order: random.Random(f'{seed}:{city}')
MAX_PANOS_PER_STREET = 3            # PR 231
MIN_PANOS_PER_STREET = 2            # PR 231
MIN_PANO_WIDTH = 4096               # PR 231: never upsample
CITY_SHARE_CAP = 0.25               # no city above 25% of the planned views
MAX_BLACK = 0.25                    # a padded view with more missing imagery is skipped
BATCH_MAX_BYTES = nc.BATCH_MAX_BYTES
EST_SAFETY = 1.15                   # x the measured batch USD per view, for budget checks
# US Project Sidewalk deployments excluded (Jon, 2026-12-14): the held-out test city, Rio Linda,
# Worcester (not deployed), and the two private Seattle study copies (no street file; their
# streets are Seattle's, so a street could fall in two splits under two city keys).
EXCLUDE = {'columbia-sc', 'rio-linda-ca', 'validation-study', 'crowdstudy'}
EXCLUDE_PREFIX = ('worcester',)


# --- pure helpers (tested) ------------------------------------------------------------------

def split_for(city, street_edge_id):
    """Deterministic per-street split: the first 8 hex of sha256('ns-teacher-220:<city>:<edge>')
    as a fraction u in [0, 1); train if u < 0.80, val if u < 0.90, else test. PS street ids are
    per city, so the city is part of the key.

    >>> split_for('seattle-wa', 186) == split_for('seattle-wa', '186')
    True
    """
    h = hashlib.sha256(f'{SPLIT_SALT}:{city}:{int(street_edge_id)}'.encode()).hexdigest()
    u = int(h[:8], 16) / 2 ** 32
    for name, edge in SPLIT_EDGES:
        if u < edge:
            return name
    return SPLIT_EDGES[-1][0]


def city_quotas(avail, target, cap_share=CITY_SHARE_CAP):
    """Views per city: water-filling, min(avail, q, cap) with q as large as the target allows,
    where cap = cap_share x target. Spreads views over cities; no city above the cap.

    >>> city_quotas({'a': 100, 'b': 10, 'c': 1000}, 200, cap_share=0.6)
    {'a': 95, 'b': 10, 'c': 95}
    """
    cap = int(cap_share * target)
    lim = {c: min(n, cap) for c, n in avail.items()}
    if sum(lim.values()) <= target:
        return lim
    lo, hi = 0, max(lim.values())
    while lo < hi:                                   # largest q with sum(min(lim, q)) <= target
        mid = (lo + hi + 1) // 2
        if sum(min(n, mid) for n in lim.values()) <= target:
            lo = mid
        else:
            hi = mid - 1
    return {c: min(n, lo) for c, n in lim.items()}


def teacher_view_id(city, pano_id, edge, side):
    """View ids carry the city: PS street ids are per city."""
    return f'{city}__gsv_{pano_id}_{int(edge)}_{side}'


def us_cities(cities_json):
    """City ids of US PS deployments with a street file in the census cache, minus EXCLUDE."""
    out = []
    for c in cities_json['cities']:
        cid = c['city_id']
        if c.get('country_id') != 'usa' or cid in EXCLUDE or cid.startswith(EXCLUDE_PREFIX):
            continue
        out.append(cid)
    return sorted(out)


def custom_id(view_id):
    """The Batches API's custom_id (at most 64 of [A-Za-z0-9_-]): a hash of the view id, which
    can be longer. The batch state keeps the view ids, so results map back.

    >>> len(custom_id('west-chester-pa__gsv_' + 'x' * 22 + '_123456_right'))
    41
    """
    return 'v' + hashlib.sha256(view_id.encode()).hexdigest()[:40]


def usd_per_view(ledger_rows):
    """Measured batch USD per succeeded request over batch rows of the ledger, or None."""
    n = sum(r['n_succeeded'] for r in ledger_rows if r.get('kind') == 'batch')
    usd = sum(r['usd'] for r in ledger_rows if r.get('kind') == 'batch')
    return usd / n if n else None


def take_streets(city, streets, quota, bench):
    """View rows of whole streets, in the given order, until ``quota`` views are reached. Every
    view of a street gets the street's split and its ``bench`` flag ((city, edge) in ``bench``).

    >>> rows, n = take_streets('x', [(1, [{}, {}]), (2, [{}])], 1, set())
    >>> n, len(rows)
    (2, 2)
    """
    rows, n = [], 0
    for e, vr in streets:
        if n >= quota:
            break
        sp = split_for(city, e)
        for r in vr:
            r['split'] = sp
            r['bench'] = (city, e) in bench
        rows += vr
        n += len(vr)
    return rows, n


# One panorama, one split (docs/nosidewalk-phase1-bakeoff.md, section 4, "Exclusions from train
# and val", rule 3): a pano selected for two streets whose splits differ keeps only the views of
# its highest-priority split; test, then val, then train. The split rule itself is unchanged.
SPLIT_PRIORITY = ('test', 'val', 'train')


def pano_splits(rows):
    """{(city, pano_id): set of splits} over view rows. A pano id is keyed with its city, like
    every other id here."""
    out = defaultdict(set)
    for r in rows:
        out[(r['city'], r['pano_id'])].add(r['split'])
    return dict(out)


def one_pano_one_split_drops(rows, pool=None):
    """View ids of ``rows`` that rule 3 of the bake-off's section 4 drops: views of a pano that
    is in more than one split, whose split is not the pano's highest-priority one (test > val >
    train).

    By default the pano's splits are read from ``rows`` alone (the bake-off registered the rule
    on the sent views: 30 drops in the main run). With ``pool`` (e.g. every rendered view,
    ``views.csv``) they are read from ``rows`` and ``pool`` together, so a sent train view is
    also dropped when its pano has an unsent val or test view (46 in the main run; review 2 of
    PR 240, should-fix 1). Either way only ids of ``rows`` are returned.

    >>> rows = [{'city': 'c', 'pano_id': 'p', 'split': s, 'view_id': s} for s in ('train', 'val')]
    >>> sorted(one_pano_one_split_drops(rows + [{'city': 'c', 'pano_id': 'q', 'split': 'train',
    ...                                          'view_id': 'q'}]))
    ['train']
    >>> sent = [{'city': 'c', 'pano_id': 'p', 'split': 'train', 'view_id': 't'}]
    >>> one_pano_one_split_drops(sent), one_pano_one_split_drops(sent, pool=rows)
    (set(), {'t'})
    """
    both = rows if pool is None else [*rows, *pool]
    keep = {k: min(v, key=SPLIT_PRIORITY.index) for k, v in pano_splits(both).items()}
    return {r['view_id'] for r in rows if r['split'] != keep[(r['city'], r['pano_id'])]}


def bench_pano_flags(rows, bench_panos):
    """{view_id: bool}: the view is on a bench street, or its (city, pano_id) has a view in a
    human-truth sample (``benchmark_panos``). The ``bench`` column is per street; a pano can
    serve a bench street and a non-bench one, so a view can be bench=False and still be cut
    from a benchmark pano. A derived column; ``bench`` itself is unchanged."""
    return {r['view_id']: str(r['bench']) == 'True' or (r['city'], r['pano_id']) in bench_panos
            for r in rows}


# --- io ---------------------------------------------------------------------------------------

def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=str), encoding='utf-8')
    os.replace(tmp, path)


RUNS = {
    'fix': {'dir': WORK / 'columbus_fix'},
    'main': {'dir': WORK / 'main'},
    # D12 (Jon, 2026-12-15): main's rendered-but-unsent views, labelled as a reserve. Its own
    # state, cache, answers and ledger, so nothing of main's changes (answers.csv is pinned by
    # sha256 in docs/nosidewalk-phase1-bakeoff.md); the views are read from main's directory.
    'reserve': {'dir': WORK / 'reserve', 'views': WORK / 'main' / 'views',
                'ledger': WORK / 'reserve' / 'batch_ledger.jsonl', 'cap': 16.0,
                'pool': WORK / 'main' / 'views.csv'},      # its panos can have views in main
}
LEDGER = WORK / 'batch_ledger.jsonl'


def run_dir(run):
    return RUNS[run]['dir']


def views_dir(run):
    """Where a run's view JPEGs are: its own views/, or another run's (reserve reads main's)."""
    return RUNS[run].get('views') or run_dir(run) / 'views'


def reserve_rows(pool, answered_ids, sent_ids):
    """The reserve: rows of the rendered pool (main's views.csv) that main neither answered nor
    sent, in pool order, every column (split included) unchanged.

    >>> [r['view_id'] for r in reserve_rows([{'view_id': 'a'}, {'view_id': 'b'}, {'view_id': 'c'}],
    ...                                     {'a'}, {'a', 'b'})]
    ['c']
    """
    return [dict(r) for r in pool if r['view_id'] not in answered_ids and r['view_id'] not in sent_ids]


def cache_path(run, view_id):
    return run_dir(run) / f'cache-{nc.config_sha(MK)[:12]}' / f'{view_id}.json'


def read_ledger():
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text(encoding='utf-8').splitlines() if x.strip()]


def append_ledger(row):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, 'a', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(row, sort_keys=True) + '\n')


def measured_usd():
    return sum(r['usd'] for r in read_ledger() if r.get('kind') == 'batch')


# --- Part 1: the Columbus fix ------------------------------------------------------------------

def cmd_fix_plan(args):
    """Jobs for every Columbus view PR 231 rendered from a store file whose header size is not
    the recorded size (the 13312 x 6656 top-left 13/16 of a 16384 x 8192 pano). A full-size copy
    fetched for PR 236 (args.full_dir/<id[:2]>/<id>.jpg) is used where one exists."""
    log = {r['pano_id']: r for r in read_csv(COLUMBUS / 'render_log.csv')}
    spec = read_csv(COLUMBUS / 'views_spec_columbus.csv')
    full = {}
    if args.full_dir:
        for p in Path(args.full_dir).glob('*/*.jpg'):
            full[p.stem] = p
    jobs, n = [], Counter()
    for v in spec:
        lg = log[v['pano_id']]
        if (int(lg['src_w']), int(lg['src_h'])) == (int(v['pano_w']), int(v['pano_h'])):
            n['framed_ok'] += 1
            continue
        n['misframed'] += 1
        fp = ''
        if v['pano_id'] in full:
            fp = f"{args.remote_full}/{v['pano_id']}.jpg"
            n['full_copy'] += 1
        jobs.append({'city': 'columbus-oh', 'pano_id': v['pano_id'], 'rec_w': v['pano_w'],
                     'rec_h': v['pano_h'], 'view_id': v['view_id'],
                     'view_heading_deg': v['view_heading_deg'], 'full_path': fp})
    d = run_dir('fix')
    write_csv(d / 'jobs.csv', jobs, ['city', 'pano_id', 'rec_w', 'rec_h', 'view_id',
                                     'view_heading_deg', 'full_path'])
    ids = sorted({j['pano_id'] for j in jobs if j['full_path']})
    (d / 'full_ids.txt').write_text(''.join(f'{i}\n' for i in ids), encoding='utf-8', newline='\n')
    print(dict(n), f'panos {len({j["pano_id"] for j in jobs})}', f'-> {d / "jobs.csv"}')


def cmd_register(args):
    """Views that rendered ok, checked on disk, with sha256 and bytes; counts of the rest."""
    d = run_dir(args.run)
    log = read_csv(args.render_log)
    spec = {r['view_id']: r for r in read_csv(d / 'views_spec.csv')} if (d / 'views_spec.csv').exists() else {}
    rows, st = [], Counter()
    for r in log:
        st[(r['kind'], r['status'])] += 1
        if r['status'] != 'ok':
            continue
        path = d / 'views' / f"{r['view_id']}.jpg"
        if not path.exists():
            st['missing_file'] += 1
            continue
        data = path.read_bytes()
        rows.append({**spec.get(r['view_id'], {}), 'view_id': r['view_id'], 'city': r['city'],
                     'pano_id': r['pano_id'], 'kind': r['kind'], 'black_frac': r['black_frac'],
                     'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    fields = list(dict.fromkeys(['view_id', 'city', 'pano_id', 'kind', 'black_frac', 'bytes',
                                 'sha256'] + [k for r in rows[:1] for k in r]))
    write_csv(d / 'views.csv', rows, fields)
    summ = {f'{k[0]}|{k[1]}' if isinstance(k, tuple) else k: v for k, v in sorted(st.items(), key=str)}
    write_json(d / 'register_summary.json', {'registered': len(rows), 'log': summ})
    print(f'{len(rows)} views registered; {summ}')


# --- batches -----------------------------------------------------------------------------------

def make_client():
    """The claude20 key, read inside this process only, never printed or stored."""
    import anthropic
    key = os.environ.get(API_KEY_VAR)
    if not key:
        sys.exit(f'{API_KEY_VAR} is not set')
    try:
        return anthropic.Anthropic(api_key=key, max_retries=4, timeout=900.0)
    finally:
        del key


def chunks_by_bytes(views, d, max_bytes=BATCH_MAX_BYTES, max_n=100_000, vdir=None):
    vdir = vdir or d / 'views'
    out, cur, size = [], [], 0
    for v in views:
        b = 4 * (((vdir / f"{v['view_id']}.jpg").stat().st_size + 2) // 3) + 2048
        if cur and (size + b > max_bytes or len(cur) >= max_n):
            out.append(cur)
            cur, size = [], 0
        cur.append(v)
        size += b
    if cur:
        out.append(cur)
    return out


def state_path(run):
    return run_dir(run) / 'batches.json'


def collect(client, run, b):
    """Writes every result of an ended batch to the cache and one ledger row for the batch.

    A request that did not succeed (errored, expired, canceled, or with no result line) is
    counted, printed and listed in ``b['not_succeeded']``; it has no cache file, so the next
    ``batch`` sends it again, up to ``MAX_ATTEMPTS`` failures in all (``in_flight_view_ids``
    blocks only uncollected batches; ``given_up_view_ids`` the rest). A
    custom_id that maps to no view of the batch stops the run. The ledger gets one row per
    batch id, also when a crash between the ledger row and the state save makes it collect
    the same batch twice.
    """
    counts, tin, tout, usd, n_ok = Counter(), 0, 0, 0.0, 0
    names = set(b.get('view_ids', []))
    back = {custom_id(v): v for v in names}
    seen, failed = set(), []
    for res in client.messages.batches.results(b['id']):
        counts[res.result.type] += 1
        vid = back.get(res.custom_id)
        if vid is None and res.custom_id in names:          # the fix run used view ids directly
            vid = res.custom_id
        if vid is None:
            sys.exit(f"{b['id']}: result custom_id {res.custom_id!r} matches no view of the batch")
        seen.add(vid)
        if res.result.type != 'succeeded':
            failed.append(vid)
            continue
        rec = nc.record_from_message(res.result.message, view_id=vid, model_key=MK,
                                     mode='batch', batch_id=b['id'])
        nc.write_json_atomic(cache_path(run, vid), rec)
        tin += rec['input_tokens'] + rec['cache_creation_input_tokens'] + rec['cache_read_input_tokens']
        tout += rec['output_tokens']
        usd += rec['usd']
        n_ok += 1
    missing = names - seen
    if missing:
        counts['no_result'] += len(missing)
    b['not_succeeded'] = sorted(set(failed) | missing)
    if not any(r.get('kind') == 'batch' and r.get('batch_id') == b['id'] for r in read_ledger()):
        append_ledger({'kind': 'batch', 'run': run, 'batch_id': b['id'], 'n_requests': b['n'],
                       'n_succeeded': n_ok, 'results': dict(counts), 'input_tokens': tin,
                       'output_tokens': tout, 'usd': round(usd, 6), 'model': nc.MODELS[MK],
                       'price': 'batch (0.5 x list: $1/M in, $5/M out)',
                       'collected_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
    b['collected'], b['counts'] = True, dict(counts)
    print(f"  {b['id']} collected: {dict(counts)}, ${usd:.4f}; measured total ${measured_usd():.4f}",
          flush=True)
    if b['not_succeeded']:
        print(f"  WARNING {b['id']}: NOT SUCCEEDED: {len(b['not_succeeded'])} "
              f"({ {k: v for k, v in counts.items() if k != 'succeeded'} }); "
              f"the next `batch --run {run}` sends them again", flush=True)


MAX_ATTEMPTS = 3        # a view that failed in this many collected batches is not sent again


def failed_attempts(state):
    """Counter {view_id: number of collected batches in which it did not succeed}."""
    return Counter(v for b in state['batches'] if b.get('collected')
                   for v in b.get('not_succeeded', []))


def given_up_view_ids(state, max_attempts=MAX_ATTEMPTS):
    """View ids that failed in ``max_attempts`` collected batches: ``batch`` stops re-sending
    them (an always-failing request is not billed, but would be re-sent by every run)."""
    return {v for v, n in failed_attempts(state).items() if n >= max_attempts}


def in_flight_view_ids(state):
    """View ids of batches not yet collected: the only ones ``batch`` must not send again."""
    return {v for b in state['batches'] if not b.get('collected') for v in b.get('view_ids', [])}


def unanswered_sent_view_ids(state, answered):
    """Sorted view ids of collected batches with no answer (errored, expired or no result)."""
    return sorted({v for b in state['batches'] if b.get('collected')
                   for v in b.get('view_ids', [])} - set(answered))


def collect_ended(client, run, wait=False):
    sp = state_path(run)
    state = nc.read_json(sp) or {'batches': []}
    for b in state['batches']:
        if b.get('collected'):
            continue
        while True:
            st = client.messages.batches.retrieve(b['id'])
            if st.processing_status == 'ended' or not wait:
                break
            print(f"  {b['id']}: {st.processing_status} {st.request_counts}", flush=True)
            time.sleep(60)
        if st.processing_status == 'ended':
            collect(client, run, b)
            nc.write_json_atomic(sp, state)
        else:
            rc = st.request_counts
            print(f"  {b['id']}: {st.processing_status}, processing {rc.processing}, "
                  f"succeeded {rc.succeeded}, errored {rc.errored}", flush=True)
    return state


def in_flight_estimate(state, per_view):
    return sum(b['n'] for b in state['batches'] if not b.get('collected')) * per_view * EST_SAFETY


def cmd_batch(args):
    nc.check_prompt()
    if args.run == 'main' and 'reserve' in RUNS and (nc.read_json(state_path('reserve')) or {}).get('batches'):
        sys.exit("main's unsent views were labelled as the run `reserve`: sending them again would "
                 "pay twice and rewrite main's pinned answers.csv")
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    d = run_dir(args.run)
    views = read_csv(d / 'views.csv')
    if args.order_seed is not None:            # a seeded order of whole streets over every city
        by = defaultdict(list)
        for v in views:
            by[(v['city'], v['street_edge_id'])].append(v)
        keys = sorted(by)
        random.Random(args.order_seed).shuffle(keys)
        views = [v for k in keys for v in by[k]]
    client = make_client()
    state = collect_ended(client, args.run)
    sp = state_path(args.run)
    sent = in_flight_view_ids(state)      # a collected batch's unanswered views are sent again
    given_up = given_up_view_ids(state)   # ...up to MAX_ATTEMPTS times
    if sorted(given_up) != state.get('given_up', []):
        state['given_up'] = sorted(given_up)
        nc.write_json_atomic(sp, state)
    if given_up:
        print(f'{len(given_up)} views failed in {MAX_ATTEMPTS} batches and are not sent again '
              f"(listed in {sp.name} 'given_up')", flush=True)
    todo = [v for v in views if v['view_id'] not in sent and v['view_id'] not in given_up
            and not cache_path(args.run, v['view_id']).exists()]
    if args.limit:
        todo = todo[:args.limit]
    per_view = usd_per_view(read_ledger()) or args.prior_usd_per_view
    cap = min(args.max_usd, RUNS[args.run].get('cap', HARD_CAP_USD))
    vd = views_dir(args.run)
    print(f'{len(todo)} views to send; ${per_view:.6f}/view; measured ${measured_usd():.4f}; '
          f'cap ${cap:.2f}', flush=True)
    for chunk in chunks_by_bytes(todo, d, vdir=vd):
        est = len(chunk) * per_view * EST_SAFETY
        committed = measured_usd() + in_flight_estimate(state, per_view)
        if committed + est > cap:
            print(f'STOP: measured + in flight ${committed:.2f} + this chunk ${est:.2f} > cap ${cap:.2f}')
            break
        for v in chunk:
            assert hashlib.sha256((vd / f"{v['view_id']}.jpg").read_bytes()).hexdigest() == v['sha256']
        reqs = [Request(custom_id=custom_id(v['view_id']), params=MessageCreateParamsNonStreaming(
            **nc.request_params(MK, base64.standard_b64encode(
                (vd / f"{v['view_id']}.jpg").read_bytes()).decode()))) for v in chunk]
        batch = client.messages.batches.create(requests=reqs)
        state['batches'].append({'id': batch.id, 'n': len(chunk), 'estimate_usd': round(est, 4),
                                 'view_ids': [v['view_id'] for v in chunk],
                                 'submitted_at': datetime.now(timezone.utc).isoformat(timespec='seconds')})
        nc.write_json_atomic(sp, state)
        append_ledger({'kind': 'batch_submitted', 'run': args.run, 'batch_id': batch.id,
                       'n_requests': len(chunk), 'estimate_usd': round(est, 4), 'usd': 0.0,
                       'submitted_at': state['batches'][-1]['submitted_at']})
        print(f'submitted {batch.id}: {len(chunk)} views (est ${est:.2f}; committed ${committed + est:.2f})',
              flush=True)
    if not args.no_wait:
        collect_ended(client, args.run, wait=True)
    cmd_export(args)


def cmd_collect(args):
    client = make_client()
    collect_ended(client, args.run, wait=args.wait)
    cmd_export(args)


def cmd_export(args):
    d = run_dir(args.run)
    rows = []
    views = read_csv(d / 'views.csv')
    for v in views:
        rec = nc.read_json(cache_path(args.run, v['view_id']))
        if rec is None:
            continue
        parsed = ng.parse_answer(rec['text']) if rec['finish_reason'] == 'STOP' else None
        rows.append({**v, 'model': rec['model'], 'stop_reason': rec['stop_reason'],
                     'answer': parsed[0] if parsed else '', 'confidence': parsed[1] if parsed else '',
                     'p_present': ng.view_record_score(rec), 'input_tokens': rec['input_tokens'],
                     'output_tokens': rec['output_tokens'], 'usd': rec['usd'],
                     'batch_id': rec['batch_id']})
    if rows and 'split' in rows[0]:                 # derived columns; existing ones unchanged
        drops = one_pano_one_split_drops(rows)
        multi = {k for k, v in pano_splits(rows).items() if len(v) > 1}
        # The whole rendered pool. The reserve's own views.csv leaves out the views main sent, so
        # a pano split between the two runs would look like a one-split pano (review of PR 231).
        pool = RUNS[args.run].get('pool')
        drops_pool = one_pano_one_split_drops(rows, pool=read_csv(pool) if pool else views)
        bp = bench_pano_flags(rows, benchmark_panos())
        for r in rows:
            r['pano_multi_split'] = (r['city'], r['pano_id']) in multi
            r['drop_one_pano_one_split'] = r['view_id'] in drops
            r['bench_pano'] = bp[r['view_id']]
            r['drop_one_pano_one_split_pool'] = r['view_id'] in drops_pool
        print(f'{len(multi)} panos in more than one split; {len(drops)} views dropped by '
              f'one-pano-one-split ({len(drops_pool)} with the rule on the rendered pool); '
              f'{sum(bp.values())} views on a bench street or pano')
    if rows:
        write_csv(d / 'answers.csv', rows, list(rows[0]))
    print(f'{len(rows)} of {len(views)} views answered -> {d / "answers.csv"}')
    state = nc.read_json(state_path(args.run)) or {'batches': []}
    lost = set(unanswered_sent_view_ids(state, {r['view_id'] for r in rows})) - in_flight_view_ids(state)
    # a view re-sent and still in flight is not lost
    if lost:
        gone = len(lost & given_up_view_ids(state))
        print(f'WARNING: {len(lost)} sent views have no answer (errored, expired or no result); '
              f'`batch --run {args.run}` sends them again, except {gone} that failed '
              f'{MAX_ATTEMPTS} times')


def cmd_reserve_plan(args):
    """reserve/views.csv from main's pool minus main's answered and sent views; refuses to
    overwrite one that already has batches."""
    main_d, d = run_dir('main'), run_dir('reserve')
    if (state_path('reserve')).exists() and (nc.read_json(state_path('reserve')) or {}).get('batches'):
        sys.exit('reserve already has batches: its views.csv is fixed')
    pool = read_csv(main_d / 'views.csv')
    answered = {r['view_id'] for r in read_csv(main_d / 'answers.csv')}
    sent = {v for b in (nc.read_json(state_path('main')) or {'batches': []})['batches']
            for v in b.get('view_ids', [])}
    rows = reserve_rows(pool, answered, sent)
    write_csv(d / 'views.csv', rows, list(pool[0]))
    print(f'{len(rows)} reserve views of {len(pool)} in the pool ({len(answered)} answered, '
          f'{len(sent)} sent by main) -> {d / "views.csv"}; {dict(Counter(r["split"] for r in rows))}')


# --- Part 1 scoring -------------------------------------------------------------------------------

def corrected_columbus_answers():
    """PR 231's Columbus answers with every mis-framed view replaced by its re-rendered answer,
    or dropped when it was skipped (too black) or has no answer."""
    import nosidewalk_claude_columbus as ncc
    old = ncc.col_answers()
    fixd = run_dir('fix')
    jobs = {r['view_id'] for r in read_csv(fixd / 'jobs.csv')}
    new = {r['view_id']: r for r in read_csv(fixd / 'answers.csv')} if (fixd / 'answers.csv').exists() else {}
    out, n = [], Counter()
    for a in old:
        if a['view_id'] not in jobs:
            out.append(a)
            n['unchanged'] += 1
        elif a['view_id'] in new:
            r = new[a['view_id']]
            out.append({**a, 'p_present': float(r['p_present']) if r['p_present'] not in ('', None) else None,
                        'answer': r['answer'], 'confidence': r['confidence']})
            n['replaced'] += 1
        else:
            n['dropped'] += 1
    return out, dict(n)


def min_view_block(ans, faces_rows):
    """#234's arm M on test faces: a side's lowest view score; AUC of partial / full absent sides
    vs present / present_clean sides (point estimates; lower score = absent)."""
    per = defaultdict(list)
    for a in ans:
        if a['p_present'] is not None:
            per[a['face_uid']].append(a['p_present'])
    rows = [dict(f, min_view=min(per[f['face_uid']])) for f in faces_rows
            if f['split'] == 'test' and per.get(f['face_uid'])]
    out = {}
    for name, pos, neg in (('partial_vs_present', {'partial'}, {'present_clean', 'present_mixed'}),
                           ('partial_vs_present_clean', {'partial'}, {'present_clean'}),
                           ('full_vs_present_clean', {'full'}, {'present_clean'}),
                           ('all_absent_vs_present', {'full', 'partial'}, {'present_clean', 'present_mixed'})):
        sub = [r for r in rows if r['tier'] in pos | neg]
        out[name] = {'auc': nsz.weighted_auc([r['min_view'] for r in sub],
                                             [r['tier'] in pos for r in sub]),
                     'n_pos': sum(r['tier'] in pos for r in sub),
                     'n_neg': sum(r['tier'] in neg for r in sub)}
    return out


def cmd_fix_score(args):
    """PR 231's Columbus score (nosidewalk_claude_columbus.cmd_score's analyses) on the old and on
    the corrected answers, plus #234's min-view AUCs; writes DATA/columbus_fix_metrics.json."""
    import nosidewalk_claude_columbus as ncc
    import nosidewalk_claude_rural as ncr
    ncr.RUN = 'columbus'
    seattle = ncr.seattle_reps(args.n_boot)
    faces_rows = nsz.read_csv(ncc.OUT / 'faces_columbus.csv')
    fix_views = read_csv(run_dir('fix') / 'jobs.csv')
    reg = read_csv(run_dir('fix') / 'views.csv')
    res = {'n_boot': args.n_boot, 'misframed_views': len(fix_views),
           'misframed_panos': len({r['pano_id'] for r in fix_views}),
           'rerendered_views': len(reg), 'rerendered_by_kind': dict(Counter(r['kind'] for r in reg))}
    old = ncc.col_answers()
    new, counts = corrected_columbus_answers()
    res['answers'] = counts
    keep = {a['view_id'] for a in new}
    old_matched = [a for a in old if a['view_id'] in keep]     # old answers on the new view set
    for tag, ans in (('old', old), ('old_matched', old_matched), ('new', new)):
        o = {}
        for name in ('primary', 'truth_full', 'truth_partial'):
            a = ncr.analyse(ans, ncc.columbus_faces(name), args.n_boot, seattle)
            o[name] = {k: a[k] for k in ('tau_domain', 'n_test_faces', 'n_test_views', 'verdict')
                       if k in a}
            o[name]['point'] = a.get('point')
            o[name]['ci95'] = a.get('ci95')
        tau = o['primary']['tau_domain']
        ncc_col = ncc.col_answers
        try:
            ncc.col_answers = lambda ans=ans: ans
            o['view_local'] = ncc.view_local(ans, None, tau, args.n_boot, seattle[1])
        finally:
            ncc.col_answers = ncc_col
        o['min_view_234'] = min_view_block(ans, faces_rows)
        # the mis-framed views alone, against local truth: old answer vs new answer
        lt = {r['view_id']: r['local_truth'] for r in nsz.read_csv(ncc.OUT / 'views_columbus.csv')}
        ids = {r['view_id'] for r in reg}
        sub = [a for a in ans if a['view_id'] in ids and a['p_present'] is not None
               and lt.get(a['view_id']) in ('absent', 'present')]
        o['rerendered_views_local'] = {
            'n': len(sub), 'n_absent': sum(lt[a['view_id']] == 'absent' for a in sub),
            'auc': nsz.weighted_auc([a['p_present'] for a in sub],
                                    [lt[a['view_id']] == 'absent' for a in sub])}
        res[tag] = o
    write_json(DATA / 'columbus_fix_metrics.json', ng._round(res))
    for tag in ('old', 'old_matched', 'new'):
        o = res[tag]
        pt = o['primary']['point'] or {}
        print(tag, 'face AUC', pt.get('face_auc'), 'view-local AUC',
              (o['view_local'].get('point') or {}).get('view_auc'),
              'minview', {k: v['auc'] for k, v in o['min_view_234'].items()},
              'rerendered', o['rerendered_views_local'])


# --- Part 2: plan ------------------------------------------------------------------------------

def cmd_fetch_panos(args):
    import requests
    cities = json.load(open(CENSUS / 'cities.json', encoding='utf-8'))
    urls = {c['city_id']: c['url'] for c in cities['cities']}
    for city in us_cities(cities):
        dst = WORK / 'panos' / f'{city}.json.gz'
        if dst.exists():
            continue
        url = f'{urls[city]}/adminapi/panos'
        r = requests.get(url, timeout=600, headers={'User-Agent': 'sidewalk-auto-labeler/ns-teacher'})
        r.raise_for_status()
        data = r.json()
        dst.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(dst, 'wt', encoding='utf-8') as f:
            json.dump(data, f)
        print(f'{city}: {len(data)} panos', flush=True)
    # streets: the census cache's copy where #221 fetched one, else the same public API call
    for city in us_cities(cities):
        dst = WORK / 'streets' / f'{city}.geojson.gz'
        if (CENSUS / 'ps' / city / 'streets.geojson.gz').exists() or dst.exists():
            continue
        url = f'{urls[city]}/v3/api/streets?filetype=geojson'
        r = requests.get(url, timeout=900, headers={'User-Agent': 'sidewalk-auto-labeler/ns-teacher'})
        r.raise_for_status()
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix('.tmp')
        with gzip.open(tmp, 'wb') as f:
            f.write(r.content)
        os.replace(tmp, dst)
        meta = {'url': url, 'status': r.status_code, 'bytes': len(r.content),
                'sha256': hashlib.sha256(r.content).hexdigest(),
                'fetched_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
        write_json(dst.with_name(f'{city}.meta.json'), meta)
        print(f"{city}: streets {len(r.json()['features'])}", flush=True)


def load_streets(city):
    path = CENSUS / 'ps' / city / 'streets.geojson.gz'
    if not path.exists():
        path = WORK / 'streets' / f'{city}.geojson.gz'
    feats = json.load(gzip.open(path))['features']
    return {int(f['properties']['street_edge_id']): f for f in feats
            if f['properties'].get('status', 'open') == 'open' and f['geometry']
            and f['geometry']['type'] == 'LineString'}


def benchmark_streets():
    """(city, street_edge_id) of the streets in #203/#209/#231's scored samples: recorded per
    view as `bench` so a consumer can keep them out of training (Jon's call)."""
    out = set()
    for r in nsz.read_csv(REPO_ROOT / 'docs/overnight/data/nosidewalk_zeroshot/face_sample.csv'):
        out.add(('seattle-wa', int(r['street_edge_id'])))
    for r in nsz.read_csv(REPO_ROOT / 'docs/data/nosidewalk_laurens/faces.csv'):
        if r['in_study'] == 'True':
            out.add(('laurens-ia', int(r['street_edge_id'])))
    for r in nsz.read_csv(COLUMBUS / 'faces_columbus.csv'):
        out.add(('columbus-oh', int(r['street_edge_id'])))
    return out


def benchmark_panos():
    """(city, pano_id) of every pano with a view in #203's Seattle sample, #209's Laurens views
    (all of them, a superset of the study's) or PR 231's Columbus sample (review 1 of PR 240, S1)."""
    out = set()
    zs = REPO_ROOT / 'docs/overnight/data/nosidewalk_zeroshot'
    for f in (zs / 'gsv_panos.csv', zs / 'views_gsv.csv'):
        out |= {('seattle-wa', r['pano_id']) for r in nsz.read_csv(f)}
    out |= {('laurens-ia', r['pano_id'])
            for r in nsz.read_csv(REPO_ROOT / 'docs/data/nosidewalk_laurens/views_gsv.csv')}
    out |= {('columbus-oh', r['pano_id']) for r in nsz.read_csv(COLUMBUS / 'views_spec_columbus.csv')}
    return out


def city_streets(city, store_ids):
    """[(edge, [view rows])] for every eligible street of a city, PR 231's rules."""
    plist = json.load(gzip.open(WORK / 'panos' / f'{city}.json.gz', 'rt', encoding='utf-8'))
    panos = {p['pano_id']: p for p in plist if p['pano_id'] in store_ids and p.get('source') == 'gsv'
             and p.get('camera_heading') is not None and (p.get('width') or 0) >= MIN_PANO_WIDTH
             and p.get('height')}
    feats = load_streets(city)
    gidx = nsz.grid_index({k: (p['lat'], p['lng']) for k, p in panos.items()})
    out = []
    for e, f in sorted(feats.items()):
        if f['properties'].get('way_type') not in nsz.ELIGIBLE_WAY_TYPES:
            continue
        coords = f['geometry']['coordinates']
        g = nsz.EdgeGeom(coords)
        if g.length < nsz.MIN_EDGE_LEN_M:
            continue
        cands = []
        for pid in nsz.ids_near_edge(gidx, coords):
            s, c, _ = g.project(panos[pid]['lat'], panos[pid]['lng'])
            cands.append({'pano_id': pid, 's_m': s, 'cross_m': c, 'date': ''})
        sel = nsz.select_panos(cands, g.length, max_n=MAX_PANOS_PER_STREET)
        if len(sel) < MIN_PANOS_PER_STREET:
            continue
        rows = []
        for c in sel:
            p = panos[c['pano_id']]
            pano = {'source': 'gsv', 'pano_id': p['pano_id'], 'lat': p['lat'], 'lng': p['lng'],
                    'heading_deg': float(p['camera_heading']), 'date': ''}
            for r in nsz.view_rows_for_pano(e, g, pano):
                r.pop('date', None)
                r['view_id'] = teacher_view_id(city, p['pano_id'], e, r['street_side'])
                r['face_uid'] = f"{city}:{e}:{r['street_side']}"
                r.update({'city': city, 'rec_w': p['width'], 'rec_h': p['height'],
                          'way_type': f['properties'].get('way_type')})
                rows.append(r)
        out.append((e, rows))
    return out, len(panos)


def cmd_plan(args):
    cities = us_cities(json.load(open(CENSUS / 'cities.json', encoding='utf-8')))
    store = defaultdict(set)
    for ln in open(args.store_list, encoding='utf-8'):
        if ln.strip():
            c, pid = ln.split()[:2]
            store[c].add(pid)
    bench = benchmark_streets()
    per_city, summ = {}, {}
    for city in cities:
        if not (WORK / 'panos' / f'{city}.json.gz').exists() or not store.get(city):
            summ[city] = {'skipped': 'no pano list or no store files'}
            continue
        streets, n_panos = city_streets(city, store[city])
        rng = random.Random(f'{SAMPLE_SEED}:{city}')
        rng.shuffle(streets)
        per_city[city] = streets
        summ[city] = {'usable_panos': n_panos, 'eligible_streets': len(streets),
                      'available_views': sum(len(r) for _, r in streets)}
        print(city, summ[city], flush=True)
    avail = {c: summ[c]['available_views'] for c in per_city}
    quota = city_quotas(avail, int(args.target * args.oversample))
    rows = []
    for city, streets in per_city.items():
        taken, n = take_streets(city, streets, quota[city], bench)
        rows += taken
        summ[city].update(quota=quota[city], planned_views=n)
    d = run_dir('main')
    fields = ['view_id', 'city', 'pano_id', 'street_edge_id', 'street_side', 'face_uid', 'split',
              'bench', 'way_type', 's_m', 'cross_m', 'tangent_deg', 'face_bearing_deg',
              'view_heading_deg', 'pano_heading_deg', 'pano_lat', 'pano_lng', 'rec_w', 'rec_h']
    assert len({r['view_id'] for r in rows}) == len(rows)
    write_csv(d / 'views_spec.csv', rows, fields)
    write_csv(d / 'jobs.csv', rows, ['city', 'pano_id', 'rec_w', 'rec_h', 'view_id', 'view_heading_deg'])
    agg = {'target': args.target, 'oversample': args.oversample, 'seed': SAMPLE_SEED,
           'split_rule': f'sha256("{SPLIT_SALT}:<city>:<street_edge_id>")[:8] / 2^32: '
                         f'train < 0.80 <= val < 0.90 <= test',
           'planned_views': len(rows), 'planned_panos': len({(r['city'], r['pano_id']) for r in rows}),
           'planned_streets': len({(r['city'], r['street_edge_id']) for r in rows}),
           'views_by_split': dict(Counter(r['split'] for r in rows)),
           'bench_views': sum(r['bench'] for r in rows), 'cities': summ}
    write_json(d / 'plan_summary.json', agg)
    write_json(DATA / 'plan_summary.json', agg)
    print(json.dumps({k: v for k, v in agg.items() if k != 'cities'}, indent=1))


def cmd_summary(args):
    """Aggregates for the repo: views per city and split, answers, ledger (no ids)."""
    d = run_dir('main')
    views = read_csv(d / 'views.csv')
    ans = {r['view_id']: r for r in read_csv(d / 'answers.csv')} if (d / 'answers.csv').exists() else {}
    t = defaultdict(Counter)
    for v in views:
        t[v['city']][v['split']] += 1
        t[v['city']]['kind_' + v['kind']] += 1
        if v['view_id'] in ans:
            a = ans[v['view_id']]
            t[v['city']]['answered'] += 1
            t[v['city']]['answer_' + (a['answer'] or 'unparsed')] += 1
    out = {'views': len(views), 'answered': len(ans),
           'by_split': dict(Counter(v['split'] for v in views)),
           'bench_views': sum(v['bench'] == 'True' for v in views),
           'by_city': {c: dict(v) for c, v in sorted(t.items())},
           'measured_usd_all_runs': round(measured_usd(), 4),
           'usd_per_view': usd_per_view(read_ledger())}
    write_json(DATA / 'teacher_summary.json', out)
    rows = [r for r in read_ledger()]
    (DATA / 'batch_ledger.jsonl').write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows),
                                             encoding='utf-8', newline='\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'by_city'}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('fix-plan')
    p.add_argument('--full-dir', default='')
    p.add_argument('--remote-full', default='/scratch/jonf/ns_teacher/full')
    p = sub.add_parser('register')
    p.add_argument('--run', choices=RUNS, required=True)
    p.add_argument('--render-log', required=True)
    for name in ('batch', 'collect', 'export'):
        p = sub.add_parser(name)
        p.add_argument('--run', choices=RUNS, required=True)
        if name == 'batch':
            p.add_argument('--limit', type=int, default=0)
            p.add_argument('--max-usd', type=float, default=HARD_CAP_USD)
            p.add_argument('--no-wait', action='store_true')
            p.add_argument('--order-seed', type=int, default=None)
            p.add_argument('--prior-usd-per-view', type=float, default=0.001847,
                           help="PR 231's measured batch USD per view, until this task measures its own")
        if name == 'collect':
            p.add_argument('--wait', action='store_true')
    p = sub.add_parser('fix-score')
    p.add_argument('--n-boot', type=int, default=nsz.N_BOOT)
    sub.add_parser('fetch-panos')
    p = sub.add_parser('plan')
    p.add_argument('--store-list', required=True)
    p.add_argument('--target', type=int, default=40000)
    p.add_argument('--oversample', type=float, default=1.15)
    sub.add_parser('summary')
    sub.add_parser('reserve-plan')
    a = ap.parse_args(argv)
    global LEDGER
    if getattr(a, 'run', None) and RUNS[a.run].get('ledger'):
        LEDGER = RUNS[a.run]['ledger']          # the reserve's spend is in its own ledger
    {'fix-plan': cmd_fix_plan, 'register': cmd_register, 'batch': cmd_batch, 'collect': cmd_collect,
     'export': cmd_export, 'fix-score': cmd_fix_score, 'fetch-panos': cmd_fetch_panos,
     'plan': cmd_plan, 'summary': cmd_summary, 'reserve-plan': cmd_reserve_plan}[a.cmd](a)


if __name__ == '__main__':
    main()
