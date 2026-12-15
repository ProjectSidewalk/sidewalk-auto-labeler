"""Blind spot check of the Sonnet teacher labels (#220 Phase 1): sample, build Jon's page, score it.

The design (frame, strata, allocation, weights, planning CIs) is docs/ns-teacher-spotcheck-220.md,
written and committed before the sample was drawn. The page is the shared review-sheet module
(scripts/review_sheet.py, #222); nothing on it depends on Sonnet's answer, the city or the stratum.
Zero spend: no API call and no network in any step.

Steps (``--bundle`` defaults to the git-ignored ``runs/_review/ns_teacher_spot_220/``)::

    python scripts/ns_teacher_spotcheck.py design             # frame counts + planning CIs; draws nothing
    python scripts/ns_teacher_spotcheck.py sample             # the one seeded draw -> sample_key.csv
    python scripts/ns_teacher_spotcheck.py build --rater jonf # -> index__jonf.html, cards.json, img/
    python scripts/ns_teacher_spotcheck.py score --rater jonf [--verdicts <export>] [--interim]

Bundle files: ``sample_key.csv`` (private: view ids hold pano ids; stratum, Sonnet's answer and the
inclusion probability per view: read by ``build`` for images only and by ``score``), ``cards.json``
(page data: card id, label, image, alt; nothing else), ``img/c###.jpg`` (the exact JPEG bytes Sonnet
saw, under a neutral name), ``images.sha256``, ``build.json``, ``index__<rater>.html``, the rater's
export ``verdicts__<rater>.json`` and ``score.json``. Aggregates only (no view or pano id) are copied
to ``docs/data/ns_teacher_spot_220/``.
"""
import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import math
import random
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import review_sheet  # noqa: E402

SHEET = 'ns_teacher_spot_220'
DEFAULT_BUNDLE = REPO_ROOT / 'runs' / '_review' / SHEET
PUBLISH_DIR = REPO_ROOT / 'docs' / 'data' / SHEET
DEFAULT_RUN = Path('D:/Git/sidewalk-auto-labeler/runs/_teacher/main')

# --- pre-registered design (docs/ns-teacher-spotcheck-220.md) -----------------------------------
SEED = 20261215
# The answers.csv this design was written against (ns_teacher.py export, 2026-12-14): 40,000 sent
# views. A re-export changes the hash, and `sample` refuses it rather than draw from another frame.
ANSWERS_SHA256 = '0aa895a73fc63f39cf3bd596a3405a0f587c2d77d228158fd1ef98133edcfcc6'
HUMAN_TRUTH_CITIES = ('columbus-oh', 'seattle-wa')     # already have human truth (PR 231, #203)
PHOTOSPHERE_ID_LEN = 64                                 # third-party photospheres (ns-teacher-220.md)
# Region groups: every sent city but the two above, by US region and, in the Midwest, by size.
GROUPS = {
    'nj_bergen_passaic': ('cliffside-park-nj', 'clifton-nj', 'hackensack-nj', 'maywood-nj', 'oradell-nj',
                          'paterson-nj', 'teaneck-nj'),
    'northeast_other': ('niagara-falls-ny', 'pittsburgh-pa', 'waltham-ma', 'washington-dc', 'west-chester-pa'),
    'midwest_cities': ('chicago-il', 'detroit-mi', 'fort-wayne-in', 'madison-wi', 'newport-ky', 'st-louis-mo'),
    'midwest_small_towns': ('blackhawk-hills-il', 'danville-il', 'knox-oh', 'mendota-il', 'virden-il'),
    'south': ('gainesville-fl', 'houston-tx'),
    'west': ('la-ca', 'newberg-or', 'tucson-az', 'vancouver-wa', 'walla-walla-wa'),
}
CITY_GROUP = {c: g for g, cs in GROUPS.items() for c in cs}
N_PER_STRATUM = {'no': 12, 'yes': 12}     # per region group: Sonnet's minority class oversampled
CANNOT_TELL_GROUP = 'all'                 # one descriptive stratum, all groups pooled
N_CANNOT_TELL = 6
ANSWERS = ('yes', 'no', 'cannot_tell')
# Planning values for the expected CIs (not estimates): Sonnet wrong on 20% of its "no" answers
# and 5% of its "yes" answers.
PLAN_ERR = {'no': 0.20, 'yes': 0.05}
BOOT_REPS = 2000

# The page asks the teacher's question (ng.PROMPTS['p1'], #203's frozen P1), word for word, with the
# same three answers. The output instruction (JSON, confidence) is the model's, not the rater's.
P1_SCENE = 'This photo looks sideways from a vehicle on the road, toward one side of the street.'
QUESTION = 'Is there a sidewalk (a walkway for pedestrians running along this side of the street) in view?'
VERDICTS = [('yes', 'yes'), ('no', 'no'), ('cannot_tell', 'cannot tell')]
TOOL_FILES = ('scripts/ns_teacher_spotcheck.py', 'scripts/review_sheet.py', 'scripts/review_sheet.js',
              'scripts/review_sheet_page.html', 'scripts/vendor/PanoImageAdjustments.js')
KEY_FIELDS = ('view_id', 'city', 'group', 'stratum', 'answer', 'confidence', 'sha256', 'N_h', 'n_h', 'pi')


# =============================================================================================
# helpers
# =============================================================================================

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def json_text(obj):
    return json.dumps(obj, indent=1, ensure_ascii=False) + '\n'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json_text(obj), encoding='utf-8', newline='\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def tool_commit():
    """HEAD, with '-dirty' when this sheet's own code differs from it."""
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', *TOOL_FILES], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def bundle_is_safe(bundle):
    """A bundle inside this repo must be git-ignored: it holds imagery and pano ids."""
    bundle, root = Path(bundle).resolve(), REPO_ROOT.resolve()
    if root != bundle and root not in bundle.parents:
        return True
    r = subprocess.run(['git', 'check-ignore', '-q', str(bundle / 'sample_key.csv')], cwd=REPO_ROOT,
                       capture_output=True)
    return r.returncode == 0


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


# =============================================================================================
# frame and sampler (pure; tested)
# =============================================================================================

def stratum_of(row):
    """'<group>:<answer>' for a yes/no answer; the pooled cannot_tell stratum otherwise."""
    if row['answer'] == 'cannot_tell':
        return f'{CANNOT_TELL_GROUP}:cannot_tell'
    return f'{CITY_GROUP[row["city"]]}:{row["answer"]}'


def build_frame(rows, bench_panos=frozenset()):
    """(frame, excluded counts): the answered views eligible for the spot check, each with its
    group and stratum. Exclusions, in order: no parsed answer; Columbus and Seattle (human truth);
    bench street or a benchmark pano (``bench`` column or (city, pano_id) in ``bench_panos``);
    a 64-character pano id (third-party photosphere). A city outside GROUPS is an error, so a
    new city can never fall silently out of the frame.
    """
    frame, excl = [], Counter()
    for r in rows:
        if r.get('answer') not in ANSWERS:
            excl['no_answer'] += 1
        elif r['city'] in HUMAN_TRUTH_CITIES:
            excl['human_truth_city'] += 1
        elif str(r.get('bench')) == 'True' or str(r.get('bench_pano')) == 'True' \
                or (r['city'], r['pano_id']) in bench_panos:
            excl['bench'] += 1
        elif len(r['pano_id']) == PHOTOSPHERE_ID_LEN:
            excl['photosphere'] += 1
        else:
            if r['city'] not in CITY_GROUP:
                raise ValueError(f'city {r["city"]!r} is in no region group')
            frame.append(dict(r, group=CITY_GROUP[r['city']], stratum=stratum_of(r)))
    return frame, dict(excl)


def allocation(strata_sizes):
    """{stratum: n_h}: N_PER_STRATUM per yes/no stratum and N_CANNOT_TELL for the cannot_tell one,
    never more than the stratum holds."""
    out = {}
    for s, N in strata_sizes.items():
        ans = s.split(':', 1)[1]
        want = N_CANNOT_TELL if ans == 'cannot_tell' else N_PER_STRATUM[ans]
        out[s] = min(want, N)
    return out


def unit_key(seed, view_id):
    """A view's seeded random sort key within its city (sha256, so it does not depend on row order)."""
    return hashlib.sha256(f'{seed}:{view_id}'.encode('utf-8')).hexdigest()


def systematic_indices(N, n, start_u):
    """n of range(N) by systematic sampling with interval N/n and start start_u * N/n (start_u in
    [0, 1)). Every index has inclusion probability exactly n/N.

    >>> systematic_indices(10, 3, 0.5)
    [1, 5, 8]
    """
    if n <= 0:
        return []
    if n >= N:
        return list(range(N))
    k = N / n
    return [int(math.floor(start_u * k + j * k)) for j in range(n)]


def draw(frame, seed=SEED, alloc_fn=allocation):
    """The sample: rows of the frame with N_h, n_h and pi (= n_h / N_h) added.

    Within each stratum the frame is sorted by (city, unit_key) and sampled systematically, so the
    draw is equal-probability within the stratum and spreads over its cities in proportion to their
    views (implicit stratification by city). Deterministic in (frame, seed), whatever the row order.
    """
    by = defaultdict(list)
    for r in frame:
        by[r['stratum']].append(r)
    sizes = {s: len(v) for s, v in by.items()}
    alloc = alloc_fn(sizes)
    out = []
    for s in sorted(by):
        units = sorted(by[s], key=lambda r: (r['city'], unit_key(seed, r['view_id'])))
        N, n = len(units), alloc[s]
        u = random.Random(f'{seed}:{s}').random()
        for i in systematic_indices(N, n, u):
            out.append(dict(units[i], N_h=N, n_h=n, pi=n / N))
    return out


def card_order(sample, seed=SEED):
    """The sample's view ids in page order: a seeded shuffle of the sorted ids."""
    ids = sorted(r['view_id'] for r in sample)
    random.Random(f'{seed}:order').shuffle(ids)
    return ids


# =============================================================================================
# estimators (pure; tested)
# =============================================================================================

def wilson(p, n, z=1.96):
    """Wilson 95% interval for a proportion p on (effective) sample size n; None when n is 0.

    >>> [round(x, 4) for x in wilson(0.8, 10)]
    [0.4902, 0.9433]
    """
    if not n:
        return None
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z * z / (4 * n * n)) / den
    return [max(0.0, centre - half), min(1.0, centre + half)]


def rated_units(units):
    """Units whose rater verdict is yes or no (cannot_tell and undecided are left out)."""
    return [u for u in units if u.get('jon') in ('yes', 'no')]


def adjusted_weights(units):
    """{index: weight}: N_h / r_h for each rated unit of stratum h (r_h = rated units in h), so the
    weights of a stratum sum to N_h. A rater's cannot_tell is treated as missing at random within
    its stratum. Strata with no rated unit get no weight (they are reported as unrated)."""
    r = Counter(u['stratum'] for u in units if u.get('jon') in ('yes', 'no'))
    return {i: u['N_h'] / r[u['stratum']] for i, u in enumerate(units) if u.get('jon') in ('yes', 'no')}


def weighted_error(units):
    """Weighted teacher error (Sonnet's answer != the rater's) over the yes/no strata in ``units``,
    with a Wilson 95% CI on Kish's effective n. Returns a dict; estimate None if nothing is rated.

    Every stratum of ``units`` needs a rated unit, else the estimate would silently drop a stratum's
    population: ``strata_unrated`` lists them and the estimate is None.
    """
    units = [u for u in units if u['answer'] in ('yes', 'no')]
    w = adjusted_weights(units)
    strata = sorted({u['stratum'] for u in units})
    unrated = sorted(set(strata) - {units[i]['stratum'] for i in w})
    n_rated = len(w)
    out = {'strata': strata, 'n_rated': n_rated, 'strata_unrated': unrated,
           'errors': sum(units[i]['answer'] != units[i]['jon'] for i in w)}
    if not w or unrated:
        return dict(out, estimate=None, n_eff=None, wilson95=None)
    W = sum(w.values())
    p = sum(wi for i, wi in w.items() if units[i]['answer'] != units[i]['jon']) / W
    deff = n_rated * sum(wi * wi for wi in w.values()) / (W * W)
    n_eff = n_rated / deff
    return dict(out, estimate=p, population=W, deff_kish=deff, n_eff=n_eff, wilson95=wilson(p, n_eff))


def weighted_confusion(units):
    """{(sonnet, rater): estimated population views} over the yes/no strata, from adjusted weights."""
    units = [u for u in units if u['answer'] in ('yes', 'no')]
    w = adjusted_weights(units)
    cm = Counter()
    for i, wi in w.items():
        cm[(units[i]['answer'], units[i]['jon'])] += wi
    return cm


def precision_recall(cm, cls):
    """Sonnet's precision and recall for class ``cls`` ('no' or 'yes'), the rater as truth."""
    other = 'yes' if cls == 'no' else 'no'
    tp, fp, fn = cm[(cls, cls)], cm[(cls, other)], cm[(other, cls)]
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return prec, rec


def bootstrap_pr(units, reps=BOOT_REPS, seed=SEED):
    """Stratified bootstrap (rated units resampled with replacement within each stratum, N_h kept)
    of precision and recall for both classes: {name: [lo, hi]} percentile 95% intervals."""
    units = [u for u in rated_units(units) if u['answer'] in ('yes', 'no')]
    by = defaultdict(list)
    for u in units:
        by[u['stratum']].append(u)
    rng = random.Random(f'{seed}:bootstrap')
    draws = defaultdict(list)
    for _ in range(reps):
        res = [rng.choice(by[s]) for s in sorted(by) for _ in by[s]]
        cm = weighted_confusion(res)
        for cls in ('no', 'yes'):
            p, r = precision_recall(cm, cls)
            if p is not None:
                draws[f'precision_{cls}'].append(p)
            if r is not None:
                draws[f'recall_{cls}'].append(r)
    out = {}
    for k, v in draws.items():
        v.sort()
        out[k] = [v[int(0.025 * (len(v) - 1))], v[int(math.ceil(0.975 * (len(v) - 1)))]]
    return out


def planned_halfwidth(sizes, alloc, p_err=PLAN_ERR):
    """Expected 95% half-width (1.96 x SE, finite-population corrected) of the weighted error over
    the given yes/no strata, at planning error rates ``p_err`` by Sonnet answer.

    >>> round(planned_halfwidth({'g:no': 100}, {'g:no': 100}), 6)   # a census has no sampling error
    0.0
    """
    N = sum(sizes.values())
    var = 0.0
    for s, Nh in sizes.items():
        nh, p = alloc[s], p_err[s.split(':', 1)[1]]
        if nh:
            var += (Nh / N) ** 2 * p * (1 - p) / nh * (1 - nh / Nh)
    return 1.96 * math.sqrt(var)


# =============================================================================================
# commands
# =============================================================================================

def load_frame(run_dir):
    """The frame from answers.csv, refusing a file other than the pinned one."""
    path = Path(run_dir) / 'answers.csv'
    h = sha256_file(path)
    if h != ANSWERS_SHA256:
        sys.exit(f'{path}: sha256 {h} is not the pinned {ANSWERS_SHA256}: the design was written for that file')
    import ns_teacher as nt  # the benchmark pano list (#203, #209, PR 231)
    rows = read_csv(path)
    frame, excl = build_frame(rows, nt.benchmark_panos())
    return rows, frame, excl


def design_summary(frame, excl, n_rows):
    sizes = Counter(r['stratum'] for r in frame)
    alloc = allocation(sizes)
    per_city = Counter(r['city'] for r in frame)
    groups = {}
    for g in GROUPS:
        ss = {s: sizes[s] for s in sizes if s.startswith(g + ':')}
        groups[g] = {'cities': list(GROUPS[g]), 'views': sum(ss.values()),
                     'strata': {s: {'N_h': N, 'n_h': alloc[s], 'pi': round(alloc[s] / N, 6),
                                    'weight': round(N / alloc[s], 3)} for s, N in sorted(ss.items())},
                     'planned_halfwidth95': round(planned_halfwidth(ss, alloc), 4)}
    yn = {s: N for s, N in sizes.items() if not s.endswith(':cannot_tell')}
    ct = f'{CANNOT_TELL_GROUP}:cannot_tell'
    return {
        'seed': SEED, 'answers_sha256': ANSWERS_SHA256, 'answers_rows': n_rows, 'excluded': excl,
        'frame_views': len(frame), 'frame_cities': len(per_city),
        'frame_by_answer': dict(Counter(r['answer'] for r in frame)),
        'n_total': sum(alloc.values()), 'groups': groups,
        'cannot_tell_stratum': {'N_h': sizes.get(ct, 0), 'n_h': alloc.get(ct, 0)},
        'planning_error_rates': PLAN_ERR,
        'planned_halfwidth95_pooled': round(planned_halfwidth(yn, alloc), 4),
        'planned_halfwidth95_pooled_sonnet_no': round(
            planned_halfwidth({s: N for s, N in yn.items() if s.endswith(':no')}, alloc), 4),
        'planned_halfwidth95_pooled_sonnet_yes': round(
            planned_halfwidth({s: N for s, N in yn.items() if s.endswith(':yes')}, alloc), 4),
        'planned_halfwidth95_pooled_worst_case': round(planned_halfwidth(yn, alloc, {'no': .5, 'yes': .5}), 4),
    }


def cmd_design(args):
    rows, frame, excl = load_frame(args.run)
    print(json_text(design_summary(frame, excl, len(rows))))


def cmd_sample(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    if not bundle_is_safe(bundle):
        sys.exit(f'{bundle} is inside the repo and not git-ignored: refusing')
    key = bundle / 'sample_key.csv'
    if key.exists():
        sys.exit(f'{key} exists: the sample is drawn once. Delete the bundle on purpose to draw again.')
    rows, frame, excl = load_frame(args.run)
    sample = draw(frame)
    bundle.mkdir(parents=True, exist_ok=True)
    with open(key, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=KEY_FIELDS, extrasaction='ignore', lineterminator='\n')
        w.writeheader()
        w.writerows(sorted(sample, key=lambda r: (r['stratum'], r['view_id'])))
    summ = design_summary(frame, excl, len(rows))
    summ['sampled_by_stratum'] = dict(sorted(Counter(r['stratum'] for r in sample).items()))
    summ['sampled_cities'] = len({r['city'] for r in sample})
    summ['sampled_by_city'] = dict(sorted(Counter(r['city'] for r in sample).items()))
    build = {'sheet': SHEET, 'sample': dict(summ, commit=tool_commit(), at=now(),
                                            sample_key_sha256=sha256_file(key))}
    write_json(bundle / 'build.json', build)
    publish(bundle, 'build.json', {r['pano_id'] for r in rows})
    print(f'{len(sample)} views from {summ["sampled_cities"]} cities -> {key}')


INTRO = (f'<p>{html.escape(P1_SCENE)} <b>{html.escape(QUESTION)}</b> One answer per card: yes, no, or cannot '
         'tell. Open a photo for the zoom view (brightness and contrast controls there).</p>'
         '<p>The cards are in random order and carry no city, model answer or group. Use the note for anything '
         'odd (wrong side, not a street, a private road).</p>')


def export_meta(build, rater):
    return {'rater': rater, 'question_sha256': sha256_text(P1_SCENE + ' ' + QUESTION),
            'sample_key_sha256': build['sample']['sample_key_sha256'], 'cards_sha256': build['cards_sha256'],
            'images_sha256': build['images_sha256'], 'tool_commit': build['pages'][rater]['page_commit']}


def bind_for(meta):
    keys = ('rater', 'question_sha256', 'sample_key_sha256', 'cards_sha256', 'images_sha256')
    return sha256_text(json.dumps({k: meta[k] for k in keys}, sort_keys=True, separators=(',', ':')))


def cmd_build(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    build = read_json(bundle / 'build.json')
    key = bundle / 'sample_key.csv'
    if sha256_file(key) != build['sample']['sample_key_sha256']:
        sys.exit('sample_key.csv differs from the one sample recorded')
    rater = args.rater
    if not review_sheet.SHEET_RE.match(rater):
        sys.exit('--rater must match [a-z0-9_-]+')
    sample = {r['view_id']: r for r in read_csv(key)}
    order = card_order(sample.values())
    img_dir = bundle / 'img'
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True)
    cards, manifest = [], []
    for k, vid in enumerate(order, 1):
        cid = f'c{k:03d}'
        src = Path(args.run) / 'views' / f'{vid}.jpg'
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != sample[vid]['sha256']:
            sys.exit(f'card {cid}: the view file differs from the one Sonnet was sent (answers.csv sha256)')
        rel = f'img/{cid}.jpg'
        (bundle / rel).write_bytes(data)
        manifest.append(f'{sample[vid]["sha256"]}  {rel}')
        cards.append({'id': cid, 'label': f'Card {k}', 'img': rel,
                      'alt': f'Card {k}: a photo looking sideways from the road toward one side of the street'})
    cards_text = json_text(cards)
    (bundle / 'cards.json').write_text(cards_text, encoding='utf-8', newline='\n')
    manifest_text = '\n'.join(manifest) + '\n'
    (bundle / 'images.sha256').write_text(manifest_text, encoding='utf-8', newline='\n')
    # card id -> view id lives only in the private key's sibling, never on the page
    with open(bundle / 'card_key.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['card_id', 'view_id'])
        w.writerows([c['id'], vid] for c, vid in zip(cards, order))
    build.update({'cards_sha256': sha256_text(cards_text), 'images_sha256': sha256_text(manifest_text),
                  'card_key_sha256': sha256_file(bundle / 'card_key.csv'), 'n_cards': len(cards)})
    build.setdefault('pages', {})[rater] = {'page_commit': tool_commit(), 'at': now()}
    meta = export_meta(build, rater)
    doc = review_sheet.build_card_sheet(
        sheet=SHEET, title='Sidewalk in view? Blind spot check (#220)', intro_html=INTRO, question=QUESTION,
        verdicts=VERDICTS, cards=cards, export_name=f'verdicts__{rater}.json', bind=bind_for(meta),
        export_meta=meta)
    leaks = [v for v in sample.values() if v['view_id'] in doc or v['city'] in doc]
    if leaks:
        sys.exit('the page names a view id or a city: refusing')
    build['pages'][rater].update({'items_sha256_16': review_sheet.items_sha([c['id'] for c in cards],
                                                                            bind_for(meta)),
                                  'export_meta': meta})
    out = bundle / f'index__{rater}.html'
    out.write_text(doc, encoding='utf-8', newline='\n')
    write_json(bundle / 'build.json', build)
    publish(bundle, 'build.json', {v['view_id'] for v in sample.values()})
    print(f'wrote {out.resolve()} ({len(cards)} cards)')


def score_units(sample_rows, card_key, verdicts):
    """Join the rater's verdicts (by card id) to the sample rows (by view id): one unit per view."""
    by_view = {r['view_id']: r for r in sample_rows}
    units = []
    for cid, vid in card_key.items():
        r = by_view[vid]
        units.append({'card_id': cid, 'city': r['city'], 'group': r['group'], 'stratum': r['stratum'],
                      'answer': r['answer'], 'confidence': float(r['confidence']) if r['confidence'] else None,
                      'N_h': int(r['N_h']), 'n_h': int(r['n_h']), 'jon': verdicts.get(cid)})
    return units


def r4(x):
    return None if x is None else round(x, 4)


def score_report(units):
    """The score: per stratum, per group and pooled weighted error with CIs, the weighted confusion,
    precision/recall of both classes, and the descriptive cannot_tell and confidence tables."""
    strata = {}
    for s in sorted({u['stratum'] for u in units}):
        us = [u for u in units if u['stratum'] == s]
        rated = rated_units(us)
        e = sum(u['answer'] != u['jon'] for u in rated) if not s.endswith(':cannot_tell') else None
        strata[s] = {'N_h': us[0]['N_h'], 'n_h': len(us), 'by_rater': dict(Counter(u['jon'] or 'undecided' for u in us)),
                     'rated_yes_no': len(rated), 'errors': e,
                     'error_rate': r4(e / len(rated)) if e is not None and rated else None,
                     'wilson95': [r4(x) for x in wilson(e / len(rated), len(rated))] if e is not None and rated else None}

    def err_block(us):
        b = weighted_error(us)
        return {'estimate': r4(b['estimate']), 'wilson95_kish': [r4(x) for x in b['wilson95']] if b['wilson95'] else None,
                'n_rated': b['n_rated'], 'errors': b['errors'], 'n_eff': r4(b.get('n_eff')),
                'strata_unrated': b['strata_unrated']}

    yn = [u for u in units if u['answer'] in ('yes', 'no')]
    groups = {}
    for g in GROUPS:
        gu = [u for u in yn if u['group'] == g]
        cm = weighted_confusion(gu)
        pn, rn = precision_recall(cm, 'no')
        groups[g] = {'error': err_block(gu), 'precision_no': r4(pn), 'recall_no': r4(rn)}
    cm = weighted_confusion(yn)
    pr = {}
    for cls in ('no', 'yes'):
        p, r = precision_recall(cm, cls)
        pr[f'precision_{cls}'], pr[f'recall_{cls}'] = r4(p), r4(r)
    boot = bootstrap_pr(yn)
    conf = {}
    for ans in ('yes', 'no'):
        for lo, hi, name in ((0, 80, '<80'), (80, 90, '80-89'), (90, 101, '>=90')):
            us = rated_units([u for u in yn if u['answer'] == ans and u['confidence'] is not None
                              and lo <= u['confidence'] < hi])
            conf[f'{ans} {name}'] = {'rated': len(us), 'errors': sum(u['answer'] != u['jon'] for u in us)}
    ct = [u for u in units if u['answer'] == 'cannot_tell']
    return {
        'strata': strata,
        'groups': groups,
        'pooled': {'error': err_block(yn),
                   'error_sonnet_no': err_block([u for u in yn if u['answer'] == 'no']),
                   'error_sonnet_yes': err_block([u for u in yn if u['answer'] == 'yes']),
                   'weighted_confusion': {f'sonnet_{a}__rater_{b}': round(v, 1) for (a, b), v in sorted(cm.items())},
                   **pr, 'bootstrap95': {k: [r4(x) for x in v] for k, v in sorted(boot.items())},
                   'positive_class_note': 'precision_no/recall_no treat "no sidewalk" as the positive class'},
        'descriptive': {'sonnet_cannot_tell_stratum': dict(Counter(u['jon'] or 'undecided' for u in ct)),
                        'errors_by_sonnet_confidence_unweighted': conf},
    }


def cmd_score(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    build = read_json(bundle / 'build.json')
    rater = args.rater
    page = (build.get('pages') or {}).get(rater)
    if not page:
        sys.exit(f'no page for rater {rater!r} in build.json')
    vpath = Path(args.verdicts or bundle / f'verdicts__{rater}.json')
    v = read_json(vpath)
    if v.get('sheet') != SHEET:
        sys.exit(f'the export is for sheet {v.get("sheet")!r}, not {SHEET!r}')
    if v.get('meta') != page['export_meta']:
        sys.exit("the export's meta (rater, question, sample, cards, images, commit) differs from build.json's page")
    if v.get('items_sha256_16') != page['items_sha256_16']:
        sys.exit("the export's items hash differs from the page build.json recorded")
    for name, rec in (('sample_key.csv', 'sample'), ('card_key.csv', None)):
        want = build['sample']['sample_key_sha256'] if rec else build['card_key_sha256']
        if sha256_file(bundle / name) != want:
            sys.exit(f'{name} differs from the one build.json recorded')
    card_key = {r['card_id']: r['view_id'] for r in read_csv(bundle / 'card_key.csv')}
    verdicts = {c: (v.get('verdicts') or {}).get(c) for c in card_key}
    bad = sorted(c for c, x in verdicts.items() if x is not None and x not in ANSWERS)
    if bad:
        sys.exit(f'unknown answers on {bad[:5]}')
    undecided = sorted(c for c, x in verdicts.items() if not x)
    if undecided and not args.interim:
        sys.exit(f'{len(undecided)} cards undecided (e.g. {undecided[:5]}): finish them, or pass --interim')
    units = score_units(read_csv(bundle / 'sample_key.csv'), card_key, verdicts)
    score = {'sheet': SHEET, 'rater': rater, 'interim': bool(args.interim), 'score_commit': tool_commit(),
             'at': now(), 'verdicts_sha256': sha256_file(vpath), 'undecided': len(undecided),
             **score_report(units)}
    name = 'score_interim.json' if args.interim else 'score.json'
    write_json(bundle / name, score)
    if not args.interim:
        publish(bundle, name, set(card_key.values()))
        print(json.dumps({'pooled_error': score['pooled']['error'],
                          'groups': {g: b['error']['estimate'] for g, b in score['groups'].items()}}, indent=1))
    else:
        print(f'wrote {bundle / name} ({len(undecided)} undecided); estimates not printed for an interim score')


def publish(bundle, name, private_ids):
    """Copy an aggregate file to docs/data/<sheet>/ after checking it names no view or pano id.
    Only the default bundle publishes."""
    if Path(bundle).resolve() != DEFAULT_BUNDLE.resolve():
        print(f'note: {name} not copied to {PUBLISH_DIR}: only the default bundle publishes')
        return
    text = (Path(bundle) / name).read_text(encoding='utf-8')
    hit = [i for i in private_ids if i and i in text]
    if hit:
        sys.exit(f'{name} names a private id ({hit[0][:8]}...): not published')
    PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLISH_DIR / name).write_text(text, encoding='utf-8', newline='\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('design', 'sample', 'build', 'score'):
        p = sub.add_parser(name)
        p.add_argument('--bundle')
        p.add_argument('--run', default=str(DEFAULT_RUN), help='ns_teacher run dir (answers.csv, views/)')
        if name in ('build', 'score'):
            p.add_argument('--rater', default='jonf')
        if name == 'score':
            p.add_argument('--verdicts')
            p.add_argument('--interim', action='store_true')
    args = ap.parse_args(argv)
    {'design': cmd_design, 'sample': cmd_sample, 'build': cmd_build, 'score': cmd_score}[args.cmd](args)


if __name__ == '__main__':
    main()
