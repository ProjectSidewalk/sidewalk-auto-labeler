"""Standing read-only report on what Project Sidewalk serves: are the AI's labels all there, once
each, and do people agree with the AI's Agree votes?

Two questions, public cities only, GET requests to the public API only:

1. **Labels the AI placed** (`/v3/api/rawLabels?labelSource=ai`). Per city and type: the live count
   against a baseline (`--baseline`: what we expect to be live, or an earlier report's JSON), exact
   duplicates (same pano and pixel) and near duplicates.
2. **The AI validator's Agree votes on people's labels** (`/v3/api/validations`). Per type and city:
   how often the human votes cast BEFORE the AI's vote say Agree too. Later votes may have been
   made by someone who saw the AI's, so they are shown and tested apart. "Before" means before
   the earliest AI vote the export shows on that label, of any date; an earlier AI vote that a
   re-vote overwrote on the server cannot be seen. Labels in the validator's own training lists
   (`--training-lists`) are left out.

Alarm rules. v1 was fixed before the first run on real data (2026-12-24). Changing one means a
new RULES_VERSION and a sentence here. **v2** (review, same day, no new data read): "before" is
before the EARLIEST AI vote on the label, where v1 took the latest since VOTES_SINCE; a `votes` row must
still hold MIN_VOTES with its busiest voter taken out, or it reads `too few`; a baseline of 0, or
a live count of 0 against any baseline, is a `count` alarm whatever the slack; and the report no
longer turns today's counts into the next expectation. `docs/live-report/2026-12-24.md` was
written under v1 and has not been re-run:

- `count`: the live count is off the baseline by more than COUNT_SLACK or COUNT_SLACK_SHARE of
  it, whichever is larger. AI labels in a city with no baseline are an alarm too. The baseline
  is written by hand from the submission records and changed only by hand (after a send, or once
  an alarm is settled): a report never sets its own expectation, or each alarm would fire once
  and a slow loss never.
- `duplicate`: any pair on one pano closer than the detector's own peak spacing. One forward pass
  cannot produce it, so the pano was sent twice (or by two inference runs). Pairs that are only
  that close across the 0/360 seam are counted but raise no alarm: a detector run with
  `--border keep` can produce them.
- `votes`: people agree with the AI significantly less often than AGREE_FLOOR, the accuracy the
  website asks for before the AI may vote, and still do with the busiest voter taken out. The
  test allows for voters who differ (VOTER_ICC) and for the number of rows tested, so that a report on data that is really at the floor raises a
  false `votes` alarm at most FAMILY_ALPHA of the time. A row needs MIN_VOTES votes by MIN_VOTERS
  people, and MIN_VOTES still with its busiest voter left out; under that it reads `too few`,
  which is not a pass.

How sharp `votes` is (simulated, ten cities, 93 votes by 12 uneven voters each): with every city at
the floor, 0.5% of reports raise it; one city really at 0.75 is caught 22% of the time, at 0.80 8%.
It catches large, well-voted faults and misses the rest, so read the table, not only the alarms.

People's votes are not ground truth: volunteers lean towards Agree, and which labels they see is
not random. A row without an alarm means "no evidence of a problem", nothing more.

No user id is printed or written. Usage:

    python scripts/live_report.py --baseline docs/live-report/baseline.json --out docs/live-report \\
        --training-lists ~/Data/sidewalk-validator-ai-retrain-2026-10/round3
    python scripts/live_report.py --cities laurens-ia,richmond-va --out /tmp/x    # a quick look

Writes <out>/<date>.md and <date>.json; exit status 1 if anything raised an alarm, 2 if a city
could not be read. Needs numpy.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import sys
import time
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RULES_VERSION = 'live-report-v2'
COUNT_SLACK = 10
COUNT_SLACK_SHARE = 0.005
HEATMAP = (1024, 512)          # RampNet's output grid
PEAK_SPACING = 9.5             # its peaks are at least 10 cells apart (a pair at exactly 10 is
                               # kept); rounding to pixels moves a pair 0.25 cell closer at most
                               # on a 4096 px pano. Sub-cell decoding (not live) would need 8.5.
AGREE_FLOOR = 0.92             # SidewalkWebpage conf ai-validation-min-accuracy (every city)
VOTER_ICC = 0.10               # assumed: how alike one person's votes are, beyond the average
FAMILY_ALPHA = 0.05
MIN_VOTES, MIN_VOTERS = 20, 5
VOTES_SINCE = '2026-10-28'     # the first day with votes by the round-3 validators

# The types the validator assesses. Votes are pulled one type at a time: Seattle's server did not
# answer a request for all of them within ten minutes.
VOTE_TYPES = ('CurbRamp', 'NoCurbRamp', 'Obstacle', 'SurfaceProblem', 'Crosswalk')

CITIES_URL = 'https://sidewalk-richmond.cs.washington.edu/v3/api/cities?utm_source=team'
USER_AGENT = ('sidewalk-auto-labeler live_report '
              '(+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)')
OVERLAP_CAVEAT = {
    True: 'Labels in the current validators\' training lists are left out; lists of older '
          'validators were not checked.',
    False: 'TRAINING OVERLAP NOT REMOVED: some of these labels, with these same human votes, may '
           'have trained the validator, which makes the AI look better than it is.'}


# ------------------------------------------------------------------------------ labels the AI placed

def duplicate_pairs(labels):
    """(exact, near, seam) pair counts among AI labels. `labels`: dicts with pano_id, label_type,
    pano_x, pano_y, pano_width, pano_height. `near` leaves out the exact pairs.

    Example: two CurbRamp labels on one pano at the same pixel -> (1, 0, 0).
    """
    groups = collections.defaultdict(list)
    for r in labels:
        w, h = float(r['pano_width'] or 0), float(r['pano_height'] or 0)
        if w and h:
            groups[r['pano_id'], r['label_type']].append(
                (float(r['pano_x']) / w * HEATMAP[0], float(r['pano_y']) / h * HEATMAP[1]))
    exact = near = seam = 0
    for pts in groups.values():
        for i, (x, y) in enumerate(pts):
            for u, v in pts[:i]:
                dx, dy = abs(x - u), abs(y - v)
                if dy >= PEAK_SPACING:
                    continue
                if dx == dy == 0:
                    exact += 1
                elif dx < PEAK_SPACING:
                    near += 1
                elif HEATMAP[0] - dx < PEAK_SPACING:
                    seam += 1
    return exact, near, seam


def unsized(labels):
    """How many labels have no pano size, so duplicate_pairs cannot place them."""
    return sum(not (float(r['pano_width'] or 0) and float(r['pano_height'] or 0)) for r in labels)


def count_alarm(live, expected):
    """Whether a live count is too far from its baseline (None = no baseline). The slack never
    covers labels where none are expected, nor a city that has lost them all."""
    if not expected:
        return live > 0
    return live == 0 or abs(live - expected) > max(COUNT_SLACK, COUNT_SLACK_SHARE * expected)


# ------------------------------------------------------------------------------- the AI's Agree votes

def _voter_pmf(n, p, icc):
    """P(k Agrees in n votes) for one voter: beta-binomial with mean p and correlation icc."""
    s = 1 / icc - 1
    a, b = p * s, (1 - p) * s
    lg = math.lgamma
    k = range(n + 1)
    return np.exp([lg(n + 1) - lg(i + 1) - lg(n - i + 1) + lg(i + a) + lg(n - i + b)
                   - lg(n + a + b) + lg(a + b) - lg(a) - lg(b) for i in k])


def low_agreement_p(per_voter, floor=AGREE_FLOOR, icc=VOTER_ICC):
    """One-sided p: how often would people agree this seldom if the true rate were `floor`?
    `per_voter`: [(agrees, votes)]. Voters differ, so one person's 200 votes count for far less
    than 200 people's.

    Example: low_agreement_p([(6, 10)] * 10) is tiny; low_agreement_p([(60, 100)]) is not.
    """
    pmf = np.ones(1)
    for _, n in per_voter:
        pmf = np.convolve(pmf, _voter_pmf(n, floor, icc))
    return float(min(1.0, pmf[:sum(k for k, _ in per_voter) + 1].sum()))


def vote_rows(votes):
    """One row per (when, type, city) and per (when, type, 'all cities'). `votes`: tuples
    (city, type, ai_vote, when, voter, agrees). `alarm` is filled in for rows with enough votes,
    against FAMILY_ALPHA shared over all of them."""
    cells = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    for city, ty, ai, when, voter, agrees in votes:
        for place in (city, 'all cities'):
            c = cells[when, ty, place, ai][voter]     # a user id is the same in every city
            c[0] += agrees
            c[1] += 1
    rows = []
    for (when, ty, place, ai), voters in sorted(cells.items()):
        if ai != 'Agree':
            continue
        agree, n = (sum(c[i] for c in voters.values()) for i in (0, 1))
        un = cells.get((when, ty, place, 'Unsure'), {}).values()
        per = sorted((tuple(c) for c in voters.values()), key=lambda c: (c[1], -c[0]))
        testable = (n >= MIN_VOTES and len(voters) >= MIN_VOTERS
                    and n - per[-1][1] >= MIN_VOTES)   # the second test needs votes too
        rows.append({'when': when, 'type': ty, 'place': place, 'agree': agree, 'votes': n,
                     'voters': len(voters), 'top_voter_share': max(c[1] for c in voters.values()) / n,
                     'unsure_agree': sum(c[0] for c in un), 'unsure_votes': sum(c[1] for c in un),
                     'p': (max(low_agreement_p(per), low_agreement_p(per[:-1])) if testable
                           else None)})
    m = sum(r['p'] is not None for r in rows)
    for r in rows:
        r['alarm'] = None if r['p'] is None else r['p'] < FAMILY_ALPHA / m
    return rows


def city_votes(city, rows, trained=frozenset(), since=VOTES_SINCE):
    """(votes for vote_rows, Counter of AI votes by type, number of labels left out as training
    data) from one city's /validations rows. The AI's latest vote on a label counts."""
    by_label = collections.defaultdict(list)
    for v in rows:
        by_label[v['label_id']].append(v)
    out, cast, dropped = [], collections.Counter(), 0
    for label_id, vs in by_label.items():
        ai = [v for v in vs if v['validator_type'] == 'AI' and v['end_timestamp'] >= since]
        if not ai:
            continue
        last = max(ai, key=lambda v: datetime.fromisoformat(v['end_timestamp']))
        # A person may have seen ANY earlier AI vote, an older validator's included.
        first = min(datetime.fromisoformat(v['end_timestamp']) for v in vs
                    if v['validator_type'] == 'AI')
        cast[last['label_type'], last['validation_result']] += 1
        if f'{city}:{label_id}' in trained:
            dropped += 1
            continue
        for v in vs:
            if v['validator_type'] == 'Human' and v['validation_result'] in ('Agree', 'Disagree'):
                when = 'before' if datetime.fromisoformat(v['end_timestamp']) < first else 'after'
                out.append((city, last['label_type'], last['validation_result'], when,
                            v['user_id'], v['validation_result'] == 'Agree'))
    return out, cast, dropped


# ---------------------------------------------------------------------------------------- the pull

def get(url):
    """The body of a GET, as (text, sha256)."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:   # noqa: S310 (https, fixed hosts)
        body = r.read()
    return body.decode('utf-8'), hashlib.sha256(body).hexdigest()


def csv_rows(text, need):
    rows = csv.DictReader(io.StringIO(text))
    if not set(need) <= set(rows.fieldnames or ()):
        raise ValueError(f'the answer lacks {sorted(set(need) - set(rows.fieldnames or ()))}')
    return rows


LABEL_FIELDS = ('pano_id', 'label_type', 'pano_x', 'pano_y', 'pano_width', 'pano_height')
VOTE_FIELDS = ('label_id', 'label_type', 'validation_result', 'user_id', 'validator_type',
               'end_timestamp')


def training_uids(folder):
    """The `<city>:<label_id>` of every label in the split.csv files under `folder`."""
    files = sorted(Path(folder).expanduser().glob('*/split.csv'))
    if not files:
        raise SystemExit(f'--training-lists {folder}: no */split.csv there')
    uids = set()
    for f in files:
        with open(f, newline='', encoding='utf-8') as fh:
            uids |= {r['label_uid'] for r in csv.DictReader(fh)}
    return uids


# -------------------------------------------------------------------------------------- the report

def pct(k, n):
    return f'{k}/{n} ({100 * k / n:.1f}%)' if n else '-'


def markdown(doc):
    """The report. Every table of AI-vs-people numbers carries the training-overlap sentence."""
    alarms = doc['alarms']
    L = [f"# Live AI report, {doc['date']}", '',
         f"{len(alarms)} alarm(s)." if alarms else 'No alarms.', '']
    L += [f'- {a}' for a in alarms] + ([''] if alarms else [])
    if doc['unread']:
        L += ['**Not read, so not covered:** ' + '; '.join(doc['unread']), '']
    L += ['Rules: `' + doc['rules_version'] + '`, set out at the top of `scripts/live_report.py`. '
          f"{doc['cities_read']} public cities read.", '',
          '## Labels the AI placed', '',
          '| City | Type | Live | Expected | Same pixel twice | Too close | Close across the seam |',
          '|---|---|---|---|---|---|---|']
    for r in doc['placed']:
        exp = 'no baseline' if r['expected'] is None else r['expected']
        L.append(f"| {r['city']} | {r['type']} | {r['live']} | {exp} | {r['exact']} | {r['near']} "
                 f"| {r['seam']} |")
    blind = [f"{r['no_size']} in {r['city']} ({r['type']})" for r in doc['placed'] if r.get('no_size')]
    if blind:
        L += ['', '**Not checked for duplicates (no pano size):** ' + '; '.join(blind)]
    for when, title in (('before', "Human votes cast before the AI's"),
                        ('after', "Human votes cast after the AI's (may be influenced by it)")):
        L += ['', f"## The AI's Agree votes: {title}", '', doc['overlap_caveat'], '',
              '| Type | Where | People agree | Voters | Busiest voter | For contrast: AI was Unsure '
              '| Reading |', '|---|---|---|---|---|---|---|']
        for r in doc['votes']:
            if r['when'] == when:
                reading = ('too few' if r['alarm'] is None else
                           f"ALARM, below {AGREE_FLOOR}" if r['alarm'] else 'no alarm')
                L.append(f"| {r['type']} | {r['place']} | {pct(r['agree'], r['votes'])} "
                         f"| {r['voters']} | {100 * r['top_voter_share']:.0f}% "
                         f"| {pct(r['unsure_agree'], r['unsure_votes'])} | {reading} |")
    L += ['', f"## AI votes cast since {VOTES_SINCE}", '', '| Type | Agree | Unsure | Disagree |',
          '|---|---|---|---|']
    for ty, c in sorted(doc['cast'].items()):
        L.append(f"| {ty} | {c.get('Agree', 0)} | {c.get('Unsure', 0)} | {c.get('Disagree', 0)} |")
    L += ['', "People's votes are not ground truth: volunteers lean towards Agree, and which labels "
          'they see is not random. "No alarm" means no evidence of a problem.', '']
    return '\n'.join(L)


def build(placed, votes, cast, baseline, today, *, removed, dropped=0, unread=(), cities_read=0,
          pulls=None):
    """The report document. `placed`: {city: AI label rows}; `baseline`: {city: {type: count}}."""
    rows, alarms = [], []
    skipped = {u.split(' ')[0] for u in unread}
    for city in sorted((set(placed) | set(baseline)) - skipped):
        by_type = collections.defaultdict(list)
        for r in placed.get(city, ()):
            by_type[r['label_type']].append(r)
        for ty in sorted(set(by_type) | set(baseline.get(city, {}))):
            exact, near, seam = duplicate_pairs(by_type[ty])
            live, exp = len(by_type[ty]), baseline.get(city, {}).get(ty)
            rows.append({'city': city, 'type': ty, 'live': live, 'expected': exp,
                         'exact': exact, 'near': near, 'seam': seam,
                         'no_size': unsized(by_type[ty])})
            if count_alarm(live, exp):
                alarms.append(f'count: {city} {ty} has {live} live, expected '
                              f'{"none on record" if exp is None else exp}')
            if exact + near:
                alarms.append(f'duplicate: {city} {ty} has {exact} pair(s) on the same pixel and '
                              f'{near} closer than one detector pass can give')
    vrows = vote_rows(votes)
    for r in vrows:
        if r['alarm']:
            alarms.append(f"votes: {r['type']}, {r['place']}: people agree with "
                          f"{pct(r['agree'], r['votes'])} of the AI's Agrees (votes {r['when']} "
                          f"the AI's), below {AGREE_FLOOR}")
    types = collections.defaultdict(dict)
    for (ty, vote), n in cast.items():
        types[ty][vote] = n
    return {'date': today, 'rules_version': RULES_VERSION, 'cities_read': cities_read,
            'alarms': alarms, 'unread': list(unread), 'placed': rows, 'votes': vrows,
            'cast': dict(types), 'overlap_caveat': OVERLAP_CAVEAT[removed],
            'training_labels_left_out': dropped,
            'expected_next': _next_baseline(rows, baseline, skipped), 'pulls': pulls or {}}


def _next_baseline(rows, baseline, skipped):
    """The baseline this report was given, unchanged, so that passing a report as the next
    `--baseline` carries the hand-written expectation forward and never today's counts."""
    return {c: dict(t) for c, t in baseline.items()}


def read_baseline(path):
    """{city: {type: count}} from a hand-written baseline or an earlier report's JSON."""
    if path is None:
        return {}
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    return d['expected_next'] if 'expected_next' in d else d['expected']


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--baseline', help='expected live counts (JSON), or an earlier report\'s JSON')
    ap.add_argument('--training-lists', help='folder of <type>/split.csv with a label_uid column')
    ap.add_argument('--cities', help='comma list of city ids (default: every public city)')
    ap.add_argument('--out', required=True, help='folder for <date>.md and <date>.json')
    ap.add_argument('--pause', type=float, default=1.5, help='seconds between requests')
    a = ap.parse_args(argv)
    trained = training_uids(a.training_lists) if a.training_lists else frozenset()
    baseline = read_baseline(a.baseline)
    cities = json.loads(get(CITIES_URL)[0])
    cities = cities.get('cities', cities) if isinstance(cities, dict) else cities
    urls = {c['city_id']: c['url'].rstrip('/') for c in cities if c['visibility'] == 'public'}
    if a.cities:
        wanted = a.cities.split(',')
        if set(wanted) - set(urls):
            raise SystemExit(f'not public cities: {sorted(set(wanted) - set(urls))}')
        urls = {c: urls[c] for c in wanted}
        baseline = {c: t for c, t in baseline.items() if c in urls}
    placed, votes, cast, dropped, unread, pulls = {}, [], collections.Counter(), 0, [], {}
    for city, url in sorted(urls.items()):
        try:
            text, sha_l = get(f'{url}/v3/api/rawLabels?labelSource=ai&filetype=csv&utm_source=team')
            rows = [{k: r[k] for k in LABEL_FIELDS} for r in csv_rows(text, LABEL_FIELDS)]
            time.sleep(a.pause)
            rows_v, sha_v = [], {}
            for ty in VOTE_TYPES:
                text, sha_v[ty] = get(f'{url}/v3/api/validations?labelType={ty}&filetype=csv'
                                      '&utm_source=team')
                rows_v += [{k: v[k] for k in VOTE_FIELDS} for v in csv_rows(text, VOTE_FIELDS)
                           if v['label_type'] == ty]
                time.sleep(a.pause)
            got, c, d = city_votes(city, rows_v, trained)
        except Exception as e:   # one city's failure must be reported, not end the report
            unread.append(f'{city} ({type(e).__name__}: {e})')
            print(f'{city}: NOT READ, {e}', file=sys.stderr, flush=True)
            continue
        if rows:
            placed[city] = rows
        votes += got
        cast += c
        dropped += d
        pulls[city] = {'rawLabels_sha256': sha_l, 'validations_sha256': sha_v}
        print(f'{city}: {len(rows)} AI labels, {sum(c.values())} AI votes, {d} left out as '
              f'training data', file=sys.stderr, flush=True)
        time.sleep(a.pause)
    today = date.today().isoformat()
    doc = build(placed, votes, cast, baseline, today, removed=bool(trained), dropped=dropped,
                unread=unread, cities_read=len(pulls), pulls=pulls)
    doc['pulled_at'] = datetime.now(timezone.utc).isoformat(timespec='seconds')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{today}.md').write_text(markdown(doc), encoding='utf-8', newline='\n')
    (out / f'{today}.json').write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8',
                                       newline='\n')
    print('\n'.join(doc['alarms']) or 'no alarms')
    return 2 if unread else 1 if doc['alarms'] else 0


if __name__ == '__main__':
    sys.exit(main())
