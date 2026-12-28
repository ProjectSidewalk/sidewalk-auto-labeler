"""Standing read-only report on what Project Sidewalk serves: are the AI's labels all there, once
each, and do people agree with the AI's Agree votes?

Public cities only, GET requests to the public API only. Two questions:

1. **Labels the AI placed** (`/v3/api/rawLabels?labelSource=ai`). Per city and type: the live count
   against a hand-written baseline, and pairs too close to come from one detector pass.
2. **The AI validator's Agree votes on people's labels** (`/v3/api/validations`). Per type and city:
   how often human votes cast BEFORE the earliest AI vote on the label, of any date and type, say
   Agree too. Later voters may have seen the AI's vote, so they are shown and tested apart. A vote
   counts under the type it was cast on, not the type the label has now. Left out: labels the AI
   placed, and the validator's own training lists (`--training-lists`).

Alarm rules. Changing one means a new RULES_VERSION and a line in the notes beside the reports.

- `count`: the live count is off the baseline by more than COUNT_SLACK or COUNT_SLACK_SHARE of
  it, whichever is larger (people do delete and retype a few), or there is no baseline. The baseline
  is changed only by hand, after a send or once an alarm is settled.
- `duplicate`: a pair on one pano closer than the detector's own peak spacing. One forward pass
  cannot produce it, so the pano was sent twice (or by two inference runs). Types with a detector
  of their own are not compared with each other, nor are pixels across the 0/360 seam.
- `unplaced`: AI labels without a usable pano id, pixel or pano size, so not checked for duplicates.
- `votes`: people agree with the AI significantly less often than AGREE_FLOOR, the accuracy the
  website asks for before the AI may vote, whichever one voter is left out. It asks for a look at
  the votes; it is not grounds for switching a type off. It allows for voters who differ (VOTER_ICC)
  and for the number of rows tested: if every city is at the floor, at most FAMILY_ALPHA of reports
  raise it. Under MIN_VOTES votes (also without the busiest voter) or MIN_VOTERS people a row reads
  `too few`, which is not a pass.

`acknowledged` in the baseline file lists accepted states by exact alarm text. They are shown apart
and are not alarms. The text of a label alarm ends in a digest of the label ids behind it, so other
labels alarm again even in the same number; so does a state that is gone.

How sharp `votes` is (2,000 simulated reports, ten cities, 93 votes by 12 uneven voters each): with
every city at the floor, 1 of the 2,000 raised it; one city really at 0.75 is caught about 1 time in
10 (11%), at 0.80 about 1 in 30 (3%). That is the price of no one voter being able to raise it.
People's votes are not ground truth either: volunteers lean towards Agree, and which labels they see
is not random.

Known limits: an export cut off cleanly at a line end looks whole. An AI vote that a re-vote overwrote
is not served, nor are votes on labels retyped outside VOTE_TYPES. Votes on deleted labels are served
unmarked, even if the AI placed the label. A label retyped between a failed run and its re-run that
day can have its votes counted twice. "AI votes cast" counts a label once per type it was voted on
under. The JSON's answers, and their times, include a city that failed later. Redirects are followed.

Files, dates in UTC. Nothing is ever overwritten: a second report on a day is `<date>-2`.

- `<out>/<date>.md`: the report, for git, without user ids. Notes by hand go in `<date>.notes.md`,
  which this script never writes.
- `<out>/raw/<date>/`: every answer as served, a manifest, and the report as JSON. The answers hold
  user ids, so the folder ignores itself in git. A later run that day asks only for what is missing;
  to ask afresh, move the folder away.

    python scripts/live_report.py --baseline docs/live-report/baseline.json --out docs/live-report \\
        --training-lists <folder of the validator's training lists>
    python scripts/live_report.py --cities laurens-ia,richmond-va --out /tmp/x    # a quick look

Exit status: 0 quiet, 10 an alarm, 20 a city was not read, 30 both. 1 and 2 are Python's own, for a
crash and bad arguments: there is no report then. Needs numpy.
"""
import argparse
import collections
import csv
import functools
import gzip
import hashlib
import io
import json
import math
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from detectors import PEAK_HEATMAP_SHAPE, PEAK_MIN_DISTANCE  # noqa: E402
from detectors.registry import SPECS  # noqa: E402

RULES_VERSION = 'live-report-v3'
COUNT_SLACK = 10
COUNT_SLACK_SHARE = 0.005
# Types a detector's peaks place; NoCurbRamp has a spec but comes from a rule (#169).
DETECTED = {t for t, s in SPECS.items() if s.module}
PEAK_SPACING = PEAK_MIN_DISTANCE - 0.5   # rounding to pixels moves a pair 0.25 cell closer at most
                               # on a 4096 px pano. Sub-cell decoding (not live) would need 8.5.
AGREE_FLOOR = 0.92             # SidewalkWebpage conf ai-validation-min-accuracy (every city)
VOTER_ICC = 0.10               # assumed: how alike one person's votes are, beyond the average
FAMILY_ALPHA = 0.05
MIN_VOTES, MIN_VOTERS = 20, 5
VOTES_SINCE = datetime.fromisoformat('2026-10-28T00:00:00-07:00')   # round-3 validators

# The types the validator assesses. Votes are pulled one type at a time: Seattle's server did not
# answer a request for all of them within ten minutes.
VOTE_TYPES = ('CurbRamp', 'NoCurbRamp', 'Obstacle', 'SurfaceProblem', 'Crosswalk')
STOP_AFTER = 3                 # cities failing in a row before the run stops asking
FAIL_PAUSE = 30                # seconds to wait after a failed city, doubled each time

CITIES_URL = 'https://sidewalk-richmond.cs.washington.edu/v3/api/cities?utm_source=team'
USER_AGENT = ('sidewalk-auto-labeler live_report '
              '(+https://github.com/ProjectSidewalk/sidewalk-auto-labeler)')
OVERLAP_CAVEAT = {
    True: 'Labels in the current validators\' training lists are left out; lists of older '
          'validators were not checked.',
    False: 'TRAINING OVERLAP NOT REMOVED: some of these labels, with these same human votes, may '
           'have trained the validator, which makes the AI look better than it is.'}


# ------------------------------------------------------------------------------ labels the AI placed

def _cell(r):
    """A label's (x, y) on the detector's heatmap, or None if it lacks what that takes."""
    try:
        x, y, w, h = (float(r[k]) for k in ('pano_x', 'pano_y', 'pano_width', 'pano_height'))
    except ValueError:
        return None
    if not (r['pano_id'] and w and h and 0 <= x <= w < math.inf and 0 <= y <= h < math.inf):
        return None
    return x / w * PEAK_HEATMAP_SHAPE[1], y / h * PEAK_HEATMAP_SHAPE[0]


def duplicate_pairs(labels):
    """{(type, kind): [label ids of each pair]} over AI labels on one pano; kind is exact, near
    (leaves out the exact ones), or unplaced (single labels). A type no detector places was retyped
    by a person, so it is compared with every type; the pair counts under the first of the two names.

    Example: a CurbRamp and a NoCurbRamp at one pixel -> {('CurbRamp', 'exact'): [('7', '9')]}.
    """
    out, panos = collections.defaultdict(list), collections.defaultdict(list)
    for r in labels:
        cell = _cell(r)
        if cell is None:
            out[r['label_type'], 'unplaced'].append((r['label_id'],))
        else:
            panos[r['pano_id']].append((r['label_id'], r['label_type'], *cell))
    for pts in panos.values():
        for i, (lid, ty, x, y) in enumerate(pts):
            for lid2, ty2, u, v in pts[:i]:
                dx, dy = abs(x - u), abs(y - v)
                if max(dx, dy) < PEAK_SPACING and (ty == ty2 or not {ty, ty2} <= DETECTED):
                    out[min(ty, ty2), 'near' if dx or dy else 'exact'].append((lid2, lid))
    return out


def digest(ids):
    """The end of a label alarm: which labels it is about, whatever order they came in."""
    return f"[labels {hashlib.sha256(' '.join(sorted(ids)).encode()).hexdigest()[:10]}]"


def count_alarm(live, expected):
    """Whether a live count is too far from its baseline (None = no baseline). The slack never
    covers labels where none are expected, nor a city that has lost them all."""
    if not expected:
        return live > 0
    return live == 0 or abs(live - expected) > max(COUNT_SLACK, COUNT_SLACK_SHARE * expected)


# ------------------------------------------------------------------------------- the AI's Agree votes

@functools.lru_cache(maxsize=None)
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


def worst_p(per_voter):
    """The largest low_agreement_p over leaving out each voter in turn, so that no one person,
    however busy or contrary, can raise an alarm alone."""
    return max(low_agreement_p([c for j, c in enumerate(per_voter) if j != i])
               for i in {c: i for i, c in enumerate(per_voter)}.values())   # like voters once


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
        per = [tuple(c) for c in voters.values()]
        testable = len(per) >= MIN_VOTERS and n - max(v for _, v in per) >= MIN_VOTES
        rows.append({'when': when, 'type': ty, 'place': place, 'agree': agree, 'votes': n,
                     'voters': len(voters),
                     'unsure_agree': sum(c[0] for c in un), 'unsure_votes': sum(c[1] for c in un),
                     'p': worst_p(per) if testable else None})
    m = sum(r['p'] is not None for r in rows)
    for r in rows:
        r['alarm'] = None if r['p'] is None else r['p'] < FAMILY_ALPHA / m
    return rows


def city_votes(city, rows, trained=frozenset(), placed=frozenset()):
    """(votes for vote_rows, Counter of AI votes by type, number of labels left out as training
    data) from one city's csv_votes. The AI's latest vote on a label counts. `placed`: ids of
    the labels the AI placed itself, left out."""
    by_label, first = collections.defaultdict(list), {}
    for v in rows:
        lid, at = v['label_id'], v['end_timestamp']
        if lid in placed:
            continue
        by_label[lid, v['validated_label_type']].append((at, v))
        if v['validator_type'] == 'AI':   # a person may have seen ANY earlier AI vote on the label
            first[lid] = min(at, first.get(lid, at))
    out, cast, dropped = [], collections.Counter(), set()
    for (lid, ty), vs in by_label.items():
        ai = [(at, v['validation_result']) for at, v in vs
              if v['validator_type'] == 'AI' and at >= VOTES_SINCE]
        if not ai:
            continue
        ai_vote = max(ai)[1]
        cast[ty, ai_vote] += 1
        if f'{city}:{lid}' in trained:
            dropped.add(lid)
            continue
        for at, v in vs:
            if v['validator_type'] == 'Human' and v['validation_result'] in ('Agree', 'Disagree'):
                out.append((city, ty, ai_vote, 'before' if at < first[lid] else 'after',
                            v['user_id'], v['validation_result'] == 'Agree'))
    return out, cast, len(dropped)


# ---------------------------------------------------------------------------------------- the pull

def get(url):
    """The body of a GET, as bytes."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:   # noqa: S310 (https, by public_cities)
        return r.read()


class Answers:
    """One day's answers, kept as served in `folder`: <sha256>.gz files and manifest.json, which maps
    each url to its file and time. An answer already there is not asked for again."""

    def __init__(self, folder, pause):
        self.folder, self.pause, self.stopped = Path(folder), pause, False
        self.asked, self.used = 0, {}
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / '.gitignore').write_text('*\n', encoding='utf-8')   # they hold user ids
        self.manifest = self.folder / 'manifest.json'
        self.held = json.loads(self.manifest.read_text('utf-8')) if self.manifest.exists() else {}

    def read(self, url, parse):
        """parse(text) of the answer to `url`. An answer that does not parse is not kept."""
        m = self.held.get(url)
        if m:
            body = gzip.decompress((self.folder / (m['sha256'] + '.gz')).read_bytes())
            if hashlib.sha256(body).hexdigest() != m['sha256']:
                raise ValueError(f"the kept answer {m['sha256'][:12]} is damaged")
            rows = parse(body.decode('utf-8'))
        elif self.stopped:
            raise RuntimeError(f'not asked, because {STOP_AFTER} cities in a row failed')
        else:
            self.asked += 1
            try:
                body = get(url)
            finally:
                time.sleep(self.pause)
            rows = parse(body.decode('utf-8'))
            m = {'sha256': hashlib.sha256(body).hexdigest(),
                 'pulled_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            (self.folder / (m['sha256'] + '.gz')).write_bytes(gzip.compress(body))
            self.held[url] = m
            tmp = self.manifest.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.held, indent=1), encoding='utf-8')
            tmp.replace(self.manifest)
        self.used[url] = m
        return rows


def csv_rows(text, need):
    """The rows of a CSV answer, cut to the `need` fields. Refuses one that was cut off: the server
    ends every export with a newline."""
    rows = csv.DictReader(io.StringIO(text))
    if not set(need) <= set(rows.fieldnames or ()):
        raise ValueError(f'the answer lacks {sorted(set(need) - set(rows.fieldnames or ()))}')
    rows = list(rows)
    if not text.endswith('\n') or any(None in r or None in r.values() for r in rows):
        raise ValueError('the answer is cut off')
    return [{k: r[k] for k in need} for r in rows]


def csv_labels(text):
    return csv_rows(text, ('label_id', 'pano_id', 'label_type', 'pano_x', 'pano_y', 'pano_width',
                           'pano_height'))


def csv_votes(text):
    """The rows of a /validations answer, with their times read."""
    rows = csv_rows(text, ('label_id', 'validated_label_type', 'validation_result', 'user_id',
                           'validator_type', 'end_timestamp'))
    for v in rows:
        v['end_timestamp'] = datetime.fromisoformat(v['end_timestamp'])
        if v['end_timestamp'].tzinfo is None:
            raise ValueError('a vote time without a zone')
    return rows


def public_cities(text):
    """{city id: address} of the public cities."""
    d = json.loads(text)
    out = {c['city_id']: c['url'].rstrip('/') for c in (d['cities'] if isinstance(d, dict) else d)
           if c['visibility'] == 'public'}
    if not out or not all(u.startswith('https://') for u in out.values()):
        raise ValueError(f'the city list names no public city, or one without https: {out}')
    return out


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


def headline(doc):
    """[how much was read and what it showed, what the votes test could see]: neither a gap nor a
    test that could not fire may read as good news."""
    read, n = doc['cities_read'], len(doc['alarms'])
    gap = f"INCOMPLETE: {read} of {doc['public']} public cities read. " if read < doc['public'] else ''
    rows, tested = len(doc['votes']), sum(r['p'] is not None for r in doc['votes'])
    return [gap + (f'{n} alarm(s).' if n else 'No alarms in what was read.' if read else
                   'This says nothing about the AI.'),
            f"{tested} of {rows} rows of the AI's Agree votes had enough human votes to test. "
            + ('The test finds only large faults: in simulation it catches a city where people really '
               'agree 75% of the time about 1 time in 10.' if tested else
               'So this says nothing about how good those votes are.')]


def markdown(doc):
    """The report. Every table of AI-vs-people numbers carries the training-overlap sentence."""
    alarms, read, (first, second) = doc['alarms'], doc['cities_read'], headline(doc)
    times = sorted(m['pulled_at'] for m in doc['answers'].values())
    L = [f"# Live AI report, {doc['date']}", '', f'**{first}** {second}', '']
    L += [f'- {a}' for a in alarms] + ([''] if alarms else [])
    if doc['unread']:
        L += ['**Not read, so not covered:** '
              + '; '.join(f'{c} ({why})' for c, why in doc['unread'].items()), '']
    if doc['acknowledged']:
        L += ['Known and accepted, exactly as stated:', '']
        L += [f"- {a['alarm']} ({a['why']})" for a in doc['acknowledged']] + ['']
    L += ['Rules: `' + doc['rules_version'] + '`, set out at the top of `scripts/live_report.py`. '
          f"{read} public cities read, from answers pulled {times[0]} to {times[-1]}. "
          f"Notes by hand, if any: `{doc['name']}.notes.md`.", '',
          '## Labels the AI placed', '',
          '| City | Type | Live | Expected | Same pixel twice | Too close |', '|---|---|---|---|---|---|']
    for r in doc['placed']:
        exp = 'no baseline' if r['expected'] is None else r['expected']
        L.append(f"| {r['city']} | {r['type']} | {r['live']} | {exp} | {r['exact']} | {r['near']} |")
    for when, title in (('before', "Human votes cast before the AI's"),
                        ('after', "Human votes cast after the AI's (may be influenced by it)")):
        L += ['', f"## The AI's Agree votes: {title}", '', doc['overlap_caveat'], '',
              '| Type | Where | People agree | Voters | For contrast: AI was Unsure | Reading |',
              '|---|---|---|---|---|---|']
        for r in doc['votes']:
            if r['when'] == when:
                reading = ('too few' if r['alarm'] is None else
                           f"ALARM, below {AGREE_FLOOR}" if r['alarm'] else 'no alarm')
                L.append(f"| {r['type']} | {r['place']} | {pct(r['agree'], r['votes'])} "
                         f"| {r['voters']} | {pct(r['unsure_agree'], r['unsure_votes'])} | {reading} |")
    L += ['', '"All cities" also counts cities where the AI was only ever Unsure, which have no row.',
          'Votes on labels the AI placed itself are left out.',
          '', f"## AI votes cast since {VOTES_SINCE:%Y-%m-%d}", '', '| Type | Agree | Unsure | Disagree |',
          '|---|---|---|---|']
    for ty, c in sorted(doc['cast'].items()):
        L.append(f"| {ty} | {c.get('Agree', 0)} | {c.get('Unsure', 0)} | {c.get('Disagree', 0)} |")
    L += ['', "People's votes are not ground truth: volunteers lean towards Agree, and which labels "
          'they see is not random. "No alarm" means no evidence of a problem.', '']
    return '\n'.join(L)


def build(placed, votes, cast, baseline, name, *, public, dropped=None, unread=None, acks=(),
          answers=None):
    """The report document. `placed`: {city: AI label rows}, of every city read; `baseline`: {city:
    {type: count}}; `public`: every public city; `dropped`: training labels left out, None if no lists
    were given; `unread`: {city: why not}; `acks`: accepted states; `answers`: from the manifest."""
    rows, alarms, missing = [], [], set(public) - set(placed)
    for city in sorted((set(placed) | set(baseline)) - missing):
        expected = baseline.get(city, {})
        if city not in placed:
            alarms.append(f'count: {city} is not a public city, expected {sum(expected.values())}')
            continue
        ids, pairs = collections.defaultdict(list), duplicate_pairs(placed[city])
        for r in placed[city]:
            ids[r['label_type']].append(r['label_id'])
        for ty in sorted(set(ids) | set(expected)):
            live, exp = len(ids[ty]), expected.get(ty)
            exact, near, unplaced = (pairs[ty, k] for k in ('exact', 'near', 'unplaced'))
            rows.append({'city': city, 'type': ty, 'live': live, 'expected': exp, 'exact': len(exact),
                         'near': len(near), 'unplaced': len(unplaced)})
            if count_alarm(live, exp):
                alarms.append(f'count: {city} {ty} has {live} live, expected '
                              f'{"none on record" if exp is None else exp} {digest(ids[ty])}')
            if exact or near:
                alarms.append(f'duplicate: {city} {ty} has {len(exact)} pair(s) on the same pixel and '
                              f'{len(near)} closer than one detector pass can give '
                              f'{digest({i for pair in exact + near for i in pair})}')
            if unplaced:
                alarms.append(f'unplaced: {city} {ty} has {len(unplaced)} label(s) without a usable '
                              'pano, pixel or size, not checked for duplicates '
                              f'{digest(i for i, in unplaced)}')
    vrows = vote_rows(votes)
    for r in vrows:
        if r['alarm']:
            alarms.append(f"votes: {r['type']}, {r['place']}: people agree with "
                          f"{pct(r['agree'], r['votes'])} of the AI's Agrees (votes {r['when']} "
                          f"the AI's), below {AGREE_FLOOR}. Look at the votes; this is not grounds "
                          'for switching the type off')
    known = [a for a in acks if a['alarm'] in alarms]
    accepted = {a['alarm'] for a in known}
    for a in acks:   # a state is gone only if the city it names, or every city, was looked at
        place = re.match(r'(?:votes: \w+, |\w+: )(all cities|[^ :]+)', a['alarm'])
        if a not in known and not (place and (place[1] in missing or missing and place[1] == 'all cities')):
            alarms.append(f"acknowledged, but no longer so: {a['alarm']}")
    types = collections.defaultdict(dict)
    for (ty, vote), n in cast.items():
        types[ty][vote] = n
    caveat = OVERLAP_CAVEAT[dropped is not None]
    if dropped is not None:
        caveat += (f' {dropped} labels were left out'
                   + ('.' if dropped else ': CHECK that the lists match these cities.'))
    return {'name': name, 'date': name[:10], 'rules_version': RULES_VERSION,
            'cities_read': len(placed), 'public': len(public),
            'alarms': [a for a in alarms if a not in accepted], 'acknowledged': known,
            'unread': unread or {}, 'placed': rows, 'votes': vrows, 'cast': dict(types),
            'overlap_caveat': caveat, 'answers': answers or {}}


def read_baseline(path):
    """({city: {type: count}}, acknowledged states) from the hand-written file, checked."""
    if path is None:
        return {}, []
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    expected, acks = d['expected'], d.get('acknowledged', [])
    bad = [f'{c} {ty}' for c, t in expected.items() for ty, n in t.items() if type(n) is not int or n < 0]
    bad += [str(a) for a in acks if set(a) != {'alarm', 'why'}]
    if bad:
        raise ValueError(f'{path}: not a count, or not alarm/why: {bad}')
    return expected, acks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--baseline', help='expected live counts and accepted states (JSON, by hand)')
    ap.add_argument('--training-lists', help='folder of <type>/split.csv with a label_uid column')
    ap.add_argument('--cities', help='comma list of city ids (default: every public city)')
    ap.add_argument('--out', required=True, help='folder for the report')
    ap.add_argument('--pause', type=float, default=1.5, help='seconds after each request')
    a = ap.parse_args(argv)
    trained = training_uids(a.training_lists) if a.training_lists else frozenset()
    baseline, acks = read_baseline(a.baseline)
    today = datetime.now(timezone.utc).date().isoformat()
    out = Path(a.out)
    answers = Answers(out / 'raw' / today, a.pause)
    urls = public = answers.read(CITIES_URL, public_cities)
    if a.cities:
        wanted = a.cities.split(',')
        if set(wanted) - set(urls):
            raise SystemExit(f'not public cities: {sorted(set(wanted) - set(urls))}')
        urls = {c: urls[c] for c in wanted}
    placed, votes, cast, dropped, unread = {}, [], collections.Counter(), 0, {}
    failed = 0   # cities in a row
    for city, url in sorted(urls.items()):
        asked = answers.asked
        try:
            rows = answers.read(f'{url}/v3/api/rawLabels?labelSource=ai&filetype=csv&utm_source=team',
                                csv_labels)
            rows_v = [v for ty in VOTE_TYPES   # the server filters on the type the label has now
                      for v in answers.read(f'{url}/v3/api/validations?labelType={ty}&filetype=csv'
                                            '&utm_source=team', csv_votes)]
            got, c, d = city_votes(city, rows_v, trained, {r['label_id'] for r in rows})
        except Exception as e:   # one city's failure must be reported, not end the report
            # A misread row can put a user id in the message, and the report goes into git.
            why = re.sub(r'[0-9a-f]{8}-[0-9a-f-]{27}', '<id>', f'{type(e).__name__}: {e}',
                         flags=re.IGNORECASE)
            unread[city] = why
            print(f'{city}: NOT READ, {why}', file=sys.stderr, flush=True)
            if answers.asked > asked:
                failed += 1
                answers.stopped = failed >= STOP_AFTER
                if not answers.stopped:
                    time.sleep(FAIL_PAUSE * 2 ** (failed - 1))
            continue
        if answers.asked > asked:
            failed = 0
        placed[city] = rows
        votes += got
        cast += c
        dropped += d
        print(f'{city}: {len(rows)} AI labels, {sum(c.values())} AI votes, {d} left out as '
              f'training data', file=sys.stderr, flush=True)
    if answers.stopped:
        print(f'Stopped after {STOP_AFTER} failures in a row. Run again later for the rest; --cities '
              'reaches cities behind ones that stay down.', file=sys.stderr)
    name, n = today, 1
    while (out / f'{name}.md').exists() or (answers.folder / f'{name}.json').exists():
        n += 1
        name = f'{today}-{n}'
    doc = build(placed, votes, cast, baseline, name, public=public, unread=unread, acks=acks,
                dropped=dropped if trained else None, answers=answers.used)
    with open(answers.folder / f'{name}.json', 'x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(doc, indent=1) + '\n')
    with open(out / f'{name}.md', 'x', encoding='utf-8', newline='\n') as f:
        f.write(markdown(doc))
    print('\n'.join([f'{out / name}.md', *headline(doc), *doc['alarms']]))
    return 10 * bool(doc['alarms']) + 20 * bool(unread)


if __name__ == '__main__':
    sys.exit(main())
