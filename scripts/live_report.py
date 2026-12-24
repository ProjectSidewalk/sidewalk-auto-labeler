"""Standing read-only report on what Project Sidewalk serves: are the AI's labels all there, once
each, and do people agree with the AI's Agree votes?

Two questions, public cities only, GET requests to the public API only:

1. **Labels the AI placed** (`/v3/api/rawLabels?labelSource=ai`). Per city and type: the live count
   against a hand-written baseline, and pairs too close to come from one detector pass.
2. **The AI validator's Agree votes on people's labels** (`/v3/api/validations`). Per type and city:
   how often the human votes cast BEFORE the AI's vote say Agree too. Later votes may have been
   made by someone who saw the AI's, so they are shown and tested apart. "Before" means before
   the earliest AI vote the export shows on that label, of any date; an earlier AI vote that a
   re-vote overwrote on the server cannot be seen. A vote counts under the type it was cast on, not
   the type the label has now. The export includes votes on labels deleted since, and does not mark
   them. Left out: labels the AI placed, and the validator's own training lists (`--training-lists`).

Alarm rules. Changing one means a new RULES_VERSION and a sentence here. v1 was fixed before the
first run on real data (2026-12-24). v2 (review, same day): "before" is before the EARLIEST AI vote;
a `votes` row must hold MIN_VOTES without its busiest voter; a count of 0 on one side only always
alarms; a report never sets its own expectation. **v3** (review 1 of PR 259, no new data read): votes
count under the type voted on; a `votes` alarm must survive leaving out ANY one voter, where v2 left
out only the busiest; duplicates are found across a person's retyping; `unplaced` and `short` are new;
known states can be acknowledged.

- `count`: the live count is off the baseline by more than COUNT_SLACK or COUNT_SLACK_SHARE of
  it, whichever is larger (people do delete and retype a few). AI labels with no baseline are an
  alarm too. The baseline is changed only by hand, after a send or once an alarm is settled.
- `duplicate`: any pair on one pano closer than the detector's own peak spacing. One forward pass
  cannot produce it, so the pano was sent twice (or by two inference runs). Types with a detector
  of their own are not compared with each other. Pairs that are only that close across the 0/360
  seam raise no alarm: a run with `--border keep` can produce them.
- `unplaced`: AI labels without a usable pano id, pixel or pano size, so not checked for duplicates.
- `short`: a city serves fewer validations than an earlier day's kept answers held. Votes are not
  deleted, so the answer was probably cut off. A clean cut in a city's FIRST pull cannot be seen.
- `votes`: people agree with the AI significantly less often than AGREE_FLOOR, the accuracy the
  website asks for before the AI may vote, whichever one voter is left out. It asks for a look at
  the votes; it is not grounds for switching a type off. The test allows for voters who differ
  (VOTER_ICC) and for the number of rows tested, so that a report on data that is really at the
  floor raises a false `votes` alarm at most FAMILY_ALPHA of the time. Under MIN_VOTES votes (also
  without the busiest voter) or MIN_VOTERS people a row reads `too few`, which is not a pass.

`acknowledged` in the baseline file lists known, accepted states by their exact alarm text. They are
shown apart and do not count as alarms; a changed number, or a state that is gone, alarms again.

How sharp `votes` is (2,000 simulated reports, ten cities, 93 votes by 12 uneven voters each): with
every city at the floor, 1 of the 2,000 raised it; one city really at 0.75 is caught 11% of the time (22%
under v2), at 0.80 3% (8%). That is the price of no one voter being able to raise it. It catches
large, well-voted faults and misses the rest, so read the table, not only the alarms.

People's votes are not ground truth: volunteers lean towards Agree, and which labels they see is
not random. A row without an alarm means "no evidence of a problem", nothing more.

Files, dates in UTC. Nothing is ever overwritten: a second report on a day is `<date>-2`.

- `<out>/<date>.md`: the report, for git. It holds no user id. Notes by hand go in `<date>.notes.md`,
  which this script never writes.
- `<out>/raw/<date>/`: every answer as served, a manifest, and the report as JSON. The answers hold
  user ids, so the folder ignores itself in git. A later run that day reads them instead of asking
  again, so it only fills in what is missing. `--raw` names another folder: a new one to ask afresh,
  an old one to recompute.

Usage:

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
PEAK_SPACING = PEAK_MIN_DISTANCE - 0.5   # rounding to pixels moves a pair 0.25 cell closer at most
                               # on a 4096 px pano. Sub-cell decoding (not live) would need 8.5.
AGREE_FLOOR = 0.92             # SidewalkWebpage conf ai-validation-min-accuracy (every city)
VOTER_ICC = 0.10               # assumed: how alike one person's votes are, beyond the average
FAMILY_ALPHA = 0.05
MIN_VOTES, MIN_VOTERS = 20, 5
VOTES_SINCE = '2026-10-28T00:00:00-07:00'   # the first day with votes by the round-3 validators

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
    if not (r['pano_id'] and w > 0 and h > 0 and math.isfinite(x + y + w + h)):
        return None
    return x / w * PEAK_HEATMAP_SHAPE[1], y / h * PEAK_HEATMAP_SHAPE[0]


def duplicate_pairs(labels):
    """Counter of (type, kind) over AI label pairs on one pano; kind is exact, near (leaves out the
    exact ones), seam, or unplaced (labels, not pairs). A type no detector places was retyped by a
    person, so it is compared with every type; the pair counts under the first of the two names.

    Example: a CurbRamp and a NoCurbRamp at one pixel of one pano -> {('CurbRamp', 'exact'): 1}.
    """
    out, panos = collections.Counter(), collections.defaultdict(list)
    for r in labels:
        cell = _cell(r)
        if cell is None:
            out[r['label_type'], 'unplaced'] += 1
        else:
            panos[r['pano_id']].append((r['label_type'], *cell))
    for pts in panos.values():
        for i, (ty, x, y) in enumerate(pts):
            for other, u, v in pts[:i]:
                dx, dy = abs(x - u), abs(y - v)
                if dy >= PEAK_SPACING or (ty != other and ty in SPECS and other in SPECS):
                    continue
                if dx == dy == 0:
                    out[min(ty, other), 'exact'] += 1
                elif dx < PEAK_SPACING:
                    out[min(ty, other), 'near'] += 1
                elif PEAK_HEATMAP_SHAPE[1] - dx < PEAK_SPACING:
                    out[min(ty, other), 'seam'] += 1
    return out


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
    """The largest low_agreement_p over leaving out nobody and each voter in turn, so that no one
    person, however busy or contrary, can raise an alarm alone."""
    rest = [list(per_voter)]
    for c in set(per_voter):
        rest.append(list(per_voter))
        rest[-1].remove(c)
    return max(low_agreement_p(r) for r in rest)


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
        top = max(v for _, v in per)
        testable = len(per) >= MIN_VOTERS and n - top >= MIN_VOTES
        rows.append({'when': when, 'type': ty, 'place': place, 'agree': agree, 'votes': n,
                     'voters': len(voters), 'top_voter_share': top / n,
                     'unsure_agree': sum(c[0] for c in un), 'unsure_votes': sum(c[1] for c in un),
                     'p': worst_p(per) if testable else None})
    m = sum(r['p'] is not None for r in rows)
    for r in rows:
        r['alarm'] = None if r['p'] is None else r['p'] < FAMILY_ALPHA / m
    return rows


def city_votes(city, rows, trained=frozenset(), placed=frozenset(), since=VOTES_SINCE):
    """(votes for vote_rows, Counter of AI votes by type, number of labels left out as training
    data) from one city's /validations rows. The AI's latest vote on a label counts. `placed`: ids of
    the labels the AI placed itself, left out."""
    since = datetime.fromisoformat(since)
    by_label, first = collections.defaultdict(list), {}
    for v in rows:
        lid, at = v['label_id'], datetime.fromisoformat(v['end_timestamp'])
        if lid in placed:
            continue
        by_label[lid, v['validated_label_type']].append((at, v))
        if v['validator_type'] == 'AI':   # a person may have seen ANY earlier AI vote on the label
            first[lid] = min(at, first.get(lid, at))
    out, cast, dropped = [], collections.Counter(), set()
    for (lid, ty), vs in by_label.items():
        ai = [(at, v['validation_result']) for at, v in vs if v['validator_type'] == 'AI' and at >= since]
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
    if not url.startswith('https://'):
        raise ValueError(f'not an https address: {url}')
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:   # noqa: S310 (https, from the city list)
        return r.read()


class Answers:
    """One day's answers, kept as served in `folder`: <sha256>.gz files and manifest.json, which maps
    each url to its file, row count and time. An answer already there is not asked for again."""

    def __init__(self, folder, pause):
        self.folder, self.pause, self.stopped = Path(folder), pause, False
        self.asked, self.used, self.earlier = 0, {}, collections.Counter()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / '.gitignore').write_text('*\n', encoding='utf-8')   # they hold user ids
        path = self.folder / 'manifest.json'
        self.held = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        for p in self.folder.parent.glob('*/manifest.json'):
            if p != path:
                for url, m in json.loads(p.read_text(encoding='utf-8')).items():
                    self.earlier[url] = max(self.earlier[url], m['rows'])

    def _write(self, name, body):
        tmp = self.folder / (name + '.tmp')
        tmp.write_bytes(body)
        tmp.replace(self.folder / name)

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
            m = {'sha256': hashlib.sha256(body).hexdigest(), 'rows': len(rows),
                 'pulled_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}
            self._write(m['sha256'] + '.gz', gzip.compress(body))
            self.held[url] = m
            self._write('manifest.json', json.dumps(self.held, indent=1).encode())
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


def public_cities(text):
    """{city id: address} of the public cities."""
    d = json.loads(text)
    out = {c['city_id']: c['url'].rstrip('/') for c in (d['cities'] if isinstance(d, dict) else d)
           if c['visibility'] == 'public'}
    if not out:
        raise ValueError('the city list names no public city')
    return out


LABEL_FIELDS = ('label_id', 'pano_id', 'label_type', 'pano_x', 'pano_y', 'pano_width', 'pano_height')
VOTE_FIELDS = ('label_id', 'validated_label_type', 'validation_result', 'user_id', 'validator_type',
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


def headline(doc):
    """How much was read and what it showed: a gap must never read as good news."""
    read, n = doc['cities_read'], len(doc['alarms'])
    gap = f"INCOMPLETE: {read} of {doc['public']} public cities read. " if read < doc['public'] else ''
    if n:
        return f'{gap}{n} alarm(s).'
    return gap + ('No alarms in what was read.' if read else 'This says nothing about the AI.')


def markdown(doc):
    """The report. Every table of AI-vs-people numbers carries the training-overlap sentence."""
    alarms, read = doc['alarms'], doc['cities_read']
    L = [f"# Live AI report, {doc['date']}", '',
         f'**{headline(doc)}**', '']
    L += [f'- {a}' for a in alarms] + ([''] if alarms else [])
    if doc['unread']:
        L += ['**Not read, so not covered:** '
              + '; '.join(f'{c} ({why})' for c, why in doc['unread'].items()), '']
    if doc['acknowledged']:
        L += ['Known and accepted, at exactly these numbers:', '']
        L += [f"- {a['alarm']} ({a['why']})" for a in doc['acknowledged']] + ['']
    L += ['Rules: `' + doc['rules_version'] + '`, set out at the top of `scripts/live_report.py`. '
          f"{read} public cities read{doc['when']}. Notes by hand, if any: `{doc['name']}.notes.md`.", '',
          '## Labels the AI placed', '',
          '| City | Type | Live | Expected | Same pixel twice | Too close | Close across the seam |',
          '|---|---|---|---|---|---|---|']
    for r in doc['placed']:
        exp = 'no baseline' if r['expected'] is None else r['expected']
        L.append(f"| {r['city']} | {r['type']} | {r['live']} | {exp} | {r['exact']} | {r['near']} "
                 f"| {r['seam']} |")
    blind = [f"{r['unplaced']} in {r['city']} ({r['type']})" for r in doc['placed'] if r['unplaced']]
    if blind:
        L += ['', '**Not checked for duplicates (no usable pano, pixel or size):** ' + '; '.join(blind)]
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
    L += ['', '"All cities" also counts cities where the AI was only ever Unsure, which have no row.',
          'Votes on labels the AI placed itself are left out.',
          '', f"## AI votes cast since {VOTES_SINCE[:10]}", '', '| Type | Agree | Unsure | Disagree |',
          '|---|---|---|---|']
    for ty, c in sorted(doc['cast'].items()):
        L.append(f"| {ty} | {c.get('Agree', 0)} | {c.get('Unsure', 0)} | {c.get('Disagree', 0)} |")
    L += ['', "People's votes are not ground truth: volunteers lean towards Agree, and which labels "
          'they see is not random. "No alarm" means no evidence of a problem.', '']
    return '\n'.join(L)


def build(placed, votes, cast, baseline, name, *, removed, read, dropped=0, unread=None,
          public=None, acks=(), short=()):
    """The report document. `placed`: {city: AI label rows}; `baseline`: {city: {type: count}};
    `read`: the cities whose answers were read; `unread`: {city: why not}; `public`: how many public
    cities there are; `acks`: accepted states; `short`: alarms from the pull."""
    rows, alarms, unread = [], list(short), dict(unread or {})
    for city in sorted((set(read) | set(baseline)) - set(unread)):
        expected = baseline.get(city, {})
        if city not in read:
            alarms.append(f'count: {city} is not a public city, expected {sum(expected.values())}')
            continue
        live = collections.Counter(r['label_type'] for r in placed.get(city, ()))
        pairs = duplicate_pairs(placed.get(city, ()))
        for ty in sorted(set(live) | set(expected)):
            exp = expected.get(ty)
            r = {'city': city, 'type': ty, 'live': live[ty], 'expected': exp,
                 **{k: pairs[ty, k] for k in ('exact', 'near', 'seam', 'unplaced')}}
            rows.append(r)
            if count_alarm(live[ty], exp):
                alarms.append(f'count: {city} {ty} has {live[ty]} live, expected '
                              f'{"none on record" if exp is None else exp}')
            if r['exact'] + r['near']:
                alarms.append(f"duplicate: {city} {ty} has {r['exact']} pair(s) on the same pixel and "
                              f"{r['near']} closer than one detector pass can give")
            if r['unplaced']:
                alarms.append(f"unplaced: {city} {ty} has {r['unplaced']} label(s) without a usable "
                              'pano, pixel or size, not checked for duplicates')
    vrows = vote_rows(votes)
    for r in vrows:
        if r['alarm']:
            alarms.append(f"votes: {r['type']}, {r['place']}: people agree with "
                          f"{pct(r['agree'], r['votes'])} of the AI's Agrees (votes {r['when']} "
                          f"the AI's), below {AGREE_FLOOR}. Look at the votes; this is not grounds "
                          'for switching the type off')
    known = [a for a in acks if a['alarm'] in alarms]
    gone = [f"acknowledged, but no longer so: {a['alarm']}" for a in acks
            if a not in known and a['city'] in read]
    types = collections.defaultdict(dict)
    for (ty, vote), n in cast.items():
        types[ty][vote] = n
    return {'name': name, 'date': name[:10], 'rules_version': RULES_VERSION,
            'cities_read': len(read), 'public': len(read) if public is None else public, 'when': '',
            'alarms': [a for a in alarms if a not in [k['alarm'] for k in known]] + gone,
            'acknowledged': known, 'unread': unread, 'placed': rows, 'votes': vrows,
            'cast': dict(types), 'training_labels_left_out': dropped,
            'overlap_caveat': OVERLAP_CAVEAT[removed] + (
                f' {dropped} labels were left out'
                + ('.' if dropped else ': CHECK that the lists match these cities.') if removed else '')}


def read_baseline(path):
    """({city: {type: count}}, acknowledged states) from the hand-written file, checked."""
    if path is None:
        return {}, []
    d = json.loads(Path(path).read_text(encoding='utf-8'))
    expected, acks = d['expected'], d.get('acknowledged', [])
    bad = [f'{c} {ty}' for c, t in expected.items() for ty, n in t.items() if type(n) is not int]
    bad += [str(a) for a in acks if set(a) != {'city', 'alarm', 'why'}]
    if bad:
        raise ValueError(f'{path}: not a whole number, or not city/alarm/why: {bad}')
    return expected, acks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--baseline', help='expected live counts and accepted states (JSON, by hand)')
    ap.add_argument('--training-lists', help='folder of <type>/split.csv with a label_uid column')
    ap.add_argument('--cities', help='comma list of city ids (default: every public city)')
    ap.add_argument('--out', required=True, help='folder for the report')
    ap.add_argument('--raw', help='folder of kept answers (default: <out>/raw/<date>)')
    ap.add_argument('--pause', type=float, default=1.5, help='seconds after each request')
    a = ap.parse_args(argv)
    trained = training_uids(a.training_lists) if a.training_lists else frozenset()
    baseline, acks = read_baseline(a.baseline)
    today = datetime.now(timezone.utc).date().isoformat()
    out = Path(a.out)
    answers = Answers(a.raw or out / 'raw' / today, a.pause)
    urls = answers.read(CITIES_URL, public_cities)
    public = len(urls)
    if a.cities:
        wanted = a.cities.split(',')
        if set(wanted) - set(urls):
            raise SystemExit(f'not public cities: {sorted(set(wanted) - set(urls))}')
        urls = {c: urls[c] for c in wanted}
        baseline = {c: t for c, t in baseline.items() if c in urls}
    placed, votes, cast, dropped, unread, short = {}, [], collections.Counter(), 0, {}, []
    failed = 0   # cities in a row
    for city, url in sorted(urls.items()):
        asked = answers.asked
        try:
            rows = answers.read(f'{url}/v3/api/rawLabels?labelSource=ai&filetype=csv&utm_source=team',
                                lambda text: csv_rows(text, LABEL_FIELDS))
            vote_urls = [f'{url}/v3/api/validations?labelType={ty}&filetype=csv&utm_source=team'
                         for ty in VOTE_TYPES]   # filters on the type the label has now
            rows_v = [v for u in vote_urls
                      for v in answers.read(u, lambda text: csv_rows(text, VOTE_FIELDS))]
            got, c, d = city_votes(city, rows_v, trained, {r['label_id'] for r in rows})
        except Exception as e:   # one city's failure must be reported, not end the report
            # A misread row can put a user id in the message, and the report goes into git.
            why = re.sub(r'[0-9a-f]{8}-[0-9a-f-]{27}', '<id>', f'{type(e).__name__}: {e}')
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
        most = sum(answers.earlier[u] for u in vote_urls)
        if count_alarm(min(len(rows_v), most), most):   # more votes than before is no fault
            short.append(f'short: {city} served {len(rows_v)} validations, {most} on an earlier day')
        print(f'{city}: {len(rows)} AI labels, {sum(c.values())} AI votes, {d} left out as '
              f'training data', file=sys.stderr, flush=True)
    if answers.stopped:
        print(f'Stopped asking after {STOP_AFTER} failures in a row. Run again later: it asks only for '
              'what is missing. --cities reaches cities behind ones that stay down.', file=sys.stderr)
    name, n = today, 1
    while (out / f'{name}.md').exists() or (answers.folder / f'{name}.json').exists():
        n += 1
        name = f'{today}-{n}'
    doc = build(placed, votes, cast, baseline, name, removed=bool(trained), read=set(placed),
                dropped=dropped, unread=unread, public=public, acks=acks, short=short)
    times = sorted(m['pulled_at'] for m in answers.used.values())
    doc['when'] = f', from answers pulled {times[0]} to {times[-1]}'
    doc['answers'] = answers.used
    with open(answers.folder / f'{name}.json', 'x', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(doc, indent=1) + '\n')
    with open(out / f'{name}.md', 'x', encoding='utf-8', newline='\n') as f:
        f.write(markdown(doc))
    print('\n'.join([f'{out / name}.md', headline(doc), *doc['alarms']]))
    return 10 * bool(doc['alarms']) + 20 * bool(unread)


if __name__ == '__main__':
    sys.exit(main())
