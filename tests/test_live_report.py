"""live_report's alarm rules: every planted fault is found, clean data stays quiet. Offline."""
import collections
import json
import os
import random
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip('numpy')
import live_report as lr


ROOT = Path(__file__).resolve().parents[1]


def label(pano, x, y, ty='CurbRamp'):
    return {'label_id': f'{pano}/{ty}/{x}/{y}', 'pano_id': pano, 'label_type': ty, 'pano_x': x, 'pano_y': y,
            'pano_width': 1024, 'pano_height': 512}


def voters(rng, rate, sizes, icc=lr.VOTER_ICC):
    """[(agrees, votes)] with voters whose own rates differ around `rate`."""
    s = 1 / icc - 1
    out = []
    for n in sizes:
        p = rng.betavariate(rate * s, (1 - rate) * s)
        out.append((sum(rng.random() < p for _ in range(n)), n))
    return out


def as_votes(per_voter, city='c', ty='Obstacle', ai='Agree', when='before'):
    return [(city, ty, ai, when, f'{city}-v{i}', j < k) for i, (k, n) in enumerate(per_voter)
            for j in range(n)]


def report(placed, baseline, votes=(), public=None, **kw):
    kw = {'dropped': 1, 'answers': {'u': {'pulled_at': 'T1'}}, **kw}
    return lr.build(placed, votes, collections.Counter(), baseline, '2026-01-01',
                    public=placed if public is None else public, **kw)


def pairs(labels):
    return {k: len(ids) for k, ids in lr.duplicate_pairs(labels).items()}


def test_duplicates_are_told_apart():
    labels = [label('P', 100, 200), label('P', 100, 200),     # sent twice
              label('Q', 100, 200), label('Q', 105, 203),     # two inference runs
              label('R', 2, 200), label('R', 1021, 200),      # across the seam: not looked for
              label('S', 100, 200), label('S', 111, 200),     # the detector's own spacing
              label('C', 100, 100), label('C', 100, 200),     # one column, far apart
              label('T', 100, 200), label('T', 100, 200, 'Crosswalk')]   # two detectors
    assert pairs(labels) == {('CurbRamp', k): 1 for k in ('exact', 'near')}
    # The detector keeps a pair 10 cells apart and never one at 9, along either axis.
    for dx, dy in ((9, 0), (0, 9), (9, 9)):
        assert pairs([label('P', 100, 200), label('P', 100 + dx, 200 + dy)]) == {
            ('CurbRamp', 'near'): 1}
    for dx, dy in ((10, 0), (0, 10)):
        assert not pairs([label('P', 100, 200), label('P', 100 + dx, 200 + dy)])
    # One copy retyped by a person is still a double, the same one in either order.
    retyped = [label('P', 5, 5, 'NoCurbRamp'), label('P', 5, 5)]
    both = [report({'x': r}, {'x': {'CurbRamp': 1, 'NoCurbRamp': 1}})['alarms']
            for r in (retyped, retyped[::-1])]
    assert pairs(retyped) == pairs(retyped[::-1]) == {('CurbRamp', 'exact'): 1}
    assert both[0] == both[1] and len(both[0]) == 1 and lr.digest(r['label_id'] for r in retyped) in both[0][0]


@pytest.mark.parametrize('bad', [{'pano_id': ''}, {'pano_x': ''}, {'pano_y': 'nan'},
                                 {'pano_width': '0'}, {'pano_height': ''}, {'pano_x': '-1'},
                                 {'pano_x': '1025'}, {'pano_y': '513'}, {'pano_width': 'inf'}])
def test_labels_that_cannot_be_placed_are_an_alarm_not_a_pair(bad):
    doc = report({'x': [{**label('P', 1, 1), **bad}] * 2}, {'x': {'CurbRamp': 2}})
    assert len(doc['alarms']) == 1 and doc['alarms'][0].startswith('unplaced: x CurbRamp has 2')
    assert doc['alarms'][0] in lr.markdown(doc)


def test_planted_label_faults_raise_alarms_and_a_clean_city_does_not():
    clean = [label(f'P{i}', 100, 200) for i in range(3000)]
    base = {'x': {'CurbRamp': 3000}}
    assert report({'x': clean}, base)['alarms'] == []
    assert report({'x': clean[:2985]}, base)['alarms'] == []                 # a few removed by hand
    assert 'count' in report({'x': clean[:2984]}, base)['alarms'][0]         # more than 0.5%
    assert 'count' in report({'x': clean + [label('N', 1, 1)] * 16}, base)['alarms'][0]
    assert 'count' in report({'x': []}, base)['alarms'][0]                   # all of them
    assert 'none on record' in report({'x': clean}, {})['alarms'][0]         # nobody recorded it
    # Each kind of pair is an alarm by itself.
    for x, alarms in ((100, 1), (105, 1), (111, 0)):
        got = report({'x': clean + [label('P0', x, 200)]}, base)['alarms']
        assert len(got) == alarms and all('duplicate' in a for a in got)
    # The slack never covers labels where none are expected, nor a city that lost them all.
    assert 'count' in report({'x': clean[:3]}, {'x': {'CurbRamp': 0}})['alarms'][0]
    assert 'count' in report({'x': []}, {'x': {'CurbRamp': 8}})['alarms'][0]
    assert report({'x': clean[:6]}, {'x': {'CurbRamp': 8}})['alarms'] == []
    # A city that could not be read is not a city that lost its labels...
    doc = report({}, base, unread={'x': 'timeout'}, public='x')
    assert doc['alarms'] == [] and 'x (timeout)' in lr.markdown(doc)
    assert 'No alarms' not in lr.markdown(doc) and 'says nothing' in lr.markdown(doc)
    # ...but one that is no longer public is worth a look.
    assert 'not a public city' in report({}, base)['alarms'][0]


def test_an_accepted_state_is_quiet_for_exactly_its_labels():
    twice, base = [label('P', 1, 1), {**label('P', 1, 1), 'label_id': '2'}], {'x': {'CurbRamp': 2}}
    alarm, = report({'x': twice}, base)['alarms']
    ack = [{'alarm': alarm, 'why': 'issue 1'}]
    for same in (twice, twice[::-1]):                               # in whatever order they are served
        doc = report({'x': same}, base, acks=ack)
        assert doc['alarms'] == [] and doc['acknowledged'] == ack
    text = lr.markdown(doc)
    assert alarm in text and 'issue 1' in text
    # Another number, or as many other labels, alarms; and the old state is said to be gone.
    other = [{**r, 'label_id': r['label_id'] + 'b', 'pano_id': 'Q'} for r in twice]
    near = [twice[0], label('P', 4, 1)]
    for labels in (twice + [{**twice[0], 'label_id': '3'}], other, near):
        new, gone = report({'x': labels}, base, acks=ack)['alarms']
        assert new.startswith('duplicate: x') and gone == f'acknowledged, but no longer so: {alarm}'
    assert 'no longer so' in report({'x': twice[:1]}, {'x': {'CurbRamp': 1}}, acks=ack)['alarms'][0]
    # Nothing is known about a city that was not read, but a misspelled one is found out.
    assert report({}, {}, acks=ack, public='x')['alarms'] == []
    typo = [{'alarm': alarm.replace(' x ', ' y '), 'why': ''}]
    assert len(report({'x': twice}, base, acks=ack + typo)['alarms']) == 1
    # The same for the other label alarms, and for a votes alarm over all cities.
    one, two, both, turned = (report({'x': r}, {})['alarms'][0]
                              for r in (twice[:1], twice[1:], twice, twice[::-1]))
    assert one != two and both == turned and both.startswith('count')
    close, close2 = (report({'x': [label('P', 1, 1), {**label('P', 4, 1), 'label_id': i}]}, base)['alarms']
                     for i in '34')
    assert close != close2 and close[0].startswith('duplicate')
    lost, lost2 = (report({'x': [{**r, 'pano_x': ''}]}, {'x': {'CurbRamp': 1}})['alarms'] for r in twice)
    assert lost != lost2 and lost[0].startswith('unplaced')
    everywhere = [{'alarm': 'votes: Obstacle, all cities: people agree with 1/9', 'why': ''}]
    assert report({'x': []}, {}, acks=everywhere, public='xy')['alarms'] == []
    assert len(report({'x': []}, {}, acks=everywhere)['alarms']) == 1


def test_the_committed_baseline_reads_and_a_bad_one_is_refused(tmp_path):
    expected, acks = lr.read_baseline(ROOT / 'docs/live-report/baseline.json')
    assert set(expected) == {'richmond-va', 'laurens-ia', 'juneau-ak', 'vancouver-wa'}
    assert [a['alarm'].split(' [labels ')[0] for a in acks] == [
        'duplicate: vancouver-wa CurbRamp has 1357 pair(s) on the same pixel and 0 closer than one '
        'detector pass can give', 'count: juneau-ak NoCurbRamp has 6 live, expected none on record']
    for text in ('{"expected": {"a": {"CurbRamp": "1"}}}', '{"expected": {"a": {"CurbRamp": -5}}}',
                 '{"expected": {"a": {"CurbRamp": true}}}',
                 '{"expected": {}, "acknowledged": [{"alarm": "a"}]}'):
        (tmp_path / 'b.json').write_text(text)
        with pytest.raises(ValueError):
            lr.read_baseline(tmp_path / 'b.json')


def test_low_agreement_is_found_and_one_loud_voter_is_not_enough():
    rng = random.Random(0)
    found = sum(any(r['alarm'] for r in lr.vote_rows(as_votes(voters(rng, .70, [6] * 25))))
                for _ in range(100))
    assert found >= 90
    many = as_votes([(5, 5)] * 6 + [(30, 100)])
    assert not any(r['alarm'] for r in lr.vote_rows(many))
    lone = lr.vote_rows(as_votes([(1, 50)] + [(0, 1)] * 4))     # 54 votes, 4 without the busiest
    assert [r['alarm'] for r in lone] == [None, None]
    # Too few to test is neither an alarm nor a pass: 4 people; 19 votes; 19 without the busiest.
    for per, reading in (([(0, 40)] * 4, None), ([(0, 1)] * 19, None), ([(0, 1)] * 20 + [(0, 2)], True),
                         ([(0, 1)] * 19 + [(0, 9)], None)):
        assert [r['alarm'] for r in lr.vote_rows(as_votes(per))] == [reading] * 2
    # One contrary person cannot raise it, even when someone who agrees is busier (review 1, G1).
    one = lr.vote_rows(as_votes([(5, 5)] * 4 + [(0, 60), (61, 61)]))
    assert [r['alarm'] for r in one] == [False, False]
    # The alarm is about Agree votes; people who disagree with an Unsure agree with nobody.
    assert lr.vote_rows(as_votes([(0, 9)] * 9, ai='Unsure')) == []
    # The number of rows tested counts: a p between ALPHA / m and ALPHA is no alarm.
    weak = as_votes([(3, 5)] * 4 + [(4, 5)] * 2)
    alone = lr.vote_rows(weak)
    assert lr.FAMILY_ALPHA / 2 > alone[0]['p'] > lr.FAMILY_ALPHA / 40 and alone[0]['alarm']
    crowd = lr.vote_rows(weak + [v for i in range(38) for v in as_votes([(5, 5)] * 6, city=f'd{i}')])
    assert not any(r['alarm'] for r in crowd)
    # Only rows that could be tested count: as many with too few votes change nothing.
    few = [v for i in range(40) for v in as_votes([(1, 1)], city=f'e{i}', ty='Crosswalk')]
    assert [r['alarm'] for r in lr.vote_rows(weak + few) if r['type'] == 'Obstacle'] == [True, True]


def test_one_person_voting_in_two_cities_is_one_voter():
    votes = [(c, 'Obstacle', 'Agree', 'before', f'u{i}', False) for c in 'ab' for i in range(4)
             for _ in range(9)]
    both = next(r for r in lr.vote_rows(votes) if r['place'] == 'all cities')
    assert both['voters'] == 4 and both['votes'] == 72 and both['alarm'] is None


def test_false_alarm_rate_of_a_whole_report_at_the_floor():
    """Ten cities truly at the floor, uneven voters: at most FAMILY_ALPHA of reports cry wolf."""
    rng = random.Random(1)
    sizes = [40, 20, 10, 5, 5, 3, 3, 2, 2, 1, 1, 1]
    cried = 0
    for _ in range(500):
        votes = [v for c in range(10)
                 for v in as_votes(voters(rng, lr.AGREE_FLOOR, sizes), city=f'c{c}')]
        cried += any(r['alarm'] for r in lr.vote_rows(votes))
    noise = 3 * (lr.FAMILY_ALPHA * (1 - lr.FAMILY_ALPHA) / 500) ** .5
    assert cried / 500 <= lr.FAMILY_ALPHA + noise


def test_votes_are_split_by_the_ai_vote_and_training_labels_left_out():
    def v(lid, who, vote, t, kind='Human', ty='Obstacle'):
        return {'label_id': lid, 'validated_label_type': ty, 'validation_result': vote,
                'user_id': who, 'validator_type': kind,
                'end_timestamp': lr.datetime.fromisoformat(t)}
    rows = [v('1', 'a', 'Agree', '2026-11-01T10:00:00-07:00'),
            v('1', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI'),
            v('1', 'b', 'Disagree', '2026-11-02T18:00:00+00:00'),
            v('1', 'c', 'Unsure', '2026-11-03T10:00:00-07:00'),
            v('2', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI'),
            v('2', 'a', 'Agree', '2026-11-01T10:00:00-07:00'),
            v('3', 'ai', 'Agree', '2026-01-02T10:00:00-07:00', 'AI'),   # an older validator
            v('3', 'a', 'Agree', '2026-01-01T10:00:00-07:00')]
    got, cast, dropped = lr.city_votes('x', rows, {'x:2'})
    assert got == [('x', 'Obstacle', 'Agree', 'before', 'a', True),
                   ('x', 'Obstacle', 'Agree', 'after', 'b', False)]
    assert cast == {('Obstacle', 'Agree'): 2} and dropped == 1
    # "Before" is before the earliest AI vote of any date: 'a' voted after an older validator did.
    rows = [v('5', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI'),
            v('5', 'a', 'Agree', '2026-11-02T17:00:00+00:00'),               # the same instant: after
            v('5', 'b', 'Agree', '2026-11-02T11:00:00-07:00', 'Researcher'),   # no such kind today
            v('5', 'ai', 'Unsure', '2026-11-04T10:00:00-07:00', 'AI')]         # the latest one counts
    assert lr.city_votes('x', rows) == ([('x', 'Obstacle', 'Unsure', 'after', 'a', True)],
                                        {('Obstacle', 'Unsure'): 1}, 0)
    # The same instant as the cut-off, written in another zone, is in.
    edge = [v('6', 'ai', 'Agree', '2026-10-28T07:00:00+00:00', 'AI')]
    assert lr.city_votes('x', edge)[1] == {('Obstacle', 'Agree'): 1}
    # Votes count under the type they were cast on, whatever the label was retyped to since.
    rows = [v('7', 'a', 'Agree', '2026-11-01T10:00:00-07:00', ty='SurfaceProblem'),
            v('7', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI', ty='SurfaceProblem'),
            v('7', 'b', 'Agree', '2026-11-03T10:00:00-07:00')]
    assert lr.city_votes('x', rows)[:2] == (
        [('x', 'SurfaceProblem', 'Agree', 'before', 'a', True)], {('SurfaceProblem', 'Agree'): 1})
    # An AI vote on what it was then may have been seen too, so 'b' is not before the AI.
    rows = [v('8', 'ai', 'Agree', '2026-11-03T10:00:00-07:00', 'AI'),
            v('8', 'b', 'Agree', '2026-11-02T10:00:00-07:00'),
            v('8', 'ai', 'Agree', '2026-11-01T10:00:00-07:00', 'AI', ty='SurfaceProblem')]
    assert lr.city_votes('x', rows)[0] == [('x', 'Obstacle', 'Agree', 'after', 'b', True)]
    rows = [v('7', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI')]
    assert lr.city_votes('x', rows, placed={'7'}) == ([], {}, 0)               # the AI's own label
    rows = [v('4', 'ai-old', 'Agree', '2026-01-02T10:00:00-07:00', 'AI'),
            v('4', 'a', 'Agree', '2026-06-01T10:00:00-07:00'),
            v('4', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI')]
    assert lr.city_votes('x', rows)[0] == [('x', 'Obstacle', 'Agree', 'after', 'a', True)]


@pytest.mark.parametrize('dropped', [None, 0, 3])
def test_the_report_holds_the_caveat_and_no_voter(dropped):
    votes = as_votes([(5, 5)] * 6) + as_votes([(5, 5)] * 6, when='after')
    doc = report({'c': []}, {}, votes, dropped=dropped)
    text = lr.markdown(doc)
    assert text.count(lr.OVERLAP_CAVEAT[dropped is not None]) == 2
    assert 'c-v3' not in text and 'c-v3' not in json.dumps(doc)
    assert ('0 labels were left out: CHECK' in text) == (dropped == 0)      # no list matched any label
    assert (' 3 labels were left out.' in text) == (dropped == 3)


def test_the_report_says_how_little_the_votes_test_could_see():
    some = report({'c': []}, {}, as_votes([(5, 5)] * 6) + as_votes([(1, 1)], ty='Crosswalk'))
    none = report({'c': []}, {}, as_votes([(1, 1)]) + as_votes([(0, 2)], ai='Unsure'))
    # Too few votes to test must never read as a pass, in the table either.
    assert '| Obstacle | c | 1/1 (100.0%) | 1 | 0/2 (0.0%) | too few |' in lr.markdown(none)
    assert 'no alarm |' not in lr.markdown(none) and '| no alarm |' in lr.markdown(some)
    top = lr.markdown(some).split('## ')[0]
    assert "2 of 4 rows of the AI's Agree votes had enough" in top and '1 time in 10' in top
    top = lr.markdown(none).split('## ')[0]
    assert '0 of 2 rows' in top and 'says nothing about how good those votes are' in top


# ---- main(), end to end, with the network stubbed

LABELS = 'label_id,pano_id,label_type,pano_x,pano_y,pano_width,pano_height\n'
VOTES = ('label_id,label_type,validated_label_type,validation_result,user_id,validator_type,'
         'end_timestamp\n')
RAMP = '1,P,CurbRamp,1,1,1024,512\n'
DOWN = urllib.error.HTTPError('u', 502, 'Proxy Error', None, None)
WHO = '11111111-2222-3333-4444-55555555555'


class Server:
    """Answers by the first `table` key found in the url; empty exports otherwise."""

    def __init__(self, monkeypatch, tmp_path, cities='ab', private=''):
        self.urls, self.slept, self.out = [], [], tmp_path / 'out'
        self.table = {'/cities?': json.dumps({'cities': [
            {'city_id': c, 'url': f'https://{c}.x/', 'visibility': 'private' if c in private else 'public'}
            for c in cities]})}
        monkeypatch.setattr(lr.urllib.request, 'urlopen', self.open)
        monkeypatch.setattr(lr.time, 'sleep', self.slept.append)

    def open(self, req, timeout):
        assert timeout and req.get_header('User-agent') == lr.USER_AGENT
        self.urls.append(req.full_url)
        body = next((v for k, v in self.table.items() if k in req.full_url),
                    VOTES if '/validations' in req.full_url else LABELS)
        if isinstance(body, Exception):
            raise body
        return lr.io.BytesIO(body.encode())

    def run(self, *argv):
        self.urls.clear()
        return lr.main(['--out', str(self.out), *argv])

    def fresh(self):
        """Forget the kept answers, as moving the folder away does."""
        for p in self.out.glob('raw/*'):
            p.rename(self.out.parent / f'away{len(list(self.out.parent.iterdir()))}')

    def reports(self):
        """The report texts, oldest first."""
        return [p.read_text() for p in sorted(self.out.glob('*.md'), key=lambda p: (len(p.name), p))]

    def docs(self):
        return [json.loads(p.read_text()) for p in sorted(self.out.glob('raw/*/2*.json'),
                                                          key=lambda p: (len(p.name), p))]


@pytest.fixture
def server(monkeypatch, tmp_path):
    return Server(monkeypatch, tmp_path)


def baseline(tmp_path, expected, acks=()):
    p = tmp_path / 'baseline.json'
    p.write_text(json.dumps({'expected': expected, 'acknowledged': list(acks)}))
    return '--baseline', str(p)


def test_a_quiet_run_asks_politely_for_public_cities_only(monkeypatch, tmp_path):
    s = Server(monkeypatch, tmp_path, 'abs', private='s')
    s.table['a.x/v3/api/rawLabels'] = LABELS + RAMP
    assert s.run(*baseline(tmp_path, {'a': {'CurbRamp': 1}})) == 0
    assert len(s.urls) == 1 + 2 * 6 and len(set(s.urls)) == 13 and s.slept == [1.5] * 13
    assert all('utm_source=team' in u for u in s.urls) and not any('s.x' in u for u in s.urls)
    assert 'INCOMPLETE' not in s.reports()[0] and 'No alarms in what was read' in s.reports()[0]
    with pytest.raises(SystemExit) as e:
        s.run('--cities', 's')
    assert 'not public' in str(e.value.code)       # Python turns a message into status 1
    assert s.run('--cities', 'b', *baseline(tmp_path, {'a': {'CurbRamp': 1}})) == 0   # a: not asked
    assert '**INCOMPLETE: 1 of 2 public cities read. No alarms' in s.reports()[1]


def test_the_exit_status_tells_alarm_unread_and_both_apart(server, tmp_path):
    server.table['a.x/v3/api/rawLabels'] = LABELS + RAMP
    assert server.run() == 10
    server.table['b.x'] = DOWN
    server.fresh()
    assert server.run() == 30
    server.fresh()
    assert server.run(*baseline(tmp_path, {'a': {'CurbRamp': 1}})) == 20
    text = server.reports()[1]
    assert f', from answers pulled {lr.datetime.now(lr.timezone.utc):%Y}-' in text
    assert '1 of 2 public cities' in text and 'b (HTTPError: HTTP Error 502' in text
    assert '- count: a CurbRamp has 1 live, expected none on record' in text


def test_a_crash_cannot_pass_for_an_alarm(server, tmp_path):
    server.table = {'/cities?': urllib.error.URLError('down')}
    with pytest.raises(urllib.error.URLError):
        server.run()
    assert not server.reports()
    # The stub does not reach another process: that one stops at a file where a folder should be, on
    # every system, and a dead proxy is all it could ever talk to.
    (tmp_path / 'file').write_text('')
    script = [sys.executable, str(ROOT / 'scripts/live_report.py')]
    env = {**os.environ, 'https_proxy': 'http://127.0.0.1:9', 'no_proxy': ''}
    assert subprocess.run(script, capture_output=True, env=env).returncode == 2       # bad arguments
    crash = subprocess.run([*script, '--out', str(tmp_path / 'file' / 'x')], capture_output=True, env=env)
    assert crash.returncode == 1 and b'Traceback' in crash.stderr and b'urlopen' not in crash.stderr


def test_a_second_run_loses_nothing_and_asks_only_for_what_is_missing(server):
    server.table['a.x/v3/api/rawLabels'] = LABELS + RAMP
    server.table['b.x/v3/api/validations?labelType=Obstacle'] = DOWN
    assert server.run() == 30
    first, = server.reports()
    note = next(server.out.glob('*.md')).with_suffix('.notes.md')
    note.write_text('precious')
    server.table.pop('b.x/v3/api/validations?labelType=Obstacle')
    server.table['a.x'] = DOWN                                   # its answers are held already
    assert server.run() == 10
    assert [u.split('labelType=')[1].split('&')[0] for u in server.urls] == [
        'Obstacle', 'SurfaceProblem', 'Crosswalk']
    assert note.read_text() == 'precious' and first in server.reports()
    assert [d['cities_read'] for d in server.docs()] == [1, 2]
    # A run over fewer cities adds a report too; it replaces nothing.
    server.run('--cities', 'b')
    assert server.urls == [] and [d['cities_read'] for d in server.docs()] == [1, 2, 1]
    raw = next(server.out.glob('raw/*'))
    assert (raw / '.gitignore').read_text() == '*\n'
    held = json.loads((raw / 'manifest.json').read_text())
    assert len(held) == 13 and all((raw / f"{m['sha256']}.gz").exists() for m in held.values())
    # A kept answer that was damaged is not read as good.
    (raw / f"{held['https://a.x/v3/api/rawLabels?labelSource=ai&filetype=csv&utm_source=team']['sha256']}.gz"
     ).write_bytes(lr.gzip.compress(LABELS.encode()))
    server.slept.clear()
    assert server.run() == 20 and 'damaged' in server.docs()[-1]['unread']['a']
    assert server.slept == []                          # no request, so nothing to wait for
    # A report whose .md was moved away keeps its name.
    (server.out / f"{server.docs()[-1]['name']}.md").unlink()
    n = len(server.docs())
    server.run()
    assert len({d['name'] for d in server.docs()}) == n + 1


@pytest.mark.parametrize('body', [
    LABELS + RAMP + '2,Q,CurbRamp,5', LABELS + RAMP + '2,Q,Curb\n', LABELS + '2,' + RAMP, LABELS + RAMP.strip(),
    '<html>busy</html>', '<html>busy</html>\n', '', '{"status": 429}'])
def test_an_answer_that_is_cut_off_or_no_export_leaves_the_city_unread(server, body):
    server.table['a.x/v3/api/rawLabels'] = body
    assert server.run() == 20
    doc, = server.docs()
    assert list(doc['unread']) == ['a'] and doc['cities_read'] == 1
    server.table.pop('a.x/v3/api/rawLabels')         # and it was not kept
    assert server.run() == 0


def test_one_bad_label_costs_neither_its_city_nor_the_run(server):
    server.table['a.x/v3/api/rawLabels'] = LABELS + RAMP + '2,Q,CurbRamp,,1,1024,512\n'
    assert server.run() == 10
    assert any(a.startswith('unplaced: a') for a in server.docs()[0]['alarms'])


def test_a_struggling_server_is_left_alone(monkeypatch, tmp_path, capsys):
    s = Server(monkeypatch, tmp_path, 'abcdefg')
    s.table['.x/'] = DOWN
    assert s.run() == 20
    assert len(s.urls) == 1 + 3 and s.slept == [1.5, 1.5, 30, 1.5, 60, 1.5]
    unread = s.docs()[0]['unread']
    assert list(unread) == list('abcdefg') and 'not asked' in unread['d'] and '502' in unread['c']
    for text in (s.reports()[0], capsys.readouterr().out):
        assert 'says nothing' in text and 'larms' not in text
    # Two failures, a good city, two more: not in a row, so everyone is asked.
    s.table = {k: v for k, v in s.table.items() if k == '/cities?'} | {
        f'{c}.x/': DOWN for c in 'abde'}
    assert s.run() == 20 and list(s.docs()[1]['unread']) == list('abde')


def votes_csv(per_voter):
    """An Obstacle export: the AI agreed with every label, and people voted before it did."""
    out, lid = VOTES, 100
    for i, (k, n) in enumerate(per_voter):
        for j in range(n):
            lid += 1
            out += (f"{lid},Obstacle,Obstacle,{'Agree' if j < k else 'Disagree'},{WHO}{i},Human,"
                    f'2026-11-01T10:00:00-07:00\n'
                    f'{lid},Obstacle,Obstacle,Agree,ai,AI,2026-11-02T10:00:00-07:00\n')
    return out


def test_a_votes_alarm_end_to_end(server, capsys):
    server.table['a.x/v3/api/validations?labelType=Obstacle'] = votes_csv([(3, 10)] * 8)
    assert server.run() == 10
    alarms = server.docs()[0]['alarms']
    assert len(alarms) == 2 and all(a.startswith('votes: Obstacle') for a in alarms)
    text = server.reports()[0]
    assert text.count('| ALARM, below 0.92 |') == 2 and f'- {alarms[0]}' in text
    assert 'Look at the votes; this is not grounds for switching the type off' in alarms[0]
    assert WHO not in text + json.dumps(server.docs())
    assert server.docs()[0]['cast'] == {'Obstacle': {'Agree': 80}}
    out = capsys.readouterr().out
    assert alarms[0] in out and '2 of 2 rows' in out and '2 of 2 rows' in text


def test_training_lists_are_left_out_and_their_absence_is_said(server, tmp_path):
    server.table['a.x/v3/api/validations?labelType=Obstacle'] = votes_csv([(2, 2)])     # a:101, a:102
    (tmp_path / 'lists/obstacle').mkdir(parents=True)
    (tmp_path / 'lists/obstacle/split.csv').write_text('label_uid\na:101\nb:102\n')
    server.run()
    server.run('--training-lists', str(tmp_path / 'lists'))
    assert [r['votes'] for r in server.docs()[0]['votes']] == [2, 2]
    assert [r['votes'] for r in server.docs()[1]['votes']] == [1, 1]
    assert 'TRAINING OVERLAP NOT REMOVED' in server.reports()[0]
    assert ' 1 labels were left out.' in server.reports()[1]


def test_votes_on_the_ais_own_labels_are_left_out(server):
    server.table['a.x/v3/api/rawLabels'] = LABELS + RAMP.replace('1,P', '101,P')
    server.table['a.x/v3/api/validations?labelType=Obstacle'] = votes_csv([(2, 2)])     # 101 and 102
    server.run()
    assert server.docs()[0]['cast'] == {'Obstacle': {'Agree': 1}}


def test_a_misread_row_does_not_put_a_user_id_in_the_report(server):
    server.table['a.x/v3/api/validations?labelType=Obstacle'] = (
        VOTES + f'1,Obstacle,Obstacle,Agree,x,Human,{(WHO + 'a').upper()}\n')
    assert server.run() == 20
    assert WHO not in server.reports()[0] and '<id>' in server.reports()[0]


@pytest.mark.parametrize('when', ['garbage', '', '2026-11-01T10:00:00'])
def test_votes_that_cannot_be_read_are_not_kept(server, when):
    url = 'a.x/v3/api/validations?labelType=Obstacle'
    server.table[url] = VOTES + f'1,Obstacle,Obstacle,Agree,u,Human,{when}\n'
    assert server.run() == 20
    server.table.pop(url)
    assert server.run() == 0


@pytest.mark.parametrize('cities', [
    [], [{'city_id': 'a', 'url': 'https://a.x', 'visibility': 'private'}],
    [{'city_id': 'a', 'url': 'file:///etc', 'visibility': 'public'}],
    [{'city_id': 'a', 'url': 'http://a.x', 'visibility': 'public'}]])
def test_a_city_list_without_public_https_cities_ends_the_run(server, cities):
    server.table['/cities?'] = json.dumps(cities)
    with pytest.raises(ValueError):
        server.run()
    assert len(server.urls) == 1 and not server.reports()


def test_only_requests_that_failed_count_towards_stopping(monkeypatch, tmp_path):
    s = Server(monkeypatch, tmp_path, 'abcd')
    s.table['d.x'] = DOWN
    assert s.run() == 20
    s.table.pop('d.x')
    raw = next(s.out.glob('raw/*'))
    for c in 'abc':                                     # three kept answers in a row go bad
        s.table[f'{c}.x'] = LABELS
    held = json.loads((raw / 'manifest.json').read_text())
    for url, m in held.items():
        if 'rawLabels' in url:
            held[url] = {**m, 'sha256': '0' * 64}
    (raw / ('0' * 64 + '.gz')).write_bytes(lr.gzip.compress(b'x'))
    (raw / 'manifest.json').write_text(json.dumps(held))
    s.slept.clear()
    assert s.run() == 20 and list(s.docs()[-1]['unread']) == list('abc')      # d was asked and read
    assert s.slept == [1.5] * 6
