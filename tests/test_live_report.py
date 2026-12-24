"""live_report's alarm rules: every planted fault is found, clean data stays quiet. Offline."""
import collections
import json
import random

import pytest

pytest.importorskip('numpy')
import live_report as lr


def label(pano, x, y, ty='CurbRamp'):
    return {'pano_id': pano, 'label_type': ty, 'pano_x': x, 'pano_y': y,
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


def report(placed, baseline, votes=(), **kw):
    kw = {'removed': True, **kw}
    return lr.build(placed, votes, collections.Counter(), baseline, '2026-01-01', **kw)


def test_duplicates_are_told_apart():
    labels = [label('P', 100, 200), label('P', 100, 200),     # sent twice
              label('Q', 100, 200), label('Q', 105, 203),     # two inference runs
              label('R', 2, 200), label('R', 1021, 200),      # across the seam
              label('S', 100, 200), label('S', 111, 200),     # the detector's own spacing
              label('T', 100, 200), label('T', 100, 200, 'Crosswalk')]
    assert lr.duplicate_pairs(labels) == (1, 1, 1)


def test_planted_label_faults_raise_alarms_and_a_clean_city_does_not():
    clean = [label(f'P{i}', 100, 200) for i in range(3000)]
    base = {'x': {'CurbRamp': 3000}}
    assert report({'x': clean}, base)['alarms'] == []
    assert report({'x': clean[:2990]}, base)['alarms'] == []                 # a few removed by hand
    assert 'count' in report({'x': clean[:2900]}, base)['alarms'][0]         # labels lost
    assert 'count' in report({}, base)['alarms'][0]                          # all of them
    assert 'none on record' in report({'x': clean}, {})['alarms'][0]         # nobody recorded it
    assert 'duplicate' in report({'x': clean + clean[:1]}, base)['alarms'][0]
    # The slack never covers labels where none are expected, nor a city that lost them all.
    assert 'count' in report({'x': clean[:3]}, {'x': {'CurbRamp': 0}})['alarms'][0]
    assert 'count' in report({}, {'x': {'CurbRamp': 8}})['alarms'][0]
    assert report({'x': clean[:6]}, {'x': {'CurbRamp': 8}})['alarms'] == []
    # A report never sets its own expectation: an alarm would fire once, a slow loss never.
    assert report({'x': clean[:2900], 'y': clean}, base)['expected_next'] == base
    no_size = [dict(label('P', 1, 1), pano_width='')]
    assert '1 in x (CurbRamp)' in lr.markdown(report({'x': no_size}, {'x': {'CurbRamp': 1}}))
    # A city that could not be read is not a city that lost its labels.
    doc = report({}, base, unread=['x (timeout)'])
    assert doc['alarms'] == [] and doc['expected_next'] == base and 'x (timeout)' in lr.markdown(doc)


def test_low_agreement_is_found_and_one_loud_voter_is_not_enough():
    rng = random.Random(0)
    found = sum(any(r['alarm'] for r in lr.vote_rows(as_votes(voters(rng, .70, [6] * 25))))
                for _ in range(100))
    assert found >= 90
    many = as_votes([(5, 5)] * 6 + [(30, 100)])
    assert not any(r['alarm'] for r in lr.vote_rows(many))
    lone = lr.vote_rows(as_votes([(1, 50)] + [(0, 1)] * 4))     # 54 votes, 4 without the busiest
    assert [r['alarm'] for r in lone] == [None, None]
    few = lr.vote_rows(as_votes([(0, 4)] * 4))
    assert [r['alarm'] for r in few] == [None, None]      # too few to test: neither alarm nor pass


def test_false_alarm_rate_of_a_whole_report_at_the_floor():
    """Ten cities truly at the floor, uneven voters: at most FAMILY_ALPHA of reports cry wolf."""
    rng = random.Random(1)
    sizes = [40, 20, 10, 5, 5, 3, 3, 2, 2, 1, 1, 1]
    cried = 0
    for _ in range(2000):
        votes = [v for c in range(10)
                 for v in as_votes(voters(rng, lr.AGREE_FLOOR, sizes), city=f'c{c}')]
        cried += any(r['alarm'] for r in lr.vote_rows(votes))
    noise = 3 * (lr.FAMILY_ALPHA * (1 - lr.FAMILY_ALPHA) / 2000) ** .5
    assert cried / 2000 <= lr.FAMILY_ALPHA + noise


def test_votes_are_split_by_the_ai_vote_and_training_labels_left_out():
    def v(lid, who, vote, t, kind='Human'):
        return {'label_id': lid, 'label_type': 'Obstacle', 'validation_result': vote,
                'user_id': who, 'validator_type': kind, 'end_timestamp': t}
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
    rows = [v('4', 'ai-old', 'Agree', '2026-01-02T10:00:00-07:00', 'AI'),
            v('4', 'a', 'Agree', '2026-06-01T10:00:00-07:00'),
            v('4', 'ai', 'Agree', '2026-11-02T10:00:00-07:00', 'AI')]
    assert lr.city_votes('x', rows)[0] == [('x', 'Obstacle', 'Agree', 'after', 'a', True)]


@pytest.mark.parametrize('removed', [True, False])
def test_the_report_holds_the_caveat_and_no_voter(removed):
    votes = as_votes([(5, 5)] * 6) + as_votes([(5, 5)] * 6, when='after')
    doc = report({}, {}, votes, removed=removed)
    text = lr.markdown(doc)
    assert text.count(lr.OVERLAP_CAVEAT[removed]) == 2
    assert 'c-v3' not in text and 'c-v3' not in json.dumps(doc)
