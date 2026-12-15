"""Teacher spot check (scripts/ns_teacher_spotcheck.py): the sampler and the weighted scorer.

Each test names the bug it exists to catch.
"""
import random
from collections import Counter

import pytest

import ns_teacher_spotcheck as sc

CITIES = sorted(sc.CITY_GROUP)


def toy_rows(n=3000, seed=1):
    """Answered views over every grouped city plus the excluded kinds."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        city = CITIES[i % len(CITIES)]
        ans = 'cannot_tell' if i % 97 == 0 else ('no' if rng.random() < 0.3 else 'yes')
        rows.append({'view_id': f'{city}__gsv_p{i:05d}_1_left', 'city': city, 'pano_id': f'p{i:05d}',
                     'answer': ans, 'confidence': '88.0', 'bench': 'False', 'sha256': 'x'})
    rows += [{'view_id': f'columbus-oh__gsv_c{i}_1_left', 'city': 'columbus-oh', 'pano_id': f'c{i}',
              'answer': 'no', 'bench': 'False'} for i in range(50)]
    rows += [{'view_id': f'seattle-wa__gsv_s{i}_1_left', 'city': 'seattle-wa', 'pano_id': f's{i}',
              'answer': 'yes', 'bench': 'True'} for i in range(50)]
    rows += [{'view_id': f'knox-oh__gsv_{"A" * 64}_{i}_left', 'city': 'knox-oh', 'pano_id': 'A' * 64,
              'answer': 'no', 'bench': 'False'} for i in range(5)]
    rows += [{'view_id': 'knox-oh__gsv_b1_1_left', 'city': 'knox-oh', 'pano_id': 'b1', 'answer': 'no',
              'bench': 'True'},
             {'view_id': 'knox-oh__gsv_b2_1_left', 'city': 'knox-oh', 'pano_id': 'b2', 'answer': 'no',
              'bench': 'False'},
             {'view_id': 'knox-oh__gsv_x_1_left', 'city': 'knox-oh', 'pano_id': 'x', 'answer': ''}]
    return rows


def test_frame_applies_every_exclusion():
    """Catches a human-truth city, a bench street or pano, a photosphere or an unanswered view left in."""
    frame, excl = sc.build_frame(toy_rows(), bench_panos={('knox-oh', 'b2')})
    assert excl == {'human_truth_city': 100, 'photosphere': 5, 'bench': 2, 'no_answer': 1}
    assert len(frame) == 3000
    assert not {r['city'] for r in frame} & set(sc.HUMAN_TRUTH_CITIES)
    assert all(len(r['pano_id']) != 64 for r in frame)
    assert all(r['stratum'] == 'all:cannot_tell' for r in frame if r['answer'] == 'cannot_tell')


def test_frame_refuses_an_ungrouped_city():
    """Catches a new city falling silently out of the frame."""
    with pytest.raises(ValueError):
        sc.build_frame([{'view_id': 'v', 'city': 'nowhere-xx', 'pano_id': 'p', 'answer': 'yes'}])


def test_groups_partition_the_thirty_cities():
    """Catches a city in two groups (double weight) or a human-truth city grouped."""
    allc = [c for cs in sc.GROUPS.values() for c in cs]
    assert len(allc) == len(set(allc)) == 30
    assert not set(allc) & set(sc.HUMAN_TRUTH_CITIES)


def test_draw_is_deterministic_and_order_free():
    """Catches a draw that depends on row order or on anything but the seed."""
    frame, _ = sc.build_frame(toy_rows())
    a = sc.draw(frame)
    shuffled = frame[:]
    random.Random(7).shuffle(shuffled)
    b = sc.draw(shuffled)
    assert [r['view_id'] for r in a] == [r['view_id'] for r in b]
    c = sc.draw(frame, seed=sc.SEED + 1)
    assert {r['view_id'] for r in a} != {r['view_id'] for r in c}
    assert sc.card_order(a) == sc.card_order(list(reversed(a)))


def test_inclusion_probabilities_sum_to_the_allocation():
    """Catches a wrong pi: within each stratum, sum(pi) over the frame is n_h, and the sample's
    weights (1/pi) add back up to N_h, so weighted totals recover the frame."""
    frame, _ = sc.build_frame(toy_rows())
    sample = sc.draw(frame)
    sizes = Counter(r['stratum'] for r in frame)
    alloc = sc.allocation(sizes)
    got = Counter(r['stratum'] for r in sample)
    for s, N in sizes.items():
        assert got[s] == alloc[s]
        pis = [r['pi'] for r in sample if r['stratum'] == s]
        assert sum(1 / p for p in pis) == pytest.approx(N)
        assert pis[0] * N == pytest.approx(alloc[s])           # sum of pi over the frame
    assert sum(1 / r['pi'] for r in sample) == pytest.approx(len(frame))
    assert len({r['view_id'] for r in sample}) == len(sample)
    assert sum(alloc.values()) == 6 * 24 + sc.N_CANNOT_TELL


def test_systematic_sampling_is_equal_probability():
    """Catches a systematic draw whose inclusion frequencies are not n/N (e.g. an off-by-one at the end)."""
    N, n, hits = 37, 5, Counter()
    reps = 20000
    rng = random.Random(3)
    for _ in range(reps):
        idx = sc.systematic_indices(N, n, rng.random())
        assert len(set(idx)) == n and all(0 <= i < N for i in idx)
        hits.update(idx)
    for i in range(N):
        assert hits[i] / reps == pytest.approx(n / N, abs=0.012)


def test_draw_spreads_over_cities():
    """Catches a draw that bunches in one city of a group (implicit stratification by city)."""
    frame, _ = sc.build_frame(toy_rows(6000))
    sample = sc.draw(frame)
    for g, cities in sc.GROUPS.items():
        got = Counter(r['city'] for r in sample if r['group'] == g and r['answer'] != 'cannot_tell')
        assert max(got.values()) <= -(-24 // len(cities)) + 2


def unit(stratum, N, answer, jon):
    return {'stratum': stratum, 'N_h': N, 'answer': answer, 'jon': jon}


def toy_units():
    """Stratum A (Sonnet no, N=100): 10 rated, 2 wrong, plus 1 rater cannot_tell.
    Stratum B (Sonnet yes, N=900): 10 rated, 1 wrong."""
    us = [unit('g:no', 100, 'no', 'yes')] * 2 + [unit('g:no', 100, 'no', 'no')] * 8
    us += [unit('g:no', 100, 'no', 'cannot_tell')]
    us += [unit('g:yes', 900, 'yes', 'no')] + [unit('g:yes', 900, 'yes', 'yes')] * 9
    return us


def test_weighted_error_weights_strata_by_population():
    """Catches an unweighted mean (0.15 here) in place of the design-weighted one (0.11), and a
    rater cannot_tell counted as an agreement or an error."""
    b = sc.weighted_error(toy_units())
    assert b['estimate'] == pytest.approx((100 * 0.2 + 900 * 0.1) / 1000)
    assert b['population'] == pytest.approx(1000)
    assert b['n_rated'] == 20 and b['errors'] == 3
    lo, hi = b['wilson95']
    assert lo < b['estimate'] < hi
    assert b['n_eff'] < 20                     # unequal weights cost effective sample size


def test_weighted_error_refuses_an_unrated_stratum():
    """Catches a pooled estimate that silently drops a stratum the rater could not rate."""
    us = [unit('g:no', 100, 'no', 'no'), unit('g:yes', 900, 'yes', 'cannot_tell')]
    b = sc.weighted_error(us)
    assert b['estimate'] is None and b['strata_unrated'] == ['g:yes']


def test_weighted_precision_recall():
    """Catches precision/recall computed on raw sample counts: the 1 Sonnet-yes miss stands for 90
    views, so recall of 'no' is 80 / (80 + 90), not 8 / 9."""
    cm = sc.weighted_confusion(toy_units())
    assert cm[('no', 'no')] == pytest.approx(80)
    assert cm[('no', 'yes')] == pytest.approx(20)
    assert cm[('yes', 'no')] == pytest.approx(90)
    assert cm[('yes', 'yes')] == pytest.approx(810)
    p, r = sc.precision_recall(cm, 'no')
    assert p == pytest.approx(0.8) and r == pytest.approx(80 / 170)
    boot = sc.bootstrap_pr(toy_units(), reps=300)
    assert boot['precision_no'][0] <= 0.8 <= boot['precision_no'][1]


def test_score_report_joins_by_card_and_keeps_the_cannot_tell_stratum_descriptive():
    """Catches Sonnet's cannot_tell views entering the error estimate, or a card joined to the wrong view."""
    rows = [{'view_id': 'v1', 'city': 'knox-oh', 'group': 'midwest_small_towns', 'stratum': 'midwest_small_towns:no',
             'answer': 'no', 'confidence': '72.0', 'N_h': '100', 'n_h': '2'},
            {'view_id': 'v2', 'city': 'knox-oh', 'group': 'midwest_small_towns', 'stratum': 'midwest_small_towns:no',
             'answer': 'no', 'confidence': '88.0', 'N_h': '100', 'n_h': '2'},
            {'view_id': 'v3', 'city': 'knox-oh', 'group': 'midwest_small_towns', 'stratum': 'all:cannot_tell',
             'answer': 'cannot_tell', 'confidence': '50.0', 'N_h': '10', 'n_h': '1'}]
    units = sc.score_units(rows, {'c001': 'v2', 'c002': 'v1', 'c003': 'v3'},
                           {'c001': 'yes', 'c002': 'no', 'c003': 'yes'})
    rep = sc.score_report(units)
    assert rep['strata']['midwest_small_towns:no']['errors'] == 1
    assert rep['pooled']['error']['n_rated'] == 2
    assert rep['descriptive']['sonnet_cannot_tell_stratum'] == {'yes': 1}
    assert rep['descriptive']['errors_by_sonnet_confidence_unweighted']['no 80-89'] == {'rated': 1, 'errors': 1}


def test_page_question_is_the_teacher_prompt():
    """Catches a page that asks something other than the question Sonnet answered."""
    import nosidewalk_gemini as ng
    p1 = ng.PROMPTS['p1']
    assert p1.startswith(sc.P1_SCENE + ' ' + sc.QUESTION)
    assert [v for v, _ in sc.VERDICTS] == list(ng.ANSWERS)
