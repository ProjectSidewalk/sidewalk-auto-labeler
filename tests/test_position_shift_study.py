"""The one-position check finds a shifted group and leaves a path walk and a one-way street alone."""
import random

import position_check as pc
import position_shift_study as ps


def grid():
    """Streets every 100 m, both ways."""
    seg = []
    for i in range(6):
        seg += [(i * 100, 0, i * 100, 500, f'NS{i}', f'NS{i}'), (0, i * 100, 500, i * 100, f'EW{i}', f'EW{i}')]
    return pc.StreetIndex(seg)


def drive(dx=0.0, dy=0.0, both=True):
    rng = random.Random(3)
    pts = [(200 + rng.gauss(0, 1), rng.uniform(20, 480)) for _ in range(40)]
    if both:
        pts += [(rng.uniform(20, 480), 300 + rng.gauss(0, 1)) for _ in range(40)]
    rng.shuffle(pts)
    return [(x + dx, y + dy) for x, y in pts]


def test_a_shifted_drive_is_suspect_and_the_shift_recovered():
    assert not ps.judge(grid(), drive())['suspect']
    r = ps.judge(grid(), drive(6, -6))
    assert r['suspect'] and abs(r['shift_m'][0] + 6) < 1.5 and abs(r['shift_m'][1] - 6) < 1.5


def test_a_one_way_street_is_not_judged():
    r = ps.judge(grid(), drive(8, 0, both=False))
    assert r['one_way'] and not r['suspect']


def test_a_wander_away_from_the_streets_is_off_but_not_a_shift():
    rng = random.Random(4)
    r = ps.judge(grid(), [(rng.uniform(110, 390), rng.uniform(110, 390)) for _ in range(80)])
    assert r['off_street'] and not r['suspect']
