"""harvest_finder.add_finder: the rules that turn teacher points into L3 labels (issue 244)."""
import math

import harvest_finder as hf  # noqa: E402


def q(x, y, conf='certain'):
    """The view-0 pixel that lands on pano (x, y)."""
    az, el, p = math.radians((x - .5) * 360), math.radians((.5 - y) * 180), math.radians(hf.VIEW_PITCH)
    r, u, f = math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)
    d, v = f * math.cos(p) + u * math.sin(p), -f * math.sin(p) + u * math.cos(p)
    k = hf.VIEW_PX / 2 / math.tan(math.radians(hf.VIEW_FOV / 2)) / d
    return {'view': 0, 'x': hf.VIEW_PX / 2 + r * k, 'y': hf.VIEW_PX / 2 - v * k, 'confidence': conf}


def rec(pos=(), neg=(), ign=(), sup='sparse'):
    e = lambda t, w: [{'x': x, 'y': y, 'card_id': f'{w}{i}', 'kind': 'det', 'why': w} for i, (x, y) in enumerate(t)]
    return {'pano_id': 'p', 'area': 'dc', 'supervision': sup, 'positives': e(pos, 'inventory_paint'),
            'negatives': e(neg, 'opus_not_crosswalk'), 'ignores': [i for w, t in dict(ign).items() for i in e(t, w)]}


def test_adds_far_points_and_keeps_l2():
    r, n = hf.add_finder(rec(pos=[(.45, .6)]), [q(.451, .6), q(.52, .6, 'likely'), q(.523, .6, 'likely'), q(.4, .52)])
    assert [e['why'] for e in r['positives']] == ['inventory_paint', 'finder_likely']
    assert abs(r['positives'][1]['x'] - .52) < 1e-6 and abs(r['positives'][1]['y'] - .6) < 1e-6
    assert n['on_l2_positive'] == 1 and n['duplicate'] == 1          # .52 is above the send band


def test_conflicts_and_possible_never_become_positives():
    r, n = hf.add_finder(rec(pos=[(.1, .6)], neg=[(.45, .6)], ign={'lane_or_stop': [(.52, .6)]}), [q(.45, .6), q(.52, .6), q(.58, .6, 'possible')])
    assert len(r['positives']) == 1 and r['negatives'] == []
    assert (n['conflict_negative'], n['conflict_card'], n['possible_ignored']) == (1, 1, 1)


def test_unlabelled_card_becomes_positive_and_none_becomes_sparse():
    r, n = hf.add_finder(rec(ign={'inventory_unconfirmed': [(.5, .6)]}, sup='none'), [q(.5, .6)])
    assert r['supervision'] == 'sparse' and r['ignores'] == [] and n['pano_none_to_sparse'] == 1


def test_empty_pano():
    e = rec(sup='empty'); e['ignores'] = [{'box': [0, 1, 0, .53], 'kind': 'band', 'why': 'far_band'}]
    assert hf.add_finder(e, [])[0] is e
    assert hf.add_finder(e, [q(.5, .6, 'possible')])[0]['supervision'] == 'none'
    assert hf.add_finder(e, [q(.5, .6)])[0]['supervision'] == 'sparse'


def test_no_points_leaves_the_record_alone():
    r = rec(pos=[(.45, .6)])
    assert hf.add_finder(r, [q(.45, .6)])[0] is r
