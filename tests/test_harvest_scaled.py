"""The scaled harvest's card rules (scripts/harvest_scaled.py): what becomes positive, negative or ignore."""
import sys
from pathlib import Path

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import harvest_scaled as hs  # noqa: E402


def ans(v, why='none', reason=''):
    return {'verdict': v, 'reason_category': why, 'reason': reason}


@pytest.mark.parametrize('kind,paint,answer,paint05,kw,want', [
    ('inv', 1, None, 1, {}, ('crosswalk', 'inv_paint')),
    ('inv', 1, None, 1, {'excluded': True}, ('not_crosswalk', 'stratum_excluded')),
    ('inv', 0, None, 0, {}, ('unsure', 'inv_no_paint')),
    ('inv', 1, ans('not_crosswalk', 'shadow'), 1, {}, ('not_crosswalk', 'inv_paint_audited')),
    ('inv', 1, ans('crosswalk'), 1, {'flipped': True}, ('not_crosswalk', 'self_disagreed')),
    ('det', 1, ans('crosswalk'), 1, {'flipped': True}, ('unsure', 'self_disagreed')),
    ('det', 1, ans('crosswalk', reason='A green bike lane crosses here'), 1, {}, ('unsure', 'green_bike_paint')),
    ('det', 1, ans('crosswalk', reason='Zebra bars beside a green sign'), 1, {}, ('crosswalk', 'opus')),
    ('det', 0, ans('not_crosswalk', 'car_roof'), 0, {}, ('not_crosswalk', 'opus')),
])
def test_card_rule(kind, paint, answer, paint05, kw, want):
    v, _, rule = hs.card_rule({'kind': kind, 'vistas_xw_002': paint}, answer, paint05, **kw)
    assert (v, rule) == want


def test_negatives_need_a_clear_circle_and_never_come_from_lane_markings():
    det = {'kind': 'det', 'vistas_xw_002': 0}
    lane_stop = hs.hl.LANE_STOP
    # paint in the circle: handed over under a reason the builder never trains as a negative
    assert hs.card_rule(det, ans('not_crosswalk', 'car_roof'), 1)[1] in lane_stop
    assert hs.card_rule(det, ans('not_crosswalk', 'stop_line'), 1)[1] in lane_stop
    assert hs.card_rule(det, ans('not_crosswalk', 'lane_marking'), 0)[1] in lane_stop
    assert hs.card_rule(det, ans('not_crosswalk', 'stop_line'), 0)[1] not in lane_stop


def test_an_unanswered_detector_card_is_refused():
    with pytest.raises(ValueError):
        hs.card_rule({'kind': 'det', 'vistas_xw_002': 1}, None, 1)
