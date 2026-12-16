"""surface_census: per-city keys, the flat range, and the AI split."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import geo  # noqa: E402
import surface_census as sc  # noqa: E402


def test_label_uid_carries_the_city():
    assert sc.label_uid('seattle-wa', 12) == 'seattle-wa:12'
    assert sc.label_uid('seattle-wa', 12) != sc.label_uid('columbus-oh', 12)


def test_flat_range_matches_closed_form():
    # 30 deg below the horizon at 2.6 m: range = h / tan(30 deg)
    h = 8192
    y = (0.5 + math.radians(30) / math.pi) * h
    assert sc.flat_range_m(y, h) == pytest.approx(geo.DEFAULT_CAMERA_HEIGHT_M / math.tan(math.radians(30)), rel=1e-9)
    assert sc.flat_range_m(h * 0.4, h) is None          # above the horizon
    assert sc.flat_range_m(None, h) is None


def test_range_bins():
    assert sc.range_bin(4.9) == '0-5' and sc.range_bin(5.0) == '5-8'
    assert sc.range_bin(25.0) == '20+' and sc.range_bin(None) == 'n/a'


def test_ai_labels_are_never_a_human_tier():
    props = {'label_id': 7, 'user_id': sc.SIDEWALK_AI_USER, 'label_source': 'human',
             'label_type': 'SurfaceProblem', 'pano_y': 5000, 'pano_height': 8192,
             'validations': [{'user_id': 'u2', 'validation': 'Agree', 'validator_type': 'Human'}]}
    assert sc.label_row('x', props)['status'] == 'ai'
    props.update(user_id='u1')
    assert sc.label_row('x', props)['status'] == 'agreed'
