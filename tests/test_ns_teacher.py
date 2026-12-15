"""NoSidewalk teacher batch (scripts/ns_teacher.py, scripts/ns_teacher_render.py): pure logic only.

Each test names the bug it exists to catch.
"""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import ns_teacher as nt  # noqa: E402
import ns_teacher_render as ntr  # noqa: E402


def test_split_is_per_street_deterministic_and_keyed_on_city():
    """Catches a split that depends on the view (a street in two splits), on run order, or on
    the street id alone (PS street ids are per city)."""
    assert nt.split_for('seattle-wa', 186) == nt.split_for('seattle-wa', '186')
    h = hashlib.sha256(b'ns-teacher-220:seattle-wa:186').hexdigest()
    u = int(h[:8], 16) / 2 ** 32
    assert nt.split_for('seattle-wa', 186) == ('train' if u < 0.8 else 'val' if u < 0.9 else 'test')
    differ = sum(nt.split_for('seattle-wa', e) != nt.split_for('laurens-ia', e) for e in range(2000))
    assert differ > 300


def test_split_proportions():
    """Catches a wrong threshold order (e.g. test getting 80%)."""
    from collections import Counter
    c = Counter(nt.split_for('x', e) for e in range(20000))
    assert abs(c['train'] / 20000 - 0.8) < 0.02
    assert abs(c['val'] / 20000 - 0.1) < 0.01
    assert abs(c['test'] / 20000 - 0.1) < 0.01


def test_city_quotas_cap_and_total():
    """Catches a big city taking over the batch, or quotas summing past the target."""
    q = nt.city_quotas({'big': 100000, 'mid': 5000, 'small': 300}, 20000)
    assert q['small'] == 300
    assert q['big'] <= 0.25 * 20000 and q['mid'] <= 0.25 * 20000
    assert sum(q.values()) <= 20000
    assert nt.city_quotas({'a': 10, 'b': 20}, 1000) == {'a': 10, 'b': 20}


def test_us_cities_excludes_held_out_and_foreign():
    """Catches the held-out test city, Rio Linda or a non-US city leaking into the batch."""
    cj = {'cities': [{'city_id': c, 'country_id': k} for c, k in (
        ('columbia-sc', 'usa'), ('rio-linda-ca', 'usa'), ('worcester-ma', 'usa'),
        ('validation-study', 'usa'), ('seattle-wa', 'usa'), ('zurich-infra3d', 'switzerland'),
        ('taipei', 'taiwan'), ('burnaby', 'canada'))]}
    assert nt.us_cities(cj) == ['seattle-wa']


def test_truncated_store_file_detection():
    """Catches a 13312 x 6656 store file read as a whole sphere (PR 231's mis-framed views) or a
    file of another size padded as if it were 13/16."""
    assert ntr.source_kind((13312, 6656), (16384, 8192)) == 'padded'
    assert ntr.source_kind((16384, 8192), (16384, 8192)) == 'full'
    assert ntr.source_kind((13312, 6656), (13312, 6656)) == 'full'
    assert ntr.source_kind((8192, 4096), (16384, 8192)) == 'other_size'
    assert ntr.source_kind((13312, 6656), (16384, 8191)) == 'other_size'


def test_only_the_one_truncated_size_is_padded():
    """Catches any 13:16 size pair read as truncated (review 1, S3). 6656 x 3328 is also the full
    size of an older pano one zoom level down, so padding it into 8192 x 4096 would be a guess."""
    assert ntr.source_kind((6656, 3328), (8192, 4096)) == 'other_size'
    assert ntr.source_kind((3328, 1664), (4096, 2048)) == 'other_size'
    assert ntr.padded_frame_size(6656, 3328) is None
    assert ntr.padded_frame_size(13312, 6656) == (16384, 8192)


def test_view_black_fraction_geometry():
    """Catches the missing region placed on the wrong side or the pitch sign flipped: the nadir
    cut costs every view about 14%; the missing columns are 112.5-180 deg right of the centre."""
    assert abs(ntr.view_black_fraction(0.0) - 0.14) < 0.01
    assert abs(ntr.view_black_fraction(270.0) - 0.14) < 0.01      # left: present columns
    assert ntr.view_black_fraction(146.25) > 0.6                    # centre of the missing band
    assert ntr.view_black_fraction(90.0) > ntr.view_black_fraction(0.0)


def test_usd_per_view_uses_measured_batch_rows_only():
    """Catches estimates or submit rows counted as spend."""
    rows = [{'kind': 'batch_submitted', 'usd': 0.0, 'estimate_usd': 5.0},
            {'kind': 'batch', 'usd': 1.0, 'n_succeeded': 500},
            {'kind': 'batch', 'usd': 1.0, 'n_succeeded': 500}]
    assert nt.usd_per_view(rows) == 2.0 / 1000
    assert nt.usd_per_view([]) is None


def test_teacher_view_id_carries_city():
    assert nt.teacher_view_id('seattle-wa', 'abc', 12, 'left') == 'seattle-wa__gsv_abc_12_left'


def test_custom_id_fits_the_batches_api():
    """Catches a long city + pano id + street id going over the API's 64-character custom_id."""
    import re
    v = 'west-chester-pa__gsv_' + 'A' * 22 + '_1234567_right'
    c = nt.custom_id(v)
    assert re.fullmatch(r'[A-Za-z0-9_-]{1,64}', c) and c == nt.custom_id(v)
    assert c != nt.custom_id(v.replace('right', 'left'))
