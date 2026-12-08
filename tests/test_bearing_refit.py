"""Pure-geometry checks for scripts/bearing_refit.py (no run data, no network)."""
import math

import bearing_refit as br


def _ray(ce, cn, target, s2t=1e-4, s2g=1.0):
    b = math.degrees(math.atan2(target[0] - ce, target[1] - cn)) % 360.0
    return (ce, cn, b, s2t, s2g)


def test_exact_rays_recover_the_point():
    target = (3.0, 12.0)
    rays = [_ray(0, 0, target), _ray(5, 0, target), _ray(10, 0, target)]
    (e, n), ranges = br.bearing_solve(rays)
    assert math.isclose(e, 3.0, abs_tol=1e-9) and math.isclose(n, 12.0, abs_tol=1e-9)
    assert all(r > 0 for r in ranges)


def test_parallel_rays_are_singular():
    assert br.bearing_solve([(0, 0, 10.0, 1e-4, 1.0), (5, 0, 10.0, 1e-4, 1.0)]) is None


def test_b_solution_refuses_rays_meeting_behind_a_camera():
    # Two rays that diverge: their lines cross behind both cameras.
    pos, sp = br.b_solution([(0, 0, 300.0, 1e-4, 1.0), (10, 0, 60.0, 1e-4, 1.0)])
    assert pos is None and sp > 50


def test_azimuth_error_wraps():
    assert math.isclose(br.azimuth_error((0, 0), (0, -1), 179.0), 1.0, abs_tol=1e-9)
    assert math.isclose(br.azimuth_error((0, 0), (0, -1), -179.0), -1.0, abs_tol=1e-9)


def test_preregistered_rules():
    # D = median|az_A| - median|az_B| is POSITIVE when B's errors are smaller
    rows = [{'site_id': i, 'az_a': 4.0 + 0.1 * i, 'az_b': -(1.0 + 0.1 * i)} for i in range(20)]
    d, lo, _hi = br.boot_median_diff(rows, 'az_a', 'az_b', n_boot=200)
    assert d > 0 and lo > 0 and br.rule1_pass(d, lo)
    # rule 1: D >= 0.25 deg AND the CI's lower bound > 0
    assert br.rule1_pass(0.25, 0.01) and not br.rule1_pass(0.24, 0.10)
    assert not br.rule1_pass(1.30, -0.52) and not br.rule1_pass(None, None)
    # rule 2: median B shift < 0.25 x median A shift
    assert br.rule2_pass(1.0, 0.24) and not br.rule2_pass(1.0, 0.25) and not br.rule2_pass(0, 0)
    # overall: rule 1 needs 2 of the 3 open cities (paterson does not vote); rule 2 all 6 cells
    head = [{'city': 'richmond', 'rule1_pass': True}, {'city': 'laurens', 'rule1_pass': False},
            {'city': 'bayonne', 'rule1_pass': False}, {'city': 'paterson', 'rule1_pass': True}]
    cells = [{'city': c, 'rule2_pass': True} for c in br.OPEN_CITIES for _h in (2.0, 3.2)]
    v = br.overall_verdicts(head, cells)
    assert (v['votes'], v['rule1'], v['rule2']) == (1, 'FAIL', 'PASS')
    head[1]['rule1_pass'] = True
    cells[-1]['rule2_pass'] = False
    v = br.overall_verdicts(head, cells)
    assert (v['rule1'], v['robust_cells'], v['rule2']) == ('PASS', 5, 'FAIL')
    assert br.overall_verdicts(head, cells[:5])['rule2'] == 'FAIL'   # a missing cell fails
