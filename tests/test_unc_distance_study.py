"""scripts/unc_distance_study.py fit (#215): the likelihood, the pair building, the bands.

Synthetic pairs only (the real fit reads runs/ and the RampNet benchmark, which CI has not
got). Needs scipy, so CI skips it, as it skips the other analysis-script tests.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('scipy')

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import unc_distance_study as uds  # noqa: E402
import uncertainty_distance as ud  # noqa: E402

TRUE_S0, TRUE_ST = 0.4, 2.0
CAP = 12.0


def synthetic_pairs(n, eps=0.0, mode='clean', seed=0, s0=TRUE_S0, st=TRUE_ST, cap=CAP,
                    r_lo=4.0, r_hi=20.0):
    """Pairs drawn from the model in the server frame, flat ranges uniform in [r_lo, r_hi],
    random bearings. A share eps is wrong: 'uniform' redraws it uniformly over the 2*cap
    disc (the mixture's own background), 'neighbour' shifts it 3-9 m in a random direction
    (a neighbouring ramp, which is what real wrong pairs mostly are). Pairs beyond 2*cap
    are dropped, as the association cap would."""
    rng = np.random.default_rng(seed)
    ri, rj = rng.uniform(r_lo, r_hi, n), rng.uniform(r_lo, r_hi, n)
    bi, bj = rng.uniform(0, 360, n), rng.uniform(0, 360, n)
    a = np.full(n, 2 * s0 * s0)
    b = np.zeros(n)
    c = a.copy()
    for r, brg in ((ri, bi), (rj, bj)):
        al2 = ((r * r + uds.H0 ** 2) / uds.H0 * math.radians(st)) ** 2
        ux, uy = np.sin(np.radians(brg)), np.cos(np.radians(brg))
        a, b, c = a + al2 * ux * ux, b + al2 * ux * uy, c + al2 * uy * uy
    l11 = np.sqrt(a)
    l21 = b / l11
    l22 = np.sqrt(c - l21 * l21)
    z1, z2 = rng.standard_normal(n), rng.standard_normal(n)
    dx, dy = l11 * z1, l21 * z1 + l22 * z2
    wrong = rng.random(n) < eps
    ang = rng.uniform(0, 2 * math.pi, n)
    if mode == 'uniform':
        rr = 2 * cap * np.sqrt(rng.random(n))
        dx = np.where(wrong, rr * np.cos(ang), dx)
        dy = np.where(wrong, rr * np.sin(ang), dy)
    elif mode == 'neighbour':
        rr = rng.uniform(3, 9, n)
        dx = np.where(wrong, dx + rr * np.cos(ang), dx)
        dy = np.where(wrong, dy + rr * np.sin(ang), dy)
    keep = np.hypot(dx, dy) <= 2 * cap
    return {'dx': dx[keep], 'dy': dy[keep], 'ri': ri[keep], 'bi': bi[keep], 'rj': rj[keep],
            'bj': bj[keep], 'w': np.ones(int(keep.sum()))}


AREA = uds.bg_area(CAP, 2.0)


def test_clean_pairs_recover_sigma_theta():
    fit = uds.fit_joint({'c': synthetic_pairs(5000)}, AREA)
    assert fit['sigma_theta_deg'] == pytest.approx(TRUE_ST, rel=0.10)
    assert fit['cities']['c']['sigma0_m'] == pytest.approx(TRUE_S0, rel=0.10)
    assert fit['converged']


def test_uniform_wrong_pairs_mixture_recovers_plain_gaussian_does_not():
    pairs = synthetic_pairs(20000, eps=0.15, mode='uniform', seed=1)
    mix = uds.fit_joint({'c': pairs}, AREA)
    plain = uds.fit_joint({'c': pairs}, AREA, mixture=False)
    assert mix['sigma_theta_deg'] == pytest.approx(TRUE_ST, rel=0.10)
    assert mix['cities']['c']['eps'] == pytest.approx(0.15, abs=0.03)
    # The plain Gaussian absorbs the wrong pairs into its floor: sigma0 is off by far more
    # than 25%. Its sigma_theta is off less (here about -10%), and further from the truth
    # than the mixture's.
    assert abs(plain['cities']['c']['sigma0_m'] - TRUE_S0) > 0.25 * TRUE_S0
    assert abs(plain['sigma_theta_deg'] - TRUE_ST) > abs(mix['sigma_theta_deg'] - TRUE_ST)


def test_neighbouring_ramp_pairs_lean_the_fit_up_by_at_most_15_percent():
    # The known upward lean (docs/uncertainty-distance.md): wrong pairs that are a nearby
    # ramp, not a uniform background, inflate sigma_theta. Pinned, not hidden.
    for seed in (2, 3):
        fit = uds.fit_joint({'c': synthetic_pairs(20000, eps=0.15, mode='neighbour',
                                                  seed=seed)}, AREA)
        assert TRUE_ST < fit['sigma_theta_deg'] <= 1.15 * TRUE_ST


def test_far_band_ignores_near_pairs():
    far = synthetic_pairs(4000, seed=4, r_lo=12.0, r_hi=20.0)
    near = synthetic_pairs(4000, seed=5, st=6.0, r_lo=4.0, r_hi=11.9)   # wildly different
    both = uds.concat_pairs([far, near])
    assert len(uds.band(both, 'far')['dx']) == len(far['dx'])
    a = uds.fit_joint({'c': uds.band(far, 'far')}, AREA)
    b = uds.fit_joint({'c': uds.band(both, 'far')}, AREA)
    assert a['sigma_theta_deg'] == pytest.approx(b['sigma_theta_deg'], abs=1e-9)
    assert uds.fit_joint({'c': both}, AREA)['sigma_theta_deg'] > a['sigma_theta_deg'] + 0.5


def test_band_uses_the_longer_range():
    p = {'dx': np.zeros(3), 'dy': np.zeros(3), 'ri': np.array([5.0, 12.0, 13.0]),
         'bi': np.zeros(3), 'rj': np.array([11.99, 3.0, 4.0]), 'bj': np.zeros(3),
         'w': np.ones(3)}
    assert uds.band(p, 'far')['ri'].tolist() == [12.0, 13.0]
    with pytest.raises(ValueError):
        uds.band(p, 'near')


def test_cities_weigh_equally_and_site_pooling_does_not():
    small = synthetic_pairs(3000, seed=6, st=1.2)
    big = synthetic_pairs(3000, seed=7, st=2.4)
    big3 = {k: (v * 3 if k == 'w' else v) for k, v in big.items()}   # same pairs, 3x weight
    eq1 = uds.fit_joint({'a': small, 'b': big}, AREA)
    eq3 = uds.fit_joint({'a': small, 'b': big3}, AREA)
    assert eq1['sigma_theta_deg'] == pytest.approx(eq3['sigma_theta_deg'], abs=1e-3)
    pooled = uds.fit_joint({'a': small, 'b': big3}, AREA, weighting='site')
    assert pooled['sigma_theta_deg'] > eq3['sigma_theta_deg'] + 0.1


def test_site_pairs_weigh_two_over_n():
    p = uds.site_pairs([(0, 0, 5, 0), (1, 0, 6, 0), (2, 0, 7, 0), (3, 0, 8, 0)])
    assert len(p['w']) == 6 and p['w'].sum() == pytest.approx(3.0)
    assert uds.site_pairs([(0, 0, 5, 0)])['w'].size == 0


def test_fuse_params_gate_on_and_off():
    fs = pytest.importorskip('fuse_sites')
    off = uds.fuse_params(12.0, 'off')
    on = uds.fuse_params(8.0, 'on')
    assert math.isinf(off.gate_chi2) and math.isinf(off.residual_per_dof_max)
    assert on.gate_chi2 == fs.FuseParams().gate_chi2
    assert on.residual_per_dof_max == fs.FuseParams().residual_per_dof_max
    for p in (off, on):
        assert p.camera_height_m == ud.CAMERA_HEIGHT_M and p.apply_pose == fs.POSE_OFF
        assert p.min_confidence == 0.55 and p.mask_rig
    assert off.max_match_m == 12.0 and on.max_match_m == 8.0
    with pytest.raises(ValueError):
        uds.fuse_params(12.0, 'maybe')


def _site(site_id, lat, lng, members):
    return {'site_id': site_id, 'lat': lat, 'lng': lng,
            'members': [{'pano_id': p, 'det_index': i, 'confidence': c}
                        for p, i, c in members]}


def test_city_pairs_from_sites_holdout_support_and_tier():
    near_bench = uds.HoldOut(np.array([[47.0, -122.0]]))
    dep_10m = math.degrees(math.atan(uds.H0 / 10.0))
    dep_25m = math.degrees(math.atan(uds.H0 / 25.0))
    placed = {('a', 0): (47.01, -122.0, 0.0, dep_10m, 'gsv'),
              ('b', 0): (47.01 + 2e-5, -122.0, 90.0, dep_10m, 'gsv'),
              ('c', 0): (47.01, -122.0 + 2e-5, 180.0, dep_25m, 'gsv'),   # beyond support
              ('d', 0): (47.0, -122.0, 0.0, dep_10m, 'gsv'),
              ('e', 0): (47.0, -122.0, 0.0, dep_10m, 'gsv')}
    sites = [_site(0, 47.01, -122.0, [('a', 0, 0.9), ('b', 0, 0.6), ('c', 0, 0.7),
                                      ('z', 3, 0.2)]),            # below tier: support only
             _site(1, 47.0, -122.0, [('d', 0, 0.9), ('e', 0, 0.9)])]   # held out
    pairs, diag = uds.city_pairs_from_sites(sites, placed, near_bench)
    assert diag['sites_held_out'] == 1 and diag['sites_used'] == 1
    assert diag['members_beyond_support'] == 1 and diag['members_in_tier'] == 3
    assert len(pairs['dx']) == 1 and pairs['w'][0] == pytest.approx(1.0)
    assert pairs['dy'][0] == pytest.approx(2e-5 * math.pi / 180 * uds.M_PER_RAD, rel=1e-6)
    with pytest.raises(SystemExit):
        uds.city_pairs_from_sites([_site(2, 47.02, -122.0, [('a', 0, 0.9), ('q', 1, 0.9)])],
                                  placed, near_bench)


def test_richmond_and_laurens_never_fit():
    fit = {c for cities in uds.FIT_CITIES.values() for c in cities}
    assert not fit & set(uds.NEVER_FIT)
    assert 'richmond' in uds.NEVER_FIT
