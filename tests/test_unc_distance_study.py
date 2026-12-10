"""scripts/unc_distance_study.py fit (#215): the likelihood, the pair building, the bands.

Synthetic pairs only (the real fit reads runs/ and the RampNet benchmark, which CI has not
got). Needs scipy; CI has it (scikit-image pulls it in), so these run there.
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
    p = {'dx': np.zeros(4), 'dy': np.zeros(4), 'ri': np.array([5.0, 12.0, 13.0, 4.0]),
         'bi': np.zeros(4), 'rj': np.array([11.99, 3.0, 4.0, 15.0]), 'bj': np.zeros(4),
         'w': np.ones(4)}
    assert uds.band(p, 'far')['ri'].tolist() == [12.0, 13.0, 4.0]   # rj longer counts too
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
    assert p['dx'].tolist() == [1.0, 2.0, 3.0, 1.0, 2.0, 1.0]   # j minus i, east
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
              ('b', 0): (47.01 + 2e-5, -122.0 + 3e-5, 90.0, dep_10m, 'gsv'),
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
    # east: positive, scaled by cos(site latitude)
    assert pairs['dx'][0] == pytest.approx(
        3e-5 * math.pi / 180 * math.cos(math.radians(47.01)) * uds.M_PER_RAD, rel=1e-6)
    with pytest.raises(SystemExit):
        uds.city_pairs_from_sites([_site(2, 47.02, -122.0, [('a', 0, 0.9), ('q', 1, 0.9)])],
                                  placed, near_bench)


def test_richmond_and_laurens_never_fit():
    fit = {c for cities in uds.FIT_CITIES.values() for c in cities}
    assert not fit & set(uds.NEVER_FIT)
    assert 'richmond' in uds.NEVER_FIT


def test_doctests_run():
    import doctest
    assert doctest.testmod(uds).failed == 0


def test_holdout_radius():
    h = uds.HoldOut(np.array([[47.0, -122.0]]))
    north = 1.0 / uds.M_PER_RAD * 180 / math.pi      # degrees of latitude per metre
    assert h.near(47.0 + 45 * north, -122.0)
    assert not h.near(47.0 + 55 * north, -122.0)
    assert uds.HOLDOUT_M == 50.0


@pytest.mark.parametrize('lat0', [47.0, -23.55])
def test_fit_model_equals_the_module_distance(lat0):
    # The fit's pair likelihood and the clustering distance must be one model: for a floor of
    # sigma_iso, d_eq = sqrt(2 sigma_iso^2 * delta^T (Sigma_i + Sigma_j)^-1 delta).
    rng = np.random.default_rng(8)
    n = 12
    e, nn = rng.uniform(-5, 5, n), rng.uniform(-5, 5, n)
    lat = lat0 + nn / uds.M_PER_RAD * 180 / math.pi
    lng = -46.6 + e / (uds.M_PER_RAD * math.cos(math.radians(lat0))) * 180 / math.pi
    brg = rng.uniform(0, 360, n)
    dep = rng.uniform(7.0, 40.0, n)
    st = 1.7
    d = ud.condensed_km(lat, lng, np.array(['u'] * n, dtype=object),
                        np.array([f'p{k}' for k in range(n)], dtype=object), brg, dep,
                        np.array(['mapillary'] * n, dtype=object), np.ones(n, bool), 0.0075,
                        {'mapillary': st})
    iu, ju = np.triu_indices(n, 1)
    r = ud.flat_range_m(dep)
    pairs = {'dx': e[ju] - e[iu], 'dy': nn[ju] - nn[iu], 'ri': r[iu], 'bi': brg[iu],
             'rj': r[ju], 'bj': brg[ju], 'w': np.ones(len(iu))}
    iso = ud.sigma_iso_m(0.0075)
    q, _det = uds.pair_quadform(pairs, iso, st)
    assert np.allclose(d * 1000, np.sqrt(2 * iso * iso * q), rtol=1e-5)


def _grid():
    """A small synthetic grid where every pre-registered choice moves the answer: each
    (cap, gate) cell has its own true sigma_theta, the primary cell has near-band pairs
    from a very different one, 10% uniform wrong pairs (so the background radius matters),
    and city 'b' is large and steep (so city-equal != site-pooled, and 'b' alone is the
    highest value in the sensitivity set)."""
    grid = {}
    for ci, cap in enumerate(uds.CAPS_M):
        for gate in uds.GATES:
            base = 1.0 + 0.25 * ci + (0.4 if gate == 'on' else 0.0)
            cell = {}
            for src_k, src in enumerate(uds.SOURCES):
                seed = 100 * ci + 10 * (gate == 'on') + src_k
                a = synthetic_pairs(500, eps=0.1, mode='uniform', seed=seed, st=base,
                                    r_lo=12.0, r_hi=20.0)
                steep = 2.5 if (cap, gate) == (12.0, 'off') else 1.2
                b = synthetic_pairs(1500, eps=0.1, mode='uniform', seed=seed + 5,
                                    st=base + steep, r_lo=12.0, r_hi=20.0)
                if (cap, gate) == (12.0, 'off'):
                    near = synthetic_pairs(500, seed=seed + 7, st=5.0, r_lo=4.0, r_hi=11.5)
                    a = uds.concat_pairs([a, near])
                cell[src] = {'a': a, 'b': b}
            grid[(cap, gate)] = cell
    return grid


def test_fit_everything_follows_the_pre_registration():
    grid = _grid()
    out = uds.fit_everything(grid, log=lambda *_: None)
    for src in uds.SOURCES:
        res = out[src]
        prim = {c: uds.band(v, 'far') for c, v in grid[(12.0, 'off')][src].items()}
        expect = uds.fit_joint(prim, uds.bg_area(12.0, 2.0))
        assert res['primary']['sigma_theta_deg'] == pytest.approx(expect['sigma_theta_deg'],
                                                                  abs=1e-9)
        assert res['frozen_sigma_theta_deg'] == round(expect['sigma_theta_deg'], 2)
        assert res['frozen_sigma_theta_deg'] != round(res['site_pooled']['sigma_theta_deg'], 2)
        sens = ([v['sigma_theta_deg'] for v in res['grid'].values()]
                + [v['sigma_theta_deg'] for v in res['city_alone'].values()]
                + [v['sigma_theta_deg'] for v in res['leave_one_out'].values()]
                + [res['all_range']['sigma_theta_deg']])
        assert len(res['grid']) == 12
        assert res['unc_lo']['sigma_theta_deg'] == round(min(sens), 2)
        assert res['unc_hi']['sigma_theta_deg'] == round(max(sens), 2)
        assert res['unc_hi']['from'] == 'city_alone:b'


def test_procedure_constants_match_the_committed_fit():
    # The CI test in test_uncertainty_distance.py pins the frozen VALUES to fit.json; this
    # pins the PROCEDURE that produced them, so a changed procedure cannot pass silently.
    fit = json.loads((REPO_ROOT / 'runs' / '_pooled' / 'unc_distance' / 'fit.json')
                     .read_text(encoding='utf-8'))
    st = fit['settings']
    assert st['primary'] == uds.PRIMARY
    assert st['far_band_m'] == uds.FAR_BAND_M and st['holdout_m'] == uds.HOLDOUT_M
    assert st['support_range_m'] == ud.SUPPORT_RANGE_M
    assert st['camera_height_m'] == ud.CAMERA_HEIGHT_M and st['min_confidence'] == uds.TIER
    assert tuple(st['caps_m']) == uds.CAPS_M and tuple(st['gates']) == uds.GATES
    assert tuple(st['bg_factors']) == uds.BG_FACTORS
    assert tuple(st['starts_deg']) == uds.STARTS_DEG
    assert tuple(st['bounds']['sigma_theta_deg']) == uds.BOUNDS_ST_DEG
    assert tuple(st['bounds']['sigma0_m']) == uds.BOUNDS_S0_M
    assert tuple(st['bounds']['eps']) == uds.BOUNDS_EPS
    assert {k: tuple(v) for k, v in st['fit_cities'].items()} == uds.FIT_CITIES
    assert tuple(st['never_fit']) == uds.NEVER_FIT


def test_collect_refuses_a_never_fit_city(monkeypatch):
    monkeypatch.setitem(uds.FIT_CITIES, 'mapillary', ('richmond',))
    with pytest.raises(SystemExit):
        uds.collect('/nonexistent', '/nonexistent', log=lambda *_: None)
