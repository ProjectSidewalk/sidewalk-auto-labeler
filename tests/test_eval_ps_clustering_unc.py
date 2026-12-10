"""eval_ps_clustering.unc_partition (#215): the range-aware distance inside the harness.

Needs the analysis-only deps (pandas, scipy, haversine), so CI skips it, as it skips the
other eval_ps_clustering tests.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('pandas')
pytest.importorskip('scipy')
pytest.importorskip('haversine')

import pandas as pd  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_ps_clustering as epc  # noqa: E402
import ps_placement  # noqa: E402
import uncertainty_distance as ud  # noqa: E402

ILLUSTRATIVE = {'gsv': 2.0, 'mapillary': 2.0}   # not a fitted value


def synthetic_labels(n_panos=60, per_pano=3, seed=0, regions=2, source='mapillary'):
    """Labels as the server would hold them: panos along two streets in runs of ten
    (55 m gaps between runs, so a region splits into several blocks), each labelling a few
    points 3-20+ m away, placed with the server's own estimator."""
    rng = np.random.default_rng(seed)
    rows = []
    w, h = 4096, 2048
    lid = 0
    for k in range(n_panos):
        lat = 47.0 + (k % 30) * 4e-5 + ((k % 30) // 10) * 5e-4
        lng = -122.0 + (k // 30) * 3e-4
        heading = float(rng.uniform(0, 360))
        for _ in range(per_pano):
            px = int(rng.integers(0, w))
            py = int(rng.integers(1060, 1500))       # ~3 to ~45 degrees down
            llat, llng = ps_placement.label_latlng(lat, lng, px, py, w, h, heading)
            lid += 1
            rows.append({'label_id': lid, 'user_id': 'ai', 'pano_id': f'p{k}',
                         'region_id': k % regions, 'lat': llat, 'lng': llng,
                         'pano_x': px, 'pano_y': py, 'pano_width': w, 'pano_height': h,
                         'camera_heading': heading, 'pano_source': source,
                         'estimator_placed': True})
    return pd.DataFrame(rows)


def same_partition(a, b):
    """True when two cluster-id arrays group the rows identically (ids may differ)."""
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def test_blocked_equals_dense():
    lab = synthetic_labels()
    stats = {}
    blocked = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE, stats=stats)
    assert stats['n_blocks'] > 2           # the blocking actually splits something
    dense = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE, blocked=False)
    assert same_partition(blocked, dense)


def test_every_label_assigned_and_no_same_pano_pair_shares_a_cluster():
    lab = synthetic_labels(seed=1)
    cl = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)
    assert (cl >= 1).all() and len(cl) == len(lab)
    seen = {}
    for c, (u, p) in zip(cl, zip(lab['user_id'], lab['pano_id'])):
        assert (c, u, p) not in seen
        seen[(c, u, p)] = True


def test_zero_growth_equals_the_deployed_rule():
    for seed in (2, 3):
        lab = synthetic_labels(seed=seed)
        ps = epc.ps_partition(lab, [epc.PS_THRESHOLD_KM])[epc.PS_THRESHOLD_KM]
        unc = epc.unc_partition(lab, sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0})
        assert same_partition(ps, unc)


def test_growth_only_merges_here():
    # On this layout the range term only ever joins clusters (complete linkage is not
    # monotone in general, so this is a property of the fixture, checked as a sanity
    # signal that the arm does something): fewer or equal clusters, at least one fewer.
    lab = synthetic_labels(seed=4, per_pano=4)
    ps = epc.ps_partition(lab, [epc.PS_THRESHOLD_KM])[epc.PS_THRESHOLD_KM]
    unc = epc.unc_partition(lab, sigma_theta_deg={'gsv': 4.0, 'mapillary': 4.0})
    assert len(set(unc.tolist())) < len(set(ps.tolist()))


def test_stats_count_fallback_reasons():
    lab = synthetic_labels(seed=5)
    lab.loc[lab.index[:5], 'estimator_placed'] = False
    lab.loc[lab.index[5:8], 'pano_source'] = 'infra3d'
    stats = {}
    epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE, stats=stats)
    assert stats['fallback']['not_estimator'] == 5
    assert stats['fallback']['source'] == 3
    assert stats['n_labels'] == len(lab)


def test_raw_streetlevel_source_reads_as_gsv_only_on_the_synthesized_path():
    assert epc.ps_pano_source('launch', streetlevel=True) == 'gsv'
    assert epc.ps_pano_source('mapillary') == 'mapillary'
    assert epc.ps_pano_source('panoramax') == 'panoramax'
    assert epc.ps_pano_source(None) is None
    assert epc.ps_pano_source(float('nan')) is None
    for raw in ('launch', 'Mapillary'):      # a live pull never serves these
        with pytest.raises(SystemExit):
            epc.ps_pano_source(raw)


def test_unknown_live_source_is_refused_and_streetlevel_is_opt_in():
    lab = synthetic_labels(source='launch')
    with pytest.raises(SystemExit):
        epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)
    as_gsv = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE, streetlevel_sources=True)
    lab['pano_source'] = 'gsv'
    assert same_partition(as_gsv, epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE))


@pytest.mark.parametrize('bad', [np.nan, None, 'False'])
def test_estimator_placed_is_never_coerced(bad):
    lab = synthetic_labels()
    col = lab['estimator_placed'].astype(object)
    col.iloc[:5] = bad
    lab['estimator_placed'] = col
    with pytest.raises(SystemExit):
        epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)


def ray_labels(offset_east_m, offset_north_m, heading=90.0, users=('u', 'u')):
    """Two labels from two panos whose rays both point along `heading` (pano_x at the
    centre column): A seen at 5 m, B at 13.5 m, B placed (offset_east, offset_north) from A.
    Positions are given directly; only the pixels carry the rays."""
    w, h = 4096, 2048

    def py(r):
        return int(round((math.degrees(math.atan(ud.CAMERA_HEIGHT_M / r)) + 90.0) * h / 180.0))

    m = 111195.08
    rows = []
    for k, (e, n, r) in enumerate(((0.0, 0.0, 5.0), (offset_east_m, offset_north_m, 13.5))):
        rows.append({'label_id': k + 1, 'user_id': users[k], 'pano_id': f'p{k}', 'region_id': 0,
                     'lat': 47.0 + n / m, 'lng': -122.0 + e / (m * math.cos(math.radians(47.0))),
                     'pano_x': w // 2, 'pano_y': py(r), 'pano_width': w, 'pano_height': h,
                     'camera_heading': heading, 'pano_source': 'mapillary',
                     'estimator_placed': True})
    return pd.DataFrame(rows)


def test_merge_follows_the_ray_direction_from_the_pixels():
    # Rays point east (heading 90, centre column). 9 m apart ALONG them: the far label's
    # range error lets the pair merge. 9 m ACROSS them: it does not. Pins the wiring from
    # camera_heading, pano_x and pano_y to the ray (review 1 of PR 217, finding 3).
    along = ray_labels(9.0, 0.0)
    across = ray_labels(0.0, 9.0)
    unc_along = epc.unc_partition(along, sigma_theta_deg=ILLUSTRATIVE)
    unc_across = epc.unc_partition(across, sigma_theta_deg=ILLUSTRATIVE)
    assert unc_along[0] == unc_along[1]
    assert unc_across[0] != unc_across[1]
    ps = epc.ps_partition(along, [epc.PS_THRESHOLD_KM])[epc.PS_THRESHOLD_KM]
    assert ps[0] != ps[1]


def test_two_users_on_one_pano_may_share_a_cluster():
    lab = ray_labels(3.0, 0.0, users=('u', 'v'))
    lab['pano_id'] = 'same'
    cl = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)
    assert cl[0] == cl[1]
    lab['user_id'] = 'u'
    cl = epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)
    assert cl[0] != cl[1]


def test_sigma0_is_passed_through():
    # unc_core with a floor far under sigma_iso splits what unc keeps together.
    lab = synthetic_labels(seed=6)
    unc = epc.unc_partition(lab, sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0})
    core = epc.unc_partition(lab, sigma_theta_deg={'gsv': 0.0, 'mapillary': 0.0},
                             sigma0_m=0.3)
    assert len(set(core.tolist())) > len(set(unc.tolist()))


def test_stats_use_the_sigma_theta_passed_in():
    lab = synthetic_labels(seed=7, source='gsv')
    stats = {}
    epc.unc_partition(lab, sigma_theta_deg={'gsv': None, 'mapillary': 1.0}, stats=stats)
    assert stats['fallback']['source'] == len(lab)


def test_missing_estimator_column_is_refused():
    lab = synthetic_labels().drop(columns=['estimator_placed'])
    with pytest.raises(SystemExit):
        epc.unc_partition(lab, sigma_theta_deg=ILLUSTRATIVE)


def test_threshold_beyond_the_pair_cap_is_refused():
    with pytest.raises(ValueError):
        epc.unc_partition(synthetic_labels(), threshold_km=0.016,
                          sigma_theta_deg=ILLUSTRATIVE)
    assert math.isclose(epc.UNC_BLOCK_RADIUS_M, 15.5)
