"""Fit the along-ray growth of the range-aware clustering distance (#215).

Companion to docs/uncertainty-distance.md (the pre-registration and the results) and to
uncertainty_distance.py (the distance itself). Phase 1a has one subcommand:

  fit   per imagery source, the effective along-ray growth sigma_theta (degrees) that
        uncertainty_distance.SIGMA_THETA_DEG freezes, plus the pre-registered sensitivity
        grid, from same-ramp pairs in cities OTHER than Richmond. Writes
        runs/_pooled/unc_distance/fit.json. Reads results.jsonl and the RampNet benchmark's
        records.jsonl; no network, no ground-truth verdicts, no label is scored.

Same-ramp pairs come from fuse_sites.fuse re-run in the server frame (camera height
uncertainty_distance.CAMERA_HEIGHT_M, flat pose, rig mask on, min_confidence 0.55) with
an association cap of 12 m and fusion's chi-square gate and residual check OFF, so site
membership depends only on the cap, the same-pano cannot-link and the nearest site. Each
member is placed where the server would place it (ps_placement via
eval_ps_clustering.synthesize_labels), and its ray is read from its integer pixel exactly as
uncertainty_distance reads it at use time. A pair is two members of one site whose flat
ranges are both within uncertainty_distance.SUPPORT_RANGE_M; sites within HOLDOUT_M of any
benchmark pano are dropped.

Per pair, the likelihood is a Gaussian-plus-uniform mixture,
    (1 - eps) N(delta; 0, Sigma_i + Sigma_j) + eps / (pi (bg_factor * cap)^2),
    Sigma = sigma0^2 I + (J sigma_theta)^2 u u^T,   J = (r^2 + h0^2) / h0,
with sigma0 and eps free per city and sigma_theta shared per source. A pair weighs 2/n for
a site of n members; cities weigh equally (each city's NLL divided by its total weight).
The frozen value uses far-band pairs only (the longer flat range >= FAR_BAND_M).

Analysis-only deps: numpy and scipy here; `fit` also needs pandas and haversine (through
eval_ps_clustering). None is a pipeline dependency.

Usage:
    python scripts/unc_distance_study.py fit \
        --runs-root runs --benchmark-root ../RampNet/benchmark \
        --out runs/_pooled/unc_distance
"""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import uncertainty_distance as ud  # noqa: E402
from detectors import BENCHMARK_CONFIDENCE  # noqa: E402

try:  # analysis-only dependency, deliberately not in requirements.txt
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f'{exc.name} is missing. This study needs scipy (and, for `fit`, '
                     'pandas and haversine): pip install pandas scipy haversine') from exc

H0 = ud.CAMERA_HEIGHT_M
# Pre-registered fit cities per source (docs/uncertainty-distance.md section 3). Richmond
# is the scoring city and never contributes. Neither Laurens run does either: every one of
# its sites is within HOLDOUT_M of a benchmark pano.
FIT_CITIES = {'mapillary': ('clovis', 'morgantown', 'annapolis'),
              'gsv': ('paterson', 'gainesville', 'sao_paulo', 'bend')}
NEVER_FIT = ('richmond', 'laurens', 'laurens_gsv', 'laurens_mapillary')
SOURCES = tuple(FIT_CITIES)
# The pre-registered settings and the sensitivity grid.
CAPS_M = (8.0, 12.0, 15.0)
GATES = ('off', 'on')
BG_FACTORS = (1.0, 2.0)
PRIMARY = {'cap_m': 12.0, 'gate': 'off', 'bg_factor': 2.0, 'band': 'far'}
FAR_BAND_M = 12.0
HOLDOUT_M = 50.0
TIER = BENCHMARK_CONFIDENCE
# L-BFGS-B, best of these starting sigma_theta values (deg); sigma0 starts at 1 m, eps at
# 0.05.
STARTS_DEG = (0.5, 1.5, 3.0)
BOUNDS_ST_DEG = (0.0, 10.0)
BOUNDS_S0_M = (0.05, 10.0)
BOUNDS_EPS = (1e-4, 0.9)
M_PER_RAD = ud.EARTH_RADIUS_KM * 1000.0
FIT_FILE = 'fit.json'
DEFAULT_OUT = REPO_ROOT / 'runs' / '_pooled' / 'unc_distance'


# ------------------------------------------------------------------ pairs

PAIR_KEYS = ('dx', 'dy', 'ri', 'bi', 'rj', 'bj', 'w')


def empty_pairs():
    return {k: np.zeros(0) for k in PAIR_KEYS}


def concat_pairs(parts):
    """One pair dict from several (e.g. every site of a city)."""
    parts = list(parts)
    if not parts:
        return empty_pairs()
    return {k: np.concatenate([p[k] for p in parts]) for k in PAIR_KEYS}


def site_pairs(members):
    """Pairs of one site. `members`: (east_m, north_m, flat_range_m, bearing_deg) per member,
    each from a different pano, all within support. Each pair weighs 2/n (n members), so a
    site counts n - 1 in total: its pairs are not independent.

    Example:
        >>> p = site_pairs([(0, 0, 5, 0), (1, 0, 6, 90), (0, 2, 7, 180)])
        >>> p['dx'].tolist(), p['dy'].tolist(), round(float(p['w'].sum()), 6)
        ([1.0, 0.0, -1.0], [0.0, 2.0, 2.0], 2.0)
    """
    n = len(members)
    rows = [(members[j][0] - members[i][0], members[j][1] - members[i][1],
             members[i][2], members[i][3], members[j][2], members[j][3])
            for i in range(n) for j in range(i + 1, n)]
    if not rows:
        return empty_pairs()
    a = np.array(rows, dtype=float)
    return {'dx': a[:, 0], 'dy': a[:, 1], 'ri': a[:, 2], 'bi': a[:, 3], 'rj': a[:, 4],
            'bj': a[:, 5], 'w': np.full(len(a), 2.0 / n)}


def band(pairs, which, far_band_m=FAR_BAND_M):
    """The pairs of one range band: 'far' keeps pairs whose LONGER flat range is at least
    far_band_m (where the along-ray term is large enough to change a merge); 'all' keeps
    every pair. Weights are not renormalised: a site's 2/n is set by its member count."""
    if which == 'all':
        return pairs
    if which != 'far':
        raise ValueError(f'band must be far or all, got {which!r}')
    keep = np.maximum(pairs['ri'], pairs['rj']) >= far_band_m
    return {k: v[keep] for k, v in pairs.items()}


# ------------------------------------------------------------------ likelihood

def pair_quadform(pairs, sigma0_m, sigma_theta_deg):
    """(q, det): delta^T (Sigma_i + Sigma_j)^-1 delta and the covariance determinant, per
    pair, for the model Sigma = sigma0^2 I + (J sigma_theta)^2 u u^T."""
    st = math.radians(sigma_theta_deg)
    a = np.full(len(pairs['dx']), 2.0 * sigma0_m ** 2)
    b = np.zeros(len(a))
    c = a.copy()
    for r, brg in ((pairs['ri'], pairs['bi']), (pairs['rj'], pairs['bj'])):
        rad = np.radians(brg)
        ux, uy = np.sin(rad), np.cos(rad)
        a2 = ((r * r + H0 * H0) / H0 * st) ** 2
        a = a + a2 * ux * ux
        b = b + a2 * ux * uy
        c = c + a2 * uy * uy
    det = a * c - b * b
    dx, dy = pairs['dx'], pairs['dy']
    return (c * dx * dx - 2.0 * b * dx * dy + a * dy * dy) / det, det


def pair_nll(pairs, sigma0_m, sigma_theta_deg, eps, bg_area_m2):
    """Weighted negative log-likelihood of one city's pairs under the mixture (eps = 0 is
    the plain Gaussian)."""
    q, det = pair_quadform(pairs, sigma0_m, sigma_theta_deg)
    g = np.exp(-0.5 * q) / (2.0 * math.pi * np.sqrt(det))
    like = (1.0 - eps) * g + eps / bg_area_m2
    return float(-(pairs['w'] * np.log(np.maximum(like, 1e-300))).sum())


def bg_area(cap_m, bg_factor):
    """Area (m^2) of the disc the uniform background spreads over: radius bg_factor * cap."""
    return math.pi * (bg_factor * cap_m) ** 2


def fit_joint(city_pairs, area_m2, weighting='city', mixture=True, starts=STARTS_DEG):
    """Fit one shared sigma_theta (deg) with sigma0 (and eps, when mixture) per city.

    weighting='city' divides each city's NLL by its total pair weight so cities count
    equally; 'site' sums them (each site counts n - 1). Bounded L-BFGS-B from each start in
    `starts`; the lowest objective wins. Returns a dict with sigma_theta_deg, per-city
    sigma0_m / eps / n_pairs / weight, the objective, and convergence.
    """
    names = sorted(c for c, p in city_pairs.items() if len(p['dx']))
    if not names:
        raise ValueError('no pairs to fit')
    per = 2 if mixture else 1
    weights = {c: float(city_pairs[c]['w'].sum()) for c in names}

    def objective(x):
        total = 0.0
        for k, c in enumerate(names):
            s0 = x[1 + per * k]
            eps = x[2 + per * k] if mixture else 0.0
            nll = pair_nll(city_pairs[c], s0, x[0], eps, area_m2)
            total += nll / weights[c] if weighting == 'city' else nll
        return total

    bounds = [BOUNDS_ST_DEG] + [BOUNDS_S0_M, BOUNDS_EPS][:per] * len(names)
    best = None
    for st0 in starts:
        x0 = [st0] + ([1.0, 0.05][:per] * len(names))
        res = minimize(objective, x0, method='L-BFGS-B', bounds=bounds)
        if best is None or res.fun < best[0].fun:
            best = (res, st0)
    res, st0 = best
    return {
        'sigma_theta_deg': float(res.x[0]),
        'cities': {c: {'sigma0_m': float(res.x[1 + per * k]),
                       'eps': float(res.x[2 + per * k]) if mixture else 0.0,
                       'n_pairs': int(len(city_pairs[c]['dx'])),
                       'weight': weights[c]}
                   for k, c in enumerate(names)},
        'objective': float(res.fun), 'converged': bool(res.success),
        'message': str(res.message), 'best_start_deg': st0,
        'weighting': weighting, 'mixture': mixture,
    }


# ------------------------------------------------------------------ real data

def fuse_params(cap_m, gate):
    """FuseParams for one grid cell, in the server frame. gate='on' keeps fusion's default
    chi-square gate and residual check; 'off' disables both."""
    import fuse_sites as fs
    default = fs.FuseParams()
    on = gate == 'on'
    if gate not in GATES:
        raise ValueError(f'gate must be one of {GATES}, got {gate!r}')
    return fs.FuseParams(min_confidence=TIER, max_match_m=cap_m, mask_rig=True,
                         gate_chi2=default.gate_chi2 if on else math.inf,
                         residual_per_dof_max=default.residual_per_dof_max if on else math.inf,
                         camera_height_m=H0, apply_pose=fs.POSE_OFF)


def benchmark_panos(benchmark_root, city):
    """(lat, lng) array of every pano in the city's RampNet benchmark bundle, and the
    records file (for its sha256). A missing bundle is refused: the hold-out needs it."""
    path = Path(benchmark_root) / city / 'records.jsonl'
    if not path.exists():
        raise SystemExit(f'{path}: no benchmark records, so the {HOLDOUT_M:.0f} m hold-out '
                         'cannot be applied')
    pts = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                p = json.loads(line)['pano']
                pts.append((p['lat'], p['lng']))
    return np.array(pts, dtype=float), path


class HoldOut:
    """Is a point within HOLDOUT_M of any benchmark pano? (equirectangular about the
    city's benchmark centroid: centimetres at these distances)."""

    def __init__(self, pts):
        self.lat0 = math.radians(float(pts[:, 0].mean()))
        self.tree = cKDTree(self._xy(pts[:, 0], pts[:, 1]))

    def _xy(self, lat, lng):
        return np.column_stack([np.radians(lng) * math.cos(self.lat0) * M_PER_RAD,
                                np.radians(lat) * M_PER_RAD])

    def near(self, lat, lng, radius_m=HOLDOUT_M):
        d, _ = self.tree.query(self._xy(np.array([lat]), np.array([lng])))
        return bool(d[0] < radius_m)


def server_placements(results_path):
    """{(pano_id, det_index): (lat, lng, bearing_deg, depression_deg, pano_source)} for
    every detection the server would hold at the tier: rig-masked, at its integer pixel,
    placed by ps_placement (eval_ps_clustering.synthesize_labels)."""
    import eval_ps_clustering as epc
    labels, det_of = epc.synthesize_labels(results_path, TIER)
    brg, dep = ud.ray_from_pixel(labels['pano_x'].to_numpy(float),
                                 labels['pano_y'].to_numpy(float),
                                 labels['pano_width'].to_numpy(float),
                                 labels['pano_height'].to_numpy(float),
                                 labels['camera_heading'].to_numpy(float))
    out = {}
    for k, lid in enumerate(labels['label_id'].tolist()):
        out[det_of[lid]] = (float(labels['lat'].iat[k]), float(labels['lng'].iat[k]),
                            float(brg[k]), float(dep[k]),
                            epc.ps_pano_source(labels['pano_source'].iat[k], streetlevel=True))
    return out


def city_pairs_from_sites(sites_json, placed, holdout, support_m=ud.SUPPORT_RANGE_M):
    """(pairs, diagnostics) for one city's fused sites (site_to_json dicts).

    Members below the tier are support only and never enter. Each kept member must be in
    `placed` (the server holds it); a missing one is an error, not a skip."""
    parts = []
    diag = {'sites_multi_pano': 0, 'sites_held_out': 0, 'sites_used': 0,
            'members_in_tier': 0, 'members_beyond_support': 0, 'sources': {}}
    for s in sites_json:
        ms = [m for m in s['members'] if m['confidence'] >= TIER]
        if len({m['pano_id'] for m in ms}) < 2:
            continue
        diag['sites_multi_pano'] += 1
        if holdout.near(s['lat'], s['lng']):
            diag['sites_held_out'] += 1
            continue
        if len({m['pano_id'] for m in ms}) != len(ms):
            raise SystemExit(f"site {s['site_id']}: two members from one pano; the "
                             'cannot-link should forbid that')
        lat0 = math.radians(s['lat'])
        kept = []
        for m in ms:
            key = (m['pano_id'], m['det_index'])
            if key not in placed:
                raise SystemExit(f'member {key} has no server placement; the fusion and '
                                 'the synthesized labels disagree on the tier or rig mask')
            lat, lng, brg, dep, src = placed[key]
            diag['members_in_tier'] += 1
            diag['sources'][src] = diag['sources'].get(src, 0) + 1
            r = float(ud.flat_range_m(dep))
            if not r <= support_m:
                diag['members_beyond_support'] += 1
                continue
            kept.append((math.radians(lng - s['lng']) * math.cos(lat0) * M_PER_RAD,
                         math.radians(lat - s['lat']) * M_PER_RAD, r, brg))
        if len(kept) < 2:
            continue
        diag['sites_used'] += 1
        parts.append(site_pairs(kept))
    pairs = concat_pairs(parts)
    d = np.hypot(pairs['dx'], pairs['dy'])
    far = np.maximum(pairs['ri'], pairs['rj']) >= FAR_BAND_M
    diag.update({
        'pairs_all': int(len(d)), 'pairs_far': int(far.sum()),
        'weight_all': float(pairs['w'].sum()), 'weight_far': float(pairs['w'][far].sum()),
        'share_members_beyond_support': (diag['members_beyond_support']
                                         / diag['members_in_tier']
                                         if diag['members_in_tier'] else None),
        'pair_dist_m_p50': float(np.median(d)) if len(d) else None,
        'pair_dist_m_p90': float(np.percentile(d, 90)) if len(d) else None,
        'share_pairs_over_7_5m': float(np.mean(d > 7.5)) if len(d) else None,
    })
    return pairs, diag


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_state():
    """(HEAD sha, clean?) of this checkout, so fit.json names the code that produced it."""
    def run(*args):
        return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=False).stdout.strip()
    return run('rev-parse', 'HEAD'), run('status', '--porcelain', '--untracked-files=no') == ''


def collect(runs_root, benchmark_root, log=print):
    """{(cap, gate): {source: {city: pairs}}} for the whole grid, plus per-city
    provenance and diagnostics."""
    import fuse_sites as fs
    grid = {(cap, gate): {src: {} for src in SOURCES} for cap in CAPS_M for gate in GATES}
    cities = {}
    for src, names in FIT_CITIES.items():
        for city in names:
            if city in NEVER_FIT:
                raise SystemExit(f'{city} must never contribute to the fit')
            results = Path(runs_root) / city / 'results.jsonl'
            log(f'[{city}] loading {results}')
            panos, skipped = fs.load_results(results, read_heights=False)
            placed = server_placements(results)
            bench, bench_path = benchmark_panos(benchmark_root, city)
            holdout = HoldOut(bench)
            # Recorded relative to the roots passed in, from the paths actually opened.
            cities[city] = {'source': src,
                            'results': results.relative_to(runs_root).as_posix(),
                            'results_sha256': file_sha256(results),
                            'benchmark_records': bench_path.relative_to(benchmark_root)
                            .as_posix(),
                            'benchmark_records_sha256': file_sha256(bench_path),
                            'n_benchmark_panos': int(len(bench)),
                            'n_panos': len(panos), 'n_skipped_records': int(skipped),
                            'n_server_labels_at_tier': len(placed), 'settings': {}}
            for cap in CAPS_M:
                for gate in GATES:
                    params = fuse_params(cap, gate)
                    sites, frame, _stats = fs.fuse(panos, params)
                    sj = [fs.site_to_json(s, frame) for s in sites]
                    pairs, diag = city_pairs_from_sites(sj, placed, holdout)
                    if diag['sources'] and set(diag['sources']) != {src}:
                        raise SystemExit(f'{city}: members from {sorted(diag["sources"])}, '
                                         f'expected only {src}')
                    grid[(cap, gate)][src][city] = pairs
                    cities[city]['settings'][f'cap{cap:g}_gate{gate}'] = diag
                    log(f'[{city}] cap {cap:g} gate {gate}: {diag["sites_used"]} sites, '
                        f'{diag["pairs_far"]} far / {diag["pairs_all"]} pairs, '
                        f'{diag["sites_held_out"]} held out')
    return grid, cities


def sensitivity_set(res):
    """[(kind, key, sigma_theta_deg)] over which unc@lo / unc@hi are taken, as section 2.2
    of docs/uncertainty-distance.md fixes it: every grid cell, each city alone, each
    leave-one-city-out fit, and the all-range fit. The site-pooled and plain-Gaussian fits
    are not in it."""
    return ([('grid', k, v['sigma_theta_deg']) for k, v in res['grid'].items()]
            + [('city_alone', k, v['sigma_theta_deg']) for k, v in res['city_alone'].items()]
            + [('leave_one_out', k, v['sigma_theta_deg'])
               for k, v in res['leave_one_out'].items()]
            + [('all_range', 'primary settings', res['all_range']['sigma_theta_deg'])])


def fit_everything(grid, log=print):
    """Every pre-registered fit, per source: the primary (frozen), the site-pooled value
    beside it, each city alone, leave-one-city-out, the all-range fit, and the cap x gate x
    background grid; then unc@lo / unc@hi over the sensitivity set."""
    out = {}
    p = PRIMARY
    for src in SOURCES:
        prim_pairs = {c: band(v, p['band'])
                      for c, v in grid[(p['cap_m'], p['gate'])][src].items()}
        area = bg_area(p['cap_m'], p['bg_factor'])
        primary = fit_joint(prim_pairs, area)
        log(f'[{src}] primary sigma_theta {primary["sigma_theta_deg"]:.3f} deg')
        res = {'primary': primary,
               'frozen_sigma_theta_deg': round(primary['sigma_theta_deg'], 2),
               'site_pooled': fit_joint(prim_pairs, area, weighting='site'),
               'city_alone': {c: fit_joint({c: v}, area) for c, v in prim_pairs.items()},
               'leave_one_out': {c: fit_joint({k: v for k, v in prim_pairs.items()
                                               if k != c}, area)
                                 for c in prim_pairs},
               'all_range': fit_joint({c: band(v, 'all') for c, v in
                                       grid[(p['cap_m'], p['gate'])][src].items()}, area),
               'plain_gaussian': fit_joint(prim_pairs, area, mixture=False),
               'grid': {}}
        for cap in CAPS_M:
            for gate in GATES:
                pairs = {c: band(v, p['band']) for c, v in grid[(cap, gate)][src].items()}
                for f in BG_FACTORS:
                    res['grid'][f'cap{cap:g}_gate{gate}_bg{f:g}'] = fit_joint(
                        pairs, bg_area(cap, f))
        sens = sensitivity_set(res)
        lo = min(sens, key=lambda t: t[2])
        hi = max(sens, key=lambda t: t[2])
        res['unc_lo'] = {'sigma_theta_deg': round(lo[2], 2), 'from': f'{lo[0]}:{lo[1]}'}
        res['unc_hi'] = {'sigma_theta_deg': round(hi[2], 2), 'from': f'{hi[0]}:{hi[1]}'}
        res['all_converged'] = all(t['converged'] for t in
                                   [primary, res['site_pooled'], res['all_range'],
                                    *res['city_alone'].values(),
                                    *res['leave_one_out'].values(), *res['grid'].values()])
        out[src] = res
    return out


def cmd_fit(args):
    head, clean = git_state()
    grid, cities = collect(args.runs_root, args.benchmark_root)
    fits = fit_everything(grid)
    doc = {
        'issue': 215,
        'generated_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git_head': head, 'git_clean': clean,
        'frozen_sigma_theta_deg': {s: fits[s]['frozen_sigma_theta_deg'] for s in SOURCES},
        'unc_lo_deg': {s: fits[s]['unc_lo']['sigma_theta_deg'] for s in SOURCES},
        'unc_hi_deg': {s: fits[s]['unc_hi']['sigma_theta_deg'] for s in SOURCES},
        'settings': {
            'camera_height_m': H0, 'pose': 'flat', 'mask_rig': True, 'min_confidence': TIER,
            'support_range_m': ud.SUPPORT_RANGE_M, 'far_band_m': FAR_BAND_M,
            'holdout_m': HOLDOUT_M,
            'paths_relative_to': {'results': '--runs-root',
                                  'benchmark_records': '--benchmark-root'},
            'primary': PRIMARY, 'caps_m': CAPS_M, 'gates': GATES,
            'bg_factors': BG_FACTORS, 'starts_deg': STARTS_DEG,
            'bounds': {'sigma_theta_deg': BOUNDS_ST_DEG, 'sigma0_m': BOUNDS_S0_M,
                       'eps': BOUNDS_EPS},
            'fit_cities': FIT_CITIES, 'never_fit': NEVER_FIT,
            'fusion_params': {f'cap{c:g}_gate{g}': _params_dict(fuse_params(c, g))
                              for c in CAPS_M for g in GATES},
        },
        'cities': cities,
        'fits': fits,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / FIT_FILE
    path.write_text(json.dumps(doc, indent=2, default=_json_default) + '\n', encoding='utf-8')
    print(f'wrote {path}')
    for s in SOURCES:
        print(f'{s}: frozen {doc["frozen_sigma_theta_deg"][s]:.2f} deg '
              f'(lo {doc["unc_lo_deg"][s]:.2f}, hi {doc["unc_hi_deg"][s]:.2f})')
    if not clean:
        print('warning: the checkout had uncommitted changes to tracked files; fit.json '
              'records git_clean: false', file=sys.stderr)


def _params_dict(params):
    from dataclasses import asdict
    return asdict(params)


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f'{type(o).__name__} is not JSON serializable')


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fit', help='fit sigma_theta per source and the sensitivity grid')
    f.add_argument('--runs-root', type=Path, default=REPO_ROOT / 'runs',
                   help='directory holding <city>/results.jsonl (read only)')
    f.add_argument('--benchmark-root', type=Path,
                   default=REPO_ROOT.parent / 'RampNet' / 'benchmark')
    f.add_argument('--out', type=Path, default=DEFAULT_OUT)
    f.set_defaults(func=cmd_fit)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == '__main__':
    main()
