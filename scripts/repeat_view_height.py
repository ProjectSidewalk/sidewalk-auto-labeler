"""Camera height from repeat views, with no ground truth (opt-in).

Mapillary and Panoramax serve no camera height, so every raycast assumes one. This script
estimates it per contributor and camera model from the run's own detections: a curb ramp
seen on two different drives must land on the same spot, and the height decides how far
along each ray it lands. For detections a and b of one ramp,

    P_a + h_a * G_a = P_b + h_b * G_b

where P is the camera position and G the ground offset at a height of 1 m (bearing from the
heading, length 1/tan(dip)). Heights are solved by robust least squares over all such pairs.
Which detections are paired depends on the heights, so pairing and solving alternate while
the match radius shrinks from 8 m to 3 m.

Only pairs from different drives count (another contributor, or more than 60 s apart):
photos of one drive share GPS and timing errors, which a height would absorb. The same photo
uploaded twice is dropped too; it would agree with itself at any height.

A group's height is used only if every check in `accept` passes; otherwise the pano keeps
geo.DEFAULT_CAMERA_HEIGHT_M. The checks catch a solution that depends on where it started, one
that rests on a few places, and too little data. They do NOT catch a bias shared by every
view. The result is an EFFECTIVE height: a constant vertical error in the detector's peak, or
a constant camera tilt, is folded into it (docs/repeat-view-height.md).

Usage:
    python scripts/repeat_view_height.py runs/laurens            # print the table
    python scripts/repeat_view_height.py runs/laurens --json /tmp/heights.json
    python scripts/fuse_sites.py runs/laurens --camera-height-m repeat-view --out /tmp/s.jsonl

No network, no GPU; the run directory is only read. Findings: docs/repeat-view-height.md.
"""
import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import geo  # noqa: E402
from detectors import BENCHMARK_CONFIDENCE, NADIR_MASK_DEG  # noqa: E402
from detectors.registry import CURB_RAMP, detections_of_type  # noqa: E402

START_HEIGHTS_M = (1.8, 2.6, 3.4)
FIT_RANGE_M = 15.0          # detections nearer than this (at 2.6 m) enter the fit ...
KEEP_RANGE_M = 20.0         # ... and none beyond this is loaded
DRIVE_GAP_S = 60.0          # one contributor's photos further apart than this: another drive
BLOCK_M = 100.0             # the jackknife leaves out groups of blocks this size
JACKKNIFE_GROUPS = 10
PRIOR_SD_M = 1.0            # weak pull to 2.6 m; keeps a group with no pairs finite

# The abstain rule. Set on six Mapillary towns by subsampling (docs/repeat-view-height.md).
MAX_START_SPREAD_M = 0.05
MAX_SE_M = 0.10
MIN_DETECTIONS = 100
MIN_BLOCKS = 10
SANE_HEIGHT_M = (1.0, 4.5)


@dataclass
class Views:
    """One row per usable detection, as arrays; `names` maps a group index to its label."""
    pano_ids: np.ndarray    # pano of each detection
    pos: np.ndarray         # (n, 2) camera east, north in metres
    unit: np.ndarray        # (n, 2) ground offset at a camera height of 1 m
    unit_range: np.ndarray  # its length, 1/tan(dip)
    group: np.ndarray       # index into names
    owner: np.ndarray       # contributor index
    t: np.ndarray           # capture time in seconds, nan when unknown
    dup: np.ndarray         # (n, 4) east, north, x, y: equal rows are one photo uploaded twice
    block: np.ndarray       # block index
    names: list
    group_of_pano: dict     # pano_id -> group index, every pano with a pose


@dataclass
class GroupHeight:
    """A group's estimate and the evidence `accept` reads."""
    height_m: float
    start_spread_m: float
    se_m: float
    detections: int
    blocks: int
    panos: int
    accepted: bool = False
    reason: str = ''


def capture_seconds(pano):
    """Capture time in seconds since the epoch, or nan. Mapillary stores milliseconds in
    source_metadata.captured_at, Panoramax an ISO string in source_metadata.datetime."""
    meta = pano.get('source_metadata') or {}
    if meta.get('captured_at'):
        return meta['captured_at'] / 1000.0
    try:
        return datetime.fromisoformat(meta['datetime'].replace('Z', '+00:00')).timestamp()
    except (KeyError, AttributeError, ValueError):
        return math.nan


def contributor(pano):
    """Who captured the pano: the Mapillary username, else the attribution name."""
    meta = pano.get('source_metadata') or {}
    return (meta.get('creator') or {}).get('username') or pano.get('copyright') or 'unknown'


def raw_position(pano):
    """(lat, lng) as the device recorded it, where the source says; else the pano's own."""
    coords = ((pano.get('source_metadata') or {}).get('geometry') or {}).get('coordinates')
    if pano.get('source') == 'mapillary' and coords:
        return coords[1], coords[0]
    return pano['lat'], pano['lng']


def load_views(results_path, min_confidence=BENCHMARK_CONFIDENCE):
    """Views from a results.jsonl. Raises ValueError on a non-crowdsourced pano: GSV serves
    its own heights (--camera-height-m auto / per-pano)."""
    panos, rows, names, owners = [], [], {}, {}
    with open(results_path, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            pano = record['pano']
            if pano.get('source') not in geo.CROWDSOURCED_SOURCES:
                raise ValueError('repeat-view heights are for crowdsourced sources only; '
                                 f'this run holds {pano.get("source")!r} panos')
            if None in (pano.get('lat'), pano.get('lng'), pano.get('camera_heading')):
                continue
            who = contributor(pano)
            owner = owners.setdefault(who, len(owners))
            group = names.setdefault(f'{who} | {pano.get("camera_model") or "unknown camera"}',
                                     len(names))
            raw = raw_position(pano)
            panos.append((pano['panorama_id'], pano['lat'], pano['lng'], *raw, group, owner,
                          capture_seconds(pano)))
            for d in detections_of_type(record, CURB_RAMP):
                dip = (d['y_normalized'] - 0.5) * 180.0
                if d['confidence'] < min_confidence or not 0.0 < dip < NADIR_MASK_DEG:
                    continue
                unit_range = 1.0 / math.tan(math.radians(dip))
                if unit_range * geo.DEFAULT_CAMERA_HEIGHT_M > KEEP_RANGE_M:
                    continue
                bearing = math.radians(pano['camera_heading']
                                       + (d['x_normalized'] - 0.5) * 360.0)
                rows.append((len(panos) - 1, unit_range * math.sin(bearing),
                             unit_range * math.cos(bearing), unit_range,
                             d['x_normalized'], d['y_normalized']))
    group_of_pano = {p[0]: p[5] for p in panos}
    r = np.array(rows, dtype=float).reshape(-1, 6)
    i = r[:, 0].astype(int)
    if panos:
        lat, lng, raw_lat, raw_lng = np.array([p[1:5] for p in panos], dtype=float).T
        frame = geo.LocalFrame(float(lat.mean()), float(lng.mean()))
        pos = np.column_stack(frame.to_enu(lat, lng))[i]
        raw_pos = np.column_stack(frame.to_enu(raw_lat, raw_lng))[i]
    else:
        pos = raw_pos = np.zeros((0, 2))
    column = lambda k, kind: np.array([p[k] for p in panos], dtype=kind)[i]  # noqa: E731
    blocks = (np.unique(np.floor(pos / BLOCK_M), axis=0, return_inverse=True)[1].ravel()
              if len(pos) else np.zeros(0, int))
    return Views(pano_ids=column(0, object), pos=pos, unit=r[:, 1:3], unit_range=r[:, 3],
                 group=column(5, int), owner=column(6, int), t=column(7, float),
                 dup=np.column_stack([raw_pos, r[:, 4:6]]), block=blocks,
                 names=list(names), group_of_pano=group_of_pano)


def cross_drive_pairs(points, owner, t, dup, radius):
    """(m, 2) index pairs within `radius` metres that come from different drives. Unknown
    capture times count as different drives."""
    from scipy.spatial import cKDTree   # with scikit-image; imported here so fuse_sites need not
    pairs = cKDTree(points).query_pairs(radius, output_type='ndarray')
    if not len(pairs):
        return pairs.reshape(0, 2)
    a, b = pairs.T
    same_photo = (np.abs(dup[a] - dup[b]) < (1.0, 1.0, 0.004, 0.004)).all(axis=1)
    same_drive = (owner[a] == owner[b]) & (np.abs(t[a] - t[b]) <= DRIVE_GAP_S)
    return pairs[~same_photo & ~same_drive]


def solve(views, start_m=geo.DEFAULT_CAMERA_HEIGHT_M, use=None, iterations=30):
    """(height per group, detection indices in the final pairs). Heights are nan when fewer
    than five pairs exist. `use` masks detections (the jackknife)."""
    n = len(views.names)
    near = views.unit_range * geo.DEFAULT_CAMERA_HEIGHT_M <= FIT_RANGE_M
    keep = np.flatnonzero(near if use is None else near & use)
    pos, unit, group = views.pos[keep], views.unit[keep], views.group[keep]
    owner, t, dup = views.owner[keep], views.t[keep], views.dup[keep]
    nominal = views.unit_range[keep] * geo.DEFAULT_CAMERA_HEIGHT_M
    var = (0.5 + 0.05 * nominal + 0.004 * nominal ** 2) ** 2     # far detections weigh less
    heights = np.full(n, float(start_m))
    for step in range(iterations):
        radius, soft = max(3.0, 8.0 - 0.6 * step), max(1.0, 3.0 - 0.25 * step)
        points = pos + heights[group][:, None] * unit
        pairs = (cross_drive_pairs(points, owner, t, dup, radius) if len(points)
                 else np.zeros((0, 2), int))
        if len(pairs) < 5:
            return np.full(n, np.nan), np.zeros(0, int)
        a, b = pairs.T
        w = np.exp(-((points[a] - points[b]) ** 2).sum(axis=1) / (2 * soft ** 2))
        # A spot seen by many photos has many pairs; normalising stops it from dominating.
        total = np.maximum(np.bincount(np.r_[a, b], np.r_[w, w], len(keep)), 1.0)
        w = w / np.sqrt(total[a] * total[b]) / (var[a] + var[b])
        ga, gb, gap = group[a], group[b], pos[a] - pos[b]
        lhs = np.eye(n) / PRIOR_SD_M ** 2
        rhs = np.full(n, geo.DEFAULT_CAMERA_HEIGHT_M / PRIOR_SD_M ** 2)
        cross = -w * (unit[a] * unit[b]).sum(axis=1)
        np.add.at(lhs, (ga, ga), w * (unit[a] ** 2).sum(axis=1))
        np.add.at(lhs, (gb, gb), w * (unit[b] ** 2).sum(axis=1))
        np.add.at(lhs, (ga, gb), cross)
        np.add.at(lhs, (gb, ga), cross)
        np.add.at(rhs, ga, -w * (gap * unit[a]).sum(axis=1))
        np.add.at(rhs, gb, w * (gap * unit[b]).sum(axis=1))
        new = np.clip(np.linalg.solve(lhs, rhs), 1.0, 5.0)
        moved, heights = np.abs(new - heights).max(), new
        if step > 12 and moved < 0.002:
            break
    return heights, keep[np.unique(pairs)]


def jackknife_se(views, heights, seed=0):
    """Delete-a-group jackknife standard error per group, over 100 m blocks. nan where any
    leave-out fit has no solution."""
    n_blocks = int(views.block.max()) + 1 if len(views.block) else 0
    fold = (np.random.default_rng(seed).permutation(n_blocks) % JACKKNIFE_GROUPS)[views.block]
    start = float(np.nanmedian(heights))
    fits = np.array([solve(views, start, use=fold != k)[0] for k in range(JACKKNIFE_GROUPS)])
    k = JACKKNIFE_GROUPS
    return np.sqrt((k - 1) / k * ((fits - fits.mean(axis=0)) ** 2).sum(axis=0))


def accept(g):
    """'' when the group's height may be used, else why not."""
    if not math.isfinite(g.height_m):
        return 'no repeat views'
    if g.detections < MIN_DETECTIONS:
        return f'under {MIN_DETECTIONS} detections'
    if g.blocks < MIN_BLOCKS:
        return f'under {MIN_BLOCKS} blocks'
    if not g.start_spread_m <= MAX_START_SPREAD_M:
        return 'depends on the starting height'
    if not g.se_m <= MAX_SE_M:
        return 'standard error too large'
    if not SANE_HEIGHT_M[0] <= g.height_m <= SANE_HEIGHT_M[1]:
        return 'implausible height'
    return ''


def estimate(views):
    """{group name: GroupHeight} for every group in the run."""
    fits = [solve(views, h) for h in START_HEIGHTS_M]
    heights, used = fits[1]
    failed = not all(np.isfinite(f[0]).all() for f in fits)
    spread = np.ptp([f[0] for f in fits], axis=0)
    se = np.full(len(views.names), np.nan) if failed else jackknife_se(views, heights)
    panos = np.bincount(list(views.group_of_pano.values()), minlength=len(views.names))
    out = {}
    for i, name in enumerate(views.names):
        mine = used[views.group[used] == i]
        g = GroupHeight(height_m=float(heights[i]), start_spread_m=float(spread[i]),
                        se_m=float(se[i]), detections=len(mine),
                        blocks=len(np.unique(views.block[mine])), panos=int(panos[i]))
        g.reason = accept(g)
        g.accepted = not g.reason
        out[name] = g
    return out


def pano_heights(results_path):
    """({pano_id: (height, standard error, group name)} for accepted groups only,
    {group name: GroupHeight}). What `fuse_sites --camera-height-m repeat-view` applies."""
    views = load_views(results_path)
    groups = estimate(views)
    heights = {}
    for pano_id, i in views.group_of_pano.items():
        g = groups[views.names[i]]
        if g.accepted:
            heights[pano_id] = (g.height_m, g.se_m, views.names[i])
    return heights, groups


def report(groups):
    """The table the CLI prints, largest group first."""
    lines = [f'{"height":>6} {"spread":>7} {"se":>6} {"dets":>6} {"blocks":>6} {"panos":>7}  group']
    for name, g in sorted(groups.items(), key=lambda kv: -kv[1].panos):
        lines.append(f'{g.height_m:6.2f} {g.start_spread_m:7.3f} {g.se_m:6.3f} {g.detections:6d} '
                     f'{g.blocks:6d} {g.panos:7d}  {name}: '
                     + ('used' if g.accepted else f'abstains, {g.reason}'))
    used = sum(g.panos for g in groups.values() if g.accepted)
    total = sum(g.panos for g in groups.values())
    lines.append(f'{used} of {total} panos take an estimated height; the rest keep '
                 f'{geo.DEFAULT_CAMERA_HEIGHT_M} m')
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('run', type=Path, help='run directory (with results.jsonl) or a jsonl path')
    ap.add_argument('--json', type=Path, default=None, help='also write the table here')
    args = ap.parse_args(argv)
    path = args.run if args.run.is_file() else args.run / 'results.jsonl'
    if not path.exists():
        sys.exit(f'no results.jsonl at {path}')
    try:
        _, groups = pano_heights(path)
    except ValueError as e:
        sys.exit(str(e))
    print(report(groups))
    if args.json:
        args.json.write_text(json.dumps({k: asdict(g) for k, g in groups.items()}, indent=1),
                             encoding='utf-8')


if __name__ == '__main__':
    main()
