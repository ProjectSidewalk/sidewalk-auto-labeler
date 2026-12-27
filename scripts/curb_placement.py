"""Rule D2: put a NoCurbRamp label on the curb the panorama shows (issue #169).

scripts/corner_labels.py says WHICH corners lack a ramp and gives each a label point: a distance
along the corner's bisector, computed from maps. That point lands in the yard or in the street
wherever the real curb is elsewhere (20 of 55 at the curb). D2 looks at the picture instead:

1. A street-scene segmenter names every pixel of one 90-degree view towards the corner.
2. ``ground_grid``: the ground within 8 m of the label point, north up, 0.1 m cells, each with the
   class seen there (flat ground, camera 2.5 m up, the frame every label of this rule uses).
3. ``snap_edge``: the street edge nearest the label point. A driveway's cut costs 3 m extra, so a
   full curb nearby wins; a thin median is not an edge.
4. ``nudge``: 0.3 m onto the curb, because the edge itself is the curb's foot.
5. No label when the first usable view shows no full curb, when no sidewalk is seen near the corner
   (``MIN_WALK_M2``), or when the point leaves the corner's own sector (``in_sector``).

The answer is a PIXEL. An error of the flat ground model changes which edge is nearest and the
distance reported, not whether the pixel is on the visible edge. It can still move the label metres
along that edge when the camera is tilted and far away, and nothing here notices ("Known limits" in
the document below).

Evidence, one city (Vancouver, WA): docs/nocurbramp-placement-d2.md. Every number below was frozen
before the check that Jon rated; do not tune one without a new check declared in advance.

numpy and scipy only; the segmenter and the file handling are in scripts/nocurbramp_place.py.
"""
import math
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import geo  # noqa: E402
from footway_segmentation import equirect_to_tile  # noqa: E402

RULE = 'D2'
RULE_DATE = '2026-12-23'

# The segmenter's view of a corner: a perspective window centred on the corner's bearing.
VIEW_PX, VIEW_FOV_DEG, VIEW_PITCH_DEG = 1024, 90.0, -25.0
MAX_VIEWS = 2             # the label's own pano, then the next one in corner_labels' ranking

CAMERA_HEIGHT_M = 2.5
MAX_RANGE_M = 25.0
HALF_M, CELL_M = 8.0, 0.1  # the ground window around the label point
BEYOND_M = 1.5            # off-road ground needed behind an edge: skips thin medians
CUT_PENALTY_M = 3.0       # a full curb this much farther still beats a driveway's cut
NUDGE_M = 0.3
MAX_MOVE_M = 6.0          # a curb farther than this from the label point is not this corner's
MAX_HIDDEN = 0.6          # more of the ground in between unseen or behind an object: next view
WALK_RADIUS_M, MIN_WALK_M2 = 5.0, 2.0   # the sidewalk screen

# Grid codes, and the Mapillary Vistas v1.2 class names behind them. Any other class (a car, a
# pole, sky) is UNSEEN: it hides the ground.
UNSEEN, ROAD, CURB, CUT, WALK, OTHER_GROUND = range(6)
CLASS_CODES = {
    **dict.fromkeys(('Road', 'Lane Marking - Crosswalk', 'Lane Marking - General',
                     'Crosswalk - Plain', 'Bike Lane', 'Service Lane', 'Manhole', 'Catch Basin',
                     'Pothole', 'Parking'), ROAD),
    'Curb': CURB, 'Curb Cut': CUT,
    **dict.fromkeys(('Sidewalk', 'Pedestrian Area'), WALK),
    **dict.fromkeys(('Terrain', 'Vegetation', 'Sand', 'Snow'), OTHER_GROUND)}

# One view of a corner. pano: {'lat', 'lng', 'heading'}; x: the view centre, normalized pano x;
# codes: the (VIEW_PX, VIEW_PX) grid codes the segmenter's classes map to.
View = namedtuple('View', 'pano x codes')
# x, y: normalized pano point; view: index into the views given; lat, lng: its ground point.
Placement = namedtuple('Placement', 'x y view lat lng moved_m walk_m2')


def code_table(id2label):
    """uint8[256]: segmenter class id -> grid code. A renamed class would silently become UNSEEN,
    so every name of CLASS_CODES must be among the model's.

    >>> t = code_table(dict(enumerate([*CLASS_CODES, 'Car'])))
    >>> [int(t[i]) for i in (0, 10, 11, 12, 18)]
    [1, 2, 3, 4, 0]
    """
    missing = sorted(set(CLASS_CODES) - set(id2label.values()))
    if missing:
        raise ValueError(f'the segmenter has no class named {missing}')
    table = np.zeros(256, dtype=np.uint8)
    for i, name in id2label.items():
        table[int(i)] = CLASS_CODES.get(name, UNSEEN)
    return table


def view_heading_deg(x):
    """A view's heading in the pano's own frame (0 = the image centre) for normalized x."""
    return (x - 0.5) * 360.0


def ground_grid(view, lat, lng):
    """(codes, x, y) of the ground around (lat, lng) as one view shows it: a square north-up grid
    of grid codes, and the normalized pano point of every cell. Cells outside the view or past
    MAX_RANGE_M of the camera are UNSEEN."""
    e0, n0 = geo.LocalFrame(view.pano['lat'], view.pano['lng']).to_enu(lat, lng)
    k = int(round(HALF_M / CELL_M))
    ax = np.arange(-k, k + 1) * CELL_M
    e, n = e0 + ax[None, :], n0 - ax[:, None]
    rng = np.hypot(e, n)
    x = (0.5 + (np.degrees(np.arctan2(e, n)) - view.pano['heading']) / 360.0) % 1.0
    y = 0.5 + np.arctan2(CAMERA_HEIGHT_M, rng) / math.pi
    col, row, ok, _ = equirect_to_tile(x, y, view_heading_deg(view.x), VIEW_PITCH_DEG,
                                       VIEW_PX, VIEW_FOV_DEG)
    ok &= rng <= MAX_RANGE_M
    last = VIEW_PX - 1
    codes = np.where(ok, view.codes[np.clip(row, 0, last), np.clip(col, 0, last)], UNSEEN)
    return codes, x, y


def _shifted(mask, dy, dx):
    """mask read dy rows and dx columns further on; False past the border."""
    h, w = mask.shape
    out = np.zeros_like(mask)
    out[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)] = \
        mask[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
    return out


def _street(grid):
    """The street's cells: the largest patch of road that touches a curb (a paved driveway or a
    parking lot also reads as road, but meets only walk or lawn); with no curb in sight, the
    largest patch. None without any road."""
    from scipy import ndimage
    patches, n = ndimage.label(grid == ROAD, structure=np.ones((3, 3)))
    if not n:
        return None
    size = np.bincount(patches.ravel(), minlength=n + 1).astype(float)
    beside_curb = ndimage.binary_dilation((grid == CURB) | (grid == CUT), iterations=2)
    touches = np.bincount(patches[beside_curb], minlength=n + 1) >= 10
    size[0] = touches[0] = 0
    return patches == int(np.argmax(np.where(touches, size, 0) if touches.any() else size))


def snap_edge(grid):
    """{'row', 'col', 'moved_m', 'edge', 'hidden'} of the street edge nearest the grid's centre, or
    None. An edge cell is off-road ground with street within 2 cells in one of 8 directions and, the
    opposite way, ground that is at least 80% off-road for BEYOND_M. `edge` is 'curb', 'cut' (a
    driveway's), 'walk' or 'curbless'; `hidden` is the share of UNSEEN ground no farther out.

    >>> g = np.full((81, 81), OTHER_GROUND); g[60:] = ROAD; g[57:60] = CURB   # lawn, curb, street
    >>> s = snap_edge(g)
    >>> s['row'], s['col'], round(s['moved_m'], 1), s['edge']
    (58, 40, 1.8, 'curb')
    """
    from scipy import ndimage
    road = _street(grid)
    if road is None:
        return None
    h, w = grid.shape
    yy, xx = np.mgrid[:h, :w]
    dist = np.hypot(yy - h // 2, xx - w // 2) * CELL_M
    off, n = grid >= CURB, int(round(BEYOND_M / CELL_M))
    is_edge = np.zeros_like(road)
    for dy, dx in ((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b):
        near = _shifted(road, dy, dx) | _shifted(road, 2 * dy, 2 * dx)
        behind = sum(_shifted(off, -dy * k, -dx * k).astype(int) for k in range(1, n + 1))
        is_edge |= off & near & (behind >= 0.8 * n)
    if not is_edge.any():
        return None

    def around(code):      # any such cell in the 9 x 9 block around each cell
        return ndimage.maximum_filter((grid == code).astype(np.uint8), size=9,
                                      mode='constant', cval=0) > 0
    curb, cut, walk = around(CURB), around(CUT), around(WALK)
    cost = np.where(is_edge, dist + np.where((cut & ~curb) | (grid == CUT), CUT_PENALTY_M, 0.0),
                    np.inf)
    r, c = np.unravel_index(int(np.argmin(cost)), cost.shape)
    d = float(dist[r, c])
    edge = ('cut' if grid[r, c] == CUT else 'curb' if curb[r, c] else 'cut' if cut[r, c] else
            'walk' if walk[r, c] else 'curbless')
    hidden = float((grid[dist <= d] == UNSEEN).mean()) if d > 0 else 0.0
    return {'row': int(r), 'col': int(c), 'moved_m': round(d, 2), 'edge': edge,
            'hidden': round(hidden, 2)}


def nudge(grid, row, col):
    """(row, col) up to NUDGE_M away, as far from any road cell as that allows: onto the curb.

    >>> g = np.full((81, 81), OTHER_GROUND); g[60:] = ROAD; g[57:60] = CURB
    >>> nudge(g, 58, 40)
    (55, 40)
    """
    from scipy import ndimage
    from_road = ndimage.distance_transform_edt(grid != ROAD) * CELL_M
    yy, xx = np.mgrid[:grid.shape[0], :grid.shape[1]]
    d = np.hypot(yy - row, xx - col) * CELL_M
    best = np.where(d <= NUDGE_M + 1e-6, from_road - 1e-3 * d, -np.inf)
    r, c = np.unravel_index(int(np.argmax(best)), best.shape)
    return int(r), int(c)


def walk_area_m2(grid):
    """Sidewalk seen within WALK_RADIUS_M of the grid's centre, in m2.

    >>> g = np.full((161, 161), OTHER_GROUND); g[70:80] = WALK
    >>> round(walk_area_m2(g), 1)
    9.9
    """
    h, w = grid.shape
    yy, xx = np.mgrid[:h, :w]
    near = np.hypot(yy - h // 2, xx - w // 2) * CELL_M <= WALK_RADIUS_M
    return float((near & (grid == WALK)).sum()) * CELL_M ** 2


def usable(snap):
    """Whether one view's edge can settle the corner."""
    return bool(snap) and snap['moved_m'] <= MAX_MOVE_M and snap['hidden'] <= MAX_HIDDEN


def ground_point(pano, x, y):
    """(lat, lng) of a normalized pano point on flat ground, the inverse of ground_grid's x, y."""
    rng = CAMERA_HEIGHT_M / math.tan((y - 0.5) * math.pi)
    az = math.radians(pano['heading'] + (x - 0.5) * 360.0)
    return geo.LocalFrame(pano['lat'], pano['lng']).to_latlng(rng * math.sin(az),
                                                              rng * math.cos(az))


def in_sector(unit, sector, lat, lng):
    """Whether (lat, lng) lies in a corner's own angular sector, seen from the intersection.
    unit: {'lat', 'lng'}; sector: {'start_deg', 'width_deg'} (clockwise from north).

    >>> u, s = {'lat': 45.0, 'lng': -122.0}, {'start_deg': 300.0, 'width_deg': 90.0}
    >>> in_sector(u, s, 45.0001, -122.0), in_sector(u, s, 44.9999, -122.0)
    (True, False)
    """
    e, n = geo.LocalFrame(unit['lat'], unit['lng']).to_enu(lat, lng)
    return (math.degrees(math.atan2(e, n)) - sector['start_deg']) % 360.0 <= sector['width_deg']


def place(views, lat, lng, unit, sector):
    """(Placement, None) or (None, why there is no label) for one corner.

    views: an iterable of View, in corner_labels' own pano order; a later one is only read when
    those before it are not usable, so a generator that segments on demand does no extra work.
    (lat, lng): the corner's label point. The FIRST usable view decides: if its edge is a driveway
    cut or has no curb, the corner gets no label, whatever a later view shows. The reasons are
    'no_usable_view', 'no_full_curb', 'no_sidewalk_seen' and 'off_sector'."""
    walk = 0.0
    for i, view in enumerate(views):
        grid, x, y = ground_grid(view, lat, lng)
        walk = max(walk, walk_area_m2(grid))
        snap = snap_edge(grid)
        if not usable(snap):
            continue
        if snap['edge'] != 'curb':
            return None, 'no_full_curb'
        if round(walk, 2) < MIN_WALK_M2:
            return None, 'no_sidewalk_seen'
        r, c = nudge(grid, snap['row'], snap['col'])
        px, py = round(float(x[r, c]), 6), round(float(y[r, c]), 6)
        glat, glng = ground_point(view.pano, px, py)
        if not in_sector(unit, sector, glat, glng):
            return None, 'off_sector'
        return Placement(px, py, i, glat, glng, snap['moved_m'], round(walk, 2)), None
    return None, 'no_usable_view'
