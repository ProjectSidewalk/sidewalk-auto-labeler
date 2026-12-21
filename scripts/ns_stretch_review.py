"""NoSidewalk stretch review sheet (#220): plan, render, page and score Jon's blind review of B1's stretches.

The design, its decisions (J1-J9, all approved as recommended) and the numbers this script must reproduce are in
``docs/nosidewalk-review-sheet-design.md``; the eval it serves is amendment B1 (and B3) of
``docs/nosidewalk-side-intervals-eval.md``. One local HTML page per rater, built on the shared review-sheet
module (``scripts/review_sheet.py``, #222). Zero spend: no API call, no network in any step here; the photos
are cut from the lab's pano store by the standalone worker ``scripts/ns_stretch_render.py``.

Steps (each takes ``--bundle``; the default is git-ignored, and ``plan`` refuses one git would track)::

    python scripts/ns_stretch_review.py plan   --key <cards_key.json> --streets <streets.geojson.gz> \\
                     --panos <panos.json> --store-list <store_list.txt> --store-dims <ns_dims.txt>
                     [--seen-before c001,c002] [--practice]
    python scripts/ns_stretch_review.py render --store <pano dir>      # local store; or, after the worker
    python scripts/ns_stretch_review.py render --ingest <worker out>   # ran on recycle and was pulled back
    python scripts/ns_stretch_review.py page   --rater jonf            # -> index__jonf.html
    python scripts/ns_stretch_review.py score  --rater jonf [--interim]
    python scripts/ns_stretch_review.py rescore [--face-readout <csv> ...] [--out <json>]   # PR 234's re-score
    python scripts/ns_stretch_review.py selftest [--pano <a local store jpg>]   # worker == repo, byte for byte

Bundle files (``runs/_review/ns_stretch_220/``; ``..._practice/`` for ``--practice``):

- ``cards_key.json``: the input key (groups, face ids, pano ids): read by ``plan`` and ``score`` only.
- ``cards.json``: page data, allow-listed: no group, score, face id, street id or pano id.
- ``render_jobs.json``: which crops and equirects to cut from which pano (pano ids: private).
- ``img/<card>_<k>.jpg`` (photo k), ``pano/<card>_<c>.js`` (camera c's look-around), ``images.sha256``.
- ``build.json``: each step's commit, input hashes, parameters, rubric, counts and flags (no pano id, no
  coordinate; a copy is committed in ``docs/data/ns_stretch_220/``), and ``score.json`` likewise.
- ``index__<rater>.html``, and that rater's exports ``<sheet>__<rater>__<YYYY-MM-DD_HHMM>.json`` (moved here
  from downloads; ``score`` reads the newest, else the older fixed name ``verdicts__<rater>.json``).

Blindness: ``plan`` reads the key's groups only to keep them out; nothing the page receives depends on a
group or a model output (the camera rule's model-pano preference reads which panos the model's views used,
never what the model said). ``score`` is the only step that joins verdicts to groups.
"""
import argparse
import datetime as dt
import gzip
import hashlib
import html
import json
import math
import shutil
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'scripts'), str(REPO_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import geo  # noqa: E402
import ground_grid as gg  # noqa: E402
import side_intervals as si  # noqa: E402
import review_sheet  # noqa: E402
import ns_stretch_render as rr  # noqa: E402  (the worker's own view geometry: the padded check uses it)

SHEET = 'ns_stretch_220'
PRACTICE_SHEET = 'ns_stretch_220_practice'
DEFAULT_BUNDLE = REPO_ROOT / 'runs' / '_review' / 'ns_stretch_220'
PRACTICE_BUNDLE = REPO_ROOT / 'runs' / '_review' / 'ns_stretch_220_practice'
PUBLISH_DIR = REPO_ROOT / 'docs' / 'data' / 'ns_stretch_220'
FACE_READOUT = REPO_ROOT / 'docs/overnight/data/nosidewalk_side_intervals_eval/face_readout.csv'
CITY_STORE_ID = 'columbus-oh'
STORE_ROOT = '/projects/makeabilitylab/sidewalk_panos/Panoramas'

# Input pins (sha256): B1's key, PR 231's pano and store lists, #221's Columbus streets, and the store census
# (ns_stretch_render.py --census) of the scored bundle, pinned after scoring (closing check C2 of PR 236):
# the census decides which panos are usable and which are padded, so it decides the cards. The key and the
# census are pinned for the main bundle only; a practice bundle has its own key and census.
PINS = {
    'key': 'e8724bb6d899d950ac0810e288c1b58d7e7f9426a0c83044fd72371d0b6f62dd',
    'panos': '9f958be2d231728f23ef140c3adc4e5c7be1e2db1c2771c196056e91bf656217',
    'store_list': '412413d663c14be5b60f80095c0f0e73ca37a0e991c94dcb18658d12802467e9',
    'streets': '3e2bd1997e3005c1db806ac3149976c8ab13d3d33fd695752736f03f3abf875b',
    'store_dims': '33572d9ec1c9df63cdb509a96237eb45685ab3243a01d8a218da98c1ead65e01',
}
MAIN_ONLY_PINS = ('key', 'store_dims')

SIDES = {'left': 1, 'right': -1}     # RefSegments: +1 left of the digitized direction (B1's convention)
CARDINAL = ['north', 'east', 'south', 'west']

# --- geometry parameters (design sections 3 and 4) ---------------------------------------------
D_AIM = 6.5                 # aim points and gate posts: the middle of the readout's 3-10 m strip
AIM_BEYOND_CAMERA = 4.0     # an aim point is at least this far beyond the camera, across the side
END_INSET_MAX = 4.0         # e = min(4 m, L / 4)
STATION_STEP = 12.0         # n = clamp(1 + ceil(L / 12), 2, 5)
N_MIN, N_MAX = 2, 5
CAND_MAX_DIST = 10.0        # a candidate is within 10 m of its street's centreline ...
CAND_MAX_SIDE = 4.0         # ... at most 4 m toward the rated side ...
OTHER_STREET_MARGIN = 3.0   # ... and not more than 3 m nearer to another street
PAIR_MAX_ALONG = 12.0       # closest pairs first, while a pair within 12 m (along the street) remains
MODEL_BONUS = 3.0           # a pano the model's views used counts as 3 m closer
FALLBACK_MAX = 30.0         # a leftover aim point takes its nearest candidate within 30 m (straight line)
GATE_D = (3.0, 12.0)        # a gate's line across the side
POST_H = 1.5                # its post, at d = D_AIM
GATE_MAX_ALONG = 12.0       # a gate is drawn only from a camera within 12 m of it along the street,
GATE_MAX_RANGE = 20.0       # within 20 m of it,
FRAME_MARGIN = 0.03         # and with its post in the frame (3% inside each edge)
GATE_NEAR = 8.0             # drawn only from beyond 8 m along the street: the card is flagged gate_far
PADDED_MAX_BLACK = 0.25     # a padded pano's photo is taken only if at most a quarter of it is missing imagery
NEAR_PLANE = 0.5            # 3D clip: a mark keeps only what lies this far in front of the camera
CAMERA_HEIGHT = geo.DEFAULT_CAMERA_HEIGHT_M   # 2.6 m, as the eval; flat ground in the rig's frame
CROP_SIZE, CROP_FOV, CROP_PITCH, JPEG_QUALITY = 1536, 90.0, -20.0, 90
YARDSTICK_M = 5.0
MAP_PAD_M = 15.0            # the minimap shows 15 m beyond each gate
MIN_WIDTH_PX = 4096         # PR 231's usable pano

RUBRIC_VERSION = 1
RUBRIC = """Rubric v1 (NoSidewalk stretch review, #220)
Question: between line A and line B, is there a sidewalk along this side of the street?
- A sidewalk is a paved walkway beside the street for people on foot. A shared-use path there counts.
- Not a sidewalk: grass, a worn dirt path, a paved shoulder, a bike lane, a parking lot, a driveway alone, a walk that only leads to a door. A driveway or curb ramp crossing a sidewalk does not break it.
- Short pieces are ignored: a break in the sidewalk, or a bit of sidewalk, shorter than the card's yardstick, and anything within 2 m of a gate. The yardstick, printed in the card's header, is 5 m (about a car length), or a third of the stretch, to the metre, if that is less.
- Then: only sidewalk is left: 1. Only missing ground is left: 3. Both are left, or nothing is (every piece was short): 2. So exactly one of 1, 2 and 3 fits any stretch.
- Can't tell, after looking around: the ground is hidden for most of the stretch (vehicles, plants, glare, a broken image); a surface may or may not be a sidewalk; or the photos or gates plainly do not fit the map. Say which in the note.
"""
RUBRIC_SHA256 = hashlib.sha256(RUBRIC.encode('utf-8')).hexdigest()

QUESTION = 'Between line A and line B, is there a sidewalk along this side of the street?'
VERDICTS = [
    ('present', 'Sidewalk the whole way', 'nothing missing, short breaks aside'),
    ('missing_part', 'Some sidewalk, some missing', 'a real piece of each, or only short pieces of both'),
    ('missing_all', 'No sidewalk', 'none, short bits aside'),
    ('cant_tell', "Can't tell", "hidden, unreadable, or the photos don't fit the map: say which in the note"),
]
MISSING = {'missing_part', 'missing_all'}
FLAG_NAMES = ('photo_missing', 'gate_missing', 'gate_far', 'padded_photo')

# Page data allow-lists: anything else in cards.json is a bug (design section 9, "Blindness").
CARD_KEYS = {'card_id', 'index', 'n_cards', 'label', 'length_m', 'side', 'yardstick_m', 'notice', 'photos',
             'minimap_svg'}
PHOTO_KEYS = {'k', 'img', 'alt', 'caption', 'pano', 'yaw', 'pitch', 'marks', 'pins'}


# =============================================================================================
# Small helpers
# =============================================================================================

def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def norm180(a):
    """Angle in degrees to [-180, 180)."""
    return (a + 180.0) % 360.0 - 180.0


def bearing_deg(de, dn):
    """Compass bearing (degrees from north, clockwise) of an ENU offset."""
    return math.degrees(math.atan2(de, dn)) % 360.0


# The code a bundle's files depend on: the sheet, the worker, the page module, and what plan imports
# (review 1 N8). A change to any of them since HEAD marks the commit '-dirty'.
TOOL_FILES = ('scripts/ns_stretch_review.py', 'scripts/ns_stretch_render.py', 'scripts/review_sheet.py',
              'scripts/review_sheet.js', 'scripts/review_sheet_page.html', 'scripts/vendor/PanoImageAdjustments.js',
              'scripts/nosidewalk_side_intervals_eval.py', 'geo.py', 'ground_grid.py', 'side_intervals.py')


def tool_commit():
    """HEAD of this checkout, with '-dirty' when the sheet's own code (TOOL_FILES) differs from it."""
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--', *TOOL_FILES], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head + ('-dirty' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def bundle_is_safe(bundle):
    """(ok, why): a bundle inside this repo must be git-ignored (its files hold imagery and pano ids)."""
    bundle = Path(bundle).resolve()
    root = REPO_ROOT.resolve()
    if root != bundle and root not in bundle.parents:
        return True, 'outside the repo'
    probe = bundle / 'cards.json'
    r = subprocess.run(['git', 'check-ignore', '-q', str(probe)], cwd=REPO_ROOT, capture_output=True)
    if r.returncode == 0:
        return True, 'git-ignored'
    return False, f'{bundle} is inside the repo and git would track it (git check-ignore: not ignored)'


def json_text(obj):
    """The text write_json writes for obj."""
    return json.dumps(obj, indent=1, ensure_ascii=False) + '\n'


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json_text(obj), encoding='utf-8', newline='\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# =============================================================================================
# Stations, cameras (design section 3)
# =============================================================================================

def aim_stations(s0, s1):
    """Aim points along the stretch, in increasing s: n = clamp(1 + ceil(L / 12), 2, 5), evenly spaced
    from e inside one end to e inside the other, e = min(4 m, L / 4).

    >>> aim_stations(0.0, 21.0)
    [4.0, 10.5, 17.0]
    """
    L = s1 - s0
    n = min(N_MAX, max(N_MIN, 1 + math.ceil(L / STATION_STEP)))
    e = min(END_INSET_MAX, L / 4.0)
    return [s0 + e + (L - 2 * e) * i / (n - 1) for i in range(n)]


def end_a_is_s0(side_sign):
    """A is the end on the rater's left when facing the side: s0 on a left side (+1), s1 on a right side."""
    return side_sign == 1


def candidate_ok(s, d, dist_own, dist_other, length, side_sign):
    """PR 231-usable panos taken on this street: within 10 m of its centreline, projecting inside the
    segment, at most 4 m toward the rated side, and not more than 3 m nearer to another street (a pano
    inside a junction is near both, and still counts)."""
    return (dist_own <= CAND_MAX_DIST and 0.01 < s < length - 0.01 and side_sign * d <= CAND_MAX_SIDE
            and dist_own <= dist_other + OTHER_STREET_MARGIN)


def aim_offset(cam_d, side_sign):
    """Signed d of a camera's aim point: 6.5 m into the side, or 4 m beyond the camera if that is farther
    (a camera standing toward the strip would otherwise look sideways or down at it): d = 8 m at most."""
    return side_sign * max(D_AIM, side_sign * cam_d + AIM_BEYOND_CAMERA)


def padded_black_fraction(heading_rel, pitch_deg=CROP_PITCH, fov_deg=CROP_FOV, n=96):
    """The share of a photo, aimed heading_rel degrees from a padded pano's heading, that falls in its
    missing region. A padded pano's store file is the top-left 13/16 of its frame (13312 x 6656 of 16384 x
    8192), so the columns from 13/16 of the width (heading_rel 112.5 to 180 degrees) and the rows below
    13/16 of the height (more than 56.25 degrees down) are black. Sampled on an n x n grid of the photo.

    >>> round(padded_black_fraction(0.0), 2), round(padded_black_fraction(146.25), 2)
    (0.05, 0.64)
    """
    x, y = rr.dirs_to_equirect(rr.tile_pixel_dirs(heading_rel, pitch_deg, n, fov_deg))
    return float(np.mean((x >= 13 / 16) | (y >= 13 / 16)))


def pick_cameras(stations, cands, straight_dist, ok=None):
    """The camera for each aim point.

    Args:
        stations: aim-point s values.
        cands: candidate dicts with 's' (along-street), 'key' (a stable sort key, e.g. the pano id),
            'model' (the model's views used this pano) and optionally 'padded' (its store file is partial).
        straight_dist: f(j, i) -> straight-line metres from candidate i to aim point j (its own aim point,
            which may move out with the camera: aim_offset).
        ok: f(j, i) -> whether candidate i may photograph aim point j at all (a padded pano: not if the
            photo would be more than PADDED_MAX_BLACK missing imagery). None: always.

    Returns:
        A list, per aim point, of (candidate index or None, 'pair' | 'fallback' | None).

    Closest pairs first: repeatedly the closest (aim point without a photo, candidate not yet used on the
    card), measured along the street, a model pano counted 3 m closer, while a pair within 12 m remains.
    A leftover aim point takes its nearest candidate (the same measure), used or not, within 30 m straight
    line, else none. Both rounds run over the full panos first, then over the padded ones for the points
    still without a photo.

    >>> pick_cameras([4.0, 10.0, 16.0], [{'s': 10.0, 'key': 'a', 'model': False},
    ...                                   {'s': 22.0, 'key': 'b', 'model': False}], lambda j, i: 5.0)
    [(0, 'fallback'), (0, 'pair'), (1, 'pair')]
    """
    def score(j, i):
        raw = abs(cands[i]['s'] - stations[j])
        return (raw - (MODEL_BONUS if cands[i]['model'] else 0.0), raw, j, cands[i]['key'])

    allowed = ok or (lambda j, i: True)
    pick = [(None, None)] * len(stations)
    # Full panos first (both rounds), then padded ones for the points still without a photo; with no padded
    # candidate this is the plain closest-pairs-then-fallback rule.
    for padded in (False, True):
        pool = [i for i in range(len(cands)) if bool(cands[i].get('padded')) == padded]
        pairs = sorted(score(j, i) + (i,) for j in range(len(stations)) for i in pool
                       if pick[j][0] is None and abs(cands[i]['s'] - stations[j]) <= PAIR_MAX_ALONG and allowed(j, i))
        used = {q[0] for q in pick if q[0] is not None}
        for *_, j, _key, i in pairs:
            if pick[j][0] is None and i not in used:
                pick[j] = (i, 'pair')
                used.add(i)
        for j in range(len(stations)):
            if pick[j][0] is None:
                near = sorted(score(j, i) + (i,) for i in pool
                              if straight_dist(j, i) <= FALLBACK_MAX and allowed(j, i))
                if near:
                    pick[j] = (near[0][-1], 'fallback')
    return pick


# =============================================================================================
# Camera projection and marks (design section 4)
# =============================================================================================

def _pitch_rotation(pitch_deg):
    """review worker's tile_rotation(0, pitch): camera -> view-world (X right, Y up, Z forward)."""
    p = math.radians(pitch_deg)
    return np.array([[1, 0, 0], [0, math.cos(p), math.sin(p)], [0, -math.sin(p), math.cos(p)]])


def to_camera(cam_en, view_bearing, pts, camera_height=CAMERA_HEIGHT, pitch_deg=CROP_PITCH):
    """Camera coordinates (x right, y up, z forward) of world points ``pts`` = [(e, n, height above ground)],
    for a camera ``camera_height`` above flat ground at ``cam_en``, looking along ``view_bearing`` (compass
    degrees) and pitched ``pitch_deg``: the geometry of ns_stretch_render's crops (flat pose)."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    b = math.radians(view_bearing)
    de, dn, dz = pts[:, 0] - cam_en[0], pts[:, 1] - cam_en[1], pts[:, 2] - camera_height
    world = np.stack([de * math.cos(b) - dn * math.sin(b), dz, de * math.sin(b) + dn * math.cos(b)], axis=-1)
    return world @ _pitch_rotation(pitch_deg)      # R^T applied to row vectors


def cam_to_pct(cam, size=CROP_SIZE, fov_deg=CROP_FOV):
    """Percent-of-image (x, y) of camera-frame points in front of the camera (z > 0)."""
    cam = np.asarray(cam, dtype=float).reshape(-1, 3)
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
    u = f * cam[:, 0] / cam[:, 2] + size / 2
    v = size / 2 - f * cam[:, 1] / cam[:, 2]
    return np.stack([u / size * 100.0, v / size * 100.0], axis=-1)


def in_frame(cam, margin=FRAME_MARGIN):
    """Whether each camera-frame point is in front of the camera and inside the frame (with a margin)."""
    cam = np.asarray(cam, dtype=float).reshape(-1, 3)
    ok = cam[:, 2] > NEAR_PLANE
    pct = np.where(ok[:, None], cam_to_pct(np.where(ok[:, None], cam, [[0, 0, 1]])), -1.0)
    lo, hi = 100 * margin, 100 * (1 - margin)
    return ok & (pct[:, 0] >= lo) & (pct[:, 0] <= hi) & (pct[:, 1] >= lo) & (pct[:, 1] <= hi)


def clip_segment(c0, c1, near=NEAR_PLANE):
    """The part of a camera-frame segment in front of the near plane (z >= near), or None. Clipped in 3D,
    so a segment with an end behind the camera is cut where it crosses the plane, never flipped (projecting
    the behind end would put it on the opposite side of the image)."""
    c0, c1 = np.asarray(c0, dtype=float), np.asarray(c1, dtype=float)
    z0, z1 = c0[2], c1[2]
    if z0 < near and z1 < near:
        return None
    if z0 < near:
        c0 = c0 + (c1 - c0) * (near - z0) / (z1 - z0)
    elif z1 < near:
        c1 = c1 + (c0 - c1) * (near - z1) / (z0 - z1)
    return c0, c1


def clip_2d(p0, p1, lo=-5.0, hi=105.0):
    """Liang-Barsky: the part of a 2D segment inside the square [lo, hi]^2 (percent units), or None. The
    overlay clips at the frame anyway; this keeps the numbers small."""
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - lo), (dx, hi - x0), (-dy, y0 - lo), (dy, hi - y0)):
        if abs(p) < 1e-12:
            if q < 0:
                return None
            continue
        t = q / p
        if p < 0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1:
            return None
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def segment_mark(cam_en, view_bearing, a, b, role, camera_height=CAMERA_HEIGHT):
    """A polyline mark for the world segment a-b ((e, n, z) each), clipped in 3D then to the frame, or None."""
    c = to_camera(cam_en, view_bearing, [a, b], camera_height)
    seg = clip_segment(c[0], c[1])
    if seg is None:
        return None
    p = cam_to_pct(np.stack(seg))
    q = clip_2d(p[0], p[1])
    if q is None:
        return None
    return {'kind': 'polyline', 'points': [[round(q[0][0], 2), round(q[0][1], 2)],
                                           [round(q[1][0], 2), round(q[1][1], 2)]], 'role': role}


# =============================================================================================
# One card
# =============================================================================================

class CardGeom:
    """A card's street in its own frame (the frame side_intervals.point_at and RefSegments measure s and
    d in): ``xy(s, d)`` is a point beside the street, ``lookup(e, n)`` projects points onto it."""

    def __init__(self, edge, coords_latlng, others):
        self.edge = edge
        self.own = gg.RefSegments({edge: coords_latlng})
        self.frame = geo.LocalFrame(*coords_latlng[0])
        self.length = float(self.own._own['ln'].sum())
        self.others = gg.RefSegments(others) if others else None

    def xy(self, s, d):
        return self.frame.to_enu(*si.point_at(self.own, self.edge, s, d))

    def lookup(self, e, n):
        r = self.own.lookup_enu(self.frame, np.asarray(e, float), np.asarray(n, float))
        other = (self.others.lookup_enu(self.frame, np.asarray(e, float), np.asarray(n, float))['dist']
                 if self.others is not None else np.full(np.shape(e), np.inf))
        return r['s'], r['d'], r['dist'], other


def side_label(g, side_sign, s_mid):
    """B1's side label: the outward normal at the stretch midpoint, to the nearest of N, E, S, W."""
    a = g.xy(max(s_mid - 1.0, 0.0), 0.0)
    b = g.xy(s_mid + 1.0, 0.0)
    normal = (bearing_deg(b[0] - a[0], b[1] - a[1]) + (-90.0 if side_sign == 1 else 90.0)) % 360.0
    return CARDINAL[int(((normal + 45.0) % 360.0) // 90.0)] + ' side'


def rubric_verdict(pieces, yard, gate_zone=2.0):
    """Rubric v1 as logic, for the tests and the record (the rater applies it by eye).

    Args:
        pieces: the stretch from A to B as consecutive (kind, length_m), kind 'sidewalk' or 'missing'.
        yard: the card's yardstick (``yardstick``).
        gate_zone: metres beside each gate that are ignored.

    Returns:
        'present', 'missing_part' or 'missing_all'. The three clauses are tested separately and exactly
        one holds, for any stretch: only sidewalk left -> present; only missing ground left -> missing_all;
        both left, or nothing left (every piece short) -> missing_part.

    >>> rubric_verdict([('sidewalk', 12), ('missing', 3), ('sidewalk', 10)], 5)
    'present'
    >>> rubric_verdict([('sidewalk', 4), ('missing', 4)], 5)     # every piece short: nothing left
    'missing_part'
    """
    total = sum(L for _, L in pieces)
    left, pos = set(), 0.0
    for kind, L in pieces:
        a, b = max(pos, gate_zone), min(pos + L, total - gate_zone)
        if b - a >= yard and b > a:          # a piece counts by its part outside the 2 m beside each gate
            left.add(kind)
        pos += L
    only_sidewalk = left == {'sidewalk'}
    only_missing = left == {'missing'}
    both_or_none = left in ({'sidewalk', 'missing'}, set())
    assert only_sidewalk + only_missing + both_or_none == 1
    return 'present' if only_sidewalk else 'missing_all' if only_missing else 'missing_part'


def yardstick(length_m):
    """5 m, or a third of the stretch, to the metre, if that is less (rubric v1)."""
    return min(YARDSTICK_M, float(round(length_m / 3.0)))


def gate_marks(g, side_sign, cam_en, view_bearing, s_gate, letter, into, camera_height=CAMERA_HEIGHT):
    """Marks for one gate: its line across the side (d 3-12 m), its 1.5 m post at d = 6.5 m with the letter
    at the top, and a short arrow at the post's foot pointing into the stretch (``into`` = +1 or -1 in s)."""
    def P(s, d, z=0.0):
        e, n = g.xy(s, side_sign * d)
        return (e, n, z)

    marks = []
    for m in (segment_mark(cam_en, view_bearing, P(s_gate, GATE_D[0]), P(s_gate, GATE_D[1]), 'line', camera_height),
              segment_mark(cam_en, view_bearing, P(s_gate, D_AIM), P(s_gate, D_AIM, POST_H), 'post', camera_height),
              segment_mark(cam_en, view_bearing, P(s_gate, D_AIM), P(s_gate + into * 2.0, D_AIM), 'arrow',
                           camera_height),
              segment_mark(cam_en, view_bearing, P(s_gate + into * 2.0, D_AIM),
                           P(s_gate + into * 1.4, D_AIM - 0.5), 'arrow', camera_height),
              segment_mark(cam_en, view_bearing, P(s_gate + into * 2.0, D_AIM),
                           P(s_gate + into * 1.4, D_AIM + 0.5), 'arrow', camera_height)):
        if m is not None:
            marks.append(m)
    top = to_camera(cam_en, view_bearing, [P(s_gate, D_AIM, POST_H)], camera_height)
    if top[0, 2] > NEAR_PLANE:
        x, y = cam_to_pct(top)[0]
        marks.append({'kind': 'label', 'x': round(float(x), 2), 'y': round(float(y) - 2.0, 2), 'text': letter})
    return marks


def plan_card(cid, kc, streets, panos, model_ids):
    """Everything about one card: photos, cameras, gates, captions, flags.

    Args:
        cid: card id.
        kc: the key's card (street_edge_id, street_side, stretch).
        streets: {edge: {'coords': [(lng, lat), ...], 'status'}}.
        panos: usable panos near this card (dicts with pano_id, lat, lng, camera_heading).
        model_ids: pano ids the model's views of this side used.

    Returns:
        A dict with 'photos' (A to B), 'cameras' (pano ids, by camera index), 'gates', 'flags', 'geom' and
        the stretch numbers; pano ids appear only under 'cameras' and photo['pano_id'].
    """
    edge = int(kc['street_edge_id'])
    sg = SIDES[kc['street_side']]
    s0, s1 = float(kc['stretch']['s0']), float(kc['stretch']['s1'])
    coords = [(lat, lng) for lng, lat in streets[edge]['coords']]
    lats = [c[0] for c in coords]
    lngs = [c[1] for c in coords]
    pad = 150.0 / geo.METERS_PER_DEG_LAT
    others = {}
    for e2, st in streets.items():
        if e2 == edge or st['status'] != 'open':
            continue
        la = [c[1] for c in st['coords']]
        ln = [c[0] for c in st['coords']]
        if max(la) < min(lats) - pad or min(la) > max(lats) + pad or max(ln) < min(lngs) - 2 * pad \
                or min(ln) > max(lngs) + 2 * pad:
            continue
        others[e2] = [(lat, lng) for lng, lat in st['coords']]
    g = CardGeom(edge, coords, others)

    # candidates
    if panos:
        E, N = zip(*(g.frame.to_enu(p['lat'], p['lng']) for p in panos))
        S, D, DIST, OTHER = g.lookup(E, N)
    cands = []
    for i, p in enumerate(panos):
        s, d, dist_own, dist_other = float(S[i]), float(D[i]), float(DIST[i]), float(OTHER[i])
        if not candidate_ok(s, d, dist_own, dist_other, g.length, sg):
            continue
        if not (s0 - 40.0 <= s <= s1 + 40.0):
            continue
        cands.append({'pano': p, 's': s, 'd': d, 'en': (E[i], N[i]), 'key': p['pano_id'],
                      'model': p['pano_id'] in model_ids, 'padded': p.get('source_kind') == 'padded'})
    cands.sort(key=lambda c: c['key'])

    stations = aim_stations(s0, s1)

    def aim_en(j, i):
        return g.xy(stations[j], aim_offset(cands[i]['d'], sg))

    def straight(j, i):
        a = aim_en(j, i)
        return math.hypot(a[0] - cands[i]['en'][0], a[1] - cands[i]['en'][1])

    def black(j, i):
        """The missing-imagery share of candidate i's photo of aim point j (0 for a full pano)."""
        if not cands[i]['padded']:
            return 0.0
        a = aim_en(j, i)
        vb = bearing_deg(a[0] - cands[i]['en'][0], a[1] - cands[i]['en'][1])
        return padded_black_fraction(norm180(vb - float(cands[i]['pano']['camera_heading'])))

    picks = pick_cameras(stations, cands, straight, ok=lambda j, i: black(j, i) <= PADDED_MAX_BLACK)
    a_first = end_a_is_s0(sg)
    s_a, s_b = (s0, s1) if a_first else (s1, s0)
    order = list(range(len(stations))) if a_first else list(range(len(stations)))[::-1]

    photos, cam_index, gates_seen = [], {}, {'A': [], 'B': []}
    for j in order:
        i, how = picks[j]
        if i is None:
            photos.append({'station': stations[j], 'pano_id': None})
            continue
        c = cands[i]
        pid = c['pano']['pano_id']
        if pid not in cam_index:
            cam_index[pid] = len(cam_index) + 1
        a = aim_en(j, i)
        vb = bearing_deg(a[0] - c['en'][0], a[1] - c['en'][1])
        heading = float(c['pano']['camera_heading'])
        ph = {'station': stations[j], 'pano_id': pid, 'camera': cam_index[pid], 'how': how, 'model': c['model'],
              'cam_en': c['en'], 'cam_s': c['s'], 'cam_d': c['d'], 'aim_en': a, 'aim_d': aim_offset(c['d'], sg),
              'view_bearing': vb, 'heading_rel': norm180(vb - heading), 'yaw': norm180(vb - heading),
              'along': abs(c['s'] - stations[j]), 'dist': math.hypot(a[0] - c['en'][0], a[1] - c['en'][1]),
              'padded': c['padded'], 'black': round(black(j, i), 3), 'marks': [], 'gates': {}, 'pins': []}
        for letter, s_gate in (('A', s_a), ('B', s_b)):
            into = 1.0 if s_gate == min(s0, s1) else -1.0
            foot = g.xy(s_gate, sg * D_AIM)
            rng = math.hypot(foot[0] - c['en'][0], foot[1] - c['en'][1])
            along = abs(c['s'] - s_gate)
            post = to_camera(c['en'], vb, [(foot[0], foot[1], 0.0), (foot[0], foot[1], POST_H)])
            rel = norm180(bearing_deg(foot[0] - c['en'][0], foot[1] - c['en'][1]) - vb)
            if along > GATE_MAX_ALONG or rng > GATE_MAX_RANGE:
                why = 'far'
            elif not in_frame(post).all():
                why = ('behind ' if abs(rel) > 90 else '') + ('left' if rel < 0 else 'right')
            else:
                why = None
            ph['gates'][letter] = {'drawn': why is None, 'why': why, 'along': along, 'range': rng}
            if why is None:
                ph['marks'] += gate_marks(g, sg, c['en'], vb, s_gate, letter, into)
                gates_seen[letter].append(along)
            pin_b = bearing_deg(foot[0] - c['en'][0], foot[1] - c['en'][1])
            ph['pins'].append({'yaw': round(norm180(pin_b - heading), 2),
                               'pitch': round(math.degrees(math.atan2(POST_H / 2 - CAMERA_HEIGHT, max(rng, 0.1))), 2),
                               'text': f'{letter}, {round(rng)} m'})
        photos.append(ph)

    flags = []
    if any(p['pano_id'] is None for p in photos):
        flags.append('photo_missing')
    if not gates_seen['A'] or not gates_seen['B']:
        flags.append('gate_missing')
    if any(v and min(v) > GATE_NEAR for v in gates_seen.values()):
        flags.append('gate_far')
    if any(p.get('padded') for p in photos):
        flags.append('padded_photo')
    return {'card_id': cid, 'geom': g, 'side_sign': sg, 's0': s0, 's1': s1, 's_a': s_a, 's_b': s_b,
            'length': s1 - s0, 'photos': photos, 'cameras': sorted(cam_index, key=cam_index.get),
            'gates_seen': gates_seen, 'flags': flags, 'n_candidates': len(cands),
            'side_label': side_label(g, sg, (s0 + s1) / 2)}


# =============================================================================================
# Captions, alt text, minimap
# =============================================================================================

def _m(x):
    return f'{round(x)} m'


def photo_caption(card, k, ph):
    """The words of photo k: where it is aimed, how far, which gates it marks and where the others are,
    and whether it shares a camera with an earlier photo."""
    if ph['pano_id'] is None:
        return (f'No photo: no usable panorama within {round(FALLBACK_MAX)} m of the point '
                f'{_m(abs(ph["station"] - card["s_a"]))} after A.')
    parts = [f'Aimed {_m(abs(ph["station"] - card["s_a"]))} after A, {_m(ph["dist"])} away.']
    for letter in ('A', 'B'):
        gt = ph['gates'][letter]
        if gt['drawn']:
            parts.append(f'Gate {letter} is marked.')
        elif gt['why'] == 'far':
            parts.append(f'Gate {letter} is not marked: it is {_m(gt["range"])} from this camera, too far to draw.')
        elif gt['why'].startswith('behind'):
            parts.append(f'Gate {letter} is behind this camera, to the {gt["why"].split()[1]}.')
        else:
            parts.append(f'Gate {letter} is outside this photo, to the {gt["why"]}.')
    earlier = [q['k'] for q in card['photos_out'] if q.get('camera') == ph['camera']]
    if earlier:
        parts.append(f'Same camera as photo {earlier[0]}, turned.')
    if ph.get('padded'):
        parts.append(PADDED_NOTE)
    return ' '.join(parts)


PADDED_NOTE = ('Black areas are missing imagery: only part of this panorama is stored, so the black is '
               'not the scene.')


def photo_alt(card, k, n, ph):
    if ph['pano_id'] is None:
        return f'Photo {k} of {n}: missing'
    marked = [L for L in ('A', 'B') if ph['gates'][L]['drawn']]
    gates = f', with gate{"s" if len(marked) > 1 else ""} {" and ".join(marked)} marked' if marked else ''
    return (f'Photo {k} of {n}: the {card["side_label"]} of the street, looking at a point '
            f'{_m(abs(ph["station"] - card["s_a"]))} after A{gates}')


def minimap_svg(card, width_px=400):
    """The card's minimap (design section 5): local metres, no tiles, turned so the rated side is at the
    top with A on the left; the stretch between gate ticks A and B; camera dots; sight line k from photo k's
    camera to its aim point, numbered there; a 10 m scale bar and a north arrow. Elements of sight line k
    carry data-rs-view="k" (the module highlights them with photo k)."""
    g, sg = card['geom'], card['side_sign']
    A = np.array(g.xy(card['s_a'], sg * D_AIM))
    B = np.array(g.xy(card['s_b'], sg * D_AIM))
    xh = (B - A) / max(np.linalg.norm(B - A), 1e-9)
    yh = np.array([-xh[1], xh[0]])          # 90 degrees counter-clockwise: the rated side (checked below)
    mid = np.array(g.xy((card['s0'] + card['s1']) / 2, 0.0))
    out = np.array(g.xy((card['s0'] + card['s1']) / 2, sg * D_AIM)) - mid
    if float(out @ yh) < 0:                  # cannot happen for a sane street; fail loudly rather than mirror
        raise RuntimeError(f'{card["card_id"]}: minimap orientation does not put the rated side up')

    def T(p):
        q = np.asarray(p, float) - mid
        return float(q @ xh), float(q @ yh)

    cams = {ph['camera']: T(ph['cam_en']) for ph in card['photos_out'] if ph.get('camera')}
    ax, bx = T(A)[0], T(B)[0]
    xs = [ax - MAP_PAD_M, bx + MAP_PAD_M] + [x for x, _ in cams.values()]
    ys = [GATE_D[1] + 3.0, -6.0] + [y for _, y in cams.values()]
    x0, x1 = min(xs) - 2, max(xs) + 2
    y0, y1 = min(ys) - 2, max(ys) + 4
    sc = width_px / (x1 - x0)
    h_px = (y1 - y0) * sc

    def P(x, y):
        return f'{(x - x0) * sc:.1f},{(y1 - y) * sc:.1f}'

    el = []
    # street centreline (own street only), dashed
    ss = np.linspace(0.0, g.length, max(2, int(g.length) + 1))
    cl = [T(g.xy(float(s), 0.0)) for s in ss]
    el.append('<polyline class="nsm-street" points="' + ' '.join(P(x, y) for x, y in cl) + '"/>')
    # the stretch, bold, at d = 6.5 m
    sl = [T(g.xy(float(s), sg * D_AIM)) for s in np.linspace(card['s0'], card['s1'], 24)]
    el.append('<polyline class="nsm-stretch" points="' + ' '.join(P(x, y) for x, y in sl) + '"/>')
    # gate ticks and letters
    for letter, s_gate in (('A', card['s_a']), ('B', card['s_b'])):
        p, q = T(g.xy(s_gate, sg * GATE_D[0])), T(g.xy(s_gate, sg * GATE_D[1]))
        el.append(f'<polyline class="nsm-gate" points="{P(*p)} {P(*q)}"/>')
        el.append(f'<text class="nsm-gate-label" x="{(q[0] - x0) * sc:.1f}" y="{(y1 - q[1]) * sc - 4:.1f}">'
                  f'{letter}</text>')
    # sight lines and numbers
    for ph in card['photos_out']:
        if not ph.get('camera'):
            continue
        c, a = T(ph['cam_en']), T(ph['aim_en'])
        el.append(f'<g class="nsm-sight-g" data-rs-view="{ph["k"]}"><polyline class="nsm-sight" '
                  f'points="{P(*c)} {P(*a)}"/><circle class="nsm-num-bg" cx="{(a[0] - x0) * sc:.1f}" '
                  f'cy="{(y1 - a[1]) * sc:.1f}" r="8"/><text class="nsm-num" x="{(a[0] - x0) * sc:.1f}" '
                  f'y="{(y1 - a[1]) * sc + 4:.1f}">{ph["k"]}</text></g>')
    for x, y in cams.values():
        el.append(f'<circle class="nsm-cam" cx="{(x - x0) * sc:.1f}" cy="{(y1 - y) * sc:.1f}" r="4.5"/>')
    # 10 m scale bar, bottom left
    bx0, by = 8.0, h_px - 10.0
    el.append(f'<polyline class="nsm-scale" points="{bx0:.1f},{by:.1f} {bx0 + 10 * sc:.1f},{by:.1f}"/>'
              f'<text class="nsm-small" x="{bx0:.1f}" y="{by - 5:.1f}">10 m</text>')
    # north arrow, top right
    nv = np.array([float(np.array([0.0, 1.0]) @ xh), float(np.array([0.0, 1.0]) @ yh)])
    cx, cy = width_px - 22.0, 24.0
    tip = (cx + nv[0] * 14, cy - nv[1] * 14)
    tail = (cx - nv[0] * 10, cy + nv[1] * 10)
    el.append(f'<polyline class="nsm-north" points="{tail[0]:.1f},{tail[1]:.1f} {tip[0]:.1f},{tip[1]:.1f}"/>'
              f'<circle class="nsm-north-dot" cx="{tip[0]:.1f}" cy="{tip[1]:.1f}" r="2.5"/>'
              f'<text class="nsm-small" x="{tip[0] + nv[0] * 9:.1f}" y="{tip[1] - nv[1] * 9 + 4:.1f}">N</text>')
    n_cam = len(cams)
    n_ph = sum(1 for ph in card['photos_out'] if ph.get('camera'))
    label = (f'Map of card {card["index"]}: the stretch on the {card["side_label"]}, about {_m(card["length"])}, '
             f'from gate A on the left to gate B on the right, the street centre below it; {n_cam} '
             f'camera{"s" if n_cam != 1 else ""} and {n_ph} sight line{"s" if n_ph != 1 else ""}, numbered '
             'where each photo is aimed. The rated side is at the top.')
    return (f'<svg class="nsm" role="img" aria-label="{label}" viewBox="0 0 {width_px} {h_px:.0f}" '
            f'width="{width_px}" height="{h_px:.0f}"><title>{label}</title>' + ''.join(el) + '</svg>')


MINIMAP_CSS = '''<style>
  .nsm { background: #f7f7f2; border: 1px solid #bbb; border-radius: 4px; }
  .nsm polyline { fill: none; stroke-linecap: round; }
  .nsm-street { stroke: #777; stroke-width: 2; stroke-dasharray: 6 4; }
  .nsm-stretch { stroke: #111; stroke-width: 5; }
  .nsm-gate { stroke: #111; stroke-width: 2.5; }
  .nsm-gate-label, .nsm-num { font: 700 14px system-ui, sans-serif; text-anchor: middle; fill: #111; }
  .nsm-num { font-size: 12px; fill: #fff; }
  .nsm-num-bg { fill: #2456b3; stroke: #fff; stroke-width: 1.5; }
  .nsm-sight { stroke: #2456b3; stroke-width: 1.5; }
  .nsm-cam { fill: #fff; stroke: #111; stroke-width: 2; }
  .nsm-scale, .nsm-north { stroke: #111; stroke-width: 2; }
  .nsm-north-dot { fill: #111; }
  .nsm-small { font: 12px system-ui, sans-serif; fill: #111; }
  .rs-hl .nsm-sight { stroke: #b35900; stroke-width: 4; }
  .rs-hl .nsm-num-bg { fill: #b35900; }
</style>'''


# =============================================================================================
# plan
# =============================================================================================

def load_inputs(args):
    """Inputs, each checked against its pin (the key's and the census's pins are skipped for --practice; the
    key must then be a practice key and not B1's)."""
    hashes = {'key': sha256_file(args.key), 'streets': sha256_file(args.streets), 'panos': sha256_file(args.panos),
              'store_list': sha256_file(args.store_list), 'store_dims': sha256_file(args.store_dims)}
    for k, h in hashes.items():
        if not pinned_input(k, args.practice):
            continue
        if h != PINS[k]:
            sys.exit(f'--{k.replace("_", "-")}: sha256 {h} is not the pinned {PINS[k]}')
    key = read_json(args.key)
    if args.practice:
        if hashes['key'] == PINS['key'] or not key.get('practice'):
            sys.exit('--practice needs a practice key (nosidewalk_side_intervals_cards.py --practice), not B1\'s')
    elif key.get('practice'):
        sys.exit('this key is a practice key: pass --practice')
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))
    from nosidewalk_side_intervals_eval import load_streets_geojson
    with gzip.open(args.streets) as f:
        streets = load_streets_geojson(json.load(f))
    panos = json.loads(Path(args.panos).read_text(encoding='utf-8'))
    store = set()
    for ln in Path(args.store_list).read_text(encoding='utf-8').splitlines():
        if ln.strip():
            name = ln.split()[0]
            store.add(name[:-4] if name.endswith('.jpg') else name)
    usable = [p for p in panos if p['pano_id'] in store and p.get('camera_heading') is not None
              and (p.get('width') or 0) >= MIN_WIDTH_PX and p.get('lat') is not None and p.get('lng') is not None]
    # The store file must be the pano panos.json records: a 13312 x 6656 file of a 16384 x 8192 pano is the
    # top-left 26 x 13 of its 32 x 16 tiles (equator at row 4096, 292.5 degrees wide), and every view cut
    # from it is mis-aimed and about 22 degrees low. A pano the census does not list is not known safe.
    # Jon's decision (2026-12-14): such a file is kept as 'padded', placed at (0, 0) of a black frame of the
    # pano's size; any other mismatch is dropped.
    dims = read_store_dims(args.store_dims)
    kept, n = [], Counter()
    for p in usable:
        got, rec = dims.get(p['pano_id']), (p['width'], p.get('height'))
        if got is None:
            n['unlisted'] += 1
        elif got == rec:
            kept.append(dict(p, source_kind='full'))
        elif rr.padded_frame_size(*got) == rec:
            kept.append(dict(p, source_kind='padded'))
            n['padded'] += 1
        else:
            n['other_size'] += 1
    return key, streets, kept, hashes, len(panos), {k: n.get(k, 0) for k in ('unlisted', 'other_size', 'padded')}


def pinned_input(name, practice):
    """Whether plan checks input ``name`` against PINS (every pinned input; the key and the census only for the
    main bundle)."""
    return name in PINS and not (practice and name in MAIN_ONLY_PINS)


def read_store_dims(path):
    """The census (ns_stretch_render.py --census): {pano_id: (width, height)} of each store file it found."""
    dims = {}
    for ln in Path(path).read_text(encoding='utf-8').splitlines():
        f = ln.split()
        if len(f) == 3:
            dims[f[0]] = (int(f[1]), int(f[2]))
        elif not (len(f) == 2 and f[1] == 'missing') and f:
            sys.exit(f'--store-dims: not a census line: {ln!r}')
    return dims


def near_panos(usable, streets, edge, s_window_m=250.0):
    """Usable panos within a box around a street (a coarse prefilter; plan_card applies the real rule)."""
    coords = streets[edge]['coords']
    lat_lo, lat_hi = min(c[1] for c in coords), max(c[1] for c in coords)
    lng_lo, lng_hi = min(c[0] for c in coords), max(c[0] for c in coords)
    pad = 30.0 / geo.METERS_PER_DEG_LAT
    padl = pad / max(0.01, math.cos(math.radians((lat_lo + lat_hi) / 2)))
    return [p for p in usable if lat_lo - pad <= p['lat'] <= lat_hi + pad and lng_lo - padl <= p['lng'] <= lng_hi + padl]


def page_card(card, index, n_cards):
    """The allow-listed page data of one card (cards.json)."""
    cid = card['card_id']
    photos = []
    card['photos_out'] = []
    card['index'] = index
    present = [ph for ph in card['photos'] if ph['pano_id'] is not None]   # an aim point without a photo is
    n = len(present)                                                        # flagged, and its number skipped
    for k, ph in enumerate(present, 1):
        out = {'k': k, 'img': f'img/{cid}_{k}.jpg', 'alt': photo_alt(card, k, n, ph),
               'caption': photo_caption(card, k, ph)}
        if ph['pano_id'] is not None:
            out.update({'pano': f'{cid}_{ph["camera"]}', 'yaw': round(ph['yaw'], 2), 'pitch': CROP_PITCH,
                        'marks': ph['marks'], 'pins': ph['pins']})
        photos.append(out)
        card['photos_out'].append(dict(ph, k=k))
    yard = yardstick(card['length'])
    notice = []
    if 'gate_missing' in card['flags']:
        missing = [L for L in ('A', 'B') if not card['gates_seen'][L]]
        notice.append(f'Gate {" and ".join(missing)} is not marked in any photo: no camera is near enough. '
                      'Judge where the stretch ends from the captions and the map.')
    if 'photo_missing' in card['flags']:
        notice.append(f'A point of the stretch has no photo: no usable panorama within {round(FALLBACK_MAX)} m.')
    if 'padded_photo' in card['flags']:
        notice.append('Some photos have black areas: that is missing imagery, not the scene.')
    out = {'card_id': cid, 'index': index, 'n_cards': n_cards,
           'label': (f'Card {index} of {n_cards} · about {_m(card["length"])} · {card["side_label"]} · '
                     f'ignore pieces under {yard:g} m'),
           'length_m': round(card['length'], 1), 'side': card['side_label'], 'yardstick_m': yard,
           'notice': ' '.join(notice), 'photos': photos, 'minimap_svg': minimap_svg(card)}
    assert set(out) <= CARD_KEYS and all(set(p) <= PHOTO_KEYS for p in photos)
    return out


def check_private(text, pano_ids, what):
    """Refuses to write ``text`` if it holds a pano id or a face id (design: none in page data or build.json)."""
    for pid in pano_ids:
        if pid and pid in text:
            sys.exit(f'{what} would hold a pano id: refusing to write it')
    if 'columbus:' in text or '"group"' in text or '"face_uid"' in text:
        sys.exit(f'{what} would hold a face id or a group: refusing to write it')


def counts(cards):
    """The aggregates the design's feasibility table reports, recounted."""
    photos = [p for c in cards for p in c['photos'] if p['pano_id'] is not None]
    along = sorted(p['along'] for p in photos)
    dist = sorted(p['dist'] for p in photos)
    pc = lambda a, f: a[min(len(a) - 1, int(f * len(a)))] if a else None  # noqa: E731
    cams = Counter(min(len(c['cameras']), 3) for c in cards)
    gates_drawn = [min(v) for c in cards for v in c['gates_seen'].values() if v]
    n_gates = [sum(bool(v) for v in c['gates_seen'].values()) for c in cards]
    flags = Counter(f for c in cards for f in c['flags'])
    return {
        'cards': len(cards),
        'aim_points': sum(len(c['photos']) for c in cards),
        'photos': len(photos),
        'cards_by_photos': dict(sorted(Counter(sum(p['pano_id'] is not None for p in c['photos'])
                                               for c in cards).items())),   # photos, not aim points
        'photos_fallback': sum(p['how'] == 'fallback' for p in photos),
        'photos_padded': sum(bool(p.get('padded')) for p in photos),
        'photos_repeating_a_camera': sum(sum(p['pano_id'] is not None for p in c['photos']) - len(c['cameras'])
                                         for c in cards),
        'along_m': {'median': round(statistics.median(along), 1), 'p90': round(pc(along, .9), 1),
                    'max': round(along[-1], 1)} if along else None,
        'straight_m': {'median': round(statistics.median(dist), 1), 'p90': round(pc(dist, .9), 1),
                       'max': round(dist[-1], 1)} if dist else None,
        'cards_by_cameras': {'1': cams.get(1, 0), '2': cams.get(2, 0), '3+': cams.get(3, 0)},
        'equirects': sum(len(c['cameras']) for c in cards),
        'distinct_panos': len({p['pano_id'] for p in photos}),
        'cards_with_a_model_pano': sum(any(p.get('model') for p in c['photos'] if p['pano_id']) for c in cards),
        'gates': {'both': n_gates.count(2), 'one': n_gates.count(1), 'none': n_gates.count(0),
                  'drawn': len(gates_drawn), 'drawn_within_8m': sum(x <= GATE_NEAR for x in gates_drawn)},
        'flags': {f: flags.get(f, 0) for f in FLAG_NAMES},
        'cards_with_a_gate_flag': sum(any(f in c['flags'] for f in ('gate_missing', 'gate_far')) for c in cards),
        'cards_with_any_flag': sum(bool(c['flags']) for c in cards),
        'stretches_under_14m': sum(c['length'] < 14 for c in cards),
    }


def cmd_plan(args):
    bundle = Path(args.bundle or (PRACTICE_BUNDLE if args.practice else DEFAULT_BUNDLE))
    if args.practice and bundle.resolve() == DEFAULT_BUNDLE.resolve():
        sys.exit('--practice goes into its own bundle, never the main one')
    if not args.practice and bundle.resolve() == PRACTICE_BUNDLE.resolve():
        sys.exit('the practice bundle is for --practice only')
    ok, why = bundle_is_safe(bundle)
    if not ok:
        sys.exit(why)
    key, streets, usable, hashes, n_panos, dropped = load_inputs(args)
    kcards = key['cards']
    seen = [s for s in (args.seen_before or '').split(',') if s]
    bad = [s for s in seen if s not in kcards]
    if bad:
        sys.exit(f'--seen-before: not card ids of this key: {bad}')
    ids = sorted(kcards)
    cards = []
    for cid in ids:
        kc = kcards[cid]
        edge = int(kc['street_edge_id'])
        model = {v['pano_id'] for v in kc['views']}
        cards.append(plan_card(cid, kc, streets, near_panos(usable, streets, edge), model))
    empty = [c['card_id'] for c in cards if all(p['pano_id'] is None for p in c['photos'])]
    if empty:          # no photo at all: nothing to rate, and the page cannot show it (review 1 N14)
        sys.exit(f'{len(empty)} cards have no usable panorama near any aim point: {empty[:5]}')
    page = [page_card(c, i, len(cards)) for i, c in enumerate(cards, 1)]
    all_pids = {p['pano_id'] for p in usable} | {v['pano_id'] for kc in kcards.values() for v in kc['views']}
    cards_text = json.dumps(page, indent=1, ensure_ascii=False) + '\n'
    check_private(cards_text, all_pids, 'cards.json')

    jobs = {}
    sizes = {p['pano_id']: (p['width'], p['height']) for p in usable}
    kinds = {p['pano_id']: p['source_kind'] for p in usable}
    for c in cards:
        for ph in c['photos_out']:
            if ph['pano_id'] is None:
                continue
            pz = sizes[ph['pano_id']]
            j = jobs.setdefault(ph['pano_id'], {'pano_id': ph['pano_id'], 'size': [pz[0], pz[1]],
                                                'source_kind': kinds[ph['pano_id']], 'crops': [], 'equirects': []})
            j['crops'].append({'name': f'{c["card_id"]}_{ph["k"]}', 'heading_rel_deg': round(ph['heading_rel'], 6)})
        for ci, pid in enumerate(c['cameras'], 1):
            jobs[pid]['equirects'].append(f'{c["card_id"]}_{ci}')
    render_jobs = {'version': 2, 'city_store_id': CITY_STORE_ID,     # 2: each pano's recorded size
                   'geometry': {'crop_size': CROP_SIZE, 'fov_deg': CROP_FOV, 'pitch_deg': CROP_PITCH,
                                'jpeg_quality': JPEG_QUALITY, 'equirect_size': [4096, 2048]},
                   'panos': [jobs[k] for k in sorted(jobs)]}

    jobs_text = json_text(render_jobs)
    build = {
        'sheet': PRACTICE_SHEET if args.practice else SHEET,
        'practice': bool(args.practice),
        'design': 'docs/nosidewalk-review-sheet-design.md',
        'plan': {'tool_commit': tool_commit(), 'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},
        'inputs': {k: {'sha256': v, 'pinned': pinned_input(k, args.practice)}
                   for k, v in hashes.items()},
        'inputs_note': f'{n_panos} panos listed, {len(usable)} usable (in the store, with a heading, >= '
                       f'{MIN_WIDTH_PX} px wide, the store file the recorded size or padded); dropped by the census: '
                       f'{dropped["unlisted"]} not in the census, {dropped["other_size"]} of another size; '
                       f'{dropped["padded"]} kept padded (the store file the top-left 13/16 of the pano)',
        'params': {k: v for k, v in globals().items() if k in (
            'D_AIM', 'AIM_BEYOND_CAMERA', 'END_INSET_MAX', 'STATION_STEP', 'N_MIN', 'N_MAX', 'CAND_MAX_DIST',
            'CAND_MAX_SIDE', 'OTHER_STREET_MARGIN', 'PAIR_MAX_ALONG', 'MODEL_BONUS', 'FALLBACK_MAX', 'GATE_D',
            'POST_H', 'GATE_MAX_ALONG', 'GATE_MAX_RANGE', 'FRAME_MARGIN', 'GATE_NEAR', 'NEAR_PLANE',
            'CAMERA_HEIGHT', 'CROP_SIZE', 'CROP_FOV', 'CROP_PITCH', 'JPEG_QUALITY', 'YARDSTICK_M',
            'PADDED_MAX_BLACK')},
        'rubric': {'version': RUBRIC_VERSION, 'sha256': RUBRIC_SHA256, 'text': RUBRIC},
        'seen_before': seen,
        'seen_before_note': (args.seen_before_note or '') if seen else '',
        'cards_sha256': sha256_text(cards_text),
        'render_jobs_sha256': sha256_text(jobs_text),
        'counts': counts(cards),
        'flags': {c['card_id']: c['flags'] for c in cards if c['flags']},
    }
    # Compare with the bundle's last plan before writing anything (review 2 S1).
    old = bundle / 'build.json'
    prev = read_json(old) if old.exists() else {}
    void = None
    if prev and same_plan(prev, build):
        # Same cards, render jobs, rubric and kind (e.g. only --seen-before changed): the images and the pages
        # built on them still hold, so their records carry over (review 1 S2).
        for k in ('render', 'pages'):
            if k in prev:
                build[k] = prev[k]
        if prev.get('render') or prev.get('pages'):
            print('note: cards.json, render_jobs.json and the rubric are unchanged: render and page records kept')
    elif prev.get('render') or prev.get('pages'):
        if prev.get('pages') and not args.replace_pages:
            sys.exit(f'this plan changes cards.json, render_jobs.json or the rubric, and a page for '
                     f'{sorted(prev["pages"])} is built on the current ones: ratings made on it could no longer be '
                     'scored. Nothing was written. Pass --replace-pages to replace the plan and void the page.')
        void = prev.get('pages')
    bundle.mkdir(parents=True, exist_ok=True)
    if Path(args.key).resolve() != (bundle / 'cards_key.json').resolve():
        shutil.copyfile(args.key, bundle / 'cards_key.json')
    (bundle / 'cards.json').write_text(cards_text, encoding='utf-8', newline='\n')
    (bundle / 'render_jobs.json').write_text(jobs_text, encoding='utf-8', newline='\n')
    if prev and not same_plan(prev, build) and (prev.get('render') or prev.get('pages')):
        void_pages(bundle, void)
        print('note: cards.json, render_jobs.json or the rubric changed since the last render/page: '
              'render and page again')
    write_json(bundle / 'build.json', build)
    publish(bundle, 'build.json', all_pids)
    print(json.dumps(build['counts'], indent=1))
    print(f'wrote {bundle} ({why})')


def same_plan(prev, build):
    """Whether a new plan leaves the earlier render and pages valid: the same cards.json, render_jobs.json,
    rubric and practice flag. (Each page's bind is the rater, the rubric, cards.json and the images, which
    render_jobs fixes; review 2 N8 adds the flag, which score reads.)"""
    return (prev.get('cards_sha256') == build['cards_sha256']
            and prev.get('render_jobs_sha256') == build['render_jobs_sha256']
            and (prev.get('rubric') or {}).get('sha256') == build['rubric']['sha256']
            and bool(prev.get('practice')) == bool(build.get('practice')))


def void_pages(bundle, pages):
    """Renames each recorded page index__<rater>.html to index__<rater>.void.html once its record is dropped, so
    nobody rates on a page that score can no longer accept (review 1 N9). Ratings stay in the browser."""
    for rater in sorted(pages or {}):
        page = Path(bundle) / f'index__{rater}.html'
        if page.exists():
            page.replace(page.with_name(f'index__{rater}.void.html'))
            print(f'note: {page.name} no longer matches build.json: renamed to index__{rater}.void.html')


def publish(bundle, name, pano_ids):
    """Copies a bundle's build.json or score.json to the committed docs/data/ns_stretch_220/, after checking it
    holds no pano id or face id. Only the main bundle (DEFAULT_BUNDLE) publishes: a scratch or test bundle passed
    with --bundle never overwrites the tracked copy (review 1 N1), and a practice bundle never does."""
    obj = read_json(bundle / name)
    if obj.get('practice'):
        return
    if Path(bundle).resolve() != DEFAULT_BUNDLE.resolve():
        print(f'note: {name} not copied to {PUBLISH_DIR}: only the main bundle publishes')
        return
    text = json.dumps(obj, indent=1, ensure_ascii=False) + '\n'
    check_private(text, pano_ids, name)
    PUBLISH_DIR.mkdir(parents=True, exist_ok=True)
    (PUBLISH_DIR / name).write_text(text, encoding='utf-8', newline='\n')


def key_pano_ids(bundle):
    key = read_json(bundle / 'cards_key.json')
    jobs = read_json(bundle / 'render_jobs.json') if (bundle / 'render_jobs.json').exists() else {'panos': []}
    return ({v['pano_id'] for kc in key['cards'].values() for v in kc['views']}
            | {j['pano_id'] for j in jobs['panos']})


# =============================================================================================
# render
# =============================================================================================

def planned_images(jobs):
    """The bundle paths render_jobs.json plans, as the manifest lists them: img/<crop>.jpg then pano/<eq>.js,
    each sorted by name."""
    img = sorted(f'{c["name"]}.jpg' for j in jobs['panos'] for c in j['crops'])
    eq = sorted(f'{n}.js' for j in jobs['panos'] for n in j['equirects'])
    return [f'img/{n}' for n in img] + [f'pano/{n}' for n in eq]


def missing_images(bundle, jobs):
    """Planned files that are not in the bundle."""
    return [rel for rel in planned_images(jobs) if not (bundle / rel).is_file()]


def stray_images(bundle, jobs):
    """Entries in img/ and pano/ that the plan does not name (left by an earlier plan, or an OS file such as
    Thumbs.db; a directory included)."""
    want = set(planned_images(jobs))
    have = [f'{sub}/{p.name}' for sub in ('img', 'pano') if (bundle / sub).is_dir()
            for p in sorted((bundle / sub).iterdir())]
    return [x for x in have if x not in want]


def image_manifest(bundle, jobs):
    """images.sha256: one '<sha256>  <path>' line per planned photo (img/*.jpg) and panorama (pano/*.js),
    built from the plan's names (review 1 S9), in the order and format the bind has always hashed."""
    return '\n'.join(f'{sha256_file(bundle / rel)}  {rel}' for rel in planned_images(jobs)) + '\n'


JOBS_STAMP = 'jobs.sha256'      # the worker's --out: the sha256 of the render_jobs.json it rendered


def cmd_render(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    jobs = read_json(bundle / 'render_jobs.json')
    build = read_json(bundle / 'build.json')
    if sha256_file(bundle / 'render_jobs.json') != build['render_jobs_sha256']:
        sys.exit('render_jobs.json differs from the one plan recorded: run plan again')
    if args.store:
        import ns_stretch_render as rr
        out = bundle / '_render'
        stamp = out / JOBS_STAMP
        if out.exists() and (not stamp.exists() or stamp.read_text(encoding='utf-8').strip() != build['render_jobs_sha256']):
            # rendered for other jobs (or unstamped): the worker would keep files by name alone (review 1 S9)
            print(f'note: {out} was rendered for other render jobs: clearing it')
            shutil.rmtree(out)
        rc = rr.main(['--jobs', str(bundle / 'render_jobs.json'), '--store', args.store, '--out', str(out),
                      '--workers', str(args.workers)])
        if rc:
            sys.exit(f'the worker reported failures: see {out / "render_log.csv"}')
        src = out
    else:
        src = Path(args.ingest)
    stamp = src / JOBS_STAMP
    got = stamp.read_text(encoding='utf-8').strip() if stamp.exists() else None
    want_sha = build['render_jobs_sha256']
    if got is None:
        # output made before the worker stamped it (review 2 N2)
        sys.exit(f'{src} has no {JOBS_STAMP} stamp. Render again into a fresh --out; or, if this output was '
                 'rendered from this plan\'s render_jobs.json before the worker stamped its output, write that '
                 f'file\'s sha256 ({want_sha}) as the only line of {src / JOBS_STAMP} and ingest again')
    if got != want_sha:
        sys.exit(f'{src} was rendered for render jobs {got}, not this plan\'s {want_sha}: render again into a '
                 'fresh --out')
    from PIL import Image
    want_img = [c['name'] for j in jobs['panos'] for c in j['crops']]
    want_eq = [n for j in jobs['panos'] for n in j['equirects']]
    # 1. Check every source file and the bundle before changing anything (review 2 S3).
    missing = [n for n in want_img if not (src / 'img' / f'{n}.jpg').exists()] + \
              [n for n in want_eq if not (src / 'equirect' / f'{n}.jpg').exists()]
    if missing:
        sys.exit(f'{len(missing)} rendered files missing in {src}, e.g. {missing[:3]}')
    for sub, names, size in (('img', want_img, (CROP_SIZE, CROP_SIZE)), ('equirect', want_eq, (4096, 2048))):
        for n in names:
            with Image.open(src / sub / f'{n}.jpg') as im:
                if im.size != size:
                    sys.exit(f'{sub}/{n}.jpg is {im.size}, not {size[0]} x {size[1]}: nothing was changed')
    strays = stray_images(bundle, jobs)
    dirs = [rel for rel in strays if (bundle / rel).is_dir()]
    if dirs:
        sys.exit(f'{len(dirs)} directories in img/ or pano/, e.g. {dirs[:3]}: move them out; nothing was changed')
    # 2. The manifest the copies will have, from the sources: the same bytes, so the same hashes.
    sums = {}
    for n in want_img:
        sums[f'img/{n}.jpg'] = sha256_file(src / 'img' / f'{n}.jpg')
    for n in want_eq:
        sums[f'pano/{n}.js'] = sha256_text(review_sheet.pano_script(n, (src / 'equirect' / f'{n}.jpg').read_bytes()))
    manifest = '\n'.join(f'{sums[rel]}  {rel}' for rel in planned_images(jobs)) + '\n'
    same = (build.get('render') or {}).get('images_sha256') == sha256_text(manifest)
    # 3. Other images: drop the render record and void the pages before the first byte changes, so a render
    #    that stops part-way leaves no record or page that claims the new bytes are the old images.
    pages = build.pop('pages', None)
    build.pop('render', None)
    if same:
        print('note: the same images as the recorded render: page records kept')
    else:
        void_pages(bundle, pages)
        pages = None
        write_json(bundle / 'build.json', build)
    (bundle / 'img').mkdir(exist_ok=True)
    (bundle / 'pano').mkdir(exist_ok=True)
    for n in want_img:
        shutil.copyfile(src / 'img' / f'{n}.jpg', bundle / 'img' / f'{n}.jpg')
    for n in want_eq:
        data = (src / 'equirect' / f'{n}.jpg').read_bytes()
        (bundle / 'pano' / f'{n}.js').write_text(review_sheet.pano_script(n, data), encoding='ascii', newline='\n')
    for rel in strays:                       # from an earlier plan: not hashed, not shown
        (bundle / rel).unlink()
    if strays:
        print(f'note: removed {len(strays)} files the plan no longer names, e.g. {strays[:3]}')
    if image_manifest(bundle, jobs) != manifest:
        sys.exit('the copied images do not hash as their sources did: render again')
    (bundle / 'images.sha256').write_text(manifest, encoding='utf-8', newline='\n')
    log = src / 'render_log.csv'
    build['render'] = {'tool_commit': tool_commit(), 'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
                       'images_sha256': sha256_text(manifest), 'n_img': len(want_img), 'n_pano': len(want_eq),
                       'bytes': sum((bundle / ln.split('  ', 1)[1]).stat().st_size for ln in manifest.splitlines()),
                       'render_log_sha256': sha256_file(log) if log.exists() else None,
                       'source': 'local store' if args.store else 'worker output (ingested)'}
    if pages:
        build['pages'] = pages
    write_json(bundle / 'build.json', build)
    publish(bundle, 'build.json', key_pano_ids(bundle))
    print(f'{len(want_img)} photos, {len(want_eq)} look-around panoramas, {build["render"]["bytes"] / 1e6:.0f} MB')


# =============================================================================================
# page
# =============================================================================================

def export_meta(build, rater):
    return {'rater': rater, 'rubric_version': RUBRIC_VERSION, 'rubric_sha256': build['rubric']['sha256'],
            'cards_sha256': build['cards_sha256'], 'images_sha256': build['render']['images_sha256'],
            'tool_commit': build['pages'][rater]['page_commit'] if rater in build.get('pages', {}) else None}


def bind_for(meta):
    """The string the module mixes into the items hash: the rater, the rubric, the cards and the images."""
    keys = ('rater', 'rubric_sha256', 'cards_sha256', 'images_sha256')
    return sha256_text(json.dumps({k: meta[k] for k in keys}, sort_keys=True, separators=(',', ':')))


INTRO = '''<p><b>Is there a sidewalk along this side of the street, between line A and line B?</b> One answer per card.
Every photo on a card is aimed at a point of the stretch. Photos run from end A to end B, left to right, numbered in
that order; A is the end on your left when you face this side of the street. A <b>gate</b> marks each end: a yellow
line across the side, with a post and the letter, and a short arrow at the post's foot pointing into the stretch.
A gate is drawn only where a camera is close enough to place it, to within about 2-3 m; each caption says where the
other gate is. The map beside the answers shows the stretch from A (left) to B (right), the cameras, and a line from
each camera to the point its photo is aimed at.</p>
<p>Open a photo for the zoom view: <kbd>[</kbd> and <kbd>]</kbd> step through the card's photos, and <kbd>L</kbd>
turns around in the panorama it came from, with pins at gates A and B. <kbd>m</kbd> hides the marks.</p>'''


def rubric_html():
    lines = RUBRIC.strip().splitlines()
    items = ''.join(f'<li>{html.escape(ln[2:])}</li>' for ln in lines if ln.startswith('- '))
    return (f'<p>{html.escape(lines[0])}. Its text and sha256 ({RUBRIC_SHA256[:12]}...) are in '
            f'build.json and every export.</p><ul>{items}</ul>')


def cmd_page(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    build = read_json(bundle / 'build.json')
    if not build.get('render'):
        sys.exit('no render recorded: run render first')
    if build['rubric']['sha256'] != RUBRIC_SHA256:
        # the page shows RUBRIC, and the export would carry build.json's hash: they must agree (review 1 S3)
        sys.exit(f'this script\'s rubric (sha256 {RUBRIC_SHA256[:12]}...) is not the one plan recorded '
                 f'({build["rubric"]["sha256"][:12]}...): refusing to build a page that shows another rubric')
    cards_text = (bundle / 'cards.json').read_text(encoding='utf-8')
    if sha256_text(cards_text) != build['cards_sha256']:
        sys.exit('cards.json differs from the one plan recorded')
    if sha256_file(bundle / 'render_jobs.json') != build['render_jobs_sha256']:
        sys.exit('render_jobs.json differs from the one plan recorded')
    jobs = read_json(bundle / 'render_jobs.json')
    missing = missing_images(bundle, jobs)
    if missing:
        sys.exit(f'{len(missing)} planned images are missing, e.g. {missing[:3]}: render again')
    strays = stray_images(bundle, jobs)
    if strays:
        sys.exit(f'{len(strays)} entries in img/ or pano/ are not in the plan, e.g. {strays[:3]}: delete them '
                 '(an OS file such as Thumbs.db is safe to delete), or render again, which voids the page '
                 'if the images changed')
    manifest = image_manifest(bundle, jobs)
    if sha256_text(manifest) != build['render']['images_sha256']:
        sys.exit('the images differ from the ones render recorded (images.sha256): refusing to build a page on them')
    if (bundle / 'images.sha256').read_text(encoding='utf-8') != manifest:
        sys.exit('images.sha256 differs from the files: refusing')
    rater = args.rater
    if not review_sheet.SHEET_RE.match(rater):
        sys.exit('--rater must match [a-z0-9_-]+')
    build.setdefault('pages', {})[rater] = {'page_commit': tool_commit(),
                                            'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}
    meta = export_meta(build, rater)
    page = json.loads(cards_text)
    cards = []
    for c in page:
        views = [{'img': p['img'], 'alt': p['alt'], 'caption': p['caption'], 'pano_id': p.get('pano'),
                  'yaw': p.get('yaw'), 'pitch': p.get('pitch'), 'marks': p.get('marks', []), 'pins': p.get('pins', [])}
                 for p in c['photos']]
        cards.append({'id': c['card_id'], 'label': c['label'], 'views': views, 'notice': c['notice'] or None,
                      'aside_html': c['minimap_svg']})
    sheet = build['sheet']
    title = ('PRACTICE: ' if build['practice'] else '') + 'NoSidewalk stretch review (#220)'
    doc = review_sheet.build_card_sheet(
        sheet=sheet, title=title, intro_html=MINIMAP_CSS + INTRO, question=QUESTION, verdicts=VERDICTS, cards=cards,
        export_label=rater, reference_html=rubric_html(), reference_title='Rubric v1',
        card_min_px=1100, bind=bind_for(meta), export_meta=meta, look_on_demand=True)
    build['pages'][rater].update({'items_sha256_16': review_sheet.items_sha([c['id'] for c in cards], bind_for(meta)),
                                  'export_meta': meta})
    out = bundle / f'index__{rater}.html'
    out.write_text(doc, encoding='utf-8', newline='\n')
    write_json(bundle / 'build.json', build)
    publish(bundle, 'build.json', key_pano_ids(bundle))
    print(f'wrote {out}')


# =============================================================================================
# score (B1's rule; amendment B3's descriptive additions)
# =============================================================================================

def wilson(k, n, z=1.96):
    """Wilson score interval for k of n, or (None, None) when n is 0.

    >>> [round(x, 4) for x in wilson(8, 10)]
    [0.4902, 0.9433]
    """
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def group_shares(verdicts, groups, ids=None):
    """Per group: counts by answer, and the missing share (missing / (missing + present); can't tell and
    undecided excluded) with its Wilson 95% interval."""
    out = {}
    for g in sorted(set(groups.values())):
        cs = [c for c, gg_ in groups.items() if gg_ == g and (ids is None or c in ids)]
        n_by = Counter(verdicts.get(c) or 'undecided' for c in cs)
        miss = sum(n_by[v] for v in MISSING)
        dec = miss + n_by['present']
        lo, hi = wilson(miss, dec)
        out[g] = {'cards': len(cs), 'by_answer': {v: n_by.get(v, 0) for v, *_ in VERDICTS + [('undecided',)]},
                  'missing': miss, 'rated_present_or_missing': dec, 'cant_tell': n_by['cant_tell'],
                  'missing_share': round(miss / dec, 4) if dec else None,
                  'wilson95': [round(lo, 4), round(hi, 4)] if dec else None}
    return out


CORRECT_DETECTIONS = 'D1 sides are correct detections (lower bound > 0.5)'


def b1_reading(shares):
    """B1's rule: D1's Wilson bounds against 0.5, and the calibration check on C1 and C2's point estimates."""
    d1 = shares.get('D1', {})
    ci = d1.get('wilson95')
    if ci is None:
        reading = 'no D1 ratings'
    elif ci[0] > 0.5:
        reading = CORRECT_DETECTIONS
    elif ci[1] < 0.5:
        reading = 'D1 sides are real false alarms (upper bound < 0.5): section 2 stands as read'
    else:
        reading = 'inconclusive'
    c1 = shares.get('C1', {}).get('missing_share')
    c2 = shares.get('C2', {}).get('missing_share')
    unreliable = (c1 is not None and c1 < 0.7) or (c2 is not None and c2 > 0.3)
    return {'reading': reading, 'calibration': {'C1_missing_share': c1, 'C2_missing_share': c2,
                                               'unreliable': bool(unreliable),
                                               'rule': 'unreliable if C1 < 0.7 or C2 > 0.3'}}


def rescore_precision(readout_rows, key, verdicts):
    """B1's secondary: readout (R) and q75 (Q) precision on Columbus test partial vs present, as section 2
    scored it and with every reviewed side Jon rates missing (D1 or D2) counted a true detection."""
    rated_missing = {kc['face_uid'] for cid, kc in key['cards'].items()
                     if kc['group'] in ('D1', 'D2') and verdicts.get(cid) in MISSING}
    rows = [r for r in readout_rows if r['city'] == 'columbus' and r['split'] == 'test'
            and r['tier'] in ('partial', 'present_mixed', 'present_clean')]
    out = {}
    for arm, flag in (('R', lambda r: r['R_call'] == '1'), ('Q', lambda r: float(r['q75']) <= 0.28 + 1e-12)):
        fl = [r for r in rows if flag(r)]
        tp = sum(r['tier'] == 'partial' for r in fl)
        fp = len(fl) - tp
        moved = sum(r['tier'] != 'partial' and r['face_uid'] in rated_missing for r in fl)
        out[arm] = {'flagged': len(fl), 'precision': round(tp / len(fl), 4) if fl else None,
                    'precision_rescored': round((tp + moved) / len(fl), 4) if fl else None,
                    'present_flags_rated_missing': moved, 'false_alarms': fp}
    return out


def precision_rescore_block(b1, arms):
    """B1 registers the precision re-score as a secondary result of the 'correct detections' branch only
    (review 1 N7): it is computed either way, and ``applies`` says whether it is a result."""
    return {'applies': b1['reading'] == CORRECT_DETECTIONS,
            'rule': 'a B1 result only when D1 reads as correct detections (lower bound > 0.5); descriptive otherwise',
            **arms}


def default_verdicts(bundle, sheet, rater):
    """The export score reads without --verdicts: the newest ``<sheet>__<rater>__<stamp>.json`` in the bundle,
    else the fixed name pages wrote before #242 (``verdicts__<rater>.json``); exits when there is neither."""
    p = review_sheet.newest_export(bundle, sheet, rater)
    if p is None and (bundle / f'verdicts__{rater}.json').exists():
        p = bundle / f'verdicts__{rater}.json'
    if p is None:
        sys.exit(f'no export for rater {rater!r} in {bundle}: move the page\'s download '
                 f'({sheet}__{rater}__<YYYY-MM-DD_HHMM>.json) there, or pass --verdicts')
    print(f'reading {p.name}')
    return p


def cmd_score(args):
    bundle = Path(args.bundle or DEFAULT_BUNDLE)
    build = read_json(bundle / 'build.json')
    if build.get('practice'):
        sys.exit('this is a practice bundle: it is never scored')
    rater = args.rater
    page = (build.get('pages') or {}).get(rater)
    if not page:
        sys.exit(f'no page for rater {rater!r} in build.json')
    vpath = Path(args.verdicts) if args.verdicts else default_verdicts(bundle, build['sheet'], rater)
    v = read_json(vpath)
    key = read_json(bundle / 'cards_key.json')
    if sha256_file(bundle / 'cards_key.json') != build['inputs']['key']['sha256']:
        sys.exit('cards_key.json differs from the key plan read')
    if v.get('sheet') != build['sheet']:
        sys.exit(f'the export is for sheet {v.get("sheet")!r}, not {build["sheet"]!r}')
    if v.get('meta') != page['export_meta']:
        sys.exit('the export\'s meta (rater, rubric, cards, images, commit) differs from build.json\'s page')
    if v.get('items_sha256_16') != page['items_sha256_16']:
        sys.exit('the export\'s items hash differs from the page build.json recorded')
    ids = sorted(key['cards'])
    verdicts = {c: (v.get('verdicts') or {}).get(c) for c in ids}
    bad = sorted(c for c, x in verdicts.items() if x is not None and x not in {a for a, *_ in VERDICTS})
    if bad:
        sys.exit(f'unknown answers on {bad[:5]}')
    undecided = [c for c in ids if not verdicts[c]]
    if undecided and not args.interim:
        sys.exit(f'{len(undecided)} cards undecided (e.g. {undecided[:5]}): finish them, or pass --interim')
    groups = {c: kc['group'] for c, kc in key['cards'].items()}
    seen = set(build.get('seen_before') or [])
    flagged = set(build.get('flags') or {})
    shares = group_shares(verdicts, groups)
    import csv
    with open(FACE_READOUT, newline='', encoding='utf-8') as f:
        readout = list(csv.DictReader(f))
    score = {
        'sheet': build['sheet'], 'rater': rater, 'interim': bool(args.interim),
        'score_commit': tool_commit(), 'at': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'verdicts_sha256': sha256_file(vpath), 'build_cards_sha256': build['cards_sha256'],
        'images_sha256': build['render']['images_sha256'], 'rubric_sha256': build['rubric']['sha256'],
        'face_readout_sha256': sha256_file(FACE_READOUT),
        'undecided': len(undecided),
        'groups': shares,
        'b1': b1_reading(shares),
        'precision_rescore': precision_rescore_block(b1_reading(shares), rescore_precision(readout, key, verdicts)),
        'descriptive': {
            'cant_tell_per_group': {g: s['cant_tell'] for g, s in shares.items()},
            'without_flagged_cards': {'flags': sorted(FLAG_NAMES), 'n_left_out': len(flagged & set(ids)),
                                      'groups': group_shares(verdicts, groups, set(ids) - flagged)},
            'without_seen_before': {'seen_before': sorted(seen),
                                    'groups': group_shares(verdicts, groups, set(ids) - seen)},
        },
    }
    name = 'score_interim.json' if args.interim else 'score.json'
    write_json(bundle / name, score)
    if not args.interim:
        publish(bundle, 'score.json', key_pano_ids(bundle))
    if args.interim:
        # a rater may run this mid-review: no shares on the terminal (review 1 N7); they are in the file
        print(f'wrote {bundle / name} ({len(undecided)} undecided); shares not printed for an interim score')
        return
    print(json.dumps({'groups': {g: (s['missing_share'], s['wilson95']) for g, s in shares.items()},
                      'b1': score['b1']}, indent=1))


# =============================================================================================
# selftest: the standalone worker against the repo's own functions
# =============================================================================================

def selftest(img, specs=((0.0, CROP_PITCH), (91.234, CROP_PITCH), (271.5, CROP_PITCH), (359.9, CROP_PITCH)),
             size=CROP_SIZE, fov=CROP_FOV, quality=JPEG_QUALITY):
    """Raises AssertionError unless ns_stretch_render renders ``img`` (a PIL image) to the same arrays and the
    same JPEG bytes as panorama.normalize_image and footway_segmentation's tile geometry and sampler."""
    import io
    from PIL import Image
    import ns_stretch_render as rr
    from panorama import normalize_image
    from footway_segmentation import tile_pixel_to_equirect, sample_bilinear

    def jpeg(a):
        b = io.BytesIO()
        (a if isinstance(a, Image.Image) else Image.fromarray(a)).save(b, format='JPEG', quality=quality)
        return b.getvalue()

    img = img.convert('RGB')
    ref_eq, got_eq = normalize_image(img), rr.normalize_image(img)
    assert (np.asarray(ref_eq) == np.asarray(got_eq)).all(), 'equirect prep differs'
    assert jpeg(ref_eq) == jpeg(got_eq), 'equirect JPEG bytes differ'
    full = rr.crop_2to1(img)
    # the crop step is normalize_image's own: resizing it as normalize_image does gives its output
    assert (np.asarray(full.resize(ref_eq.size, Image.BILINEAR) if full.size != ref_eq.size else full)
            == np.asarray(ref_eq)).all(), 'crop to 2:1 differs from normalize_image\'s'
    arr = np.asarray(full)
    for heading, pitch in specs:
        x, y = tile_pixel_to_equirect(heading, pitch, size, fov)
        ref = np.clip(np.rint(sample_bilinear(arr, x, y)), 0, 255).astype(np.uint8)
        got = rr.render_crop(arr, heading, pitch, size, fov)
        assert (ref == got).all(), f'crop at heading {heading} differs'
        assert jpeg(ref) == jpeg(got), f'crop JPEG bytes at heading {heading} differ'
    return len(specs)


def cmd_selftest(args):
    from PIL import Image
    rng = np.random.default_rng(1)
    w = args.width
    imgs = {'synthetic': Image.fromarray(rng.integers(0, 256, (w // 8, w // 4 + 3, 3), dtype=np.uint8)).resize(
        (w + 12, w // 2), Image.NEAREST)}
    if args.pano:
        Image.MAX_IMAGE_PIXELS = None
        imgs['local'] = Image.open(args.pano)
    for name, im in imgs.items():
        n = selftest(im)
        print(f'{name} {im.size}: equirect prep and {n} crops, arrays and JPEG bytes identical to the repo\'s')


# =============================================================================================

EXPORT_SHA256 = '9e1c2a383ce3decbea945b391494bf6566eb314c5f08928f4bbf77c73a7a9078'  # Jon's scored B1 export


def cmd_rescore(args):
    """B1's precision re-score on the current ``face_readout.csv``, from the committed D1/D2 verdicts.

    PR 234 re-ran the readout with a deterministic tie rule after B1 was scored (``score.json``, at 77377b9, read
    the old readout). This recomputes only the precision re-score, from ``d1d2_verdicts.json``: Jon's 58 D1/D2
    answers as ``[card_id, group, face_uid, verdict]``, extracted from the scored export (sha256 in score.json).
    The group shares and B1's reading do not depend on the readout and are unchanged. A flag on a side that was
    never rated stays a false alarm, so a readout flagging sides outside D1/D2 gets a lower bound.
    """
    import csv
    rows = json.loads(Path(args.d_verdicts).read_text(encoding='utf-8'))
    key = {'cards': {c: {'group': g, 'face_uid': f} for c, g, f, _ in rows}}
    verdicts = {c: v for c, _, _, v in rows}
    out = {'d_verdicts_sha256': sha256_file(args.d_verdicts), 'export_sha256': EXPORT_SHA256, 'readouts': {}}
    for fr in args.face_readout or [str(FACE_READOUT)]:
        if Path(fr).name in out['readouts']:
            sys.exit(f'two --face-readout files named {Path(fr).name}: rename one')
        with open(fr, newline='', encoding='utf-8') as f:
            readout = list(csv.DictReader(f))
        res = rescore_precision(readout, key, verdicts)
        rated = {f for _, _, f, _ in rows}
        res['R']['unrated_flags'] = sum(r['city'] == 'columbus' and r['split'] == 'test' and r['R_call'] == '1'
                                        and r['tier'] in ('present_mixed', 'present_clean')
                                        and r['face_uid'] not in rated for r in readout)
        out['readouts'][Path(fr).name] = {'sha256': sha256_file(fr), **res}
    text = json.dumps(out, indent=1)
    if args.out:
        Path(args.out).write_text(text + '\n', encoding='utf-8')
    print(text)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('plan', help='cards, photos, gates and render jobs: no imagery')
    p.add_argument('--key', required=True)
    p.add_argument('--streets', required=True)
    p.add_argument('--panos', required=True)
    p.add_argument('--store-list', required=True)
    p.add_argument('--store-dims', required=True,
                   help='ns_stretch_render.py --census output: drops panos whose store file is not the recorded size')
    p.add_argument('--seen-before', default='', help='card ids already opened on the artifact page (J4)')
    p.add_argument('--seen-before-note', default='', help='where the --seen-before ids came from')
    p.add_argument('--practice', action='store_true', help='a practice key, into the practice bundle (J6)')
    p.add_argument('--replace-pages', action='store_true',
                   help='replace a plan that has a page built on it (voids the page: its ratings cannot be scored)')
    p.add_argument('--bundle')
    p = sub.add_parser('render', help='cut the photos and panoramas, or ingest the worker\'s output')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--store', help='a local pano store (<id[:2]>/<id>.jpg); runs the worker here')
    g.add_argument('--ingest', help='the worker\'s --out directory, pulled back from the host')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--bundle')
    p = sub.add_parser('page', help='one rater\'s page')
    p.add_argument('--rater', required=True)
    p.add_argument('--bundle')
    p = sub.add_parser('score', help='B1\'s rule on one rater\'s export')
    p.add_argument('--rater', required=True)
    p.add_argument('--verdicts', help='default: the newest <bundle>/<sheet>__<rater>__<YYYY-MM-DD_HHMM>.json, '
                   'else <bundle>/verdicts__<rater>.json')
    p.add_argument('--interim', action='store_true', help='score a partial export (never published)')
    p.add_argument('--bundle')
    p = sub.add_parser('rescore', help="B1's precision re-score on the current readout (PR 234)")
    p.add_argument('--d-verdicts', default=str(REPO_ROOT / 'docs/data/ns_stretch_220/d1d2_verdicts.json'))
    p.add_argument('--face-readout', action='append', help='default: the committed face_readout.csv')
    p.add_argument('--out')
    p = sub.add_parser('selftest', help='the worker renders the same bytes as the repo')
    p.add_argument('--pano', help='a local store panorama to test on as well')
    p.add_argument('--width', type=int, default=4096, help='synthetic panorama width')
    a = ap.parse_args(argv)
    {'plan': cmd_plan, 'render': cmd_render, 'page': cmd_page, 'score': cmd_score, 'rescore': cmd_rescore, 'selftest': cmd_selftest}[a.cmd](a)


if __name__ == '__main__':
    main()
