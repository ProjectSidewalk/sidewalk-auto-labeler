"""Put a NoSidewalk label's dot on visible ground (#220). PROPOSAL, used only by scripts/emit_nosidewalk.py.

``nosidewalk_labels.assign_hosts`` computes the pixel from maps and flat ground, so on steep streets the dot
lands on a retaining wall, a hedge or a parked car. ``settle`` looks at a segmentation (Mapillary Vistas class
names) of the hosting side view and slides the dot along its own bearing to ground a sidewalk could use.
Looking at the image for the road edge is the idea of the NoCurbRamp track's "rule D"
(``nocurbramp_curb.py``: ``walk``, ``choose``; Claude Opus 5.6, 2026-12-23).

The server derives the map position from the pixel, so the label moves on the map with the dot. The dot never
changes bearing and never comes nearer the centreline than ``MIN_OFFSET_M``, so it keeps its street side.
"""
import math

import numpy as np

import geo
import ps_placement

VIEW_PX, VIEW_FOV_DEG, VIEW_PITCH_DEG = 1024, 90.0, -30.0       # detectors.nosidewalk.lateral_view's
ROADWAY = {'Road', 'Lane Marking - Crosswalk', 'Lane Marking - General', 'Crosswalk - Plain', 'Bike Lane',
           'Service Lane', 'Manhole', 'Catch Basin', 'Pothole', 'Parking'}
GROUND = {'Terrain', 'Sand', 'Snow', 'Sidewalk', 'Curb', 'Curb Cut', 'Pedestrian Area'}
VEHICLE = {'Car', 'Truck', 'Bus', 'Caravan', 'Trailer', 'Other Vehicle', 'Motorcycle', 'Boat', 'On Rails'}
UNSEEN = {'Ego Vehicle', 'Car Mount'}
STEP_M = 0.1
FRAME = 'side_profile_v1_ground'      # models.NoSidewalk.detection_decode of labels placed with a Settler
MIN_OFFSET_M = 1.5      # Project Sidewalk records no side within 1 m of the centreline


def view_pixel(rel_deg, depression_deg):
    """(col, row) in the side view of a direction ``rel_deg`` right of the view's yaw, or None outside it.

    >>> view_pixel(0, 30)
    (512, 512)
    """
    a, e, p = math.radians(rel_deg), -math.radians(depression_deg), math.radians(VIEW_PITCH_DEG)
    f = VIEW_PX / 2 / math.tan(math.radians(VIEW_FOV_DEG / 2))
    fwd, right, up = math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)
    z = fwd * math.cos(p) + up * math.sin(p)
    if z <= 0:
        return None
    c, r = VIEW_PX / 2 + f * right / z, VIEW_PX / 2 - f * (up * math.cos(p) - fwd * math.sin(p)) / z
    return (int(c), int(r)) if 0 <= c < VIEW_PX and 0 <= r < VIEW_PX else None


def depression(range_m):
    return math.degrees(math.atan2(ps_placement.CAMERA_HEIGHT_M, range_m))


def ray(seg, names, rel_deg, ranges):
    """One letter per range along the bearing: g ground, r roadway, v vehicle, p plants, o other object, '-' not seen."""
    out = []
    for d in ranges:
        q = view_pixel(rel_deg, depression(d))
        n = names[int(seg[q[1], q[0]])] if q else None
        out.append('-' if n is None or n in UNSEEN else 'r' if n in ROADWAY else 'g' if n in GROUND
                   else 'v' if n in VEHICLE else 'p' if n == 'Vegetation' else 'o')
    return ''.join(out)


KEEP_M = 0.3            # the dot is on ground when all it covers this far along the ray is ground
MIN_STRIP_M = 0.4       # a shorter run of ground is a segmentation fringe
INSET_M = 0.5           # how far inside a strip of ground the dot goes (its middle when the strip is thinner)
PLANT_IN_M = 0.3        # with no ground strip: onto the low edge of the plants ...
FOOT_M = 0.2            # ... or this far in front of the foot of a wall, fence or rail
MAX_OUT_M = 3.0         # looking away from the road, past a parked car or the road's edge


def runs(letters, wanted):
    """[(first, last)] index runs of ``wanted`` letters.

    >>> runs('rrggov', 'g')
    [(2, 3)]
    """
    out, start = [], None
    for i, c in enumerate(letters + ' '):
        if c in wanted and start is None:
            start = i
        elif c not in wanted and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def settle(letters, ranges, now_m, min_m):
    """(range_m, status) for the dot now at ``now_m`` on a ray read by ``ray``; range None when this view shows
    no usable ground. ``min_m``: the nearest range allowed (the label's street side).

    'kept': already on ground, or on paving with no ground in front of it to tell (a driveway, a lot).
    'moved': to the nearest strip of ground; toward the road first, since that is where a sidewalk runs.
    'edge': no strip of ground, so to where the roadway meets the plants, wall, fence or rail.

    >>> r = [i / 10 for i in range(20, 100)]
    >>> settle('r' * 30 + 'g' * 20 + 'o' * 30, r, 8.0, 2.5)        # road to 5 m, verge to 7 m, then a wall
    (6.4, 'moved')
    >>> settle('r' * 50 + 'o' * 30, r, 8.0, 2.5)
    (6.8, 'edge')
    >>> settle('r' * 30 + 'v' * 50, r, 8.0, 2.5)                   # a parked car
    (None, 'no ground')
    """
    ranges = np.asarray(ranges)
    i = int(np.argmin(np.abs(ranges - now_m)))
    k = round(KEEP_M / STEP_M)
    if set(letters[max(0, i - k):i + k + 1]) == {'g'}:
        return now_m, 'kept'
    here = letters[i]
    strips = [(a, b) for a, b in runs(letters, 'g')
              if ranges[b] - ranges[a] >= MIN_STRIP_M - 1e-6 and ranges[b] >= min_m]
    inside = [s for s in strips if ranges[s[0]] <= now_m]
    if inside:                                          # nearest strip at or in front of the dot
        a, b = inside[-1]
        gap = min(INSET_M, (ranges[b] - ranges[a]) / 2)
        d = min(max(now_m, ranges[a] + gap), ranges[b] - gap)
        return round(float(max(d, min_m)), 2), 'moved'
    beyond = [s for s in strips if ranges[s[0]] - now_m <= MAX_OUT_M]
    if beyond and here in 'rv':
        a, b = beyond[0]
        return round(float(ranges[a] + min(INSET_M, (ranges[b] - ranges[a]) / 2)), 2), 'moved'
    # No strip of ground: the line where the roadway (or our own car's roof, for plants) meets the object.
    if here in 'po':
        j = i
        while j > 0 and letters[j - 1] in 'po':
            j -= 1
        before = letters[:j]
        ok = before.endswith('r') or (letters[j] == 'p' and before and not before.strip('v-'))
    elif here == 'r':
        j = next((k for k in range(i, len(letters)) if letters[k] != 'r'), None)
        ok = j is not None and letters[j] in 'po' and ranges[j] - now_m <= MAX_OUT_M
    else:
        ok = False
    if ok:
        d = float(ranges[j]) + (PLANT_IN_M if letters[j] == 'p' else -FOOT_M)
        if d >= min_m:
            return round(d, 2), 'edge'
    return (now_m, 'kept') if here == 'r' else (None, 'no ground')


class Settler:
    """``assign_hosts``' ``settle``: ``seg_of(view)`` gives the view's class-index map, or None if it has none."""

    def __init__(self, seg_of, names):
        self.seg_of, self.names = seg_of, names

    def __call__(self, view, rel_deg, range_m):
        seg = self.seg_of(view)
        if seg is None:
            return None, 'no segmentation'
        # The panorama already sits view['cross'] m towards one side; the dot must stay MIN_OFFSET_M out.
        toward = view.get('cross', 0.0) * view['side']
        near = max(1.5, (MIN_OFFSET_M - toward) / max(0.2, math.cos(math.radians(rel_deg))))
        ranges = np.arange(1.5, range_m + MAX_OUT_M + 1.5, STEP_M)
        return settle(ray(seg, self.names, rel_deg, ranges), ranges, range_m, near)
