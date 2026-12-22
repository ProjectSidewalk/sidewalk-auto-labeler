"""Crosswalk outlines from SAM 2.1 for the outline ground-truth page (issue 252): an outline_proposals/1 file.

SAM is not asked for "the crosswalk": prompted with a point it returns one stripe or the whole road, and prompted
with a segmenter's box it returns that segmenter's shape again. It does cut out single painted stripes and lines
very well, so it is used as a paint finder and plain geometry does the rest:

1. `pieces` (needs torch and transformers): square views round the panorama; in each, the brightest spots against
   their surroundings are point prompts; masks that are confident, small and brighter than the road are kept.
   One JSON per pano, so step 2 can be rerun without the model.
2. `shapes` (numpy and scipy only): at each of the rater's marks, on flat ground, the two parallel lines on either
   side of it. The outline is their convex hull. A mark on a row of parallel stripes gets nothing: any two stripes
   of a zebra would pass for a pair, and a segmenter's own shape is good there.

A mark without a pair gets no proposal, and unprompted shapes are never proposed: the page then falls back to the
next source in its order, so every shape in this file is SAM's own. Analysis-only: whether it saves a rater time has
not been measured (docs/commands.md).

Marks come from an outline_proposals/1 file (its seeds). Each proposal has `made`: {"prompt": "mark", "kind": "pair",
"pieces": n}. outline_proposals.py merge drops that key; the proposal `id` names the content, so it joins back.

transformers and torch are analysis-only: deliberately not in requirements.txt.

Usage:
    python scripts/outline_sam.py pieces --ids ids.txt --images <dir of <id>.jpg> --out <pieces dir>
    python scripts/outline_sam.py shapes --prompts marks.json --pieces <pieces dir> --out sam.json
"""
import argparse
import hashlib
import json
import math
import time
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

SCHEMA = 'outline_proposals/1'
PIECES_SCHEMA = 'sam_pieces/2'      # /1 held a mask's limits against the whole mask, not the part that is kept
SOURCE_ID = 'sam21'
MODEL = 'facebook/sam2.1-hiera-large'
REVISION = '665f8e2ad61cf5f53d65644ff27c8ee525124610'

# --- pieces: views, prompts, masks
VIEW_PX = 1024
RINGS = ((80.0, -22.0, 45), (40.0, -8.0, 30))   # (field of view, pitch, yaw step) in degrees: near road, far road
CELL_PX = 32                # at most one prompt per cell of the view
HAT_WINDOW_PX = 124         # "surroundings" of a pixel: the median of this window
MIN_HAT = 14.0              # a prompt is this much brighter than its surroundings (0-255, darkest channel)
MIN_MASK_HAT = 10.0         # ... and a kept mask on average
MIN_SCORE = 0.7             # SAM's own estimate of the mask's IoU
MAX_AREA = 0.06             # of the view
MIN_AREA_PX = 40
MIN_SOLID = 0.6             # mask area over its hull's
TOP_Y = 0.515               # nothing above this (2.7 deg down, about 55 m)
SAME_MASK_IOU = 0.8
BATCH = 64

# --- shapes: metres on flat ground
CAMERA_HEIGHT_M = 2.6       # geo.DEFAULT_CAMERA_HEIGHT_M
PARALLEL_DEG = 14.0
LINE_MAX_WIDTH, LINE_MIN_LENGTH = 1.3, 2.5
JOIN_GAP, JOIN_OFFSET, JOIN_DEG = 5.0, 0.5, 9.0
PAIR_SEP = (1.7, 6.5)       # between the two lines' centres
PAIR_OVERLAP = 0.5          # of the shorter line
PAIR_LONGER = 1.2           # the shorter line over the distance between them: two zebra stripes are not a pair
LINE_MAX_LENGTH = 30.0      # longer is a lane line
END_SLACK = 1.0             # the mark may be this far past the lines' ends, or outside a row of stripes
SIDE_SLACK = 0.5            # ... or outside the two lines
RAIL_OFFSET, RAIL_NEAR = 0.8, 4.0   # a piece in line with the camera that starts this near is a roof rail
STRIPE_LENGTH, STRIPE_WIDTH = (1.2, 7.0), (0.15, 1.4)
STRIPE_STEP = 2.6           # between neighbouring stripes
MIN_STRIPES = 3

# --- outline
MAX_VERTICES = 12
SIMPLIFY_FRAC = 0.005       # a corner that adds less than this share of the area is dropped
PARAMS = {k.lower(): globals()[k] for k in (
    'VIEW_PX', 'RINGS', 'CELL_PX', 'HAT_WINDOW_PX', 'MIN_HAT', 'MIN_MASK_HAT', 'MIN_SCORE', 'MAX_AREA', 'MIN_AREA_PX',
    'MIN_SOLID', 'TOP_Y', 'SAME_MASK_IOU', 'CAMERA_HEIGHT_M', 'PARALLEL_DEG', 'LINE_MAX_WIDTH', 'LINE_MIN_LENGTH', 'JOIN_GAP',
    'JOIN_OFFSET', 'JOIN_DEG', 'PAIR_SEP', 'PAIR_OVERLAP', 'PAIR_LONGER',
    'LINE_MAX_LENGTH', 'END_SLACK', 'SIDE_SLACK', 'RAIL_OFFSET', 'RAIL_NEAR', 'STRIPE_LENGTH', 'STRIPE_WIDTH',
    'STRIPE_STEP', 'MIN_STRIPES', 'MAX_VERTICES', 'SIMPLIFY_FRAC')}

Rect = namedtuple('Rect', 'centre angle length width')     # ground metres; angle of the long side, radians


# --- sphere, view and ground ------------------------------------------------------------------


def _vec(xy):
    """Unit vectors (east, up, north) of equirect points, x = ((yaw + 180) / 360) mod 1, y = (90 - pitch) / 180."""
    xy = np.asarray(xy, float)
    lon, lat = (xy[..., 0] - 0.5) * 2 * np.pi, (0.5 - xy[..., 1]) * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def _xy(v):
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.stack([(np.arctan2(v[..., 0], v[..., 2]) / (2 * np.pi) + 0.5) % 1.0,
                     0.5 - np.arcsin(np.clip(v[..., 1], -1, 1)) / np.pi], -1)


def _frame(forward):
    right = np.cross([0.0, 1.0, 0.0], forward)
    n = np.linalg.norm(right)
    right = right / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])      # straight up or down: any right will do
    return forward, right, np.cross(forward, right)


class View:
    """A square rectilinear view. Pixel coordinates are continuous: 0 is the left or top edge, `size` the other."""

    def __init__(self, yaw, pitch, fov, size=VIEW_PX):
        self.yaw, self.pitch, self.fov, self.size = yaw, pitch, fov, size
        self.axes = _frame(_vec([yaw / 360 + 0.5, 0.5 - pitch / 180]))
        self.t = math.tan(math.radians(fov / 2))

    def to_equirect(self, px):
        f, r, u = self.axes
        a, b = ((np.asarray(px, float)[..., k] / self.size * 2 - 1) * self.t for k in (0, 1))
        return _xy(f + a[..., None] * r - b[..., None] * u)

    def to_pixels(self, xy):
        """Pixels of equirect points; nan behind the view."""
        f, r, u = self.axes
        d = _vec(xy)
        z = np.where(d @ f > 1e-6, d @ f, np.nan)
        return np.stack([(d @ r / z / self.t + 1) / 2 * self.size, (1 - d @ u / z / self.t) / 2 * self.size], -1)

    def render(self, src):
        """The view of an equirect uint8 RGB array, bilinear, across the seam."""
        h, w = src.shape[:2]
        c = np.arange(self.size) + 0.5
        xy = self.to_equirect(np.stack(np.meshgrid(c, c), -1))
        pad = np.concatenate([src[:, -2:], src, src[:, :2]], 1)
        at = [np.clip(xy[..., 1] * h - 0.5, 0, h - 1), xy[..., 0] * w - 0.5 + 2]
        out = [ndimage.map_coordinates(pad[..., k].astype(np.float32), at, order=1) for k in range(3)]
        return np.stack(out, -1).round().clip(0, 255).astype(np.uint8)


def views(size=VIEW_PX):
    return [View(yaw, pitch, fov, size) for fov, pitch, step in RINGS for yaw in range(0, 360, step)]


def to_ground(xy):
    """(east, north) metres of an equirect point on flat ground; None at or above the horizon."""
    d = _vec(xy)
    return None if d[1] > -1e-6 else tuple(np.array([d[0], d[2]]) * CAMERA_HEIGHT_M / -d[1])


def from_ground(p):
    return tuple(float(c) for c in _xy([p[0], -CAMERA_HEIGHT_M, p[1]]))


# --- pieces of paint --------------------------------------------------------------------------


def hat(img):
    """How much brighter each pixel's darkest channel is than the median round it. (White paint is bright in all
    three; sky-blue or yellow surfaces are not.)"""
    g = img.min(2).astype(np.float32)
    small = ndimage.median_filter(g[::4, ::4], size=HAT_WINDOW_PX // 4)
    return g - np.repeat(np.repeat(small, 4, 0), 4, 1)[:g.shape[0], :g.shape[1]]


def prompt_points(h, view):
    """[(col, row)] of the brightest spot of each cell, against its surroundings (h = hat(img)), below TOP_Y."""
    smooth = ndimage.uniform_filter(h, 3)
    out = []
    for r0 in range(0, view.size, CELL_PX):
        for c0 in range(0, view.size, CELL_PX):
            cell = smooth[r0:r0 + CELL_PX, c0:c0 + CELL_PX]
            r, c = np.unravel_index(int(np.argmax(cell)), cell.shape)
            if cell[r, c] >= MIN_HAT:
                out.append((c0 + c + 0.5, r0 + r + 0.5))
    if not out:
        return []
    keep = view.to_equirect(np.array(out))[:, 1] >= TOP_Y
    return [p for p, k in zip(out, keep) if k]


def distinct(masks, scores):
    """Indices of the masks left when, best score first, any that overlaps a kept one by SAME_MASK_IOU is dropped:
    prompts on one stripe return one mask many times over."""
    if not len(masks):
        return []
    flat = masks.reshape(len(masks), -1).astype(np.float32)
    size = flat.sum(1)
    kept = []
    for i in sorted(range(len(flat)), key=lambda i: (-scores[i], i)):
        inter = flat[kept] @ flat[i]
        if not (inter >= SAME_MASK_IOU * (size[kept] + size[i] - inter)).any():
            kept.append(i)
    return kept


def piece_from_mask(mask, view, score, h):
    """The largest connected part of a mask as a piece: its hull (equirect), and whether the view's edge cuts it. None
    when that part is too small, too dim against its surroundings (h = hat of the view) or too ragged for paint."""
    lab, n = ndimage.label(mask, np.ones((3, 3), int))
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    m = lab == 1 + int(np.argmax(sizes))
    if m.sum() < MIN_AREA_PX or h[m].mean() < MIN_MASK_HAT:
        return None
    r, c = np.nonzero(m)
    corners = np.concatenate([np.stack([c + dc, r + dr], -1) for dr in (0, 1) for dc in (0, 1)]).astype(float)
    hull = ConvexHull(corners)
    if len(r) / hull.volume < MIN_SOLID:
        return None
    xy = view.to_equirect(corners[hull.vertices])
    edge = r.min() == 0 or c.min() == 0 or r.max() == view.size - 1 or c.max() == view.size - 1
    return {'hull': [[round(float(x), 6), round(float(y), 6)] for x, y in xy], 'score': round(float(score), 3),
            'hat': round(float(h[m].mean()), 1), 'solid': round(len(r) / hull.volume, 3), 'edge': bool(edge)}


def rect_of(piece):
    """The smallest rectangle round a piece on the ground, or None when part of it is above the horizon."""
    pts = [to_ground(p) for p in piece['hull']]
    if None in pts:
        return None
    pts = np.array(pts)
    try:
        pts = pts[ConvexHull(pts).vertices]
    except QhullError:
        return None
    best = None
    for a, b in zip(pts, np.roll(pts, -1, 0)):
        t = math.atan2(*(b - a)[::-1])
        rot = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
        q = pts @ rot.T
        lo, hi = q.min(0), q.max(0)
        w, h = hi - lo
        if best is None or w * h < best[0] - 1e-9:
            best = (w * h, Rect(tuple(rot.T @ ((lo + hi) / 2)), t if w >= h else t + math.pi / 2, max(w, h), min(w, h)))
    return best[1]


# --- grouping on the ground -------------------------------------------------------------------


def _turn(a, b):
    """Degrees between two undirected directions."""
    d = math.degrees(a - b) % 180
    return min(d, 180 - d)


def _local(rect, p):
    """A ground point as (along, across) the rectangle's long side, from its centre."""
    dx, dy = p[0] - rect.centre[0], p[1] - rect.centre[1]
    c, s = math.cos(rect.angle), math.sin(rect.angle)
    return dx * c + dy * s, -dx * s + dy * c


def _ends(rect):
    d = np.array([math.cos(rect.angle), math.sin(rect.angle)]) * rect.length / 2
    return np.array(rect.centre) - d, np.array(rect.centre) + d


def on_vehicle(rect):
    """Whether a piece runs along a line through the camera and starts close to it: a rail on the camera car's roof."""
    along, across = _local(rect, (0.0, 0.0))
    return abs(across) <= RAIL_OFFSET and abs(along) - rect.length / 2 <= RAIL_NEAR


def _line_through(members):
    """One rectangle over two or more, along the line that fits their ends best: the ends of a broken line say more
    than its short pieces' own directions."""
    ends = np.concatenate([_ends(r) for r in members])
    angle = math.atan2(*np.linalg.svd(ends - ends.mean(0), full_matrices=False)[2][0][::-1])
    frame = Rect(members[0].centre, angle, 0, 0)
    along = [_local(frame, e) for r in members for e in _ends(r)]
    lo, hi = min(a for a, _ in along), max(a for a, _ in along)
    across = sum(b for _, b in along) / len(along)
    c, s = math.cos(angle), math.sin(angle)
    a = (lo + hi) / 2
    centre = (frame.centre[0] + a * c - across * s, frame.centre[1] + a * s + across * c)
    return Rect(centre, angle, hi - lo, max(r.width for r in members))


def join_lines(rects):
    """[(line, [indices])]: long thin rectangles that continue each other joined into one line, longest first."""
    order = sorted((i for i, r in enumerate(rects) if r.width <= LINE_MAX_WIDTH and r.length >= 1.0
                    and r.length >= 2 * r.width), key=lambda i: (-rects[i].length, i))
    lines, left = [], list(order)
    while left:
        group = [left.pop(0)]
        line = rects[group[0]]
        grew = True
        while grew:
            grew = False
            for i in left:
                r = rects[i]
                a, b = _local(line, r.centre)
                gap = abs(a) - (line.length + r.length) / 2
                limit = JOIN_OFFSET + (0 if gap < 0 else 0.05 * gap)
                if _turn(r.angle, line.angle) <= JOIN_DEG and gap <= JOIN_GAP and abs(b) <= limit:
                    group.append(i)
                    left.remove(i)
                    line = _line_through([rects[k] for k in group])
                    grew = True
                    break
        lines.append((line, group))
    return lines


def find_pair(p, rects):
    """Indices of the pieces of the two parallel lines on either side of ground point p, or None. Of several pairs,
    the one most nearly centred on p and nearest 3 m apart."""
    lines = [(line, g) for line, g in join_lines(rects) if LINE_MIN_LENGTH <= line.length <= LINE_MAX_LENGTH]
    best = None
    for i, (a, ga) in enumerate(lines):
        for b, gb in lines[i + 1:]:
            if _turn(a.angle, b.angle) > PARALLEL_DEG:
                continue
            along, across = _local(a, b.centre)
            pa, pc = _local(a, p)
            lo, hi = max(-a.length / 2, along - b.length / 2), min(a.length / 2, along + b.length / 2)
            sep = abs(across)
            if not PAIR_SEP[0] <= sep <= PAIR_SEP[1] or hi - lo < PAIR_OVERLAP * min(a.length, b.length):
                continue
            if min(a.length, b.length) < PAIR_LONGER * sep:
                continue
            both = min(-a.length / 2, along - b.length / 2), max(a.length / 2, along + b.length / 2)
            inside = min(0, across) - SIDE_SLACK <= pc <= max(0, across) + SIDE_SLACK
            if not inside or not both[0] - END_SLACK <= pa <= both[1] + END_SLACK:
                continue
            cost = abs(pc - across / 2) + 0.3 * abs(sep - 3)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, sorted(ga + gb))
    return best and best[1]


def _once(rects, pieces, among):
    """Those of `among` left when near-copies of one rectangle (a stripe seen in two views) are reduced to the best
    scored."""
    kept = []
    for i in sorted(among, key=lambda i: (-pieces[i]['score'], i)):
        if not any(_turn(rects[i].angle, rects[k].angle) < 25 and
                   abs(_local(rects[k], rects[i].centre)[0]) < max(rects[k].length, rects[i].length) / 2 and
                   abs(_local(rects[k], rects[i].centre)[1]) < max(rects[k].width, rects[i].width) / 2 + 0.1 for k in kept):
            kept.append(i)
    return kept


def on_stripes(p, rects, pieces):
    """Whether ground point p is on a row of MIN_STRIPES or more side-by-side parallel stripes. A veto only: two
    stripes of a zebra pass for a pair of lines, and the outline round them cuts the crosswalk short."""
    left = set(_once(rects, pieces, [i for i, r in enumerate(rects) if STRIPE_LENGTH[0] <= r.length <= STRIPE_LENGTH[1]
                                     and STRIPE_WIDTH[0] <= r.width <= STRIPE_WIDTH[1] and not pieces[i]['edge']]))

    def beside(i, k):
        a, b = rects[i], rects[k]
        along, across = _local(a, b.centre)
        return (_turn(a.angle, b.angle) <= PARALLEL_DEG and min(a.length, b.length) >= 0.5 * max(a.length, b.length)
                and max(a.width, b.width) * 0.8 <= abs(across) <= STRIPE_STEP and abs(along) <= 0.5 * abs(across) + 0.4)
    while left:
        group = [min(left)]
        left.discard(group[0])
        for i in group:                                 # grows as neighbours are found
            more = sorted(k for k in left if beside(i, k) or beside(k, i))
            left -= set(more)
            group += more
        if len(group) >= MIN_STRIPES:
            eq = ConvexHull([to_ground(q) for i in group for q in pieces[i]['hull']]).equations
            if (eq[:, :2] @ np.array(p) + eq[:, 2]).max() <= END_SLACK:                    # metres outside the row
                return True
    return False


def outline(xys):
    """The convex hull of equirect points in the plane tangent at their mean, at most MAX_VERTICES corners, as
    [[x, y], ...] with x continuous along the ring; None for points more than 160 deg apart."""
    v = _vec(xys)
    n = np.linalg.norm(v.sum(0))
    if n < 1e-9:
        return None
    f, r, u = _frame(v.sum(0) / n)
    z = v @ f
    if z.min() < math.cos(math.radians(80)):
        return None
    q = np.stack([v @ r / z, v @ u / z], -1)
    hull = ConvexHull(q)
    ring, area = q[hull.vertices].tolist(), hull.volume

    def cost(i):
        (ax, ay), (bx, by), (cx, cy) = ring[i - 1], ring[i], ring[(i + 1) % len(ring)]
        return abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
    while len(ring) > 4:
        i = min(range(len(ring)), key=cost)
        if len(ring) <= MAX_VERTICES and cost(i) > SIMPLIFY_FRAC * area:
            break
        ring.pop(i)
    return unwrap(_xy([f + a * r + b * u for a, b in ring]).tolist())


def unwrap(ring):
    """x made continuous along the ring, the first in [0, 1); six decimals, as the page stores them."""
    out = []
    for x, y in ring:
        x = round(x % 1.0, 6) % 1.0 if not out else x + round(out[-1][0] - x)
        out.append([round(x, 6) + 0.0, round(y, 6)])         # + 0.0: no -0.0, which would change the id
    return out


def shape_at(xy, pieces):
    """(ring, {'kind': 'pair', 'pieces': n}) for the two-line crosswalk at an equirect point, or None."""
    p = to_ground(xy)
    if p is None:
        return None
    have = [(q, r) for q in pieces if (r := rect_of(q)) is not None and not on_vehicle(r)]
    pieces, rects = [q for q, _ in have], [r for _, r in have]
    idx = None if on_stripes(p, rects, pieces) else find_pair(p, rects)
    ring = idx and outline([v for i in idx for v in pieces[i]['hull']])
    return (ring, {'kind': 'pair', 'pieces': len(idx)}) if ring else None


# --- the proposals file -----------------------------------------------------------------------


def proposal(seed, ring, made):
    """A proposal with the id scripts/outline_proposals.py gives the same content."""
    text = json.dumps([SOURCE_ID, seed, ring], separators=(',', ':'))
    return {'id': 'v' + hashlib.sha256(text.encode('utf-8')).hexdigest()[:8], 'source': SOURCE_ID, 'seed': seed,
            'vertices': ring, 'score': None, 'made': made}


def pano_shapes(entry, pieces):
    """A proposal at each mark that lies between two lines; none on a pano that hides its marks from the rater."""
    if entry.get('mode', 'seeded') != 'seeded':
        return []
    found = [(m['id'], shape_at((m['x'], m['y']), pieces)) for m in entry.get('seeds', [])]
    return [proposal(sid, got[0], {'prompt': 'mark', **got[1]}) for sid, got in found if got]


def shapes_document(prompts, pieces, source):
    """The outline_proposals/1 document for every pano of `prompts` (the same schema), from {pano_id: pieces}."""
    marks = [s for s in prompts['sources'] if s['id'] == 'marks']
    panos = {i: {'mode': p.get('mode', 'seeded'), 'seeds': p.get('seeds', []), 'proposals': pano_shapes(p, pieces[i])}
             for i, p in prompts['panos'].items()}
    return {'schema': SCHEMA, 'label_type': prompts['label_type'], 'frame': 'equirect_norm', 'edge': 'great_circle',
            'sources': marks + [source], 'panos': panos}


# --- the model --------------------------------------------------------------------------------


class Sam:
    def __init__(self, model=MODEL, revision=REVISION, device=None):
        import torch
        import transformers
        from transformers import Sam2Model, Sam2Processor
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else
                                 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.processor = Sam2Processor.from_pretrained(model, revision=revision)
        self.model = Sam2Model.from_pretrained(model, revision=revision).to(self.device).eval()
        self.provenance = {'model': model, 'revision': resolved_revision(self.model, model, revision),
                           'torch': torch.__version__, 'transformers': transformers.__version__, 'device': self.device}

    def pieces(self, img, view):
        """The pieces of paint of one rendered view."""
        h, torch, out = hat(img), self.torch, []
        points = prompt_points(h, view)
        if not points:
            return []
        found_low, found_score = [], []
        with torch.inference_mode():
            pixels = self.processor(images=img, return_tensors='pt')['pixel_values'].to(self.device)
            emb = self.model.get_image_embeddings(pixels)
            for k in range(0, len(points), BATCH):
                part = points[k:k + BATCH]
                inp = self.processor(original_sizes=[[view.size] * 2], return_tensors='pt',
                                     input_points=[[[[float(c) for c in p]] for p in part]], input_labels=[[[1]] * len(part)])
                o = self.model(image_embeddings=emb, multimask_output=True,
                               input_points=inp['input_points'].to(self.device, torch.float32),
                               input_labels=inp['input_labels'].to(self.device))
                scores, low = o.iou_scores[0].float().cpu().numpy(), o.pred_masks[0].float()
                share = (low > 0).float().mean((-1, -2)).cpu().numpy()
                ok = (scores >= MIN_SCORE) & (share <= MAX_AREA) & (share > 0)
                found_low.append(low.cpu().numpy()[ok])
                found_score.append(scores[ok])
            low, scores = np.concatenate(found_low), np.concatenate(found_score)
            for k in distinct(low > 0, scores):
                m = torch.nn.functional.interpolate(torch.from_numpy(low[k])[None, None], (view.size, view.size),
                                                    mode='bilinear', align_corners=False)[0, 0].numpy() > 0
                p = piece_from_mask(m, view, scores[k], h)
                if p:
                    out.append(p)
        return out


def resolved_revision(model, name, asked):
    """The commit that was loaded; refuse when it cannot be read or is not the one asked for."""
    got = getattr(model.config, '_commit_hash', None)
    if not got:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(name, 'config.json', revision=asked)
        got = Path(path).parent.name if isinstance(path, str) else None
    if got != asked:
        raise ValueError(f'loaded revision {got!r} of {name}, asked for {asked!r}')
    return got


# --- commands ---------------------------------------------------------------------------------


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_pieces(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = list(dict.fromkeys(Path(a.ids).read_text(encoding='utf-8').split()))
    params = {k: PARAMS[k] for k in list(PARAMS)[:list(PARAMS).index('camera_height_m')]}
    want = {'model': a.model, 'revision': a.revision, 'params': json.loads(json.dumps(params))}
    done = {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in out.glob('*.json')}
    if any(not isinstance(d, dict) or d.get('schema') != PIECES_SCHEMA for d in done.values()):
        raise ValueError(f'the output folder holds a .json that is not {PIECES_SCHEMA}; use a new one')
    if any(d[k] != want[k] for d in done.values() for k in want):
        raise ValueError('the output folder holds pieces made with another model or other settings; use a new one')
    images = {i: Path(a.images) / f'{i}.jpg' for i in ids}
    for n, i in enumerate(ids, 1):                      # everything that can be refused, before the model loads
        with Image.open(images[i]) as im:
            w, h = im.size
        if w != 2 * h:
            raise ValueError(f'image {n} is {w}x{h}, not 2:1')
        if i in done and done[i]['image_sha256'] != sha256_file(images[i]):
            raise ValueError(f'image {n} is not the one its pieces were made from')
    todo = [i for i in ids if i not in done]
    sam = Sam(a.model, a.revision, a.device) if todo else None
    for n, i in enumerate(todo, 1):
        t0 = time.time()
        src = np.asarray(Image.open(images[i]).convert('RGB'))
        pieces = [p for v in views() for p in sam.pieces(v.render(src), v)]
        doc = {'schema': PIECES_SCHEMA, **sam.provenance, 'params': want['params'],
               'image_sha256': sha256_file(images[i]), 'pieces': pieces}
        tmp = out / f'{i}.json.partial'
        tmp.write_text(json.dumps(doc) + '\n', encoding='utf-8', newline='\n')
        tmp.replace(out / f'{i}.json')
        print(f'{n}/{len(todo)}: {len(pieces)} pieces, {time.time() - t0:.0f} s', flush=True)


def cmd_shapes(a):
    prompts = json.loads(Path(a.prompts).read_text(encoding='utf-8'))
    if prompts.get('schema') != SCHEMA:
        raise ValueError(f'the prompts file has schema {prompts.get("schema")!r}, expected {SCHEMA}')
    if not prompts['panos']:
        raise ValueError('the prompts file names no pano')
    files = [f for i in sorted(prompts['panos']) if (f := Path(a.pieces) / f'{i}.json').exists()]
    if len(files) < len(prompts['panos']):
        raise ValueError(f'{len(prompts["panos"]) - len(files)} of {len(prompts["panos"])} panos have no pieces file')
    docs = {f.stem: json.loads(f.read_text(encoding='utf-8')) for f in files}
    made = {json.dumps([d[k] for k in ('schema', 'model', 'revision', 'params')]) for d in docs.values()}
    if len(made) != 1:
        raise ValueError(f'the pieces come from {len(made)} different models, settings or versions')
    _, model, revision, params = json.loads(made.pop())
    listing = ''.join(f'{f.name} {sha256_file(f)}\n' for f in files) + f'prompts {sha256_file(a.prompts)}\n'
    source = {'id': SOURCE_ID, 'model': model, 'revision': revision,
              'params': {**json.loads(json.dumps(PARAMS)), **params},
              'input_sha256': hashlib.sha256(listing.encode('utf-8')).hexdigest()}
    doc = shapes_document(prompts, {i: d['pieces'] for i, d in docs.items()}, source)
    Path(a.out).write_text(json.dumps(doc, indent=1) + '\n', encoding='utf-8', newline='\n')
    panos = doc['panos'].values()
    print(f'{len(panos)} panos, {sum(len(p["seeds"]) for p in panos)} marks, '
          f'{sum(len(p["proposals"]) for p in panos)} line pairs')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pieces', help='run SAM: pieces of paint, one JSON per pano (resumable)')
    p.add_argument('--ids', required=True, help='one pano id per line')
    p.add_argument('--images', required=True, help='directory of <id>.jpg, 2:1')
    p.add_argument('--model', default=MODEL)
    p.add_argument('--revision', default=REVISION)
    p.add_argument('--device', help='default: cuda, else mps, else cpu')
    p.set_defaults(func=cmd_pieces)
    q = sub.add_parser('shapes', help='group the pieces into outlines (no model)')
    q.add_argument('--prompts', required=True, help='an outline_proposals/1 file: only its marks are used')
    q.add_argument('--pieces', required=True)
    q.set_defaults(func=cmd_shapes)
    for s in (p, q):
        s.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    main()
