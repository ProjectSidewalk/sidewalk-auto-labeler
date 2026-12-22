"""Ring geometry on the sphere for outline ground truth (issue 252). Stdlib only.

A ring is a list of [x, y] vertices on the 2:1 equirect as served: x = ((yaw + 180) / 360) mod 1,
y = (90 - pitch) / 180. Stored x is unwrapped: continuous along the ring, first vertex in [0, 1), later
ones possibly below 0 or above 1, so a ring over the 0/360 seam has no jump. Edges are great-circle
arcs: a straight edge on the ground is one, and it is the straight line a rectilinear view draws. (A
straight line in x, y is not: 6.7 deg down, the middle of a 90 deg wide edge would be 2.7 deg off.)

scripts/outline_page.js mirrors unwrap, densify, point_in_polygon, self_intersects and reorder_convex;
tests/data/outline_cases.json holds the hand-computed cases both must meet.

Usage:
    >>> quad = unwrap([[.97, .55], [.03, .55], [.03, .6], [.97, .6]])      # over the seam
    >>> quad[1]
    [1.03, 0.55]
    >>> point_in_polygon(quad, 0.01, 0.575), point_in_polygon(quad, 0.5, 0.575)
    (True, False)
"""
import math

EDGE_TOL_DEG = 1e-3     # a point this close to an edge is on it (stored x rounds to 0.00036 deg)


def _vec(p):
    """Unit vector (east, up, north) of an equirect point."""
    lon, lat = (p[0] - 0.5) * 2 * math.pi, (0.5 - p[1]) * math.pi
    c = math.cos(lat)
    return (c * math.sin(lon), math.sin(lat), c * math.cos(lon))


def _xy(v):
    n = math.sqrt(sum(c * c for c in v))
    return ((math.atan2(v[0], v[2]) / (2 * math.pi) + 0.5) % 1.0,
            0.5 - math.asin(max(-1.0, min(1.0, v[1] / n))) / math.pi)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _angle(a, b):
    n = _cross(a, b)
    return math.atan2(math.sqrt(_dot(n, n)), _dot(a, b))


def angle_deg(p, q):
    """Great-circle degrees between two equirect points."""
    return math.degrees(_angle(_vec(p), _vec(q)))


def wrap(x):
    """x in [0, 1)."""
    return x % 1.0 % 1.0        # the second % turns the 1.0 a tiny negative rounds to into 0


def _step(prev_x, x):
    """x plus the whole turns that bring it nearest prev_x."""
    return x + round(prev_x - x)


def unwrap(vertices):
    """The ring with x made continuous (each step the short way round), first vertex in [0, 1)."""
    out = []
    for x, y in vertices:
        x = wrap(x) if not out else _step(out[-1][0], wrap(x))
        out.append([round(x, 9), y])
    return out


def densify(vertices, max_step_deg=0.5):
    """The closed ring as unwrapped [x, y] points at most max_step_deg apart along its arcs. The last
    point is the first again; its x is a whole turn off when the ring winds round the nadir (the camera
    stands on the crosswalk)."""
    ring = unwrap(vertices)
    out = [ring[0]]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        va, vb = _vec(a), _vec(b)
        w = _angle(va, vb)
        n = max(1, math.ceil(math.degrees(w) / max_step_deg - 1e-9))
        for i in range(1, n):
            s, t = math.sin(w * (n - i) / n), math.sin(w * i / n)
            x, y = _xy(tuple(s * p + t * q for p, q in zip(va, vb)))
            out.append([_step(out[-1][0], x), y])
        out.append([_step(out[-1][0], b[0]), b[1]])
    return out


def _closed(dense):
    """A densified ring as a closed x, y path: one that winds a full turn is closed through y = 1."""
    turn = dense[-1][0] - dense[0][0]
    if abs(turn) < 0.5:
        return dense
    return dense + [[dense[-1][0], 1.0], [dense[0][0], 1.0], dense[0]]


def _point_arc_deg(p, a, b):
    """Great-circle degrees from unit vector p to the arc a-b."""
    n = _cross(a, b)
    nn = math.sqrt(_dot(n, n))
    if nn > 1e-12:
        # p's foot is on the arc when p lies between the planes through a and b perpendicular to it
        if _dot(_cross(n, a), p) >= 0 and _dot(_cross(b, n), p) >= 0:
            return math.degrees(abs(math.asin(max(-1.0, min(1.0, _dot(n, p) / nn)))))
    return math.degrees(min(_angle(p, a), _angle(p, b)))


def _edge_deg(vertices, x, y):
    p, vs = _vec((x, y)), [_vec(v) for v in vertices]
    return min(_point_arc_deg(p, a, b) for a, b in zip(vs, vs[1:] + vs[:1]))


def _even_odd(path, x, y):
    inside = False
    for (x1, y1), (x2, y2) in zip(path, path[1:]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def point_in_polygon(vertices, x, y):
    """Whether the ring holds the point, the seam and a nadir-winding ring included. On an edge is inside."""
    if _edge_deg(vertices, x, y) <= EDGE_TOL_DEG:
        return True
    path = _closed(densify(vertices))
    lo, hi = min(p[0] for p in path), max(p[0] for p in path)
    x = wrap(x)
    # The parity over all copies of the point, not `any`: a ring can span more than one turn of x and overlap itself.
    return sum(_even_odd(path, x + k, y) for k in range(math.floor(lo - x), math.ceil(hi - x) + 1)) % 2 == 1


def distance_deg(vertices, x, y):
    """0 inside, else great-circle degrees to the nearest edge (measured on the sphere, not in x, y)."""
    return 0.0 if point_in_polygon(vertices, x, y) else _edge_deg(vertices, x, y)


def self_intersects(vertices):
    """Whether two edges that share no vertex cross. (Great circles are the straight lines of the
    tangent plane at the ring's centroid; the test is done on the arcs, so no vertex can fall behind it.)"""
    vs = [_vec(v) for v in vertices]
    n = len(vs)
    arcs = [(vs[i], vs[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            (a, b), (c, d) = arcs[i], arcs[j]
            m, k = _cross(a, b), _cross(c, d)
            if _dot(m, c) * _dot(m, d) < 0 and _dot(k, a) * _dot(k, b) < 0:
                p = _cross(m, k)            # the crossing, or its antipode: one of them must lie on both arcs
                if (_dot(p, a) + _dot(p, b)) * (_dot(p, c) + _dot(p, d)) > 0:
                    return True
    return False


def _tangent_frame(vertices):
    """(centroid, right, up) unit vectors of the plane tangent at the ring's centroid."""
    c = tuple(sum(v[i] for v in map(_vec, vertices)) for i in range(3))
    n = math.sqrt(_dot(c, c)) or 1.0
    c = tuple(k / n for k in c)
    r = _cross((0.0, 1.0, 0.0), c)
    n = math.sqrt(_dot(r, r))
    r = tuple(k / n for k in r) if n > 1e-9 else (1.0, 0.0, 0.0)
    return c, r, _cross(c, r)


def reorder_convex(vertices):
    """The same vertices in angular order about their centroid, starting from the first: a simple ring
    for clicks made in a crossing order."""
    _, r, up = _tangent_frame(vertices)

    def angle(v):
        return math.atan2(_dot(_vec(v), up), _dot(_vec(v), r))
    a0 = angle(vertices[0])
    rest = sorted(vertices[1:], key=lambda v: (a0 - angle(v)) % (2 * math.pi))
    return unwrap([vertices[0]] + rest)


def _spans(path, y):
    """The x intervals of the row y inside a closed path, folded into [0, 1]; where two folds overlap they cancel."""
    xs = sorted(x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                for (x1, y1), (x2, y2) in zip(path, path[1:]) if (y1 > y) != (y2 > y))
    out = []
    for a, b in zip(xs[::2], xs[1::2]):
        k = math.floor(a)
        a, b = a - k, b - k
        while b > 1:
            out += [a, 1.0]
            a, b = 0.0, b - 1.0
        out += [a, b]
    out.sort()
    return list(zip(out[::2], out[1::2]))


def iou(a, b, step_deg=0.1):
    """Intersection over union by solid angle: rows step_deg apart over both rings' bounds, exact
    interval lengths along each row, weighted by the cosine of its latitude."""
    pa, pb = _closed(densify(a)), _closed(densify(b))
    ys = [p[1] for p in pa + pb]
    lo, hi = min(ys), max(ys)
    n = max(1, math.ceil((hi - lo) * 180 / step_deg))
    inter = union = 0.0
    for i in range(n):
        y = lo + (i + 0.5) * (hi - lo) / n
        w = math.cos((0.5 - y) * math.pi)
        sa, sb = _spans(pa, y), _spans(pb, y)
        both = sum(max(0.0, min(p[1], q[1]) - max(p[0], q[0])) for p in sa for q in sb)
        inter += w * both
        union += w * (sum(q - p for p, q in sa) + sum(q - p for p, q in sb) - both)
    return inter / union if union else 0.0


def match_points(polygons, points, tol_deg):
    """For each (x, y): (polygon id or None, distance_deg, inside). polygons is [(id, ring), ...]; the
    nearest within tol_deg wins, ties by id. With no polygon the distance is inf."""
    out = []
    for x, y in points:
        d, pid = min(((distance_deg(ring, x, y), pid) for pid, ring in polygons), default=(math.inf, None))
        out.append((pid if d <= tol_deg else None, d, d == 0))
    return out
