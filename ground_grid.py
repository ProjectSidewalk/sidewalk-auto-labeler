"""Ground-grid fusion for extent label types (Crosswalk, NoSidewalk). numpy plus geo.

Point fusion (``scripts/fuse_sites.py``) treats a label as one point that every view sees. That fits a curb
ramp, but not a 10-15 m crossing band or a block face where the sidewalk ends partway: each view sees a different
part of the object. This module puts every view's evidence on the ground instead, accumulates it over all views
in a local metric grid, and leaves the readout to each label type. CurbRamp keeps point fusion.

The design was agreed between the crosswalk and NoSidewalk sessions and approved by Jon (2026-12-12); the plan is
``autolabel_scaling/extent_fusion/PLAN.md`` with its Amendment 1, outside the repo.

Pieces:

- ``GroundGrid``: one tile, a dense grid in a ``geo.LocalFrame``. Each cell holds
  - ``observed``: how strongly some view looked at this cell and could have seen the label there;
  - ``evidence[channel]``: support for that channel (a dict of named layers sharing one ``observed``, e.g.
    ``crosswalk_paint``, or ``sidewalk_present`` and later ``worn_path``);
  - ``n_panos``: how many distinct panos observed the cell, and ``support[channel]``: how many gave evidence.
  ``evidence / observed`` is the readout's ratio. Because ``observed`` counts views that looked and saw nothing,
  a look-alike seen from one angle only fades, and for NoSidewalk "absent" (observed, no present-evidence) is
  told apart from "never seen".
- ``ViewFootprint``: one view's ground samples, built by ``footprint_from_mask`` (per-pixel probabilities, or a
  scalar), ``footprint_from_points`` (detector peaks, optionally smeared along an axis) or
  ``footprint_from_view`` (one value for a perspective view, e.g. a per-view classifier).
- ``RefSegments``: optional reference polylines (OSM or an inventory) with a vectorised lookup of segment id,
  along-segment ``s`` (global to the segment, never per tile), side, signed cross-track offset ``d`` and road
  direction. ``side_profiles`` stitches tiles into one 1-D profile per (segment, side).
- ``readout_crossings``: the Crosswalk readout, one crossing per connected band of evidence.

Combination rules (Amendment 1):

1. Every sample is splatted as an anisotropic Gaussian with peak 1, using its own along/cross sigmas from
   ``geo.detection_ground_point``, truncated at ``SPLAT_CUTOFF_SIGMA``. Within ONE view, cells take the max over
   that view's samples.
2. Within ONE pano, each cell takes the view with the highest ``observed`` and carries that view's channels
   with it, never a per-layer max (that would pair one view's evidence with another's observation and inflate
   the ratio).
3. Panos add. A pano's many views or peaks therefore never outvote other panos.
4. Weights are never normalised away. A caller can down-weight a view (e.g. an old capture) with
   ``view_weight``, and it scales that view's ``observed`` and evidence alike. Each pano's capture date is kept
   in ``GroundGrid.panos`` so a readout can prefer the newest instead.

Example:
    >>> import geo
    >>> pose = geo.pano_pose({'lat': 47.6, 'lng': -122.3, 'camera_heading': 0.0,
    ...                       'camera_pitch': None, 'camera_roll': None, 'source': 'gsv'})
    >>> g = GroundGrid(47.6, -122.3, extent_m=60.0)
    >>> v = footprint_from_view(pose, heading_deg=90.0, fov_deg=90.0, pitch_deg=-30.0,
    ...                         value=1.0, channel='sidewalk_present')
    >>> g.add_pano('p1', [v], pose)
    >>> float(g.observed.max()) > 0.9
    True
"""
import math
from dataclasses import dataclass, field

import numpy as np

import geo

DEFAULT_CELL_M = 1.0
DEFAULT_TILE_M = 400.0
DEFAULT_TILE_OVERLAP_M = 30.0
SPLAT_CUTOFF_SIGMA = 2.0
# Cells a view's best observation must reach to count that pano in n_panos, and evidence to count in support.
OBSERVED_EPS = 0.05
SUPPORT_EPS = 0.1


@dataclass
class ViewFootprint:
    """One view's ground samples, as parallel numpy arrays.

    ``observed`` is each sample's observation weight (view_weight where the view could have seen the label);
    ``values[channel]`` is each sample's evidence in [0, 1] before the view weight, so a sample's evidence
    weight is ``values[ch] * observed``. A sample with value 0 is pure observation.
    """
    lat: np.ndarray
    lng: np.ndarray
    sigma_along: np.ndarray
    sigma_cross: np.ndarray
    bearing_deg: np.ndarray
    observed: np.ndarray
    values: dict = field(default_factory=dict)

    def __len__(self):
        return len(self.lat)

    @staticmethod
    def concat(parts):
        """One footprint from several (same channels), e.g. observation samples plus peak samples."""
        parts = [p for p in parts if len(p)]
        if not parts:
            return _empty_footprint()
        chans = set().union(*(p.values for p in parts))
        cat = lambda xs: np.concatenate(xs)
        return ViewFootprint(cat([p.lat for p in parts]), cat([p.lng for p in parts]),
                             cat([p.sigma_along for p in parts]), cat([p.sigma_cross for p in parts]),
                             cat([p.bearing_deg for p in parts]), cat([p.observed for p in parts]),
                             {c: cat([p.values.get(c, np.zeros(len(p))) for p in parts]) for c in chans})


def _empty_footprint():
    z = np.zeros(0)
    return ViewFootprint(z, z, z, z, z, z, {})


def _footprint_from_estimates(ests, observed, values):
    """ViewFootprint from a list of geo.GroundEstimate (None entries already removed)."""
    return ViewFootprint(
        np.array([g.lat for g in ests], dtype=float), np.array([g.lng for g in ests], dtype=float),
        np.array([g.sigma_along_m for g in ests], dtype=float),
        np.array([g.sigma_cross_m for g in ests], dtype=float),
        np.array([g.bearing_deg for g in ests], dtype=float),
        np.asarray(observed, dtype=float), {c: np.asarray(v, dtype=float) for c, v in values.items()})


def _visible_ground(pose, *, camera_height, max_range_m, step_m, errors, max_y_norm, min_depression_deg,
                    keep=None):
    """Ground samples a pano can see: a polar grid with about ``step_m`` spacing on the ground, out to
    ``max_range_m``, each raycast by ``geo.detection_ground_point`` (flat, pose not applied, as fusion does) so
    it carries geo's own sigmas. Directions steeper than ``max_y_norm`` (the capture-rig mask) or shallower than
    ``min_depression_deg`` (a range gate) are not observed at all.

    ``keep(x_norm, y_norm)`` optionally filters directions (e.g. inside a perspective view). Returns
    (estimates, x_norms, y_norms).
    """
    h, _ = geo.camera_height_for(pose, errors, camera_height)
    r_min = h / math.tan(math.radians(89.0))
    if max_y_norm is not None:  # the rig mask bounds the nearest visible ground
        dep_max = (max_y_norm - 0.5) * math.pi
        if dep_max <= 0:
            return [], [], []
        r_min = max(r_min, h / math.tan(dep_max))
    ests, xs, ys = [], [], []
    r = max(r_min, step_m / 2)
    while r <= max_range_m:
        dep = math.atan2(h, r)
        if min_depression_deg is None or math.degrees(dep) >= min_depression_deg:
            y = 0.5 + dep / math.pi
            n_b = max(8, int(math.ceil(2 * math.pi * r / step_m)))
            for k in range(n_b):
                x = (k + 0.5) / n_b
                if keep is not None and not keep(x, y):
                    continue
                g = geo.detection_ground_point(pose, x, y, camera_height=camera_height,
                                               max_range_m=max_range_m, errors=errors, apply_pose=False)
                if g is not None:
                    ests.append(g); xs.append(x); ys.append(y)
        r += step_m
    return ests, xs, ys


def footprint_from_mask(pose, mask, channel, *, view_weight=1.0, camera_height=geo.DEFAULT_CAMERA_HEIGHT_M,
                        max_range_m=geo.DEFAULT_MAX_RANGE_M, step_m=DEFAULT_CELL_M, errors=geo.GSV_ERRORS,
                        max_y_norm=None, min_depression_deg=None):
    """A footprint from a per-pixel probability mask over the full equirect (H x W, values in [0, 1], NaN =
    not observed), or from a scalar applied to all visible ground.

    Samples are uniform on the ground (not per pixel, which would crowd the near field); each takes the mask
    value at its pixel. Every valid sample is observed with ``view_weight``.
    """
    ests, xs, ys = _visible_ground(pose, camera_height=camera_height, max_range_m=max_range_m, step_m=step_m,
                                   errors=errors, max_y_norm=max_y_norm, min_depression_deg=min_depression_deg)
    if not ests:
        return _empty_footprint()
    if np.isscalar(mask):
        vals = np.full(len(ests), float(mask))
    else:
        m = np.asarray(mask, dtype=float)
        hgt, wid = m.shape
        cols = np.minimum((np.asarray(xs) * wid).astype(int), wid - 1)
        rows = np.minimum((np.asarray(ys) * hgt).astype(int), hgt - 1)
        vals = m[rows, cols]
    ok = ~np.isnan(vals)
    ests = [g for g, k in zip(ests, ok) if k]
    vals = np.clip(vals[ok], 0.0, 1.0)
    return _footprint_from_estimates(ests, np.full(len(ests), float(view_weight)), {channel: vals})


def footprint_from_points(pose, peaks, channel, *, view_weight=1.0, smear_m=0.0, axis_bearing_deg=None,
                          camera_height=geo.DEFAULT_CAMERA_HEIGHT_M, max_range_m=geo.DEFAULT_MAX_RANGE_M,
                          step_m=DEFAULT_CELL_M, errors=geo.GSV_ERRORS, max_y_norm=None,
                          min_depression_deg=None, observe=True):
    """A footprint from detector peaks ``[(x_norm, y_norm, confidence), ...]``.

    With ``observe`` (default) the pano's whole visible ground is added as observation with value 0, so panos
    that look at a place and detect nothing count against it. ``smear_m`` > 0 spreads each peak into samples
    every ``step_m`` along ``axis_bearing_deg`` (a crossing's expected axis, e.g. perpendicular to the road),
    or along the ray's cross direction when no axis is given; it is how a point detector stands in for an
    extent mask. Peaks outside the rig mask / range gate / range are dropped, as in send_to_ps.
    """
    parts = []
    if observe:
        parts.append(footprint_from_mask(pose, 0.0, channel, view_weight=view_weight,
                                         camera_height=camera_height, max_range_m=max_range_m, step_m=step_m,
                                         errors=errors, max_y_norm=max_y_norm,
                                         min_depression_deg=min_depression_deg))
    ests, vals = [], []
    for x, y, conf in peaks:
        if max_y_norm is not None and y > max_y_norm:
            continue
        if min_depression_deg is not None and (y - 0.5) * 180.0 < min_depression_deg:
            continue
        g = geo.detection_ground_point(pose, x, y, camera_height=camera_height, max_range_m=max_range_m,
                                       errors=errors, apply_pose=False)
        if g is None:
            continue
        ests.append(g); vals.append(conf)
        if smear_m > 0:
            ax = axis_bearing_deg if axis_bearing_deg is not None else g.bearing_deg + 90.0
            ex, nx = math.sin(math.radians(ax)), math.cos(math.radians(ax))
            frame = geo.LocalFrame(g.lat, g.lng)
            k = 1
            while k * step_m <= smear_m / 2:
                for sgn in (1, -1):
                    lat, lng = frame.to_latlng(sgn * k * step_m * ex, sgn * k * step_m * nx)
                    ests.append(geo.GroundEstimate(lat, lng, g.range_m, g.bearing_deg, g.sigma_along_m,
                                                   g.sigma_cross_m))
                    vals.append(conf)
                k += 1
    if ests:
        parts.append(_footprint_from_estimates(ests, np.full(len(ests), float(view_weight)),
                                               {channel: np.clip(vals, 0.0, 1.0)}))
    return ViewFootprint.concat(parts)


def footprint_from_view(pose, heading_deg, fov_deg, pitch_deg, value, channel, *, view_weight=1.0,
                        camera_height=geo.DEFAULT_CAMERA_HEIGHT_M, max_range_m=geo.DEFAULT_MAX_RANGE_M,
                        step_m=DEFAULT_CELL_M, errors=geo.GSV_ERRORS, vfov_deg=None):
    """One value over the ground a square (or ``vfov_deg``) pinhole view covers, clipped at ``max_range_m``:
    for per-view classifiers and teachers (e.g. NoSidewalk's 1024 px, 90 deg FOV, pitch -30 views).

    ``heading_deg`` is the view's world heading; ``pitch_deg`` < 0 looks down.
    """
    vfov = fov_deg if vfov_deg is None else vfov_deg
    th, tv = math.tan(math.radians(fov_deg) / 2), math.tan(math.radians(vfov) / 2)
    hd, pt = math.radians(heading_deg), math.radians(pitch_deg)
    # Camera basis in ENU: forward f, right r, up u.
    f = np.array([math.sin(hd) * math.cos(pt), math.cos(hd) * math.cos(pt), math.sin(pt)])
    r = np.array([math.cos(hd), -math.sin(hd), 0.0])
    u = np.cross(r, f)

    def keep(x, y):
        bearing = math.radians(pose.heading_deg) + (x - 0.5) * 2 * math.pi
        elev = (0.5 - y) * math.pi
        d = np.array([math.sin(bearing) * math.cos(elev), math.cos(bearing) * math.cos(elev), math.sin(elev)])
        z = d @ f
        return z > 1e-6 and abs((d @ r) / z) <= th and abs((d @ u) / z) <= tv

    ests, _, _ = _visible_ground(pose, camera_height=camera_height, max_range_m=max_range_m, step_m=step_m,
                                 errors=errors, max_y_norm=None, min_depression_deg=None, keep=keep)
    if not ests:
        return _empty_footprint()
    n = len(ests)
    return _footprint_from_estimates(ests, np.full(n, float(view_weight)),
                                     {channel: np.full(n, float(np.clip(value, 0.0, 1.0)))})


@dataclass
class PanoRecord:
    pano_id: str
    pose: object
    capture_date: object = None
    camera_height: object = geo.DEFAULT_CAMERA_HEIGHT_M
    # Flat grid indices where this pano's evidence reached SUPPORT_EPS, per channel: which panos support a band.
    evidence_cells: dict = field(default_factory=dict)
    # This pano's own contribution where it observed a cell (observed >= OBSERVED_EPS): sorted flat grid indices,
    # its observed weight there and, per channel, its evidence there. A readout uses them to ask which panos
    # looked at a stretch and what each one answered (side_intervals' hand-off). float64, not float32: a ratio of
    # float32 values drifts ~1e-8 off a tie at tau, past side_intervals.RATIO_TIE_EPS (PR #234).
    observed_cells: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    observed_w: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    cell_evidence: dict = field(default_factory=dict)


class GroundGrid:
    """One tile: a dense ``(ny, nx)`` grid of ``cell_m`` cells centred on (lat0, lng0), ``extent_m`` on a side.

    ``core`` is the (e_min, e_max, n_min, n_max) box this tile owns when tiles overlap (``tiles_for_bounds``);
    readouts keep only results whose position falls in it, so overlaps never double-count. It defaults to the
    whole tile.
    """

    def __init__(self, lat0, lng0, extent_m=DEFAULT_TILE_M, cell_m=DEFAULT_CELL_M, core=None):
        self.frame = geo.LocalFrame(lat0, lng0)
        self.cell_m = float(cell_m)
        self.n = int(math.ceil(extent_m / cell_m))
        self.half = self.n * self.cell_m / 2.0
        self.e0 = self.n0 = -self.half          # ENU of the grid's lower-left corner
        self.core = core if core is not None else (-self.half, self.half, -self.half, self.half)
        shape = (self.n, self.n)
        self.observed = np.zeros(shape)
        self.n_panos = np.zeros(shape, dtype=np.int32)
        self.evidence = {}
        self.support = {}
        self.panos = {}

    # -- geometry ---------------------------------------------------------------------------------------
    def cell_centres(self):
        """(E, N) arrays of cell centres, each shaped like the grid."""
        c = self.e0 + (np.arange(self.n) + 0.5) * self.cell_m
        return np.meshgrid(c, c)        # E varies along columns, N along rows

    def in_core(self, e, n):
        e_min, e_max, n_min, n_max = self.core
        return e_min <= e < e_max and n_min <= n < n_max

    def _channel(self, ch):
        if ch not in self.evidence:
            self.evidence[ch] = np.zeros_like(self.observed)
            self.support[ch] = np.zeros_like(self.n_panos)
        return self.evidence[ch]

    # -- accumulation -----------------------------------------------------------------------------------
    def _rasterise_view(self, fp, box):
        """(observed, {ch: evidence}) for one view over the window ``box`` = (r0, r1, c0, c1)."""
        r0, r1, c0, c1 = box
        obs = np.zeros((r1 - r0, c1 - c0))
        ev = {ch: np.zeros_like(obs) for ch in fp.values}
        if not len(fp):
            return obs, ev
        e, n = self._enu(fp.lat, fp.lng)
        cs = self.cell_m
        for i in range(len(fp)):
            sa = max(fp.sigma_along[i], cs / 2)
            sc = max(fp.sigma_cross[i], cs / 2)
            rad = SPLAT_CUTOFF_SIGMA * max(sa, sc)
            ca = int(math.floor((e[i] - rad - self.e0) / cs)) - c0
            cb = int(math.floor((e[i] + rad - self.e0) / cs)) + 1 - c0
            ra = int(math.floor((n[i] - rad - self.n0) / cs)) - r0
            rb = int(math.floor((n[i] + rad - self.n0) / cs)) + 1 - r0
            ca, cb = max(ca, 0), min(cb, obs.shape[1])
            ra, rb = max(ra, 0), min(rb, obs.shape[0])
            if ca >= cb or ra >= rb:
                continue
            ce = self.e0 + (np.arange(ca + c0, cb + c0) + 0.5) * cs - e[i]
            cn = self.n0 + (np.arange(ra + r0, rb + r0) + 0.5) * cs - n[i]
            de, dn = np.meshgrid(ce, cn)
            b = math.radians(fp.bearing_deg[i])
            a = de * math.sin(b) + dn * math.cos(b)          # along the ray
            c = de * math.cos(b) - dn * math.sin(b)          # across it
            q = (a / sa) ** 2 + (c / sc) ** 2
            gk = np.where(q <= SPLAT_CUTOFF_SIGMA ** 2, np.exp(-0.5 * q), 0.0)
            w = fp.observed[i] * gk
            win = obs[ra:rb, ca:cb]
            np.maximum(win, w, out=win)
            for ch, vals in fp.values.items():
                if vals[i] > 0:
                    wv = ev[ch][ra:rb, ca:cb]
                    np.maximum(wv, vals[i] * w, out=wv)
        return obs, ev

    def _enu(self, lat, lng):
        lat = np.asarray(lat, dtype=float)
        lng = np.asarray(lng, dtype=float)
        f = self.frame
        e = ((lng - f.lng0 + 180.0) % 360.0 - 180.0) * f._m_per_deg_lng
        n = (lat - f.lat0) * geo.METERS_PER_DEG_LAT
        return e, n

    def _window(self, footprints):
        """Grid window (r0, r1, c0, c1) covering every sample of the footprints plus the splat cutoff."""
        es, ns, rads = [], [], []
        for fp in footprints:
            if len(fp):
                e, n = self._enu(fp.lat, fp.lng)
                rad = SPLAT_CUTOFF_SIGMA * np.maximum(np.maximum(fp.sigma_along, fp.sigma_cross), self.cell_m)
                es += [e - rad, e + rad]; ns += [n - rad, n + rad]
        if not es:
            return None
        e_lo, e_hi = min(x.min() for x in es), max(x.max() for x in es)
        n_lo, n_hi = min(x.min() for x in ns), max(x.max() for x in ns)
        c0 = max(int(math.floor((e_lo - self.e0) / self.cell_m)), 0)
        c1 = min(int(math.floor((e_hi - self.e0) / self.cell_m)) + 1, self.n)
        r0 = max(int(math.floor((n_lo - self.n0) / self.cell_m)), 0)
        r1 = min(int(math.floor((n_hi - self.n0) / self.cell_m)) + 1, self.n)
        if c0 >= c1 or r0 >= r1:
            return None
        return r0, r1, c0, c1

    def add_pano(self, pano_id, views, pose, capture_date=None, camera_height=geo.DEFAULT_CAMERA_HEIGHT_M):
        """Add one pano's views. Within the pano, each cell takes the view with the highest ``observed`` and
        that view's channels; the pano's result then adds to the grid. Adding the same pano twice raises.
        """
        if pano_id in self.panos:
            raise ValueError(f'pano {pano_id} already added to this tile')
        rec = self.panos[pano_id] = PanoRecord(pano_id, pose, capture_date, camera_height)
        box = self._window(views)
        if box is None:
            return
        r0, r1, c0, c1 = box
        best_obs = np.full((r1 - r0, c1 - c0), -1.0)
        chans = set().union(*(v.values for v in views))
        best_ev = {ch: np.zeros_like(best_obs) for ch in chans}
        for v in views:
            obs, ev = self._rasterise_view(v, box)
            better = obs > best_obs
            best_obs = np.where(better, obs, best_obs)
            for ch in chans:
                best_ev[ch] = np.where(better, ev.get(ch, 0.0), best_ev[ch])
        best_obs = np.maximum(best_obs, 0.0)
        orr, occ = np.nonzero(best_obs >= OBSERVED_EPS)
        rec.observed_cells = np.ravel_multi_index((orr + r0, occ + c0), self.observed.shape)
        rec.observed_w = best_obs[orr, occ].astype(np.float64)
        rec.cell_evidence = {ch: best_ev[ch][orr, occ].astype(np.float64) for ch in chans}
        self.observed[r0:r1, c0:c1] += best_obs
        self.n_panos[r0:r1, c0:c1] += (best_obs >= OBSERVED_EPS)
        for ch in chans:
            self._channel(ch)[r0:r1, c0:c1] += best_ev[ch]
            self.support[ch][r0:r1, c0:c1] += (best_ev[ch] >= SUPPORT_EPS)
            rr, cc = np.nonzero(best_ev[ch] >= SUPPORT_EPS)
            rec.evidence_cells[ch] = np.ravel_multi_index((rr + r0, cc + c0), self.observed.shape)

    def ratio(self, channel, min_observed=OBSERVED_EPS):
        """evidence / observed per cell, NaN where ``observed`` < ``min_observed``."""
        ev = self.evidence.get(channel, np.zeros_like(self.observed))
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.where(self.observed >= min_observed, ev / self.observed, np.nan)

    def save_npz(self, path):
        """Dump the layers for debugging and figures."""
        arrs = {'observed': self.observed, 'n_panos': self.n_panos,
                'meta': np.array([self.frame.lat0, self.frame.lng0, self.cell_m, self.n])}
        for ch in self.evidence:
            arrs[f'evidence__{ch}'] = self.evidence[ch]
            arrs[f'support__{ch}'] = self.support[ch]
        np.savez_compressed(path, **arrs)


def tiles_for_bounds(lat_min, lat_max, lng_min, lng_max, tile_m=DEFAULT_TILE_M,
                     overlap_m=DEFAULT_TILE_OVERLAP_M, cell_m=DEFAULT_CELL_M):
    """Overlapping ``GroundGrid`` tiles covering a lat/lng box. Each tile owns a ``tile_m`` core and extends
    ``overlap_m`` past it on every side, so an object straddling a core edge is whole in some tile."""
    frame = geo.LocalFrame((lat_min + lat_max) / 2, (lng_min + lng_max) / 2)
    e_lo, n_lo = frame.to_enu(lat_min, lng_min)
    e_hi, n_hi = frame.to_enu(lat_max, lng_max)
    tiles = []
    ne = max(1, int(math.ceil((e_hi - e_lo) / tile_m)))
    nn = max(1, int(math.ceil((n_hi - n_lo) / tile_m)))
    half = tile_m / 2
    for i in range(nn):
        for j in range(ne):
            ce, cn = e_lo + (j + 0.5) * tile_m, n_lo + (i + 0.5) * tile_m
            lat, lng = frame.to_latlng(ce, cn)
            tiles.append(GroundGrid(lat, lng, extent_m=tile_m + 2 * overlap_m, cell_m=cell_m,
                                    core=(-half, half, -half, half)))
    return tiles


# -- reference geometry ---------------------------------------------------------------------------------

class RefSegments:
    """Reference polylines (OSM ways, inventory centrelines) for readouts that need street geometry.

    ``segments`` is ``{segment_id: [(lat, lng), ...]}``. ``s`` is measured along the whole polyline from its
    first vertex, so it is the same in every tile. ``side`` is +1 left of the polyline's direction of travel and
    -1 right; ``d`` is the signed perpendicular offset (positive left), so ``|d|`` picks a strip such as the
    3-10 m sidewalk band.

    The nearest segment is chosen in the caller's (tile) frame, but ``s`` and ``d`` are computed in a frame tied
    to that segment (a ``geo.LocalFrame`` at its first vertex), so a long segment reads the same ``s`` in every
    tile; per-tile frames would drift by about 0.1% between tiles 10 km apart. Near a corner the cross street
    wins the nearest-segment test, so a side profile stops about the cross street's half-width plus ``d`` short of
    the corner. ``side`` follows the vertex order: check that it matches an inventory's own side convention
    (e.g. a line drawn in increasing measure).
    """

    def __init__(self, segments):
        self.ids = list(segments)
        self.coords = {k: [(float(a), float(b)) for a, b in v] for k, v in segments.items()}
        for k, v in self.coords.items():
            if len(v) < 2:
                raise ValueError(f'segment {k!r} needs at least two vertices')
        self._cache = {}
        # Pieces (sub-segments) in each segment's own frame: the reference for s and d.
        self._piece_ix = []          # (segment index, vertex index) of every non-degenerate piece
        own = {k: [] for k in ('ax', 'ay', 'ux', 'uy', 'ln', 's0', 'lat0', 'lng0', 'mlng')}
        for idx, k in enumerate(self.ids):
            f = geo.LocalFrame(*self.coords[k][0])
            pts = [f.to_enu(lat, lng) for lat, lng in self.coords[k]]
            s = 0.0
            for v, ((x0, y0), (x1, y1)) in enumerate(zip(pts, pts[1:])):
                L = math.hypot(x1 - x0, y1 - y0)
                if L < 1e-6:
                    continue
                self._piece_ix.append((idx, v))
                for name, val in (('ax', x0), ('ay', y0), ('ux', (x1 - x0) / L), ('uy', (y1 - y0) / L),
                                  ('ln', L), ('s0', s), ('lat0', f.lat0), ('lng0', f.lng0),
                                  ('mlng', f._m_per_deg_lng)):
                    own[name].append(val)
                s += L
        self._own = {k: np.array(v, dtype=float) for k, v in own.items()}

    def _pieces(self, frame):
        """The same pieces in ``frame``: start (E, N), unit direction, length, segment index (for selection)."""
        key = (frame.lat0, frame.lng0)
        if key not in self._cache:
            ax, ay, ux, uy, ln, si = [], [], [], [], [], []
            for idx, v in self._piece_ix:
                pts = self.coords[self.ids[idx]]
                x0, y0 = frame.to_enu(*pts[v])
                x1, y1 = frame.to_enu(*pts[v + 1])
                L = max(math.hypot(x1 - x0, y1 - y0), 1e-9)
                ax.append(x0); ay.append(y0); ux.append((x1 - x0) / L); uy.append((y1 - y0) / L)
                ln.append(L); si.append(idx)
            self._cache[key] = tuple(np.array(v, dtype=float) for v in (ax, ay, ux, uy, ln)) + (
                np.array(si, dtype=int),)
        return self._cache[key]

    def lookup_enu(self, frame, e, n, chunk=20000):
        """Vectorised nearest-segment lookup for ENU points in ``frame``.

        Returns a dict of arrays shaped like ``e``: ``seg`` (index into ``self.ids``), ``s``, ``side``, ``d``,
        ``dist`` (unsigned distance to the polyline) and ``dir_deg`` (the sub-segment's bearing, [0, 360)).
        """
        e = np.asarray(e, dtype=float)
        n = np.asarray(n, dtype=float)
        shape = e.shape
        e, n = e.ravel(), n.ravel()
        ax, ay, ux, uy, ln, si = self._pieces(frame)
        o = self._own
        out = {k: np.empty(e.size) for k in ('s', 'd', 'dist', 'dir_deg')}
        seg = np.empty(e.size, dtype=int)
        for a in range(0, e.size, chunk):
            pe, pn = e[a:a + chunk, None], n[a:a + chunk, None]
            t = np.clip((pe - ax) * ux + (pn - ay) * uy, 0.0, ln)
            qx, qy = ax + t * ux, ay + t * uy
            dist = np.hypot(pe - qx, pn - qy)
            j = np.argmin(dist, axis=1)
            rows = np.arange(len(j))
            out['dist'][a:a + chunk] = dist[rows, j]
            # s and d in the chosen segment's own frame (tile frame -> lat/lng -> segment frame).
            lat = frame.lat0 + pn[:, 0] / geo.METERS_PER_DEG_LAT
            lng = frame.lng0 + pe[:, 0] / frame._m_per_deg_lng
            se = ((lng - o['lng0'][j] + 180.0) % 360.0 - 180.0) * o['mlng'][j]
            sn = (lat - o['lat0'][j]) * geo.METERS_PER_DEG_LAT
            ts = np.clip((se - o['ax'][j]) * o['ux'][j] + (sn - o['ay'][j]) * o['uy'][j], 0.0, o['ln'][j])
            ds_ = np.hypot(se - (o['ax'][j] + ts * o['ux'][j]), sn - (o['ay'][j] + ts * o['uy'][j]))
            cross = o['ux'][j] * (sn - o['ay'][j]) - o['uy'][j] * (se - o['ax'][j])
            out['d'][a:a + chunk] = np.where(cross >= 0, 1.0, -1.0) * ds_
            out['s'][a:a + chunk] = o['s0'][j] + ts
            out['dir_deg'][a:a + chunk] = np.degrees(np.arctan2(o['ux'][j], o['uy'][j])) % 360.0
            seg[a:a + chunk] = si[j]
        res = {k: v.reshape(shape) for k, v in out.items()}
        res['seg'] = seg.reshape(shape)
        res['side'] = np.where(res['d'] >= 0, 1, -1)
        return res

    def lookup_grid(self, grid):
        """``lookup_enu`` over every cell centre of ``grid``; arrays shaped like the grid."""
        E, N = grid.cell_centres()
        return self.lookup_enu(grid.frame, E, N)


def strip_cells(grid, ref, d_range=(3.0, 10.0), max_dist_m=None):
    """(``ref.lookup_grid(grid)``, sorted flat indices of the cells a side profile bins): cells in the tile's
    ``core`` whose ``|d|`` lies in ``d_range`` (and within ``max_dist_m`` of the reference, if given). Shared by
    ``side_profiles`` and the NoSidewalk hand-off, so the two always select the same cells."""
    lo, hi = d_range
    lk = ref.lookup_grid(grid)
    E, N = grid.cell_centres()
    e_min, e_max, n_min, n_max = grid.core
    ad = np.abs(lk['d'])
    sel = (ad >= lo) & (ad <= hi) & (E >= e_min) & (E < e_max) & (N >= n_min) & (N < n_max)
    if max_dist_m is not None:
        sel &= lk['dist'] <= max_dist_m
    return lk, np.flatnonzero(sel)


def side_profiles(grids, ref, channel, d_range=(3.0, 10.0), ds=1.0, max_dist_m=None):
    """One 1-D profile per (segment_id, side) along global ``s``, stitched over tiles.

    Cells whose ``|d|`` lies in ``d_range`` are binned by ``s`` in ``ds`` bins; only cells inside each tile's
    ``core`` count, so tile overlaps never double-count. Returns ``{(segment_id, side): {'s': bin centres,
    'evidence', 'observed', 'n_panos' (max over the bin's cells), 'ratio' (NaN where unobserved)}}``.
    """
    acc = {}
    for g in grids:
        lk, flat = strip_cells(g, ref, d_range, max_dist_m)
        sel = np.zeros(g.observed.shape, dtype=bool)
        sel.ravel()[flat] = True
        ev = g.evidence.get(channel, np.zeros_like(g.observed))
        for seg, side, s, o, v, npn in zip(lk['seg'][sel], lk['side'][sel], lk['s'][sel], g.observed[sel],
                                           ev[sel], g.n_panos[sel]):
            key = (ref.ids[seg], int(side))
            b = int(s // ds)
            d = acc.setdefault(key, {})
            cur = d.get(b, [0.0, 0.0, 0])
            d[b] = [cur[0] + v, cur[1] + o, max(cur[2], int(npn))]
    out = {}
    for key, bins in acc.items():
        b_lo, b_hi = min(bins), max(bins)
        nb = b_hi - b_lo + 1
        evd, obs, npn = np.zeros(nb), np.zeros(nb), np.zeros(nb, dtype=int)
        for b, (v, o, k) in bins.items():
            evd[b - b_lo], obs[b - b_lo], npn[b - b_lo] = v, o, k
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.where(obs >= OBSERVED_EPS, evd / obs, np.nan)
        out[key] = {'s': (np.arange(b_lo, b_hi + 1) + 0.5) * ds, 'evidence': evd, 'observed': obs,
                    'n_panos': npn, 'ratio': ratio}
    return out


# -- Crosswalk readout ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class CrossingParams:
    channel: str = 'crosswalk_paint'
    tau: float = 0.3                 # evidence / observed a cell needs
    min_support: int = 2             # panos with evidence at a cell
    single_pano_min_evidence: float = 0.8   # a 1-pano cell is kept only with evidence >= this
    min_cells: int = 3
    leg_split_deg: float = 30.0      # split a component whose cells' nearest road directions differ by more
    ref_max_dist_m: float = 30.0


def _components(mask):
    """4-connected components of a boolean array, as a label array (0 = background) and a count."""
    from skimage.measure import label
    lab = label(mask, connectivity=1)
    return lab, int(lab.max())


def readout_crossings(grid, ref=None, params=CrossingParams()):
    """One crossing per connected band of crosswalk evidence. See the module docstring for the grid.

    Returns a list of dicts: ``lat``, ``lng`` (evidence-weighted centroid), ``axis_deg`` and ``length_m``
    (principal axis of the band), ``n_cells``, ``support`` (max panos with evidence over the band),
    ``score`` (mean ratio over the band), ``panos`` (ids of panos with evidence in the band) and the PS hand-off
    ``handoff = {pano_id, x_norm, y_norm, range_m}``: the supporting pano nearest the centroid whose ground
    projection exists. Only crossings whose centroid falls in the tile's core are returned.
    """
    p = params
    if p.channel not in grid.evidence:
        return []
    ratio = grid.ratio(p.channel)
    ev = grid.evidence[p.channel]
    sup = grid.support[p.channel]
    keep = np.nan_to_num(ratio, nan=0.0) >= p.tau
    keep &= (sup >= p.min_support) | ((sup == 1) & (ev >= p.single_pano_min_evidence))
    lab, k = _components(keep)
    E, N = grid.cell_centres()
    lk = ref.lookup_grid(grid) if ref is not None else None
    groups = []
    for c in range(1, k + 1):
        cells = lab == c
        if lk is not None:
            near = cells & (lk['dist'] <= p.ref_max_dist_m)
            segs = np.unique(lk['seg'][near])
            if len(segs) > 1:
                dirs = {s: np.median(lk['dir_deg'][near & (lk['seg'] == s)]) for s in segs}
                ref_dir = dirs[segs[0]]
                spread = max(_axis_diff(dirs[s], ref_dir) for s in segs)
                if spread > p.leg_split_deg:
                    for s in segs:
                        groups.append(near & (lk['seg'] == s))
                    continue
        groups.append(cells)
    out = []
    for cells in groups:
        if cells.sum() < p.min_cells:
            continue
        w = ev[cells]
        ce, cn = float(np.average(E[cells], weights=w)), float(np.average(N[cells], weights=w))
        if not grid.in_core(ce, cn):
            continue
        axis_deg, length = _principal_axis(E[cells], N[cells], w, grid.cell_m)
        lat, lng = grid.frame.to_latlng(ce, cn)
        rec = {'lat': lat, 'lng': lng, 'axis_deg': axis_deg, 'length_m': length, 'n_cells': int(cells.sum()),
               'support': int(sup[cells].max()), 'score': float(np.nanmean(ratio[cells]))}
        flat = np.flatnonzero(cells)
        panos = [pid for pid, pr in grid.panos.items()
                 if len(np.intersect1d(pr.evidence_cells.get(p.channel, ()), flat, assume_unique=True))]
        rec['panos'] = panos
        rec['handoff'] = _handoff(grid, lat, lng, panos)
        out.append(rec)
    return out


def _axis_diff(a, b):
    """Difference between two undirected axes, in [0, 90]."""
    d = abs((a - b) % 180.0)
    return min(d, 180.0 - d)


def _principal_axis(e, n, w, cell_m):
    """(axis bearing in [0, 180), length along it) of weighted cells."""
    w = w / w.sum()
    me, mn = (w * e).sum(), (w * n).sum()
    de, dn = e - me, n - mn
    cov = np.array([[(w * de * de).sum(), (w * de * dn).sum()], [(w * de * dn).sum(), (w * dn * dn).sum()]])
    vals, vecs = np.linalg.eigh(cov)
    ve, vn = vecs[:, int(np.argmax(vals))]
    axis = math.degrees(math.atan2(ve, vn)) % 180.0
    proj = de * ve + dn * vn
    return axis, float(proj.max() - proj.min() + cell_m)


def _handoff(grid, lat, lng, pano_ids):
    """Of the supporting panos, the one nearest (lat, lng) whose flat ground projection of it exists, as PS's
    (pano_id, x, y). PS takes a pano and a pixel, not a lat/lng."""
    best = None
    for rec in (grid.panos[i] for i in pano_ids):
        pr = geo.ground_point_to_pano(rec.pose, lat, lng, camera_height=rec.camera_height)
        if pr is not None and (best is None or pr.range_m < best[1].range_m):
            best = (rec.pano_id, pr)
    if best is None:
        return None
    pid, pr = best
    return {'pano_id': pid, 'x_norm': pr.x_norm, 'y_norm': pr.y_norm, 'range_m': pr.range_m}
