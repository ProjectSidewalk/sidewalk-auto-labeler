"""Measure a Mapillary panorama's tilt from the image itself (#225, part of #223).

Two estimators, both working on four perspective views (headings 0/90/180/270, 90 degree
field of view, the PR 224 tilt-sheet layout) and both returning one gravity direction for
the whole panorama:

  lines     Line lean. OpenCV's LSD finds segments in each view. Each segment and the
            camera centre span a plane; a world-vertical segment's plane contains world-up,
            so up is the direction that lies in the most planes. RANSAC over pairs of planes
            (each pair's intersection is a candidate up within MAX_TILT of the camera's up),
            then a length-weighted least-squares refit on the inliers. Confidence: the
            number of supporting segments and a 1-sigma angular uncertainty from the
            residuals.
  geocalib  GeoCalib (Veicht et al., ECCV 2024, github.com/cvg/GeoCalib), run on each view
            with the focal length fixed to the known 90 degree view. Each view's gravity
            and its roll/pitch covariance are rotated into the pano frame and combined by
            inverse-variance weighting, with views more than 3 sigma off dropped.

Both run twice by default (--passes 2): the second pass re-renders the views in the frame
the first pass leveled, so a large tilt is measured as a small residual.

Conventions (geo.opensfm_pose, docs/mapillary-tilt-study.md section 5.1): the pano frame
is OpenSfM's camera frame, axes (right, down, forward); the equirect's centre column is
forward, headings grow to the right, row 0 is straight up. An estimate is world-up as a
unit vector in that frame. Level is (0, -1, 0).
  tilt_deg   angle between estimated up and the pano's up axis.
  dir_deg    pano-frame heading (degrees clockwise from the centre column) toward which
             world-up leans. In that direction the true horizon sits tilt_deg below the
             image's mid-line. Undefined (reported, but not scored) for tiny tilts.
Mapillary's computed_rotation R is world(ENU)->camera, so SfM's up is R @ (0, 0, 1).

Ground truth without a rater (synthetic): each Laurens pano with a real (non-placeholder)
SfM pose is leveled by its own pose, then rotated by a known tilt. Rendering goes straight
from the original equirect through the composed rotation, one resample. The truth carries
SfM's own error, so the errors are agreement, not accuracy; `rel_err_deg` (the variant's
estimate against the estimator's own 0 degree estimate, rotated by the known tilt) cancels
both the SfM residual and any per-scene bias.

Commands (run from the repo root; numpy, pillow, OpenCV and torch are in requirements.txt,
GeoCalib is not: docs/image-tilt-study.md section 6 has the pinned install):

    python scripts/image_tilt_study.py synthetic --panos <dir of pano/<id>.js> \
        --results runs/laurens/results.jsonl --out <scratch>/synthetic.csv
    python scripts/image_tilt_study.py laurens --panos <dir> --results runs/laurens/results.jsonl \
        --out <scratch>/laurens.csv        # uncorrected panos vs their SfM tilt
    python scripts/image_tilt_study.py report <scratch>/synthetic.csv <scratch>/laurens.csv
    python scripts/image_tilt_study.py estimate --panos <dir> --out <file>.csv
        # per-pano estimates (pano_id, estimator, tilt_deg, direction, confidence); prints
        # only the row count, so the estimates can be made without reading them.

`--estimators lines,geocalib` picks estimators (default both; geocalib is skipped with a
note if it cannot be imported). Pano inputs are the review-sheet `pano/<id>.js` files
(window.PANO["<id>"] = "data:image/jpeg;base64,...") or plain .jpg/.png equirects.
"""

import argparse
import base64
import csv
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

LEVEL_UP = np.array([0.0, -1.0, 0.0])
VIEW_YAWS = (0.0, 90.0, 180.0, 270.0)
VIEW_FOV_DEG = 90.0
VIEW_PX = 512                 # a 90 degree view of a 2048-wide equirect is 512 px
MAX_TILT_DEG = 90.0           # default cap on a hypothesis's distance from the frame's up
GEOCALIB_CANDIDATES = ([(0, 0)] + [(45, d) for d in (0, 90, 180, 270)]
                       + [(90, d) for d in (45, 135, 225, 315)])   # pass-1 frames (tilt, dir)
SKY_GATE_DEG = 60.0           # the line fit's sky prior applies only past this
MAX_TILT_PASS2_DEG = 25.0     # pass-2 residual cap, in the frame pass 1 leveled
INLIER_TOL_DEG = 1.0          # a segment's plane supports up if up is within this of the plane
PRIOR_SIGMA_DEG = 30.0        # Gaussian prior on tilt in the RANSAC score (pass frame)
MIN_POLE_DEG = 50.0           # a supporting segment's midpoint is at least this far from up
MIN_SEG_PX = 20.0             # shorter LSD segments are ignored
MIN_SUPPORT = 8               # fewer inliers than this -> no estimate
RANSAC_ITERS = 600
MAGNITUDES = (0, 2, 5, 10, 20, 45, 90)     # synthetic tilt magnitudes, degrees (90: over-tilt)
DIRECTIONS = (('roll+', 90.0), ('pitch+', 0.0), ('diag-', 225.0))  # + one random per magnitude
N_RANDOM_AXIS = 3             # extra random-axis rotations (yaw included) per pano
SEED = 225


# ----------------------------------------------------------------------------- geometry
# Pure numpy: the unit tests exercise these without OpenCV or torch.

def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angle_deg(a, b):
    """Angle between two unit vectors (or row-wise between two stacks), degrees."""
    return np.degrees(np.arccos(np.clip(np.sum(unit(a) * unit(b), axis=-1), -1.0, 1.0)))


def rodrigues(axis, angle_rad):
    """3x3 rotation about a unit axis by angle_rad (right-handed)."""
    k = unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle_rad) * K + (1 - math.cos(angle_rad)) * (K @ K)


def rotation_taking(a, b):
    """The minimal rotation G with G @ a = b (unit vectors)."""
    a, b = unit(a), unit(b)
    ax = np.cross(a, b)
    s = np.linalg.norm(ax)
    if s < 1e-12:
        if np.dot(a, b) > 0:
            return np.eye(3)
        perp = np.cross(a, [1.0, 0, 0]) if abs(a[0]) < 0.9 else np.cross(a, [0, 0, 1.0])
        return rodrigues(perp, math.pi)
    return rodrigues(ax / s, math.atan2(s, float(np.dot(a, b))))


def up_from_tilt(tilt_deg, dir_deg):
    """Unit up vector in the pano frame leaning tilt_deg toward pano heading dir_deg."""
    t, d = math.radians(tilt_deg), math.radians(dir_deg)
    return np.array([math.sin(t) * math.sin(d), -math.cos(t), math.sin(t) * math.cos(d)])


def tilt_and_direction(up):
    """(tilt_deg, dir_deg) of an up vector in the pano frame; see the module docstring.

    Example:
        >>> [round(v, 6) for v in tilt_and_direction(up_from_tilt(10.0, 90.0))]
        [10.0, 90.0]
    """
    u = unit(up)
    tilt = float(np.degrees(np.arccos(np.clip(-u[1], -1.0, 1.0))))
    direction = float(np.degrees(np.arctan2(u[0], u[2])) % 360.0)
    return tilt, direction


def dir_diff_deg(a, b):
    """Smallest absolute difference between two headings, degrees in [0, 180]."""
    return abs((a - b + 180.0) % 360.0 - 180.0)


def view_matrix(yaw_deg):
    """Columns are a view's (right, down, forward) axes in the pano frame: b_pano = V @ b_view."""
    y = math.radians(yaw_deg)
    return np.array([[math.cos(y), 0.0, math.sin(y)],
                     [0.0, 1.0, 0.0],
                     [-math.sin(y), 0.0, math.cos(y)]])


def segment_normals(segs, yaw_deg, size=VIEW_PX, fov_deg=VIEW_FOV_DEG):
    """Unit normals (pano frame) of the planes through the camera centre and each segment.

    segs: (k, 4) pixel endpoints x1, y1, x2, y2 in a square view of `size` px at heading
    yaw_deg. Returns (normals (k, 3), lengths_px (k,), midpoint bearings (k, 3)), all but
    the lengths in the pano frame.
    """
    segs = np.asarray(segs, dtype=float).reshape(-1, 4)
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
    c = size / 2
    b1 = np.stack([segs[:, 0] - c, segs[:, 1] - c, np.full(len(segs), f)], axis=1)
    b2 = np.stack([segs[:, 2] - c, segs[:, 3] - c, np.full(len(segs), f)], axis=1)
    V = view_matrix(yaw_deg)
    n = np.cross(b1, b2) @ V.T
    mids = unit(unit(b1) + unit(b2)) @ V.T
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    keep = np.linalg.norm(n, axis=1) > 1e-9
    return unit(n[keep]), lengths[keep], mids[keep]


def refit_up(normals, weights, up):
    """Weighted least squares: the unit vector minimising sum w (n . u)^2, sign toward `up`."""
    M = (normals * weights[:, None]).T @ normals
    _, vecs = np.linalg.eigh(M)
    u = vecs[:, 0]
    return u if np.dot(u, up) >= 0 else -u


def up_uncertainty_deg(normals, up):
    """1-sigma angular uncertainty (deg, worst axis) of a least-squares up from unit-weight
    inlier normals: residual variance times the inverse tangent-plane information matrix."""
    r = normals @ up
    dof = max(len(normals) - 2, 1)
    s2 = float(np.sum(r * r)) / dof
    P = np.eye(3) - np.outer(up, up)
    t = normals @ P
    J = t.T @ t
    # J is rank 2 (no information along up); invert inside the tangent plane.
    e1 = unit(np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 0, 1.0]))
    e2 = np.cross(up, e1)
    B = np.stack([e1, e2], axis=1)
    J2 = B.T @ J @ B
    try:
        cov = s2 * np.linalg.inv(J2)
    except np.linalg.LinAlgError:
        return 180.0
    return float(np.degrees(math.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0))))


def fit_up(normals, weights, mids=None, prior=LEVEL_UP, max_tilt_deg=MAX_TILT_DEG,
           prior_sigma_deg=PRIOR_SIGMA_DEG, min_pole_deg=MIN_POLE_DEG, extra_prior=None,
           tol_deg=INLIER_TOL_DEG, iters=RANSAC_ITERS, rng=None):
    """Robust world-up from segment-plane normals.

    RANSAC: each hypothesis is the intersection of two planes (or the prior itself), kept if
    within max_tilt_deg of `prior`. A segment supports a hypothesis h when its plane passes
    within tol_deg of h and (if `mids`, the segments' midpoint bearings, are given) its
    midpoint is at least min_pole_deg from h. The score is the supporting length times a
    Gaussian prior exp(-angle(h, prior)^2 / 2 prior_sigma_deg^2) (0 disables it); with
    `extra_prior` (a second unit vector, e.g. the sky cue) the prior is the larger of the
    two Gaussians, so a hypothesis near either is not penalised. The best is refit by
    weighted least squares on its inliers, three times.
    Returns dict(up, n_support, sigma_deg), or None when support < MIN_SUPPORT.

    Why the pole gate and the prior (tuned on Laurens, docs/image-tilt-study.md): road
    edges, lane lines and rooflines all run toward the road's vanishing point, and on a
    rural road they outweigh the few true verticals. Their segments sit within ~30 degrees
    of that point, while a vertical's segment, seen from a camera 2-3 m up, is rarely
    within 50 degrees of the zenith. The prior breaks the remaining tie toward small tilt,
    which is also why a 45 degree tilt along the road reads as its mirror image.

    Example (three vertical poles, a level camera):
        >>> segs = [(100, 50, 100, 400), (300, 60, 300, 380), (450, 100, 450, 300)] * 4
        >>> n, w, mid = segment_normals(segs, 0.0)
        >>> r = fit_up(n, w, mid)
        >>> round(float(angle_deg(r['up'], LEVEL_UP)), 6)
        0.0
    """
    if len(normals) < MIN_SUPPORT:
        return None
    rng = rng or np.random.default_rng(SEED)
    prior = unit(prior)
    sin_tol = math.sin(math.radians(tol_deg))
    cos_cap = math.cos(math.radians(max_tilt_deg))
    cos_pole = math.cos(math.radians(min_pole_deg))
    # Only planes that can contain an up vector within the cap are candidates at all.
    usable = np.abs(normals @ prior) <= math.sin(math.radians(max_tilt_deg)) + 1e-12
    N, W = normals[usable], weights[usable]
    Mb = None if mids is None else mids[usable]
    if len(N) < MIN_SUPPORT:
        return None

    def inliers(h):          # h: (3,) or (m, 3) -> bool (k,) or (k, m)
        hT = np.asarray(h).T
        ok = np.abs(N @ hT) < sin_tol
        if Mb is not None:
            ok &= np.abs(Mb @ hT) <= cos_pole
        return ok

    p = W / W.sum()
    i = rng.choice(len(N), size=iters, p=p)
    j = rng.choice(len(N), size=iters, p=p)
    H = np.cross(N[i], N[j])
    ok = np.linalg.norm(H, axis=1) > math.sin(math.radians(2.0))   # planes not near-parallel
    H = unit(H[ok])
    H = H * np.sign(H @ prior)[:, None]
    H = H[H @ prior >= cos_cap]
    H = np.vstack([prior[None, :], H])
    scores = inliers(H).astype(float).T @ W
    if prior_sigma_deg:
        g = np.exp(-0.5 * (angle_deg(H, prior) / prior_sigma_deg) ** 2)
        if extra_prior is not None:
            g = np.maximum(g, np.exp(-0.5 * (angle_deg(H, unit(extra_prior)) / prior_sigma_deg) ** 2))
        scores = scores * g
    up = H[int(np.argmax(scores))]
    for _ in range(3):
        inl = inliers(up)
        if inl.sum() < MIN_SUPPORT:
            return None
        up = refit_up(N[inl], W[inl], up)
    inl = inliers(up)
    if inl.sum() < MIN_SUPPORT:
        return None
    return {'up': up, 'n_support': int(inl.sum()), 'sigma_deg': up_uncertainty_deg(N[inl], up)}


def combine_ups(ups, sigmas_deg, reject_sigma=3.0):
    """Inverse-variance mean of per-view up vectors (pano frame), dropping views more than
    reject_sigma of their own sigma (floored at 2 degrees) from a robust centre. Returns (up, sigma_deg, n_used).
    The sigma is inflated by the reduced chi-square when the views disagree beyond their
    stated sigmas.

    Example:
        >>> u, s, n = combine_ups([up_from_tilt(5, 90)] * 3 + [up_from_tilt(40, 0)], [1, 1, 1, 1])
        >>> round(tilt_and_direction(u)[0], 6), n
        (5.0, 3)
    """
    U = unit(np.asarray(ups, dtype=float))
    s = np.maximum(np.asarray(sigmas_deg, dtype=float), 0.1)
    w = 1.0 / s ** 2
    # Robust start: the medoid view (least summed angle to the others), then two rounds of
    # rejection against the running mean; each view's tolerance is reject_sigma times its
    # own sigma, floored at 2 degrees.
    medoid = U[int(np.argmin([angle_deg(U, u).sum() for u in U]))]
    keep = angle_deg(U, medoid) <= reject_sigma * np.maximum(s, 2.0)
    if not keep.any():
        keep[:] = True
    for _ in range(2):
        m = unit((U[keep] * w[keep, None]).sum(0))
        new = angle_deg(U, m) <= reject_sigma * np.maximum(s, 2.0)
        if not new.any():
            break
        keep = new
    m = unit((U[keep] * w[keep, None]).sum(0))
    sig = 1.0 / math.sqrt(w[keep].sum())
    if keep.sum() > 1:
        chi2 = float(np.sum((angle_deg(U[keep], m) / s[keep]) ** 2)) / (2 * (keep.sum() - 1))
        sig *= math.sqrt(max(1.0, chi2))
    return m, float(sig), int(keep.sum())


# ----------------------------------------------------------------------------- imagery

def load_equirect(path):
    """An equirect as an H x W x 3 uint8 array, from a review-sheet pano/<id>.js or an image."""
    from PIL import Image
    path = Path(path)
    if path.suffix == '.js':
        text = path.read_text(encoding='ascii')
        data = text.split('base64,', 1)[1].split('"', 1)[0]
        img = Image.open(io.BytesIO(base64.b64decode(data)))
    else:
        img = Image.open(path)
    return np.asarray(img.convert('RGB'))


class PanoSource:
    """An equirect plus a rotation M taking the study frame to the source camera frame
    (b_source = M @ b_study). M = I is the pano as captured."""

    def __init__(self, eq, M=None):
        self.eq = eq
        # one wrapped column so bilinear sampling across the seam is continuous
        self.eq_pad = np.concatenate([eq, eq[:, :1]], axis=1)
        self.M = np.eye(3) if M is None else np.asarray(M, float)

    def with_frame(self, G):
        """The same pano seen in a frame whose vectors map to this one by G (b_this = G b_new)."""
        s = PanoSource.__new__(PanoSource)
        s.eq, s.eq_pad, s.M = self.eq, self.eq_pad, self.M @ G
        return s

    def sample_grid(self, width=256):
        """(bearings (h, w, 3) in the study frame, RGB float (h, w, 3)) on a coarse equirect
        grid, nearest-neighbour."""
        h, w = self.eq.shape[:2]
        gw, gh = width, width // 2
        lon = ((np.arange(gw) + 0.5) / gw - 0.5) * 2 * np.pi
        lat = (0.5 - (np.arange(gh) + 0.5) / gh) * np.pi
        LON, LAT = np.meshgrid(lon, lat)
        B = np.stack([np.cos(LAT) * np.sin(LON), -np.sin(LAT), np.cos(LAT) * np.cos(LON)], -1)
        b = B @ self.M.T
        lo = np.arctan2(b[..., 0], b[..., 2])
        la = np.arctan2(-b[..., 1], np.hypot(b[..., 0], b[..., 2]))
        c = ((lo / (2 * np.pi) + 0.5) * w).astype(int) % w
        r = np.clip(((0.5 - la / np.pi) * h).astype(int), 0, h - 1)
        return B, self.eq[r, c].astype(float)

    def view(self, yaw_deg, size=VIEW_PX, fov_deg=VIEW_FOV_DEG):
        """A square pinhole view (uint8 RGB) at heading yaw_deg, bilinear."""
        import cv2
        h, w = self.eq.shape[:2]
        f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
        c = np.arange(size) + 0.5 - size / 2
        xx, yy = np.meshgrid(c, c)
        b = np.stack([xx, yy, np.full_like(xx, f)], axis=-1) @ (self.M @ view_matrix(yaw_deg)).T
        lon = np.arctan2(b[..., 0], b[..., 2])
        lat = np.arctan2(-b[..., 1], np.hypot(b[..., 0], b[..., 2]))
        mx = np.mod((lon / (2 * np.pi) + 0.5) * w - 0.5, w).astype(np.float32)
        my = np.clip((0.5 - lat / np.pi) * h - 0.5, 0, h - 1).astype(np.float32)
        return cv2.remap(self.eq_pad, mx, my, cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------- estimators

def sky_up(src):
    """Coarse up from brightness alone: the area-weighted mean bearing, each pixel weighted by
    its brightness minus the mean (the sky is brighter than the ground). Rotation-invariant
    and cheap, but crude (median 22 degrees off on the synthetic set while tuning; sun and
    shade bias it), so it only seeds the line fit's prior for large tilts."""
    B, rgb = src.sample_grid()
    g = rgb.mean(-1)
    area = np.sqrt(np.clip(1.0 - B[..., 1] ** 2, 0.0, 1.0))      # cos(latitude) of the study grid
    w = area * (g - np.average(g, weights=area))
    return unit((B * w[..., None]).sum((0, 1)))



class LineLean:
    name = 'lines'

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)

    def segments(self, src):
        normals, lengths, mids = [], [], []
        for yaw in VIEW_YAWS:
            gray = self.cv2.cvtColor(src.view(yaw), self.cv2.COLOR_RGB2GRAY)
            segs = self.lsd.detect(gray)[0]
            if segs is None:
                continue
            segs = segs.reshape(-1, 4)
            segs = segs[np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]) >= MIN_SEG_PX]
            n, ln, md = segment_normals(segs, yaw)
            normals.append(n)
            lengths.append(ln)
            mids.append(md)
        if not normals:
            return np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))
        return np.vstack(normals), np.concatenate(lengths), np.vstack(mids)

    def estimate(self, src, max_tilt_deg, extra_prior=None):
        n, w, mids = self.segments(src)
        r = fit_up(n, w, mids, max_tilt_deg=max_tilt_deg, extra_prior=extra_prior,
                   rng=np.random.default_rng(SEED))
        if r is None:
            return None
        return {'up': r['up'], 'sigma_deg': r['sigma_deg'], 'support': r['n_support']}

    def coarse(self, src):
        """Pass 1: hypotheses anywhere in the upper hemisphere. The prior is level, plus the
        sky cue when that cue is more than SKY_GATE_DEG from level (its own error on level
        panos stays under that in ~90% of cases while tuning), so a fallen rig can win."""
        sky = sky_up(src)
        extra = sky if float(angle_deg(sky, LEVEL_UP)) > SKY_GATE_DEG else None
        return self.estimate(src, 90.0, extra_prior=extra)


class GeoCalibEstimator:
    name = 'geocalib'

    def __init__(self):
        import torch
        from geocalib import GeoCalib
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = GeoCalib().to(self.device).eval()
        self.focal = (VIEW_PX / 2) / math.tan(math.radians(VIEW_FOV_DEG) / 2)

    def four_views(self, src):
        """The four views in one batch: (combined up, its sigma, views kept, mean per-view
        sigma). The last is GeoCalib's own confidence in this frame (lower is better)."""
        t = self.torch
        imgs = np.stack([src.view(yaw) for yaw in VIEW_YAWS])
        batch = t.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255.0).to(self.device)
        focal = t.full((len(VIEW_YAWS),), self.focal, device=self.device)
        with t.no_grad():
            res = self.model.calibrate(batch, priors={'focal': focal})
        # GeoCalib's "gravity" vec3d is the UP direction in camera (right, down, forward)
        # coordinates: (0, -1, 0) when level (geocalib.gravity.Gravity.from_rp), checked on
        # synthetic rolls and pitches in both a front and a side view.
        g = res['gravity'].vec3d.detach().cpu().numpy().astype(float)
        sr = res['roll_uncertainty'].detach().cpu().numpy().astype(float).reshape(-1)
        sp = res['pitch_uncertainty'].detach().cpu().numpy().astype(float).reshape(-1)
        ups, sig = [], []
        for k, yaw in enumerate(VIEW_YAWS):
            ups.append(view_matrix(yaw) @ unit(g[k]))
            s = math.degrees(math.sqrt((sr[k] ** 2 + sp[k] ** 2) / 2.0))
            sig.append(s if math.isfinite(s) else 90.0)
        up, s, n = combine_ups(ups, sig)
        return up, s, n, float(np.mean(sig))

    def estimate(self, src, max_tilt_deg):
        up, s, n, _ = self.four_views(src)
        return {'up': up, 'sigma_deg': s, 'support': n}

    def coarse(self, src):
        """Pass 1: GeoCalib in each of GEOCALIB_CANDIDATES frames; keep the frame where its
        per-view uncertainty is lowest. Needed because GeoCalib, like most upright models,
        reads a scene turned 90 or 180 degrees as nearly upright (measured on Laurens), so
        a single level-frame run cannot see a fallen rig."""
        best = None
        for tilt, d in GEOCALIB_CANDIDATES:
            C = rotation_taking(LEVEL_UP, up_from_tilt(tilt, d))
            up, s, n, q = self.four_views(src.with_frame(C))
            if best is None or q < best[0]:
                best = (q, {'up': unit(C @ up), 'sigma_deg': s, 'support': n})
        return best[1]


def run_estimator(est, src, passes=2):
    """Pass 1 is the estimator's coarse search (any tilt up to 90 degrees); pass 2 re-renders
    the views in the frame pass 1 leveled and measures the residual within
    MAX_TILT_PASS2_DEG. Returns dict(up, sigma_deg, support, seconds); up is None when
    there is no estimate."""
    t0 = time.perf_counter()
    r = est.coarse(src)
    if r is not None and passes > 1:
        G = rotation_taking(LEVEL_UP, r['up'])         # G @ level = estimated up
        r2 = est.estimate(src.with_frame(G), MAX_TILT_PASS2_DEG)
        if r2 is not None:
            r = dict(r2, up=unit(G @ r2['up']))
    out = r or {'up': None, 'sigma_deg': None, 'support': 0}
    out['seconds'] = time.perf_counter() - t0
    return out


def make_estimators(names):
    ests = []
    for name in names:
        if name == 'lines':
            ests.append(LineLean())
        elif name == 'geocalib':
            try:
                ests.append(GeoCalibEstimator())
            except Exception as e:      # noqa: BLE001 -- record and continue with the rest
                print(f'geocalib unavailable, skipped: {type(e).__name__}: {e}', file=sys.stderr)
        else:
            sys.exit(f'unknown estimator {name!r}')
    if not ests:
        sys.exit('no estimator could be loaded; nothing written')
    return ests


# ----------------------------------------------------------------------------- inputs

def pano_files(pano_dir):
    d = Path(pano_dir)
    files = sorted(list(d.glob('*.js')) + list(d.glob('*.jpg')) + list(d.glob('*.png')))
    return {f.stem: f for f in files}


def sfm_rotations(results_path, ids):
    """pano_id -> (R world->camera 3x3, status, heading_deg) for ids in a results.jsonl."""
    import geo
    out = {}
    with open(results_path, encoding='utf-8') as fh:
        for line in fh:
            p = json.loads(line)['pano']
            pid = str(p['panorama_id'])
            if pid not in ids:
                continue
            rv = (p.get('source_metadata') or {}).get('computed_rotation')
            status = geo.mapillary_pose_status(rv)
            if status != geo.POSE_OK:
                out[pid] = (None, status, None)
                continue
            pose = geo.opensfm_pose(rv)
            status = 'placeholder' if pose['tilt_deg'] < 1e-6 else status
            out[pid] = (np.array(geo.rotation_matrix(rv)), status, pose['heading_deg'])
    return out


def leveling_matrix(R, heading_deg):
    """M with b_camera = M @ b_level, where the level frame keeps the camera's heading."""
    h = math.radians(heading_deg)
    A = np.array([[math.cos(h), 0.0, math.sin(h)],      # columns: right, down, forward in ENU
                  [-math.sin(h), 0.0, math.cos(h)],
                  [0.0, -1.0, 0.0]])
    return R @ A


def synthetic_variants(rng):
    """(name, Q) list: b_level = Q @ b_tilted. True up in the tilted frame is Q.T @ LEVEL_UP."""
    out = [('zero', np.eye(3))]
    for m in MAGNITUDES[1:]:
        dirs = list(DIRECTIONS) + [('rand', float(rng.uniform(0, 360)))]
        for dname, d in dirs:
            up_t = up_from_tilt(m, d)
            out.append((f'{dname}{m}', rotation_taking(LEVEL_UP, up_t).T))
    for k in range(N_RANDOM_AXIS):
        axis = unit(rng.normal(size=3))
        out.append((f'axis{k}', rodrigues(axis, math.radians(float(rng.uniform(1, 45))))))
    return out


# ----------------------------------------------------------------------------- commands

FIELDS = ['set', 'pano_id', 'variant', 'estimator', 'true_tilt', 'true_dir', 'est_tilt',
          'est_dir', 'sigma_deg', 'support', 'err_deg', 'rel_err_deg', 'seconds']


def _fmt(v, nd=3):
    return '' if v is None else (f'{v:.{nd}f}' if isinstance(v, float) else v)


def parse_shard(text):
    """'k/n' -> (k, n), refusing anything but 0 <= k < n (shards count from 0)."""
    try:
        k, n = (int(x) for x in text.split('/'))
    except ValueError:
        sys.exit(f'--shard {text!r}: expected k/n, e.g. 0/3')
    if not 0 <= k < n:
        sys.exit(f'--shard {text!r}: k must be from 0 to n - 1')
    return k, n


def refuse_in_repo(out, what):
    """The resolved output path; exits if it is this checkout or anywhere inside it."""
    out = Path(out).resolve()
    if out == ROOT or ROOT in out.parents:
        sys.exit(f'refusing to write {what} inside the repository')
    return out


def cmd_synthetic(args):
    k, n = parse_shard(args.shard)
    files = pano_files(args.panos)
    poses = sfm_rotations(args.results, set(files))
    ests = make_estimators(args.estimators.split(','))
    out = Path(args.out)
    done = set()
    if out.exists():          # resume: (pano, estimator) pairs already written are skipped
        with open(out, encoding='utf-8') as fh:
            done = {(r['pano_id'], r['estimator']) for r in csv.DictReader(fh)}
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, 'w', newline='', encoding='utf-8') as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()
    for idx, pid in enumerate(sorted(files)):
        if idx % n != k:
            continue
        R, status, heading = poses.get(pid, (None, 'missing', None))
        if R is None or status != 'ok':
            print(f'{pid}: pose {status}, not used for synthetic', file=sys.stderr)
            continue
        base = PanoSource(load_equirect(files[pid]), leveling_matrix(R, heading))
        variants = synthetic_variants(np.random.default_rng(SEED + int(pid) % 100000))
        for est in ests:
            if (pid, est.name) in done:
                continue
            rows = []
            zero_up = None
            for vname, Q in variants:
                true_up = Q.T @ LEVEL_UP
                r = run_estimator(est, base.with_frame(Q), args.passes)
                tt, td = tilt_and_direction(true_up)
                row = {'set': 'synthetic', 'pano_id': pid, 'variant': vname, 'estimator': est.name,
                       'true_tilt': tt, 'true_dir': td, 'support': r['support'],
                       'sigma_deg': r['sigma_deg'], 'seconds': r['seconds']}
                if r['up'] is not None:
                    row['est_tilt'], row['est_dir'] = tilt_and_direction(r['up'])
                    row['err_deg'] = float(angle_deg(r['up'], true_up))
                    if vname == 'zero':          # the reference itself: no rel_err_deg
                        zero_up = r['up']
                    elif zero_up is not None:
                        row['rel_err_deg'] = float(angle_deg(r['up'], Q.T @ zero_up))
                rows.append(row)
            with open(out, 'a', newline='', encoding='utf-8') as fh:   # one pano at a time
                w = csv.DictWriter(fh, fieldnames=FIELDS)
                for r in rows:
                    w.writerow({key: _fmt(r.get(key)) for key in FIELDS})
            print(f'{pid} {est.name}: {len(variants)} variants', file=sys.stderr)
    print(f'done: {out}', file=sys.stderr)


def cmd_laurens(args):
    files = pano_files(args.panos)
    poses = sfm_rotations(args.results, set(files))
    ests = make_estimators(args.estimators.split(','))
    rows = []
    for pid in sorted(files):
        R, status, _ = poses.get(pid, (None, 'missing', None))
        src = PanoSource(load_equirect(files[pid]))
        sfm_up = None if R is None else R @ np.array([0.0, 0.0, 1.0])
        for est in ests:
            r = run_estimator(est, src, args.passes)
            row = {'set': f'laurens_{status}', 'pano_id': pid, 'variant': 'raw', 'estimator': est.name,
                   'support': r['support'], 'sigma_deg': r['sigma_deg'], 'seconds': r['seconds']}
            if sfm_up is not None:
                row['true_tilt'], row['true_dir'] = tilt_and_direction(sfm_up)
            if r['up'] is not None:
                row['est_tilt'], row['est_dir'] = tilt_and_direction(r['up'])
                if sfm_up is not None:
                    row['err_deg'] = float(angle_deg(r['up'], sfm_up))
            rows.append(row)
    write_rows(args.out, rows)


def cmd_estimate(args):
    """Per-pano estimates only. Prints the row count and nothing else about the panos."""
    out = refuse_in_repo(args.out, 'per-pano estimates')
    files = pano_files(args.panos)
    ests = make_estimators(args.estimators.split(','))
    rows = []
    for pid in sorted(files):
        src = PanoSource(load_equirect(files[pid]))
        for est in ests:
            r = run_estimator(est, src, args.passes)
            t, d = tilt_and_direction(r['up']) if r['up'] is not None else (None, None)
            rows.append({'pano_id': pid, 'estimator': est.name, 'tilt_deg': _fmt(t),
                         'direction': _fmt(d), 'confidence': _fmt(r['sigma_deg'])})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=['pano_id', 'estimator', 'tilt_deg', 'direction', 'confidence'])
        w.writeheader()
        w.writerows(rows)
    print(f'wrote {len(rows)} rows')


def write_rows(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in FIELDS})
    print(f'wrote {len(rows)} rows to {path}', file=sys.stderr)


def _f(v):
    return float(v) if v not in ('', None) else None


def _pct(vals, q):
    return float(np.percentile(vals, q)) if vals else float('nan')


BINS = ((0, 1), (1, 3), (3, 7), (7, 15), (15, 30), (30, 60), (60, 91))


def cmd_report(args):
    rows = []
    for p in args.csv:
        with open(p, encoding='utf-8') as fh:
            rows += list(csv.DictReader(fh))
    for r in rows:
        for k in ('true_tilt', 'true_dir', 'est_tilt', 'est_dir', 'err_deg', 'rel_err_deg',
                  'sigma_deg', 'seconds'):
            r[k] = _f(r.get(k))
    ests = sorted({r['estimator'] for r in rows})
    syn = [r for r in rows if r['set'] == 'synthetic']
    if syn:
        print('### Synthetic: angular error of the gravity direction (deg), by true tilt\n')
        print('| estimator | true tilt | n | no estimate | median err | p90 err | median rel err '
              '| p90 rel err | median dir err (tilt>=5) |')
        print('|---|---|---|---|---|---|---|---|---|')
        for e in ests:
            for lo, hi in BINS:
                b = [r for r in syn if r['estimator'] == e and lo <= r['true_tilt'] < hi]
                if not b:
                    continue
                ok = [r for r in b if r['err_deg'] is not None]
                err = [r['err_deg'] for r in ok]
                # 'zero' is rel_err's reference (older CSVs hold a 0 for it)
                rel = [r['rel_err_deg'] for r in ok if r['rel_err_deg'] is not None and r['variant'] != 'zero']
                de = [dir_diff_deg(r['est_dir'], r['true_dir']) for r in ok if r['true_tilt'] >= 5]
                print(f'| {e} | {lo}-{hi} | {len(b)} | {len(b) - len(ok)} | {_pct(err, 50):.2f} | '
                      f'{_pct(err, 90):.2f} | '
                      + (f'{_pct(rel, 50):.2f} | {_pct(rel, 90):.2f} | ' if rel else '- | - | ')
                      + (f'{_pct(de, 50):.1f}' if de else '-') + ' |')
        print('\n### Synthetic: calls\n')
        print('| estimator | level (true <=2) called >3 | true >=15 called >=10 | true >=15 called >=15 '
              '| true <5 called >=10 | median s/pano | p90 s/pano |')
        print('|---|---|---|---|---|---|---|')
        for e in ests:
            s = [r for r in syn if r['estimator'] == e]

            def rate(sel, cond):
                n = len(sel)
                k = sum(1 for r in sel if r['est_tilt'] is not None and cond(r['est_tilt']))
                return f'{k}/{n} ({100 * k / n:.1f}%)' if n else '-'
            lvl = [r for r in s if r['true_tilt'] <= 2.0001]
            big = [r for r in s if r['true_tilt'] >= 15]
            small = [r for r in s if r['true_tilt'] < 5]
            secs = [r['seconds'] for r in s]
            print(f'| {e} | {rate(lvl, lambda t: t > 3)} | {rate(big, lambda t: t >= 10)} | '
                  f'{rate(big, lambda t: t >= 15)} | {rate(small, lambda t: t >= 10)} | '
                  f'{_pct(secs, 50):.2f} | {_pct(secs, 90):.2f} |')
        print('\n### Synthetic: 1-sigma calibration (fraction of errors within 1 / 2 stated sigma)\n')
        print('| estimator | within 1 sigma | within 2 sigma |')
        print('|---|---|---|')
        for e in ests:
            s = [r for r in syn if r['estimator'] == e and r['err_deg'] is not None]
            if s:
                w1 = np.mean([r['err_deg'] <= r['sigma_deg'] for r in s])
                w2 = np.mean([r['err_deg'] <= 2 * r['sigma_deg'] for r in s])
                print(f'| {e} | {w1:.2f} | {w2:.2f} |')
    lau = [r for r in rows if r['set'].startswith('laurens')]
    if lau:
        print('\n### Laurens, uncorrected panos vs their own SfM pose\n')
        print('| estimator | pose | n | no estimate | median agreement (deg) | p90 | median |est - SfM| tilt '
              '| median est tilt | median SfM tilt | est >3 |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for e in ests:
            for st in sorted({r['set'] for r in lau}):
                b = [r for r in lau if r['estimator'] == e and r['set'] == st]
                ok = [r for r in b if r['est_tilt'] is not None]
                err = [r['err_deg'] for r in ok if r['err_deg'] is not None]
                dt = [abs(r['est_tilt'] - r['true_tilt']) for r in ok if r['true_tilt'] is not None]
                et = [r['est_tilt'] for r in ok]
                tt = [r['true_tilt'] for r in b if r['true_tilt'] is not None]
                over3 = sum(1 for t in et if t > 3)
                print(f'| {e} | {st[8:]} | {len(b)} | {len(b) - len(ok)} | {_pct(err, 50):.2f} | '
                      f'{_pct(err, 90):.2f} | {_pct(dt, 50):.2f} | {_pct(et, 50):.2f} | '
                      f'{_pct(tt, 50):.2f} | {over3}/{len(ok)} |')


# ----------------------------------------------------------------------------- 2AFC sheet

PAIR_SHEET = 'tilt_pair_225'
PAIR_SEED = 'tilt_pair_225:20261212'
PAIR_VERDICTS = [('a', 'A'), ('b', 'B'), ('same', 'same'), ('cant_tell', "can't tell")]
PAIR_QUESTION = 'which looks more upright?'
PAIR_MAPPING = 'pair_mapping.csv'          # the answer key, beside the page; the page does not name it
PAIR_INTRO = '''<p>Each card shows the same Mapillary panorama twice, as two strips of four level views (front, right,
back and left, each a 90&deg; window as a level camera would see it). Thin cyan lines are true verticals and the red
line is the level horizon. One strip is the panorama as captured; the other has been rotated by an automatic tilt
estimate. Which strip, <b>A</b> (top) or <b>B</b> (bottom), looks more upright: poles and building edges parallel to
the cyan lines, the horizon on the red line? Answer <b>same</b> when neither is better and <b>can't tell</b> when the
views do not show it. The top/bottom order and the card order are shuffled.</p>
<p>Ratings save in this browser as you go. When you are done, press <b>Export JSON</b> and keep the file.</p>'''


def pair_order(card_ids, seed=PAIR_SEED):
    """{card_id: 'original' or 'levelled'}: which version is strip A, per card, from a seeded
    hash of (seed, card id), so a card's order does not depend on which other cards exist.

    Example:
        >>> pair_order(['1'])['1'] == pair_order(['1', '9'])['1']
        True
    """
    import hashlib
    return {cid: ('original' if hashlib.sha256(f'{seed}|A|{cid}'.encode()).digest()[0] % 2 == 0
                  else 'levelled')
            for cid in card_ids}


def card_rank(card_ids, seed=PAIR_SEED):
    """The card ids in a seeded shuffled order (sha256 of seed and id)."""
    import hashlib
    return sorted(card_ids, key=lambda c: hashlib.sha256(f'{seed}|card|{c}'.encode()).hexdigest())


def read_estimates(path, estimator):
    """pano_id -> up vector from an `estimate` CSV, for one estimator; rows with no estimate
    are left out (their card is skipped and listed in the mapping as such)."""
    out = {}
    with open(path, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            if r['estimator'] == estimator and r['tilt_deg'] not in ('', None):
                out[r['pano_id']] = (float(r['tilt_deg']), float(r['direction'] or 0.0))
    return out


def pair_strips(eq, up, trs):
    """(as captured, levelled) card strips of one equirect, as PIL images. `up` is the estimated
    world-up in the pano frame; the levelled strip is drawn in the frame where it is straight up.

    Both strips are sampled once, straight from the equirect, by the same renderer
    (tilt_review_sheet.level_grid_strip). Never level through an intermediate equirect: the
    second resample softens the levelled strip, which tells a rater which one it is
    (docs/image-tilt-study.md, "The pair sheet's sharpness cue").

    The levelling rotation is the minimal one. It keeps the camera's heading in the front view
    when the tilt is along or across that heading; for a diagonal tilt the front view turns
    (by at most 0.4 degrees at 10 degrees of tilt and 10 at 45, and by more beyond).
    """
    from PIL import Image
    img = Image.fromarray(eq)
    return (trs.level_grid_strip(img),
            trs.level_grid_strip(img, frame=rotation_taking(LEVEL_UP, up)))


def _sheet_modules(module_dir):
    """review_sheet and tilt_review_sheet (#222, #223), imported from module_dir (default:
    this repo's scripts/). Reused, not copied."""
    d = Path(module_dir) if module_dir else ROOT / 'scripts'
    if not (d / 'review_sheet.py').exists() or not (d / 'tilt_review_sheet.py').exists():
        sys.exit(f'review_sheet.py / tilt_review_sheet.py not found in {d}; pass --sheet-modules <dir>')
    sys.path.insert(0, str(d))
    import review_sheet
    import tilt_review_sheet
    return review_sheet, tilt_review_sheet


def build_pair_sheet(panos_dir, estimates_csv, estimator, out, module_dir=None):
    """Write the 2AFC page (index.html, img/<card>.jpg) and the answer key, pair_mapping.csv, to out.
    The page does not carry the key, but a card's order is a hash of PAIR_SEED and its pano id, and
    both are public: this hides the order from a cooperative rater, not from someone who looks for it.
    Returns (number of cards, number skipped for lack of an estimate)."""
    from PIL import Image, ImageDraw
    review_sheet, trs = _sheet_modules(module_dir)
    out = Path(out)
    (out / 'img').mkdir(parents=True, exist_ok=True)
    files = pano_files(panos_dir)
    est = read_estimates(estimates_csv, estimator)
    ids = card_rank([p for p in files if p in est])
    skipped = sorted(p for p in files if p not in est)
    order = pair_order(ids)
    cards, mapping = [], []
    for i, pid in enumerate(ids, 1):
        eq = load_equirect(files[pid])
        orig, lev = pair_strips(eq, up_from_tilt(*est[pid]), trs)
        a, b = (orig, lev) if order[pid] == 'original' else (lev, orig)
        w, h = a.size
        card = Image.new('RGB', (w, 2 * h + 8), (255, 255, 255))
        card.paste(a, (0, 0))
        card.paste(b, (0, h + 8))
        d = ImageDraw.Draw(card)
        for y0, name in ((0, 'A'), (h + 8, 'B')):
            d.rectangle([w - 30, y0 + 4, w - 6, y0 + 26], fill=(0, 0, 0))
            d.text((w - 22, y0 + 9), name, fill=(255, 255, 255))
        cid = f'pair-{pid}'
        buf = io.BytesIO()
        card.save(buf, 'JPEG', quality=88)
        (out / 'img' / f'{cid}.jpg').write_bytes(buf.getvalue())
        cards.append({'id': cid, 'label': f'Card {i}', 'img': f'img/{cid}.jpg',
                      'alt': f'Card {i}: two strips of four level views of one panorama, A on top and B below'})
        mapping.append({'card_id': cid, 'label': f'Card {i}', 'pano_id': pid,
                        'a_is': order[pid], 'b_is': 'levelled' if order[pid] == 'original' else 'original',
                        'estimator': estimator, 'est_tilt_deg': f'{est[pid][0]:.3f}',
                        'est_direction_deg': f'{est[pid][1]:.3f}', 'seed': PAIR_SEED})
    if not cards:
        sys.exit('no pano has an estimate from that estimator')
    doc = review_sheet.build_card_sheet(
        sheet=PAIR_SHEET, title='Which looks more upright? (paired tilt check, #225)', intro_html=PAIR_INTRO,
        question=PAIR_QUESTION, verdicts=PAIR_VERDICTS, cards=cards, export_name=f'{PAIR_SHEET}_verdicts.json',
        level_grid=False, card_min_px=card.size[0])
    (out / 'index.html').write_text(doc, encoding='utf-8', newline='\n')
    with open(out / PAIR_MAPPING, 'w', newline='', encoding='utf-8') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(mapping[0]))
        wr.writeheader()
        wr.writerows(mapping)
        for pid in skipped:
            wr.writerow({'card_id': '', 'pano_id': pid, 'a_is': 'skipped: no estimate', 'estimator': estimator,
                         'seed': PAIR_SEED})
    return len(cards), len(skipped)


def cmd_pair_sheet(args):
    """Prints only counts, never which version is A."""
    out = refuse_in_repo(args.out, 'a pair sheet (imagery and its answer key)')
    n, skipped = build_pair_sheet(args.panos, args.estimates, args.estimator, out, args.sheet_modules)
    print(f'wrote {n} cards ({skipped} skipped, no estimate) to {out / "index.html"}; '
          f'answer key {PAIR_MAPPING} beside it (keep it away from the rater)')


# ----------------------------------------------------------------------------- scoring vs a rater

def _tilts(values):
    """Tilts as an array, a missing estimate (None) as -inf: never above a threshold."""
    return np.array([-np.inf if v is None else float(v) for v in values])


def best_threshold(tilts_pos, tilts_neg):
    """The tilt threshold t (call 'tilted' when tilt > t) that maximises balanced accuracy
    between positives (rater said tilted) and negatives (rater said fine); a missing estimate
    (None) is never called tilted. Candidates are 0 and the tilts themselves, so t is the lower
    edge of its plateau (plateau_end gives the upper one). Ties go to the larger t. Returns
    (t, balanced accuracy).

    Example:
        >>> t, ba = best_threshold([20.0, 40.0], [1.0, 2.0, 30.0])
        >>> t, round(ba, 3)
        (2.0, 0.833)
        >>> best_threshold([5.0, 20.0], [3.0, 10.0])      # 3 and 10 both give 0.75
        (10.0, 0.75)
    """
    pos, neg = _tilts(tilts_pos), _tilts(tilts_neg)
    cands = np.unique(np.concatenate([[0.0], pos, neg]))
    cands = cands[cands >= 0]
    tpr = (pos[:, None] > cands).sum(0) / max(len(pos), 1)
    tnr = (neg[:, None] <= cands).sum(0) / max(len(neg), 1)
    ba = (tpr + tnr) / 2
    i = int(np.flatnonzero(ba >= ba.max() - 1e-12)[-1])
    return float(cands[i]), float(ba[i])


def plateau_end(t, tilts_pos, tilts_neg):
    """The smallest tilt above t: every threshold from t up to, not including, it makes the same
    calls. None if no tilt is above t."""
    above = [v for v in list(tilts_pos) + list(tilts_neg) if v is not None and v > t]
    return min(above) if above else None


def lower_edge(tilts_pos, tilts_neg):
    """best_threshold's threshold: the lower edge of its plateau."""
    return best_threshold(tilts_pos, tilts_neg)[0]


def midpoint(tilts_pos, tilts_neg):
    """The middle of best_threshold's plateau (its lower edge, if no tilt is above it)."""
    t = lower_edge(tilts_pos, tilts_neg)
    end = plateau_end(t, tilts_pos, tilts_neg)
    return t if end is None else (t + end) / 2


def leave_one_out(tilts_pos, tilts_neg, rule=lower_edge):
    """(positives missed, negatives called tilted) when each card is called by the threshold that
    `rule` (lower_edge or midpoint) takes from the other cards."""
    pos, neg = list(tilts_pos), list(tilts_neg)
    missed = sum(1 for i, v in enumerate(pos)
                 if v is None or v <= rule(pos[:i] + pos[i + 1:], neg))
    false = sum(1 for i, v in enumerate(neg)
                if v is not None and v > rule(pos, neg[:i] + neg[i + 1:]))
    return missed, false


def bootstrap_threshold(tilts_pos, tilts_neg, rule=lower_edge, n=5000, seed=SEED):
    """2.5th and 97.5th percentiles of rule's threshold over n resamples of the cards, drawn with
    replacement within each verdict."""
    pos, neg = np.array(tilts_pos, dtype=object), np.array(tilts_neg, dtype=object)
    rng = np.random.default_rng(seed)
    ts = [rule(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n)]
    return tuple(float(v) for v in np.percentile(ts, [2.5, 97.5]))


def exact_interval(k, n, conf=0.95):
    """Clopper-Pearson interval for k of n, by bisection on the binomial tails.

    Example:
        >>> [round(v, 3) for v in exact_interval(5, 5)]
        [0.478, 1.0]
    """
    def at_most(j, p):
        return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)      # no overflow
                            + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(j + 1))

    def solve(j, target):            # at_most(j, p) falls from 1 to 0 as p grows
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if at_most(j, mid) > target else (lo, mid)
        return lo
    a = (1 - conf) / 2
    return (solve(k - 1, 1 - a) if k else 0.0), (solve(k, a) if k < n else 1.0)


def auc(tilts_pos, tilts_neg):
    """The chance that a random positive has the larger tilt than a random negative (ties count
    half; a missing estimate ranks below every tilt)."""
    pos, neg = _tilts(tilts_pos)[:, None], _tilts(tilts_neg)
    return float((pos > neg).mean() + (pos == neg).mean() / 2)


def _print_threshold_uncertainty(pos, neg, t):
    """How far the best threshold t can be trusted: plateau, exact intervals, leave-one-out, bootstrap."""
    end = plateau_end(t, pos, neg)
    tp = sum(1 for x in pos if x is not None and x > t)
    fp = sum(1 for x in neg if x is not None and x > t)

    def ci(k, n):
        lo, hi = exact_interval(k, n)
        return f'{k}/{n} (exact 95% interval {100 * lo:.1f}% to {100 * hi:.1f}%)'
    if end is not None:
        print(f'Every threshold from {t:.3f} up to, not including, {end:.3f} makes the same calls '
              f'(midpoint {(t + end) / 2:.2f}).')
    n = len(pos) + len(neg)
    print(f'In-sample at that threshold: tilted called tilted {ci(tp, len(pos))}, fine called tilted '
          f'{ci(fp, len(neg))}, {len(pos) - tp + fp} errors in {n}.')
    for name, rule in (('lower edge', lower_edge), ('midpoint', midpoint)):
        missed, false = leave_one_out(pos, neg, rule)
        lo, hi = bootstrap_threshold(pos, neg, rule)
        print(f'With the threshold at the {name} of its plateau: leave one card out, {missed + false} errors in {n} '
              f'({missed} tilted missed, {false} fine called tilted); bootstrap 95% range (5000 resamples within '
              f'each verdict), {lo:.1f} to {hi:.1f} deg.')
    print()


def cmd_score_sheet(args):
    """Estimates vs a rater's binary verdicts (fine / tilted / cant_tell) on the tilt sheet."""
    with open(args.verdicts, encoding='utf-8') as fh:
        export = json.load(fh)
    verdict = {k: (v['verdict'] if isinstance(v, dict) else v) for k, v in export['verdicts'].items()}
    was = {k: v.get('verdict_was') for k, v in export.get('cards', {}).items() if isinstance(v, dict)}
    with open(args.selection, encoding='utf-8') as fh:
        sel = {r['pano_id']: r for r in csv.DictReader(fh)}
    est = {}
    with open(args.estimates, encoding='utf-8') as fh:
        for r in csv.DictReader(fh):
            est.setdefault(r['estimator'], {})[r['pano_id']] = _f(r['tilt_deg'])
    flags = {}
    for pid in args.flag or []:
        flags[pid] = 'exposed before rating'
    for pid, r in sel.items():
        if args.reference_sequence and r.get('sequence') == args.reference_sequence:
            flags[pid] = 'shares the reference pano\'s sequence'
    ids = sorted(verdict)
    print(f'Cards: {len(ids)}; verdicts ' + ', '.join(f'{v} {sum(1 for p in ids if verdict[p] == v)}'
                                                     for v in ('fine', 'tilted', 'cant_tell'))
          + f'; {sum(1 for p in ids if was.get(p))} carry verdict_was from the earlier rubric.\n')
    strata = sorted({sel[p]['stratum'] for p in ids})
    print('| stratum | fine | tilted | cant_tell |\n|---|---|---|---|')
    for s in strata:
        c = [verdict[p] for p in ids if sel[p]['stratum'] == s]
        print(f'| {s} | {c.count("fine")} | {c.count("tilted")} | {c.count("cant_tell")} |')
    for name in sorted(est):
        e = est[name]
        print(f'\n#### {name}\n')
        print('| verdict | n | no estimate | p10 | median | p90 | max |\n|---|---|---|---|---|---|---|')
        for v in ('fine', 'tilted', 'cant_tell'):
            t = [e.get(p) for p in ids if verdict[p] == v]
            ok = [x for x in t if x is not None]
            q = (lambda k: f'{_pct(ok, k):.1f}' if ok else '-')
            print(f'| {v} | {len(t)} | {len(t) - len(ok)} | {q(10)} | {q(50)} | {q(90)} | '
                  + (f'{max(ok):.1f}' if ok else '-') + ' |')
        pos = [e.get(p) for p in ids if verdict[p] == 'tilted']
        neg = [e.get(p) for p in ids if verdict[p] == 'fine']
        t, ba = best_threshold(pos, neg)
        print(f'\nBest threshold (balanced accuracy, cant_tell left out): tilted when tilt > {t:.2f} deg, '
              f'balanced accuracy {ba:.2f}. AUC {auc(pos, neg):.4f}.')
        _print_threshold_uncertainty(pos, neg, t)
        print('| threshold | rater tilted, called tilted | rater tilted, called fine | rater fine, called tilted '
              '| rater fine, called fine |\n|---|---|---|---|---|')
        for th in sorted({t, 3.0, 10.0, 15.0, 30.0} | set(args.threshold or [])):
            tp = sum(1 for x in pos if x is not None and x > th)
            fp = sum(1 for x in neg if x is not None and x > th)
            print(f'| > {th:.2f} | {tp} | {len(pos) - tp} | {fp} | {len(neg) - fp} |')
    names = sorted(est)
    print('\n#### Cards the rater called tilted\n')
    print('| pano | stratum | SfM tilt | ' + ' | '.join(names) + ' | flag |\n|---|---|---|'
          + '---|' * len(names) + '---|')
    for p in ids:
        if verdict[p] == 'tilted':
            print(f'| {p} | {sel[p]["stratum"]} | {float(sel[p]["sfm_tilt_deg"]):.1f} | '
                  + ' | '.join('-' if est[n].get(p) is None else f'{est[n][p]:.1f}' for n in names)
                  + f' | {flags.get(p, "")} |')
    ot = [p for p in ids if sel[p]['stratum'] == 'over_tilt' and verdict[p] == 'fine']
    print(f'\n#### over_tilt cards the rater called fine ({len(ot)})\n')
    print('| estimator | median est tilt | p90 | max | called > 10 deg | called > 30 deg |\n|---|---|---|---|---|---|')
    for n in names:
        t = [est[n].get(p) for p in ot]
        ok = [x for x in t if x is not None]
        print(f'| {n} | ' + (f'{_pct(ok, 50):.1f} | {_pct(ok, 90):.1f} | {max(ok):.1f}' if ok else '- | - | -') + ' | '
              f'{sum(1 for x in ok if x > 10)} | {sum(1 for x in ok if x > 30)} |')
    if flags:
        print('\n#### Flagged cards\n')
        print('| pano | stratum | verdict | ' + ' | '.join(names) + ' | flag |\n|---|---|---|'
              + '---|' * len(names) + '---|')
        for p in sorted(flags):
            if p in verdict:
                print(f'| {p} | {sel[p]["stratum"]} | {verdict[p]} | '
                      + ' | '.join('-' if est[n].get(p) is None else f'{est[n][p]:.1f}' for n in names)
                      + f' | {flags[p]} |')
    if args.disagreements:
        print('\n#### Disagreements at each estimator\'s best threshold\n')
        print('| estimator | pano | stratum | SfM tilt | verdict | est tilt |\n|---|---|---|---|---|---|')
        for n in names:
            pos = [est[n].get(p) for p in ids if verdict[p] == 'tilted']
            neg = [est[n].get(p) for p in ids if verdict[p] == 'fine']
            t, _ = best_threshold(pos, neg)
            for p in ids:
                x = est[n].get(p)
                called = x is not None and x > t
                if (verdict[p] == 'tilted' and not called) or (verdict[p] == 'fine' and called):
                    print(f'| {n} | {p} | {sel[p]["stratum"]} | {float(sel[p]["sfm_tilt_deg"]):.1f} | '
                          f'{verdict[p]} | ' + ('-' if x is None else f'{x:.1f}') + ' |')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    for name in ('synthetic', 'laurens', 'estimate'):
        p = sub.add_parser(name)
        p.add_argument('--panos', required=True, help='directory of pano/<id>.js (or .jpg) equirects')
        p.add_argument('--out', required=True)
        p.add_argument('--estimators', default='lines,geocalib')
        p.add_argument('--passes', type=int, default=2, choices=(1, 2))
        if name != 'estimate':
            p.add_argument('--results', required=True, help='results.jsonl holding the SfM poses')
        if name == 'synthetic':
            p.add_argument('--shard', default='0/1', help='k/n, k from 0: only every n-th pano from the k-th, '
                           'to run several processes in parallel; concatenate the CSVs for report')
    p = sub.add_parser('report')
    p.add_argument('csv', nargs='+')
    p = sub.add_parser('pair-sheet', help='2AFC page: original vs levelled, per pano')
    p.add_argument('--panos', required=True, help='directory of pano/<id>.js (or .jpg) equirects')
    p.add_argument('--estimates', required=True, help='an `estimate` CSV')
    p.add_argument('--estimator', default='geocalib')
    p.add_argument('--out', required=True, help='output directory outside the repo (page, img/, pair_mapping.csv)')
    p.add_argument('--sheet-modules', help='directory holding review_sheet.py and tilt_review_sheet.py '
                   '(default: scripts/ here)')
    p = sub.add_parser('score-sheet', help='estimates vs a rater\'s fine/tilted verdicts on the tilt sheet')
    p.add_argument('--estimates', required=True, help='an `estimate` CSV')
    p.add_argument('--verdicts', required=True, help='the sheet\'s exported verdicts JSON')
    p.add_argument('--selection', required=True, help='the sheet\'s selection.csv (strata, SfM tilt)')
    p.add_argument('--flag', action='append', help='a pano id to flag (e.g. exposed before rating); repeatable')
    p.add_argument('--reference-sequence', help='flag every card in this Mapillary sequence')
    p.add_argument('--threshold', type=float, action='append', help='also count calls at this threshold; '
                   'repeatable (the committed estimates\' plateau midpoint is 8.29)')
    p.add_argument('--disagreements', action='store_true', help='also list each disagreement per card')
    args = ap.parse_args(argv)
    {'synthetic': cmd_synthetic, 'laurens': cmd_laurens, 'estimate': cmd_estimate,
     'report': cmd_report, 'pair-sheet': cmd_pair_sheet, 'score-sheet': cmd_score_sheet}[args.cmd](args)


if __name__ == '__main__':
    main()
