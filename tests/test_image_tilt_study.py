"""image_tilt_study (#225): the line-lean fitting math on synthetic segments.

No OpenCV, no torch, no imagery: 3D lines are projected into the four 90-degree views by
hand, and the fit must recover the up vector they were built around.
"""
import math

import numpy as np

import image_tilt_study as its


def _project(points, yaw_deg, size=its.VIEW_PX):
    """Pixel coordinates of pano-frame points in the view at yaw_deg, or None if behind."""
    f = (size / 2) / math.tan(math.radians(its.VIEW_FOV_DEG) / 2)
    b = points @ its.view_matrix(yaw_deg)          # = (V.T @ p) row-wise
    if np.any(b[:, 2] <= 0.1):
        return None
    return np.stack([f * b[:, 0] / b[:, 2] + size / 2, f * b[:, 1] / b[:, 2] + size / 2], 1)


def _segments_for_lines(lines):
    """lines: list of (p0, p1) pano-frame points -> (normals, lengths, mids) over the four views."""
    normals, lengths, mids = [], [], []
    for yaw in its.VIEW_YAWS:
        segs = []
        for p0, p1 in lines:
            px = _project(np.array([p0, p1]), yaw)
            if px is None or np.any(px < 0) or np.any(px > its.VIEW_PX):
                continue
            segs.append(px.reshape(-1))
        if segs:
            n, ln, md = its.segment_normals(np.array(segs), yaw)
            normals.append(n)
            lengths.append(ln)
            mids.append(md)
    return np.vstack(normals), np.concatenate(lengths), np.vstack(mids)


def _scene(up, n_poles=24, road_dir=None, n_road=0, seed=0):
    """Poles (segments along `up`) around the camera, plus road-parallel ground lines."""
    rng = np.random.default_rng(seed)
    up = its.unit(up)
    e1 = its.unit(np.cross(up, [0.3, 0.1, 1.0]))
    e2 = np.cross(up, e1)
    lines = []
    for k in range(n_poles):
        a = 2 * math.pi * k / n_poles + rng.uniform(-0.1, 0.1)
        base = 8.0 * (math.cos(a) * e1 + math.sin(a) * e2) - 2.5 * up
        lines.append((base, base + rng.uniform(4, 7) * up))
    if n_road:
        r = its.unit(road_dir - np.dot(road_dir, up) * up)
        side = np.cross(up, r)
        for k in range(n_road):
            off = (k % 4 - 1.5) * 2.0
            for s in (1.0, -1.0):
                p0 = s * 4.0 * r + off * side - 2.5 * up
                lines.append((p0, p0 + s * rng.uniform(6, 30) * r))
    return lines


def test_tilt_and_direction_round_trip():
    for tilt, d in [(0.0, 0.0), (3.0, 45.0), (20.0, 200.0), (89.0, 359.0)]:
        t2, d2 = its.tilt_and_direction(its.up_from_tilt(tilt, d))
        assert abs(t2 - tilt) < 1e-9
        assert tilt == 0.0 or its.dir_diff_deg(d2, d) < 1e-9


def test_fit_recovers_up_from_vertical_segments():
    for tilt, d in [(0.0, 0.0), (4.0, 90.0), (12.0, 300.0)]:
        up = its.up_from_tilt(tilt, d)
        n, w, mids = _segments_for_lines(_scene(up))
        r = its.fit_up(n, w, mids)
        assert r is not None
        assert float(its.angle_deg(r['up'], up)) < 0.05
        assert r['n_support'] >= its.MIN_SUPPORT


def test_pole_gate_and_prior_beat_heavier_road_lines():
    """Road-parallel lines outweigh the poles, but their vanishing point is not up."""
    up = its.up_from_tilt(6.0, 120.0)
    lines = _scene(up, n_poles=12, road_dir=np.array([0.0, 0.0, 1.0]), n_road=16)
    n, w, mids = _segments_for_lines(lines)
    r = its.fit_up(n, w, mids)
    assert r is not None and float(its.angle_deg(r['up'], up)) < 0.1


def test_combine_ups_drops_an_outlier_view():
    ups = [its.up_from_tilt(5.0, 90.0)] * 3 + [its.up_from_tilt(40.0, 0.0)]
    up, sigma, n_used = its.combine_ups(ups, [1.0, 1.0, 1.0, 1.0])
    assert n_used == 3
    assert abs(its.tilt_and_direction(up)[0] - 5.0) < 1e-9
