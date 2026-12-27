"""Which pano-store JPEGs are not the whole panorama (#238). Stdlib only, Python 3.9.

Some files in the Project Sidewalk pano store are 2:1 and open cleanly, but hold another
frame than the pano they are named after, so every normalized (x, y) read off one points at
the wrong part of the street: a 13312x6656 file of a 16384x8192 pano is the top-left 26x13 of
its 32x16 tile grid, and a 16384x8192 file of a 13312x6656 pano has black filler right and
below. A script that opens a store file compares its size with the one recorded for the pano
here, never uses a WRONG_FRAME file, and reports how many it refused; the ones that print
`frame_counts_text` also say how many files they used that the size could not check
(detect_from_store, build_crosswalk_gate and provenance_gate do not). Not every reader calls
this yet: ns_stretch_render, ns_teacher_render and nosidewalk_claude_columbus compare sizes
themselves.

The width rule (the recorded width times a power of two) is the one proposed for serving,
`frame_problem` in sidewalk-ai-api (PR 37 there, not merged when this was written). The shape
rule differs: that one wants 2:1, this one the recorded shape, and this one has no minimum size.

What the size cannot tell: a small copy made FROM a cut-off file, or a full-size file that is
damaged inside.
"""
import math
from collections import Counter

WHOLE = 'whole'                    # the recorded size
UNVERIFIED = 'unverified'          # used, and counted: no recorded size, or a resized copy
WRONG_FRAME = 'wrong_frame'        # never used

MAX_ASPECT_ERROR = 0.01
# A narrower file is somebody's resized copy (4096 px, whatever the pano's own width), so its
# width says nothing.
MIN_NATIVE_WIDTH = 5000
# Recorded sizes at which the 2026-12 censuses found wrong-frame files.
SEEN_RECORDED_SIZES = {(16384, 8192), (13312, 6656), (3328, 1664)}


def _size(size):
    """(width, height) as ints, or None unless both are positive finite numbers (or their text)."""
    try:
        w, h = (float(v) for v in size)
    except (TypeError, ValueError):
        return None
    return (int(w), int(h)) if 1 <= w < math.inf and 1 <= h < math.inf else None


def frame_status(native, recorded):
    """WHOLE, UNVERIFIED or WRONG_FRAME for a file of size `native` (width, height) of a pano
    recorded at `recorded`. Either may be None or hold None, NaN or text.

    Street View serves a pano in halvings of its full size, so a file of the right pano is the
    recorded width times a power of two. The mix-ups, 13:16, never are.

    Example:
        >>> frame_status((13312, 6656), (16384, 8192)), frame_status((13312, 6656), (13312, 6656))
        ('wrong_frame', 'whole')
        >>> frame_status((8192, 4096), (16384, 8192)), frame_status((13312, 6656), None)
        ('unverified', 'unverified')
    """
    native, recorded = _size(native), _size(recorded)
    if native is None or recorded is None:
        return UNVERIFIED
    if native == recorded:
        return WHOLE
    if abs(native[0] / native[1] - recorded[0] / recorded[1]) >= MAX_ASPECT_ERROR:
        return WRONG_FRAME
    if native[0] >= MIN_NATIVE_WIDTH:
        halvings = math.log2(recorded[0] / native[0])
        if abs(halvings - round(halvings)) > 0.01:
            return WRONG_FRAME
    return UNVERIFIED


def is_wrong_frame(native, recorded):
    """Whether a store JPEG of size `native` is known not to be the whole panorama of a pano
    recorded at `recorded` (either may hold None: then it is not known).

    Example:
        >>> is_wrong_frame((13312, 6656), (16384, 8192)), is_wrong_frame((13312, 6656), (13312, 6656))
        (True, False)
    """
    return frame_status(native, recorded) == WRONG_FRAME


def wrong_frame_text(native, recorded):
    """The reason a file was refused, for a log or a report.

    Example:
        >>> wrong_frame_text((13312, 6656), (16384, 8192))
        'not the whole panorama: the file is 13312x6656, the pano 16384x8192'
    """
    (nw, nh), (rw, rh) = _size(native), _size(recorded)
    return f'not the whole panorama: the file is {nw}x{nh}, the pano {rw}x{rh}'


def frame_counts_text(statuses):
    """What a reader prints about the files it opened, zeros included, from their statuses.

    Example:
        >>> frame_counts_text([WHOLE, WRONG_FRAME, WHOLE])
        '1 refused (not the whole panorama), 0 of the 2 used not checkable by size'
    """
    n = Counter(statuses)
    return (f'{n[WRONG_FRAME]} refused (not the whole panorama), {n[UNVERIFIED]} of the '
            f'{n[WHOLE] + n[UNVERIFIED]} used not checkable by size')


def can_be_wrong_frame(recorded):
    """Whether wrong-frame store files have been seen for panos recorded at this size.

    Example:
        >>> can_be_wrong_frame((16384, 8192)), can_be_wrong_frame((5760, 2880))
        (True, False)
    """
    return _size(recorded) in SEEN_RECORDED_SIZES
