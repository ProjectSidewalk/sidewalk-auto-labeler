"""Which pano-store JPEGs are not the whole panorama (#238). Stdlib only.

Some files in the Project Sidewalk pano store are 2:1 and open cleanly, but hold another
frame than the pano they are named after, so every normalized (x, y) read off one points at
the wrong part of the street. The size alone tells, for the pairs below. What it cannot tell:
a small copy made FROM such a file, or a full-size file that is damaged inside.
"""

# (native size of the file, size recorded for the pano): the top-left 26x13 of a 32x16 tile
# grid, and the reverse, a smaller pano on a larger canvas with black filler right and below
# (32 of 32 such files in a 2026-12 census). Other size differences (a 4096 px copy) are
# whole panoramas.
WRONG_FRAME_SIZES = {((13312, 6656), (16384, 8192)), ((16384, 8192), (13312, 6656))}


def is_wrong_frame(native, recorded):
    """Whether a store JPEG of size `native` is known not to be the whole panorama of a pano
    recorded at `recorded` (either may hold None: then it is not known).

    Example:
        >>> is_wrong_frame((13312, 6656), (16384, 8192)), is_wrong_frame((13312, 6656), (13312, 6656))
        (True, False)
    """
    return (tuple(native), tuple(recorded)) in WRONG_FRAME_SIZES


def can_be_wrong_frame(recorded):
    """Whether a pano recorded at this size could have a wrong-frame store file at all.

    Example:
        >>> can_be_wrong_frame((16384, 8192)), can_be_wrong_frame((5760, 2880))
        (True, False)
    """
    return tuple(recorded) in {r for _, r in WRONG_FRAME_SIZES}
