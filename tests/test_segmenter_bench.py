"""segmenter_bench: the pre-registered class maps are total and land in Vistas id space."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import nosidewalk_zeroshot as nz  # noqa: E402
import segmenter_bench as sb  # noqa: E402


@pytest.mark.parametrize('map_name', sorted(sb.ARM_CLASS_MAP))
def test_every_map_is_total_and_valid(map_name):
    vistas = sb.load_vistas()
    labels = sb.ARMS[sb.map_arm(map_name)]['labels']
    lut = sb.build_lut(labels, sb.ARM_CLASS_MAP[map_name], vistas)
    assert lut.dtype == np.uint8 and lut[len(labels):].tolist() == [sb.unlabeled_id(vistas)] * (256 - len(labels))


def test_scorer_groups_exist_in_vistas():
    names = set(sb.load_vistas().values())
    for group in (nz.WALKWAY_CLASSES, nz.OCCLUDER_CLASSES, nz.CURB_CLASSES, nz.VEGETATION_OCCLUDER):
        assert set(group) <= names


def test_sidewalk_lands_on_vistas_sidewalk_and_paths_only_in_variant():
    vistas = sb.load_vistas()
    sidewalk = {v: k for k, v in vistas.items()}['Sidewalk']
    ade = sb.ARMS['eomt-dinov3-ade']['labels']
    primary = sb.build_lut(ade, sb.ARM_CLASS_MAP['eomt-dinov3-ade'], vistas)
    paths = sb.build_lut(ade, sb.ARM_CLASS_MAP['eomt-dinov3-ade-paths'], vistas)
    i_path, i_side = ade.index('path'), ade.index('sidewalk')
    assert primary[i_side] == sidewalk and paths[i_side] == sidewalk
    assert primary[i_path] == sb.unlabeled_id(vistas) and paths[i_path] == sidewalk
    cs = sb.build_lut(sb.CITYSCAPES, sb.CITYSCAPES_MAP, vistas)
    assert cs[sb.CITYSCAPES.index('sidewalk')] == sidewalk


def test_unlabeled_is_observed_not_walkway():
    """A band of all-UNLABELED pixels is observed ground with walkway share 0."""
    vistas = sb.vistas_id2label_with_unlabeled(sb.load_vistas())
    hist = [0] * (max(vistas) + 1)
    hist[max(vistas)] = 100
    s = nz.view_score(hist, vistas)
    assert s['observed'] and s['walk_share'] == 0.0


def test_non_total_map_refuses():
    with pytest.raises(ValueError):
        sb.build_lut(sb.CITYSCAPES, {'road': 'Road'}, sb.load_vistas())
