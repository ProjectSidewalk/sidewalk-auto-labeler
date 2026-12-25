"""The second CurbRamp detector: RampNet#107's DINOv3 seed 1, from a local checkpoint.

The released detector's network with a DINOv3-pretrained ConvNeXt-base backbone. Everything but
the weights is CurbRampDetector's: the 2048x4096 bilinear resize, ImageNet normalisation, fp32
forward, peak finder and storage floor. The frame is fixed at argmax placement and the
``exclude`` border, the rules its .35 cut-off was chosen under, so neither is a
parameter here.

The file is read once, hashed and loaded from the same bytes, as in detectors/crosswalk.py. An
unknown file always refuses, --allow-unknown-model-revision included: a cut-off belongs to one
weights file, so there is no threshold to read its records with. Nothing is fetched from any hub.

New Mapillary and Panoramax towns only: docs/dinov3-curb-ramp.md, which also has the licence.

Example::

    det = DinoV3CurbRampDetector(checkpoint='final_step_9378.pth')
    det.provenance['model_id']        # 'rampnet-dinov3@a0500c73a087'
    det.detect(pil_image)             # [(x, y, confidence), ...] down to 0.1
"""
from pathlib import Path

from detectors import DEFAULT_BORDER, DEFAULT_DECODE
from detectors.batching import DEFAULT_BATCH_WAIT_S
from detectors.checkpoints import provenance_for_checkpoint, sha256_hex
from detectors.crosswalk import load_state_dict_bytes
from detectors.curb_ramp import CurbRampDetector
from detectors.registry import CURB_RAMP_DINOV3


class DinoV3CurbRampDetector(CurbRampDetector):
    """Curb ramps in one equirectangular pano; see the module docstring."""

    LABEL_TYPE = CURB_RAMP_DINOV3

    def __init__(self, checkpoint, allow_unknown_revision=False, batch_size=1,
                 batch_wait_s=DEFAULT_BATCH_WAIT_S, inference_lock=None):
        self.checkpoint = Path(checkpoint)
        super().__init__(allow_unknown_revision=allow_unknown_revision, batch_size=batch_size,
                         batch_wait_s=batch_wait_s, decode=DEFAULT_DECODE, border=DEFAULT_BORDER,
                         inference_lock=inference_lock)

    def _load_model(self, allow_unknown_revision):
        from detectors.rampnet_keypoint import DINOV3_CONVNEXT_BASE, KeypointModel
        data = self.checkpoint.read_bytes()
        provenance = provenance_for_checkpoint(sha256_hex(data), allow_unknown_revision,
                                               label_type=CURB_RAMP_DINOV3)
        state_dict = load_state_dict_bytes(data)
        del data
        model = KeypointModel(pretrained_backbone=False, backbone_name=DINOV3_CONVNEXT_BASE)
        model.load_state_dict(state_dict, strict=True)
        return model, provenance
