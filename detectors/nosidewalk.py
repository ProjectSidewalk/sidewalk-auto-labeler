"""The NoSidewalk student: P(this side of the street has no sidewalk) for one lateral view (#220).

PROPOSAL, dry run only (``registry.DRY_RUN_ONLY``). Unlike CurbRamp and Crosswalk this model does not
find points in a panorama. It answers one question about one 90-degree view looking straight at a
street side, so it needs the street's direction, and one answer says nothing about where to put a label.
``nosidewalk_labels.py`` does that step for a whole run, and ``scripts/emit_nosidewalk.py`` is the
command. ``main.py --types NoSidewalk`` therefore refuses (``NoSidewalkDetector``).

Model: frozen DINOv3 ViT-L/16 features of the 1024 px view (a 16x16 pooled patch grid plus CLS), and
three small attention-pooled heads whose probabilities are averaged. Trained 2026-12-21 on Claude
Opus 5.6's answers for 1,793 Mapillary views (labels: none = 1, partial = 0.5, through = 0). The view geometry
and the head are copied from the training code (klone xwalk_push_1221/nosw_train: side.py ``view``,
probe2.py ``Head``, feats1024.py); changing any of them changes the scores.
"""
import hashlib
import io
import math
from pathlib import Path

import numpy as np

from detectors.checkpoints import provenance_for_checkpoint, sha256_hex

VIEW_PX, VIEW_FOV_DEG, VIEW_PITCH_DEG = 1024, 90.0, -30.0
VIEW_JPEG_QUALITY = 90          # training views went through one JPEG encode; so do these
# model.safetensors of facebook/dinov3-vitl16-pretrain-lvd1689m, the backbone the heads were fitted on.
BACKBONE_SHA256 = 'dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179'
_MEAN = np.array([.485, .456, .406], np.float32)
_STD = np.array([.229, .224, .225], np.float32)


SEGMENTER_REVISION = '4772b6bf101d91f2534c106dc524d906aeb3c68a'   # facebook/mask2former-swin-large-mapillary-vistas-semantic


class VistasSegmenter:
    """Mapillary Vistas class index per pixel of one ``lateral_view``, for ``nosidewalk_ground``."""

    def __init__(self, model_dir):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.proc = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(
            model_dir, local_files_only=True).to(self.device).eval()
        self.names = {int(k): v for k, v in self.net.config.id2label.items()}

    def __call__(self, view):
        from PIL import Image
        q = self.proc(images=[Image.fromarray(view)], return_tensors='pt', do_resize=False)
        with self.torch.inference_mode():
            o = self.net(pixel_values=q['pixel_values'].to(self.device), pixel_mask=q['pixel_mask'].to(self.device))
            s = self.torch.einsum('bqc,bqhw->bchw', o.class_queries_logits.softmax(-1)[..., :-1],
                                  o.masks_queries_logits.sigmoid())
            s = self.torch.nn.functional.interpolate(s, size=view.shape[:2], mode='bilinear', align_corners=False)
        return s[0].argmax(0).to(self.torch.uint8).cpu().numpy()


class NoSidewalkDetector:
    """The registry's entry for NoSidewalk. It exists to refuse a per-pano run with a useful message."""

    def __init__(self, *args, **kwargs):
        raise SystemExit('NoSidewalk is not a per-pano detector: it needs street geometry. Run '
                         'scripts/emit_nosidewalk.py on a finished run instead of main.py --types NoSidewalk.')


def lateral_view(equirect, yaw_deg):
    """The square pinhole view ``yaw_deg`` right of the panorama's centre column, pitched 30 degrees
    down, as a uint8 RGB array after one JPEG round trip. ``equirect`` is an H x 2H x 3 float array."""
    from PIL import Image
    h, w = equirect.shape[:2]
    f, p = VIEW_PX / 2 / math.tan(math.radians(VIEW_FOV_DEG / 2)), math.radians(VIEW_PITCH_DEG)
    gx, gy = np.meshgrid(np.arange(VIEW_PX) + .5, np.arange(VIEW_PX) + .5)
    x, y = gx - VIEW_PX / 2, VIEW_PX / 2 - gy
    fwd, up = f * math.cos(p) - y * math.sin(p), f * math.sin(p) + y * math.cos(p)
    u = ((.5 + (np.degrees(np.arctan2(x, fwd)) + yaw_deg) / 360) % 1) * w - .5
    v = np.clip((.5 - np.degrees(np.arctan2(up, np.hypot(x, fwd))) / 180) * h - .5, 0, h - 1.001)
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = (u - x0)[..., None], (v - y0)[..., None]
    a = equirect
    q = ((a[y0, x0 % w] * (1 - fx) + a[y0, (x0 + 1) % w] * fx) * (1 - fy)
         + (a[y0 + 1, x0 % w] * (1 - fx) + a[y0 + 1, (x0 + 1) % w] * fx) * fy)
    buf = io.BytesIO()
    Image.fromarray(q.round().astype(np.uint8)).save(buf, 'JPEG', quality=VIEW_JPEG_QUALITY)
    return np.asarray(Image.open(buf).convert('RGB'))


def build_head(tokens=257, d=1024, k=4, h=192):
    """One attention-pooled head: (batch, tokens, d) features -> (batch,) logits of 'no sidewalk'."""
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.n = nn.LayerNorm(d)
            self.p = nn.Linear(d, h)
            self.pos = nn.Parameter(torch.zeros(1, tokens, h))
            self.a = nn.Linear(h, k)
            self.o = nn.Sequential(nn.Dropout(.3), nn.Linear(h * k, 1))

        def forward(self, x):
            x = torch.nn.functional.gelu(self.p(self.n(x)) + self.pos)
            w = self.a(x).softmax(1)
            return self.o(torch.einsum('bnk,bnh->bkh', w, x).flatten(1))[:, 0]
    return Head()


def load_heads(path, allow_unknown=False):
    """(heads, provenance) from the checkpoint file: read once, hashed, and the same bytes loaded."""
    import torch
    data = Path(path).read_bytes()
    provenance = provenance_for_checkpoint(sha256_hex(data), allow_unknown, label_type='NoSidewalk')
    heads = []
    for state in torch.load(io.BytesIO(data), map_location='cpu', weights_only=True):
        head = build_head(tokens=state['pos'].shape[1])
        head.load_state_dict(state, strict=True)
        heads.append(head.eval())
    return heads, provenance


def score_tokens(heads, tokens):
    """Mean P(no sidewalk) of ``heads`` for a (batch, 257, 1024) tensor, CLS first."""
    import torch
    with torch.no_grad():
        return torch.stack([torch.sigmoid(h(tokens)) for h in heads]).mean(0).cpu().numpy()


class NoSidewalkStudent:
    """Backbone plus heads. ``score(views)`` takes ``lateral_view`` arrays, returns P(no sidewalk)."""

    def __init__(self, checkpoint, backbone_dir, allow_unknown=False, device=None):
        import torch
        from transformers import AutoModel
        with open(Path(backbone_dir) / 'model.safetensors', 'rb') as f:
            got = hashlib.file_digest(f, 'sha256').hexdigest()
        if got != BACKBONE_SHA256:
            raise SystemExit(f'{backbone_dir}: model.safetensors has sha256 {got}, not the backbone the '
                             f'heads were trained on ({BACKBONE_SHA256})')
        self.torch = torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        heads, self.provenance = load_heads(checkpoint, allow_unknown)
        self.heads = [h.to(self.device) for h in heads]
        # float32: these features are NaN in half precision.
        self.net = AutoModel.from_pretrained(backbone_dir, local_files_only=True).to(self.device).float().eval()

    def score(self, views):
        torch = self.torch
        x = np.stack([((v.astype(np.float32) / 255 - _MEAN) / _STD).transpose(2, 0, 1) for v in views])
        with torch.no_grad():
            h = self.net(pixel_values=torch.from_numpy(x).to(self.device)).last_hidden_state.float()
            if not torch.isfinite(h).all():
                raise RuntimeError('non-finite backbone features')
            side = VIEW_PX // 16
            patches = h[:, -side * side:].transpose(1, 2).reshape(len(views), -1, side, side)
            grid = torch.nn.functional.avg_pool2d(patches, 4).flatten(2).transpose(1, 2)
        return score_tokens(self.heads, torch.cat([h[:, :1], grid], 1))
