"""Front or back of a vehicle from its camera crop (Orient Anything), for standing tracks.

A parked vehicle has no motion to tell its front, and a truck's LiDAR shape does not either. The camera does:
Orient Anything (Wang et al., "Orient Anything: Learning Robust Object Orientation Estimation from Rendering 3D
Models", ICML 2025, arXiv 2412.18605; code and weights CC-BY-4.0, github.com/SpatialVision/Orient-Anything,
huggingface.co/Viglong/Orient-Anything) predicts an object's azimuth from a crop of it. This module holds the
small crop variant (``cropsmallEx03``: DINOv2 ViT-S/14 + an MLP head) written again in plain PyTorch with the
original tensor names, so the checkpoint loads without ``transformers``.

The azimuth bins are the object's heading relative to the camera ray: on nuScenes GT crops, bin a means an
allocentric angle of a - 180 degrees (front/back right for 93 % of trucks and 75 % of cars per crop; see
docs/TRACKING.md, section 17). ``p_front`` is the probability mass of the bins within 90 degrees of the box's own
heading: above 0.5 the box faces the way the image says.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

WEIGHTS_NAME = "orient_anything_small_crop.pt"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_N_AZ, _N_OUT = 360, 722  # azimuth 360, polar 180, rotation 180, confidence 2
_BIN_ALLOC = np.radians(np.arange(_N_AZ, dtype=np.float64)) - math.pi


def resolve_orient_weights(project_root: Path | str) -> Optional[Path]:
    p = Path(project_root).expanduser().resolve() / "weights" / WEIGHTS_NAME
    return p if p.is_file() else None


def _build_model():
    import torch
    import torch.nn.functional as F
    from torch import nn

    class _Attn(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.heads = heads
            self.query, self.key, self.value = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)

        def forward(self, x):
            B, N, D = x.shape
            q, k, v = (m(x).view(B, N, self.heads, D // self.heads).transpose(1, 2)
                       for m in (self.query, self.key, self.value))
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)

    class _AttnBlock(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.attention = _Attn(d, heads)
            self.output = nn.Module()
            self.output.dense = nn.Linear(d, d)

        def forward(self, x):
            return self.output.dense(self.attention(x))

    class _Scale(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.lambda1 = nn.Parameter(torch.ones(d))

        def forward(self, x):
            return x * self.lambda1

    class _Mlp(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class _Layer(nn.Module):
        def __init__(self, d: int, heads: int) -> None:
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
            self.attention = _AttnBlock(d, heads)
            self.layer_scale1, self.layer_scale2 = _Scale(d), _Scale(d)
            self.mlp = _Mlp(d)

        def forward(self, x):
            x = x + self.layer_scale1(self.attention(self.norm1(x)))
            return x + self.layer_scale2(self.mlp(self.norm2(x)))

    class _Dino(nn.Module):
        def __init__(self, d: int = 384, depth: int = 12, heads: int = 6, patch: int = 14, n_pos: int = 1370):
            super().__init__()
            self.patch = patch
            self.embeddings = nn.Module()
            self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, d))
            self.embeddings.mask_token = nn.Parameter(torch.zeros(1, d))
            self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, n_pos, d))
            self.embeddings.patch_embeddings = nn.Module()
            self.embeddings.patch_embeddings.projection = nn.Conv2d(3, d, patch, patch)
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList([_Layer(d, heads) for _ in range(depth)])
            self.layernorm = nn.LayerNorm(d, eps=1e-6)

        def _pos(self, n_patches: int, H: int, W: int):
            pos = self.embeddings.position_embeddings
            n_pos = pos.shape[1] - 1
            if n_patches == n_pos and H == W:
                return pos
            s = int(math.sqrt(n_pos))
            h0, w0 = H // self.patch + 0.1, W // self.patch + 0.1
            pp = pos[:, 1:].reshape(1, s, s, -1).permute(0, 3, 1, 2)
            pp = F.interpolate(pp, scale_factor=(h0 / s, w0 / s), mode="bicubic", align_corners=False)
            return torch.cat([pos[:, :1], pp.permute(0, 2, 3, 1).reshape(1, -1, pos.shape[-1])], dim=1)

        def forward(self, px):
            _B, _C, H, W = px.shape
            x = self.embeddings.patch_embeddings.projection(px).flatten(2).transpose(1, 2)
            x = torch.cat([self.embeddings.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
            x = x + self._pos(x.shape[1] - 1, H, W)
            for layer in self.encoder.layer:
                x = layer(x)
            return self.layernorm(x)[:, 0]

    class OrientAnythingSmall(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dinov2 = _Dino()
            self.down_sampler = nn.Module()
            self.down_sampler.net1 = nn.Sequential(nn.Linear(384, _N_OUT), nn.BatchNorm1d(_N_OUT), nn.ReLU())
            self.down_sampler.net2 = nn.Sequential(nn.Linear(_N_OUT, _N_OUT), nn.BatchNorm1d(_N_OUT))

        def forward(self, px):
            return self.down_sampler.net2(self.down_sampler.net1(self.dinov2(px)))

    return OrientAnythingSmall()


def preprocess(img_rgb: np.ndarray) -> np.ndarray:
    """DINOv2 image processor: shortest edge 256 (bicubic), centre crop 224, ImageNet normalisation -> 3x224x224."""
    h, w = img_rgb.shape[:2]
    s = 256.0 / min(w, h)
    nw, nh = max(224, round(w * s)), max(224, round(h * s))
    im = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    l, t = (nw - 224) // 2, (nh - 224) // 2
    a = (im[t:t + 224, l:l + 224].astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def _box_corners(b: Sequence[float]) -> np.ndarray:
    cx, cy, cz, l, w, h, yaw = (float(v) for v in b[:7])
    xs = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2
    ys = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    zs = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * h / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([cx + c * xs - s * ys, cy + s * xs + c * ys, cz + zs], 1)


def best_view(box7: Sequence[float], calib) -> Optional[Tuple[str, Tuple[float, float, float, float], float, float]]:
    """Camera that sees most of the box: (name, image box x0 y0 x1 y1 unclipped, visible fraction, allocentric
    angle = box heading relative to the camera ray, in the camera's x-z plane)."""
    best = None
    C = _box_corners(box7)
    for name, cam in calib.cameras.items():
        T = np.asarray(cam.T_lidar_to_cam, dtype=np.float64)
        pc = C @ T[:3, :3].T + T[:3, 3]
        if np.any(pc[:, 2] < 0.5):
            continue
        uv = pc @ np.asarray(cam.K, dtype=np.float64).T
        uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = uv.min(0)
        x1, y1 = uv.max(0)
        cx0, cy0, cx1, cy1 = max(x0, 0.0), max(y0, 0.0), min(x1, float(cam.width)), min(y1, float(cam.height))
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        vis = (cx1 - cx0) * (cy1 - cy0) / max((x1 - x0) * (y1 - y0), 1e-6)
        if best is None or vis > best[2]:
            ctr = T[:3, :3] @ np.asarray(box7[:3], dtype=np.float64) + T[:3, 3]
            d = T[:3, :3] @ np.array([math.cos(float(box7[6])), math.sin(float(box7[6])), 0.0])
            alloc = math.atan2(d[0], d[2]) - math.atan2(ctr[0], ctr[2])
            best = (name, (float(x0), float(y0), float(x1), float(y1)), float(vis), alloc)
    return best


def p_front_from_probs(probs: np.ndarray, alloc: float) -> float:
    """Mass of the azimuth bins within 90 degrees of the box heading (allocentric ``alloc``)."""
    return float(np.asarray(probs)[np.cos(_BIN_ALLOC - alloc) > 0].sum())


class OrientAnythingVoter:
    """Scores boxes: probability that each box's heading is the vehicle's front, from its best camera crop."""

    def __init__(self, weights: Path | str, device: Optional[str] = None, *, min_px: float = 16.0,
                 min_vis: float = 0.5, pad_frac: float = 0.08, batch: int = 32) -> None:
        import torch

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = _build_model()
        model.load_state_dict(torch.load(str(weights), map_location="cpu", weights_only=True), strict=True)
        self.model = model.eval().to(self.device)
        self.min_px, self.min_vis, self.pad_frac, self.batch = min_px, min_vis, pad_frac, batch

    def azimuth_probs(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        import torch

        if not crops_rgb:
            return np.zeros((0, _N_AZ), dtype=np.float32)
        out = []
        with torch.no_grad():
            for j in range(0, len(crops_rgb), self.batch):
                px = torch.from_numpy(np.stack([preprocess(c) for c in crops_rgb[j:j + self.batch]])).to(self.device)
                out.append(torch.softmax(self.model(px)[:, :_N_AZ].float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def p_front(
        self,
        requests: Sequence[Tuple[int, Sequence[float]]],
        calibs: Dict[int, object],
        get_image: Callable[[int, str], Optional[np.ndarray]],
    ) -> List[Optional[float]]:
        """``requests``: (frame, box7 in the frame's LiDAR frame). ``get_image(frame, cam)`` gives a BGR image.
        None where no camera sees enough of the box."""
        result: List[Optional[float]] = [None] * len(requests)
        crops, where = [], []
        order = sorted(range(len(requests)), key=lambda k: requests[k][0])
        for k in order:
            f, box7 = requests[k]
            calib = calibs.get(f)
            if calib is None:
                continue
            v = best_view(box7, calib)
            if v is None:
                continue
            name, (x0, y0, x1, y1), vis, alloc = v
            if vis < self.min_vis or min(x1 - x0, y1 - y0) < self.min_px:
                continue
            img = get_image(f, name)
            if img is None:
                continue
            mx, my = self.pad_frac * (x1 - x0), self.pad_frac * (y1 - y0)
            xa, ya = int(max(0, x0 - mx)), int(max(0, y0 - my))
            xb, yb = int(min(img.shape[1], x1 + mx)), int(min(img.shape[0], y1 + my))
            if xb - xa < 2 or yb - ya < 2:
                continue
            crops.append(cv2.cvtColor(img[ya:yb, xa:xb], cv2.COLOR_BGR2RGB))
            where.append((k, alloc))
        for (k, alloc), probs in zip(where, self.azimuth_probs(crops)):
            result[k] = p_front_from_probs(probs, alloc)
        return result


@lru_cache(maxsize=2)
def get_voter(weights: str, device: Optional[str] = None) -> OrientAnythingVoter:
    logger.info("Loading Orient Anything (small, crop) from %s", weights)
    return OrientAnythingVoter(weights, device)


def make_camera_vote(
    voter: object,
    calibs: Dict[int, object],
    get_image: Callable[[int, str], Optional[np.ndarray]],
) -> Callable[[Sequence[Tuple[int, Sequence[float]]]], List[Optional[float]]]:
    """The ``camera_vote`` callable of ``static_fill.orient_standing_tracks``."""
    return lambda requests: voter.p_front(requests, calibs, get_image)


def resolve_camera_heading_voter(
    project_root: Path | str,
    *,
    backend: str = "auto",
    explicit_weights: Optional[str] = None,
    device: Optional[str] = None,
) -> Optional[object]:
    """Load the preferred 2D camera heading voter.

    - ``backend="auto"`` (default): uses ``weights/heading_2d_letterbox.{onnx,pt}`` when present,
      otherwise falls back seamlessly to ``weights/orient_anything_small_crop.pt``.
    - ``backend="letterbox_2d"``: requires ``heading_2d_letterbox.{onnx,pt}`` (or ``explicit_weights``).
    - ``backend="orient_anything"``: forces legacy Orient Anything small-crop.
    """
    mode = (backend or "auto").strip().lower()
    if mode in ("auto", "letterbox_2d"):
        from app.modules.lidar_3d.heading_2d_model import (
            get_heading_2d_voter,
            resolve_heading_2d_weights,
        )

        h2d_path = resolve_heading_2d_weights(project_root, explicit=explicit_weights if mode == "letterbox_2d" else None)
        if h2d_path is not None:
            return get_heading_2d_voter(str(h2d_path), device=device)
        if mode == "letterbox_2d":
            logger.warning("Letterbox 2D heading weights not found; camera heading skipped")
            return None
    orient_path = resolve_orient_weights(project_root)
    if orient_path is None:
        logger.warning("Camera heading skipped: weights/orient_anything_small_crop.pt not found")
        return None
    return get_voter(str(orient_path), device=device)


def cached_image_getter(
    path_of: Callable[[int, str], Optional[Path | str]],
) -> Callable[[int, str], Optional[np.ndarray]]:
    """``get_image(frame, cam)`` reading ``path_of(frame, cam)`` with cv2, keeping the last image (the voter asks
    frame by frame, so one image is reused for every box of that frame and camera)."""
    last: Dict[str, object] = {"key": None, "img": None}

    def get_image(frame: int, cam: str) -> Optional[np.ndarray]:
        if last["key"] != (frame, cam):
            p = path_of(frame, cam)
            img = cv2.imread(str(p), cv2.IMREAD_COLOR) if p is not None else None
            last["key"], last["img"] = (frame, cam), (img if img is not None and img.size > 0 else None)
        return last["img"]  # type: ignore[return-value]

    return get_image
