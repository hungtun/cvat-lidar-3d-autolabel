"""Letterbox 2D Vehicle/Two-Wheeler Heading Estimator (ONNX CPU & PyTorch).

Drop-in automotive upgrade for ``heading_camera.OrientAnythingVoter`` targeting the #1 remaining
orientation failure mode on nuScenes (static 180-degree flips on parked cars and motorcycles):
- Uses **aspect-preserving letterbox resize** (longest edge -> 160 px + neutral gray pad) instead
  of DINOv2's 224x224 center-crop so front bumpers, taillights, and motorcycle handlebars are never
  clipped away.
- Predicts a **36-bin allocentric azimuth distribution** (10-deg bins over ``[-pi, pi)``) plus an
  auxiliary unit vector ``(sin(alloc), cos(alloc))`` in the exact camera-ray convention of
  :func:`app.modules.lidar_3d.heading_camera.best_view`.
- Exports to a compact ONNX graph (single input ``px: (B, 3, 160, 160)`` -> ``bin_logits (B, 36)``,
  ``sin_cos (B, 2)``) running in ~1.5-3 ms/crop on CPU ``onnxruntime`` inside Docker.
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.heading_camera import best_view
from app.modules.lidar_3d.nuscenes_profile import wrap_angle

logger = logging.getLogger(__name__)

WEIGHTS_ONNX_NAME = "heading_2d_letterbox.onnx"
WEIGHTS_PT_NAME = "heading_2d_letterbox.pt"

INPUT_SIZE = 160
NUM_AZ_BINS = 36
AZ_BIN_RAD = 2.0 * math.pi / float(NUM_AZ_BINS)
# Bin centers covering [-pi, pi): center k = -pi + (k + 0.5) * 10 deg
AZ_BIN_CENTERS = np.linspace(-math.pi + 0.5 * AZ_BIN_RAD, math.pi - 0.5 * AZ_BIN_RAD, NUM_AZ_BINS, dtype=np.float64)

_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

HEADING_2D_CLASSES = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "motorcycle",
    "bicycle",
)
HEADING_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(HEADING_2D_CLASSES)}
# Classes of a model that also reads pedestrians and the object's size (``with_size``). New classes go at the end, so
# the index of the first seven never changes.
HEADING_SIZE_CLASSES = HEADING_2D_CLASSES + ("pedestrian",)
HEADING_SIZE_CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(HEADING_SIZE_CLASSES)}


def resolve_heading_2d_weights(project_root: Path | str, explicit: Optional[str] = None) -> Optional[Path]:
    """Locate ``heading_2d_letterbox.onnx`` (preferred for CPU) or ``.pt``."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_absolute():
            p = Path(project_root).expanduser().resolve() / p
        return p if p.is_file() else None
    wdir = Path(project_root).expanduser().resolve() / "weights"
    for subdir in (wdir, wdir / "clean_1212"):
        for name in (WEIGHTS_ONNX_NAME, WEIGHTS_PT_NAME):
            cand = subdir / name
            if cand.is_file():
                return cand
    return None


def letterbox_rgb(img_rgb: np.ndarray, size: int = INPUT_SIZE, pad_value: int = 114) -> np.ndarray:
    """Aspect-ratio-preserving square letterbox crop (never chops off front/rear of long vehicles)."""
    h, w = img_rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.full((size, size, 3), pad_value, dtype=np.uint8)
    scale = float(size) / float(max(h, w))
    nw = max(1, min(size, int(round(w * scale))))
    nh = max(1, min(size, int(round(h * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=interp)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas


def preprocess_letterbox(img_rgb: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray:
    """Letterbox RGB crop + ImageNet normalization -> contiguous ``(3, size, size)`` float32."""
    sq = letterbox_rgb(img_rgb, size=size)
    arr = (sq.astype(np.float32) / 255.0 - _MEAN) / _STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def von_mises_soft_target(alloc_rad: float, kappa: float = 12.0) -> np.ndarray:
    """Smooth circular target distribution over the 36 azimuth bins centered at ``alloc_rad``."""
    a = wrap_angle(float(alloc_rad))
    logits = kappa * np.cos(AZ_BIN_CENTERS - a)
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= max(float(probs.sum()), 1e-12)
    return probs.astype(np.float32)


def p_front_from_letterbox_probs(probs: np.ndarray, alloc: float) -> float:
    """Probability mass of the 36 azimuth bins within 90 degrees of the box heading ``alloc``."""
    p = np.asarray(probs, dtype=np.float64)
    return float(p[np.cos(AZ_BIN_CENTERS - float(alloc)) > 0.0].sum())


def alloc_from_letterbox_outputs(probs: np.ndarray, sin_cos: Optional[np.ndarray] = None) -> np.ndarray:
    """Decode expected allocentric angle ``(B,)`` in ``[-pi, pi)`` from bin probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    sin_e = p @ np.sin(AZ_BIN_CENTERS)
    cos_e = p @ np.cos(AZ_BIN_CENTERS)
    if sin_cos is not None:
        sc = np.asarray(sin_cos, dtype=np.float64)
        sin_e = 0.7 * sin_e + 0.3 * sc[:, 0]
        cos_e = 0.7 * cos_e + 0.3 * sc[:, 1]
    return np.arctan2(sin_e, cos_e)


# ---------------------------------------------------------------------------
# PyTorch Model Definition + Loss + ONNX Export
# ---------------------------------------------------------------------------

def build_heading_2d_torch(
    backbone: str = "mobilenet_v3_large",
    *,
    pretrained: bool = False,
    num_aux_classes: int = len(HEADING_2D_CLASSES),
    with_size: bool = False,
):
    """Build lightweight 2D letterbox heading estimator (ONNX-exportable, zero custom ops).

    Supported backbones: ``mobilenet_v3_large`` (default, ~16 MB ONNX, fastest CPU),
    ``resnet18``, ``resnet34``, ``convnext_tiny``.

    ``with_size`` adds a third output ``size_res (B, num_aux_classes, 3)``: log(L, W, H) minus the log of the class
    prior, one row per class (the caller knows the class and the priors). A crop shows what kind of car it is, which
    a handful of LiDAR points does not.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    bb = backbone.strip().lower()
    if bb == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        net = models.mobilenet_v3_large(weights=weights)
        feat_dim = net.classifier[0].in_features
        encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1))
    elif bb == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        net = models.resnet18(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        encoder = net
    elif bb == "resnet34":
        weights = models.ResNet34_Weights.DEFAULT if pretrained else None
        net = models.resnet34(weights=weights)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        encoder = net
    elif bb == "convnext_tiny":
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = models.convnext_tiny(weights=weights)
        feat_dim = net.classifier[2].in_features
        encoder = nn.Sequential(net.features, net.avgpool, nn.Flatten(1), nn.LayerNorm(feat_dim))
    else:
        raise ValueError(f"Unsupported heading_2d backbone: {backbone!r}")

    class LetterboxHeading2DNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_name = bb
            self.encoder = encoder
            self.head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.15),
            )
            self.fc_bins = nn.Linear(256, NUM_AZ_BINS)
            self.fc_sincos = nn.Linear(256, 2)
            # Auxiliary class head used only during training to sharpen motorcycle/car/truck features
            self.fc_aux_cls = nn.Linear(256, num_aux_classes)
            self.num_classes = num_aux_classes
            self.with_size = bool(with_size)
            if self.with_size:
                self.fc_size = nn.Linear(256, num_aux_classes * 3)
                nn.init.zeros_(self.fc_size.weight)  # start at the class prior
                nn.init.zeros_(self.fc_size.bias)

        def size_res(self, h: torch.Tensor) -> torch.Tensor:
            return self.fc_size(h).reshape(-1, self.num_classes, 3)

        def forward_train(self, px: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            h = self.head(self.encoder(px))
            bin_logits = self.fc_bins(h)
            sin_cos = F.normalize(self.fc_sincos(h), p=2, dim=-1, eps=1e-6)
            aux_cls = self.fc_aux_cls(h)
            if self.with_size:
                return bin_logits, sin_cos, aux_cls, self.size_res(h)
            return bin_logits, sin_cos, aux_cls

        def forward(self, px: torch.Tensor) -> Tuple[torch.Tensor, ...]:
            """Inference/ONNX forward: ``px (B,3,160,160) -> (bin_logits (B,36), sin_cos (B,2))``."""
            h = self.head(self.encoder(px))
            bin_logits = self.fc_bins(h)
            sin_cos = F.normalize(self.fc_sincos(h), p=2, dim=-1, eps=1e-6)
            if self.with_size:
                return bin_logits, sin_cos, self.size_res(h)
            return bin_logits, sin_cos

    return LetterboxHeading2DNet()


def compute_heading_2d_loss(
    bin_logits,
    sin_cos,
    aux_cls_logits,
    *,
    soft_targets,
    gt_alloc_rad,
    gt_cls_idx,
) -> Tuple[object, Dict[str, float]]:
    """Circular KL/CE + Cosine angular loss + Auxiliary class regularizer."""
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(bin_logits, dim=-1)
    l_bins = -(soft_targets * log_probs).sum(dim=-1).mean()

    gt_sc = torch.stack([torch.sin(gt_alloc_rad), torch.cos(gt_alloc_rad)], dim=-1)
    cos_sim = (sin_cos * gt_sc).sum(dim=-1)
    l_cos = (1.0 - cos_sim).mean()

    valid_cls = gt_cls_idx >= 0
    if bool(valid_cls.any()):
        l_aux = F.cross_entropy(aux_cls_logits[valid_cls], gt_cls_idx[valid_cls])
    else:
        l_aux = torch.zeros((), device=bin_logits.device, dtype=bin_logits.dtype)

    total = 1.0 * l_bins + 1.5 * l_cos + 0.15 * l_aux
    return total, {
        "total": float(total.detach().item()),
        "bins": float(l_bins.detach().item()),
        "cos": float(l_cos.detach().item()),
        "aux": float(l_aux.detach().item()),
    }


def compute_size_res_loss(size_res, gt_size_res, gt_cls_idx):
    """Smooth L1 on the log-size residual of each crop's own class (beta 0.05 = the guideline's 5 % for vehicles)."""
    import torch
    import torch.nn.functional as F

    own = size_res[torch.arange(len(gt_cls_idx), device=size_res.device), gt_cls_idx]
    return F.smooth_l1_loss(own, gt_size_res, beta=0.05)


def export_heading_2d_onnx(
    model,
    out_path: Path | str,
    *,
    size: int = INPUT_SIZE,
    opset: int = 17,
) -> Path:
    """Export ``LetterboxHeading2DNet`` to ONNX with dynamic batch size and verify ORT parity."""
    import torch

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy = torch.randn(2, 3, size, size, dtype=torch.float32)

    with torch.no_grad():
        ref_outs = [t.numpy() for t in model_cpu(dummy)]

    out_names = ["bin_logits", "sin_cos"] + (["size_res"] if len(ref_outs) > 2 else [])
    export_kw = dict(
        input_names=["px"],
        output_names=out_names,
        dynamic_axes={name: {0: "batch"} for name in ["px", *out_names]},
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model_cpu, (dummy,), str(out), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy,), str(out), **export_kw)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"px": dummy.numpy()})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_outs, ort_outs))
    if max_diff > 1e-3:
        raise RuntimeError(f"LetterboxHeading2DNet ONNX parity check failed: max_diff={max_diff:.6f}")
    logger.info("Exported LetterboxHeading2DNet ONNX -> %s (max ORT diff=%.2e)", out, max_diff)
    return out


# ---------------------------------------------------------------------------
# Drop-in Camera Voter (ONNX Runtime CPU / PyTorch)
# ---------------------------------------------------------------------------

class LetterboxHeading2DVoter:
    """Drop-in replacement for ``OrientAnythingVoter`` implementing the exact ``p_front`` interface."""

    def __init__(
        self,
        weights: Path | str,
        device: Optional[str] = None,
        *,
        min_px: float = 14.0,
        min_vis: float = 0.45,
        pad_frac: float = 0.10,
        batch: int = 64,
        input_size: int = INPUT_SIZE,
    ) -> None:
        self.weights_path = Path(weights)
        self.backend = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "torch"
        self.min_px, self.min_vis, self.pad_frac = min_px, min_vis, pad_frac
        self.batch, self.input_size = batch, input_size
        self._ort_sess = None
        self._torch_model = None
        self._device = device or "cpu"

        if self.backend == "onnx":
            import os
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            omp = os.environ.get("OMP_NUM_THREADS")
            if omp and omp.isdigit() and int(omp) > 0:
                opts.intra_op_num_threads = int(omp)
                opts.inter_op_num_threads = 1
            providers = ["CPUExecutionProvider"]
            if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._ort_sess = ort.InferenceSession(str(self.weights_path), sess_options=opts, providers=providers)
        else:
            import torch

            self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=True)
            bb = str(ckpt.get("backbone", "mobilenet_v3_large")) if isinstance(ckpt, dict) else "mobilenet_v3_large"
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model = build_heading_2d_torch(
                backbone=bb,
                pretrained=False,
                num_aux_classes=int(sd["fc_aux_cls.weight"].shape[0]),
                with_size="fc_size.weight" in sd,
            )
            model.load_state_dict(sd, strict=True)
            self._torch_model = model.eval().to(self._device)

    def azimuth_probs(self, crops_rgb: List[np.ndarray]) -> np.ndarray:
        if not crops_rgb:
            return np.zeros((0, NUM_AZ_BINS), dtype=np.float32)
        out: List[np.ndarray] = []
        for j in range(0, len(crops_rgb), self.batch):
            px_np = np.stack([preprocess_letterbox(c, self.input_size) for c in crops_rgb[j:j + self.batch]])
            if self.backend == "onnx":
                bin_logits = self._ort_sess.run(["bin_logits"], {"px": px_np})[0]
            else:
                import torch

                with torch.no_grad():
                    bl = self._torch_model(torch.from_numpy(px_np).to(self._device))[0]
                    bin_logits = bl.detach().cpu().numpy()
            shifted = bin_logits - bin_logits.max(axis=-1, keepdims=True)
            probs = np.exp(shifted)
            probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
            out.append(probs.astype(np.float32))
        return np.concatenate(out, axis=0)

    def p_front(
        self,
        requests: Sequence[Tuple[int, Sequence[float]]],
        calibs: Dict[int, object],
        get_image: Callable[[int, str], Optional[np.ndarray]],
    ) -> List[Optional[float]]:
        """Score each ``(frame, box7_lidar)``: probability in ``[0, 1]`` that the box faces front."""
        result: List[Optional[float]] = [None] * len(requests)
        crops: List[np.ndarray] = []
        where: List[Tuple[int, float]] = []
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
            result[k] = p_front_from_letterbox_probs(probs, alloc)
        return result


@lru_cache(maxsize=2)
def get_heading_2d_voter(weights: str, device: Optional[str] = None) -> LetterboxHeading2DVoter:
    logger.info("Loading LetterboxHeading2DVoter from %s", weights)
    return LetterboxHeading2DVoter(weights, device=device)
