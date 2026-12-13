"""Lightweight Frustum-PointNet for N1-01B 2D-to-3D LiDAR box regression (ONNX CPU & PyTorch).

Directly upgrades the 2D-bbox -> LiDAR frustum -> 3D cuboid core of N1-01B without replacing the
frustum architecture with a heavy full-scene 3D detector:
- Takes ``N = 128`` points inside a 2D detection's camera frustum rotated into the canonical
  viewing-ray frame, fused with height-above-ground and YOLO26-seg 2D instance mask membership.
- Stage 1: 3D point-wise instance segmentation (separates target object from background, ground,
  and adjacent parked vehicles/motorcycles).
- Stage 2: Light T-Net predicting residual 3D center shift from the differentiable foreground centroid.
- Stage 3: Amodal 3D box estimator predicting final center, log-size residuals around nuScenes class
  priors, 12-bin hybrid heading (classification + residual), and predicted 3D IoU confidence.

Exports cleanly to a ~4-5 MB ONNX model (pure Conv1d/BN/ReLU/Linear/ReduceMax — zero custom CUDA ops)
running in ~15-40 ms/frame on CPU ``onnxruntime`` inside Docker ``cvat_autolabel``.

References:
- Qi et al., "Frustum PointNets for 3D Object Detection from RGB-D Data", CVPR 2018 (arXiv:1711.08488).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_DET_CLASSES,
    NuScenesCameraCalib,
    wrap_angle,
)

logger = logging.getLogger(__name__)

WEIGHTS_ONNX_NAME = "frustum_pointnet_lite.onnx"
WEIGHTS_PT_NAME = "frustum_pointnet_lite.pt"

NUM_FRUSTUM_POINTS = 128
NUM_POINT_FEATS = 8
NUM_CLASSES = len(NUSC_DET_CLASSES)
NUM_GLOBAL_FEATS = NUM_CLASSES + 4  # one_hot(10) + [conf, bw_norm, bh_norm, log_aspect]
NUM_HEADING_BINS = 12
HEADING_BIN_RAD = 2.0 * math.pi / float(NUM_HEADING_BINS)

CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(NUSC_DET_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {i: c for i, c in enumerate(NUSC_DET_CLASSES)}

# Canonical nuScenes median priors [l, w, h] matching nuscenes_pipeline.DEFAULT_CLASS_PRIORS.
DEFAULT_PRIOR_LWH = np.array(
    [
        [4.617, 1.979, 1.641],   # car
        [6.418, 2.339, 2.558],   # truck
        [10.909, 2.908, 3.374],  # bus
        [14.010, 2.330, 3.889],  # trailer
        [4.549, 2.525, 2.347],   # construction_vehicle
        [0.756, 0.677, 1.752],   # pedestrian
        [2.072, 0.715, 1.633],   # motorcycle
        [1.807, 0.646, 1.223],   # bicycle
        [0.455, 0.466, 0.734],   # traffic_cone
        [0.621, 2.073, 1.054],   # barrier
    ],
    dtype=np.float32,
)

CLASS_RANGE_LIMIT_M: Dict[str, float] = {
    "car": 55.0,
    "truck": 55.0,
    "bus": 55.0,
    "trailer": 55.0,
    "construction_vehicle": 55.0,
    "pedestrian": 45.0,
    "motorcycle": 45.0,
    "bicycle": 45.0,
    "traffic_cone": 35.0,
    "barrier": 35.0,
}


def resolve_frustum_pointnet_weights(project_root: Path | str, explicit: Optional[str] = None) -> Optional[Path]:
    """Locate ``frustum_pointnet_lite.onnx`` (preferred for CPU) or ``.pt``."""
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


# ---------------------------------------------------------------------------
# Canonical Frustum Coordinate Math & Feature Packing
# ---------------------------------------------------------------------------

def _project_pts_to_cam(
    pts_xyz: np.ndarray,
    cam: NuScenesCameraCalib,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project ``(N, 3)`` LiDAR points into camera pixel coordinates ``(uv, depth_z, in_fov)``."""
    n = len(pts_xyz)
    if n == 0:
        return np.empty((0, 2), dtype=np.float64), np.empty((0,), dtype=np.float64), np.zeros((0,), dtype=bool)
    homog = np.hstack([pts_xyz[:, :3].astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    pts_cam = (np.asarray(cam.T_lidar_to_cam, dtype=np.float64) @ homog.T)[:3, :]
    z = pts_cam[2, :]
    pos = z > 0.25
    uv = np.full((n, 2), -1e6, dtype=np.float64)
    if np.any(pos):
        uv_h = np.asarray(cam.K, dtype=np.float64) @ pts_cam[:, pos]
        uv[pos, 0] = uv_h[0, :] / z[pos]
        uv[pos, 1] = uv_h[1, :] / z[pos]
    in_fov = (
        pos
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < float(cam.width))
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < float(cam.height))
    )
    return uv, z, in_fov


def compute_frustum_ray_angle(box2d: Sequence[float], cam: NuScenesCameraCalib) -> float:
    """Azimuth angle ``theta_ray`` (rad, in LiDAR XY) of the ray through the 2D bbox center."""
    x1, y1, x2, y2 = (float(v) for v in box2d[:4])
    uc, vc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    K_inv = np.linalg.inv(np.asarray(cam.K, dtype=np.float64))
    T_c2l = np.linalg.inv(np.asarray(cam.T_lidar_to_cam, dtype=np.float64))
    ray_c = K_inv @ np.array([uc, vc, 1.0], dtype=np.float64)
    ray_l = T_c2l[:3, :3] @ ray_c
    return float(math.atan2(float(ray_l[1]), float(ray_l[0])))


def lidar_to_frustum_xyz(pts_xyz: np.ndarray, theta_ray: float) -> np.ndarray:
    """Rotate LiDAR XYZ by ``-theta_ray`` around Z so ``+X_f`` points along the camera ray."""
    pts = np.asarray(pts_xyz, dtype=np.float64)
    c, s = math.cos(theta_ray), math.sin(theta_ray)
    out = np.empty_like(pts, dtype=np.float64)
    out[:, 0] = c * pts[:, 0] + s * pts[:, 1]
    out[:, 1] = -s * pts[:, 0] + c * pts[:, 1]
    out[:, 2] = pts[:, 2]
    return out


def frustum_to_lidar_box7(box7_f: Sequence[float], theta_ray: float) -> np.ndarray:
    """Map canonical-frustum ``[x_f, y_f, z_f, l, w, h, yaw_f]`` back to LiDAR coordinates."""
    xf, yf, zf, l, w, h, yaw_f = (float(v) for v in box7_f[:7])
    c, s = math.cos(theta_ray), math.sin(theta_ray)
    xl = c * xf - s * yf
    yl = s * xf + c * yf
    yaw_l = wrap_angle(yaw_f + theta_ray)
    return np.array([xl, yl, zf, l, w, h, yaw_l], dtype=np.float64)


def lidar_to_frustum_box7(box7_l: Sequence[float], theta_ray: float) -> np.ndarray:
    """Map LiDAR ``[x, y, z, l, w, h, yaw]`` into canonical frustum coordinates."""
    xl, yl, zl, l, w, h, yaw_l = (float(v) for v in box7_l[:7])
    c, s = math.cos(theta_ray), math.sin(theta_ray)
    xf = c * xl + s * yl
    yf = -s * xl + c * yl
    yaw_f = wrap_angle(yaw_l - theta_ray)
    return np.array([xf, yf, zl, l, w, h, yaw_f], dtype=np.float64)


def encode_heading_bin(yaw_f: float) -> Tuple[int, float]:
    """Encode frustum yaw in ``[-pi, pi)`` into ``(bin_idx in 0..11, normalized_res in [-1, 1])``."""
    yaw_pos = (wrap_angle(yaw_f) + 2.0 * math.pi) % (2.0 * math.pi)
    bin_idx = int(math.floor((yaw_pos + 0.5 * HEADING_BIN_RAD) / HEADING_BIN_RAD)) % NUM_HEADING_BINS
    bin_center = bin_idx * HEADING_BIN_RAD
    res = wrap_angle(yaw_f - bin_center) / (0.5 * HEADING_BIN_RAD)
    return bin_idx, float(np.clip(res, -1.0, 1.0))


def decode_heading_bin(head_cls_logits: np.ndarray, head_res: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decode batched ``(B, 12)`` bin logits & residuals into ``(yaw_f (B,), heading_conf (B,))``."""
    logits = np.asarray(head_cls_logits, dtype=np.float64)
    res = np.asarray(head_res, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.maximum(probs.sum(axis=-1, keepdims=True), 1e-12)
    best_bin = np.argmax(probs, axis=-1)
    best_prob = probs[np.arange(len(best_bin)), best_bin]
    best_res = np.clip(res[np.arange(len(best_bin)), best_bin], -1.2, 1.2)
    raw = best_bin.astype(np.float64) * HEADING_BIN_RAD + best_res * (0.5 * HEADING_BIN_RAD)
    yaw_f = np.arctan2(np.sin(raw), np.cos(raw))
    return yaw_f, best_prob


def points_in_mask_poly(uv: np.ndarray, mask_poly: Optional[np.ndarray]) -> np.ndarray:
    """Fast vectorized point-in-polygon check returning float32 ``{0.0, 1.0}`` mask of length ``len(uv)``."""
    n = len(uv)
    if n == 0 or mask_poly is None or len(mask_poly) < 3:
        return np.zeros(n, dtype=np.float32)
    poly = np.asarray(mask_poly, dtype=np.float32).reshape(-1, 2)
    px0, py0 = float(poly[:, 0].min()), float(poly[:, 1].min())
    px1, py1 = float(poly[:, 0].max()), float(poly[:, 1].max())
    in_bb = (uv[:, 0] >= px0) & (uv[:, 0] <= px1) & (uv[:, 1] >= py0) & (uv[:, 1] <= py1)
    out = np.zeros(n, dtype=np.float32)
    cand_idx = np.flatnonzero(in_bb)
    if len(cand_idx) == 0:
        return out
    # Rasterize polygon locally to an integer mask (10x faster than Python pointPolygonTest loop!)
    x0i, y0i = int(math.floor(px0)), int(math.floor(py0))
    w_m = max(1, int(math.ceil(px1)) - x0i + 2)
    h_m = max(1, int(math.ceil(py1)) - y0i + 2)
    if w_m <= 2048 and h_m <= 2048:
        grid = np.zeros((h_m, w_m), dtype=np.uint8)
        pts_i = np.round(poly - np.array([[x0i, y0i]], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(grid, [pts_i], 1)
        xi = np.clip(np.round(uv[cand_idx, 0]).astype(np.int32) - x0i, 0, w_m - 1)
        yi = np.clip(np.round(uv[cand_idx, 1]).astype(np.int32) - y0i, 0, h_m - 1)
        out[cand_idx] = grid[yi, xi].astype(np.float32)
        return out
    cnt = poly.reshape(-1, 1, 2)
    for idx in cand_idx:
        if cv2.pointPolygonTest(cnt, (float(uv[idx, 0]), float(uv[idx, 1])), False) >= 0.0:
            out[idx] = 1.0
    return out


@dataclass
class FrustumSample:
    """Packed single-detection frustum ready for batched Frustum-PointNet inference."""

    pt_feats: np.ndarray        # (8, N) float32
    valid_mask: np.ndarray      # (1, N) float32
    global_feats: np.ndarray    # (14,) float32
    theta_ray: float
    cls_type: str
    cls_idx: int
    n_raw_pts: int
    raw_indices: np.ndarray     # indices into input frame points corresponding to valid slots


def build_global_feats(
    cls_idx: int,
    conf: float,
    box2d: Sequence[float],
    cam_width: float,
    cam_height: float,
) -> np.ndarray:
    """Build 14-D global detection descriptor ``[one_hot(10), conf, bw_norm, bh_norm, log_aspect]``."""
    g = np.zeros(NUM_GLOBAL_FEATS, dtype=np.float32)
    if 0 <= cls_idx < NUM_CLASSES:
        g[cls_idx] = 1.0
    x1, y1, x2, y2 = (float(v) for v in box2d[:4])
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)
    g[NUM_CLASSES + 0] = float(np.clip(conf, 0.0, 1.0))
    g[NUM_CLASSES + 1] = float(np.clip(bw / max(float(cam_width), 1.0), 0.0, 1.5))
    g[NUM_CLASSES + 2] = float(np.clip(bh / max(float(cam_height), 1.0), 0.0, 1.5))
    g[NUM_CLASSES + 3] = float(np.clip(math.log(bw / bh), -3.0, 3.0))
    return g


def extract_frustum_sample(
    points_xyz: np.ndarray,
    z_ground_arr: np.ndarray,
    cam: NuScenesCameraCalib,
    box2d: Sequence[float],
    cls_type: str,
    conf: float,
    *,
    mask_poly: Optional[np.ndarray] = None,
    proj_cache_cam: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    n_points: int = NUM_FRUSTUM_POINTS,
    box_pad_frac: float = 0.08,
    min_pts: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> Optional[FrustumSample]:
    """Extract and pack a canonical frustum tensor from a frame point cloud & 2D detection."""
    cls_idx = CLASS_TO_IDX.get(cls_type, -1)
    if cls_idx < 0 or points_xyz is None or len(points_xyz) == 0:
        return None
    x1, y1, x2, y2 = (float(v) for v in box2d[:4])
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    px, py = box_pad_frac * bw, box_pad_frac * bh
    ex1, ey1 = max(0.0, x1 - px), max(0.0, y1 - py)
    ex2, ey2 = min(float(cam.width), x2 + px), min(float(cam.height), y2 + py)

    if proj_cache_cam is not None:
        uv_all, depth_all, in_fov = proj_cache_cam
    else:
        uv_all, depth_all, in_fov = _project_pts_to_cam(points_xyz[:, :3], cam)

    max_r = CLASS_RANGE_LIMIT_M.get(cls_type, 55.0)
    sel = (
        in_fov
        & (depth_all >= 1.0)
        & (depth_all <= max_r)
        & (uv_all[:, 0] >= ex1)
        & (uv_all[:, 0] <= ex2)
        & (uv_all[:, 1] >= ey1)
        & (uv_all[:, 1] <= ey2)
    )
    raw_idx = np.flatnonzero(sel)
    if len(raw_idx) < min_pts:
        return None

    pts_sel = points_xyz[raw_idx, :3]
    uv_sel = uv_all[raw_idx]
    z_above = (pts_sel[:, 2] - z_ground_arr[raw_idx]).astype(np.float32)
    in_mask = points_in_mask_poly(uv_sel, mask_poly)

    # Prefer in-mask & above-ground points when downsampling dense frustums (> n_points).
    n_raw = len(raw_idx)
    if n_raw > n_points:
        if rng is not None:
            # Stratified random sampling during training: prioritize in-mask + non-ground points
            prio = (in_mask > 0.5) & (z_above > 0.08)
            p_idx = np.flatnonzero(prio)
            o_idx = np.flatnonzero(~prio)
            if len(p_idx) >= n_points:
                pick = rng.choice(p_idx, size=n_points, replace=False)
            else:
                need = n_points - len(p_idx)
                extra = rng.choice(o_idx, size=min(need, len(o_idx)), replace=False) if len(o_idx) else np.empty(0, dtype=np.int64)
                pick = np.concatenate([p_idx, extra])
        else:
            # Deterministic stratified selection at inference (repeatable across runs!)
            score_order = np.lexsort((depth_all[raw_idx], -(z_above > 0.08).astype(np.int8), -(in_mask > 0.5).astype(np.int8)))
            if len(score_order) > n_points:
                # Take top 75% priority points + uniform stride across remaining context
                n_top = min(int(0.75 * n_points), int(np.count_nonzero((in_mask > 0.5) | (z_above > 0.08))))
                n_rest = n_points - n_top
                top_part = score_order[:n_top]
                rem_part = score_order[n_top:]
                stride_idx = np.linspace(0, len(rem_part) - 1, num=n_rest, dtype=np.int64)
                pick = np.concatenate([top_part, rem_part[stride_idx]])
            else:
                pick = score_order
        raw_idx = raw_idx[pick]
        pts_sel = pts_sel[pick]
        uv_sel = uv_sel[pick]
        z_above = z_above[pick]
        in_mask = in_mask[pick]

    theta_ray = compute_frustum_ray_angle(box2d, cam)
    xyz_f = lidar_to_frustum_xyz(pts_sel, theta_ray).astype(np.float32)

    uc, vc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    rel_u = np.clip((uv_sel[:, 0] - uc) / (0.5 * bw), -1.5, 1.5).astype(np.float32)
    rel_v = np.clip((uv_sel[:, 1] - vc) / (0.5 * bh), -1.5, 1.5).astype(np.float32)
    dist_c = np.hypot(rel_u, rel_v).astype(np.float32)

    m = len(raw_idx)
    pt_feats = np.zeros((NUM_POINT_FEATS, n_points), dtype=np.float32)
    valid_mask = np.zeros((1, n_points), dtype=np.float32)
    pt_feats[0:3, :m] = xyz_f.T
    pt_feats[3, :m] = np.clip(z_above, -2.0, 6.0)
    pt_feats[4, :m] = in_mask
    pt_feats[5, :m] = dist_c
    pt_feats[6, :m] = rel_u
    pt_feats[7, :m] = rel_v
    valid_mask[0, :m] = 1.0

    global_feats = build_global_feats(cls_idx, conf, box2d, cam.width, cam.height)
    return FrustumSample(
        pt_feats=pt_feats,
        valid_mask=valid_mask,
        global_feats=global_feats,
        theta_ray=theta_ray,
        cls_type=cls_type,
        cls_idx=cls_idx,
        n_raw_pts=n_raw,
        raw_indices=raw_idx,
    )


# ---------------------------------------------------------------------------
# PyTorch Model Definition + Multi-Task Loss + ONNX Export
# ---------------------------------------------------------------------------

def build_frustum_pointnet_torch(hidden_scale: float = 1.0):
    """Build pure-PyTorch ``FrustumPointNetLite`` (~1.2M params, ~4.8 MB FP32 ONNX)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _c(n: int) -> int:
        return max(16, int(round(n * hidden_scale)))

    class _ConvBNReLU1d(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.conv = nn.Conv1d(c_in, c_out, kernel_size=1, bias=False)
            self.bn = nn.BatchNorm1d(c_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.bn(self.conv(x)), inplace=True)

    class _LinearBNReLU(nn.Module):
        def __init__(self, c_in: int, c_out: int) -> None:
            super().__init__()
            self.fc = nn.Linear(c_in, c_out, bias=False)
            self.bn = nn.BatchNorm1d(c_out)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.relu(self.bn(self.fc(x)), inplace=True)

    class FrustumPointNetLite(nn.Module):
        """3-stage Frustum PointNet with differentiable masked pooling (100% ONNX-exportable)."""

        def __init__(self) -> None:
            super().__init__()
            c64, c128, c256, c512 = _c(64), _c(128), _c(256), _c(512)

            # Stage 1: 3D Instance Segmentation PointNet
            self.seg_enc1 = _ConvBNReLU1d(NUM_POINT_FEATS, c64)
            self.seg_enc2 = _ConvBNReLU1d(c64, c64)
            self.seg_enc3 = _ConvBNReLU1d(c64, c128)
            self.seg_enc4 = _ConvBNReLU1d(c128, c256)
            self.seg_dec1 = _ConvBNReLU1d(c64 + c256 + NUM_GLOBAL_FEATS, c256)
            self.seg_dec2 = _ConvBNReLU1d(c256, c128)
            self.seg_dec3 = _ConvBNReLU1d(c128, c64)
            self.seg_out = nn.Conv1d(c64, 1, kernel_size=1)

            # Stage 2: Light T-Net (residual center from differentiable foreground centroid)
            # Input per point: [fg_x, fg_y, fg_z, fg_weight, z_above_ground] = 5
            self.tnet_c1 = _ConvBNReLU1d(5, c64)
            self.tnet_c2 = _ConvBNReLU1d(c64, c128)
            self.tnet_c3 = _ConvBNReLU1d(c128, c256)
            self.tnet_fc1 = _LinearBNReLU(c256 + NUM_GLOBAL_FEATS, c128)
            self.tnet_fc2 = _LinearBNReLU(c128, c64)
            self.tnet_out = nn.Linear(c64, 3)

            # Stage 3: Amodal 3D Box Estimator + 12-bin Heading + IoU Confidence Head
            # Input per point: [box_x, box_y, box_z, fg_weight, z_above_ground, in_mask] = 6
            self.box_c1 = _ConvBNReLU1d(6, c64)
            self.box_c2 = _ConvBNReLU1d(c64, c128)
            self.box_c3 = _ConvBNReLU1d(c128, c256)
            self.box_c4 = _ConvBNReLU1d(c256, c512)
            self.box_fc1 = _LinearBNReLU(c512 + NUM_GLOBAL_FEATS, c256)
            self.box_fc2 = _LinearBNReLU(c256, c128)
            self.head_center = nn.Linear(c128, 3)
            self.head_size = nn.Linear(c128, 3)
            self.head_heading_cls = nn.Linear(c128, NUM_HEADING_BINS)
            self.head_heading_res = nn.Linear(c128, NUM_HEADING_BINS)
            self.head_iou = nn.Linear(c128, 1)

        @staticmethod
        def _masked_max_pool(feat: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
            masked = feat * valid_mask + (1.0 - valid_mask) * (-1e4)
            return torch.max(masked, dim=2).values

        def forward(
            self,
            pt_feats: torch.Tensor,      # (B, 8, N)
            valid_mask: torch.Tensor,    # (B, 1, N)
            global_feats: torch.Tensor,  # (B, 14)
        ) -> Tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]:
            n_pts = pt_feats.shape[2]
            xyz_f = pt_feats[:, 0:3, :]      # (B, 3, N)
            z_above = pt_feats[:, 3:4, :]    # (B, 1, N)
            in_mask = pt_feats[:, 4:5, :]    # (B, 1, N)

            # Stage 1: 3D Instance Segmentation
            f1 = self.seg_enc1(pt_feats)
            f2 = self.seg_enc2(f1)
            f3 = self.seg_enc3(f2)
            f4 = self.seg_enc4(f3)
            g_seg = self._masked_max_pool(f4, valid_mask)  # (B, c256)
            g_cat = torch.cat([g_seg, global_feats], dim=1).unsqueeze(2).expand(-1, -1, n_pts)
            d = self.seg_dec3(self.seg_dec2(self.seg_dec1(torch.cat([f2, g_cat], dim=1))))
            seg_logits = self.seg_out(d).squeeze(1)  # (B, N)

            # Differentiable foreground centroid (fallback smoothly to valid mean if all probs tiny)
            fg_prob = torch.sigmoid(seg_logits).unsqueeze(1) * valid_mask  # (B, 1, N)
            w_eff = fg_prob + 1e-3 * valid_mask
            w_sum = torch.clamp(w_eff.sum(dim=2, keepdim=True), min=1e-6)
            w_norm = w_eff / w_sum
            mask_xyz = (xyz_f * w_norm).sum(dim=2)  # (B, 3)

            # Stage 2: Light T-Net center refinement
            fg_xyz = (xyz_f - mask_xyz.unsqueeze(2)) * valid_mask
            t_in = torch.cat([fg_xyz, fg_prob, z_above * valid_mask], dim=1)
            t_feat = self._masked_max_pool(self.tnet_c3(self.tnet_c2(self.tnet_c1(t_in))), valid_mask)
            delta_c1 = self.tnet_out(self.tnet_fc2(self.tnet_fc1(torch.cat([t_feat, global_feats], dim=1))))
            c1 = mask_xyz + delta_c1  # (B, 3)

            # Stage 3: Amodal 3D box regression + heading + IoU score
            box_xyz = (xyz_f - c1.unsqueeze(2)) * valid_mask
            b_in = torch.cat([box_xyz, fg_prob, z_above * valid_mask, in_mask * valid_mask], dim=1)
            b_feat = self._masked_max_pool(
                self.box_c4(self.box_c3(self.box_c2(self.box_c1(b_in)))),
                valid_mask,
            )
            shared = self.box_fc2(self.box_fc1(torch.cat([b_feat, global_feats], dim=1)))
            c_final = c1 + self.head_center(shared)
            delta_log_lwh = torch.clamp(self.head_size(shared), min=-0.75, max=0.75)
            head_cls = self.head_heading_cls(shared)
            head_res = self.head_heading_res(shared)
            iou_pred = torch.sigmoid(self.head_iou(shared))
            return seg_logits, c1, c_final, delta_log_lwh, head_cls, head_res, iou_pred

    return FrustumPointNetLite()


def boxes_to_corners_torch(centers, lwh, yaw):
    """Differentiable 8 corners ``(B, 8, 3)`` from ``centers (B,3), lwh (B,3), yaw (B,)``."""
    import torch

    B = centers.shape[0]
    device, dtype = centers.device, centers.dtype
    hl = 0.5 * lwh[:, 0:1]
    hw = 0.5 * lwh[:, 1:2]
    hh = 0.5 * lwh[:, 2:3]
    sx = torch.tensor([1, 1, -1, -1, 1, 1, -1, -1], device=device, dtype=dtype).view(1, 8)
    sy = torch.tensor([1, -1, -1, 1, 1, -1, -1, 1], device=device, dtype=dtype).view(1, 8)
    sz = torch.tensor([1, 1, 1, 1, -1, -1, -1, -1], device=device, dtype=dtype).view(1, 8)
    x_loc = sx * hl
    y_loc = sy * hw
    z_loc = sz * hh
    c = torch.cos(yaw).view(B, 1)
    s = torch.sin(yaw).view(B, 1)
    x_w = centers[:, 0:1] + c * x_loc - s * y_loc
    y_w = centers[:, 1:2] + s * x_loc + c * y_loc
    z_w = centers[:, 2:3] + z_loc
    return torch.stack([x_w, y_w, z_w], dim=-1)


def compute_frustum_pointnet_loss(
    outputs,
    *,
    valid_mask,
    gt_seg,
    gt_box_f,
    gt_head_bin,
    gt_head_res,
    cls_idx,
    prior_lwh_table,
    gt_iou_target=None,
) -> Tuple[object, Dict[str, float]]:
    """Multi-task F-PointNet loss (Seg + C1 + C2 + LogSize + 12-Bin Heading + 8-Corner + IoU)."""
    import torch
    import torch.nn.functional as F

    seg_logits, c1, c_final, delta_log_lwh, head_cls, head_res, iou_pred = outputs
    vm = valid_mask.squeeze(1)  # (B, N)
    # 1) Masked BCE segmentation loss
    bce_raw = F.binary_cross_entropy_with_logits(seg_logits, gt_seg, reduction="none") * vm
    l_seg = bce_raw.sum() / torch.clamp(vm.sum(), min=1.0)

    # 2) Stage-2 & Stage-3 center Huber losses
    gt_c = gt_box_f[:, 0:3]
    l_c1 = F.smooth_l1_loss(c1, gt_c, beta=0.25)
    l_c2 = F.smooth_l1_loss(c_final, gt_c, beta=0.20)

    # 3) Log-size residual loss relative to class priors
    priors = prior_lwh_table[cls_idx]  # (B, 3)
    gt_lwh = torch.clamp(gt_box_f[:, 3:6], min=0.1)
    gt_log_res = torch.clamp(torch.log(gt_lwh / priors), min=-0.75, max=0.75)
    l_size = F.smooth_l1_loss(delta_log_lwh, gt_log_res, beta=0.15)

    # 4) 12-bin heading classification + residual on true bin
    l_hcls = F.cross_entropy(head_cls, gt_head_bin)
    b_ar = torch.arange(head_res.shape[0], device=head_res.device)
    pred_res_true = head_res[b_ar, gt_head_bin]
    l_hres = F.smooth_l1_loss(pred_res_true, gt_head_res, beta=0.25)

    # 5) 8-corner loss (oriented + 180-deg flip-invariant term for clean box tightness)
    pred_lwh = priors * torch.exp(delta_log_lwh)
    bin_centers = gt_head_bin.float() * HEADING_BIN_RAD
    pred_yaw_gtbin = bin_centers + torch.clamp(pred_res_true, -1.2, 1.2) * (0.5 * HEADING_BIN_RAD)
    pred_corners = boxes_to_corners_torch(c_final, pred_lwh, pred_yaw_gtbin)
    gt_corners = boxes_to_corners_torch(gt_c, gt_lwh, gt_box_f[:, 6])
    gt_corners_flip = boxes_to_corners_torch(gt_c, gt_lwh, gt_box_f[:, 6] + math.pi)
    c_err_ori = F.smooth_l1_loss(pred_corners, gt_corners, beta=0.25, reduction="none").mean(dim=(1, 2))
    c_err_flip = F.smooth_l1_loss(pred_corners, gt_corners_flip, beta=0.25, reduction="none").mean(dim=(1, 2))
    l_corner = (0.7 * c_err_ori + 0.3 * torch.minimum(c_err_ori, c_err_flip)).mean()

    # 6) IoU confidence regression loss (when target is provided)
    if gt_iou_target is not None:
        l_iou = F.smooth_l1_loss(iou_pred.squeeze(-1), gt_iou_target, beta=0.10)
    else:
        l_iou = torch.zeros((), device=c_final.device, dtype=c_final.dtype)

    total = (
        1.0 * l_seg
        + 1.0 * l_c1
        + 1.5 * l_c2
        + 1.5 * l_size
        + 0.8 * l_hcls
        + 1.2 * l_hres
        + 1.5 * l_corner
        + 0.8 * l_iou
    )
    parts = {
        "total": float(total.detach().item()),
        "seg": float(l_seg.detach().item()),
        "c1": float(l_c1.detach().item()),
        "c2": float(l_c2.detach().item()),
        "size": float(l_size.detach().item()),
        "hcls": float(l_hcls.detach().item()),
        "hres": float(l_hres.detach().item()),
        "corner": float(l_corner.detach().item()),
        "iou": float(l_iou.detach().item()),
    }
    return total, parts


def export_frustum_pointnet_onnx(
    model,
    out_path: Path | str,
    *,
    n_points: int = NUM_FRUSTUM_POINTS,
    opset: int = 17,
) -> Path:
    """Export trained ``FrustumPointNetLite`` to ONNX with dynamic batch size and verify ORT parity."""
    import torch

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.eval().cpu()
    dummy_pt = torch.randn(2, NUM_POINT_FEATS, n_points, dtype=torch.float32)
    dummy_vm = torch.ones(2, 1, n_points, dtype=torch.float32)
    dummy_gl = torch.zeros(2, NUM_GLOBAL_FEATS, dtype=torch.float32)
    dummy_gl[:, 0] = 1.0

    with torch.no_grad():
        ref_outs = [t.numpy() for t in model_cpu(dummy_pt, dummy_vm, dummy_gl)]

    export_kw = dict(
        input_names=["pt_feats", "valid_mask", "global_feats"],
        output_names=["seg_logits", "c1", "c_final", "delta_log_lwh", "head_cls", "head_res", "iou_pred"],
        dynamic_axes={
            "pt_feats": {0: "batch"},
            "valid_mask": {0: "batch"},
            "global_feats": {0: "batch"},
            "seg_logits": {0: "batch"},
            "c1": {0: "batch"},
            "c_final": {0: "batch"},
            "delta_log_lwh": {0: "batch"},
            "head_cls": {0: "batch"},
            "head_res": {0: "batch"},
            "iou_pred": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch >= 2.5 defaults to dynamo exporter which can require onnxscript; use legacy TorchScript exporter if available.
    try:
        torch.onnx.export(model_cpu, (dummy_pt, dummy_vm, dummy_gl), str(out), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(model_cpu, (dummy_pt, dummy_vm, dummy_gl), str(out), **export_kw)

    # Verify numerical parity with onnxruntime immediately
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(
        None,
        {
            "pt_feats": dummy_pt.numpy(),
            "valid_mask": dummy_vm.numpy(),
            "global_feats": dummy_gl.numpy(),
        },
    )
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_outs, ort_outs))
    if max_diff > 1e-3:
        raise RuntimeError(f"FrustumPointNetLite ONNX parity check failed: max_diff={max_diff:.6f}")
    logger.info("Exported FrustumPointNetLite ONNX -> %s (max ORT diff=%.2e)", out, max_diff)
    return out


# ---------------------------------------------------------------------------
# Batched Runtime Inference (ONNX Runtime CPU / PyTorch)
# ---------------------------------------------------------------------------

@dataclass
class FrustumPred3D:
    """Decoded 3D prediction from ``FrustumPointNetLite`` in LiDAR coordinates."""

    box7_lidar: np.ndarray   # [x, y, z, l, w, h, yaw]
    iou_pred: float          # learned 3D IoU score in [0, 1]
    heading_conf: float      # peak bin softmax probability in [0, 1]
    n_fg_pts: int            # number of frustum points with seg_prob >= 0.5
    fg_raw_indices: np.ndarray


class FrustumPointNetRunner:
    """Batched CPU/GPU inference wrapper supporting ``.onnx`` (preferred) and ``.pt`` checkpoints."""

    def __init__(
        self,
        weights_path: Path | str,
        *,
        class_priors: Optional[Mapping[str, Sequence[float]]] = None,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.backend = "onnx" if self.weights_path.suffix.lower() == ".onnx" else "torch"
        self.prior_table = DEFAULT_PRIOR_LWH.copy()
        if class_priors:
            for cname, idx in CLASS_TO_IDX.items():
                if cname in class_priors and len(class_priors[cname]) >= 3:
                    self.prior_table[idx] = np.asarray(class_priors[cname][:3], dtype=np.float32)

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
            sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            hscale = float(ckpt.get("hidden_scale", 1.0)) if isinstance(ckpt, dict) else 1.0
            model = build_frustum_pointnet_torch(hidden_scale=hscale)
            model.load_state_dict(sd, strict=True)
            self._torch_model = model.eval().to(self._device)

    def predict_batch(self, samples: Sequence[FrustumSample]) -> List[FrustumPred3D]:
        """Run one batched forward pass over all frustums of a frame and decode to LiDAR box7."""
        if not samples:
            return []
        pt_feats = np.stack([s.pt_feats for s in samples], axis=0).astype(np.float32)
        valid_mask = np.stack([s.valid_mask for s in samples], axis=0).astype(np.float32)
        global_feats = np.stack([s.global_feats for s in samples], axis=0).astype(np.float32)

        if self.backend == "onnx":
            seg_logits, _c1, c_final, delta_log_lwh, head_cls, head_res, iou_pred = self._ort_sess.run(
                None,
                {
                    "pt_feats": pt_feats,
                    "valid_mask": valid_mask,
                    "global_feats": global_feats,
                },
            )
        else:
            import torch

            with torch.no_grad():
                outs = self._torch_model(
                    torch.from_numpy(pt_feats).to(self._device),
                    torch.from_numpy(valid_mask).to(self._device),
                    torch.from_numpy(global_feats).to(self._device),
                )
            seg_logits, _c1, c_final, delta_log_lwh, head_cls, head_res, iou_pred = [
                t.detach().cpu().numpy() for t in outs
            ]

        yaws_f, head_confs = decode_heading_bin(head_cls, head_res)
        results: List[FrustumPred3D] = []
        for i, smp in enumerate(samples):
            pri = self.prior_table[smp.cls_idx]
            lwh = pri * np.exp(np.clip(delta_log_lwh[i], -0.75, 0.75))
            box7_f = [
                float(c_final[i, 0]),
                float(c_final[i, 1]),
                float(c_final[i, 2]),
                float(lwh[0]),
                float(lwh[1]),
                float(lwh[2]),
                float(yaws_f[i]),
            ]
            box7_l = frustum_to_lidar_box7(box7_f, smp.theta_ray)
            m = len(smp.raw_indices)
            fg_mask = (seg_logits[i, :m] >= 0.0)
            fg_idx = smp.raw_indices[fg_mask] if m > 0 else np.empty(0, dtype=np.int64)
            results.append(
                FrustumPred3D(
                    box7_lidar=box7_l,
                    iou_pred=float(np.clip(iou_pred[i, 0], 0.0, 1.0)),
                    heading_conf=float(head_confs[i]),
                    n_fg_pts=int(len(fg_idx)),
                    fg_raw_indices=fg_idx,
                )
            )
        return results


@lru_cache(maxsize=2)
def get_frustum_pointnet_runner(weights: str, device: Optional[str] = None) -> FrustumPointNetRunner:
    logger.info("Loading FrustumPointNetLite from %s", weights)
    return FrustumPointNetRunner(weights, device=device)
