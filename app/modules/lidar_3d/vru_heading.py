"""Simplified single-frame heading for pedestrians and two-wheeler riders (mentor's proposal).

The full pose branch lifts all 17 COCO keypoints into 3D through per-joint mini-frustums,
which is fragile for far people: each joint frustum holds a few LiDAR points or none, and
calibration / timing errors drop joints on the wrong surface. This version keeps the pose
only for what it is good at, the heading, and decides it in three tiers:

1. ``pose3d_near``  – person close enough to have points on the torso: lift only the two
   shoulders and the two hips, take the normal of the left→right axis in bird's-eye view.
2. ``pose2d_ray``   – pose visible but too few points: use 2D cues relative to the camera
   ray. Shoulder order tells facing the camera or away (the person's left shoulder appears
   on the image right when they face the camera); shoulder width against torso length tells
   frontal vs side view; the nose offset tells which side. The result is snapped to one of
   8 directions around the viewing ray.
3. ``none``         – no usable pose: no heading from this frame; tracking (trajectory) or
   the reviewer decides.

The box centre and size still come from the LiDAR cluster; only the yaw is decided here.

Measured on nuScenes v1.0-mini (02/12/2026), 180-degree flip rate of pedestrians and
two-wheelers on the held-out ``mini_val`` split: full pose fitter 17.3 %, this module
21.7 % (2D tier alone 22.0 %). It is worse mostly under 20 m and on par beyond 30 m, so
the pipeline keeps ``vru_heading_mode="full"`` as the default (docs/EXPERIMENT_LOG.md, part D).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

# COCO-17 indices.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12


@dataclass
class VRUHeadingConfig:
    near_range_m: float = 15.0        # lift joints to 3D only closer than this
    keypoint_conf: float = 0.30       # joints below this confidence are ignored
    joint_radius_px: float = 14.0     # LiDAR points projecting this close to a joint belong to it
    min_points_per_joint: int = 2
    min_axis_m: float = 0.12          # lifted left/right axis shorter than this is not trusted
    frontal_ratio: float = 0.80       # shoulder width / torso length of a person seen front-on
    snap_bins: int = 8


@dataclass
class VRUHeading:
    yaw: Optional[float]   # LiDAR frame, radians; None when undecided
    source: str            # "pose3d_near" | "pose2d_ray" | "none"
    confidence: float
    detail: str = ""


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _joint(kpts: np.ndarray, idx: int, conf: float) -> Optional[np.ndarray]:
    if kpts is None or idx >= len(kpts):
        return None
    k = kpts[idx]
    if len(k) >= 3 and float(k[2]) < conf:
        return None
    if not (np.isfinite(k[0]) and np.isfinite(k[1])):
        return None
    return np.asarray(k[:2], dtype=np.float64)


def _camera_pose_lidar(T_lidar_to_cam: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Camera centre and camera x-axis (image right), both in the LiDAR frame."""
    T = np.asarray(T_lidar_to_cam, dtype=np.float64)
    R, t = T[:3, :3], T[:3, 3]
    centre = -R.T @ t
    x_axis = R.T @ np.array([1.0, 0.0, 0.0])
    return centre, x_axis


def _lift_joint(uv: np.ndarray, pts_xyz: np.ndarray, pts_2d: np.ndarray, cfg: VRUHeadingConfig) -> Optional[np.ndarray]:
    d = np.hypot(pts_2d[:, 0] - uv[0], pts_2d[:, 1] - uv[1])
    near = d <= cfg.joint_radius_px
    if int(np.count_nonzero(near)) < cfg.min_points_per_joint:
        return None
    return np.median(pts_xyz[near, :3], axis=0)


def _heading_from_3d(kpts, pts_xyz, pts_2d, cfg) -> Optional[Tuple[float, str]]:
    axes = []
    used = []
    for left, right, name in ((L_SHOULDER, R_SHOULDER, "shoulders"), (L_HIP, R_HIP, "hips")):
        uv_l, uv_r = _joint(kpts, left, cfg.keypoint_conf), _joint(kpts, right, cfg.keypoint_conf)
        if uv_l is None or uv_r is None:
            continue
        p_l = _lift_joint(uv_l, pts_xyz, pts_2d, cfg)
        p_r = _lift_joint(uv_r, pts_xyz, pts_2d, cfg)
        if p_l is None or p_r is None:
            continue
        axis = (p_l - p_r)[:2]  # points to the person's left
        if float(np.linalg.norm(axis)) >= cfg.min_axis_m:
            axes.append(axis / np.linalg.norm(axis))
            used.append(name)
    if not axes:
        return None
    a = np.mean(axes, axis=0)
    # Facing direction: rotate "to the left" by -90 degrees (z up).
    forward = np.array([a[1], -a[0]])
    return math.atan2(forward[1], forward[0]), "+".join(used)


def _heading_from_2d(kpts, centre_xy, cam_centre, cam_x_axis, cfg) -> Optional[Tuple[float, float, str]]:
    ls, rs = _joint(kpts, L_SHOULDER, cfg.keypoint_conf), _joint(kpts, R_SHOULDER, cfg.keypoint_conf)
    if ls is None or rs is None:
        return None
    lh, rh = _joint(kpts, L_HIP, cfg.keypoint_conf), _joint(kpts, R_HIP, cfg.keypoint_conf)
    mid_s = 0.5 * (ls + rs)
    if lh is not None and rh is not None:
        torso = abs(float(0.5 * (lh[1] + rh[1]) - mid_s[1]))
    else:
        torso = 0.0
    width = abs(float(ls[0] - rs[0]))
    if torso < 1.0:
        torso = max(width / cfg.frontal_ratio, 1.0)
    frontal = float(np.clip(width / (cfg.frontal_ratio * torso), 0.0, 1.0))

    facing_camera = 1.0 if ls[0] > rs[0] else -1.0
    nose = _joint(kpts, NOSE, cfg.keypoint_conf)
    lateral = 0.0
    if nose is not None:
        off = float(nose[0] - mid_s[0]) / max(torso, 1.0)
        if abs(off) > 0.05:
            lateral = 1.0 if off > 0 else -1.0
    if lateral == 0.0:
        frontal = 1.0  # side unknown: keep only the facing / away decision

    ray = np.asarray(centre_xy, dtype=np.float64) - cam_centre[:2]
    ray_az = math.atan2(ray[1], ray[0])
    toward = -np.array([math.cos(ray_az), math.sin(ray_az)])
    right = np.asarray(cam_x_axis[:2], dtype=np.float64)
    right /= max(float(np.linalg.norm(right)), 1e-9)

    v = facing_camera * frontal * toward + lateral * math.sqrt(max(0.0, 1.0 - frontal ** 2)) * right
    yaw = math.atan2(v[1], v[0])
    step = 2.0 * math.pi / cfg.snap_bins
    rel = round(_wrap(yaw - ray_az) / step) * step
    yaw = _wrap(ray_az + rel)
    # Frontal or clear side views are reliable; three-quarter views less so.
    confidence = 0.45 + 0.25 * abs(frontal - 0.5) * 2.0 + (0.1 if nose is not None else 0.0)
    detail = f"frontal={frontal:.2f} facing={'camera' if facing_camera > 0 else 'away'}"
    return yaw, float(min(confidence, 0.85)), detail


def simplified_vru_heading(
    kpts_2d: Optional[np.ndarray],
    T_lidar_to_cam: np.ndarray,
    pts_xyz: np.ndarray,
    pts_2d: np.ndarray,
    centre_xy: Sequence[float],
    cfg: Optional[VRUHeadingConfig] = None,
) -> VRUHeading:
    """Heading of one pedestrian / rider from one frame.

    ``pts_2d`` are the cluster's LiDAR points projected into the same camera as ``kpts_2d``.
    """
    cfg = cfg or VRUHeadingConfig()
    if kpts_2d is None or len(kpts_2d) < 13:
        return VRUHeading(None, "none", 0.0, "no pose")
    kpts = np.asarray(kpts_2d, dtype=np.float64)
    rng = math.hypot(float(centre_xy[0]), float(centre_xy[1]))

    if rng < cfg.near_range_m and pts_xyz is not None and len(pts_xyz) > 0:
        lifted = _heading_from_3d(kpts, np.asarray(pts_xyz), np.asarray(pts_2d), cfg)
        if lifted is not None:
            yaw, used = lifted
            return VRUHeading(_wrap(yaw), "pose3d_near", 0.85, f"3D {used}, {rng:.1f} m")

    cam_centre, cam_x = _camera_pose_lidar(T_lidar_to_cam)
    flat = _heading_from_2d(kpts, centre_xy, cam_centre, cam_x, cfg)

    if flat is not None:
        yaw, conf, detail = flat
        return VRUHeading(yaw, "pose2d_ray", conf, f"{detail}, {rng:.1f} m")
    return VRUHeading(None, "none", 0.0, "shoulders not visible")
