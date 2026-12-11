"""Joint differentiable sequential 3D bounding box registration and C2 trajectory refinement.

Implements a training-free, pure NumPy/SciPy L-BFGS-B solver with exact analytical gradients
inspired by:
- Li, Tong & Hong, "A Differentiable Optimization Framework for Registering Sequential Bounding
  Boxes with Point Cloud Stream" (arXiv:2609.34103 / arXiv:2409.09312).
- Object-centric multi-frame size pooling from 3DAL (Qi et al., CVPR 2021) & Auto4D (2021).

For every track, jointly optimizes BEV poses and shared box dimensions in the global world frame:
- **Stationary tracks (5-DoF):** ``[x, y, yaw, l, w]`` over the pooled multi-frame point cloud
  from every sensor viewpoint the ego vehicle passed through.
- **Moving tracks ((3T + 2)-DoF):** ``[x_t, y_t, yaw_t (t=0..T-1), l, w]`` combining:
  1. Visible-face Closeness (outer-shell azimuth-filtered points -> visible L-walls),
  2. Enclosure (smooth Huber penalty on cluster points outside the box),
  3. Smoothness (dt-normalized 2nd-order acceleration penalty -> automatic C2 spline interpolation
     across occluded/missing frames where no points exist),
  4. Kinematic Heading-Velocity Alignment (speed-gated to avoid edge-on noise),
  5. Gentle size/pose regularization + strong anchor weight for user-pinned keyframes.

Ground-truth-free safety gates reject degenerate updates (excessive drift, yaw flip, or worsened
geometric + free-space fit).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize

from app.modules.lidar_3d.frustum_geometry import (
    FrameRayIndex,
    build_frame_ray_index,
    free_space_ray_penalty,
    slice_wedge_rays,
)
from app.modules.lidar_3d.nuscenes_profile import wrap_angle
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
from app.modules.lidar_3d.sequence_postprocess import cuboid_to_box7
from app.modules.lidar_3d.static_fill import box_from_world, box_to_world
from app.modules.lidar_3d.tools.boxes import points_in_box
from app.modules.lidar_3d.tools.ground import without_boxes

RIGID_AND_TWOWHEEL = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "motorcycle",
    "bicycle",
)


@dataclass
class JointRefinerConfig:
    """Hyperparameters for analytical L-BFGS-B joint track registration."""

    enabled_classes: Tuple[str, ...] = RIGID_AND_TWOWHEEL
    optimize_static: bool = True
    optimize_moving: bool = True
    optimize_size: bool = True
    # Objective weights
    w_close: float = 1.0
    w_enclose: float = 2.0
    w_smooth_lat: float = 0.60      # CTRV zero-lateral-slip constraint (exact on straight & curved turns!)
    w_smooth_spd: float = 0.25      # smooth forward speed (zero penalty on constant-speed turns)
    w_smooth_yaw: float = 0.40      # smooth turn rate (zero penalty on constant-curvature turns)
    w_smooth_pos: float = 0.02      # gentle Cartesian fallback smoothness for non-headed/slow tracks
    w_align: float = 0.15
    w_prior_size: float = 0.04
    w_init_pos: float = 0.02
    w_init_yaw: float = 0.08
    w_pinned_pos: float = 50.0
    w_pinned_yaw: float = 50.0
    # Robust loss scales & geometry
    huber_close_m: float = 0.18
    huber_enclose_m: float = 0.25
    softmin_beta: float = 12.0
    softplus_kappa: float = 25.0
    align_min_speed_mps: float = 1.0
    static_spread_m: float = 0.65
    # Point extraction per frame
    crop_margin_xy_m: float = 0.55
    exclude_other_margin_m: float = 0.15
    ground_clear_m: float = 0.20
    max_pts_per_frame: int = 72
    shell_az_bin_deg: float = 2.0
    # Safety gates & optimization budget
    min_track_frames: int = 2
    min_total_pts: int = 12
    min_pts_per_obs_frame: int = 4
    max_center_shift_m: float = 0.70
    max_yaw_shift_deg: float = 16.0
    min_size_obs_share: float = 0.50
    max_iter: int = 40
    use_free_space_verify: bool = True
    free_space_verify_tol: float = 0.06


def joint_refiner_config_from_pipeline(cfg: object) -> JointRefinerConfig:
    """Build a :class:`JointRefinerConfig` from a ``NuScenesPipelineConfig`` identically across adapter & eval."""
    return JointRefinerConfig(
        enabled_classes=tuple(getattr(cfg, "joint_refiner_classes", ("truck", "bus", "trailer"))),
        optimize_static=bool(getattr(cfg, "joint_refiner_optimize_static", False)),
        optimize_moving=bool(getattr(cfg, "joint_refiner_optimize_moving", True)),
        optimize_size=bool(getattr(cfg, "joint_refiner_optimize_size", False)),
        crop_margin_xy_m=float(getattr(cfg, "joint_refiner_crop_margin_xy_m", 0.35)),
        w_init_pos=float(getattr(cfg, "joint_refiner_w_init_pos", 0.05)),
        w_init_yaw=float(getattr(cfg, "joint_refiner_w_init_yaw", 0.10)),
        max_center_shift_m=float(getattr(cfg, "joint_refiner_max_center_shift_m", 0.55)),
        min_pts_per_obs_frame=int(getattr(cfg, "joint_refiner_min_pts_per_obs_frame", 6)),
        min_total_pts=int(getattr(cfg, "joint_refiner_min_total_pts", 20)),
        use_free_space_verify=bool(getattr(cfg, "joint_refiner_use_free_space_verify", True)),
    )


@dataclass
class _FrameObs:
    """Prepared per-frame geometry for one track in global world coordinates."""

    seq_idx: int
    frame_id: int
    pred_idx: int  # -1 if gap/missing frame
    time_s: float
    init_world: np.ndarray  # [x, y, z, l, w, h, yaw] in world frame
    sensor_world_xy: np.ndarray  # (2,) LiDAR origin in world XY
    all_pts_xy: np.ndarray  # (N, 2) world XY cluster points (for Enclosure)
    shell_pts_xy: np.ndarray  # (K, 2) outer visible shell world XY points (for Closeness)
    vis_u: float  # -1.0, 0.0, or +1.0
    vis_v: float  # -1.0, 0.0, or +1.0
    weight: float  # frame observation weight in [0, 1]
    pinned: bool = False


def _pseudo_huber(r: np.ndarray, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(val, dval_dr)`` for unit-slope Pseudo-Huber loss ``delta * (sqrt(1 + (r/delta)^2) - 1)``.

    Asymptotically behaves like ``|r|`` (metres) with bounded gradient in ``(-1, 1)``, matching
    the metre-scale kinematic smoothness terms without shrinking geometric gradients by ``delta``.
    """
    d = max(1e-6, float(delta))
    u = r / d
    s = np.sqrt(1.0 + u * u)
    val = d * (s - 1.0)
    grad = u / s
    return val, grad


def _select_visible_shell(
    pts_lidar_xy: np.ndarray,
    *,
    bin_deg: float = 2.0,
) -> np.ndarray:
    """Return indices of the sensor-facing outer shell points (nearest per azimuth bin).

    Filtering out interior windshield/roof returns prevents Closeness from pulling the box wall
    inward by 0.2-0.3 m on dense vehicle clusters.
    """
    n = len(pts_lidar_xy)
    if n <= 12:
        return np.arange(n, dtype=np.int32)
    az = np.arctan2(pts_lidar_xy[:, 1], pts_lidar_xy[:, 0])
    r = np.hypot(pts_lidar_xy[:, 0], pts_lidar_xy[:, 1])
    bin_rad = math.radians(max(0.5, float(bin_deg)))
    bins = np.floor((az + math.pi) / bin_rad).astype(np.int64)
    keep: List[int] = []
    # Keep points within 0.22 m of the nearest return in each azimuth sector
    uniq = np.unique(bins)
    for b in uniq.tolist():
        idx = np.flatnonzero(bins == b)
        r_min = float(np.min(r[idx]))
        near = idx[r[idx] <= r_min + 0.22]
        if len(near) > 3:
            order = np.argsort(r[near])[:3]
            near = near[order]
        keep.extend(near.tolist())
    return np.asarray(keep, dtype=np.int32)


def _visible_face_signs(
    box_world: np.ndarray,
    sensor_world_xy: np.ndarray,
) -> Tuple[float, float]:
    """Determine which box faces (``u = ±l/2``, ``v = ±w/2``) face the LiDAR sensor."""
    c, s = math.cos(float(box_world[6])), math.sin(float(box_world[6]))
    dx = float(sensor_world_xy[0] - box_world[0])
    dy = float(sensor_world_xy[1] - box_world[1])
    su = c * dx + s * dy
    sv = -s * dx + c * dy
    hl = 0.5 * float(box_world[3])
    hw = 0.5 * float(box_world[4])
    vis_u = (1.0 if su > 0.0 else -1.0) if abs(su) > hl * 0.90 else 0.0
    vis_v = (1.0 if sv > 0.0 else -1.0) if abs(sv) > hw * 0.90 else 0.0
    if vis_u == 0.0 and vis_v == 0.0:
        vis_u = 1.0 if su >= 0.0 else -1.0
        vis_v = 1.0 if sv >= 0.0 else -1.0
    return vis_u, vis_v


def _accumulate_frame_geo_loss_and_grad(
    cx: float,
    cy: float,
    yaw: float,
    l: float,
    w: float,
    obs: _FrameObs,
    cfg: JointRefinerConfig,
) -> Tuple[float, float, float, float, float, float]:
    """Compute ``(loss, dcx, dcy, dyaw, dl, dw)`` for Closeness + Enclosure of one frame."""
    if obs.weight <= 0.0 or len(obs.all_pts_xy) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    c = math.cos(yaw)
    s = math.sin(yaw)
    hl = 0.5 * l
    hw = 0.5 * w
    loss = 0.0
    dcx = dcy = dyaw = dl = dw = 0.0

    # 1) Visible-face Closeness on outer visible shell points
    if cfg.w_close > 0.0 and len(obs.shell_pts_xy) > 0:
        dx = obs.shell_pts_xy[:, 0] - cx
        dy = obs.shell_pts_xy[:, 1] - cy
        u = c * dx + s * dy
        v = -s * dx + c * dy
        scale = cfg.w_close * obs.weight / float(len(u))

        gu = np.zeros_like(u)
        gv = np.zeros_like(v)
        su_sign, sv_sign = obs.vis_u, obs.vis_v
        if su_sign != 0.0 and sv_sign != 0.0:
            ru = u - su_sign * hl
            rv = v - sv_sign * hw
            hu, dhu = _pseudo_huber(ru, cfg.huber_close_m)
            hv, dhv = _pseudo_huber(rv, cfg.huber_close_m)
            beta = float(cfg.softmin_beta)
            # Numerically stable soft-min: min(hu, hv) - (1/beta)*log(1 + exp(-beta*|hu-hv|)) + ln(2)/beta
            m = np.minimum(hu, hv)
            diff = beta * (hu - hv)
            # pu = sigmoid(-diff) = 1 / (1 + exp(diff))
            diff_c = np.clip(diff, -40.0, 40.0)
            pu = 1.0 / (1.0 + np.exp(diff_c))
            pv = 1.0 - pu
            softmin = m - (1.0 / beta) * np.log1p(np.exp(-np.abs(diff_c))) + math.log(2.0) / beta
            loss += scale * float(np.sum(softmin))
            du_term = scale * pu * dhu
            dv_term = scale * pv * dhv
            gu += du_term
            gv += dv_term
            dl += -0.5 * su_sign * float(np.sum(du_term))
            dw += -0.5 * sv_sign * float(np.sum(dv_term))
        elif su_sign != 0.0:
            ru = u - su_sign * hl
            hu, dhu = _pseudo_huber(ru, cfg.huber_close_m)
            loss += scale * float(np.sum(hu))
            du_term = scale * dhu
            gu += du_term
            dl += -0.5 * su_sign * float(np.sum(du_term))
        elif sv_sign != 0.0:
            rv = v - sv_sign * hw
            hv, dhv = _pseudo_huber(rv, cfg.huber_close_m)
            loss += scale * float(np.sum(hv))
            dv_term = scale * dhv
            gv += dv_term
            dw += -0.5 * sv_sign * float(np.sum(dv_term))

        dcx += float(np.sum(-c * gu + s * gv))
        dcy += float(np.sum(-s * gu - c * gv))
        dyaw += float(np.sum(v * gu - u * gv))

    # 2) Enclosure on all cluster points (smooth positive overshoot + Pseudo-Huber)
    if cfg.w_enclose > 0.0 and len(obs.all_pts_xy) > 0:
        dx = obs.all_pts_xy[:, 0] - cx
        dy = obs.all_pts_xy[:, 1] - cy
        u = c * dx + s * dy
        v = -s * dx + c * dy
        scale = cfg.w_enclose * obs.weight / float(len(u))
        eps_abs = 1e-3
        kap = float(cfg.softplus_kappa)

        au = np.sqrt(u * u + eps_abs * eps_abs)
        av = np.sqrt(v * v + eps_abs * eps_abs)
        qu = au - hl
        qv = av - hw

        # Numerically stable softplus(kap * q) / kap
        kqu = np.clip(kap * qu, -40.0, 40.0)
        kqv = np.clip(kap * qv, -40.0, 40.0)
        eu = np.where(kap * qu > 40.0, qu, np.log1p(np.exp(kqu)) / kap)
        ev = np.where(kap * qv > 40.0, qv, np.log1p(np.exp(kqv)) / kap)
        sig_u = 1.0 / (1.0 + np.exp(-kqu))
        sig_v = 1.0 / (1.0 + np.exp(-kqv))

        he_u, dhe_u = _pseudo_huber(eu, cfg.huber_enclose_m)
        he_v, dhe_v = _pseudo_huber(ev, cfg.huber_enclose_m)
        loss += scale * float(np.sum(he_u + he_v))

        mu = scale * dhe_u * sig_u
        mv = scale * dhe_v * sig_v
        gu = mu * (u / au)
        gv = mv * (v / av)
        dl += -0.5 * float(np.sum(mu))
        dw += -0.5 * float(np.sum(mv))
        dcx += float(np.sum(-c * gu + s * gv))
        dcy += float(np.sum(-s * gu - c * gv))
        dyaw += float(np.sum(v * gu - u * gv))

    return loss, dcx, dcy, dyaw, dl, dw


def static_track_loss_and_grad(
    theta: np.ndarray,
    observations: Sequence[_FrameObs],
    init_pose: np.ndarray,
    prior_lw: Tuple[float, float],
    cfg: JointRefinerConfig,
) -> Tuple[float, np.ndarray]:
    """Exact objective and gradient for a stationary track: ``theta = [x, y, yaw, l, w]``."""
    cx, cy, yaw, l, w = [float(v) for v in theta[:5]]
    loss = 0.0
    grad = np.zeros(5, dtype=np.float64)

    total_w = max(1e-6, sum(o.weight for o in observations))
    for obs in observations:
        fl, dcx, dcy, dyaw, dl, dw = _accumulate_frame_geo_loss_and_grad(cx, cy, yaw, l, w, obs, cfg)
        inv = 1.0 / total_w
        loss += fl * inv
        grad[0] += dcx * inv
        grad[1] += dcy * inv
        grad[2] += dyaw * inv
        grad[3] += dl * inv
        grad[4] += dw * inv

    # Gentle prior on size & anchor on initial pose (stronger if any frame is user-pinned)
    any_pinned = any(o.pinned for o in observations)
    w_pos = cfg.w_pinned_pos if any_pinned else cfg.w_init_pos
    w_yaw = cfg.w_pinned_yaw if any_pinned else cfg.w_init_yaw
    dx0, dy0, dyaw0 = cx - float(init_pose[0]), cy - float(init_pose[1]), yaw - float(init_pose[2])
    loss += w_pos * (dx0 * dx0 + dy0 * dy0) + w_yaw * (dyaw0 * dyaw0)
    grad[0] += 2.0 * w_pos * dx0
    grad[1] += 2.0 * w_pos * dy0
    grad[2] += 2.0 * w_yaw * dyaw0

    dl0, dw0 = l - float(prior_lw[0]), w - float(prior_lw[1])
    loss += cfg.w_prior_size * (dl0 * dl0 + dw0 * dw0)
    grad[3] += 2.0 * cfg.w_prior_size * dl0
    grad[4] += 2.0 * cfg.w_prior_size * dw0

    if not cfg.optimize_size:
        grad[3] = 0.0
        grad[4] = 0.0
    return float(loss), grad


def moving_track_loss_and_grad(
    theta: np.ndarray,
    observations: Sequence[_FrameObs],
    align_mask: Sequence[bool],
    prior_lw: Tuple[float, float],
    cfg: JointRefinerConfig,
) -> Tuple[float, np.ndarray]:
    """Exact objective and gradient for a moving track: ``theta = [x_0, y_0, yaw_0, ..., l, w]``."""
    T = len(observations)
    l = float(theta[3 * T])
    w = float(theta[3 * T + 1])
    poses = theta[: 3 * T].reshape(T, 3)  # (T, 3): x, y, yaw (unwrapped)
    loss = 0.0
    grad = np.zeros_like(theta, dtype=np.float64)
    g_poses = grad[: 3 * T].reshape(T, 3)

    n_obs = max(1, sum(1 for o in observations if o.weight > 0.0))
    inv_n = 1.0 / float(n_obs)

    # 1 & 2) Per-frame Closeness + Enclosure + Init/Pinned Anchor
    for t, obs in enumerate(observations):
        cx, cy, yaw = float(poses[t, 0]), float(poses[t, 1]), float(poses[t, 2])
        if obs.weight > 0.0 and len(obs.all_pts_xy) > 0:
            fl, dcx, dcy, dyaw, dl, dw = _accumulate_frame_geo_loss_and_grad(cx, cy, yaw, l, w, obs, cfg)
            loss += fl * inv_n
            g_poses[t, 0] += dcx * inv_n
            g_poses[t, 1] += dcy * inv_n
            g_poses[t, 2] += dyaw * inv_n
            grad[3 * T] += dl * inv_n
            grad[3 * T + 1] += dw * inv_n

            w_p = cfg.w_pinned_pos if obs.pinned else cfg.w_init_pos
            w_y = cfg.w_pinned_yaw if obs.pinned else cfg.w_init_yaw
            dx0 = cx - float(obs.init_world[0])
            dy0 = cy - float(obs.init_world[1])
            dyaw0 = yaw - float(obs.init_world[6])
            loss += inv_n * (w_p * (dx0 * dx0 + dy0 * dy0) + w_y * (dyaw0 * dyaw0))
            g_poses[t, 0] += 2.0 * inv_n * w_p * dx0
            g_poses[t, 1] += 2.0 * inv_n * w_p * dy0
            g_poses[t, 2] += 2.0 * inv_n * w_y * dyaw0
        elif obs.pinned:
            dx0 = cx - float(obs.init_world[0])
            dy0 = cy - float(obs.init_world[1])
            dyaw0 = yaw - float(obs.init_world[6])
            loss += cfg.w_pinned_pos * (dx0 * dx0 + dy0 * dy0) + cfg.w_pinned_yaw * (dyaw0 * dyaw0)
            g_poses[t, 0] += 2.0 * cfg.w_pinned_pos * dx0
            g_poses[t, 1] += 2.0 * cfg.w_pinned_pos * dy0
            g_poses[t, 2] += 2.0 * cfg.w_pinned_yaw * dyaw0

    # 3) CTRV Kinematic Smoothness (zero lateral slip + smooth forward speed + smooth turn rate)
    # All three terms vanish identically on BOTH straight lines AND constant-radius circular turns!
    if T >= 2 and (cfg.w_smooth_lat > 0.0 or cfg.w_smooth_spd > 0.0 or cfg.w_smooth_yaw > 0.0):
        # Precompute per-step tangential displacement f_t and lateral slip n_t
        dts = np.array([max(0.1, float(observations[t + 1].time_s - observations[t].time_s)) for t in range(T - 1)])
        dx_arr = poses[1:, 0] - poses[:-1, 0]
        dy_arr = poses[1:, 1] - poses[:-1, 1]
        psi_mid = 0.5 * (poses[:-1, 2] + poses[1:, 2])
        cm = np.cos(psi_mid)
        sm = np.sin(psi_mid)
        f_arr = cm * dx_arr + sm * dy_arr
        n_arr = -sm * dx_arr + cm * dy_arr
        spd_arr = f_arr / dts

        # 3a) Zero lateral slip: sum n_t^2 (only on steps where object is moving)
        if cfg.w_smooth_lat > 0.0:
            w_lat = cfg.w_smooth_lat / float(T - 1)
            for t in range(T - 1):
                nt = float(n_arr[t])
                ft = float(f_arr[t])
                loss += w_lat * (nt * nt)
                gn = 2.0 * w_lat * nt
                # dn/ddx = -sm, dn/ddy = cm, dn/dpsi_mid = -ft
                g_poses[t + 1, 0] += gn * (-float(sm[t]))
                g_poses[t, 0] -= gn * (-float(sm[t]))
                g_poses[t + 1, 1] += gn * float(cm[t])
                g_poses[t, 1] -= gn * float(cm[t])
                gpsi = 0.5 * gn * (-ft)
                g_poses[t, 2] += gpsi
                g_poses[t + 1, 2] += gpsi

        # 3b) Smooth forward speed: sum (spd_{t+1} - spd_t)^2
        if T >= 3 and cfg.w_smooth_spd > 0.0:
            w_spd = cfg.w_smooth_spd / float(T - 2)
            for t in range(T - 2):
                ds = float(spd_arr[t + 1] - spd_arr[t])
                loss += w_spd * (ds * ds)
                g_ds = 2.0 * w_spd * ds
                for k, sgn in ((t + 1, 1.0), (t, -1.0)):
                    gf = sgn * g_ds / float(dts[k])
                    # df/ddx = cm, df/ddy = sm, df/dpsi_mid = n_k
                    g_poses[k + 1, 0] += gf * float(cm[k])
                    g_poses[k, 0] -= gf * float(cm[k])
                    g_poses[k + 1, 1] += gf * float(sm[k])
                    g_poses[k, 1] -= gf * float(sm[k])
                    gpsi = 0.5 * gf * float(n_arr[k])
                    g_poses[k, 2] += gpsi
                    g_poses[k + 1, 2] += gpsi

        # 3c) Smooth turn rate (angular acceleration): sum (omega_{t+1} - omega_t)^2
        if T >= 3 and cfg.w_smooth_yaw > 0.0:
            ws_y = cfg.w_smooth_yaw / float(T - 2)
            for t in range(1, T - 1):
                inv0, inv1 = 1.0 / float(dts[t - 1]), 1.0 / float(dts[t])
                ayaw = (poses[t + 1, 2] - poses[t, 2]) * inv1 - (poses[t, 2] - poses[t - 1, 2]) * inv0
                loss += ws_y * (ayaw * ayaw)
                g_poses[t + 1, 2] += 2.0 * ws_y * ayaw * inv1
                g_poses[t, 2] -= 2.0 * ws_y * ayaw * (inv0 + inv1)
                g_poses[t - 1, 2] += 2.0 * ws_y * ayaw * inv0

    # 3d) Gentle Cartesian acceleration regularization (keeps gap positions well-conditioned)
    if T >= 3 and cfg.w_smooth_pos > 0.0:
        ws_p = cfg.w_smooth_pos / float(T - 2)
        for t in range(1, T - 1):
            dt0 = max(0.1, float(observations[t].time_s - observations[t - 1].time_s))
            dt1 = max(0.1, float(observations[t + 1].time_s - observations[t].time_s))
            inv0, inv1 = 1.0 / dt0, 1.0 / dt1
            ax = (poses[t + 1, 0] - poses[t, 0]) * inv1 - (poses[t, 0] - poses[t - 1, 0]) * inv0
            ay = (poses[t + 1, 1] - poses[t, 1]) * inv1 - (poses[t, 1] - poses[t - 1, 1]) * inv0
            loss += ws_p * (ax * ax + ay * ay)
            g_poses[t + 1, 0] += 2.0 * ws_p * ax * inv1
            g_poses[t + 1, 1] += 2.0 * ws_p * ay * inv1
            g_poses[t, 0] -= 2.0 * ws_p * ax * (inv0 + inv1)
            g_poses[t, 1] -= 2.0 * ws_p * ay * (inv0 + inv1)
            g_poses[t - 1, 0] += 2.0 * ws_p * ax * inv0
            g_poses[t - 1, 1] += 2.0 * ws_p * ay * inv0

    # 4) Speed-gated Kinematic Heading-Velocity Alignment
    if T >= 3 and cfg.w_align > 0.0:
        n_al = sum(1 for m in align_mask if m)
        if n_al > 0:
            wa = cfg.w_align / float(n_al)
            eps_v = 0.05
            for t in range(1, T - 1):
                if not align_mask[t]:
                    continue
                dx = float(poses[t + 1, 0] - poses[t - 1, 0])
                dy = float(poses[t + 1, 1] - poses[t - 1, 1])
                r = math.hypot(dx, dy + 0.0)
                r_s = math.sqrt(dx * dx + dy * dy + eps_v * eps_v)
                ux, uy = dx / r_s, dy / r_s
                cyaw = math.cos(float(poses[t, 2]))
                syaw = math.sin(float(poses[t, 2]))
                dot = cyaw * ux + syaw * uy
                loss += wa * (1.0 - dot)
                # d(1 - dot)/dyaw = sin(yaw)*ux - cos(yaw)*uy
                g_poses[t, 2] += wa * (syaw * ux - cyaw * uy)
                # d(1 - dot)/d(dx, dy) = -(1/r_s) * ([cyaw, syaw] - dot * [ux, uy])
                gdx = -wa * (cyaw - dot * ux) / r_s
                gdy = -wa * (syaw - dot * uy) / r_s
                g_poses[t + 1, 0] += gdx
                g_poses[t + 1, 1] += gdy
                g_poses[t - 1, 0] -= gdx
                g_poses[t - 1, 1] -= gdy

    # 5) Gentle prior pull on (l, w)
    dl0 = l - float(prior_lw[0])
    dw0 = w - float(prior_lw[1])
    loss += cfg.w_prior_size * (dl0 * dl0 + dw0 * dw0)
    grad[3 * T] += 2.0 * cfg.w_prior_size * dl0
    grad[3 * T + 1] += 2.0 * cfg.w_prior_size * dw0

    if not cfg.optimize_size:
        grad[3 * T] = 0.0
        grad[3 * T + 1] = 0.0
    return float(loss), grad


def _extract_object_points(
    frame_pts: np.ndarray,
    box7_lidar: np.ndarray,
    other_boxes_lidar: Sequence[np.ndarray],
    cfg: JointRefinerConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract non-ground object points ``(all_xy, shell_xy)`` in LiDAR XY coordinates."""
    if frame_pts is None or len(frame_pts) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    cx, cy, cz, l, w, h, yaw = [float(v) for v in box7_lidar[:7]]
    rad = 0.5 * math.hypot(l, w) + float(cfg.crop_margin_xy_m) + 0.3
    dx = frame_pts[:, 0] - cx
    dy = frame_pts[:, 1] - cy
    near = (dx * dx + dy * dy) <= (rad * rad)
    pts = np.asarray(frame_pts[near, :3], dtype=np.float64)
    if len(pts) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    # Vertical band above road bottom and below roof + slack
    z_bot = cz - 0.5 * h
    z_top = cz + 0.5 * h
    pts = pts[(pts[:, 2] >= z_bot + cfg.ground_clear_m) & (pts[:, 2] <= z_top + 0.35)]
    if len(pts) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    # Exclude points belonging to neighbouring tracks (crucial for parked rows!)
    if other_boxes_lidar:
        box9s = [
            np.array([o[0], o[1], o[2], o[3], o[4], o[5], o[6], 0.0, 0.0], dtype=np.float64)
            for o in other_boxes_lidar
            if math.hypot(float(o[0]) - cx, float(o[1]) - cy) <= rad + 8.0
        ]
        if box9s:
            pts = without_boxes(pts, box9s, float(cfg.exclude_other_margin_m))
    if len(pts) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    box9 = np.array([cx, cy, cz, l, w, h, yaw, 0.0, 0.0], dtype=np.float64)
    in_mask = points_in_box(pts, box9, float(cfg.crop_margin_xy_m))
    pts = pts[in_mask]
    if len(pts) < cfg.min_pts_per_obs_frame:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty

    xy = pts[:, :2]
    shell_idx = _select_visible_shell(xy, bin_deg=cfg.shell_az_bin_deg)
    shell_xy = xy[shell_idx]

    if len(xy) > cfg.max_pts_per_frame:
        step = max(1, len(xy) // cfg.max_pts_per_frame)
        xy = xy[::step][: cfg.max_pts_per_frame]
    if len(shell_xy) > cfg.max_pts_per_frame:
        step = max(1, len(shell_xy) // cfg.max_pts_per_frame)
        shell_xy = shell_xy[::step][: cfg.max_pts_per_frame]
    return xy, shell_xy


def _xy_lidar_to_world(xy: np.ndarray, T_l2g: np.ndarray) -> np.ndarray:
    if len(xy) == 0:
        return xy
    R = T_l2g[:2, :2]
    t = T_l2g[:2, 3]
    return xy @ R.T + t


def _unwrap_yaws(yaws: Sequence[float]) -> np.ndarray:
    out = np.asarray(yaws, dtype=np.float64).copy()
    for i in range(1, len(out)):
        diff = wrap_angle(float(out[i] - out[i - 1]))
        out[i] = out[i - 1] + diff
    return out


def refine_tracks_jointly(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    points_by_frame: Mapping[int, np.ndarray],
    poses_by_frame: Mapping[int, Optional[np.ndarray]],
    class_priors: Mapping[str, Sequence[float]],
    size_bounds: Mapping[str, Tuple[float, float]],
    *,
    cfg: Optional[JointRefinerConfig] = None,
    pinned_by_track: Optional[Mapping[int, Set[int]]] = None,
    frame_times_s: Optional[Mapping[int, float]] = None,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], Dict[str, int]]:
    """Refine per-track poses and shared dimensions via analytical L-BFGS-B.

    Returns ``(updated_preds_by_frame, stats_dict)``. Tracks that fail safety gates (drift limit,
    insufficient points, or worsened free-space check) are kept strictly unchanged.
    """
    cfg = cfg or JointRefinerConfig()
    stats = {"considered": 0, "refined_static": 0, "refined_moving": 0, "rejected": 0}
    if not preds_by_frame or (not cfg.optimize_static and not cfg.optimize_moving):
        return preds_by_frame, stats

    order = sorted(preds_by_frame.keys())
    pos_of_f = {f: i for i, f in enumerate(order)}
    poses: Dict[int, np.ndarray] = {}
    for f in order:
        p = poses_by_frame.get(f)
        poses[f] = np.eye(4, dtype=np.float64) if p is None else np.asarray(p, dtype=np.float64)

    # Precompute box7 per frame & optional free-space ray index lazily
    boxes_by_frame: Dict[int, List[np.ndarray]] = {
        f: [cuboid_to_box7(p) for p in preds_by_frame[f]] for f in order
    }
    ray_indices: Dict[int, FrameRayIndex] = {}

    def _ray_idx(f: int) -> Optional[FrameRayIndex]:
        if not cfg.use_free_space_verify:
            return None
        if f not in ray_indices:
            pts = points_by_frame.get(f)
            ray_indices[f] = build_frame_ray_index(pts) if pts is not None and len(pts) else FrameRayIndex(
                np.empty(0), np.empty((0, 3)), np.empty(0)
            )
        return ray_indices[f]

    # Group predictions by track_id
    tracks: Dict[int, List[Tuple[int, int, CuboidPrediction3D]]] = {}
    for f in order:
        for idx, p in enumerate(preds_by_frame[f]):
            if p.track_id > 0:
                tracks.setdefault(int(p.track_id), []).append((f, idx, p))

    out: Dict[int, List[CuboidPrediction3D]] = {f: list(ps) for f, ps in preds_by_frame.items()}
    enabled_set = {c.strip().lower() for c in cfg.enabled_classes}

    for tid, items in tracks.items():
        if len(items) < cfg.min_track_frames:
            continue
        cls_low = items[0][2].cls_type.strip().lower()
        if cls_low not in enabled_set or cls_low not in class_priors:
            continue
        stats["considered"] += 1

        prior_l, prior_w = float(class_priors[cls_low][0]), float(class_priors[cls_low][1])
        lo_s, hi_s = size_bounds.get(cls_low, (0.75, 1.30))
        l_bounds = (prior_l * float(lo_s), prior_l * float(hi_s))
        w_bounds = (prior_w * float(lo_s), prior_w * float(hi_s))
        pinned_frames = pinned_by_track.get(tid, set()) if pinned_by_track else set()

        obs_list: List[_FrameObs] = []
        total_pts = 0
        pt_cap = 200.0 if cls_low in ("car", "truck", "bus", "trailer", "construction_vehicle") else 50.0
        for f, idx, pred in items:
            b_l = boxes_by_frame[f][idx]
            T = poses[f]
            b_w = box_to_world(b_l, T)
            others = [boxes_by_frame[f][j] for j in range(len(boxes_by_frame[f])) if j != idx]
            pts_f = points_by_frame.get(f)
            all_xy_l, shell_xy_l = _extract_object_points(pts_f, b_l, others, cfg)
            n_pt = len(all_xy_l)
            total_pts += n_pt
            all_xy_w = _xy_lidar_to_world(all_xy_l, T)
            shell_xy_w = _xy_lidar_to_world(shell_xy_l, T)
            sensor_w = T[:2, 3].copy()
            vis_u, vis_v = _visible_face_signs(b_w, sensor_w)
            is_interp = bool(pred.occluded or (pred.attributes or {}).get("interp") == "1")
            w_f = (
                0.0
                if (n_pt == 0 or is_interp)
                else min(1.0, math.log1p(n_pt) / math.log1p(pt_cap)) * (0.4 + 0.6 * float(np.clip(pred.confidence, 0.0, 1.0)))
            )
            t_s = float(frame_times_s[f]) if (frame_times_s and f in frame_times_s) else 0.5 * float(pos_of_f[f])
            obs_list.append(
                _FrameObs(
                    seq_idx=pos_of_f[f],
                    frame_id=f,
                    pred_idx=idx,
                    time_s=t_s,
                    init_world=b_w,
                    sensor_world_xy=sensor_w,
                    all_pts_xy=all_xy_w,
                    shell_pts_xy=shell_xy_w,
                    vis_u=vis_u,
                    vis_v=vis_v,
                    weight=w_f,
                    pinned=(f in pinned_frames),
                )
            )

        if total_pts < cfg.min_total_pts:
            continue

        # Determine static vs moving from world centers
        centers = np.asarray([o.init_world[:2] for o in obs_list], dtype=np.float64)
        med_c = np.median(centers, axis=0)
        max_dev = float(np.max(np.linalg.norm(centers - med_c, axis=1)))
        is_static = max_dev <= float(cfg.static_spread_m)

        init_l = float(np.clip(np.median([o.init_world[3] for o in obs_list]), l_bounds[0], l_bounds[1]))
        init_w = float(np.clip(np.median([o.init_world[4] for o in obs_list]), w_bounds[0], w_bounds[1]))

        # Check if pooled multi-frame points observe enough span to safely optimize size
        allow_size = bool(cfg.optimize_size)
        if allow_size:
            spans_u, spans_v = [], []
            for o in obs_list:
                if len(o.all_pts_xy) == 0:
                    continue
                c0, s0 = math.cos(float(o.init_world[6])), math.sin(float(o.init_world[6]))
                dx = o.all_pts_xy[:, 0] - float(o.init_world[0])
                dy = o.all_pts_xy[:, 1] - float(o.init_world[1])
                spans_u.append(c0 * dx + s0 * dy)
                spans_v.append(-s0 * dx + c0 * dy)
            if spans_u:
                pu_all = np.concatenate(spans_u)
                pv_all = np.concatenate(spans_v)
                obs_l_span = float(np.percentile(pu_all, 98) - np.percentile(pu_all, 2))
                obs_w_span = float(np.percentile(pv_all, 98) - np.percentile(pv_all, 2))
                if obs_l_span < cfg.min_size_obs_share * prior_l and obs_w_span < cfg.min_size_obs_share * prior_w:
                    allow_size = False
            else:
                allow_size = False

        local_cfg = dataclasses.replace(cfg, optimize_size=allow_size)
        max_yaw_rad = math.radians(float(cfg.max_yaw_shift_deg))

        if is_static:
            if not cfg.optimize_static:
                continue
            yaws_unw = _unwrap_yaws([float(o.init_world[6]) for o in obs_list])
            init_yaw = float(np.median(yaws_unw))
            init_pose = np.array([float(med_c[0]), float(med_c[1]), init_yaw], dtype=np.float64)
            x0 = np.array([init_pose[0], init_pose[1], init_pose[2], init_l, init_w], dtype=np.float64)
            bounds = [
                (init_pose[0] - cfg.max_center_shift_m, init_pose[0] + cfg.max_center_shift_m),
                (init_pose[1] - cfg.max_center_shift_m, init_pose[1] + cfg.max_center_shift_m),
                (init_pose[2] - max_yaw_rad, init_pose[2] + max_yaw_rad),
                l_bounds if allow_size else (init_l, init_l),
                w_bounds if allow_size else (init_w, init_w),
            ]
            res = minimize(
                static_track_loss_and_grad,
                x0,
                args=(obs_list, init_pose, (prior_l, prior_w), local_cfg),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": int(cfg.max_iter), "ftol": 1e-7},
            )
            if not np.all(np.isfinite(res.x)):
                stats["rejected"] += 1
                continue
            new_world_boxes = []
            for o in obs_list:
                bw = o.init_world.copy()
                bw[0], bw[1], bw[3], bw[4], bw[6] = (
                    float(res.x[0]),
                    float(res.x[1]),
                    float(res.x[3]),
                    float(res.x[4]),
                    wrap_angle(float(res.x[2])),
                )
                new_world_boxes.append(bw)
        else:
            if not cfg.optimize_moving:
                continue
            T = len(obs_list)
            yaws_unw = _unwrap_yaws([float(o.init_world[6]) for o in obs_list])
            for o, yu in zip(obs_list, yaws_unw):
                o.init_world[6] = float(yu)

            align_mask = [False] * T
            for t in range(1, T - 1):
                dt_span = max(0.2, float(obs_list[t + 1].time_s - obs_list[t - 1].time_s))
                spd = float(np.linalg.norm(obs_list[t + 1].init_world[:2] - obs_list[t - 1].init_world[:2])) / dt_span
                if spd >= cfg.align_min_speed_mps:
                    align_mask[t] = True

            x0 = np.zeros(3 * T + 2, dtype=np.float64)
            bounds: List[Tuple[float, float]] = []
            for t, o in enumerate(obs_list):
                x0[3 * t] = float(o.init_world[0])
                x0[3 * t + 1] = float(o.init_world[1])
                x0[3 * t + 2] = float(o.init_world[6])
                shift_lim = cfg.max_center_shift_m if o.weight > 0.0 else max(1.5, 2.0 * cfg.max_center_shift_m)
                yaw_lim = max_yaw_rad if o.weight > 0.0 else math.radians(35.0)
                bounds.append((x0[3 * t] - shift_lim, x0[3 * t] + shift_lim))
                bounds.append((x0[3 * t + 1] - shift_lim, x0[3 * t + 1] + shift_lim))
                bounds.append((x0[3 * t + 2] - yaw_lim, x0[3 * t + 2] + yaw_lim))
            x0[3 * T] = init_l
            x0[3 * T + 1] = init_w
            bounds.append(l_bounds if allow_size else (init_l, init_l))
            bounds.append(w_bounds if allow_size else (init_w, init_w))

            res = minimize(
                moving_track_loss_and_grad,
                x0,
                args=(obs_list, align_mask, (prior_l, prior_w), local_cfg),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options={"maxiter": int(cfg.max_iter), "ftol": 1e-7},
            )
            if not np.all(np.isfinite(res.x)):
                stats["rejected"] += 1
                continue
            new_l, new_w = float(res.x[3 * T]), float(res.x[3 * T + 1])
            new_world_boxes = []
            for t, o in enumerate(obs_list):
                bw = o.init_world.copy()
                bw[0], bw[1], bw[3], bw[4], bw[6] = (
                    float(res.x[3 * t]),
                    float(res.x[3 * t + 1]),
                    new_l,
                    new_w,
                    wrap_angle(float(res.x[3 * t + 2])),
                )
                new_world_boxes.append(bw)

        # Ground-truth-free WYSIWYG free-space verification across sampled observed frames
        if cfg.use_free_space_verify:
            obs_with_pts = [k for k, o in enumerate(obs_list) if o.weight > 0.0]
            sample_k = obs_with_pts[:: max(1, len(obs_with_pts) // 6)][:6]
            fpen_old = 0.0
            fpen_new = 0.0
            for k in sample_k:
                f = obs_list[k].frame_id
                ri = _ray_idx(f)
                if ri is None or len(ri.az_sorted) == 0:
                    continue
                b_old_l = boxes_by_frame[f][obs_list[k].pred_idx]
                b_new_l = box_from_world(new_world_boxes[k], poses[f])
                wedge = slice_wedge_rays(ri, b_old_l[:2], max(float(b_old_l[3]), float(b_old_l[4])) * 0.85 + 2.0)
                if len(wedge) > 0:
                    fpen_old += free_space_ray_penalty(b_old_l, wedge)
                    fpen_new += free_space_ray_penalty(b_new_l, wedge)
            if sample_k and (fpen_new - fpen_old) / float(len(sample_k)) > float(cfg.free_space_verify_tol):
                stats["rejected"] += 1
                continue

        # Commit refined world boxes back to each frame's LiDAR coordinates
        for o, bw in zip(obs_list, new_world_boxes):
            b_l = box_from_world(bw, poses[o.frame_id])
            orig_pred = out[o.frame_id][o.pred_idx]
            new_pts = box7_to_cvat_cuboid16(b_l)
            # Preserve existing pitch/roll (indices 3, 4) if any
            new_pts[3] = float(orig_pred.cuboid_points[3])
            new_pts[4] = float(orig_pred.cuboid_points[4])
            out[o.frame_id][o.pred_idx] = dataclasses.replace(
                orig_pred,
                cuboid_points=new_pts,
                heading_points=(
                    box7_to_heading_cuboid16(b_l) if orig_pred.heading_points is not None else None
                ),
            )
        if is_static:
            stats["refined_static"] += 1
        else:
            stats["refined_moving"] += 1

    return out, stats
