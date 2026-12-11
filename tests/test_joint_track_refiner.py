"""Unit tests for analytical L-BFGS-B joint track registration (Paper A, arXiv:2609.34103)."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy.optimize import check_grad

from app.modules.lidar_3d.joint_track_refiner import (
    JointRefinerConfig,
    _FrameObs,
    moving_track_loss_and_grad,
    refine_tracks_jointly,
    static_track_loss_and_grad,
)
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16


def _sample_visible_l_points(
    cx: float, cy: float, yaw: float, l: float, w: float, sensor_xy: np.ndarray, n: int = 40
) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    d = sensor_xy - np.array([cx, cy])
    su = c * d[0] + s * d[1]
    sv = -s * d[0] + c * d[1]
    u_face = (0.5 * l) if su >= 0 else (-0.5 * l)
    v_face = (0.5 * w) if sv >= 0 else (-0.5 * w)
    pts_u = np.column_stack([np.full(n // 2, u_face), np.linspace(-0.48 * w, 0.48 * w, n // 2)])
    pts_v = np.column_stack([np.linspace(-0.48 * l, 0.48 * l, n // 2), np.full(n // 2, v_face)])
    loc = np.vstack([pts_u, pts_v])
    return loc @ R.T + np.array([cx, cy])


class TestJointTrackRefiner(unittest.TestCase):
    def test_analytical_gradients_match_finite_differences_static_and_moving(self) -> None:
        cfg = JointRefinerConfig(optimize_size=True)
        obs_list = []
        for t in range(4):
            cx, cy, yaw = 10.0 + 2.0 * t, 4.0 + 0.4 * t * t, 0.2 + 0.1 * t
            sensor = np.array([0.0, 0.0])
            pts = _sample_visible_l_points(cx, cy, yaw, 4.6, 2.0, sensor, n=24)
            obs_list.append(
                _FrameObs(
                    seq_idx=t,
                    frame_id=t,
                    pred_idx=0,
                    time_s=0.5 * t,
                    init_world=np.array([cx + 0.15, cy - 0.12, -1.0, 4.3, 1.85, 1.6, yaw + 0.08]),
                    sensor_world_xy=sensor,
                    all_pts_xy=pts,
                    shell_pts_xy=pts[:16],
                    vis_u=-1.0,
                    vis_v=-1.0,
                    weight=0.8 if t != 2 else 0.0,  # include a missing/occluded frame at t=2!
                    pinned=(t == 0),
                )
            )

        # 1) Static 5-DoF gradient check
        theta_s = np.array([10.2, 4.1, 0.25, 4.4, 1.9], dtype=np.float64)
        init_pose = np.array([10.0, 4.0, 0.2], dtype=np.float64)
        err_s = check_grad(
            lambda x: static_track_loss_and_grad(x, obs_list[:2], init_pose, (4.6, 2.0), cfg)[0],
            lambda x: static_track_loss_and_grad(x, obs_list[:2], init_pose, (4.6, 2.0), cfg)[1],
            theta_s,
        )
        self.assertLess(err_s, 1e-4)

        # 2) Moving (3T + 2)-DoF gradient check (with smoothness + alignment + missing frame)
        theta_m = np.array(
            [10.1, 4.1, 0.22, 12.1, 4.5, 0.31, 14.0, 5.5, 0.40, 16.2, 7.5, 0.49, 4.4, 1.9],
            dtype=np.float64,
        )
        align_mask = [False, True, True, False]
        err_m = check_grad(
            lambda x: moving_track_loss_and_grad(x, obs_list, align_mask, (4.6, 2.0), cfg)[0],
            lambda x: moving_track_loss_and_grad(x, obs_list, align_mask, (4.6, 2.0), cfg)[1],
            theta_m,
        )
        self.assertLess(err_m, 1e-4)

    def test_static_pooled_multiframe_recovers_true_center_and_size(self) -> None:
        # Parked car at world (15.0, 3.0), true size (4.8, 2.0), yaw = 0.0.
        # Ego drives past from x=0 to x=30, seeing front at frames 0-1 and rear at frames 3-4!
        # Coarse initial box is shifted +0.35 m and undersized (4.2, 1.78).
        true_l, true_w, true_h = 4.8, 2.0, 1.6
        preds_by_frame = {}
        points_by_frame = {}
        poses_by_frame = {}
        for f in range(5):
            ego_x = 7.0 * f
            T_l2g = np.eye(4, dtype=np.float64)
            T_l2g[0, 3] = ego_x
            poses_by_frame[f] = T_l2g
            sensor_w = np.array([ego_x, 0.0])
            pts_w = _sample_visible_l_points(15.0, 3.0, 0.0, true_l, true_w, sensor_w, n=48)
            pts_l = np.column_stack([pts_w[:, 0] - ego_x, pts_w[:, 1], np.full(len(pts_w), -0.9)])
            points_by_frame[f] = pts_l.astype(np.float32)

            coarse_l = [15.30 - ego_x, 3.22, -1.0, 4.20, 1.78, true_h, 0.08]
            preds_by_frame[f] = [
                CuboidPrediction3D(
                    cls_type="car",
                    cuboid_points=box7_to_cvat_cuboid16(coarse_l),
                    heading_points=None,
                    confidence=0.85,
                    track_id=7,
                    occluded=False,
                    attributes={},
                    num_pts=48,
                )
            ]

        refined, stats = refine_tracks_jointly(
            preds_by_frame,
            points_by_frame,
            poses_by_frame,
            class_priors={"car": [4.62, 1.98, 1.64]},
            size_bounds={"car": (0.82, 1.18)},
            cfg=JointRefinerConfig(use_free_space_verify=False),
        )
        self.assertEqual(stats["refined_static"], 1)
        # Verify EVERY frame f=0..4 (including non-identity ego poses ego_x=7..28 m!) maps back accurately!
        for f in range(5):
            ego_x = 7.0 * f
            out_f = refined[f][0].cuboid_points
            self.assertAlmostEqual(float(out_f[0]), 15.0 - ego_x, delta=0.12)
            self.assertAlmostEqual(float(out_f[1]), 3.0, delta=0.12)
            self.assertAlmostEqual(float(out_f[6]), true_l, delta=0.15)
            self.assertAlmostEqual(float(out_f[7]), true_w, delta=0.12)
            self.assertLess(abs(float(out_f[5])), math.radians(3.0))

    def test_moving_curved_occlusion_interpolation_beats_linear(self) -> None:
        # Car turning along a circular arc R=15 m, angle theta(t) = 0.25*t for t=0..5;
        # Frames t=2, 3 are occluded (0 points, linearly initialized across the chord!).
        R_arc = 15.0
        preds_by_frame, points_by_frame, poses_by_frame = {}, {}, {}
        true_xy = {}
        for f in range(6):
            th = 0.25 * f
            cx = R_arc * math.sin(th)
            cy = R_arc * (1.0 - math.cos(th)) + 5.0
            yaw = th
            true_xy[f] = (cx, cy, yaw)
            poses_by_frame[f] = np.eye(4, dtype=np.float64)
            if f in (2, 3):
                # Straight-line initialization between frame 1 and frame 4 (chord error!)
                a = (f - 1) / 3.0
                x1, y1, yaw1 = R_arc * math.sin(0.25), R_arc * (1.0 - math.cos(0.25)) + 5.0, 0.25
                x4, y4, yaw4 = R_arc * math.sin(1.00), R_arc * (1.0 - math.cos(1.00)) + 5.0, 1.00
                init_box = [(1 - a) * x1 + a * x4, (1 - a) * y1 + a * y4, -1.0, 4.6, 2.0, 1.6, (1 - a) * yaw1 + a * yaw4]
                points_by_frame[f] = np.empty((0, 3), dtype=np.float32)
                occ = True
                npts = 0
            else:
                pts_w = _sample_visible_l_points(cx, cy, yaw, 4.6, 2.0, np.array([0.0, 0.0]), n=40)
                points_by_frame[f] = np.column_stack([pts_w, np.full(len(pts_w), -0.9)]).astype(np.float32)
                init_box = [cx, cy, -1.0, 4.6, 2.0, 1.6, yaw]
                occ = False
                npts = 40
            preds_by_frame[f] = [
                CuboidPrediction3D(
                    cls_type="car",
                    cuboid_points=box7_to_cvat_cuboid16(init_box),
                    heading_points=None,
                    confidence=0.85,
                    track_id=11,
                    occluded=occ,
                    attributes={},
                    num_pts=npts,
                )
            ]

        lin_err = float(np.mean([
            math.hypot(preds_by_frame[f][0].cuboid_points[0] - true_xy[f][0], preds_by_frame[f][0].cuboid_points[1] - true_xy[f][1])
            for f in (2, 3)
        ]))
        refined, stats = refine_tracks_jointly(
            preds_by_frame,
            points_by_frame,
            poses_by_frame,
            class_priors={"car": [4.62, 1.98, 1.64]},
            size_bounds={"car": (0.82, 1.18)},
            cfg=JointRefinerConfig(optimize_size=False, use_free_space_verify=False),
        )
        self.assertEqual(stats["refined_moving"], 1)
        ref_err = float(np.mean([
            math.hypot(refined[f][0].cuboid_points[0] - true_xy[f][0], refined[f][0].cuboid_points[1] - true_xy[f][1])
            for f in (2, 3)
        ]))
        # C2 smoothness optimization slashes curved-gap chord error drastically!
        self.assertGreater(lin_err, 0.5)
        self.assertLess(ref_err, 0.35 * lin_err)

    def test_cubic_hermite_curved_turn_beats_linear_and_falls_back_when_static(self) -> None:
        from app.modules.lidar_3d.track_math import cubic_hermite_xy_yaw

        # Quarter-circle turn of radius 10 m over dt = 2.0 s: p0=(10, 0), v0=(0, 7.85), p1=(0, 10), v1=(-7.85, 0)
        R = 10.0
        dt = 2.0
        spd = (0.5 * math.pi * R) / dt
        xy, yaws = cubic_hermite_xy_yaw(
            [10.0, 0.0], [0.0, spd], math.pi / 2.0,
            [0.0, 10.0], [-spd, 0.0], math.pi,
            dt, [0.5],
        )
        # True midpoint on circle is (10*cos(45°), 10*sin(45°)) = (7.071, 7.071); linear is (5.0, 5.0)!
        lin_err = math.hypot(5.0 - 7.071, 5.0 - 7.071)
        herm_err = math.hypot(float(xy[0, 0]) - 7.071, float(xy[0, 1]) - 7.071)
        self.assertGreater(lin_err, 2.5)
        self.assertLess(herm_err, 0.35)
        # Static fallback (speed < 0.8 m/s) stays strictly linear
        xy_s, _ = cubic_hermite_xy_yaw([1.0, 2.0], [0.1, 0.0], 0.0, [1.2, 2.0], [0.1, 0.0], 0.0, 2.0, [0.5])
        np.testing.assert_allclose(xy_s[0], [1.1, 2.0], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
