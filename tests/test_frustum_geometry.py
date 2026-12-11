"""Unit tests for FGR (ICRA 2021) + SLF (ECCV 2024) frustum geometry primitives."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.frustum_geometry import (
    adaptive_region_grow,
    build_camera_occlusion_maps,
    compute_occluded_mask_dice,
    front_surface_ray_score,
    frustum_side_lines_bev,
    locate_key_vertex_rot,
    propose_fgr_frustum_box_rot,
)
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig, _box_corners_3d
from pose_frustum.pointcloud_proc.frustum_cluster import FrustumDBSCANClusterer


def _make_cam_calib(roll_deg: float = 0.0, pitch_deg: float = 0.0, yaw_deg: float = 0.0):
    """Build synthetic front-facing camera K and T_lidar_to_cam with optional 6-DoF mounting tilt.

    Standard camera frame: +Z forward (LiDAR +X), +X right (LiDAR -Y), +Y down (LiDAR -Z).
    """
    K = np.array([
        [1200.0, 0.0, 800.0],
        [0.0, 1200.0, 450.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    R_base = np.array([
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ], dtype=np.float64)
    rx, ry, rz = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], dtype=np.float64)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], dtype=np.float64)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], dtype=np.float64)
    R = Rx @ Ry @ Rz @ R_base
    t = np.array([0.05, -0.25, -0.45], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return K, T, 1600, 900


def _project_box_2d(box7, K, T):
    corners = _box_corners_3d(box7)
    hom = np.hstack([corners, np.ones((8, 1), dtype=np.float64)])
    pc = (T @ hom.T)[:3, :]
    uv = (K @ pc)[:2, :] / pc[2, :]
    return [float(uv[0].min()), float(uv[1].min()), float(uv[0].max()), float(uv[1].max())]


class TestAdaptiveRegionGrow(unittest.TestCase):
    def test_links_sparse_distant_vehicle_where_fixed_dbscan_fails(self) -> None:
        # 6 sparse points on a 40m vehicle spaced 0.85m vertically / 0.70m horizontally
        pts = np.array([
            [40.0, 0.0, -1.2],
            [40.0, 0.68, -1.2],
            [40.0, 1.36, -1.2],
            [40.1, 0.0, -0.35],
            [40.1, 0.68, -0.35],
            [40.1, 1.36, -0.35],
            # Distant background wall point 6m further behind
            [46.5, 0.5, 0.0],
        ], dtype=np.float64)
        pts_2d = np.array([
            [790, 470], [800, 470], [810, 470],
            [790, 450], [800, 450], [810, 450],
            [800, 445],
        ], dtype=np.float64)
        box2d = (780.0, 440.0, 820.0, 480.0)
        labels = adaptive_region_grow(pts, pts_2d, box2d, max_span_m=7.0, min_cluster_pts=3)
        # All 6 vehicle points grouped into one cluster, background wall rejected as -1
        self.assertEqual(len(set(labels[:6].tolist())), 1)
        self.assertNotEqual(labels[0], -1)
        self.assertEqual(labels[6], -1)

    def test_max_span_guard_prevents_leaking_along_wall(self) -> None:
        xs = np.full(25, 10.0)
        ys = np.linspace(0.0, 10.0, 25)
        zs = np.zeros(25)
        pts = np.column_stack([xs, ys, zs])
        pts_2d = np.column_stack([np.linspace(700, 900, 25), np.full(25, 450.0)])
        labels = adaptive_region_grow(
            pts, pts_2d, (700.0, 400.0, 900.0, 500.0),
            base_eps_xy=0.55, slope_xy=0.0, max_span_m=3.0, min_cluster_pts=3,
        )
        for cid in set(labels.tolist()):
            if cid == -1:
                continue
            sub = pts[labels == cid, :2]
            span = float(np.hypot(*(sub.max(axis=0) - sub.min(axis=0))))
            self.assertLessEqual(span, 3.01)


class TestFGRFrustumRayProposal(unittest.TestCase):
    def test_recovers_truncated_l_corner_with_tilted_camera(self) -> None:
        K, T, _w, _h = _make_cam_calib(roll_deg=1.5, pitch_deg=-2.0, yaw_deg=3.0)
        # True vehicle at 3/4 view, angled 38 deg
        gt = [18.0, 2.0, -0.9, 4.8, 2.0, 1.6, math.radians(38.0)]
        box2d = _project_box_2d(gt, K, T)

        yaw = gt[6]
        c, s = math.cos(-yaw), math.sin(-yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        c_rot = np.array([gt[0], gt[1]]) @ R.T
        # Visible L-corner facing LiDAR origin (0,0) when yaw=+38 deg at (18,2):
        # e_x=(+0.79,+0.62) faces away -> -hl visible; e_y=(-0.62,+0.79) faces sensor -> +hw visible.
        hl, hw = 0.5 * gt[3], 0.5 * gt[4]
        vx, vy = c_rot[0] - hl, c_rot[1] + hw
        # Sample ONLY a short stub (first ~40% of each visible side) near the visible L-corner!
        edge_x = np.column_stack([np.linspace(vx, vx + 1.8, 12), np.full(12, vy)])
        edge_y = np.column_stack([np.full(8, vx), np.linspace(vy, vy - 0.9, 8)])
        pts_rot = np.vstack([edge_x, edge_y])

        kv_x, kv_y, sx, sy = locate_key_vertex_rot(
            pts_rot,
            float(pts_rot[:, 0].min()), float(pts_rot[:, 0].max()),
            float(pts_rot[:, 1].min()), float(pts_rot[:, 1].max()),
        )
        self.assertAlmostEqual(kv_x, vx, places=5)
        self.assertAlmostEqual(kv_y, vy, places=5)
        self.assertEqual((sx, sy), (1.0, -1.0))

        left_line, right_line = frustum_side_lines_bev(K, T, box2d, z_mid=gt[2])
        prop = propose_fgr_frustum_box_rot(
            pts_rot, R,
            float(pts_rot[:, 0].min()), float(pts_rot[:, 0].max()),
            float(pts_rot[:, 1].min()), float(pts_rot[:, 1].max()),
            left_line, right_line,
            l_range=(3.5, 5.8), w_range=(1.6, 2.4),
        )
        self.assertIsNotNone(prop)
        cx_r, cy_r, cand_l, cand_w = prop  # type: ignore[misc]
        # True size is 4.8 x 2.0 while observed stub was only 1.8 x 0.9!
        self.assertAlmostEqual(cand_l, gt[3], delta=0.30)
        self.assertAlmostEqual(cand_w, gt[4], delta=0.25)
        self.assertAlmostEqual(cx_r, c_rot[0], delta=0.20)
        self.assertAlmostEqual(cy_r, c_rot[1], delta=0.20)


class TestSLFOcclusionMaskDice(unittest.TestCase):
    def test_occluded_far_car_prefers_true_amodal_length_over_shrunk_box(self) -> None:
        K, T, img_w, img_h = _make_cam_calib()
        # Far car sideways across camera view (center x=22, y=0, length=4.6 along Y)
        far_true = [22.0, 0.0, -0.9, 4.6, 2.0, 1.6, math.pi / 2.0]
        # Near car blocks the left half (positive Y) of the far car
        near_car = [12.0, 1.2, -0.9, 4.0, 2.0, 1.8, math.pi / 2.0]

        import cv2

        def _render_hull(box7):
            m = np.zeros((img_h, img_w), dtype=np.uint8)
            corners = _box_corners_3d(box7)
            hom = np.hstack([corners, np.ones((8, 1), dtype=np.float64)])
            pc = (T @ hom.T)[:3, :]
            uv = ((K @ pc)[:2, :] / pc[2, :]).T
            hull = cv2.convexHull(np.round(uv).astype(np.int32))
            cv2.fillConvexPoly(m, hull, 1)
            return m

        near_mask = _render_hull(near_car)
        far_full_mask = _render_hull(far_true)
        # Target visible segmentation mask of far car has occluded pixels removed
        far_vis_mask = far_full_mask & (1 - near_mask)
        ys, xs = np.where(far_vis_mask > 0)
        far_vis_box = [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]
        near_box = _project_box_2d(near_car, K, T)

        occs = build_camera_occlusion_maps(
            boxes_2d=[near_box, far_vis_box],
            det_masks_full=[near_mask, far_vis_mask],
            det_depths=[12.0, 22.0],
            img_w=img_w,
            img_h=img_h,
            scale=0.25,
        )
        occ_far = occs[1]
        self.assertGreater(occ_far.edge_occ_ratio, 0.25)

        dice_true = compute_occluded_mask_dice(_box_corners_3d(far_true), K, T, occ_far)
        # Wrongly shifted box leaving a gap on the right side
        far_wrong = [22.0, 0.8, -0.9, 4.6, 2.0, 1.6, math.pi / 2.0]
        dice_wrong = compute_occluded_mask_dice(_box_corners_3d(far_wrong), K, T, occ_far)
        self.assertGreater(dice_true, 0.90)
        self.assertGreater(dice_true, dice_wrong + 0.15)


class TestSLFFrontSurfaceRayScore(unittest.TestCase):
    def test_strongly_prefers_front_wall_over_back_wall(self) -> None:
        # Sensor at (0, 0); points measured on the front wall x = 15.0, y in [-0.8, 0.8]
        pts_rot = np.column_stack([np.full(10, 15.0), np.linspace(-0.8, 0.8, 10)])
        l_car, w_car = 4.6, 2.0
        # Correct box: front wall at x = 15.0 => center at x = 17.3
        score_front = front_surface_ray_score(pts_rot, cx_r=17.3, cy_r=0.0, cand_l=l_car, cand_w=w_car)
        # Wrongly slipped box: back wall at x = 15.0 => center at x = 12.7
        score_back = front_surface_ray_score(pts_rot, cx_r=12.7, cy_r=0.0, cand_l=l_car, cand_w=w_car)
        self.assertGreater(score_front, 0.95)
        self.assertLess(score_back, 0.05)
        self.assertGreater(score_front, score_back * 10.0)

    def test_penalizes_shrinking_to_miss_rays(self) -> None:
        pts_rot = np.column_stack([np.full(10, 15.0), np.linspace(-0.9, 0.9, 10)])
        score_good = front_surface_ray_score(pts_rot, cx_r=17.3, cy_r=0.0, cand_l=4.6, cand_w=2.0)
        score_tiny = front_surface_ray_score(pts_rot, cx_r=17.3, cy_r=0.0, cand_l=4.6, cand_w=0.2)
        self.assertGreater(score_good, score_tiny + 0.4)


class TestClustererRegressionAndConfig(unittest.TestCase):
    def test_all_noise_dbscan_keeps_all_points_via_label_mask(self) -> None:
        # Regression test: previously returned selected_cluster_id=0 with all labels=-1 -> empty mask!
        pts_3d = np.array([
            [40.0, 0.0, 0.0],
            [42.0, 0.0, 0.0],
            [44.0, 0.0, 0.0],
            [46.0, 0.0, 0.0],
            [48.0, 0.0, 0.0],
        ], dtype=np.float64)
        pts_2d = np.column_stack([np.linspace(790, 810, 5), np.full(5, 450.0)])
        cl = FrustumDBSCANClusterer(eps=0.35, min_samples=3)
        res = cl.cluster_and_select_foreground(pts_3d, pts_2d, np.array([780.0, 430.0, 820.0, 470.0]))
        chosen = pts_3d[res.cluster_labels == res.selected_cluster_id]
        self.assertEqual(len(chosen), len(pts_3d))

    def test_labels_override_is_used_by_cluster_selector(self) -> None:
        pts_3d = np.array([
            [12.0, 0.0, 0.0], [12.1, 0.1, 0.0], [12.2, -0.1, 0.0],
            [35.0, 0.0, 0.0], [35.1, 0.1, 0.0], [35.2, -0.1, 0.0],
        ], dtype=np.float64)
        pts_2d = np.array([
            [795, 450], [800, 450], [805, 450],
            [799, 448], [800, 448], [801, 448],
        ], dtype=np.float64)
        cl = FrustumDBSCANClusterer(eps=0.1, min_samples=5)
        override = np.array([0, 0, 0, 1, 1, 1], dtype=np.int32)
        res = cl.cluster_and_select_foreground(
            pts_3d, pts_2d, np.array([790.0, 440.0, 810.0, 460.0]), labels_override=override
        )
        self.assertEqual(res.selected_cluster_id, 0)
        self.assertEqual(len(res.cluster_points_3d), 3)

    def test_config_roundtrip_new_flags(self) -> None:
        raw = {
            "enable_adaptive_frustum_grow": True,
            "adaptive_grow_classes": ["car", "truck"],
            "enable_fgr_ray_proposal": True,
            "enable_occlusion_mask_dice": True,
            "occlusion_dice_classes": ["car", "bus"],
            "occlusion_mask_dice_blend": 0.65,
            "front_ray_weight": 0.25,
        }
        cfg = NuScenesPipelineConfig.from_dict(raw)
        self.assertTrue(cfg.enable_adaptive_frustum_grow)
        self.assertEqual(cfg.adaptive_grow_classes, ["car", "truck"])
        self.assertTrue(cfg.enable_fgr_ray_proposal)
        self.assertTrue(cfg.enable_occlusion_mask_dice)
        self.assertEqual(cfg.occlusion_dice_classes, ["car", "bus"])
        self.assertAlmostEqual(cfg.occlusion_mask_dice_blend, 0.65)
        self.assertAlmostEqual(cfg.front_ray_weight, 0.25)
        d = cfg.to_dict()
        for k, v in raw.items():
            self.assertEqual(d[k], v)

    def test_tuned_config_loads_winning_fgr_slf_flags(self) -> None:
        from app.modules.lidar_3d.nuscenes_pipeline import load_tuned_config

        cfg = load_tuned_config()
        self.assertTrue(cfg.enable_adaptive_frustum_grow)
        self.assertFalse(cfg.enable_fgr_ray_proposal)
        self.assertTrue(cfg.enable_occlusion_mask_dice)
        self.assertAlmostEqual(cfg.occlusion_mask_dice_blend, 0.5)
        self.assertAlmostEqual(cfg.front_ray_weight, 0.35)
        self.assertIn("car", cfg.occlusion_dice_classes)
        self.assertNotIn("pedestrian", cfg.adaptive_grow_classes)


class TestPaperB1MinOcclusionHullAndB2FreeSpace(unittest.TestCase):
    def test_min_occlusion_recovers_rotated_l_shape_with_interior_noise(self) -> None:
        from pose_frustum.box_fitting.l_shape_fitter import LShapeBoxFitter, extract_visible_hull_chain

        rng = np.random.default_rng(7)
        true_yaw = math.radians(28.0)
        c, s = math.cos(true_yaw), math.sin(true_yaw)
        R = np.array([[c, -s], [s, c]], dtype=np.float64)
        # Visible front (-2.3, y) and sensor-facing left side (x, +1.0) of a 4.6 x 2.0 car at (14, 4)
        # (in rotated car frame, center is at (+14.24, -3.04), so sensor origin (0,0) faces -u and +v!)
        front = np.column_stack([np.full(25, -2.3), np.linspace(-0.95, 0.95, 25)])
        side = np.column_stack([np.linspace(-2.25, 2.25, 45), np.full(45, 1.0)])
        roof = np.column_stack([rng.uniform(-0.8, 0.9, 18), rng.uniform(-0.5, 0.5, 18)])
        local = np.vstack([front, side, roof]) + rng.normal(0.0, 0.02, size=(88, 2))
        world_xy = local @ R.T + np.array([14.0, 4.0])

        res = extract_visible_hull_chain(world_xy)
        self.assertIsNotNone(res)
        hull_xy, vis_chain = res
        self.assertGreaterEqual(len(vis_chain), 3)
        self.assertLessEqual(len(vis_chain), len(hull_xy))

        est = LShapeBoxFitter(criterion="min_occlusion").estimate_yaw_l_shape(world_xy)
        diff = abs(math.atan2(math.sin(est - true_yaw), math.cos(est - true_yaw))) % math.pi
        diff = min(diff, math.pi - diff)
        self.assertLess(math.degrees(diff), 2.5)

        # Also verify 1-face straight-ahead I-shape view (sensor directly facing rear bumper at x=15, y=0)
        rear_bumper = np.column_stack([np.full(30, 15.0), np.linspace(-0.95, 0.95, 30)])
        rear_body = np.column_stack([rng.uniform(15.2, 16.5, 15), rng.uniform(-0.7, 0.7, 15)])
        i_pts = np.vstack([rear_bumper, rear_body]) + rng.normal(0.0, 0.015, size=(45, 2))
        est_i = LShapeBoxFitter(criterion="min_occlusion").estimate_yaw_l_shape(i_pts)
        # Either 0 or pi/2 is orthogonal to the bumper; verify axis mod 90 deg is within 3 deg of 0
        diff_90 = abs(math.atan2(math.sin(est_i), math.cos(est_i))) % (0.5 * math.pi)
        diff_90 = min(diff_90, 0.5 * math.pi - diff_90)
        self.assertLess(math.degrees(diff_90), 3.0)

        # Regression: sparse (<6 pt) or collinear cluster must NOT recurse infinitely
        sparse_pts = np.array([[10.0, 0.0], [10.5, 0.0], [11.0, 0.0], [11.5, 0.0]], dtype=np.float64)
        self.assertTrue(math.isfinite(LShapeBoxFitter(criterion="min_occlusion").estimate_yaw_l_shape(sparse_pts)))

    def test_free_space_ray_penalty_penalizes_bloated_box_and_ignores_glass_window(self) -> None:
        from app.modules.lidar_3d.frustum_geometry import (
            build_frame_ray_index,
            free_space_ray_penalty,
            slice_wedge_rays,
        )

        # True car occupies x in [12.0, 16.6], y in [-1.0, 1.0], z in [-1.8, -0.2] (h=1.6, core z in [-1.45, -0.84]).
        # Background wall at x = 25.0 across y in [-3.0, 3.0] with rays at two elevations:
        # 1) low rays that pierce y in [1.1, 2.5] (empty lane beside car!) at core height z ~ -1.1m at x=14.3
        # 2) high rays that pierce through car's glass windows (z ~ -0.35m at x=14.3)
        ys_lane = np.linspace(1.2, 2.6, 20)
        # Ray passes through (14.3, y, -1.1) -> at x=25.0, y_wall = y*(25/14.3), z_wall = -1.1*(25/14.3)
        scale = 25.0 / 14.3
        wall_beside = np.column_stack([np.full(20, 25.0), ys_lane * scale, np.full(20, -1.1 * scale)])
        ys_car = np.linspace(-0.8, 0.8, 20)
        wall_glass = np.column_stack([np.full(20, 25.0), ys_car * scale, np.full(20, -0.35 * scale)])
        car_hits = np.column_stack([np.full(20, 12.0), ys_car, np.full(20, -1.1)])
        pts_all = np.vstack([wall_beside, wall_glass, car_hits])

        ray_idx = build_frame_ray_index(pts_all)
        wedge = slice_wedge_rays(ray_idx, [14.3, 0.0], pad_radius_m=5.0)
        self.assertGreater(len(wedge), 30)

        true_box = [14.3, 0.0, -1.0, 4.6, 2.0, 1.6, 0.0]
        bloated_box = [14.3, 1.4, -1.0, 4.6, 3.2, 1.6, 0.0]  # intrudes into empty lane y in [1.2, 2.6]!

        pen_true = free_space_ray_penalty(true_box, wedge)
        pen_bloated = free_space_ray_penalty(bloated_box, wedge)
        # True box is NOT penalized by rays passing through glass windows
        self.assertLess(pen_true, 0.05)
        # Bloated box IS strongly penalized by rays passing through its empty lower core
        self.assertGreater(pen_bloated, 0.35)


if __name__ == "__main__":
    unittest.main()
