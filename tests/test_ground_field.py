"""Tests for shared Patchwork/GroundGrid/TRAVEL ground field (``ground_field.py``)."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.ground_field import GroundFieldConfig, build_ground_field
from tests import tools_synth as synth

FLAT = (0.0, 0.0, -1.8)


class GroundFieldTests(unittest.TestCase):
    def test_flat_road_with_bushes_and_subground_stray_spikes(self) -> None:
        rng = np.random.default_rng(7)
        road = synth.road(-25, 25, -20, 20, FLAT, step=0.35, noise=0.01)
        bushes = np.column_stack([
            rng.uniform(4.0, 14.0, 250),
            rng.uniform(-8.0, 8.0, 250),
            rng.uniform(-1.4, 0.6, 250),
        ])
        # Virtual reflection points well below the road
        stray = np.column_stack([
            rng.uniform(3.0, 12.0, 25),
            rng.uniform(-4.0, 4.0, 25),
            rng.uniform(-3.0, -2.25, 25),
        ])
        pts = np.vstack([road, bushes, stray])
        gf = build_ground_field(pts)
        n_road = len(road)
        n_bush = len(bushes)
        self.assertGreater(float(gf.ground_mask[:n_road].mean()), 0.92)
        self.assertLess(float(gf.ground_mask[n_road:n_road + n_bush].mean()), 0.08)
        self.assertEqual(int(gf.ground_mask[n_road + n_bush:].sum()), 0)
        self.assertAlmostEqual(gf.ground_z(10.0, 0.0), -1.8, delta=0.03)

    def test_ramped_road_climbs_over_two_metres_across_range(self) -> None:
        # 8% slope (~4.6 deg): at x = 30 m the road rises +2.4 m above ego origin
        ramp = (0.08, 0.0, -1.8)
        pts = synth.road(-10, 38, -12, 12, ramp, step=0.35, noise=0.01)
        gf = build_ground_field(pts)
        far_mask = gf.ground_mask & (pts[:, 0] >= 25.0)
        self.assertGreater(int(far_mask.sum()), 50)
        self.assertAlmostEqual(gf.ground_z(30.0, 0.0), -1.8 + 0.08 * 30.0, delta=0.05)

    def test_vertical_wall_and_road_sharing_bin_removes_wall(self) -> None:
        road = synth.road(-15, 20, -15, 15, FLAT, step=0.3, noise=0.01)
        # Tall vertical facade inside the same bin as the road at x = 14..16 m
        ys = np.arange(-4.0, 4.0, 0.2)
        zs = np.arange(-1.4, 2.5, 0.2)
        g = np.stack(np.meshgrid(ys, zs, indexing="ij"), axis=-1).reshape(-1, 2)
        wall = np.column_stack([np.full(len(g), 15.0), g[:, 0], g[:, 1]])
        pts = np.vstack([road, wall])
        gf = build_ground_field(pts)
        self.assertGreater(float(gf.ground_mask[:len(road)].mean()), 0.90)
        self.assertLess(float(gf.ground_mask[len(road):].mean()), 0.05)

    def test_occluded_hole_is_interpolated_with_decayed_confidence(self) -> None:
        road = synth.road(-20, 42, -16, 16, (0.04, 0.0, -1.8), step=0.4, noise=0.01)
        pts = synth.drop_rect(road, 15.0, 25.0, -5.0, 5.0)  # 10 m x 10 m hole centred at (20, 0)
        gf = build_ground_field(pts)
        c_obs = gf.confidence(8.0, 0.0)
        c_hole = gf.confidence(20.0, 0.0)
        self.assertGreater(c_obs, c_hole)
        self.assertGreater(c_hole, 0.05)
        self.assertAlmostEqual(gf.ground_z(20.0, 0.0), -1.8 + 0.04 * 20.0, delta=0.08)

    def test_kerb_step_guard_avoids_blurring_across_boundary(self) -> None:
        road = synth.road(-10, 25, -10, 0.0, FLAT, step=0.25, noise=0.005)
        pavement = synth.road(-10, 25, 0.0, 10.0, (0.0, 0.0, -1.65), step=0.25, noise=0.005, seed=1)
        gf = build_ground_field(np.vstack([road, pavement]))
        self.assertAlmostEqual(gf.ground_z(10.0, -1.5), -1.8, delta=0.03)
        self.assertAlmostEqual(gf.ground_z(10.0, 1.5), -1.65, delta=0.03)

    def test_low_traffic_cone_points_remain_nonground(self) -> None:
        road = synth.road(-15, 20, -15, 15, FLAT, step=0.3, noise=0.01)
        # Cone standing at (10, 0), points from +0.18 m to +0.70 m above road
        rng = np.random.default_rng(11)
        cone = np.column_stack([
            10.0 + rng.uniform(-0.15, 0.15, 18),
            rng.uniform(-0.15, 0.15, 18),
            np.linspace(-1.8 + 0.18, -1.8 + 0.70, 18),
        ])
        pts = np.vstack([road, cone])
        gf = build_ground_field(pts)
        self.assertEqual(int(gf.ground_mask[len(road):].sum()), 0)

    def test_single_ring_collinear_far_points_lock_normal(self) -> None:
        near = synth.road(-12, 12, -12, 12, FLAT, step=0.35, noise=0.01)
        # Thin 1-ring arc at r = 40 m with small noise
        angles = np.linspace(-0.35, 0.35, 36)
        rng = np.random.default_rng(5)
        arc = np.column_stack([
            40.0 * np.cos(angles),
            40.0 * np.sin(angles),
            -1.75 + rng.normal(0.0, 0.02, len(angles)),
        ])
        gf = build_ground_field(np.vstack([near, arc]))
        res = gf.local_plane(40.0, 0.0)
        self.assertIsNotNone(res)
        plane, _rms, _n, _conf = res
        slope_deg = math.degrees(math.atan(math.hypot(plane[0], plane[1])))
        self.assertLess(slope_deg, 2.0)

    def test_ground_z_batch_and_empty_or_tiny_clouds(self) -> None:
        gf_empty = build_ground_field(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(len(gf_empty.ground_mask), 0)
        self.assertEqual(len(gf_empty.ground_z_batch(np.zeros((0, 2)))), 0)
        self.assertTrue(math.isfinite(gf_empty.ground_z(5.0, 1.0)))

        gf_tiny = build_ground_field(np.array([[1.0, 0.0, -1.8], [2.0, 1.0, -1.8]], dtype=np.float32))
        self.assertEqual(len(gf_tiny.ground_mask), 2)

        road = synth.road(-15, 15, -15, 15, (0.02, -0.01, -1.8), step=0.35)
        gf = build_ground_field(road)
        queries = np.array([[2.3, -4.1], [7.8, 5.2], [-6.4, 3.0]], dtype=np.float64)
        batch = gf.ground_z_batch(queries)
        scalars = [gf.ground_z(float(q[0]), float(q[1])) for q in queries]
        np.testing.assert_allclose(batch, scalars, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
