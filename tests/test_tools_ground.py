"""Fit ground (phase 3): every ground source on synthetic point clouds, and the two tools."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.tools import ground
from app.modules.lidar_3d.tools.base import ToolInput
from app.modules.lidar_3d.tools.boxes import bottom_centre, box_rotation, points_to_box9
from app.modules.lidar_3d.tools.ground_tools import FIT_GROUND_ALL, run_fit_ground, run_fit_ground_all, run_fit_ground_track
from tests import tools_synth as synth

FLAT = (0.0, 0.0, -1.8)


def bottom_z(box9) -> float:
    return float(bottom_centre(box9)[2])


class PlaneMathTests(unittest.TestCase):
    def test_place_on_plane_follows_the_slope(self) -> None:
        plane = (0.05, -0.03, -1.8)  # about 2.9° along x, 1.7° along y
        box = np.array([10.0, 2.0, 0.5, 4.5, 1.9, 1.6, 0.6, 0.0, 0.0])
        out = ground.place_on_plane(box, plane)
        up = box_rotation(out) @ np.array([0.0, 0.0, 1.0])
        np.testing.assert_allclose(up, ground.plane_normal(plane), atol=1e-9)
        foot = bottom_centre(out)
        self.assertAlmostEqual(foot[2], ground.plane_z(plane, foot[0], foot[1]), places=9)
        self.assertAlmostEqual(out[6], 0.6)  # yaw kept

    def test_almost_flat_plane_keeps_the_box_level(self) -> None:
        out = ground.place_on_plane(np.array([5.0, 0, 0, 4, 2, 1.5, 0, 0.1, 0.1]), (0.001, 0.0, -1.8))
        self.assertEqual((out[7], out[8]), (0.0, 0.0))
        self.assertAlmostEqual(bottom_z(out), -1.795, places=3)

    def test_ransac_ignores_outliers_and_steep_planes(self) -> None:
        pts = synth.road(0, 10, 0, 10, plane=(0.02, 0.0, -1.0))
        rng = np.random.default_rng(1)
        junk = np.column_stack([rng.uniform(0, 10, 200), rng.uniform(0, 10, 200), rng.uniform(-0.5, 2.0, 200)])
        plane, mask = ground.ransac_plane(np.concatenate([pts, junk]), 0.05, 10.0)
        self.assertAlmostEqual(plane[0], 0.02, places=2)
        self.assertAlmostEqual(plane[2], -1.0, places=1)
        wall = np.column_stack([np.full(300, 3.0), np.random.default_rng(2).uniform(0, 5, 300),
                                np.random.default_rng(3).uniform(0, 3, 300)])
        self.assertIsNone(ground.ransac_plane(wall, 0.05, 15.0))


class SourceTests(unittest.TestCase):
    def test_l1_puts_a_raised_box_back_on_a_tilted_road(self) -> None:
        plane = (0.03, 0.02, -1.8)
        truth = synth.car_on(plane, 12.0, 3.0, yaw=0.4)
        pts = np.concatenate([synth.road(0, 25, -8, 14, plane), synth.box_surface(truth), synth.wheels(truth)])
        start = truth.copy()
        start[2] += 1.2
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertEqual(res.source, "L1")
        foot = bottom_centre(res.box9)
        self.assertAlmostEqual(foot[2], ground.plane_z(plane, foot[0], foot[1]), delta=0.03)
        self.assertAlmostEqual(res.dz, -1.2, delta=0.04)
        up = box_rotation(res.box9) @ np.array([0.0, 0.0, 1.0])
        self.assertGreater(float(up @ ground.plane_normal(plane)), math.cos(math.radians(0.5)))

    def test_l1_car_on_the_road_next_to_a_pavement(self) -> None:
        # The pavement (15 cm up) fills most of the ring; the car's wheels say it stands on the road.
        road = synth.road(0, 30, -10, 1.4, FLAT)
        pavement = synth.road(0, 30, 1.4, 12, (0.0, 0.0, -1.65), seed=1)
        truth = synth.car_on(FLAT, 14.0, 0.0)
        pts = np.concatenate([road, pavement, synth.box_surface(truth), synth.wheels(truth)])
        start = truth.copy()
        start[2] += 0.6
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertIn(res.source, ("L1", "L2"))
        self.assertAlmostEqual(bottom_z(res.box9), -1.8, delta=0.03)

    def _kerb_scene(self, step: float):
        """A car along +x with its left wheels (+y) on a pavement ``step`` m above the road, the edge under its middle."""
        road = synth.road(0, 30, -10, 0.0, FLAT)
        pavement = synth.road(0, 30, 0.0, 10, (0.0, 0.0, -1.8 + step), seed=1)
        ground_pts = np.concatenate([road, pavement])
        under = (np.abs(ground_pts[:, 0] - 14.0) < 2.25) & (np.abs(ground_pts[:, 1]) < 0.95)
        roll = math.atan2(step, 1.4)
        truth = np.array([14.0, 0.0, -1.8 + step / 2 + 0.8 * math.cos(roll), 4.5, 1.9, 1.6, 0.0, 0.0, roll])
        wheels = []
        for x in (14.0 - 1.6, 14.0 + 1.6):
            for y, z in ((0.7, -1.8 + step), (-0.7, -1.8)):
                wheels += [[x, y, z + dz] for dz in (0.01, 0.05, 0.09, 0.13)]
        pts = np.concatenate([ground_pts[~under], synth.box_surface(truth), np.asarray(wheels)])
        start = np.array([14.0, 0.0, -1.8 + 0.8 + 0.5, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        return pts, truth, start

    def test_l1_car_with_one_side_on_the_kerb_is_rolled(self) -> None:
        pts, truth, start = self._kerb_scene(0.15)
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertEqual(res.source, "L1")
        self.assertIn("kerb: left wheels 15 cm up", res.detail)
        self.assertAlmostEqual(res.roll, truth[8], delta=math.radians(1.0))
        self.assertAlmostEqual(res.pitch, 0.0, delta=math.radians(0.5))
        self.assertAlmostEqual(bottom_z(res.box9), -1.8 + 0.075, delta=0.03)

    def test_a_wall_is_not_a_kerb(self) -> None:
        pts, _truth, start = self._kerb_scene(0.6)
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertNotIn("kerb", res.detail)
        self.assertAlmostEqual(res.roll, 0.0, delta=math.radians(0.5))

    def test_l1_person_on_the_pavement(self) -> None:
        road = synth.road(0, 30, -10, 1.4, FLAT)
        pavement = synth.road(0, 30, 1.4, 12, (0.0, 0.0, -1.65), seed=1)
        person = np.array([14.0, 3.0, -1.65 + 0.85, 0.6, 0.6, 1.7, 0.0, 0.0, 0.0])
        feet = np.array([[14.0, 3.0, -1.64], [14.1, 3.0, -1.63], [13.9, 3.05, -1.62], [14.0, 2.9, -1.6]])
        pts = np.concatenate([road, pavement, synth.box_surface(person, step=0.05), feet])
        start = person.copy()
        start[2] -= 0.5
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertAlmostEqual(bottom_z(res.box9), -1.65, delta=0.03)

    def test_other_objects_points_are_not_road(self) -> None:
        truth = synth.car_on(FLAT, 12.0, 0.0)
        neighbour = synth.car_on(FLAT, 12.0, 2.3)  # parked alongside, its low body fills one side of the ring
        road = synth.drop_rect(synth.road(0, 25, -8, 8, FLAT), 9.5, 14.5, 1.3, 3.3)
        pts = np.concatenate([road, synth.box_surface(truth), synth.box_surface(neighbour), synth.wheels(truth)])
        start = truth.copy()
        start[2] += 0.5
        res = ground.fit_ground(start, synth.cloud(pts), exclude=[neighbour])
        self.assertAlmostEqual(bottom_z(res.box9), -1.8, delta=0.03)

    def test_noise_above_and_below_the_road(self) -> None:
        rng = np.random.default_rng(4)
        truth = synth.car_on(FLAT, 10.0, -2.0)
        road = synth.road(0, 22, -10, 6, FLAT, noise=0.02)
        bushes = np.column_stack([rng.uniform(5, 15, 300), rng.uniform(-5, 1, 300), rng.uniform(-1.6, 0.5, 300)])
        stray = np.column_stack([rng.uniform(5, 15, 3), rng.uniform(-5, 1, 3), rng.uniform(-2.6, -2.2, 3)])
        pts = np.concatenate([road, bushes, stray, synth.box_surface(truth), synth.wheels(truth)])
        start = truth.copy()
        start[2] -= 0.9
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertEqual(res.source, "L1")
        self.assertAlmostEqual(bottom_z(res.box9), -1.8, delta=0.04)

    def test_l2_merges_neighbouring_frames_with_height_correction(self) -> None:
        # Frame 0 sees no road around the box (a gap in the scan); frame 1, 3 m further on, does. Frame 1's
        # pose puts the road 0.2 m lower in global coordinates (nuScenes poses have z = 0).
        truth = synth.car_on(FLAT, 15.0, 0.0)
        frame0 = synth.drop_rect(synth.road(-25, 40, -15, 15, FLAT), 9.0, 21.0, -6.0, 6.0)
        frame1 = synth.road(-25, 40, -15, 15, FLAT, seed=1)
        p0 = synth.pose(100.0, 50.0, 0.0)
        p1 = synth.pose(103.0, 50.0, 0.0, tz=-0.2)
        c0 = synth.cloud(np.concatenate([frame0, synth.box_surface(truth)]), 0, p0)
        c1 = synth.cloud(frame1 - [3.0, 0.0, 0.0], 1, p1)
        corr = ground.datum_corrections({0: c0, 1: c1}, 0)
        self.assertAlmostEqual(corr[1], 0.2, delta=0.02)
        start = truth.copy()
        start[2] += 0.8
        res = ground.fit_ground(start, c0, neighbours=lambda: [(c1, corr[1])])
        self.assertEqual(res.source, "L2")
        self.assertAlmostEqual(bottom_z(res.box9), -1.8, delta=0.03)
        # Without the correction the merged road would sit 0.2 m too low.
        res_raw = ground.fit_ground(start, c0, neighbours=lambda: [(c1, 0.0)])
        self.assertAlmostEqual(bottom_z(res_raw.box9), -2.0, delta=0.03)

    def test_l3_anchor_median_and_line_between_anchors(self) -> None:
        # No road points near the box: only the anchors say where the ground is.
        empty = synth.road(-5, 5, -5, 5, FLAT)  # road around the sensor only
        box = np.array([20.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        a1 = ground.AnchorPlane.from_box9(7, synth.car_on((0.0, 0.0, -1.7), 14.0, 0.0))
        a2 = ground.AnchorPlane.from_box9(8, synth.car_on((0.0, 0.0, -1.5), 26.0, 0.0))
        c = synth.cloud(empty)
        res = ground.fit_ground(box, c, anchors=[a1])
        self.assertEqual(res.source, "L3")
        self.assertAlmostEqual(bottom_z(res.box9), -1.7, delta=1e-6)
        self.assertIn("#7", res.detail)
        res = ground.fit_ground(box, c, anchors=[a1, a2])
        self.assertAlmostEqual(bottom_z(res.box9), -1.6, delta=1e-6)  # halfway along the line
        self.assertIn("between anchors", res.detail)
        nose = box_rotation(res.box9) @ np.array([1.0, 0.0, 0.0])
        self.assertGreater(nose[2], 0.01)  # the front points up towards the higher anchor

    def test_force_l3_does_not_fall_back(self) -> None:
        plane = FLAT
        truth = synth.car_on(plane, 12.0, 3.0)
        pts = np.concatenate([synth.road(0, 25, -8, 14, plane), synth.box_surface(truth)])
        res = ground.fit_ground(truth, synth.cloud(pts), force="L3")
        self.assertIsNone(res.box9)
        self.assertEqual(res.tried[0][0], "L3")

    def test_l4_road_under_the_ego_vehicle(self) -> None:
        near_sensor = synth.road(-20, 20, -20, 20, (0.01, 0.0, -1.85))
        pts = synth.drop_rect(near_sensor, 10, 20, 4, 20)  # nothing around the box
        box = np.array([15.0, 12.0, -0.5, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        res = ground.fit_ground(box, synth.cloud(pts))
        self.assertEqual(res.source, "L4")
        self.assertAlmostEqual(bottom_z(res.box9), 0.01 * 15.0 - 1.85, delta=0.03)

    def test_l4_and_l5_lowest_points_far_from_the_sensor(self) -> None:
        near_sensor = synth.road(-20, 20, -20, 20, FLAT)
        far = synth.road(40, 70, -10, 10, (0.0, 0.0, -1.6), step=1.0)  # sparse, 20 cm higher than at the ego
        far = synth.drop_rect(far, 49.5, 60.5, -4.0, 4.0)
        box = np.array([55.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        res = ground.fit_ground(box, synth.cloud(np.concatenate([near_sensor, far])))
        self.assertIn(res.source, ("L4", "L5"))
        self.assertAlmostEqual(bottom_z(res.box9), -1.6, delta=0.05)

    def test_l1b_partial_ring_one_side_locks_slope(self) -> None:
        plane = (0.03, 0.0, -1.8)
        # Road around ego for slope reference + road strictly on the +y side of the car at (14, 0)
        ego_road = synth.road(-10, 8, -10, 10, plane, step=0.35)
        side_strip = synth.road(12.2, 15.8, 1.2, 3.4, plane, step=0.25, seed=1)
        truth = synth.car_on(plane, 14.0, 0.0)
        pts = np.concatenate([ego_road, side_strip, synth.box_surface(truth), synth.wheels(truth)])
        start = truth.copy()
        start[2] += 0.9
        res = ground.fit_ground(start, synth.cloud(pts))
        self.assertEqual(res.source, "L1b")
        foot = bottom_centre(res.box9)
        self.assertAlmostEqual(foot[2], ground.plane_z(plane, foot[0], foot[1]), delta=0.04)

    def test_l2b_partial_ring_uses_neighbour_frame(self) -> None:
        plane = (0.0, 0.0, -1.8)
        truth = synth.car_on(plane, 15.0, 0.0)
        frame0 = synth.drop_rect(synth.road(-15, 30, -12, 12, plane), 9.0, 21.0, -6.0, 6.0)
        ego1 = synth.road(-15, 10, -12, 12, plane, seed=1)
        side1 = synth.road(13.2, 16.8, 1.2, 3.4, plane, step=0.25, seed=2)
        frame1 = np.concatenate([ego1, side1])
        p0 = synth.pose(100.0, 50.0, 0.0)
        p1 = synth.pose(102.0, 50.0, 0.0, tz=-0.15)
        c0 = synth.cloud(np.concatenate([frame0, synth.box_surface(truth), synth.wheels(truth)]), 0, p0)
        c1 = synth.cloud(frame1 - [2.0, 0.0, 0.0], 1, p1)
        corr = ground.datum_plane_corrections({0: c0, 1: c1}, 0)
        start = truth.copy()
        start[2] += 0.7
        res = ground.fit_ground(start, c0, neighbours=lambda: [(c1, corr[1])])
        self.assertEqual(res.source, "L2b")
        self.assertAlmostEqual(bottom_z(res.box9), -1.8, delta=0.04)

    def test_l4_ground_field_follows_ramp_inside_35m(self) -> None:
        # Ramp starts after x = 10 m, so at x = 25 m ego plane is off by +0.45 m
        flat_near = synth.road(-12, 10, -10, 10, FLAT, step=0.3)
        ramp_far = synth.road(10, 35, -10, 10, (0.03, 0.0, -1.8 - 0.03 * 10.0), step=0.3, seed=2)
        pts = synth.drop_rect(np.concatenate([flat_near, ramp_far]), 19.5, 30.5, -4.5, 4.5)
        box = np.array([25.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        res = ground.fit_ground(box, synth.cloud(pts))
        self.assertEqual(res.source, "L4")
        expected = -1.8 + 0.03 * 15.0
        self.assertAlmostEqual(bottom_z(res.box9), expected, delta=0.06)

    def test_l5_ego_plane_fallback_when_no_local_field_cells_nearby(self) -> None:
        near_sensor = synth.road(-15, 15, -15, 15, (0.01, 0.0, -1.85), step=0.3)
        # Box sits at 30 m inside a huge empty region (>12 m from any road cell)
        box = np.array([30.0, 0.0, 0.0, 4.5, 1.9, 1.6, 0.0, 0.0, 0.0])
        res = ground.fit_ground(box, synth.cloud(near_sensor))
        self.assertEqual(res.source, "L5")
        self.assertAlmostEqual(bottom_z(res.box9), 0.01 * 30.0 - 1.85, delta=0.04)

    def test_datum_plane_corrections_remove_frame_pitch_and_tz(self) -> None:
        # Frame 0 sees flat ground; frame 1 has 0.8 deg pitch error + 0.15 m tz offset
        road0 = synth.road(-20, 35, -15, 15, FLAT, step=0.35)
        tilt = math.tan(math.radians(0.8))
        road1 = synth.road(-20, 35, -15, 15, (tilt, 0.0, -1.8), step=0.35, seed=3)
        p0 = synth.pose(1000.0, 500.0, 0.0, tz=0.0)
        p1 = synth.pose(1002.0, 500.0, 0.0, tz=-0.15)
        c0 = synth.cloud(road0, 0, p0)
        c1 = synth.cloud(road1 - [2.0, 0.0, 0.0], 1, p1)
        corr = ground.datum_plane_corrections({0: c0, 1: c1}, 0)
        self.assertIn(1, corr)
        probe_local = np.array([[23.0, 0.0, -1.8 + tilt * 23.0]])
        aligned = ground.move_points(c1, c0, probe_local, corr[1])
        self.assertAlmostEqual(float(aligned[0, 2]), -1.8, delta=0.04)

    def test_sunk_check_rejects_a_road_above_the_object(self) -> None:
        # A raised platform all around a car that stands lower (a ramp down to a garage): the ring says
        # -1.5, but the car's own points go down to -1.8.
        platform = synth.drop_rect(synth.road(0, 25, -8, 8, (0.0, 0.0, -1.5)), 9.5, 14.5, -1.3, 1.3)
        truth = synth.car_on(FLAT, 12.0, 0.0)
        pts = np.concatenate([platform, synth.box_surface(truth), synth.wheels(truth)])
        res = ground.fit_ground(truth, synth.cloud(pts))
        self.assertNotEqual(res.source, "L1")
        self.assertTrue(any(src == "L1" for src, _why in res.tried))


class ToolTests(unittest.TestCase):
    def _scene(self):
        plane = (0.02, 0.0, -1.8)
        truth = synth.car_on(plane, 12.0, 3.0, yaw=0.2)
        pts = np.concatenate([synth.road(0, 25, -8, 14, plane), synth.box_surface(truth), synth.wheels(truth)])
        return plane, truth, pts

    def test_fit_ground_tool_reports_source_and_moves_the_box(self) -> None:
        plane, truth, pts = self._scene()
        start = truth.copy()
        start[2] += 0.7
        ctx = synth.context({0: synth.cloud(pts)})
        res = run_fit_ground(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(start)], frame=0, frame_range=(0, 0)))
        self.assertEqual(len(res.proposals), 1)
        row = res.report[0]
        self.assertEqual(row["ground"], "L1")
        self.assertAlmostEqual(row["dz"], -0.7, delta=0.04)
        self.assertIn("pitch", row)
        self.assertGreaterEqual(row["points_after"], row["points_before"])
        self.assertIn("Ground fitted on 1 frame(s)", res.summary)
        new = points_to_box9(res.proposals[0].points)
        self.assertAlmostEqual(bottom_z(new), ground.plane_z(plane, *bottom_centre(new)[:2]), delta=0.03)

    def test_fit_ground_all_fits_every_box_on_frame(self) -> None:
        plane = (0.02, 0.0, -1.8)
        car1 = synth.car_on(plane, 10.0, -3.0, yaw=0.1)
        car2 = synth.car_on(plane, 18.0, 3.5, yaw=-0.2)
        pts = np.concatenate([
            synth.road(0, 28, -10, 12, plane),
            synth.box_surface(car1), synth.wheels(car1),
            synth.box_surface(car2, seed=2), synth.wheels(car2),
        ])
        s1, s2 = car1.copy(), car2.copy()
        s1[2] += 0.6
        s2[2] -= 0.4
        ctx = synth.context({0: synth.cloud(pts)})
        res = run_fit_ground_all(ctx, ToolInput(
            job_id=1,
            boxes=[synth.tool_box(s1, client_id=1), synth.tool_box(s2, client_id=2)],
            frame=0,
            frame_range=(0, 0),
        ))
        self.assertEqual(FIT_GROUND_ALL.id, "fit-ground-all")
        self.assertEqual(len(res.proposals), 2)
        self.assertIn("Ground fitted on 2 box(es)", res.summary)
        by_cid = {p.client_id: points_to_box9(p.points) for p in res.proposals}
        for cid in (1, 2):
            new = by_cid[cid]
            self.assertAlmostEqual(
                bottom_z(new),
                ground.plane_z(plane, *bottom_centre(new)[:2]),
                delta=0.04,
            )

    def test_box_already_on_the_ground_gives_no_proposal(self) -> None:
        _plane, truth, pts = self._scene()
        ctx = synth.context({0: synth.cloud(pts)})
        first = run_fit_ground(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(truth)], frame=0))
        settled = points_to_box9(first.proposals[0].points) if first.proposals else truth
        again = run_fit_ground(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(settled)], frame=0))
        self.assertEqual(again.proposals, [])
        self.assertIn("already on the ground", again.summary)

    def test_force_l3_needs_an_anchor(self) -> None:
        _plane, truth, pts = self._scene()
        ctx = synth.context({0: synth.cloud(pts)})
        with self.assertRaises(ConfigurationError):
            run_fit_ground(ctx, ToolInput(job_id=1, boxes=[synth.tool_box(truth)], frame=0, options={"force": "L3"}))

    def test_follow_mode_uses_the_anchor_of_the_same_frame(self) -> None:
        _plane, truth, pts = self._scene()
        anchor = synth.car_on((0.0, 0.0, -1.7), 6.0, -3.0)
        ctx = synth.context({0: synth.cloud(pts)})
        req = ToolInput(
            job_id=1, boxes=[synth.tool_box(truth)], frame=0, options={"force": "L3"},
            anchors=[synth.tool_box(anchor, client_id=9)],
        )
        res = run_fit_ground(ctx, req)
        self.assertEqual(res.report[0]["ground"], "L3")
        self.assertAlmostEqual(bottom_z(points_to_box9(res.proposals[0].points)), -1.7, delta=1e-6)

    def test_track_smoothing_keeps_a_parked_car_at_one_height(self) -> None:
        # A parked car seen from a moving ego on 6 frames. Frame 3 has no road around the car (a truck
        # passes); its ground comes from the other frames. Global heights drift 5 cm per frame (pose z = 0).
        car_g = np.array([130.0, 53.0])
        clouds = {}
        boxes = []
        for f in range(6):
            ego_x = 100.0 + 2.0 * f
            p = synth.pose(ego_x, 50.0, 0.0, tz=-0.05 * f)
            local = synth.road(-15, 45, -15, 15, FLAT, seed=f)
            car_l = synth.car_on(FLAT, car_g[0] - ego_x, car_g[1] - 50.0)
            if f == 3:
                local = synth.drop_rect(local, car_l[0] - 6, car_l[0] + 6, -2, 12)
            pts = np.concatenate([local, synth.box_surface(car_l, seed=f), synth.wheels(car_l)])
            clouds[f] = synth.cloud(pts, f, p)
            start = car_l.copy()
            start[2] += 0.3 + 0.1 * f
            boxes.append(synth.tool_box(start, frame=f))
        ctx = synth.context(clouds)
        res = run_fit_ground_track(ctx, ToolInput(job_id=1, boxes=boxes, frame_range=(0, 5)))
        self.assertEqual(len(res.proposals), 6)
        for prop in res.proposals:
            self.assertAlmostEqual(bottom_z(points_to_box9(prop.points)), -1.8, delta=0.04)
        sources = {r["frame"]: r.get("ground") for r in res.report}
        self.assertIn(sources[3], ("L2", "L4", "L5", "track"))


if __name__ == "__main__":
    unittest.main()
