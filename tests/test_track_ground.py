"""Fit ground for auto label: boxes are put on the road, flat, and their height is the same along a track."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7
from app.modules.lidar_3d.track_ground import fit_ground_sequence

ROAD_Z = -1.8


def road(seed: int = 0, z: float = ROAD_Z) -> np.ndarray:
    rng = np.random.default_rng(seed)
    xs, ys = np.meshgrid(np.arange(-20, 20, 0.2), np.arange(-20, 20, 0.2))
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], axis=1)
    pts[:, 2] += rng.normal(0, 0.01, len(pts))
    return pts


def car_points(x: float, y: float, seed: int = 1) -> np.ndarray:
    """Points on a 4.5 x 1.9 x 1.6 m car standing on the road at (x, y)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform([-2.2, -0.9, 0.15], [2.2, 0.9, 1.55], size=(400, 3))
    return pts + [x, y, ROAD_Z]


def pred(x: float, y: float, bottom: float, track_id: int = 1, cls: str = "car") -> CuboidPrediction3D:
    h = 1.6
    box = np.array([x, y, bottom + h / 2, 4.5, 1.9, h, 0.3])
    return CuboidPrediction3D(
        cls_type=cls, cuboid_points=box7_to_cvat_cuboid16(box), heading_points=None, confidence=0.8,
        track_id=track_id, occluded=False, attributes={},
    )


def bottom(p: CuboidPrediction3D) -> float:
    b = cvat_cuboid_to_box7(p.cuboid_points)
    return float(b[2] - b[5] / 2)


class TestFitGroundSequence(unittest.TestCase):
    def setUp(self) -> None:
        self.frames = [0, 1, 2, 3]
        self.points = {f: np.vstack([road(f), car_points(8.0, 3.0, f)]) for f in self.frames}
        self.poses = {f: np.eye(4) for f in self.frames}

    def test_floating_and_sunk_boxes_land_on_the_road_flat(self) -> None:
        bottoms = [-1.45, -2.1, -1.6, -1.95]  # floating, sunk, floating, sunk
        preds = {f: [pred(8.0, 3.0, b)] for f, b in zip(self.frames, bottoms)}
        out, moved = fit_ground_sequence(preds, self.points, self.poses)
        self.assertEqual(moved, 4)
        for f in self.frames:
            p = out[f][0]
            self.assertAlmostEqual(bottom(p), ROAD_Z, delta=0.04)
            self.assertEqual(p.cuboid_points[3:5], [0.0, 0.0])  # flat road: no pitch / roll
            self.assertEqual(p.cuboid_points[5], preds[f][0].cuboid_points[5])  # same yaw
            self.assertEqual(p.cuboid_points[6:9], preds[f][0].cuboid_points[6:9])  # same size
        self.assertAlmostEqual(bottom(preds[0][0]), -1.45)  # the input is left as it was

    def test_on_a_slope_the_box_takes_the_road_pitch(self) -> None:
        slope = np.tan(np.radians(4.0))  # road rising 4 degrees along +x
        points = {}
        for f in self.frames:
            pts = np.vstack([road(f), car_points(8.0, 3.0, f)])
            pts[:, 2] += slope * pts[:, 0]
            points[f] = pts
        preds = {f: [pred(8.0, 3.0, -1.5)] for f in self.frames}
        out, moved = fit_ground_sequence(preds, points, self.poses)
        self.assertEqual(moved, 4)
        for f in self.frames:
            p, before = out[f][0], preds[f][0]
            roll, pitch = p.cuboid_points[3], p.cuboid_points[4]
            self.assertAlmostEqual(abs(np.degrees(pitch)), 4.0, delta=0.6)
            self.assertAlmostEqual(np.degrees(roll), 0.0, delta=0.6)
            self.assertEqual(p.cuboid_points[5], before.cuboid_points[5])  # same yaw
            self.assertEqual(p.cuboid_points[6:9], before.cuboid_points[6:9])  # same size
            road_z = ROAD_Z + slope * 8.0
            self.assertAlmostEqual(bottom(p), road_z, delta=0.06)

    def test_without_tilt_a_box_on_a_slope_stays_flat(self) -> None:
        slope = np.tan(np.radians(4.0))
        points = {}
        for f in self.frames:
            pts = np.vstack([road(f), car_points(8.0, 3.0, f)])
            pts[:, 2] += slope * pts[:, 0]
            points[f] = pts
        preds = {f: [pred(8.0, 3.0, -1.5)] for f in self.frames}
        out, _moved = fit_ground_sequence(preds, points, self.poses, tilt=False)
        self.assertEqual(out[0][0].cuboid_points[3:5], [0.0, 0.0])

    def test_frames_without_pose_and_other_classes_are_left_alone(self) -> None:
        preds = {f: [pred(8.0, 3.0, -1.5), pred(-6.0, -4.0, -1.5, track_id=2, cls="pedestrian")] for f in self.frames}
        poses = dict(self.poses)
        poses[3] = None
        out, _moved = fit_ground_sequence(preds, self.points, poses, classes=["car"])
        self.assertAlmostEqual(bottom(out[0][0]), ROAD_Z, delta=0.04)
        self.assertAlmostEqual(bottom(out[0][1]), -1.5)  # pedestrian not asked for
        self.assertAlmostEqual(bottom(out[3][0]), -1.5)  # no pose on frame 3

    def test_a_far_fitted_height_is_not_trusted(self) -> None:
        preds = {f: [pred(8.0, 3.0, -0.2)] for f in self.frames}  # 1.6 m above the road
        out, moved = fit_ground_sequence(preds, self.points, self.poses, max_move_m=1.0)
        self.assertEqual(moved, 0)
        self.assertAlmostEqual(bottom(out[0][0]), -0.2)

    def test_untracked_boxes_are_fitted_on_their_own(self) -> None:
        preds = {0: [pred(8.0, 3.0, -1.5, track_id=0), pred(-6.0, -4.0, -2.05, track_id=-1)]}
        out, moved = fit_ground_sequence(preds, {0: road(0)}, {0: np.eye(4)})
        self.assertEqual(moved, 2)
        self.assertAlmostEqual(bottom(out[0][0]), ROAD_Z, delta=0.04)
        self.assertAlmostEqual(bottom(out[0][1]), ROAD_Z, delta=0.04)


if __name__ == "__main__":
    unittest.main()
