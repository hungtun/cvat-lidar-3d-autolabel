"""Unit tests for growing final boxes to their class prior (size_floor.py)."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7
from app.modules.lidar_3d.size_floor import floor_box_sizes

PRIORS = {"car": (4.6, 2.0, 1.6), "pedestrian": (0.75, 0.68, 1.75)}


def _pred(box7, cls: str = "car") -> CuboidPrediction3D:
    return CuboidPrediction3D(
        cls_type=cls,
        cuboid_points=box7_to_cvat_cuboid16(np.asarray(box7, dtype=np.float64)),
        heading_points=None,
        confidence=0.8,
        track_id=3,
        occluded=False,
        attributes={"source": "auto"},
    )


def _box(out, f=0, i=0):
    return np.asarray(cvat_cuboid_to_box7(out[f][i].cuboid_points))


class FloorBoxSizesTest(unittest.TestCase):
    def test_grows_a_small_car_keeping_centre_and_bottom(self) -> None:
        preds = {0: [_pred([10.0, 2.0, 0.7, 4.16, 1.78, 1.4, 0.3])]}
        out, n = floor_box_sizes(preds, PRIORS, {"car": (1.0, 0.95, 1.0)})
        b = _box(out)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(b[[0, 1, 6]], [10.0, 2.0, 0.3], atol=1e-6)
        np.testing.assert_allclose(b[3:6], [4.6, 1.9, 1.6], atol=1e-6)
        self.assertAlmostEqual(b[2] - b[5] / 2, 0.0, places=6)  # bottom kept

    def test_centre_classes_grow_about_the_centre(self) -> None:
        preds = {0: [_pred([10.0, 2.0, 0.7, 4.16, 1.78, 1.4, 0.3])]}
        out, _n = floor_box_sizes(preds, PRIORS, {"car": (1.0, 0.95, 1.0)}, centre_classes=["car"])
        self.assertAlmostEqual(_box(out)[2], 0.7, places=6)

    def test_length_only_floor_keeps_a_predicted_width_and_height(self) -> None:
        preds = {0: [_pred([10.0, 2.0, 0.7, 4.16, 1.78, 1.4, 0.3])]}
        out, _n = floor_box_sizes(preds, PRIORS, {"car": (1.0, 0.0, 0.0)})
        np.testing.assert_allclose(_box(out)[3:6], [4.6, 1.78, 1.4], atol=1e-6)

    def test_fixed_classes_take_the_prior_larger_or_smaller(self) -> None:
        preds = {0: [_pred([10.0, 2.0, 0.7, 5.0, 1.78, 1.4, 0.3])]}
        out, n = floor_box_sizes(preds, PRIORS, {}, fixed_classes=["car"])
        b = _box(out)
        self.assertEqual(n, 1)
        np.testing.assert_allclose(b[3:6], PRIORS["car"], atol=1e-6)
        self.assertAlmostEqual(b[2] - b[5] / 2, 0.0, places=6)

    def test_keeps_the_road_tilt(self) -> None:
        p = _pred([10.0, 2.0, 0.7, 4.16, 1.78, 1.4, 0.3])
        p.cuboid_points[3:5] = [0.03, -0.02]
        out, _n = floor_box_sizes({0: [p]}, PRIORS, {"car": (1.0, 0.0, 0.0)})
        np.testing.assert_allclose(out[0][0].cuboid_points[3:5], [0.03, -0.02])

    def test_leaves_large_boxes_zero_factors_and_other_classes(self) -> None:
        car = _pred([5.0, 0.0, 0.9, 4.9, 2.1, 1.8, 0.0])
        ped = _pred([3.0, 1.0, 0.8, 0.5, 0.5, 1.6, 0.0], cls="pedestrian")
        cone = _pred([2.0, 1.0, 0.3, 0.3, 0.3, 0.6, 0.0], cls="traffic_cone")
        out, n = floor_box_sizes({0: [car, ped, cone]}, PRIORS, {"car": (1.0, 1.0, 1.0), "pedestrian": (0, 0, 1.0)})
        self.assertEqual(n, 1)
        self.assertIs(out[0][0], car)
        self.assertIs(out[0][2], cone)
        np.testing.assert_allclose(_box(out, 0, 1)[3:6], [0.5, 0.5, 1.75], atol=1e-6)



if __name__ == "__main__":
    unittest.main()
