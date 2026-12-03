"""Unit tests for the final clean-up of a labelled sequence (weak tracks, colliding boxes)."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.sequence_postprocess import (
    boxes_conflict,
    filter_weak_tracks,
    postprocess_sequence,
    resolve_overlaps,
)

CAR = (4.6, 1.9, 1.6)
BIKE = (1.8, 0.6, 1.2)
PED = (0.7, 0.7, 1.75)


def _pred(cls_type, x, y, lwh, *, conf=0.8, tid=0, pts=50, yaw=0.0):
    box = np.array([x, y, -1.0, *lwh, yaw], dtype=np.float64)
    return CuboidPrediction3D(
        cls_type=cls_type,
        cuboid_points=box7_to_cvat_cuboid16(box),
        heading_points=None,
        confidence=conf,
        track_id=tid,
        occluded=False,
        attributes={},
        num_pts=pts,
    )


def _box(x, y, lwh, yaw=0.0):
    return [x, y, -1.0, *lwh, yaw]


class TestBoxesConflict(unittest.TestCase):
    def test_vehicle_pairs(self) -> None:
        self.assertTrue(boxes_conflict("car", _box(10, 0, CAR), "truck", _box(11, 0.3, CAR)))
        # Parked bumper to bumper: no overlap, no conflict.
        self.assertFalse(boxes_conflict("car", _box(10, 0, CAR), "car", _box(14.8, 0, CAR)))

    def test_pairs_the_tracker_nms_missed(self) -> None:
        self.assertTrue(boxes_conflict("bicycle", _box(10, 0, BIKE), "car", _box(10.5, 0, CAR)))
        self.assertTrue(boxes_conflict("barrier", _box(5, 5, (0.6, 2.0, 1.0)), "barrier", _box(5, 5.3, (0.6, 2.0, 1.0))))

    def test_people_can_stand_close(self) -> None:
        self.assertFalse(boxes_conflict("pedestrian", _box(5, 5, PED), "pedestrian", _box(5, 5.7, PED)))
        self.assertTrue(boxes_conflict("pedestrian", _box(5, 5, PED), "pedestrian", _box(5, 5.2, PED)))
        self.assertTrue(boxes_conflict("pedestrian", _box(10, 0, PED), "car", _box(10, 0, CAR)))


class TestSequenceCleanup(unittest.TestCase):
    def test_weak_track_dropped_as_a_whole(self) -> None:
        frames = {
            f: [
                _pred("car", 10 + f, 0, CAR, conf=0.75, tid=1),
                # Ghost car: one confident frame does not save a weak track.
                _pred("car", 30, 8, CAR, conf=0.6 if f == 0 else 0.2, tid=2),
            ]
            for f in range(5)
        }
        out = filter_weak_tracks(frames)
        for f in range(5):
            self.assertEqual([p.track_id for p in out[f]], [1])

    def test_class_without_floor_is_kept(self) -> None:
        frames = {0: [_pred("barrier", 5, 5, (0.6, 2.0, 1.0), conf=0.05, tid=3)]}
        self.assertEqual(len(filter_weak_tracks(frames)[0]), 1)

    def test_overlap_keeps_box_with_points_then_stronger_track(self) -> None:
        frames = {
            0: [
                _pred("car", 10, 0, CAR, conf=0.9, tid=1, pts=0),
                _pred("truck", 10.4, 0.2, CAR, conf=0.6, tid=2, pts=80),
                _pred("bicycle", 10.2, 0.1, BIKE, conf=0.5, tid=3, pts=20),
                _pred("pedestrian", 20, 5, PED, conf=0.5, tid=4),
            ]
        }
        out = resolve_overlaps(frames)
        self.assertEqual(sorted(p.track_id for p in out[0]), [2, 4])

    def test_postprocess_leaves_no_conflicting_pair(self) -> None:
        frames = {
            f: [
                _pred("car", 10, 0, CAR, conf=0.8, tid=1),
                _pred("car", 10.6, 0.4, (5.5, 2.1, 1.8), conf=0.7, tid=2),
                _pred("motorcycle", 10.3, 0.0, BIKE, conf=0.6, tid=3),
            ]
            for f in range(4)
        }
        out = postprocess_sequence(frames)
        for preds in out.values():
            boxes = [(p.cls_type, p.cuboid_points) for p in preds]
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i][1], boxes[j][1]
                    box_a = [a[0], a[1], a[2], a[6], a[7], a[8], a[5]]
                    box_b = [b[0], b[1], b[2], b[6], b[7], b[8], b[5]]
                    self.assertFalse(boxes_conflict(boxes[i][0], box_a, boxes[j][0], box_b))
            self.assertEqual(len(preds), 1)


if __name__ == "__main__":
    unittest.main()
