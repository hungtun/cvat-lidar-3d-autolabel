"""Tests for how CVAT shows a 3D cuboid track on each frame."""

from __future__ import annotations

import math
import unittest

from app.cvat.track_interpolation import frames_between_keyframes, interpolate_cuboid, track_frame_shapes


def _cuboid(x: float, yaw: float = 0.0, *, length: float = 4.5) -> list:
    return [x, 0.0, -0.9, 0.0, 0.0, yaw, length, 1.9, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def _kf(frame: int, x: float, *, outside: bool = False) -> dict:
    return {"frame": frame, "type": "cuboid", "points": _cuboid(x), "outside": outside}


class InterpolateCuboidTests(unittest.TestCase):
    def test_position_and_size_move_linearly(self) -> None:
        mid = interpolate_cuboid(_cuboid(0.0, length=4.0), _cuboid(10.0, length=5.0), 0.5)
        self.assertAlmostEqual(mid[0], 5.0)
        self.assertAlmostEqual(mid[6], 4.5)

    def test_heading_takes_the_short_way_across_180_degrees(self) -> None:
        left, right = _cuboid(0.0, yaw=math.radians(170)), _cuboid(0.0, yaw=math.radians(-170))
        self.assertAlmostEqual(abs(interpolate_cuboid(left, right, 0.5)[5]), math.pi, places=6)
        self.assertAlmostEqual(math.degrees(interpolate_cuboid(left, right, 0.25)[5]), 175.0, places=6)

    def test_heading_takes_the_short_way_across_zero(self) -> None:
        mid = interpolate_cuboid(_cuboid(0.0, yaw=math.radians(10)), _cuboid(0.0, yaw=math.radians(-10)), 0.5)
        self.assertAlmostEqual(mid[5], 0.0, places=6)

    def test_rejects_keyframes_of_different_lengths(self) -> None:
        with self.assertRaises(ValueError):
            interpolate_cuboid(_cuboid(0.0), _cuboid(1.0)[:9], 0.5)


class FramesBetweenKeyframesTests(unittest.TestCase):
    def test_fills_the_frames_between_two_visible_keyframes(self) -> None:
        kfs = [(0, _cuboid(0.0), False), (4, _cuboid(8.0), False), (5, _cuboid(8.0), True)]
        out = list(frames_between_keyframes(kfs))
        self.assertEqual([f for f, _p, _i in out], [1, 2, 3])
        self.assertAlmostEqual(out[1][1][0], 4.0)
        self.assertEqual({i for _f, _p, i in out}, {0})

    def test_nothing_is_shown_after_an_outside_keyframe(self) -> None:
        kfs = [(0, _cuboid(0.0), False), (1, _cuboid(0.0), True), (6, _cuboid(5.0), False)]
        self.assertEqual(list(frames_between_keyframes(kfs)), [])

    def test_frames_before_a_later_outside_keyframe_are_still_shown(self) -> None:
        # CVAT keeps a box visible up to the outside keyframe, moving towards it.
        kfs = [(0, _cuboid(0.0), False), (3, _cuboid(3.0), True)]
        self.assertEqual([f for f, _p, _i in frames_between_keyframes(kfs)], [1, 2])


class TrackFrameShapesTests(unittest.TestCase):
    def test_fills_cuboid_frames_between_keyframes_in_frame_order(self) -> None:
        shown = list(track_frame_shapes([_kf(4, 8.0), _kf(0, 0.0), _kf(5, 8.0, outside=True)], last_frame=9))
        self.assertEqual([s.frame for s in shown], [0, 1, 2, 3, 4])
        self.assertAlmostEqual(shown[1].points[0], 2.0)
        self.assertEqual({s.kind for s in shown}, {"cuboid"})

    def test_each_frame_names_the_keyframe_cvat_takes_its_attributes_from(self) -> None:
        shown = track_frame_shapes([_kf(0, 0.0), _kf(3, 3.0), _kf(5, 3.0, outside=True)], last_frame=9)
        self.assertEqual(
            [(s.frame, s.keyframe["frame"], s.is_keyframe) for s in shown],
            [(0, 0, True), (1, 0, False), (2, 0, False), (3, 3, True), (4, 3, False)],
        )

    def test_an_outside_keyframe_hides_the_track_until_the_next_visible_one(self) -> None:
        kfs = [_kf(0, 0.0), _kf(2, 0.0, outside=True), _kf(5, 3.0), _kf(6, 3.0, outside=True)]
        self.assertEqual([s.frame for s in track_frame_shapes(kfs, last_frame=9)], [0, 1, 5])

    def test_the_last_visible_keyframe_stays_until_the_last_frame(self) -> None:
        shown = list(track_frame_shapes([_kf(3, 1.0)], last_frame=6))
        self.assertEqual([s.frame for s in shown], [3, 4, 5, 6])
        self.assertTrue(all(s.points[0] == 1.0 for s in shown))
        self.assertEqual([s.is_keyframe for s in shown], [True, False, False, False])

    def test_stops_at_the_last_frame(self) -> None:
        shown = track_frame_shapes([_kf(0, 0.0), _kf(10, 10.0)], last_frame=3)
        self.assertEqual([s.frame for s in shown], [0, 1, 2, 3])

    def test_other_shape_types_get_their_frames_without_points(self) -> None:
        rects = [
            {"frame": 0, "type": "rectangle", "points": [0, 0, 10, 10], "outside": False},
            {"frame": 3, "type": "rectangle", "points": [5, 5, 15, 15], "outside": False},
        ]
        shown = [(s.frame, s.points is None) for s in track_frame_shapes(rects, last_frame=3)]
        self.assertEqual(shown, [(0, False), (1, True), (2, True), (3, False)])

    def test_a_keyframe_without_points_only_stops_the_stretches_next_to_it(self) -> None:
        broken = {"frame": 4, "type": "cuboid", "points": [], "outside": False}
        shown = track_frame_shapes([_kf(0, 0.0), _kf(2, 2.0), broken, _kf(6, 6.0)], last_frame=6)
        self.assertEqual(
            [(s.frame, s.points is not None and len(s.points) == 16) for s in shown],
            [(0, True), (1, True), (2, True), (3, False), (4, False), (5, False), (6, True)],
        )


if __name__ == "__main__":
    unittest.main()
