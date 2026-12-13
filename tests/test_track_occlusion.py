"""Guideline 4.2 on the auto-label tracks: hidden <= 6 keyframes keeps the id (interpolated, occluded), longer
ends the track, and pieces of one object cut in two are joined."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.track_occlusion import OcclusionConfig, apply_occlusion_rule, stitch_track_pieces

CAR = (4.5, 1.9, 1.6)


def pred(x, y, tid, cls="car", yaw=0.0, size=CAR, pts=60, conf=0.8, occluded=False):
    return CuboidPrediction3D(
        cls_type=cls, cuboid_points=box7_to_cvat_cuboid16(np.array([x, y, -1.0, *size, yaw])), heading_points=None,
        confidence=conf, track_id=tid, occluded=occluded, attributes={"lqs_flag": "OK"}, num_pts=pts,
    )


def frames(n):
    return {f: [] for f in range(n)}


def eye_poses(n):
    return {f: np.eye(4) for f in range(n)}


def by_track(out):
    tracks = {}
    for f in sorted(out):
        for p in out[f]:
            tracks.setdefault(p.track_id, []).append((f, p))
    return tracks


def car_points(x, y, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([x - 2.2, y - 0.9, -1.4], [x + 2.2, y + 0.9, -0.3], size=(n, 3))


class TestOcclusionRule(unittest.TestCase):
    def test_a_short_gap_is_filled_with_occluded_boxes_on_the_path(self) -> None:
        preds = frames(10)
        for f in [0, 1, 2, 3, 7, 8, 9]:
            preds[f].append(pred(10.0 + f, 5.0, 1))
        out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(10))
        self.assertEqual((n_added, n_split), (3, 0))
        tracks = by_track(out)
        self.assertEqual(list(tracks), [1])
        self.assertEqual([f for f, _p in tracks[1]], list(range(10)))
        for f in (4, 5, 6):
            p = out[f][0]
            self.assertTrue(p.occluded)
            self.assertEqual(p.attributes["lqs_flag"], "REVIEW")
            self.assertAlmostEqual(p.cuboid_points[0], 10.0 + f, places=3)
            self.assertEqual(p.cuboid_points[6:9], list(CAR))  # same size
        self.assertFalse(any(p.occluded for f in (0, 3, 7) for p in out[f]))

    def test_a_gap_longer_than_six_frames_ends_the_track(self) -> None:
        preds = frames(14)
        preds[0].append(pred(-8.0, 3.0, 5))
        for f in [0, 1, 2, 10, 11, 12]:
            preds[f].append(pred(10.0 + 0.2 * f, 5.0, 1))
        out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(14))
        self.assertEqual((n_added, n_split), (0, 1))
        tracks = by_track(out)
        new = [t for t in tracks if t not in (1, 5)]
        self.assertEqual(len(new), 1)
        self.assertGreater(new[0], 5)  # an id never used before
        self.assertEqual([f for f, _p in tracks[1]], [0, 1, 2])
        self.assertEqual([f for f, _p in tracks[new[0]]], [10, 11, 12])

    def test_six_frames_is_still_filled(self) -> None:
        preds = frames(9)
        for f in [0, 1, 8]:
            preds[f].append(pred(10.0, 5.0, 1))
        _out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(9))
        self.assertEqual((n_added, n_split), (6, 0))

    def test_a_path_out_of_range_ends_the_track(self) -> None:
        ped = (0.7, 0.7, 1.7)
        # 38 m -> 39 m: the path stays inside the pedestrian range (40 m), so the gap is filled.
        preds = {0: [pred(38.0, 0.0, 1, cls="pedestrian", size=ped)], 1: [], 2: [],
                 3: [pred(39.0, 0.0, 1, cls="pedestrian", size=ped)]}
        _out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(4))
        self.assertEqual((n_added, n_split), (2, 0))
        # 38 m -> 44 m: the path passes 40 m, the person left the range: the track ends there (outside).
        preds[3] = [pred(44.0, 0.0, 1, cls="pedestrian", size=ped)]
        _out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(4))
        self.assertEqual((n_added, n_split), (0, 1))

    def test_a_path_through_another_box_ends_the_track(self) -> None:
        preds = frames(5)
        for f in [0, 4]:
            preds[f].append(pred(10.0, 5.0, 1))
        for f in range(5):
            preds[f].append(pred(10.5, 5.2, 2))  # another car standing in the gap's path
        out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(5))
        self.assertEqual((n_added, n_split), (0, 1))
        self.assertEqual(sum(len(v) for v in out.values()), 7)

    def test_a_parked_neighbour_touching_the_path_is_not_a_clash(self) -> None:
        preds = frames(5)
        for f in [0, 4]:
            preds[f].append(pred(10.0, 5.0, 1))
        for f in range(5):
            preds[f].append(pred(14.6, 5.0, 2))  # bumper to bumper
        _out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(5))
        self.assertEqual((n_added, n_split), (3, 0))

    def test_interpolation_is_in_the_world_frame(self) -> None:
        # A parked car while the ego drives 2 m per frame along x: in the LiDAR frame it slides back.
        poses = {}
        preds = frames(5)
        for f in range(5):
            T = np.eye(4)
            T[0, 3] = 2.0 * f
            poses[f] = T
        for f in [0, 4]:
            preds[f].append(pred(20.0 - 2.0 * f, 5.0, 1))
        out, n_added, _ = apply_occlusion_rule(preds, poses)
        self.assertEqual(n_added, 3)
        for f in (1, 2, 3):
            self.assertAlmostEqual(out[f][0].cuboid_points[0], 20.0 - 2.0 * f, places=3)

    def test_a_filled_box_the_lidar_still_sees_is_not_occluded(self) -> None:
        preds = frames(5)
        for f in [0, 4]:
            preds[f].append(pred(10.0, 5.0, 1))
        points = {f: car_points(10.0, 5.0, seed=f) for f in range(5)}
        points[2] = np.zeros((0, 3))  # hidden on frame 2 only
        out, n_added, _ = apply_occlusion_rule(preds, eye_poses(5), points)
        self.assertEqual(n_added, 3)
        self.assertEqual([out[f][0].occluded for f in range(5)], [False, False, True, False, False])
        self.assertEqual(out[1][0].attributes["lqs_flag"], "REVIEW")  # still for the reviewer to check

    def test_the_trackers_own_gap_fill_is_rechecked_against_the_lidar(self) -> None:
        preds = {0: [pred(10.0, 5.0, 1)], 1: [pred(10.0, 5.0, 1, pts=0, occluded=True)], 2: [pred(10.0, 5.0, 1)]}
        points = {f: car_points(10.0, 5.0, seed=f) for f in range(3)}
        out, _n, _s = apply_occlusion_rule(preds, eye_poses(3), points)
        self.assertFalse(out[1][0].occluded)
        out, _n, _s = apply_occlusion_rule(preds, eye_poses(3), {0: points[0], 1: np.zeros((0, 3)), 2: points[2]})
        self.assertTrue(out[1][0].occluded)

    def test_switched_off_at_zero(self) -> None:
        preds = frames(4)
        for f in [0, 3]:
            preds[f].append(pred(10.0, 5.0, 1))
        _out, n_added, n_split = apply_occlusion_rule(preds, eye_poses(4), cfg=OcclusionConfig(max_occluded_frames=0))
        self.assertEqual((n_added, n_split), (0, 1))


class TestStitchTrackPieces(unittest.TestCase):
    def test_two_pieces_of_a_moving_car_are_joined(self) -> None:
        preds = frames(10)
        for f in range(10):
            if f in (5, 6):
                continue
            preds[f].append(pred(10.0 + 1.5 * f, 5.0, 1 if f < 5 else 2))
        out, joins = stitch_track_pieces(preds, eye_poses(10))
        self.assertEqual(joins, 1)
        self.assertEqual(len(by_track(out)), 1)
        out, n_added, n_split = apply_occlusion_rule(out, eye_poses(10))
        self.assertEqual((n_added, n_split), (2, 0))

    def test_a_piece_in_the_gap_of_a_track_goes_back_into_it(self) -> None:
        preds = frames(10)
        for f in range(10):
            tid = 2 if f in (4, 5) else 1
            preds[f].append(pred(10.0 + f, 5.0, tid))
        out, joins = stitch_track_pieces(preds, eye_poses(10))
        self.assertEqual(joins, 2)
        self.assertEqual(len(by_track(out)), 1)

    def test_a_piece_heading_elsewhere_is_not_joined(self) -> None:
        preds = frames(8)
        for f in range(4):
            preds[f].append(pred(10.0 + 1.5 * f, 5.0, 1))
        for f in range(5, 8):
            preds[f].append(pred(10.0, 20.0 + f, 2, yaw=math.pi / 2))
        _out, joins = stitch_track_pieces(preds, eye_poses(8))
        self.assertEqual(joins, 0)

    def test_a_parked_car_is_not_joined_to_a_box_metres_away(self) -> None:
        preds = frames(10)
        for f in range(3):
            preds[f].append(pred(10.0, 5.0, 1))
        preds[9].append(pred(10.0, 7.5, 2))
        _out, joins = stitch_track_pieces(preds, eye_poses(10))
        self.assertEqual(joins, 0)

    def test_an_ambiguous_join_is_left_alone(self) -> None:
        # A pedestrian's track ends; two people start nearby on the next frame, either could be them.
        ped = (0.7, 0.7, 1.7)
        preds = frames(6)
        for f in range(3):
            preds[f].append(pred(10.0, 5.0 + 0.5 * f, 1, cls="pedestrian", size=ped))
        for f in range(3, 6):
            preds[f].append(pred(10.2, 6.5 + 0.5 * (f - 3), 2, cls="pedestrian", size=ped))
            preds[f].append(pred(9.8, 6.6 + 0.5 * (f - 3), 3, cls="pedestrian", size=ped))
        _out, joins = stitch_track_pieces(preds, eye_poses(6))
        self.assertEqual(joins, 0)

    def test_the_joined_track_takes_the_size_and_heading_of_its_better_seen_piece(self) -> None:
        preds = frames(8)
        for f in range(5):
            preds[f].append(pred(10.0 + f, 5.0, 1, pts=200))
        for f in range(5, 8):
            preds[f].append(pred(10.0 + f, 5.0, 2, yaw=math.pi, size=(4.0, 1.8, 1.5), pts=15))
        out, joins = stitch_track_pieces(preds, eye_poses(8))
        self.assertEqual(joins, 1)
        for f in range(5, 8):
            p = out[f][0]
            self.assertEqual(p.cuboid_points[6:9], list(CAR))
            self.assertAlmostEqual(math.cos(p.cuboid_points[5]), 1.0, places=3)  # turned to face the same way
            self.assertEqual(p.track_id, out[0][0].track_id)

    def test_other_classes_are_not_joined(self) -> None:
        preds = frames(6)
        for f in range(3):
            preds[f].append(pred(10.0 + f, 5.0, 1))
        for f in range(3, 6):
            preds[f].append(pred(10.0 + f, 5.0, 2, cls="truck"))
        _out, joins = stitch_track_pieces(preds, eye_poses(6))
        self.assertEqual(joins, 0)

    def test_the_trackers_own_links_are_kept(self) -> None:
        preds = frames(12)
        for f in list(range(4)) + list(range(9, 12)):
            preds[f].append(pred(10.0, 5.0 + 3.0 * (f >= 9), 1))  # 3 m apart: no gated link
        out, joins = stitch_track_pieces(preds, eye_poses(12))
        self.assertEqual(joins, 0)
        self.assertEqual(list(by_track(out)), [1])

    def test_a_rescue_class_joins_a_piece_with_the_wrong_axis(self) -> None:
        # A parked car; the next piece has its axis turned by 90 degrees and its centre 1.8 m off.
        preds = frames(6)
        for f in range(3):
            preds[f].append(pred(10.0, 5.0, 1))
        for f in range(3, 6):
            preds[f].append(pred(11.8, 5.0, 2, yaw=math.pi / 2))
        _out, joins = stitch_track_pieces(preds, eye_poses(6))
        self.assertEqual(joins, 0)
        out, joins = stitch_track_pieces(preds, eye_poses(6), cfg=OcclusionConfig(rescue_classes=("car",)))
        self.assertEqual(joins, 1)
        self.assertEqual(len(by_track(out)), 1)

    def test_a_rescue_link_with_a_rival_or_a_long_gap_is_not_taken(self) -> None:
        cfg = OcclusionConfig(rescue_classes=("car",))
        preds = frames(6)
        for f in range(3):
            preds[f].append(pred(10.0, 5.0, 1))
        for f in range(3, 6):
            preds[f].append(pred(11.8, 5.0, 2, yaw=math.pi / 2))
            preds[f].append(pred(10.0, 3.0, 3, yaw=math.pi / 2))   # another car 2 m away: no clear winner
        _out, joins = stitch_track_pieces(preds, eye_poses(6), cfg=cfg)
        self.assertEqual(joins, 0)
        preds = frames(8)
        for f in range(3):
            preds[f].append(pred(10.0, 5.0, 1))
        for f in range(6, 8):                                          # 3 missing frames
            preds[f].append(pred(11.8, 5.0, 2, yaw=math.pi / 2))
        _out, joins = stitch_track_pieces(preds, eye_poses(8), cfg=cfg)
        self.assertEqual(joins, 0)


if __name__ == "__main__":
    unittest.main()
