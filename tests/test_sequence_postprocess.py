"""Unit tests for the final clean-up of a labelled sequence (weak tracks, colliding boxes)."""

from __future__ import annotations

import unittest

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.sequence_postprocess import (
    absorb_riders,
    boxes_conflict,
    calibrate_track_confidence,
    clean_barrier_tracks,
    drop_low_score_tracks,
    filter_weak_tracks,
    postprocess_sequence,
    resolve_overlaps,
    shift_boxes_radially,
)

CAR = (4.6, 1.9, 1.6)
BIKE = (1.8, 0.6, 1.2)
PED = (0.7, 0.7, 1.75)
BARRIER = (2.07, 0.62, 1.0)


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



class TestCleanBarrierTracks(unittest.TestCase):
    def _seq(self, n_frames, extra):
        """A 10-frame barrier row of two blocks (tracks 1, 2), plus ``extra`` boxes in frame 0."""
        seq = {}
        for f in range(n_frames):
            seq[f] = [
                _pred("barrier", 10.0, 0.0, BARRIER, conf=0.6, tid=1),
                _pred("barrier", 12.1, 0.0, BARRIER, conf=0.6, tid=2, yaw=0.02),
                _pred("car", 5.0, 5.0, CAR, conf=0.4, tid=3),
            ]
        seq[0] = seq[0] + extra
        return seq

    def test_turned_box_on_a_row_is_dropped_but_aligned_neighbours_stay(self) -> None:
        turned = _pred("barrier", 10.9, 0.3, BARRIER, conf=0.9, tid=4, yaw=0.6)  # 34 degrees off, 0.95 m away
        out = clean_barrier_tracks(self._seq(10, [turned]), full_conf_frames=0)
        self.assertEqual(sorted(p.track_id for p in out[0]), [1, 2, 3])
        # Same box, aligned with the row: a real neighbour, kept.
        aligned = _pred("barrier", 11.0, 0.7, BARRIER, conf=0.9, tid=4, yaw=0.05)
        out = clean_barrier_tracks(self._seq(10, [aligned]), full_conf_frames=0)
        self.assertEqual(sorted(p.track_id for p in out[0]), [1, 2, 3, 4])
        # Far enough away: kept whatever its heading.
        far = _pred("barrier", 10.0, 2.0, BARRIER, conf=0.9, tid=4, yaw=0.6)
        self.assertEqual(len(clean_barrier_tracks(self._seq(10, [far]), full_conf_frames=0)[0]), 4)
        # Rule off.
        out = clean_barrier_tracks(self._seq(10, [turned]), dup_heading_deg=0.0, full_conf_frames=0)
        self.assertEqual(len(out[0]), 4)

    def test_heading_gap_ignores_front_and_back(self) -> None:
        flipped = _pred("barrier", 10.5, 0.2, BARRIER, conf=0.9, tid=4, yaw=np.pi - 0.05)
        out = clean_barrier_tracks(self._seq(10, [flipped]), full_conf_frames=0)
        self.assertEqual(len(out[0]), 4)

    def test_short_tracks_lose_confidence(self) -> None:
        lone = _pred("barrier", 20.0, 3.0, BARRIER, conf=0.8, tid=7)
        untracked = _pred("barrier", 20.0, -3.0, BARRIER, conf=0.8, tid=0)
        out = clean_barrier_tracks(self._seq(10, [lone, untracked]), full_conf_frames=5)
        conf = {p.track_id: p.confidence for p in out[0]}
        self.assertAlmostEqual(conf[7], 0.8 * np.sqrt(1 / 5))
        self.assertAlmostEqual(conf[0], 0.8 * np.sqrt(1 / 5))
        self.assertAlmostEqual(conf[1], 0.6)  # 10 frames: untouched
        self.assertAlmostEqual(conf[3], 0.4)  # not a barrier
        out = clean_barrier_tracks(self._seq(10, [lone]), full_conf_frames=0)
        self.assertAlmostEqual({p.track_id: p.confidence for p in out[0]}[7], 0.8)


class TestAbsorbRiders(unittest.TestCase):
    def test_rider_on_a_bike_goes_into_the_bike_box(self) -> None:
        bike = _pred("bicycle", 10.0, 0.0, BIKE, tid=1)
        rider = _pred("pedestrian", 10.2, 0.35, PED, tid=2)  # 0.05 m outside the bike's side, raised: on the saddle
        rb = rider.cuboid_points
        rider = CuboidPrediction3D(**{**rider.__dict__, "cuboid_points": [rb[0], rb[1], -0.4, *rb[3:]]})
        walker = _pred("pedestrian", 10.0, 1.5, PED, tid=3)  # beside the bike, 1.2 m off its side
        out = absorb_riders({0: [bike, rider, walker]})
        self.assertEqual([(p.cls_type, p.track_id) for p in out[0]], [("bicycle", 1), ("pedestrian", 3)])
        b = out[0][0].cuboid_points
        bottom = -1.0 - BIKE[2] / 2
        self.assertAlmostEqual(b[2] - b[8] / 2, bottom, places=6)  # bottom kept
        self.assertAlmostEqual(b[2] + b[8] / 2, -0.4 + PED[2] / 2, places=6)  # top at the rider's head

    def test_rider_track_is_dropped_where_the_bike_was_missed(self) -> None:
        frames = {f: [_pred("bicycle", 10.0, 0.0, BIKE, tid=1), _pred("pedestrian", 10.0, 0.1, PED, tid=2)]
                  for f in range(3)}
        frames[3] = [_pred("pedestrian", 10.0, 0.1, PED, tid=2)]
        frames[4] = [_pred("pedestrian", 30.0, 0.0, PED, tid=5)]
        out = absorb_riders(frames)
        self.assertEqual(out[3], [])
        self.assertEqual([p.track_id for p in out[4]], [5])
        self.assertTrue(all([p.cls_type for p in out[f]] == ["bicycle"] for f in range(3)))

    def test_height_is_capped_and_off_switch(self) -> None:
        bike = _pred("motorcycle", 0.0, 0.0, BIKE, tid=1)
        tall = _pred("pedestrian", 0.0, 0.0, (0.7, 0.7, 4.0), tid=2)
        out = absorb_riders({0: [bike, tall]})
        self.assertAlmostEqual(out[0][0].cuboid_points[8], 2.2, places=6)
        same = {0: [bike, tall]}
        self.assertIs(absorb_riders(same, margin_m=-1.0), same)


class TestNuScenesNativePostprocess(unittest.TestCase):
    def test_asymmetric_overlaps_protects_vehicle_and_bike_from_barrier(self) -> None:
        # High-conf barrier adjacent to lower-conf construction_vehicle and bicycle
        frames = {
            0: [
                _pred("barrier", 10.0, 0.0, (0.62, 2.07, 1.05), conf=0.92, tid=1, pts=40),
                _pred("construction_vehicle", 10.2, 0.0, (4.55, 2.52, 2.35), conf=0.55, tid=2, pts=120),
                _pred("barrier", 20.0, 0.0, (0.62, 2.07, 1.05), conf=0.92, tid=3, pts=40),
                _pred("bicycle", 20.0, 0.0, BIKE, conf=0.50, tid=4, pts=15, yaw=np.pi / 2.0),
            ]
        }
        sym = resolve_overlaps(frames, asymmetric=False)
        self.assertEqual(sorted(p.track_id for p in sym[0]), [1, 3])
        asym = resolve_overlaps(frames, asymmetric=True)
        self.assertEqual(sorted(p.track_id for p in asym[0]), [1, 2, 3, 4])

    def test_shift_boxes_radially_moves_only_targeted_class_away_from_origin(self) -> None:
        frames = {
            0: [
                _pred("barrier", 10.0, 0.0, BARRIER, tid=1),
                _pred("car", 0.0, 10.0, CAR, tid=2),
            ]
        }
        out = shift_boxes_radially(frames, {"barrier": 0.12})
        self.assertAlmostEqual(out[0][0].cuboid_points[0], 10.12, places=4)
        self.assertAlmostEqual(out[0][0].cuboid_points[1], 0.0, places=4)
        self.assertAlmostEqual(out[0][1].cuboid_points[1], 10.0, places=4)

    def test_calibrate_track_confidence_ranks_long_lidar_track_above_short_ghost(self) -> None:
        frames = {
            f: [_pred("car", 10.0 + f, 0.0, CAR, conf=0.65, tid=1, pts=50)]
            for f in range(6)
        }
        frames[0].append(_pred("car", 30.0, 5.0, CAR, conf=0.72, tid=2, pts=20))
        frames[0].append(_pred("car", 25.0, -5.0, CAR, conf=0.65, tid=3, pts=0))
        out = calibrate_track_confidence(frames, mean_blend=0.8, len_full=6, len_power=0.5, zero_pts_scale=0.7)
        confs = {p.track_id: p.confidence for p in out[0]}
        self.assertGreater(confs[1], confs[2])
        self.assertGreater(confs[2], confs[3])

    def test_load_tuned_config_profile_isolation(self) -> None:
        from app.modules.lidar_3d.nuscenes_pipeline import load_tuned_config

        cfg_vf = load_tuned_config(guideline_profile="vf_guideline")
        cfg_nusc = load_tuned_config(guideline_profile="nuscenes_native")
        self.assertFalse(cfg_vf.enable_sparse_lidar_anchor)
        self.assertFalse(cfg_vf.enable_track_conf_calibration)
        self.assertFalse(cfg_vf.asymmetric_overlap_resolution)
        self.assertEqual(cfg_vf.tracker_move_lookahead_frames, 1)
        self.assertNotIn("traffic_cone", cfg_vf.use_mask_classes)

        self.assertTrue(cfg_nusc.enable_sparse_lidar_anchor)
        self.assertTrue(cfg_nusc.enable_track_conf_calibration)
        self.assertTrue(cfg_nusc.asymmetric_overlap_resolution)
        self.assertEqual(cfg_nusc.tracker_move_lookahead_frames, 3)
        self.assertIn("traffic_cone", cfg_nusc.use_mask_classes)
        self.assertFalse(cfg_nusc.fit_ground_tilt)
        self.assertNotIn("construction_vehicle", cfg_nusc.dense_large_length_classes)


class TestLabellingThreshold(unittest.TestCase):
    def setUp(self) -> None:
        self.seq = {
            f: [_pred("car", 10, 0, CAR, conf=0.6, tid=1), _pred("car", 30, 0, CAR, conf=0.3, tid=2),
                _pred("pedestrian", 5, 5, PED, conf=0.3, tid=3)]
            for f in range(8)
        }
        self.seq[0].append(_pred("car", 20, 9, CAR, conf=0.6, tid=4))   # seen once: 0.6 x sqrt(1 / 6) = 0.24

    def test_whole_low_score_tracks_go(self) -> None:
        out, tracks, boxes = drop_low_score_tracks(self.seq, {"car": 0.35})
        self.assertEqual((tracks, boxes), (2, 9))
        self.assertEqual({p.track_id for ps in out.values() for p in ps}, {1, 3})
        # The confidences written to CVAT are left as they were.
        self.assertEqual({p.confidence for ps in out.values() for p in ps if p.track_id == 1}, {0.6})

    def test_no_threshold_changes_nothing(self) -> None:
        out, tracks, boxes = drop_low_score_tracks(self.seq, {})
        self.assertIs(out, self.seq)
        self.assertEqual((tracks, boxes), (0, 0))

    def test_boxes_without_a_track_are_scored_alone(self) -> None:
        seq = {0: [_pred("car", 10, 0, CAR, conf=0.9), _pred("car", 20, 0, CAR, conf=0.2)]}
        out, tracks, _ = drop_low_score_tracks(seq, {"car": 0.3})
        self.assertEqual(tracks, 1)
        self.assertEqual([p.confidence for p in out[0]], [0.9])


if __name__ == "__main__":
    unittest.main()
