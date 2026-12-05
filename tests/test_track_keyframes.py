"""Tests for sparse track keyframes: which boxes are written as CVAT keyframes."""

from __future__ import annotations

import math
import random
import unittest

from app.cvat.track_interpolation import track_frame_shapes
from app.modules.lidar_3d.adapter import build_track_records, keyframe_tolerance_from_params
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.qc_rules import (
    QCConfig,
    cvat_cuboid_to_box7,
    low_confidence_cut,
    parse_lqs_score,
    size_clamp_status,
)
from app.modules.lidar_3d.track_keyframes import (
    KeyframeTolerance,
    max_tolerance_excess,
    select_keyframes,
)


def _cuboid(x: float, y: float = 0.0, yaw: float = 0.0, *, length: float = 4.5) -> list:
    return [x, y, -0.9, 0.0, 0.0, yaw, length, 1.9, 1.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class SelectKeyframesTests(unittest.TestCase):
    def test_straight_drive_keeps_only_the_ends(self) -> None:
        frames = list(range(20))
        points = [_cuboid(1.5 * f) for f in frames]
        self.assertEqual(select_keyframes(frames, points), [0, 19])

    def test_jitter_inside_the_tolerance_is_smoothed_away(self) -> None:
        frames = list(range(12))
        points = [
            _cuboid(f + (0.05 if f % 2 else -0.05), yaw=math.radians(2.0 if f % 3 else -2.0))
            for f in frames
        ]
        self.assertEqual(select_keyframes(frames, points), [0, 11])

    def test_turn_keeps_a_keyframe_where_the_heading_bends(self) -> None:
        frames = list(range(21))
        points = [_cuboid(float(f), yaw=math.radians(9.0 * min(f, 10))) for f in frames]
        self.assertEqual(select_keyframes(frames, points), [0, 10, 20])

    def test_heading_flip_keeps_both_sides_of_the_jump(self) -> None:
        frames = list(range(11))
        points = [_cuboid(0.0, yaw=0.0 if f < 5 else math.pi) for f in frames]
        kept = select_keyframes(frames, points)
        self.assertIn(4, kept)
        self.assertIn(5, kept)
        self.assertLessEqual(max_tolerance_excess(frames, points, kept), 1.0)

    def test_must_keep_frames_stay_keyframes(self) -> None:
        frames = list(range(10))
        points = [_cuboid(float(f)) for f in frames]
        self.assertEqual(select_keyframes(frames, points, must_keep=[3, 7]), [0, 3, 7, 9])

    def test_short_runs_keep_every_box(self) -> None:
        self.assertEqual(select_keyframes([4], [_cuboid(0.0)]), [0])
        self.assertEqual(select_keyframes([4, 5], [_cuboid(0.0), _cuboid(9.0)]), [0, 1])

    def test_interpolation_follows_frame_numbers_not_list_positions(self) -> None:
        frames = [0, 2, 3, 6]
        points = [_cuboid(2.0 * f) for f in frames]
        self.assertEqual(select_keyframes(frames, points), [0, 3])

    def test_every_rebuilt_box_stays_inside_the_tolerance(self) -> None:
        frames = list(range(30))
        points = [_cuboid(float(f), y=0.02 * (f - 15) ** 2, yaw=0.03 * f) for f in frames]
        for scale in (0.05, 0.2, 0.5):
            tol = KeyframeTolerance.scaled(scale)
            kept = select_keyframes(frames, points, tol)
            self.assertLessEqual(max_tolerance_excess(frames, points, kept, tol), 1.0)

    def test_looser_tolerance_keeps_fewer_keyframes(self) -> None:
        frames = list(range(30))
        points = [_cuboid(float(f), y=0.02 * (f - 15) ** 2) for f in frames]
        tight = select_keyframes(frames, points, KeyframeTolerance.scaled(0.05))
        loose = select_keyframes(frames, points, KeyframeTolerance.scaled(0.5))
        self.assertLess(len(loose), len(tight))

    def test_rejects_bad_input(self) -> None:
        with self.assertRaises(ValueError):
            select_keyframes([0, 1], [_cuboid(0.0)])
        with self.assertRaises(ValueError):
            select_keyframes([0, 2, 1], [_cuboid(0.0)] * 3)
        with self.assertRaises(ValueError):
            KeyframeTolerance(center_m=0.0)

    def test_scaled_tolerance_keeps_the_default_ratios(self) -> None:
        tol = KeyframeTolerance.scaled(0.4)
        self.assertAlmostEqual(tol.center_m, 0.4)
        self.assertAlmostEqual(tol.yaw_deg, 10.0)
        self.assertAlmostEqual(tol.size_m, 0.2)
        self.assertEqual(KeyframeTolerance.scaled(0.2), KeyframeTolerance())


def _pred(x: float, *, score: str = "0.80", flag: str = "OK", track_id: int = 1) -> CuboidPrediction3D:
    return CuboidPrediction3D(
        cls_type="car", cuboid_points=_cuboid(x), heading_points=None, confidence=float(score),
        track_id=track_id, occluded=flag != "OK", attributes={"lqs_flag": flag, "lqs_score": score},
    )


def _track(frames, *, x0: float = 0.0, scores=None, flags=None) -> list:
    return [
        (f, "car", _pred(x0 + 1.5 * f, score=(scores or {}).get(f, "0.80"), flag=(flags or {}).get(f, "OK")))
        for f in frames
    ]


def _kf_frames(rec) -> list:
    return [(k.frame, k.outside) for k in rec.keyframes]


class BuildTrackRecordsTests(unittest.TestCase):
    def test_dense_mode_writes_every_frame_as_before(self) -> None:
        recs, stats = build_track_records({1: _track(range(5))}, 9, module_id="m", tolerance=None)
        self.assertEqual(_kf_frames(recs[0]), [(0, False), (1, False), (2, False), (3, False), (4, False), (5, True)])
        self.assertEqual((stats.boxes, stats.keyframes), (5, 5))
        self.assertEqual((recs[0].track_key, recs[0].label, recs[0].source_module), ("pf3d_1", "car", "m"))

    def test_sparse_mode_keeps_the_run_ends_and_closes_the_track(self) -> None:
        recs, stats = build_track_records({1: _track(range(10))}, 20, module_id="m", tolerance=KeyframeTolerance())
        self.assertEqual(_kf_frames(recs[0]), [(0, False), (9, False), (10, True)])
        self.assertEqual((stats.boxes, stats.keyframes), (10, 2))

    def test_each_run_between_gaps_is_thinned_on_its_own(self) -> None:
        items = _track(list(range(5)) + list(range(8, 13)))
        recs, _stats = build_track_records({1: items}, 20, module_id="m", tolerance=KeyframeTolerance())
        self.assertEqual(
            _kf_frames(recs[0]),
            [(0, False), (4, False), (5, True), (8, False), (12, False), (13, True)],
        )

    def test_a_track_reaching_the_last_frame_is_not_closed(self) -> None:
        recs, _stats = build_track_records({1: _track(range(3, 8))}, 7, module_id="m", tolerance=KeyframeTolerance())
        self.assertEqual(_kf_frames(recs[0]), [(3, False), (7, False)])

    def test_a_low_confidence_box_is_shown_on_its_own_frame_only(self) -> None:
        tracks = {1: _track(range(10), scores={4: "0.05"}), 2: _track(range(10), x0=50.0)}
        recs, stats = build_track_records(tracks, 20, module_id="m", tolerance=KeyframeTolerance())
        self.assertEqual([k.frame for k in recs[0].keyframes if not k.outside], [0, 4, 5, 9])
        self.assertEqual([k.attributes["lqs_score"] for k in recs[0].keyframes[1:3]], ["0.05", "0.80"])
        self.assertEqual(stats.review_keyframes, 2)

    def test_quality_flag_changes_start_keyframes(self) -> None:
        flags = {f: "POOR" for f in range(3, 7)}
        recs, _stats = build_track_records(
            {1: _track(range(10), flags=flags)}, 20, module_id="m", tolerance=KeyframeTolerance(),
        )
        kfs = [k for k in recs[0].keyframes if not k.outside]
        self.assertEqual([(k.frame, k.attributes["lqs_flag"], k.occluded) for k in kfs],
                         [(0, "OK", False), (3, "POOR", True), (7, "OK", False), (9, "OK", False)])

    def test_the_least_confident_box_of_a_track_stays_a_keyframe(self) -> None:
        # 0.70 is not in the job's low band, but QC reports the track at its least confident box.
        recs, _stats = build_track_records(
            {1: _track(range(10), scores={6: "0.70"})}, 20, module_id="m", tolerance=KeyframeTolerance(),
        )
        self.assertEqual([k.frame for k in recs[0].keyframes if not k.outside], [0, 6, 9])

    def test_the_label_comes_from_the_earliest_box(self) -> None:
        items = [(f, "truck" if f == 0 else "car", _pred(1.5 * f)) for f in range(4)]
        recs, _stats = build_track_records({1: items[::-1]}, 9, module_id="m", tolerance=KeyframeTolerance())
        self.assertEqual(recs[0].label, "truck")
        self.assertEqual([k.frame for k in recs[0].keyframes], [0, 3, 4])

    def test_parameters_pick_the_tolerance(self) -> None:
        self.assertEqual(keyframe_tolerance_from_params({}), KeyframeTolerance())
        self.assertIsNone(keyframe_tolerance_from_params({"sparse_keyframes": False}))
        self.assertEqual(keyframe_tolerance_from_params({"keyframe_tolerance_m": 0.4}), KeyframeTolerance.scaled(0.4))
        self.assertEqual(keyframe_tolerance_from_params({"keyframe_tolerance_m": 9}), KeyframeTolerance.scaled(1.0))
        self.assertEqual(keyframe_tolerance_from_params({"keyframe_tolerance_m": "abc"}), KeyframeTolerance())


def _drift_in_tolerances(shown: list, actual: list, tol: KeyframeTolerance) -> float:
    center = math.dist(shown[0:3], actual[0:3])
    yaw = abs(math.degrees(math.atan2(math.sin(shown[5] - actual[5]), math.cos(shown[5] - actual[5]))))
    size = max(abs(shown[i] - actual[i]) for i in range(6, 9))
    return max(center / tol.center_m, yaw / tol.yaw_deg, size / tol.size_m)


def _random_track(rng: random.Random, frames: list) -> list:
    items, x, y, yaw = [], 0.0, 0.0, 0.0
    for f in frames:
        x, y, yaw = x + 1.2 + rng.uniform(-0.15, 0.15), y + rng.uniform(-0.1, 0.1), yaw + rng.uniform(-0.05, 0.05)
        flag = rng.choice(["OK", "OK", "REVIEW", "POOR"])
        score = f"{rng.uniform(0.05, 0.95):.2f}"
        length = 4.62 * 0.82 if rng.random() < 0.2 else 4.5   # 4.62 * 0.82 sits on the car's lower clamp
        items.append((f, "car", CuboidPrediction3D(
            cls_type="car", cuboid_points=_cuboid(x, y, yaw, length=length), heading_points=None,
            confidence=float(score), track_id=1, occluded=flag != "OK",
            attributes={"lqs_flag": flag, "lqs_score": score},
        )))
    return items


class RoundTripTests(unittest.TestCase):
    """What CVAT shows from the written keyframes, frame by frame, against the pipeline's boxes."""

    def test_cvat_shows_every_box_within_tolerance_and_every_flag_exactly(self) -> None:
        tol = KeyframeTolerance()
        frames = [f for f in range(40) if f not in (17, 18)]
        items = _random_track(random.Random(7), frames)
        recs, _stats = build_track_records({1: items}, 45, module_id="m", tolerance=tol)
        shapes = [
            {"frame": k.frame, "type": "cuboid", "points": k.points, "outside": k.outside,
             "occluded": k.occluded, "attributes": k.attributes}
            for k in recs[0].keyframes
        ]
        shown = {s.frame: s for s in track_frame_shapes(shapes, 45)}
        self.assertEqual(sorted(shown), frames)
        self.assertLess(len([k for k in recs[0].keyframes if not k.outside]), len(frames))

        cut = low_confidence_cut([float(p.attributes["lqs_score"]) for _f, _l, p in items], QCConfig())

        def review(occluded: bool, attrs: dict) -> tuple:
            return occluded, attrs["lqs_flag"], attrs["size_clamped"], parse_lqs_score(attrs["lqs_score"]) < cut

        clamps = set()
        for frame, _label, pred in items:
            clamp = size_clamp_status("car", cvat_cuboid_to_box7(pred.cuboid_points))
            clamps.add(clamp)
            source = shown[frame].keyframe
            self.assertEqual(review(source["occluded"], source["attributes"]),
                             review(pred.occluded, {**pred.attributes, "size_clamped": clamp}), f"frame {frame}")
            self.assertLessEqual(_drift_in_tolerances(shown[frame].points, pred.cuboid_points, tol), 1.0 + 1e-9)
        self.assertEqual(clamps, {"none", "min"})
        least_confident = min((float(p.attributes["lqs_score"]), f) for f, _l, p in items)[1]
        self.assertTrue(shown[least_confident].is_keyframe)


if __name__ == "__main__":
    unittest.main()
