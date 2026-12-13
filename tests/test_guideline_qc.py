"""Auto QC against the annotation guideline: classes, ranges, the occlusion / track id rule, occluded vs the LiDAR,
the size table, and auto label's stored hints typed with the guideline's issue types."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from app.modules.lidar_3d.prelabel_hints import track_hints
from app.modules.lidar_3d.qc_rules import (
    QCConfig,
    QCCuboid,
    check_points_outside,
    check_range,
    check_size_table,
    check_taxonomy,
    check_track_gaps,
    check_visibility,
    run_qc,
)
from app.pipeline.qc_hints import load_task_hints


def car(frame, x, *, label="Car", track_id=1, occluded=False, l=4.5, w=1.8, h=1.5):
    return QCCuboid(frame=frame, label=label, box=(x, 0.0, -0.9, l, w, h, 0.0), shape_id=track_id,
                    track_id=track_id, occluded=occluded)


def cuboid(x):
    return [x, 0.0, -0.9, 0, 0, 0, 4.5, 1.8, 1.5, 0, 0, 0, 0, 0, 0, 0]


def car_points(x, n=150, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([x - 2.1, -0.8, -1.4], [x + 2.1, 0.8, -0.3], size=(n, 3))


class TestGuidelineTable(unittest.TestCase):
    def test_classes_and_names(self) -> None:
        self.assertEqual(len(gl.CLASSES), 8)
        self.assertEqual(gl.guideline_class("motorcycle"), "Two_wheels")
        self.assertEqual(gl.guideline_class("bicycle"), "Two_wheels")
        self.assertEqual(gl.guideline_class("car"), "Car")
        self.assertIsNone(gl.guideline_class("traffic_cone"))

    def test_size_table_with_tolerance_and_barrier_sides(self) -> None:
        self.assertTrue(gl.size_in_table("Car", (4.5, 1.8, 1.5)))
        self.assertTrue(gl.size_in_table("Car", (5.2, 1.98, 1.66)))     # sedan row + 5 %
        self.assertFalse(gl.size_in_table("Bus", (11.0, 2.9, 3.3)))     # nuScenes-wide bus
        # Barrier heading runs across the barrier: l is the thickness, w the length.
        self.assertTrue(gl.size_in_table("Barrier", (0.6, 2.0, 1.0)))
        self.assertTrue(gl.size_in_table("Barrier", (2.0, 0.6, 1.0)))
        self.assertFalse(gl.size_in_table("Barrier", (0.6, 4.0, 1.0)))


class TestGuidelineRules(unittest.TestCase):
    def test_taxonomy(self) -> None:
        issues = check_taxonomy([car(0, 5), car(0, 9, label="car", track_id=2), car(0, 15, label="traffic_cone", track_id=3)])
        self.assertEqual([(i.track_id, i.severity) for i in issues], [(2, "REVIEW"), (3, "POOR")])

    def test_range_beyond_and_near_the_limit(self) -> None:
        boxes = [car(0, 30, track_id=1), car(0, 49.5, track_id=2), car(0, 55, track_id=3),
                 car(0, 41, label="Pedestrian", track_id=4)]
        issues = {i.track_id: i for i in check_range(boxes, QCConfig())}
        self.assertEqual(set(issues), {2, 3, 4})
        self.assertEqual((issues[2].rule, issues[2].issue_type), ("near_range", gl.UNCERTAIN_SCOPE))
        self.assertEqual(issues[3].rule, "out_of_range")
        self.assertEqual(issues[4].rule, "near_range")

    def test_track_gaps(self) -> None:
        ann = {"tracks": [
            {"id": 1, "label_id": 1, "shapes": [
                {"frame": 0, "points": cuboid(5), "outside": False},
                {"frame": 3, "points": cuboid(8), "outside": True},
                {"frame": 6, "points": cuboid(11), "outside": False},     # hidden 3 frames
                {"frame": 7, "points": cuboid(11), "outside": True},
                {"frame": 17, "points": cuboid(20), "outside": False},    # hidden 10 frames: id reused
            ]},
            {"id": 2, "label_id": 1, "shapes": [
                {"frame": 0, "points": cuboid(5), "outside": True},       # starts hidden: no gap
                {"frame": 2, "points": cuboid(5), "outside": False},
                {"frame": 4, "points": cuboid(5), "outside": True},
            ]},
        ]}
        issues = check_track_gaps(ann, {1: "Car"})
        self.assertEqual([(i.track_id, i.frame, i.value, i.severity, i.issue_type) for i in issues],
                         [(1, 6, 3.0, "REVIEW", gl.ATTRIBUTE_CHECK), (1, 17, 10.0, "POOR", None)])

    def test_occluded_against_the_lidar(self) -> None:
        boxes = [car(f, 10.0, occluded=(f == 2)) for f in range(5)]
        boxes[3] = car(3, 10.0)
        pts = {f: car_points(10.0, seed=f) for f in range(5)}
        pts[3] = np.zeros((0, 3))       # points gone mid-track, occluded off
        issues = check_visibility(boxes, pts.get, QCConfig())
        self.assertEqual(sorted((i.frame, i.rule) for i in issues), [(2, "occluded_check"), (3, "occluded_check")])
        self.assertTrue(all(i.issue_type == gl.ATTRIBUTE_CHECK for i in issues))

    def test_sparse_object(self) -> None:
        boxes = [car(f, 10.0) for f in range(3)]
        issues = check_visibility(boxes, lambda f: car_points(10.0, n=2, seed=f), QCConfig())
        self.assertEqual([(i.rule, i.issue_type) for i in issues], [("sparse", gl.UNCERTAIN_SCOPE)])

    def test_points_outside_a_box_that_is_too_small(self) -> None:
        pts = {f: car_points(10.0, n=200, seed=f) for f in range(3)}
        right = [car(f, 10.0) for f in range(3)]
        self.assertEqual(check_points_outside(right, pts.get, QCConfig()), [])
        small = [car(f, 10.0, l=3.0, w=1.1) for f in range(3)]
        issues = check_points_outside(small, pts.get, QCConfig())
        self.assertEqual([(i.rule, i.severity) for i in issues], [("points_outside", "REVIEW")])   # once per track
        one = [right[0], small[1], right[2]]
        self.assertEqual([i.frame for i in check_points_outside(one, pts.get, QCConfig())], [1])
        # Points that belong to a second box are not "outside" the first one.
        both = small + [car(f, 10.0, track_id=2) for f in range(3)]
        self.assertFalse([i for i in check_points_outside(both, pts.get, QCConfig()) if i.track_id == 1])

    def test_size_table_once_per_object(self) -> None:
        boxes = [car(f, 10.0, label="Bus", l=11.0, w=2.9, h=3.3) for f in range(3)]
        issues = check_size_table(boxes, set())
        self.assertEqual(len(issues), 1)

    def test_run_qc_fills_criterion_and_issue_type(self) -> None:
        report = run_qc([car(0, 49.5), car(1, 49.5)]).to_dict()
        near = next(i for i in report["issues"] if i["rule"] == "near_range")
        self.assertEqual((near["criterion"], near["issue_type"]), (gl.TAXONOMY, gl.UNCERTAIN_SCOPE))
        self.assertEqual(report["by_issue_type"][gl.UNCERTAIN_SCOPE], 1)
        self.assertEqual(set(report["by_criterion"]), set(gl.CRITERIA))


def pred(x, conf=0.8, pts=50, **attrs):
    return CuboidPrediction3D(
        cls_type="car", cuboid_points=box7_to_cvat_cuboid16(np.array([x, 0.0, -0.9, 4.5, 1.8, 1.5, 0.0])),
        heading_points=None, confidence=conf, track_id=1, occluded=False, attributes=dict(attrs), num_pts=pts,
    )


class TestPrelabelHints(unittest.TestCase):
    def test_each_kind_of_hint(self) -> None:
        items = [
            (0, pred(10, conf=0.2)),
            (1, pred(11, conf=0.2, interp="1")),
            (2, pred(12, conf=0.2, interp="1")),
            (3, pred(13, conf=0.2, joined="1")),
            (4, pred(14, conf=0.2, unsure_split="1")),
        ]
        hints = track_hints(items, low_conf_cut=0.3)
        kinds = [(h["frame"], h["issue_type"]) for h in hints]
        self.assertIn((0, gl.UNCERTAIN_CLASS), kinds)
        self.assertIn((1, gl.ATTRIBUTE_CHECK), kinds)       # one hint for the stretch 1-2
        self.assertEqual(sum(1 for _f, t in kinds if t == gl.ATTRIBUTE_CHECK), 1)
        self.assertIn((3, gl.UNCERTAIN_TRACK), kinds)
        self.assertIn((4, gl.UNCERTAIN_TRACK), kinds)
        self.assertEqual(hints[0]["center"][0], 10.0)

    def test_sparse_track(self) -> None:
        hints = track_hints([(0, pred(10, pts=3)), (1, pred(11, pts=5))], low_conf_cut=0.1)
        self.assertEqual([(h["frame"], h["issue_type"]) for h in hints], [(1, gl.LOW_VISIBILITY)])

    def test_a_confident_well_seen_track_has_none(self) -> None:
        self.assertEqual(track_hints([(0, pred(10)), (1, pred(11))], low_conf_cut=0.3), [])


class TestHintStore(unittest.TestCase):
    def test_hints_of_the_latest_upload_not_rolled_back(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)

            def run(name, created, rolled_back, hint_msg):
                d = ws / f"task_5_{name}"
                d.mkdir()
                (d / "latest_upload_receipt.json").write_text(json.dumps(
                    {"created_at": created, "rolled_back": rolled_back}))
                rec = {"track_key": "pf3d_1", "label": "Car", "keyframes": [],
                       "qc_hints": [{"frame": 0, "issue_type": gl.LOW_VISIBILITY, "message": hint_msg,
                                     "center": [1, 2, 3]}]}
                (d / "predictions.jsonl").write_text(json.dumps(rec) + "\n")

            run("a", "2026-12-01T00:00:00", False, "old")
            run("b", "2026-12-03T00:00:00", True, "undone")
            run("c", "2026-12-02T00:00:00", False, "current")
            (ws / "task_6_x").mkdir()
            hints = load_task_hints(ws, 5)
            self.assertEqual([(h["message"], h["label"]) for h in hints], [("current", "Car")])
            self.assertEqual(load_task_hints(ws, 6), [])


if __name__ == "__main__":
    unittest.main()
