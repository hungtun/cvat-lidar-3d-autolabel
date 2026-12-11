"""Auto QC counts what a reviewer has to look at: one entry per object, its issues grouped per rule, and a pedestrian's
length and width are not held to the 5 % track size lock (they change with the stride)."""

from __future__ import annotations

import unittest

from app.modules.lidar_3d.qc_rules import QCConfig, QCCuboid, QCIssue, check_track_sizes, group_by_object, run_qc


def ped(frame, *, l=0.58, w=0.62, h=1.75, track_id=6):
    return QCCuboid(frame=frame, label="Pedestrian", box=(5.0 + 0.6 * frame, 2.0, -0.9, l, w, h, 0.0),
                    shape_id=track_id, track_id=track_id)


def car(frame, *, l=4.0, track_id=1):
    return QCCuboid(frame=frame, label="Car", box=(10.0 + 2.0 * frame, -4.0, -0.9, l, 1.9, 1.6, 0.0),
                    shape_id=track_id, track_id=track_id)


def issue(rule, frame, *, track_id=None, shape_id=None, severity="REVIEW", criterion="Size Consistency",
          issue_type=None, dimension=None, message="m"):
    return QCIssue(rule=rule, severity=severity, frame=frame, label="Pedestrian", message=message,
                   shape_id=shape_id, track_id=track_id, criterion=criterion, issue_type=issue_type,
                   dimension=dimension)


class PedestrianTrackSize(unittest.TestCase):
    def frames(self, **odd):
        """A pedestrian on frames 0-6 at the usual size, frame 3 changed to ``odd``."""
        return [ped(f, **(odd if f == 3 else {})) for f in range(7)]

    def test_a_stride_in_length_or_width_is_not_reported(self) -> None:
        self.assertEqual(check_track_sizes(self.frames(l=0.54), QCConfig()), [])   # 4 cm, 7 %
        self.assertEqual(check_track_sizes(self.frames(w=0.69), QCConfig()), [])   # 7 cm, 11 %: under the 8 cm floor

    def test_length_past_10_percent_and_8_cm_is_reported(self) -> None:
        review, = check_track_sizes(self.frames(l=0.49), QCConfig())             # 9 cm, 16 %
        self.assertEqual((review.frame, review.severity, review.dimension), (3, "REVIEW", "length"))
        poor, = check_track_sizes(self.frames(l=0.42), QCConfig())               # 16 cm, 28 %
        self.assertEqual((poor.severity, poor.dimension), ("POOR", "length"))

    def test_the_floor_holds_for_a_small_pedestrian(self) -> None:
        # Usual width 0.40 m: 10 % would be 4 cm, the floor keeps it at 8 cm.
        small = [ped(f, w=(0.34 if f == 3 else 0.40)) for f in range(7)]
        self.assertEqual(check_track_sizes(small, QCConfig()), [])
        small[3] = ped(3, w=0.31)
        bad, = check_track_sizes(small, QCConfig())
        self.assertEqual((bad.dimension, bad.severity), ("width", "POOR"))      # 9 cm is 22 % of 0.40 m

    def test_height_keeps_the_5_percent_lock(self) -> None:
        issue, = check_track_sizes(self.frames(h=1.65), QCConfig())             # 10 cm, 6 %
        self.assertEqual((issue.severity, issue.dimension), ("REVIEW", "height"))

    def test_other_classes_keep_the_5_percent_lock(self) -> None:
        cars = [car(f, l=(4.25 if f == 3 else 4.0)) for f in range(7)]          # 25 cm, 6 %
        issue, = check_track_sizes(cars, QCConfig())
        self.assertEqual((issue.frame, issue.severity, issue.dimension), (3, "REVIEW", "length"))


class GroupByObject(unittest.TestCase):
    def test_a_track_off_on_six_frames_is_one_object_and_one_rule(self) -> None:
        issues = [issue("track_size", f, track_id=6, shape_id=6, dimension="length", message=f"F{f}") for f in range(1, 7)]
        issues[3].severity = "POOR"
        obj, = group_by_object(issues)
        self.assertEqual((obj["track_id"], obj["severity"], obj["frame"], obj["issue_count"]), (6, "POOR", 4, 6))
        rule, = obj["rules"]
        self.assertEqual(rule["frames"], [1, 2, 3, 4, 5, 6])
        self.assertEqual((rule["count"], rule["dimensions"], rule["frame"], rule["message"]), (6, ["length"], 4, "F4"))

    def test_rules_of_one_track_merge_into_one_object(self) -> None:
        issues = [
            issue("track_size", 2, track_id=2, dimension="width"),
            issue("track_size", 5, track_id=2, dimension="length"),
            issue("occluded_check", 4, track_id=2, criterion="Track ID & Interpolation", issue_type="ATTRIBUTE_CHECK"),
            issue("floating_or_sunk", 1, track_id=2, severity="POOR", criterion="Cuboid Accuracy"),
            issue("track_size", 3, track_id=8),
        ]
        two, eight = group_by_object(issues)
        self.assertEqual((two["track_id"], two["severity"], two["frame"], two["frames"]), (2, "POOR", 1, [1, 2, 4, 5]))
        self.assertEqual([r["rule"] for r in two["rules"]], ["floating_or_sunk", "track_size", "occluded_check"])
        self.assertEqual(two["rules"][1]["dimensions"], ["length", "width"])
        self.assertEqual(two["criteria"], ["Cuboid Accuracy", "Size Consistency", "Track ID & Interpolation"])
        self.assertEqual(two["issue_types"], ["ATTRIBUTE_CHECK"])
        self.assertEqual(eight["track_id"], 8)

    def test_shapes_and_boxes_without_an_id_are_their_own_objects(self) -> None:
        issues = [issue("size_abnormal", 0, shape_id=40), issue("size_table", 0, shape_id=40),
                  issue("size_abnormal", 0), issue("size_abnormal", 0)]
        objects = group_by_object(issues)
        self.assertEqual([o.get("shape_id") for o in objects], [40, None, None])
        self.assertEqual(objects[0]["issue_count"], 2)

    def test_the_report_lists_objects_next_to_issues(self) -> None:
        boxes = [ped(f, l=(0.42 if f in (2, 4) else 0.58)) for f in range(7)]
        report = run_qc(boxes, None, QCConfig()).to_dict()
        self.assertEqual(report["by_rule"], {"track_size": 2})
        obj, = report["objects"]
        self.assertEqual((obj["track_id"], obj["rules"][0]["frames"], obj["criteria"]), (6, [2, 4], ["Size Consistency"]))


if __name__ == "__main__":
    unittest.main()
