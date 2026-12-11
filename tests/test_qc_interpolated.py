"""Auto QC reads tracks as CVAT shows them: the boxes CVAT interpolates between keyframes are checked, one issue per
stretch, and a track whose last keyframe is visible (CVAT shows it until the end of the job) is reported."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.qc_rules import QCConfig, boxes_from_cvat_annotations, check_open_tracks, run_qc
from app.modules.lidar_3d.qc_tuning import inject_errors
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def cuboid(x, l=4.5):
    return [x, 0.0, -0.9, 0, 0, 0, l, 1.8, 1.5, 0, 0, 0, 0, 0, 0, 0]


def kf(frame, x, *, outside=False, occluded=False, attributes=()):
    return {"frame": frame, "type": "cuboid", "points": cuboid(x), "outside": outside, "occluded": occluded,
            "attributes": list(attributes)}


def track(tid, *shapes, source="manual"):
    return {"id": tid, "label_id": 1, "source": source, "attributes": [], "shapes": list(shapes)}


def car_points(x, n=150, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform([x - 2.1, -0.8, -1.4], [x + 2.1, 0.8, -0.3], size=(n, 3))


class ReadTracksAsCvatShowsThem(unittest.TestCase):
    def test_interpolated_boxes_take_the_left_keyframe_and_stop_at_the_last_keyframe(self) -> None:
        ann = {"shapes": [], "tracks": [
            track(5, kf(0, 10.0, occluded=True, attributes=[{"spec_id": 100, "value": "a"}]),
                  kf(4, 14.0, attributes=[{"spec_id": 100, "value": "b"}])),   # open: no outside after frame 4
            track(6, kf(0, 30.0), kf(2, 30.0), kf(4, 30.0, outside=True)),
        ]}
        boxes = boxes_from_cvat_annotations(ann, {1: "Car"}, {100: "note"})
        five = {b.frame: b for b in boxes if b.track_id == 5}
        six = {b.frame: b for b in boxes if b.track_id == 6}
        self.assertEqual(sorted(five), [0, 1, 2, 3, 4])               # the tail after frame 4 is open_track's
        self.assertEqual(sorted(six), [0, 1, 2, 3])                   # shown up to the outside keyframe
        self.assertEqual([five[f].keyframe for f in range(5)], [True, False, False, False, True])
        self.assertEqual(five[2].between, (0, 4))
        self.assertAlmostEqual(five[2].box[0], 12.0)
        self.assertTrue(five[3].occluded)                             # from the keyframe on its left
        self.assertFalse(five[4].occluded)
        self.assertEqual(five[3].attributes, {"note": "a"})
        self.assertEqual(six[3].between, (2, 4))


class InterpolatedStretches(unittest.TestCase):
    def test_a_box_drifting_off_its_object_between_keyframes_is_reported_once(self) -> None:
        # Keyframes at 0 and 6 sit on the car, but the car is elsewhere on frames 2-4 (the ego turned): CVAT's
        # interpolated boxes there hold no points.
        ann = {"shapes": [], "tracks": [track(5, kf(0, 10.0), kf(6, 10.0), kf(7, 10.0, outside=True))]}
        boxes = boxes_from_cvat_annotations(ann, {1: "Car"})
        pts = {f: car_points(16.0 if 2 <= f <= 4 else 10.0, seed=f) for f in range(7)}
        report = run_qc(boxes, pts.get, QCConfig())
        visibility = [i for i in report.issues if i.rule == "occluded_check"]
        self.assertEqual([(i.frame, i.track_id) for i in visibility], [(2, 5)])
        self.assertIn("keyframe 0 và 6; 3 frame từ 2 tới 4", visibility[0].message)
        self.assertIn("lệch khỏi vật", visibility[0].message)
        self.assertEqual(report.interpolated_count, 5)

    def test_duplicates_on_interpolated_boxes_are_reported_once_per_stretch(self) -> None:
        # A parked car keyframed on every frame, and a sparse track sliding over it between keyframes 0 and 6.
        ann = {"shapes": [], "tracks": [
            track(1, *[kf(f, 10.0) for f in range(7)]),
            track(2, kf(0, 9.0), kf(6, 11.4)),
        ]}
        report = run_qc(boxes_from_cvat_annotations(ann, {1: "Car"}), None, QCConfig())
        dups = sorted((i.frame, i.track_id) for i in report.issues if i.rule == "duplicate")
        self.assertEqual(len(dups), 3)                                # keyframe 0, keyframe 6, one for frames 1-5
        stretch = next(i for i in report.issues if i.rule == "duplicate" and i.frame == 1)
        self.assertEqual((stretch.track_id, stretch.other_shape_id), (2, 1))
        self.assertIn("5 frame từ 1 tới 5", stretch.message)

    def test_tuning_injects_errors_on_keyframes_only(self) -> None:
        ann = {"shapes": [], "tracks": [track(t, kf(0, 10.0 * t), kf(8, 10.0 * t)) for t in range(1, 6)]}
        boxes = boxes_from_cvat_annotations(ann, {1: "Car"})
        keyframes = {(b.frame, b.shape_id, b.track_id) for b in boxes if b.keyframe}
        _out, errors = inject_errors(boxes, rate=0.5, seed=1)
        self.assertTrue(errors)
        self.assertTrue(all(e.key in keyframes or e.kind == "duplicate" for e in errors))
        self.assertTrue(all(e.original_key in keyframes for e in errors if e.kind == "duplicate"))


class OpenTracks(unittest.TestCase):
    ANN = {"tracks": [
        track(5, kf(0, 10.0), kf(1, 10.0), kf(2, 10.0)),            # last keyframe visible: held to frame 6
        track(6, kf(0, 30.0), kf(3, 30.0, outside=True)),            # ends properly
        track(7, kf(0, 20.0), kf(6, 20.0)),                          # last keyframe on the job's last frame
    ]}

    def test_without_points_the_track_is_flagged_for_review(self) -> None:
        issues = check_open_tracks(self.ANN, {1: "Car"}, stop_frame=6)
        self.assertEqual([(i.track_id, i.frame, i.value, i.severity, i.issue_type) for i in issues],
                         [(5, 3, 4.0, "REVIEW", gl.ATTRIBUTE_CHECK)])
        self.assertIn("frame 3–6", issues[0].message)

    def test_the_object_gone_from_the_held_box_is_poor(self) -> None:
        pts = {f: car_points(10.0, seed=f) if f <= 2 else np.zeros((0, 3)) for f in range(7)}
        issue, = check_open_tracks(self.ANN, {1: "Car"}, 6, pts.get, QCConfig())
        self.assertEqual((issue.severity, issue.issue_type), ("POOR", None))
        self.assertIn("4/4", issue.message)

    def test_the_object_still_in_the_held_box_stays_review(self) -> None:
        pts = {f: car_points(10.0, seed=f) for f in range(7)}
        issue, = check_open_tracks(self.ANN, {1: "Car"}, 6, pts.get, QCConfig())
        self.assertEqual((issue.severity, issue.issue_type), ("REVIEW", gl.ATTRIBUTE_CHECK))
        self.assertIn("vẫn thấy", issue.message)

    def test_qc_endpoint_reads_the_job_end_and_interpolated_boxes(self) -> None:
        state = MockCVATState()
        state.add_task(
            task_id=78, job_id=780, name="QC open", dimension="3d", num_frames=6,
            labels=[{"id": 1, "name": "Car", "type": "cuboid", "attributes": []}],
            existing_annotations={"shapes": [], "tags": [], "tracks": [
                track(5, kf(0, 10.0), kf(2, 14.0)),                  # frame 1 interpolated, frames 3-5 held
                track(6, kf(0, 30.0), kf(1, 30.0, outside=True)),
            ]},
        )
        with tempfile.TemporaryDirectory() as tmp, MockCVATServer(state) as srv:
            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = Path(tmp) / "ws"
            settings.cvat_host = srv.base_url
            settings.cvat_token = "test-tok"
            tc = TestClient(create_app(PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter)))
            res = tc.post("/api/qc/run", json={"job_id": 780, "check_ground": False})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual((body["box_count"], body["interpolated_count"]), (4, 1))
        self.assertTrue(body["track_ends_checked"])
        self.assertEqual(body["by_rule"], {"open_track": 1})
        issue = body["issues"][0]
        self.assertEqual((issue["track_id"], issue["frame"], issue["severity"]), (5, 3, "REVIEW"))
        self.assertEqual((issue["criterion"], issue["issue_type"]), (gl.TRACK, gl.ATTRIBUTE_CHECK))


if __name__ == "__main__":
    unittest.main()
