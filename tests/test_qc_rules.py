"""Tests for the Auto QC rules and the size-clamp flag."""

from __future__ import annotations

import math
import unittest

import numpy as np

from app.modules.lidar_3d.qc_rules import (
    QCConfig,
    QCCuboid,
    boxes_from_cvat_annotations,
    canonical_class,
    check_duplicates,
    check_ground,
    check_size,
    check_track_flips,
    parse_lqs_score,
    run_qc,
    size_clamp_status,
)


def _car(frame: int, x: float, y: float, yaw: float = 0.0, *, l: float = 4.5, w: float = 1.9,
         h: float = 1.6, z: float = -0.9, shape_id: int = 1, track_id=None) -> QCCuboid:
    return QCCuboid(frame=frame, label="car", box=(x, y, z, l, w, h, yaw), shape_id=shape_id, track_id=track_id)


def _flat_ground(z: float = -1.7, half: float = 10.0, step: float = 0.25) -> np.ndarray:
    xs, ys = np.meshgrid(np.arange(-half, half, step), np.arange(-half, half, step))
    return np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, z)], axis=1)


class QCRulesTests(unittest.TestCase):
    def test_canonical_class_handles_cvat_label_styles(self) -> None:
        self.assertEqual(canonical_class("Car"), "car")
        self.assertEqual(canonical_class("vehicle.car"), "car")
        self.assertEqual(canonical_class("human.pedestrian.adult"), "pedestrian")
        self.assertEqual(canonical_class("Cyclist"), "bicycle")
        self.assertIsNone(canonical_class("traffic_light"))

    def test_size_clamp_status_spots_boxes_on_a_bound(self) -> None:
        self.assertEqual(size_clamp_status("car", (0, 0, 0, 4.62 * 0.82, 1.9, 1.6, 0)), "min")
        self.assertEqual(size_clamp_status("Pedestrian", (0, 0, 0, 0.7, 0.6, 2.1, 0)), "max")
        self.assertEqual(size_clamp_status("car", (0, 0, 0, 4.5, 1.9, 1.6, 0)), "none")
        self.assertEqual(size_clamp_status("unknown thing", (0, 0, 0, 1, 1, 1, 0)), "none")

    def test_size_rule_flags_review_and_poor(self) -> None:
        issues = check_size([
            _car(0, 0, 0),                          # normal
            _car(0, 10, 0, l=6.4, shape_id=2),      # a bit too long
            _car(0, 20, 0, l=9.5, shape_id=3),      # far too long
        ])
        self.assertEqual([(i.shape_id, i.severity) for i in issues], [(2, "REVIEW"), (3, "POOR")])

    def test_ground_rule_flags_floating_and_sunk(self) -> None:
        ground = _flat_ground(-1.7)
        boxes = [
            _car(0, 0, 0, z=-0.9),                 # bottom -1.7: on the ground
            _car(0, 6, 0, z=-0.4, shape_id=2),     # bottom -1.2: floating 0.5 m
            _car(0, -6, 0, z=-1.8, shape_id=3),    # bottom -2.6: sunk 0.9 m
        ]
        issues = check_ground(boxes, lambda _f: ground, QCConfig())
        got = {i.shape_id: (i.severity, i.value > 0) for i in issues}
        self.assertEqual(got, {2: ("REVIEW", True), 3: ("POOR", False)})

    def test_ground_rule_falls_back_to_frame_plane_when_ring_has_no_ground(self) -> None:
        # Ground everywhere except around x=30, where only a 3 m high wall is visible.
        ground = _flat_ground(-1.7, half=40.0, step=0.5)
        ground = ground[np.hypot(ground[:, 0] - 30.0, ground[:, 1]) > 6.0]
        wall = np.array([[30.0 + dx, dy, 1.5] for dx in np.arange(-3.5, 3.5, 0.2) for dy in (-3.2, 3.2)])
        pts = np.vstack([ground, wall])
        boxes = [
            QCCuboid(frame=0, label="bus", box=(30.0, 0.0, -0.2, 11.0, 2.9, 3.0, 0.0), shape_id=1),   # on the road
            QCCuboid(frame=0, label="car", box=(-10.0, 0.0, -1.6, 4.5, 1.9, 1.6, 0.0), shape_id=2),   # sunk 0.7 m
        ]
        issues = check_ground(boxes, lambda _f: pts, QCConfig())
        self.assertEqual([(i.shape_id, i.severity) for i in issues], [(2, "POOR")])

    def test_ground_rule_skips_frames_without_points(self) -> None:
        self.assertEqual(check_ground([_car(0, 0, 0, z=3.0)], lambda _f: None, QCConfig()), [])

    def test_duplicate_rule(self) -> None:
        issues = check_duplicates([
            _car(0, 0, 0, shape_id=1),
            _car(0, 0.2, 0.05, shape_id=2),   # same object twice
            _car(0, 8, 0, shape_id=3),        # separate car
            _car(1, 0.2, 0.05, shape_id=4),   # other frame: no clash
        ], QCConfig())
        self.assertEqual(len(issues), 1)
        self.assertEqual((issues[0].shape_id, issues[0].other_shape_id, issues[0].severity), (1, 2, "POOR"))

    def test_track_flip_rule(self) -> None:
        boxes = [
            _car(0, 0, 0, yaw=0.10, track_id=7),
            _car(1, 0.5, 0, yaw=0.12, track_id=7),
            _car(2, 1.0, 0, yaw=0.12 + math.pi, track_id=7),   # flipped
            _car(3, 1.5, 0, yaw=0.15 + math.pi, track_id=7),   # stays flipped: no new jump
        ]
        issues = check_track_flips(boxes, QCConfig())
        self.assertEqual([(i.frame, i.track_id, i.severity) for i in issues], [(2, 7, "POOR")])

    def test_run_qc_flags_each_box_by_its_worst_issue(self) -> None:
        boxes = [
            _car(0, 0, 0, shape_id=1),
            _car(0, 0.2, 0, shape_id=2),
            _car(0, 20, 0, l=6.4, shape_id=3),
            _car(0, 40, 0, shape_id=4),
        ]
        report = run_qc(boxes).to_dict()
        self.assertEqual(report["box_count"], 4)
        # Box 1 is POOR (duplicate), box 3 REVIEW (size), boxes 2 and 4 have no issue of their own.
        self.assertEqual(report["flags"], {"OK": 2, "REVIEW": 1, "POOR": 1})
        self.assertEqual(report["issues"][0]["severity"], "POOR")
        self.assertFalse(report["ground_checked"])

    def test_boxes_from_cvat_annotations_reads_shapes_and_tracks(self) -> None:
        cuboid = lambda x, yaw=0.0, l=4.5: [x, 0, -0.9, 0, 0, yaw, l, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0]  # noqa: E731
        ann = {
            "shapes": [
                {"id": 11, "frame": 0, "label_id": 1, "type": "cuboid", "points": cuboid(0), "group": 3},
                {"id": 12, "frame": 0, "label_id": 1, "type": "cuboid", "points": cuboid(2, l=0.8), "group": 3},
                {"id": 13, "frame": 0, "label_id": 2, "type": "rectangle", "points": [0, 0, 1, 1]},
            ],
            "tracks": [
                {"id": 21, "label_id": 1, "shapes": [
                    {"frame": 0, "type": "cuboid", "points": cuboid(10), "outside": False},
                    {"frame": 1, "type": "cuboid", "points": cuboid(10), "outside": True},
                ]},
            ],
        }
        boxes = boxes_from_cvat_annotations(ann, {1: "car", 2: "sign"})
        # The heading pointer (id 12) and the rectangle are dropped; the outside keyframe too.
        self.assertEqual([(b.shape_id, b.track_id, b.frame) for b in boxes], [(11, None, 0), (21, 21, 0)])
        self.assertEqual(boxes[0].label, "car")


if __name__ == "__main__":
    unittest.main()


class QCApiTests(unittest.TestCase):
    def test_qc_endpoint_reads_job_annotations_and_checks_ground(self) -> None:
        import tempfile
        from pathlib import Path

        from fastapi.testclient import TestClient

        from app.config.settings import load_settings
        from app.server import PlatformContainer, create_app
        from tests.mock_cvat_server import MockCVATServer, MockCVATState

        project_root = Path(__file__).resolve().parents[1]
        cuboid = lambda x, z, yaw=0.0, l=4.5: [x, 0.0, z, 0, 0, yaw, l, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0]  # noqa: E731
        ground = _flat_ground(-1.7, half=12.0, step=0.5)
        pcd = (
            "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(ground)}\nHEIGHT 1\nPOINTS {len(ground)}\nDATA ascii\n"
            + "\n".join(f"{x:.2f} {y:.2f} {z:.2f}" for x, y, z in ground) + "\n"
        ).encode()

        state = MockCVATState()
        state.add_task(
            task_id=77, job_id=770, name="QC seq", dimension="3d", num_frames=2,
            labels=[{"id": 1, "name": "Car", "type": "cuboid", "attributes": []}],
            existing_annotations={
                "shapes": [
                    {"id": 1, "label_id": 1, "frame": 0, "type": "cuboid", "points": cuboid(0.0, -0.9)},
                    {"id": 2, "label_id": 1, "frame": 0, "type": "cuboid", "points": cuboid(0.2, -0.9)},
                    {"id": 3, "label_id": 1, "frame": 0, "type": "cuboid", "points": cuboid(8.0, 0.0)},
                ],
                "tracks": [],
                "tags": [],
            },
        )
        state.frames[(77, 0)] = pcd

        with tempfile.TemporaryDirectory() as tmp, MockCVATServer(state) as srv:
            settings = load_settings(root_dir=project_root)
            settings.workspaces_dir = Path(tmp) / "ws"
            settings.cvat_host = srv.base_url
            settings.cvat_token = "test-tok"
            tc = TestClient(create_app(PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter)))
            res = tc.post("/api/qc/run", json={"job_id": 770})
            self.assertEqual(res.status_code, 200, res.text)
            body = res.json()
            self.assertEqual(body["box_count"], 3)
            self.assertTrue(body["ground_checked"])
            self.assertEqual(body["ground_frames_checked"], 1)
            self.assertEqual(body["by_rule"], {"duplicate": 1, "floating_or_sunk": 1})
            floating = next(i for i in body["issues"] if i["rule"] == "floating_or_sunk")
            self.assertEqual((floating["shape_id"], floating["severity"]), (3, "POOR"))
            # Read-only: the job's annotations are untouched.
            self.assertEqual(len(state.annotations[77]["shapes"]), 3)


class ReviewLogTests(unittest.TestCase):
    def test_summary_merges_visits_and_reports_seconds_and_acceptance(self) -> None:
        from app.pipeline.review_log import summarize

        rows = [
            # Box 1 (auto) visited twice, never edited: 2 s + 1 s = 3 s.
            {"frame": 0, "server_id": 1, "source": "auto", "label": "car", "user": "a", "duration_ms": 2000, "edits": 0},
            {"frame": 0, "server_id": 1, "source": "auto", "label": "car", "user": "a", "duration_ms": 1000, "edits": 0},
            # Box 2 (auto) edited twice: 9 s.
            {"frame": 0, "server_id": 2, "source": "auto", "label": "car", "user": "a", "duration_ms": 9000, "edits": 2},
            # Box 3 drawn by hand, not saved yet (no server id): 20 s.
            {"frame": 1, "server_id": None, "client_id": 7, "source": "manual", "label": "pedestrian", "user": "b",
             "duration_ms": 20000, "edits": 3},
        ]
        s = summarize(rows)
        self.assertEqual((s["visits"], s["boxes"]), (4, 3))
        self.assertEqual(s["median_s"], 9.0)
        self.assertAlmostEqual(s["accepted_without_edit"], 1 / 3, places=3)
        self.assertEqual(s["by_source"]["auto"]["boxes"], 2)
        self.assertEqual(s["by_source"]["auto"]["accepted_without_edit"], 0.5)
        self.assertEqual(s["by_source"]["manual"]["median_s"], 20.0)
        self.assertEqual(set(s["by_user"]), {"a", "b"})

    def test_summary_leaves_out_glanced_boxes(self) -> None:
        from app.pipeline.review_log import summarize

        rows = [
            {"frame": 0, "server_id": 1, "source": "auto", "duration_ms": 1200, "edits": 0},  # hover pass
            {"frame": 0, "server_id": 2, "source": "auto", "duration_ms": 1100, "edits": 1},  # quick fix: kept
            {"frame": 0, "server_id": 3, "source": "auto", "duration_ms": 6000, "edits": 0},
        ]
        s = summarize(rows)
        self.assertEqual((s["boxes"], s["glanced_boxes"]), (2, 1))
        self.assertEqual(s["accepted_without_edit"], 0.5)

    def test_api_stores_entries_and_exports_csv(self) -> None:
        import tempfile
        from pathlib import Path

        from fastapi.testclient import TestClient

        from app.config.settings import load_settings
        from app.server import PlatformContainer, create_app

        with tempfile.TemporaryDirectory() as tmp:
            settings = load_settings(root_dir=Path(__file__).resolve().parents[1])
            settings.workspaces_dir = Path(tmp) / "ws"
            tc = TestClient(create_app(PlatformContainer(settings=settings)))
            entries = [
                {"job_id": 55, "frame": 3, "client_id": 1, "server_id": 10, "label": "car", "source": "auto",
                 "duration_ms": 4200, "edits": 1},
                {"job_id": 55, "frame": 3, "client_id": 2, "server_id": 11, "label": "car", "source": "auto",
                 "duration_ms": 2500, "edits": 0},
                {"job_id": "bad"},  # dropped
            ]
            self.assertEqual(tc.post("/api/review-log", json={"entries": entries}).json(), {"stored": 2})
            summary = tc.get("/api/review-log/55/summary").json()
            self.assertEqual(summary["boxes"], 2)
            self.assertEqual(summary["accepted_without_edit"], 0.5)
            csv_text = tc.get("/api/review-log/55.csv").text
            self.assertEqual(len(csv_text.strip().splitlines()), 3)
            self.assertEqual(tc.get("/api/review-log/999/summary").json()["boxes"], 0)


class QCTuningTests(unittest.TestCase):
    def test_injected_errors_are_caught_without_new_false_alarms(self) -> None:
        from app.modules.lidar_3d.qc_tuning import evaluate_config, inject_errors

        ground = _flat_ground(-1.7, half=40.0, step=0.5)
        clean = []
        for track in range(6):
            for frame in range(4):
                clean.append(_car(frame, -30.0 + 11.0 * track, 4.0 * (track % 2) - 2.0 + 0.3 * frame,
                                  yaw=0.05 * track, z=-0.9, shape_id=100 + track, track_id=100 + track))
        boxes, errors = inject_errors(clean, rate=0.1, seed=3)
        self.assertEqual({e.kind for e in errors}, {"size", "ground", "duplicate", "flip"})
        res = evaluate_config(clean, boxes, errors, QCConfig(), lambda _f: ground)
        self.assertEqual(res.recall, {"size": 1.0, "ground": 1.0, "duplicate": 1.0, "flip": 1.0})
        self.assertEqual(res.new_false_alarms, 0)


class TrackSizeRuleTests(unittest.TestCase):
    def test_track_size_rule_flags_the_odd_frame(self) -> None:
        from app.modules.lidar_3d.qc_rules import check_track_sizes

        boxes = [_car(f, 2.0 * f, 0, l=4.0, track_id=5, shape_id=5) for f in range(5)]
        boxes[2] = _car(2, 4.0, 0, l=5.8, track_id=5, shape_id=5)   # 45% longer: still a plausible car
        self.assertEqual(check_size(boxes), [])
        issues = check_track_sizes(boxes, QCConfig())
        self.assertEqual([(i.frame, i.severity) for i in issues], [(2, "POOR")])

    def test_points_parser_reads_long_headers(self) -> None:
        from app.pipeline.qc_service import _points_from_frame_bytes

        header = "".join(f"# NUSCENES_K_CAM_{i}: " + "1.0 " * 300 + "\n" for i in range(6))
        raw = (
            "# .PCD v0.7\n" + header + "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n1 2 3\n4 5 6\n"
        ).encode()
        self.assertGreater(len(header), 2048)
        pts = _points_from_frame_bytes(raw)
        self.assertEqual(pts.shape, (2, 3))


class PrelabelHintTests(unittest.TestCase):
    def test_hints_only_for_untouched_unsure_prelabels(self) -> None:
        from app.modules.lidar_3d.qc_rules import check_prelabel_hints

        def box(sid, source, **attrs):
            return QCCuboid(frame=0, label="car", box=(sid * 10.0, 0, -0.9, 4.5, 1.9, 1.6, 0),
                            shape_id=sid, source=source, attributes=attrs)

        boxes = [
            box(1, "auto", lqs_score="0.31"),                    # low confidence
            box(2, "auto", lqs_flag="POOR", lqs_score="0.80"),   # pipeline flag
            box(3, "auto", size_clamped="max"),                  # size from the prior
            box(4, "semi-auto", lqs_score="0.10"),               # already edited by a person
            box(5, "auto", lqs_score="0.90", lqs_flag="GREEN"),  # confident
            box(6, "manual"),
        ]
        issues = check_prelabel_hints(boxes, QCConfig())
        self.assertEqual([i.shape_id for i in issues], [1, 2, 3])
        self.assertTrue(all(i.severity == "REVIEW" for i in issues))

    def test_track_attributes_are_read_from_keyframes(self) -> None:
        cuboid = [0, 0, -0.9, 0, 0, 0, 4.5, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0]
        ann = {"shapes": [], "tracks": [{
            "id": 9, "label_id": 1, "source": "auto",
            "attributes": [{"spec_id": 101, "value": "B_pose_guided"}],
            "shapes": [
                {"frame": 0, "type": "cuboid", "points": cuboid, "outside": False,
                 "attributes": [{"spec_id": 100, "value": "0.25"}]},
                {"frame": 1, "type": "cuboid", "points": cuboid, "outside": False, "attributes": []},
            ],
        }]}
        boxes = boxes_from_cvat_annotations(ann, {1: "car"}, {100: "lqs_score", 101: "branch"})
        self.assertEqual(boxes[1].attributes, {"branch": "B_pose_guided", "lqs_score": "0.25"})
        self.assertEqual(boxes[1].source, "auto")


def _cuboid16(x: float, yaw: float = 0.0, l: float = 4.5) -> list:
    return [x, 0.0, -0.9, 0, 0, yaw, l, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0]


def _cvat_track(tid: int, keyframes) -> dict:
    return {"id": tid, "label_id": 1, "source": "auto", "attributes": [], "shapes": [
        {"frame": f, "type": "cuboid", "points": p, "outside": o, "attributes": []} for f, p, o in keyframes
    ]}


class InterpolatedTrackTests(unittest.TestCase):
    """Sparse keyframes: QC also sees the boxes CVAT shows between keyframes."""

    def test_frames_between_keyframes_are_read_too(self) -> None:
        track = _cvat_track(5, [(0, _cuboid16(0.0), False), (4, _cuboid16(8.0), False), (5, _cuboid16(8.0), True)])
        boxes = boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"})
        self.assertEqual([(b.frame, b.keyframe) for b in boxes],
                         [(0, True), (1, False), (2, False), (3, False), (4, True)])
        self.assertAlmostEqual(boxes[2].box[0], 4.0)
        self.assertEqual((boxes[2].track_id, boxes[2].source), (5, "auto"))

    def test_duplicate_between_keyframes_is_found(self) -> None:
        # Track 1 has keyframes only at frames 0 and 10; track 2 sits on it at frames 4..6.
        t1 = _cvat_track(1, [(0, _cuboid16(0.0), False), (10, _cuboid16(20.0), False)])
        t2 = _cvat_track(2, [(4, _cuboid16(8.0), False), (6, _cuboid16(12.0), False), (7, _cuboid16(12.0), True)])
        report = run_qc(boxes_from_cvat_annotations({"shapes": [], "tracks": [t1, t2]}, {1: "car"})).to_dict()
        self.assertEqual(sorted({i["frame"] for i in report["issues"] if i["rule"] == "duplicate"}), [4, 5, 6])

    def test_size_problems_are_reported_on_keyframes_only(self) -> None:
        track = _cvat_track(3, [(0, _cuboid16(0.0, l=9.5), False), (10, _cuboid16(20.0, l=9.5), False)])
        report = run_qc(boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"})).to_dict()
        self.assertEqual([i["frame"] for i in report["issues"] if i["rule"] == "size_abnormal"], [0, 10])
        self.assertEqual((report["box_count"], report["interpolated_count"]), (11, 9))

    def test_heading_flip_between_two_keyframes_is_still_reported(self) -> None:
        track = _cvat_track(4, [(0, _cuboid16(0.0), False), (10, _cuboid16(20.0, yaw=math.pi), False)])
        report = run_qc(boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"})).to_dict()
        self.assertEqual([i["frame"] for i in report["issues"] if i["rule"] == "track_flip"], [10])

    def test_interpolated_boxes_show_the_attributes_of_the_keyframe_before_them(self) -> None:
        flag = lambda value: [{"spec_id": 100, "value": value}]  # noqa: E731
        track = {"id": 6, "label_id": 1, "source": "auto", "attributes": [], "shapes": [
            {"frame": 0, "type": "cuboid", "points": _cuboid16(0.0), "outside": False, "attributes": flag("OK")},
            {"frame": 3, "type": "cuboid", "points": _cuboid16(6.0), "outside": False, "attributes": flag("POOR")},
            {"frame": 5, "type": "cuboid", "points": _cuboid16(6.0), "outside": True, "attributes": []},
        ]}
        boxes = boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"}, {100: "lqs_flag"})
        self.assertEqual([(b.frame, b.attributes["lqs_flag"]) for b in boxes],
                         [(0, "OK"), (1, "OK"), (2, "OK"), (3, "POOR"), (4, "POOR")])

    def test_an_open_track_is_read_up_to_the_jobs_last_frame(self) -> None:
        ann = {"shapes": [], "tracks": [_cvat_track(7, [(2, _cuboid16(4.0), False)])]}
        self.assertEqual([b.frame for b in boxes_from_cvat_annotations(ann, {1: "car"})], [2])
        boxes = boxes_from_cvat_annotations(ann, {1: "car"}, last_frame=5)
        self.assertEqual([(b.frame, b.keyframe) for b in boxes], [(2, True), (3, False), (4, False), (5, False)])

    def test_a_broken_keyframe_only_stops_the_boxes_next_to_it(self) -> None:
        track = _cvat_track(8, [(0, _cuboid16(0.0), False), (4, _cuboid16(8.0), False),
                                (6, [], False), (8, _cuboid16(16.0), False)])
        boxes = boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"})
        self.assertEqual([b.frame for b in boxes], [0, 1, 2, 3, 4, 8])

    def test_track_size_counts_the_frames_a_track_shows(self) -> None:
        # Two keyframes, but CVAT shows the track on 30 frames, so its odd first box is checked.
        track = _cvat_track(9, [(0, _cuboid16(0.0, l=3.4), False), (1, _cuboid16(1.5), False),
                                (30, _cuboid16(45.0), True)])
        report = run_qc(boxes_from_cvat_annotations({"shapes": [], "tracks": [track]}, {1: "car"}))
        self.assertEqual([(i.frame, i.severity) for i in report.issues if i.rule == "track_size"], [(0, "REVIEW")])

    def test_scores_that_are_not_numbers_are_ignored(self) -> None:
        self.assertEqual(parse_lqs_score("0.25"), 0.25)
        for raw in (None, "", "abc", "nan", "inf"):
            self.assertIsNone(parse_lqs_score(raw))


class JobLastFrameTests(unittest.TestCase):
    class _Client:
        def __init__(self, job) -> None:
            self.job = job

        def get_job(self, job_id: int) -> dict:
            if isinstance(self.job, Exception):
                raise self.job
            return self.job

    def test_reads_the_stop_frame_and_keeps_going_without_it(self) -> None:
        from app.pipeline.qc_service import _job_last_frame

        self.assertEqual(_job_last_frame(self._Client({"stop_frame": 39}), 1), 39)
        self.assertIsNone(_job_last_frame(self._Client({}), 1))
        with self.assertLogs("app.pipeline.qc_service", level="WARNING"):
            self.assertIsNone(_job_last_frame(self._Client(RuntimeError("no access")), 1))
