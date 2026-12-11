"""QC dashboard of a job (phase 8): per-frame track boxes, object sources, and the /api/qc/dashboard route."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

import numpy as np
from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.modules.lidar_3d.nuscenes_profile import NuScenesFrameCalib, build_nuscenes_pcd_bytes
from app.pipeline.qc_dashboard import object_sources, track_boxes
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DT = 0.5


def _cuboid(x: float, y: float, yaw: float = 0.0, lwh=(4.5, 1.9, 1.6)) -> List[float]:
    return [x, y, -1.0, 0.0, 0.0, yaw, *lwh] + [0.0] * 7


def _shape(frame: int, x: float, y: float, outside: bool = False, **kw) -> Dict:
    return {"type": "cuboid", "frame": frame, "points": _cuboid(x, y, **kw), "outside": outside, "attributes": []}


class TrackBoxesTests(unittest.TestCase):
    def test_interpolates_between_keyframes_and_stops_at_outside(self) -> None:
        ann = {"tracks": [{
            "id": 7, "label_id": 1, "source": "auto",
            "shapes": [
                _shape(0, 0.0, 0.0, yaw=math.radians(170)),
                _shape(4, 4.0, 0.0, yaw=math.radians(-170)),   # turns 20 deg through 180, not 340 back
                _shape(6, 0.0, 0.0, outside=True),
            ],
        }]}
        boxes = {b.frame: b for b in track_boxes(ann, {1: "car"}, stop_frame=9)}
        self.assertEqual(sorted(boxes), [0, 1, 2, 3, 4, 5])
        self.assertAlmostEqual(boxes[2].points[0], 2.0)
        self.assertAlmostEqual(abs(boxes[2].points[5]), math.pi, places=6)
        # Moves towards the outside keyframe (x 0.0 at frame 6), as cvat-core's CuboidTrack.interpolatePosition and
        # the server's simple_3d_interpolation do: the box is not held at frame 4's place.
        self.assertAlmostEqual(boxes[5].points[0], 2.0)
        self.assertEqual((boxes[3].client_id, boxes[3].server_id, boxes[3].label), (7, 7, "car"))

    def test_a_track_without_outside_lasts_to_the_end_of_the_job(self) -> None:
        ann = {"tracks": [{"id": 1, "label_id": 1, "shapes": [_shape(3, 1.0, 1.0)]}]}
        self.assertEqual([b.frame for b in track_boxes(ann, {1: "car"}, stop_frame=6)], [3, 4, 5, 6])

    def test_sources_count_objects_once(self) -> None:
        ann = {
            "shapes": [
                {"frame": 0, "group": 3, "source": "auto"}, {"frame": 0, "group": 3, "source": "auto"},  # box + pointer
                {"frame": 1, "group": 0, "source": "manual"},
            ],
            "tracks": [{"source": "auto"}, {"source": "semi-auto"}, {"source": "semi-auto"}],
        }
        self.assertEqual(object_sources(ann), {"auto": 2, "manual": 1, "semi-auto": 2})


class DashboardRouteTests(unittest.TestCase):
    JOB = 8801

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        frames = 20
        state = MockCVATState()
        # A car drives along +x at 8 m/s; tracks 1 (frames 0-7) and 2 (frames 11-19) are the same car under two
        # IDs. Track 3 is a car parked 12 m long (a size error) that someone already edited.
        tracks = [
            {"id": 1, "label_id": 1, "source": "auto", "frame": 0, "attributes": [], "group": 0,
             "shapes": [_shape(f, 10.0 + 8.0 * DT * f, 4.0) for f in range(8)] + [_shape(8, 0, 0, outside=True)]},
            {"id": 2, "label_id": 1, "source": "auto", "frame": 11, "attributes": [], "group": 0,
             "shapes": [_shape(f, 10.0 + 8.0 * DT * f, 4.0) for f in range(11, 20)]},
            {"id": 3, "label_id": 1, "source": "semi-auto", "frame": 0, "attributes": [], "group": 0,
             "shapes": [_shape(0, 30.0, -6.0, lwh=(12.0, 1.9, 1.6))]},
        ]
        state.add_task(
            task_id=880, name="qc", labels=[{"id": 1, "name": "car", "type": "cuboid", "attributes": []}],
            num_frames=frames, dimension="3d", job_id=self.JOB,
            existing_annotations={"version": 0, "tags": [], "shapes": [], "tracks": tracks},
        )
        ground = np.array([[x, y, -1.8, 1.0] for x in np.arange(-20, 80, 1.0) for y in np.arange(-15, 15, 1.0)])
        for f in range(frames):
            calib = NuScenesFrameCalib(lidar_height=1.84, cameras={}, sample_token="t", T_lidar_to_global=np.eye(4))
            state.frames[(880, f)] = build_nuscenes_pcd_bytes(ground.astype(np.float32), calib)
        settings = load_settings(root_dir=PROJECT_ROOT)
        settings.workspaces_dir = Path(self._tmp.name) / "ws"
        settings.cvat_host = "http://cvat.mock.local"
        settings.cvat_token = "tok"
        self._server = MockCVATServer(state).__enter__()
        self.container = PlatformContainer(settings=settings, cvat_transport_adapter=self._server.transport_adapter)
        self.tc = TestClient(create_app(self.container))

    def tearDown(self) -> None:
        self._server.__exit__(None, None, None)
        self._tmp.cleanup()

    def test_dashboard_counts_errors_fixes_and_review_time(self) -> None:
        self.tc.post("/api/review-log", json={"entries": [
            {"job_id": self.JOB, "task_id": 880, "frame": 0, "client_id": 3, "server_id": 3, "label": "car",
             "source": "semi-auto", "duration_ms": 12000, "edits": 2},
        ]})
        res = self.tc.post("/api/qc/dashboard", json={"job_id": self.JOB})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        issues = {row["key"]: row for row in body["issues"]}
        self.assertEqual([r["key"] for r in body["issues"]],
                         ["taxonomy", "cuboid", "heading", "size", "track", "id_switch"])
        self.assertEqual(body["qc"]["by_issue_type"]["UNCERTAIN_TRACK"], 1)  # the CheckID pair
        self.assertGreaterEqual(issues["size"]["count"], 1)
        self.assertIn(0, issues["size"]["frames"])
        # Rows and the total count objects, each once, not issues: the 12 m car is one object to check.
        self.assertLessEqual(issues["size"]["count"], issues["size"]["issue_count"])
        self.assertEqual(body["to_check"], body["qc"]["object_count"] + issues["id_switch"]["count"])
        self.assertLess(body["qc"]["object_count"], body["qc"]["issue_count"])   # some object has several issues
        self.assertEqual(issues["id_switch"]["count"], 1)
        self.assertEqual(issues["id_switch"]["frames"], [11])
        self.assertEqual(body["check_id"]["top"][0]["id"], "1->2")
        self.assertEqual(body["objects"]["from_auto_label"], 3)
        self.assertEqual(body["objects"]["edited_after_auto_label"], 1)
        self.assertAlmostEqual(body["objects"]["edited_share"], 1 / 3, places=3)
        self.assertEqual(body["review"]["boxes"], 1)
        self.assertEqual(body["review"]["median_s"], 12.0)
        self.assertTrue(body["qc"]["ground_checked"])

        qc = self.tc.post("/api/qc/run", json={"job_id": self.JOB}).json()
        self.assertEqual(qc["by_rule"], body["qc"]["by_rule"])   # same counts as Auto QC


if __name__ == "__main__":
    unittest.main()
