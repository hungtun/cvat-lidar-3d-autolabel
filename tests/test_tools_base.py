"""Tests for the shared base of the annotation tools: boxes, point cloud cache, size limits, /api/tools."""

from __future__ import annotations

import io
import json
import math
import os
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from app.config.settings import load_settings
from app.modules.lidar_3d import qc_rules
from app.modules.lidar_3d.nuscenes_profile import NuScenesFrameCalib, build_nuscenes_pcd_bytes
from app.modules.lidar_3d.tools import limits
from app.modules.lidar_3d.tools.boxes import (
    bottom_centre,
    box9_to_points,
    points_in_box,
    points_to_box9,
    rotation_matrix,
    to_box_frame,
)
from app.modules.lidar_3d.tools.pointcloud_cache import FrameDataError, PointCloudCache, parse_frame
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _pose(tx: float = 0.0, ty: float = 0.0, yaw: float = 0.0) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, :3] = rotation_matrix(yaw)
    pose[:3, 3] = [tx, ty, 0.0]
    return pose


def _pcd(points: np.ndarray, pose: np.ndarray | None) -> bytes:
    calib = NuScenesFrameCalib(lidar_height=1.84, cameras={}, sample_token="tok", T_lidar_to_global=pose)
    return build_nuscenes_pcd_bytes(np.asarray(points, dtype=np.float32), calib)


def _block(cx: float, cy: float, cz: float, l: float, w: float, h: float, step: float = 0.1) -> np.ndarray:
    """Points filling an axis-aligned block (centres of a regular grid, never on a face)."""
    xs = np.arange(-l / 2 + step / 2, l / 2, step)
    ys = np.arange(-w / 2 + step / 2, w / 2, step)
    zs = np.arange(-h / 2 + step / 2, h / 2, step)
    g = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    return g + [cx, cy, cz]


class BoxesTests(unittest.TestCase):
    def test_points_box9_round_trip_keeps_the_tail(self) -> None:
        points = [1.0, 2.0, -0.5, 0.01, -0.02, 1.2, 4.5, -1.9, 1.6] + [0.0] * 7
        box = points_to_box9(points)
        np.testing.assert_allclose(box, [1.0, 2.0, -0.5, 4.5, 1.9, 1.6, 1.2, -0.02, 0.01])
        self.assertEqual(box9_to_points(box, points), [1.0, 2.0, -0.5, 0.01, -0.02, 1.2, 4.5, 1.9, 1.6] + [0.0] * 7)
        self.assertEqual(len(box9_to_points(box)), 16)

    def test_points_must_be_complete_and_finite(self) -> None:
        with self.assertRaises(ValueError):
            points_to_box9([0.0] * 8)
        with self.assertRaises(ValueError):
            points_to_box9([0.0, math.nan] + [1.0] * 7)

    def test_rotation_follows_threejs_xyz_order(self) -> None:
        yaw, pitch, roll = 0.7, 0.2, -0.1
        rx = rotation_matrix(0.0, 0.0, roll)
        ry = rotation_matrix(0.0, pitch, 0.0)
        rz = rotation_matrix(yaw, 0.0, 0.0)
        np.testing.assert_allclose(rotation_matrix(yaw, pitch, roll), rx @ ry @ rz, atol=1e-12)
        # Pure yaw turns the box's length axis towards +y.
        np.testing.assert_allclose(rotation_matrix(math.pi / 2) @ [1, 0, 0], [0, 1, 0], atol=1e-12)

    def test_points_in_box_follow_the_heading(self) -> None:
        box = np.array([10.0, 5.0, 0.0, 4.0, 2.0, 1.5, math.pi / 2, 0.0, 0.0])
        inside_along_length = [[10.0, 6.9, 0.0]]   # 1.9 m along +y = along the length after 90 deg
        outside_across = [[11.5, 5.0, 0.0]]        # 1.5 m along +x = across a 2 m wide box
        self.assertTrue(points_in_box(np.array(inside_along_length), box)[0])
        self.assertFalse(points_in_box(np.array(outside_across), box)[0])
        self.assertTrue(points_in_box(np.array(outside_across), box, margin=0.6)[0])
        np.testing.assert_allclose(to_box_frame(np.array([[10.0, 7.0, 0.0]]), box), [[2.0, 0.0, 0.0]], atol=1e-9)

    def test_bottom_centre_follows_pitch(self) -> None:
        level = np.array([0.0, 0.0, 1.0, 4.0, 2.0, 2.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(bottom_centre(level), [0.0, 0.0, 0.0], atol=1e-12)
        tilted = level.copy()
        tilted[7] = 0.1
        b = bottom_centre(tilted)
        self.assertAlmostEqual(b[0], -math.sin(0.1), places=9)
        self.assertAlmostEqual(b[2], 1.0 - math.cos(0.1), places=9)


class _FakeClient:
    def __init__(self, frames: Dict[int, bytes], calls: List[int]) -> None:
        self._frames = frames
        self._calls = calls
        self.closed = False

    def download_job_frame(self, job_id: int, frame: int) -> bytes:
        self._calls.append(frame)
        return self._frames[frame]

    def close(self) -> None:
        self.closed = True


class _ChunkClient(_FakeClient):
    """A CVAT client that also serves data chunks, laid out like CVAT: frame i of the job is member
    ``i % size`` of chunk ``i // size``, named by its place in the chunk."""

    def __init__(self, frames: Dict[int, bytes], calls: List[int], meta: Dict, chunk_calls: List[int],
                 shift: int = 0) -> None:
        super().__init__(frames, calls)
        self._meta = meta
        self._chunk_calls = chunk_calls
        self._shift = shift  # a wrongly laid out server: chunks start this many frames late

    def get_job_data_meta(self, job_id: int) -> Dict:
        return self._meta

    def download_job_chunk(self, job_id: int, index: int) -> bytes:
        self._chunk_calls.append(index)
        step = int(str(self._meta.get("frame_filter") or "step=1").split("=")[1])
        job = list(range(self._meta["start_frame"], self._meta["stop_frame"] + 1, step))
        size = self._meta["chunk_size"]
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for i, f in enumerate(job[index * size:(index + 1) * size]):
                zf.writestr(f"{i:06d}.pcd", self._frames.get(f + self._shift, self._frames[f]))
        return buf.getvalue()


class PointCloudCacheTests(unittest.TestCase):
    def _chunk_cache(self, start: int, stop: int, size: int, shift: int = 0, step: int = 1):
        frames = {f: _pcd(np.full((2, 4), f, dtype=np.float32), _pose(float(f))) for f in range(start, stop + 2)}
        meta = {"start_frame": start, "stop_frame": stop, "chunk_size": size,
                "frame_filter": f"step={step}" if step > 1 else "", "included_frames": None}
        calls: List[int] = []
        chunk_calls: List[int] = []
        cache = PointCloudCache(lambda: _ChunkClient(frames, calls, meta, chunk_calls, shift), workers=2)
        return cache, calls, chunk_calls

    def test_many_missing_frames_come_from_chunks(self) -> None:
        cache, calls, chunk_calls = self._chunk_cache(start=10, stop=29, size=8)
        got = cache.get_many(4, [12, 13, 20, 27])
        self.assertEqual(sorted(chunk_calls), [0, 1, 2])  # frames 10-17, 18-25, 26-29
        self.assertEqual(len(calls), 1)                  # one frame downloaded once to check the layout
        for f, cloud in got.items():
            np.testing.assert_allclose(cloud.pose[0, 3], float(f))
            self.assertEqual(cloud.frame, f)
        cache.get_many(4, [14, 15, 16])
        self.assertEqual(len(calls), 1)                  # the layout is checked once per job
        self.assertEqual(sorted(chunk_calls), [0, 0, 1, 2])

    def test_a_stepped_job_maps_frames_to_chunk_places(self) -> None:
        cache, _calls, chunk_calls = self._chunk_cache(start=0, stop=20, size=4, step=2)
        got = cache.get_many(4, [8, 10, 12])            # job places 4, 5, 6: chunk 1
        self.assertEqual(chunk_calls, [1])
        self.assertEqual(sorted(got), [8, 10, 12])
        np.testing.assert_allclose([got[f].pose[0, 3] for f in (8, 10, 12)], [8.0, 10.0, 12.0])

    def test_a_wrong_chunk_layout_falls_back_to_frames(self) -> None:
        cache, calls, chunk_calls = self._chunk_cache(start=0, stop=15, size=8, shift=1)
        got = cache.get_many(4, [2, 3, 4])
        np.testing.assert_allclose([got[f].pose[0, 3] for f in (2, 3, 4)], [2.0, 3.0, 4.0])
        self.assertEqual(chunk_calls, [0])
        cache.get_many(4, [9, 10, 11])                  # chunks are not tried again for this job
        self.assertEqual(chunk_calls, [0])
        self.assertIn(9, calls)

    def test_few_missing_frames_are_downloaded_one_by_one(self) -> None:
        cache, calls, chunk_calls = self._chunk_cache(start=0, stop=15, size=8)
        cache.get_many(4, [3, 4])
        self.assertEqual((sorted(calls), chunk_calls), ([3, 4], []))

    def test_parse_frame_reads_points_and_pose(self) -> None:
        pose = _pose(100.0, 50.0, 0.3)
        cloud = parse_frame(7, 3, _pcd(np.array([[1.0, 2.0, 3.0, 0.5], [np.nan, 0, 0, 0]]), pose))
        self.assertEqual(cloud.points.shape, (1, 3))
        np.testing.assert_allclose(cloud.pose, pose)
        world = cloud.to_global(cloud.points)
        np.testing.assert_allclose(cloud.to_lidar(world), cloud.points, atol=1e-5)

    def test_parse_frame_accepts_a_zip_payload(self) -> None:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("pointcloud/f.pcd", _pcd(np.zeros((2, 4)), _pose()))
        self.assertEqual(parse_frame(1, 0, buf.getvalue()).points.shape, (2, 3))

    def test_a_frame_without_pose_falls_back_cleanly_and_invalid_pcd_errors(self) -> None:
        cloud = parse_frame(1, 4, _pcd(np.zeros((2, 4)), None))
        self.assertEqual(cloud.pose_source, "missing")
        np.testing.assert_allclose(cloud.pose, np.eye(4))
        with self.assertRaisesRegex(FrameDataError, "NUSCENES_POSE"):
            parse_frame(1, 4, _pcd(np.zeros((2, 4)), None), require_pose=True)
        with self.assertRaisesRegex(FrameDataError, "not a PCD"):
            parse_frame(1, 4, b"\xff\xd8 not a point cloud")

    def test_cache_downloads_each_frame_once_and_evicts_oldest(self) -> None:
        frames = {f: _pcd(np.full((3, 4), f, dtype=np.float32), _pose(f)) for f in range(5)}
        calls: List[int] = []
        clients: List[_FakeClient] = []

        def factory() -> _FakeClient:
            client = _FakeClient(frames, calls)
            clients.append(client)
            return client

        cache = PointCloudCache(factory, max_frames=3, workers=2)
        got = cache.get_many(9, [0, 1, 2, 1])
        self.assertEqual(sorted(got), [0, 1, 2])
        self.assertEqual(sorted(calls), [0, 1, 2])
        self.assertTrue(all(c.closed for c in clients))
        self.assertEqual(cache.get(9, 2).frame, 2)
        self.assertEqual(sorted(calls), [0, 1, 2])
        cache.get(9, 3)                        # evicts frame 0, the least recently used
        cache.get(9, 0)
        self.assertEqual(sorted(calls), [0, 0, 1, 2, 3])
        stats = cache.stats()
        self.assertEqual((stats["frames"], stats["hits"]), (3, 1))

    def test_one_bad_frame_fails_the_call(self) -> None:
        frames = {0: _pcd(np.zeros((1, 4)), _pose()), 1: b"\xff\xd8 corrupt payload"}
        cache = PointCloudCache(lambda: _FakeClient(frames, []), workers=2)
        with self.assertRaisesRegex(FrameDataError, "frame 1"):
            cache.get_many(2, [0, 1])

    def test_plain_pcd_uses_identity_for_single_frame_and_icp_for_multi_frame(self) -> None:
        rng = np.random.default_rng(7)
        pts0 = np.column_stack([rng.uniform(4.0, 20.0, 120), rng.uniform(-10.0, 10.0, 120), rng.uniform(0.5, 2.0, 120), np.ones(120)])
        pts1 = pts0.copy()
        pts1[:, 0] -= 1.0  # ego moved +1m along +x
        frames = {0: _pcd(pts0, None), 1: _pcd(pts1, None)}
        cache = PointCloudCache(lambda: _FakeClient(frames, []), workers=2)
        single = cache.get(5, 0)
        self.assertEqual(single.pose_source, "identity")
        np.testing.assert_allclose(single.pose, np.eye(4))
        both = cache.get_many(5, [0, 1])
        self.assertEqual(both[0].pose_source, "ego_motion_icp")
        self.assertEqual(both[1].pose_source, "ego_motion_icp")
        self.assertEqual(cache.job_pose_source(5), "ego_motion_icp")


class SizeLimitsTests(unittest.TestCase):
    def test_builtin_table_keeps_the_qc_ranges(self) -> None:
        for cls in qc_rules._PRIORS:
            bounds = qc_rules._bound_values(cls)
            expected = tuple(
                (min(b[d] for b in bounds) * (1 - qc_rules.SIZE_SLACK), max(b[d] for b in bounds) * (1 + qc_rules.SIZE_SLACK))
                for d in range(3)
            )
            np.testing.assert_allclose(qc_rules.size_range(cls), expected)
        table = limits.size_limits(["vehicle.car", "tree"])
        self.assertEqual(table["source"], "builtin")
        self.assertEqual(table["labels"], {"vehicle.car": "car", "tree": None})
        self.assertEqual(table["classes"]["car"]["l"], [3.6, 5.8])

    def test_guideline_labels_have_limits(self) -> None:
        from app.modules.lidar_3d.guideline import CLASSES
        from app.modules.lidar_3d.tools.snap import family

        for name in CLASSES:
            self.assertIsNotNone(limits.class_limits(limits.class_for_label(name)), name)
        self.assertEqual(family(limits.class_for_label("Two_wheels")), "two_wheeler")
        self.assertEqual(family(limits.class_for_label("Car")), "vehicle")
        two, bike, moto = (limits.class_limits(c) for c in ("two_wheels", "bicycle", "motorcycle"))
        for d in range(3):
            self.assertEqual(two[d], (min(bike[d][0], moto[d][0]), max(bike[d][1], moto[d][1])))

    def test_override_file_changes_qc_and_tools_together(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "size_limits.json"
            path.write_text(json.dumps({
                "slack": 0.05,
                "classes": {
                    "car": {"l": [4.0, 5.0], "w": [1.7, 2.0], "h": [1.4, 1.8]},
                    "golf_cart": {"l": [2.0, 3.0], "w": [1.0, 1.5], "h": [1.5, 2.0]},
                },
            }))
            with mock.patch.dict(os.environ, {"AUTOLABEL_SIZE_LIMITS": str(path)}):
                table = limits.size_limits(["Golf_Cart"])
                self.assertEqual(table["source"], str(path))
                self.assertEqual(table["labels"], {"Golf_Cart": "golf_cart"})
                np.testing.assert_allclose(qc_rules.size_range("car")[0], (3.8, 5.25))
                # A 5.6 m car is fine with the built-in table but too long for this guideline.
                long_car = qc_rules.QCCuboid(frame=0, label="car", box=(0, 0, 0, 5.6, 1.9, 1.6, 0.0))
                self.assertEqual([i.rule for i in qc_rules.check_size([long_car])], ["size_abnormal"])
                cart = qc_rules.QCCuboid(frame=0, label="golf_cart", box=(0, 0, 0, 4.0, 1.2, 1.8, 0.0))
                self.assertEqual(len(qc_rules.check_size([cart])), 1)

                path.write_text('{"classes": {"car": {"l": [5, 4]}}}')
                os.utime(path, ns=(1, 1))
                broken = limits.size_limits()
                self.assertTrue(broken["source"].startswith("builtin (ignored"))
                self.assertEqual(broken["classes"]["car"]["l"], [3.6, 5.8])
        self.assertEqual(limits.size_limits()["source"], "builtin")


class ToolsApiTests(unittest.TestCase):
    JOB = 6201
    CAR = [10.0, 0.0, -1.0, 0.0, 0.0, 0.0, 4.0, 2.0, 1.6] + [0.0] * 7

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        state = MockCVATState()
        state.add_task(
            task_id=620, name="tools", labels=[{"id": 1, "name": "car", "type": "cuboid", "attributes": []}],
            num_frames=3, dimension="3d", job_id=self.JOB,
        )
        # The car's points start 10 cm above the bottom of its box (z -1.7 to -0.3): raising the box by
        # 10 cm keeps them all, raising it by 30 cm loses the lowest 20 cm.
        car_points = _block(10.0, 0.0, -1.0, 4.0, 2.0, 1.4)
        cloud = np.hstack([car_points, np.ones((len(car_points), 1))])
        state.frames[(620, 0)] = _pcd(cloud, _pose(500.0, 200.0, 0.1))
        state.frames[(620, 1)] = _pcd(cloud, _pose(501.0, 200.0, 0.1))
        state.frames[(620, 2)] = _pcd(cloud, None)
        state.frames[(620, 3)] = b"\xff\xd8 not a pcd"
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

    def _boxes(self, frames: List[int]) -> List[dict]:
        return [{"client_id": 5, "label": "car", "frame": f, "points": self.CAR, "server_id": 77} for f in frames]

    def test_tool_list_and_size_limits(self) -> None:
        tools = self.tc.get("/api/tools").json()
        self.assertIn("raise-test", [t["id"] for t in tools["tools"]])
        self.assertIn("point_cloud_cache", tools)
        table = self.tc.get("/api/tools/size-limits", params=[("labels", "car"), ("labels", "lamp")]).json()
        self.assertEqual(table["labels"], {"car": "car", "lamp": None})
        self.assertIn("pedestrian", table["classes"])

    def test_raise_test_proposes_higher_boxes_and_counts_points(self) -> None:
        res = self.tc.post("/api/tools/raise-test", json={"job_id": self.JOB, "boxes": self._boxes([1, 0])})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual([(p["client_id"], p["frame"]) for p in body["proposals"]], [(5, 0), (5, 1)])
        for proposal in body["proposals"]:
            self.assertAlmostEqual(proposal["points"][2], -0.9, places=9)
            self.assertEqual(proposal["points"][:2] + proposal["points"][3:], self.CAR[:2] + self.CAR[3:])
        row = body["report"][0]
        self.assertGreater(row["points_before"], 0)
        self.assertEqual(row["points_after"], row["points_before"])
        self.assertIn("Raised 2 box(es) by 10 cm on 2 frame(s)", body["summary"])

        lower = self.tc.post("/api/tools/raise-test", json={
            "job_id": self.JOB, "boxes": self._boxes([0]), "options": {"dz": 0.3},
        }).json()["report"][0]
        self.assertLess(lower["points_after"], lower["points_before"])
        # Both calls read frame 0 once.
        self.assertEqual(self.container.point_clouds.stats()["misses"], 2)

    def test_errors_are_explicit(self) -> None:
        # Frame 2 has no # NUSCENES_POSE header: single-frame tool still succeeds cleanly using identity pose.
        plain_ok = self.tc.post("/api/tools/raise-test", json={"job_id": self.JOB, "boxes": self._boxes([2])})
        self.assertEqual(plain_ok.status_code, 200, plain_ok.text)
        # Non-PCD payloads still fail explicitly with HTTP 400.
        bad_pcd = self.tc.post("/api/tools/raise-test", json={"job_id": self.JOB, "boxes": self._boxes([3])})
        self.assertEqual(bad_pcd.status_code, 400)
        self.assertIn("not a PCD", bad_pcd.json()["detail"])
        self.assertEqual(self.tc.post("/api/tools/nope", json={"job_id": self.JOB}).status_code, 404)
        bad_points = self._boxes([0])
        bad_points[0]["points"] = [1.0, 2.0]
        self.assertEqual(self.tc.post("/api/tools/raise-test", json={"job_id": self.JOB, "boxes": bad_points}).status_code, 422)
        too_far = self.tc.post("/api/tools/raise-test", json={
            "job_id": self.JOB, "boxes": self._boxes([0]), "options": {"dz": 5},
        })
        self.assertEqual(too_far.status_code, 400)

    def test_job_metadata_endpoint_returns_poses(self) -> None:
        res = self.tc.get(f"/api/tools/job-metadata/{self.JOB}", params={"frames": "0,1"})
        self.assertEqual(res.status_code, 200, res.text)
        body = res.json()
        self.assertEqual(body["job_id"], self.JOB)
        self.assertEqual(body["task_id"], 620)
        self.assertEqual(body["pose_source"], "pcd_header")
        self.assertEqual(sorted(body["poses"].keys()), ["0", "1"])
        self.assertEqual(len(body["poses"]["0"]), 16)

    def test_check_id_and_reviewed_pairs(self) -> None:
        boxes = [
            {"client_id": 5, "label": "car", "frame": 0, "points": self.CAR, "server_id": 77},
            {"client_id": 6, "label": "car", "frame": 1, "points": self.CAR, "server_id": 78},
        ]
        first = self.tc.post("/api/tools/check-id", json={"job_id": self.JOB, "boxes": boxes})
        self.assertEqual(first.status_code, 200, first.text)
        pairs = first.json()["pairs"]
        self.assertEqual([(c["from_id"], c["to_id"], c["from_server_id"], c["to_server_id"]) for c in pairs],
                         [(5, 6, 77, 78)])
        review = {"job_id": self.JOB, "a_server_id": 77, "b_server_id": 78, "decision": "rejected"}
        self.assertEqual(self.tc.post("/api/tools/check-id/review", json=review).status_code, 200)
        again = self.tc.post("/api/tools/check-id", json={"job_id": self.JOB, "boxes": boxes}).json()
        self.assertEqual(again["pairs"], [])
        listed = self.tc.get(f"/api/tools/check-id/{self.JOB}/reviewed").json()["reviewed"]
        self.assertEqual([(r["a"], r["b"], r["decision"]) for r in listed], [(77, 78, "rejected")])
        bad = dict(review, decision="maybe")
        self.assertEqual(self.tc.post("/api/tools/check-id/review", json=bad).status_code, 422)

    def test_settings_change_clears_the_cache(self) -> None:
        self.tc.post("/api/tools/raise-test", json={"job_id": self.JOB, "boxes": self._boxes([0])})
        self.assertEqual(self.container.point_clouds.stats()["frames"], 1)
        self.container.refresh_settings(self.container.settings)
        self.assertEqual(self.container.point_clouds.stats()["frames"], 0)


if __name__ == "__main__":
    unittest.main()
