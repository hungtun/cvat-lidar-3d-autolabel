"""Offline unit and E2E tests for the nuScenes 3D sensor profile."""

from __future__ import annotations

import io
import json
import math
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import BackendType, DataType, ShapeType
from app.core.exceptions import ConfigurationError
from app.core.ir import CanonicalTrack
from app.cvat.client import CVATClient
from app.cvat.media_downloader import MediaDownloader
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.lidar_3d.adapter import Lidar3DDetectionAdapter, _resolve_3d_label
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_DET_CLASSES,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    build_nuscenes_pcd_bytes,
    camera_heading,
    make_T,
    parse_nuscenes_pcd_header,
    rot_z,
    wrap_angle,
)
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesPipelineConfig
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    _parse_pcd_bytes,
    box7_to_cvat_cuboid16,
    load_pointcloud_and_calib,
)
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState, make_synthetic_jpeg

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _wait_job(tc: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        st = tc.get(f"/api/jobs/{job_id}").json()
        if st["state"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.2)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s.")


class TestNuScenesProfile(unittest.TestCase):
    def test_virtual_camera_frame_rotation_roundtrip(self) -> None:
        # Camera facing nuScenes +Y: camera Z_cam points along LiDAR +Y, X_cam along +X, Y_cam along -Z.
        # In row-vector/column-vector p_cam = R_l2c @ p_lidar:
        #   [1, 0, 0] -> [1, 0, 0] (right)
        #   [0, 1, 0] -> [0, 0, 1] (forward depth)
        #   [0, 0, 1] -> [0,-1, 0] (up -> -down)
        R_l2c = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        T_l2c = make_T(R_l2c, [0.0, 0.0, 0.0])
        theta = camera_heading(T_l2c)
        self.assertAlmostEqual(theta, math.pi / 2.0, places=6)

        # Virtual box at (10, 0, 0) with yaw=0 maps back to (0, 10, 0) with yaw=+pi/2 in nuScenes
        R_pos = rot_z(theta)
        center_n = R_pos @ np.array([10.0, 0.0, 0.0], dtype=np.float64)
        yaw_n = wrap_angle(0.0 + theta)
        self.assertAlmostEqual(float(center_n[0]), 0.0, places=5)
        self.assertAlmostEqual(float(center_n[1]), 10.0, places=5)
        self.assertAlmostEqual(float(center_n[2]), 0.0, places=5)
        self.assertAlmostEqual(yaw_n, math.pi / 2.0, places=5)

    def test_nuscenes_pcd_header_roundtrip(self) -> None:
        pts = np.array(
            [
                [1.0, 2.0, 0.5, 10.0],
                [-3.0, 8.5, -1.2, 42.0],
                [0.0, 15.0, 0.1, 255.0],
            ],
            dtype=np.float32,
        )
        K = np.array([[1266.4, 0.0, 816.2], [0.0, 1266.4, 491.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        T = make_T(np.eye(3), [0.1, -0.4, -0.3])
        calib = NuScenesFrameCalib(
            lidar_height=1.84,
            sample_token="tok_abc123",
            cameras={"CAM_FRONT": NuScenesCameraCalib(name="CAM_FRONT", K=K, T_lidar_to_cam=T, width=1600, height=900)},
        )
        raw = build_nuscenes_pcd_bytes(pts, calib)
        parsed_calib = parse_nuscenes_pcd_header(raw)
        self.assertIsNotNone(parsed_calib)
        assert parsed_calib is not None
        self.assertEqual(parsed_calib.sample_token, "tok_abc123")
        self.assertAlmostEqual(parsed_calib.lidar_height, 1.84, places=5)
        self.assertIn("CAM_FRONT", parsed_calib.cameras)
        np.testing.assert_allclose(parsed_calib.cameras["CAM_FRONT"].K, K, atol=1e-6)
        np.testing.assert_allclose(parsed_calib.cameras["CAM_FRONT"].T_lidar_to_cam, T, atol=1e-6)

        parsed_pts, _ = _parse_pcd_bytes(raw)
        self.assertEqual(parsed_pts.shape, (3, 4))
        np.testing.assert_allclose(parsed_pts, pts, atol=1e-5)
        self.assertIsNone(parsed_calib.T_lidar_to_global)

    def test_nuscenes_pcd_header_keeps_lidar_pose(self) -> None:
        pts = np.zeros((2, 4), dtype=np.float32)
        pose = make_T(rot_z(0.7), [1234.5, -987.25, 1.84])
        calib = NuScenesFrameCalib(lidar_height=1.84, cameras={}, sample_token="tok", T_lidar_to_global=pose)
        raw = build_nuscenes_pcd_bytes(pts, calib)
        self.assertIn(b"# NUSCENES_POSE: ", raw)
        parsed = parse_nuscenes_pcd_header(raw)
        assert parsed is not None
        np.testing.assert_allclose(parsed.T_lidar_to_global, pose, atol=1e-6)

    def test_five_col_bin_loading_nuscenes_profile(self) -> None:
        arr5 = np.array(
            [
                [1.0, 2.0, 0.1, 100.0, 3.0],
                [-2.0, 5.0, -0.5, 55.0, 12.0],
            ],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.pcd.bin"
            p.write_bytes(arr5.tobytes())
            pts, _ = load_pointcloud_and_calib(p, profile="nuscenes")
            self.assertEqual(pts.shape, (2, 4))
            np.testing.assert_allclose(pts, arr5[:, :4], atol=1e-6)

    def test_resolve_3d_label_nuscenes_dotted_names(self) -> None:
        labels = [
            CVATLabelInfo(id=1, name="vehicle.car", type="cuboid"),
            CVATLabelInfo(id=2, name="human.pedestrian.adult", type="cuboid"),
            CVATLabelInfo(id=3, name="bicycle", type="cuboid"),
            CVATLabelInfo(id=4, name="movable_object.trafficcone", type="cuboid"),
        ]
        self.assertEqual(_resolve_3d_label("Car", labels), "vehicle.car")
        self.assertEqual(_resolve_3d_label("Van", labels), "vehicle.car")
        self.assertEqual(_resolve_3d_label("Pedestrian", labels), "human.pedestrian.adult")
        self.assertEqual(_resolve_3d_label("Cyclist", labels), "bicycle")
        self.assertEqual(_resolve_3d_label("traffic_cone", labels), "movable_object.trafficcone")

    def test_resolve_3d_label_guideline_names(self) -> None:
        labels = [CVATLabelInfo(id=i, name=n, type="cuboid") for i, n in enumerate(
            ["Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian", "Two_wheels", "Barrier"])]
        self.assertEqual(_resolve_3d_label("bicycle", labels), "Two_wheels")
        self.assertEqual(_resolve_3d_label("motorcycle", labels), "Two_wheels")
        self.assertEqual(_resolve_3d_label("construction_vehicle", labels), "Construction_vehicle")
        self.assertEqual(_resolve_3d_label("barrier", labels), "Barrier")
        self.assertIsNone(_resolve_3d_label("traffic_cone", labels))
        own = [CVATLabelInfo(id=1, name="bicycle", type="cuboid"), CVATLabelInfo(id=2, name="Two_wheels", type="cuboid")]
        self.assertEqual(_resolve_3d_label("bicycle", own), "bicycle")

    def test_multicam_zip_context_image_download(self) -> None:
        state = MockCVATState()
        state.add_task(
            task_id=701,
            name="nuScenes MultiCam Mock",
            labels=[{"id": 1, "name": "car", "type": "cuboid"}],
            num_frames=1,
            dimension="3d",
            job_id=7010,
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("CAM_FRONT.jpg", make_synthetic_jpeg(320, 180, seed=1))
            zf.writestr("CAM_BACK.jpg", make_synthetic_jpeg(320, 180, seed=2))
        state.context_images[(701, 0)] = buf.getvalue()

        with MockCVATServer(state) as srv, tempfile.TemporaryDirectory() as tmp:
            client = CVATClient(srv.base_url, token="tok", adapter=srv.transport_adapter)
            dl = MediaDownloader(client, max_workers=1)
            res = dl.download_frames(
                701,
                [0],
                Path(tmp),
                is_pointcloud=True,
                frame_names={0: "pointcloud/scene-0061_000.pcd"},
            )
            f0 = res[0]
            self.assertIsNone(f0.error)
            self.assertIsNotNone(f0.context_image_path)
            self.assertIn("CAM_FRONT", f0.context_image_paths)
            self.assertIn("CAM_BACK", f0.context_image_paths)
            self.assertTrue(f0.context_image_paths["CAM_FRONT"].is_file())
            self.assertTrue(f0.context_image_paths["CAM_BACK"].is_file())
            client.close()

    def _one_camera_calib(self) -> NuScenesFrameCalib:
        cam = NuScenesCameraCalib(
            name="CAM_FRONT",
            K=np.array([[1200.0, 0.0, 800.0], [0.0, 1200.0, 450.0], [0.0, 0.0, 1.0]]),
            T_lidar_to_cam=np.eye(4, dtype=np.float64),
        )
        return NuScenesFrameCalib(lidar_height=1.84, cameras={"CAM_FRONT": cam})

    def _track_meta(self) -> TaskMetadata:
        return TaskMetadata(
            task_id=888,
            task_name="nuScenes Track Test",
            data_type=DataType.POINTCLOUD_3D,
            total_frames=2,
            active_frames=[0, 1],
            frame_names={0: "scene_000.pcd", 1: "scene_001.pcd"},
            labels=[CVATLabelInfo(id=1, name="car", type="cuboid")],
        )

    def test_canonical_track_output_mode_tracks(self) -> None:
        settings = load_settings(root_dir=PROJECT_ROOT)
        mgr = LocalModelManager(settings)
        adapter = Lidar3DDetectionAdapter()
        frames = [(0, Path("scene_000.pcd")), (1, Path("scene_001.pcd"))]

        def _car(x: float) -> CuboidPrediction3D:
            return CuboidPrediction3D(
                cls_type="car",
                cuboid_points=box7_to_cvat_cuboid16(np.array([x, 12.0, -1.0, 4.5, 1.9, 1.6, 0.0])),
                heading_points=None,
                confidence=0.8,
                track_id=1,
                occluded=False,
                attributes={},
                num_pts=120,
            )

        mock_pipe = MagicMock()
        mock_pipe.config = NuScenesPipelineConfig()
        mock_pipe.extract_frame_candidates.return_value = []
        mock_det = MagicMock()
        mock_det.detect_image.return_value = []
        with patch.object(adapter, "_build_nuscenes_pipeline", return_value=(mock_det, mock_pipe)), patch.object(
            adapter, "_collect_nuscenes_camera_images", return_value={"CAM_FRONT": np.zeros((9, 16, 3), np.uint8)}
        ), patch.object(adapter, "_load_nuscenes_frame_calib", return_value=self._one_camera_calib()), patch(
            "app.modules.lidar_3d.adapter.load_pointcloud_and_calib",
            return_value=(np.zeros((20, 4), dtype=np.float32), None),
        ), patch(
            "app.modules.lidar_3d.adapter.NuScenesGlobalTracker.refine_sequence",
            return_value={0: [_car(0.0)], 1: [_car(0.5)]},
        ):
            recs = adapter.predict_sequence(
                frames,
                self._track_meta(),
                {"output_mode": "tracks", "track_anchor_refine": False},
                BackendType.LOCAL,
                mgr,
            )
        self.assertEqual(len(recs), 1)
        track = recs[0]
        self.assertIsInstance(track, CanonicalTrack)
        self.assertTrue(track.track_key.startswith("pf3d_"))
        self.assertEqual([kf.frame for kf in track.keyframes], [0, 1])
        self.assertEqual(track.keyframes[0].shape_type, ShapeType.CUBOID)

    def test_frame_without_cameras_or_calibration_is_rejected(self) -> None:
        settings = load_settings(root_dir=PROJECT_ROOT)
        mgr = LocalModelManager(settings)
        adapter = Lidar3DDetectionAdapter()
        frames = [(0, Path("scene_000.pcd"))]
        cases = {
            "no camera images": ({}, self._one_camera_calib()),
            "no calibration": ({"CAM_FRONT": np.zeros((9, 16, 3), np.uint8)}, None),
        }
        for name, (images, calib) in cases.items():
            with self.subTest(name), patch.object(
                adapter, "_build_nuscenes_pipeline", return_value=(MagicMock(), MagicMock())
            ), patch.object(adapter, "_collect_nuscenes_camera_images", return_value=images), patch.object(
                adapter, "_load_nuscenes_frame_calib", return_value=calib
            ), patch(
                "app.modules.lidar_3d.adapter.load_pointcloud_and_calib",
                return_value=(np.zeros((20, 4), dtype=np.float32), None),
            ):
                with self.assertRaises(ConfigurationError):
                    adapter.predict_sequence(frames, self._track_meta(), {}, BackendType.LOCAL, mgr)

    def test_e2e_nuscenes_real_frame_if_downloaded(self) -> None:
        mini_dir = PROJECT_ROOT / "datasets" / "nuscenes" / "v1.0-mini"
        if not mini_dir.is_dir():
            self.skipTest("nuScenes v1.0-mini not downloaded yet.")

        from scripts.nuscenes_prepare_cvat_task import prepare_scene

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "datasets" / "nuscenes_cvat"
            manifest = prepare_scene(
                dataroot=PROJECT_ROOT / "datasets" / "nuscenes",
                version="v1.0-mini",
                scene_name="scene-0061",
                max_samples=1,
                out_dir=out_dir,
                create_task=False,
                task_name="Test nuScenes 1-frame",
            )
            zip_path = Path(manifest["zip_path"])
            stem = manifest["frames"][0]["stem"]

            state = MockCVATState()
            state.add_task(
                task_id=901,
                name="nuScenes-mini E2E",
                labels=[{"id": i + 1, "name": c, "type": "cuboid", "attributes": []} for i, c in enumerate(NUSC_DET_CLASSES)],
                num_frames=1,
                dimension="3d",
                job_id=9010,
            )
            state.data_meta[901]["frames"][0]["name"] = f"pointcloud/{stem}.pcd"
            with zipfile.ZipFile(zip_path, "r") as zf:
                state.frames[(901, 0)] = zf.read(f"pointcloud/{stem}.pcd")
                ctx_buf = io.BytesIO()
                with zipfile.ZipFile(ctx_buf, "w") as czf:
                    for cam in NUSC_CAMERAS:
                        arc = f"related_images/{stem}_pcd/{cam}.jpg"
                        if arc in zf.namelist():
                            czf.writestr(f"{cam}.jpg", zf.read(arc))
                state.context_images[(901, 0)] = ctx_buf.getvalue()
            state.forbid_task_access.add(901)

            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = tmp_path / "ws"
            settings.cvat_host = "http://cvat.mock.local"
            settings.cvat_token = "tok"
            settings.device = "cpu"

            with MockCVATServer(state) as srv:
                tc = TestClient(
                    create_app(
                        PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter)
                    )
                )
                job = tc.post(
                    "/api/jobs",
                    json={
                        "task_id": 901,
                        "module_id": "det_lidar_3d",
                        "backend_type": "local",
                        "params": {
                            "output_mode": "shapes",
                            "confidence": 0.30,
                        },
                    },
                ).json()
                done = _wait_job(tc, job["job_id"])
                self.assertEqual(done["state"], "completed", done.get("error"))
                self.assertGreater(done["generated_count"], 0)
                up = tc.post(
                    f"/api/jobs/{job['job_id']}/upload",
                    json={"merge_mode": "safe_append", "chunk_size": 50},
                ).json()
                self.assertGreater(len(up["receipt"]["created_shape_ids"]), 0)
                for sh in state.annotations[901]["shapes"]:
                    self.assertEqual(sh["type"], "cuboid")
                    self.assertEqual(len(sh["points"]), 16)


if __name__ == "__main__":
    unittest.main()
