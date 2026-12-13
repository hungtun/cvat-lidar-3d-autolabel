"""Unit tests for Dual Guideline Profile (vf_guideline / nuscenes_native) and Zero-PCD-Edit CVAT ZIP support."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import Dict, List
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import BackendType, DataType
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.lidar_3d.adapter import Lidar3DDetectionAdapter, _labelled, _resolve_3d_label
from app.modules.lidar_3d.calibration_resolver import CalibrationResolver
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_DET_CLASSES,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    build_nuscenes_pcd_bytes,
)
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.tools.pointcloud_cache import PointCloudCache, parse_frame
from app.server import PlatformContainer, create_app
from tests.mock_cvat_server import MockCVATServer, MockCVATState
from tests.placeholder_weights import placeholder_weight_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sample_calib(tx: float = 10.0) -> NuScenesFrameCalib:
    pose = np.eye(4, dtype=np.float64)
    pose[0, 3] = tx
    K = np.array([[1266.0, 0.0, 816.0], [0.0, 1266.0, 491.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    cams = {
        cam: NuScenesCameraCalib(name=cam, K=K.copy(), T_lidar_to_cam=T.copy(), width=1600, height=900)
        for cam in NUSC_CAMERAS
    }
    return NuScenesFrameCalib(
        lidar_height=1.84,
        cameras=cams,
        sample_token="tok_0",
        T_lidar_to_global=pose,
        location="singapore-onenorth",
        timestamp=1533151603547590,
    )


def _pred(cls_type: str, tid: int, x: float = 10.0, y: float = 0.0) -> CuboidPrediction3D:
    return CuboidPrediction3D(
        cls_type=cls_type,
        confidence=0.85,
        cuboid_points=[x, y, -1.0, 0.0, 0.0, 0.1, 4.5, 1.9, 1.6] + [0.0] * 7,
        heading_points=None,
        occluded=False,
        attributes={},
        track_id=tid,
        num_pts=50,
    )


def _task_meta(labels: List[str], *, data_id: int | None = None, frame_names: Dict[int, str] | None = None) -> TaskMetadata:
    fnames = frame_names or {0: "pointcloud/frame_000.pcd", 1: "pointcloud/frame_001.pcd"}
    return TaskMetadata(
        task_id=900,
        task_name="Test 3D Task",
        data_id=data_id,
        dimension="3d",
        data_type=DataType.POINTCLOUD_3D,
        total_frames=len(fnames),
        active_frames=sorted(fnames.keys()),
        frame_names=fnames,
        labels=[CVATLabelInfo(id=i + 1, name=name, type="cuboid") for i, name in enumerate(labels)],
    )


class DualGuidelineTests(unittest.TestCase):
    def test_labelled_filter_differs_between_vf_and_nuscenes_native(self) -> None:
        cone = _pred("traffic_cone", 1)
        car = _pred("car", 2)
        self.assertFalse(_labelled(cone, "vf_guideline"))
        self.assertTrue(_labelled(cone, "nuscenes_native"))
        self.assertTrue(_labelled(car, "vf_guideline"))
        self.assertTrue(_labelled(car, "nuscenes_native"))

    def test_preflight_checks_10_vs_8_labels(self) -> None:
        adapter = Lidar3DDetectionAdapter()
        local_models = LocalModelManager(self.enterContext(placeholder_weight_settings()))
        nusc_task = _task_meta(list(NUSC_DET_CLASSES))
        vf_task = _task_meta(["Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian", "Two_wheels", "Barrier"])

        rep_vf = adapter.preflight_check(nusc_task, {"guideline_profile": "vf_guideline"}, BackendType.LOCAL, local_models)
        self.assertTrue(rep_vf.compatible)
        self.assertNotIn("traffic_cone", rep_vf.matched_labels)
        self.assertIn("vf_guideline", rep_vf.summary)

        rep_nusc = adapter.preflight_check(nusc_task, {"guideline_profile": "nuscenes_native"}, BackendType.LOCAL, local_models)
        self.assertTrue(rep_nusc.compatible)
        self.assertIn("traffic_cone", rep_nusc.matched_labels)
        self.assertIn("nuscenes_native", rep_nusc.summary)

        rep_nusc_on_vf = adapter.preflight_check(vf_task, {"guideline_profile": "nuscenes_native"}, BackendType.LOCAL, local_models)
        self.assertTrue(rep_nusc_on_vf.compatible)
        self.assertTrue(any("traffic_cone" in w for w in rep_nusc_on_vf.warnings))
        self.assertTrue(any("Two_wheels" in w for w in rep_nusc_on_vf.warnings))

    def test_camera_paths_match_longest_name_first_and_png(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pc_path = root / "frame_000000.pcd"
            pc_path.write_bytes(b"")
            raw_names = {
                "CAM_FRONT": "n008-2018-08-01__CAM_FRONT__1533151603547590.jpg",
                "CAM_FRONT_RIGHT": "n008-2018-08-01__CAM_FRONT_RIGHT__1533151603547591.png",
                "CAM_FRONT_LEFT": "n008-2018-08-01__CAM_FRONT_LEFT__1533151603547592.jpeg",
                "CAM_BACK": "n008-2018-08-01__CAM_BACK__1533151603547593.webp",
                "CAM_BACK_RIGHT": "n008-2018-08-01__CAM_BACK_RIGHT__1533151603547594.jpg",
                "CAM_BACK_LEFT": "n008-2018-08-01__CAM_BACK_LEFT__1533151603547595.jpg",
            }
            for raw in raw_names.values():
                (root / f"frame_000000_context_{raw}").write_bytes(b"img")

            matched = Lidar3DDetectionAdapter._nuscenes_camera_paths(pc_path)
            self.assertEqual(set(matched.keys()), set(NUSC_CAMERAS))
            for cam, raw in raw_names.items():
                self.assertTrue(matched[cam].name.endswith(raw), f"{cam} matched wrong file {matched[cam].name}")

    def test_predict_sequence_parity_vf_vs_nuscenes_native(self) -> None:
        adapter = Lidar3DDetectionAdapter()
        local_models = LocalModelManager(load_settings(root_dir=PROJECT_ROOT))
        calib = _sample_calib(tx=0.0)
        pts = np.array([[10.0, 0.0, -1.0, 1.0], [11.0, 1.0, -1.0, 1.0]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f0 = root / "frame_000000.pcd"
            f0.write_bytes(build_nuscenes_pcd_bytes(pts, calib))
            # Create one tiny valid camera image so _collect_nuscenes_camera_images finds it
            import cv2

            dummy_img = np.zeros((32, 32, 3), dtype=np.uint8)
            cv2.imwrite(str(root / "frame_000000_context_CAM_FRONT.jpg"), dummy_img)

            task_meta = _task_meta(list(NUSC_DET_CLASSES), frame_names={0: "pointcloud/frame_000000.pcd"})
            fake_det2d = mock.MagicMock()
            fake_det2d.prefers_batch = False
            fake_det2d.detect_image.return_value = []

            fake_cfg = mock.MagicMock()
            fake_cfg.static_fill_classes = ()
            fake_cfg.shape_heading_classes = ()
            fake_cfg.camera_heading_classes = ()
            fake_cfg.enable_sequence_tracking = True
            fake_cfg.occlusion_rule = True
            fake_cfg.max_occluded_frames = 6
            fake_cfg.fit_ground = True
            fake_cfg.fit_ground_tilt = True
            fake_cfg.barrier_fence_margin = 0.5
            fake_cfg.rider_absorb_margin_m = 0.3
            fake_cfg.barrier_dup_dist_m = 0.7
            fake_cfg.barrier_dup_heading_deg = 15.0
            fake_cfg.barrier_full_conf_frames = 5
            fake_cfg.size_floor_factors = {"car": [1.0, 0.95, 1.0]}
            fake_cfg.size_floor_centre_classes = ("car",)
            fake_cfg.class_priors = {"car": [4.617, 1.979, 1.641]}
            fake_cfg.track_min_mean_conf = {}
            fake_cfg.asymmetric_overlap_resolution = False
            fake_cfg.barrier_radial_shift_m = 0.0
            fake_cfg.enable_track_conf_calibration = False

            fake_pipe = mock.MagicMock()
            fake_pipe.config = fake_cfg
            fake_pipe.extract_frame_candidates.return_value = []

            raw_preds = {0: [_pred("car", 1), _pred("traffic_cone", 2)]}

            def run_with_profile(profile: str):
                calls = {}
                fake_cfg.fit_ground_tilt = (profile != "nuscenes_native")
                fake_cfg.rider_absorb_margin_m = 0.0 if profile == "nuscenes_native" else 0.3
                fake_cfg.asymmetric_overlap_resolution = (profile == "nuscenes_native")
                fake_cfg.barrier_radial_shift_m = 0.1 if profile == "nuscenes_native" else 0.0
                fake_cfg.enable_track_conf_calibration = (profile == "nuscenes_native")
                with (
                    mock.patch.object(adapter, "_build_nuscenes_pipeline", return_value=(fake_det2d, fake_pipe)),
                    mock.patch("app.modules.lidar_3d.adapter.NuScenesGlobalTracker") as m_tr,
                    mock.patch("app.modules.lidar_3d.adapter.postprocess_sequence", side_effect=lambda x, **kw: (calls.setdefault("asym", kw.get("asymmetric_overlaps")), x)[1]),
                    mock.patch("app.modules.lidar_3d.adapter.drop_fence_barriers", side_effect=lambda x, *a, **kw: (calls.setdefault("fence", True) and x, 0)),
                    mock.patch("app.modules.lidar_3d.adapter.get_classifier", return_value=mock.MagicMock()),
                    mock.patch("app.modules.lidar_3d.adapter.resolve_nuscenes_2d_weights", return_value={"clip": Path("/tmp/clip.pt")}),
                    mock.patch("app.modules.lidar_3d.adapter.absorb_riders", side_effect=lambda x, **kw: (calls.setdefault("absorb_margin", kw.get("margin_m")), x)[1]),
                    mock.patch("app.modules.lidar_3d.adapter.clean_barrier_tracks", side_effect=lambda x, **kw: x),
                    mock.patch("app.modules.lidar_3d.adapter.stitch_track_pieces", side_effect=lambda x, *a, **kw: (calls.setdefault("stitch", True) and x, 0)),
                    mock.patch("app.modules.lidar_3d.adapter.apply_occlusion_rule", side_effect=lambda x, *a, **kw: (calls.setdefault("occ", True) and x, 0, 0)),
                    mock.patch("app.modules.lidar_3d.adapter.fit_ground_sequence", side_effect=lambda x, *a, **kw: (calls.setdefault("ground_tilt", kw.get("tilt")), x, 0)[1:]),
                    mock.patch("app.modules.lidar_3d.adapter.shift_boxes_radially", side_effect=lambda x, shifts: (calls.setdefault("radial_shift", shifts), x)[1]),
                    mock.patch("app.modules.lidar_3d.adapter.floor_box_sizes", side_effect=lambda x, *a, **kw: (calls.setdefault("centre_classes", kw.get("centre_classes")) is not None and x or x, 0)),
                    mock.patch("app.modules.lidar_3d.adapter.calibrate_track_confidence", side_effect=lambda x, **kw: (calls.setdefault("conf_cal", True), x)[1]),
                ):
                    m_tr.return_value.refine_sequence.return_value = {0: list(raw_preds[0])}
                    recs = adapter.predict_sequence(
                        [(0, f0)],
                        task_meta,
                        {"guideline_profile": profile, "output_mode": "tracks", "fit_ground": True},
                        BackendType.LOCAL,
                        local_models,
                    )
                return recs, calls

            recs_vf, calls_vf = run_with_profile("vf_guideline")
            self.assertEqual([r.label for r in recs_vf], ["car"])
            self.assertTrue(calls_vf.get("fence"))
            self.assertEqual(calls_vf.get("absorb_margin"), 0.3)
            self.assertTrue(calls_vf.get("stitch"))
            self.assertTrue(calls_vf.get("occ"))
            self.assertIs(calls_vf.get("ground_tilt"), True)
            self.assertFalse(calls_vf.get("asym"))
            self.assertNotIn("radial_shift", calls_vf)
            self.assertNotIn("conf_cal", calls_vf)
            self.assertEqual(calls_vf.get("centre_classes"), ())

            recs_nusc, calls_nusc = run_with_profile("nuscenes_native")
            self.assertEqual(sorted(r.label for r in recs_nusc), ["car", "traffic_cone"])
            self.assertFalse(calls_nusc.get("fence", False))
            self.assertEqual(calls_nusc.get("absorb_margin"), 0.0)
            self.assertFalse(calls_nusc.get("stitch", False))
            self.assertFalse(calls_nusc.get("occ", False))
            self.assertIs(calls_nusc.get("ground_tilt"), False)
            self.assertTrue(calls_nusc.get("asym"))
            self.assertEqual(calls_nusc.get("radial_shift"), {"barrier": 0.1})
            self.assertTrue(calls_nusc.get("conf_cal"))
            self.assertEqual(calls_nusc.get("centre_classes"), ())


class CalibrationResolverTests(unittest.TestCase):
    def test_tier1_calib_json_and_supervisely_and_kitti_and_nuscenes_meta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cvat_data = Path(tmp) / "cvat_data"
            cal = _sample_calib(tx=42.0)

            # (1c) calib/<stem>.json inside raw ZIP
            raw1 = cvat_data / "data" / "101" / "raw"
            (raw1 / "calib").mkdir(parents=True)
            (raw1 / "related_images" / "frame_000_pcd").mkdir(parents=True)
            (raw1 / "related_images" / "frame_000_pcd" / "CAM_FRONT.jpg").write_bytes(b"img")
            (raw1 / "calib" / "frame_000.json").write_text(cal.to_json(), encoding="utf-8")

            resolver = CalibrationResolver(PROJECT_ROOT, cvat_data_dir=cvat_data, nuscenes_dataroot=Path(tmp) / "none")
            hit1 = resolver.resolve_frame(frame_idx=0, frame_name="pointcloud/frame_000.pcd", data_id=101, total_frames=1)
            self.assertIsNotNone(hit1)
            assert hit1 is not None
            self.assertEqual(hit1.source, "cvat_zip_calib_json")
            self.assertAlmostEqual(float(hit1.calib.T_lidar_to_global[0, 3]), 42.0)

            # (1a) Supervisely <img.jpg>.json sidecar inside related_images/<stem>_pcd/
            raw2 = cvat_data / "data" / "102" / "raw"
            rel2 = raw2 / "related_images" / "scan_000_pcd"
            rel2.mkdir(parents=True)
            (rel2 / "CAM_FRONT_RIGHT.jpg").write_bytes(b"img")
            cam_c = cal.cameras["CAM_FRONT_RIGHT"]
            (rel2 / "CAM_FRONT_RIGHT.jpg.json").write_text(
                json.dumps({
                    "meta": {
                        "sensorsData": {
                            "intrinsicMatrix": cam_c.K.reshape(-1).tolist(),
                            "extrinsicMatrix": cam_c.T_lidar_to_cam[:3, :].reshape(-1).tolist(),
                            "width": 1600,
                            "height": 900,
                        }
                    }
                }),
                encoding="utf-8",
            )
            hit2 = resolver.resolve_frame(frame_idx=0, frame_name="pointcloud/scan_000.pcd", data_id=102, total_frames=1)
            self.assertIsNotNone(hit2)
            assert hit2 is not None
            self.assertEqual(hit2.source, "cvat_zip_sidecar")
            self.assertIn("CAM_FRONT_RIGHT", hit2.calib.cameras)
            np.testing.assert_allclose(hit2.calib.cameras["CAM_FRONT_RIGHT"].K, cam_c.K)

            # (1d) KITTI calib/*.txt
            raw3 = cvat_data / "data" / "103" / "raw"
            (raw3 / "calib").mkdir(parents=True)
            (raw3 / "calib" / "000000.txt").write_text(
                "P2: 721.5 0 609.5 44.8 0 721.5 172.8 0.2 0 0 1 0.002\n"
                "R0_rect: 1 0 0 0 1 0 0 0 1\n"
                "Tr_velo_to_cam: 0 -1 0 0 0 0 -1 -0.08 1 0 0 -0.27\n",
                encoding="utf-8",
            )
            hit3 = resolver.resolve_frame(frame_idx=0, frame_name="pointcloud/000000.pcd", data_id=103, total_frames=1)
            self.assertIsNotNone(hit3)
            assert hit3 is not None
            self.assertEqual(hit3.source, "cvat_zip_kitti")
            self.assertIn("CAM_FRONT", hit3.calib.cameras)

            # (1b) Raw nuScenes JSON metadata inside ZIP (copied from datasets/nuscenes/v1.0-mini if present)
            mini_meta = PROJECT_ROOT / "datasets" / "nuscenes" / "v1.0-mini"
            if mini_meta.is_dir():
                raw4 = cvat_data / "data" / "104" / "raw"
                meta4 = raw4 / "v1.0-mini"
                meta4.mkdir(parents=True)
                for tbl in ("calibrated_sensor.json", "ego_pose.json", "sample_data.json", "sensor.json", "sample.json", "scene.json", "log.json"):
                    (meta4 / tbl).write_bytes((mini_meta / tbl).read_bytes())
                hit4 = resolver.resolve_frame(
                    frame_idx=0,
                    frame_name="pointcloud/scene-0103_000.pcd",
                    data_id=104,
                    total_frames=40,
                )
                self.assertIsNotNone(hit4)
                assert hit4 is not None
                self.assertEqual(hit4.source, "cvat_zip_nuscenes")
                self.assertEqual(len(hit4.calib.cameras), 6)
                self.assertIsNotNone(hit4.calib.T_lidar_to_global)

            # Tier 5: auto NEVER silently uses nominal; nominal_nuscenes_auto picks n008 vs n015
            hit_auto = resolver.resolve_frame(frame_idx=0, frame_name="n008-2018-08-01__LIDAR_TOP__999.pcd", data_id=999, calibration_mode="auto")
            self.assertIsNone(hit_auto)
            hit_nom = resolver.resolve_frame(frame_idx=0, frame_name="n008-2018-08-01__LIDAR_TOP__999.pcd", data_id=999, calibration_mode="nominal_nuscenes_auto")
            self.assertIsNotNone(hit_nom)
            assert hit_nom is not None
            self.assertEqual(hit_nom.source, "nominal_nuscenes")
            self.assertIn("n008", hit_nom.detail)
            self.assertEqual(len(hit_nom.calib.cameras), 6)

            # Security guard: invalid / negative data_id never escapes cvat_data_dir
            self.assertIsNone(resolver._safe_cvat_raw_dir(-1))
            self.assertIsNone(resolver._safe_cvat_raw_dir(0))

    def test_preflight_detects_missing_cameras_and_missing_calib_on_plain_zip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cvat_data = Path(tmp) / "cvat_data"
            raw = cvat_data / "data" / "201" / "raw"
            (raw / "pointcloud").mkdir(parents=True)
            pts = np.zeros((4, 4), dtype=np.float32)
            (raw / "pointcloud" / "scan_000.pcd").write_bytes(build_nuscenes_pcd_bytes(pts, None))

            resolver = CalibrationResolver(PROJECT_ROOT, cvat_data_dir=cvat_data, nuscenes_dataroot=Path(tmp) / "none")
            summary = resolver.inspect_task_calibration(
                data_id=201,
                active_frames=[0],
                frame_names={0: "pointcloud/scan_000.pcd"},
                total_frames=1,
            )
            self.assertFalse(summary.has_cameras)
            self.assertEqual(summary.source, "none")
            self.assertGreaterEqual(len(summary.warnings), 2)

    def test_generic_pose_header_and_job_metadata_with_cvat_zip_calib(self) -> None:
        # Generic # POSE: header supported by parse_frame
        pose = np.eye(4, dtype=np.float64)
        pose[0, 3] = 12.5
        plain = build_nuscenes_pcd_bytes(np.array([[1.0, 2.0, 0.0, 1.0]], dtype=np.float32), None)
        with_pose = plain.replace(
            b"VERSION 0.7\n",
            ("# POSE: " + " ".join(f"{v:.6f}" for v in pose.reshape(-1)) + "\nVERSION 0.7\n").encode("ascii"),
        )
        cloud = parse_frame(1, 0, with_pose)
        self.assertEqual(cloud.pose_source, "pcd_header")
        np.testing.assert_allclose(cloud.pose, pose)

        # Full FastAPI /api/tools/job-metadata/{job_id}?include_cameras=1 reading plain PCD + CVAT ZIP calib
        with tempfile.TemporaryDirectory() as tmp:
            cvat_data = Path(tmp) / "cvat_data"
            raw = cvat_data / "data" / "301" / "raw"
            (raw / "calib").mkdir(parents=True)
            cal0 = _sample_calib(tx=100.0)
            cal1 = _sample_calib(tx=105.0)
            (raw / "calib" / "frame_000000.json").write_text(cal0.to_json(), encoding="utf-8")
            (raw / "calib" / "frame_000001.json").write_text(cal1.to_json(), encoding="utf-8")

            state = MockCVATState()
            state.add_task(
                task_id=700,
                job_id=7001,
                name="plain zip",
                labels=[{"id": 1, "name": "car", "type": "cuboid", "attributes": []}],
                num_frames=2,
                dimension="3d",
            )
            state.tasks[700]["data"] = 301
            pts = np.array([[5.0, 1.0, -1.0, 1.0], [6.0, 2.0, -1.0, 1.0]], dtype=np.float32)
            state.frames[(700, 0)] = build_nuscenes_pcd_bytes(pts, None)
            state.frames[(700, 1)] = build_nuscenes_pcd_bytes(pts, None)

            settings = load_settings(root_dir=PROJECT_ROOT)
            settings.workspaces_dir = Path(tmp) / "ws"
            settings.cvat_host = "http://cvat.mock.local"
            settings.cvat_token = "tok"
            with mock.patch.dict(os.environ, {"AUTOLABEL_CVAT_DATA_DIR": str(cvat_data)}):
                with MockCVATServer(state) as srv:
                    container = PlatformContainer(settings=settings, cvat_transport_adapter=srv.transport_adapter)
                    tc = TestClient(create_app(container))
                    resp = tc.get("/api/tools/job-metadata/7001", params={"include_cameras": "1"})
                    self.assertEqual(resp.status_code, 200, resp.text)
                    body = resp.json()
                    self.assertEqual(body["pose_source"], "task_calib")
                    self.assertEqual(body["calib_source"], "cvat_zip_calib_json")
                    self.assertAlmostEqual(body["poses"]["0"][3], 100.0)
                    self.assertAlmostEqual(body["poses"]["1"][3], 105.0)
                    self.assertIn("CAM_FRONT", body["cameras"]["0"])
                    self.assertEqual(len(body["cameras"]["0"]["CAM_FRONT"]["K"]), 9)
                    self.assertEqual(len(body["cameras"]["0"]["CAM_FRONT"]["T"]), 16)


if __name__ == "__main__":
    unittest.main()
