"""Synthetic + real unit tests for the nuScenes pipeline, evaluator, and leak guards."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from app.modules.lidar_3d.nuscenes_detector2d import Det2D
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, format_eval_table
from app.modules.lidar_3d.nuscenes_pipeline import (
    NuScenesFrustumPipeline,
    NuScenesPipelineConfig,
    split_elongated_barrier_cluster,
)
from app.modules.lidar_3d.nuscenes_profile import (
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    make_T,
    rot_z,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_calib(
    *,
    location: str = "boston-seaport",
    ego_forward_xy: tuple[float, float] = (0.0, 1.0),
) -> NuScenesFrameCalib:
    """Create a 1-camera pinhole calib looking along +Y in LIDAR_TOP (matching CAM_FRONT)."""
    K = np.array(
        [
            [1200.0, 0.0, 800.0],
            [0.0, 1200.0, 450.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Camera looks along +Y_lidar: X_cam = +X_lidar, Y_cam = -Z_lidar, Z_cam = +Y_lidar
    R_l2c = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T_l2c = make_T(R_l2c, [0.0, 0.2, 0.5])
    return NuScenesFrameCalib(
        lidar_height=1.84,
        cameras={
            "CAM_FRONT": NuScenesCameraCalib(
                name="CAM_FRONT",
                K=K,
                T_lidar_to_cam=T_l2c,
                width=1600,
                height=900,
            ),
            "CAM_FRONT_RIGHT": NuScenesCameraCalib(
                name="CAM_FRONT_RIGHT",
                K=K,
                T_lidar_to_cam=T_l2c @ make_T(rot_z(math.radians(55.0)), [0.0, 0.0, 0.0]),
                width=1600,
                height=900,
            ),
        },
        sample_token="synthetic_tok",
        ego_forward_xy=ego_forward_xy,
        location=location,
        timestamp=1_000_000,
    )


def _sample_ground_plane(n: int = 800) -> np.ndarray:
    rng = np.random.default_rng(7)
    x = rng.uniform(-25.0, 25.0, size=n)
    y = rng.uniform(3.0, 35.0, size=n)
    z = np.full(n, -1.84) + rng.normal(0.0, 0.02, size=n)
    return np.column_stack([x, y, z, np.ones(n)]).astype(np.float32)


def _sample_box_points(cx: float, cy: float, cz: float, l: float, w: float, h: float, n: int = 90) -> np.ndarray:
    rng = np.random.default_rng(13 + int(abs(cx * 10 + cy * 3)))
    x = rng.uniform(cx - 0.5 * l, cx + 0.5 * l, size=n)
    y = rng.uniform(cy - 0.5 * w, cy + 0.5 * w, size=n)
    z = rng.uniform(cz - 0.5 * h, cz + 0.5 * h, size=n)
    return np.column_stack([x, y, z, np.ones(n)]).astype(np.float32)


def _project_box2d(pts_xyz: np.ndarray, cam: NuScenesCameraCalib) -> tuple[float, float, float, float]:
    hom = np.hstack([pts_xyz[:, :3], np.ones((len(pts_xyz), 1))])
    pc = (cam.T_lidar_to_cam @ hom.T)[:3, :]
    uv = cam.K @ pc
    u = uv[0] / pc[2]
    v = uv[1] / pc[2]
    return (float(np.min(u)) - 4.0, float(np.min(v)) - 4.0, float(np.max(u)) + 4.0, float(np.max(v)) + 4.0)


class NuScenesPipelineTests(unittest.TestCase):
    def test_nuscenes_eval_metrics_exact_match_and_bounds(self) -> None:
        gts = {
            "f0": [
                {"category": "car", "box": [2.0, 12.0, -1.0, 4.6, 1.9, 1.6, 1.57], "num_lidar_pts": 15, "num_radar_pts": 0},
                {"category": "barrier", "box": [5.0, 10.0, -1.3, 0.6, 2.0, 1.0, 0.0], "num_lidar_pts": 10, "num_radar_pts": 0},
                {"category": "traffic_cone", "box": [-1.0, 8.0, -1.5, 0.45, 0.45, 0.72, 0.0], "num_lidar_pts": 0, "num_radar_pts": 0},  # empty -> filtered out
            ]
        }
        preds = {
            "f0": [
                {"category": "car", "confidence": 0.9, "box": [2.2, 12.1, -1.0, 4.6, 1.9, 1.6, 1.57]},
                {"category": "barrier", "confidence": 0.8, "box": [5.1, 10.0, -1.3, 0.6, 2.0, 1.0, math.pi]},  # pi-symmetric AOE == 0
            ]
        }
        res = evaluate_nuscenes(preds, gts)
        self.assertEqual(res["gt_total"], 2)
        self.assertEqual(res["tp_2m"], 2)
        self.assertAlmostEqual(res["f1_2m"], 1.0, places=3)
        self.assertLess(res["mATE"], 0.25)
        self.assertAlmostEqual(res["mASE"], 0.0, places=2)
        self.assertAlmostEqual(res["mAOE"], 0.0, places=3)
        self.assertGreater(res["NDS_proxy"], 0.90)

    def test_flip_rate_counts_backwards_boxes_by_range_and_static(self) -> None:
        ped = lambda x, y, yaw, vel: {  # noqa: E731
            "category": "pedestrian", "box": [x, y, -1.0, 0.7, 0.7, 1.7, yaw],
            "num_lidar_pts": 8, "num_radar_pts": 0, "velocity": vel,
        }
        gts = {
            "f0": [
                ped(5.0, 5.0, 0.0, [0.0, 0.0]),     # near, static
                ped(10.0, -4.0, 0.0, [1.2, 0.0]),   # near, walking
                ped(25.0, 0.0, 0.0, None),          # mid range, speed unknown
            ],
        }
        preds = {
            "f0": [
                {"category": "pedestrian", "confidence": 0.9, "box": [5.1, 5.0, -1.0, 0.7, 0.7, 1.7, math.pi]},  # flipped
                {"category": "pedestrian", "confidence": 0.8, "box": [10.1, -4.0, -1.0, 0.7, 0.7, 1.7, 0.1]},     # fine
                {"category": "pedestrian", "confidence": 0.7, "box": [25.1, 0.0, -1.0, 0.7, 0.7, 1.7, -2.9]},     # flipped
            ]
        }
        res = evaluate_nuscenes(preds, gts)
        flip = res["per_class"]["pedestrian"]["flip"]
        self.assertEqual(flip["tp"], 3)
        self.assertEqual(flip["flips"], 2)
        self.assertAlmostEqual(flip["flip_rate"], 2 / 3, places=3)
        self.assertEqual(flip["by_range"]["0-20m"], {"tp": 2, "flips": 1, "flip_rate": 0.5})
        self.assertEqual(flip["by_range"]["20-30m"]["flips"], 1)
        self.assertEqual((flip["static_tp"], flip["static_flips"]), (1, 1))
        self.assertEqual(res["flip_vru"]["flips"], 2)
        # Classes without a front/back are left out of flip statistics.
        self.assertIsNone(res["per_class"]["barrier"]["flip"])
        self.assertIn("180-deg flips", format_eval_table(res))

    def test_barrier_row_splitting(self) -> None:
        rng = np.random.default_rng(42)
        # 5m continuous barrier row along X
        xs = np.linspace(-2.5, 2.5, 60)
        ys = np.full(60, 12.0) + rng.normal(0.0, 0.05, size=60)
        zs = rng.uniform(-1.8, -0.8, size=60)
        pts = np.column_stack([xs, ys, zs]).astype(np.float32)
        segs = split_elongated_barrier_cluster(pts, split_len_m=2.6, seg_len_m=1.55, min_seg_pts=2)
        self.assertGreaterEqual(len(segs), 3)
        self.assertLessEqual(len(segs), 4)

    def test_lht_vs_rht_heading_disambiguation(self) -> None:
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        pts = _sample_box_points(-4.0, 15.0, -1.0, 1.9, 4.6, 1.6, n=60)[:, :3]
        # Candidate yaw facing +Y_lidar (same dir as ego forward (0, 1)) at x=-4 (left side of ego!)
        yaw_fwd = math.pi / 2.0

        cal_rht = _make_synthetic_calib(location="boston-seaport", ego_forward_xy=(0.0, 1.0))
        out_rht = pipe._disambiguate_heading_ego_frame(yaw_fwd, np.array([-4.0, 15.0]), pts, cal_rht)
        # In Boston (RHT), left lane moves opposite ego (-Y -> -pi/2)
        self.assertAlmostEqual(abs(out_rht - (-math.pi / 2.0)), 0.0, places=2)

        cal_lht = _make_synthetic_calib(location="singapore-onenorth", ego_forward_xy=(0.0, 1.0))
        out_lht = pipe._disambiguate_heading_ego_frame(yaw_fwd, np.array([-4.0, 15.0]), pts, cal_lht)
        # In Singapore (LHT), left lane moves with ego (+Y -> +pi/2)
        self.assertAlmostEqual(abs(out_lht - (math.pi / 2.0)), 0.0, places=2)

    def test_cross_camera_merge_and_consistency_gate(self) -> None:
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        calib = _make_synthetic_calib()
        ground = _sample_ground_plane()
        # Real car ahead
        car_pts = _sample_box_points(1.2, 16.0, -1.0, 2.0, 4.6, 1.6, n=120)
        points = np.vstack([ground, car_pts])

        b_front = _project_box2d(car_pts[:, :3], calib.cameras["CAM_FRONT"])
        # Same car partially also projected into CAM_FRONT_RIGHT
        c_front = calib.cameras["CAM_FRONT"]
        c_fr = calib.cameras["CAM_FRONT_RIGHT"]
        # Rotate slightly right so CAM_FRONT_RIGHT sees it cleanly: just duplicate cluster via shared indices test
        dets_by_cam = {
            "CAM_FRONT": [
                Det2D(cls_type="car", box2d=b_front, confidence=0.88, branch="seg"),
                # Tiny wrong 2D box high in the sky -> should fail 2D-3D consistency gate
                Det2D(cls_type="car", box2d=(100.0, 20.0, 150.0, 50.0), confidence=0.90, branch="seg"),
            ]
        }
        preds = pipe.process(0, points, calib, dets_by_cam)
        car_preds = [p for p in preds if p.cls_type == "car"]
        self.assertEqual(len(car_preds), 1)
        self.assertIn("lqs_flag", car_preds[0].attributes)
        self.assertNotIn("track_id", car_preds[0].attributes)

    def test_rider_bike_coupling_keeps_parked_bike(self) -> None:
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        calib = _make_synthetic_calib()
        ground = _sample_ground_plane()
        # Bike + seated rider at x=0, y=12; parked empty bike at x=3, y=14
        bike1 = _sample_box_points(0.0, 12.0, -1.25, 0.7, 1.8, 1.1, n=40)
        rider1 = _sample_box_points(0.0, 12.0, -0.55, 0.6, 0.6, 0.9, n=40)
        parked_bike = _sample_box_points(3.5, 14.0, -1.25, 0.7, 1.8, 1.1, n=40)
        points = np.vstack([ground, bike1, rider1, parked_bike])

        cam = calib.cameras["CAM_FRONT"]
        dets = [
            Det2D(cls_type="bicycle", box2d=_project_box2d(bike1[:, :3], cam), confidence=0.85),
            Det2D(cls_type="pedestrian", box2d=_project_box2d(rider1[:, :3], cam), confidence=0.85),
            Det2D(cls_type="bicycle", box2d=_project_box2d(parked_bike[:, :3], cam), confidence=0.85),
        ]
        preds = pipe.process(0, points, calib, {"CAM_FRONT": dets})
        bicycles = [p for p in preds if p.cls_type == "bicycle"]
        peds = [p for p in preds if p.cls_type == "pedestrian"]
        # Rider absorbed into bike1; parked bike preserved -> 2 bicycles, 0 standalone pedestrians
        self.assertEqual(len(bicycles), 2)
        self.assertEqual(len(peds), 0)

    def test_zero_gt_leakage_source_guard(self) -> None:
        for fname in ("nuscenes_pipeline.py", "nuscenes_detector2d.py", "nuscenes_tracker.py"):
            src = (PROJECT_ROOT / "app" / "modules" / "lidar_3d" / fname).read_text(encoding="utf-8")
            self.assertNotIn("load_gt", src, f"GT leak detected in {fname}")
            self.assertNotIn("sample_annotation", src, f"GT table reference detected in {fname}")
            self.assertNotIn("gt_path", src, f"gt_path reference detected in {fname}")

    def test_strict_non_overlap_eliminates_stacked_vehicles_and_inside_ped(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import (
            FrameCandidate3D,
            apply_strict_non_overlap_nms,
            bev_oriented_overlap,
        )

        cfg = NuScenesPipelineConfig()
        cands = [
            # Strong car prediction
            FrameCandidate3D("car", np.array([2.0, 15.0, -1.0, 4.6, 1.9, 1.6, 1.57]), 0.88, 0.82, 0.65, 50, 0, "l_shape", "GREEN", "A_vehicle_lshape", "CAM_FRONT"),
            # Stacked overlapping car (~30% shifted overlap -> IoS >= 0.22)
            FrameCandidate3D("car", np.array([2.5, 16.2, -1.0, 4.6, 1.9, 1.6, 1.57]), 0.71, 0.68, 0.55, 35, 0, "l_shape", "GREEN", "A_vehicle_lshape", "CAM_FRONT"),
            # Cross-class truck overlapping same car
            FrameCandidate3D("truck", np.array([2.2, 15.5, -0.7, 6.4, 2.3, 2.5, 1.57]), 0.60, 0.58, 0.50, 30, 0, "l_shape", "YELLOW", "A_vehicle_lshape", "CAM_FRONT"),
            # Pedestrian sitting inside the car box -> suppressed
            FrameCandidate3D("pedestrian", np.array([2.1, 15.2, -0.9, 0.75, 0.68, 1.75, 0.0]), 0.70, 0.66, 0.45, 12, 4, "pose", "YELLOW", "B_pose_guided", "CAM_FRONT"),
            # Pedestrian standing next to the car (outside OBB) -> preserved
            FrameCandidate3D("pedestrian", np.array([4.3, 15.2, -0.9, 0.75, 0.68, 1.75, 0.0]), 0.70, 0.66, 0.55, 18, 8, "pose", "GREEN", "B_pose_guided", "CAM_FRONT"),
        ]
        kept, _ = apply_strict_non_overlap_nms(cands, config=cfg)
        self.assertEqual([k.cls_type for k in kept], ["car", "pedestrian"])
        self.assertAlmostEqual(float(kept[1].box7[0]), 4.3, places=2)
        iou, ios = bev_oriented_overlap(kept[0].box7, kept[1].box7)
        self.assertEqual(iou, 0.0)
        self.assertEqual(ios, 0.0)

    def test_stationary_car_yaw_locked_across_frames(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker
        from app.modules.lidar_3d.nuscenes_profile import wrap_angle

        cfg = NuScenesPipelineConfig()
        tracker = NuScenesGlobalTracker(cfg)
        true_yaw_g = 0.85
        frames_in = []
        # 4 frames where ego drives straight along +Y_global while parked car sits at (5, 20, -1) global
        yaws_g = [true_yaw_g, true_yaw_g + math.radians(75.0), true_yaw_g + math.pi, true_yaw_g - 0.04]
        pts_counts = [80, 12, 18, 90]
        for fidx in range(4):
            ego_y_g = float(fidx) * 2.5
            T_l2g = make_T(np.eye(3, dtype=np.float64), [0.0, ego_y_g, 0.0])
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = T_l2g
            cal.timestamp = (fidx + 1) * 500_000
            cy_l = 20.0 - ego_y_g
            cand = FrameCandidate3D(
                cls_type="car",
                box7=np.array([5.0, cy_l, -1.0, 4.6, 1.95, 1.65, wrap_angle(yaws_g[fidx])]),
                score2d=0.85,
                fused_conf=0.80,
                reproj_iou=0.65 if pts_counts[fidx] > 20 else 0.35,
                num_pts=pts_counts[fidx],
                valid_kpts=0,
                yaw_source="l_shape",
                flag_color="GREEN",
                branch_attr="A_vehicle_lshape",
                camera="CAM_FRONT",
            )
            frames_in.append((fidx, cal, [cand]))

        out = tracker.refine_sequence(frames_in)
        self.assertEqual(len(out), 4)
        tids = {out[f][0].track_id for f in range(4)}
        self.assertEqual(len(tids), 1)
        for f in range(4):
            pred_yaw = out[f][0].cuboid_points[5]
            diff_deg = abs(math.degrees(wrap_angle(pred_yaw - true_yaw_g)))
            self.assertLess(diff_deg, 5.0)

    def test_moving_car_rts_smooth_and_gap_interpolation(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker
        from app.modules.lidar_3d.nuscenes_profile import wrap_angle

        cfg = NuScenesPipelineConfig()
        tracker = NuScenesGlobalTracker(cfg)
        frames_in = []
        # Car moving steadily along +Y at 4 m/s (2m per 0.5s frame); frame 2 dropped (occlusion)
        for fidx in range(4):
            T_l2g = np.eye(4, dtype=np.float64)
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = T_l2g
            cal.timestamp = (fidx + 1) * 500_000
            if fidx == 2:
                frames_in.append((fidx, cal, []))
                continue
            cand = FrameCandidate3D(
                cls_type="car",
                box7=np.array([3.0, 10.0 + 2.0 * fidx, -1.0, 4.6, 1.95, 1.65, math.pi / 2.0]),
                score2d=0.86,
                fused_conf=0.82,
                reproj_iou=0.70,
                num_pts=70,
                valid_kpts=0,
                yaw_source="l_shape",
                flag_color="GREEN",
                branch_attr="A_vehicle_lshape",
                camera="CAM_FRONT",
            )
            frames_in.append((fidx, cal, [cand]))

        out = tracker.refine_sequence(frames_in)
        self.assertEqual(len(out[2]), 1)
        self.assertFalse(out[2][0].occluded)
        self.assertEqual(out[2][0].attributes["lqs_flag"], "REVIEW")
        self.assertEqual(out[2][0].track_id, out[0][0].track_id)
        self.assertAlmostEqual(out[2][0].cuboid_points[1], 14.0, delta=0.6)
        self.assertLess(abs(math.degrees(wrap_angle(out[2][0].cuboid_points[5] - math.pi / 2.0))), 8.0)

    def test_merger_does_not_falsely_drop_3d_cuboid_tracks(self) -> None:
        from app.core.enums import MergeMode, ShapeType
        from app.core.ir import CanonicalTrack, TrackedKeyframe
        from app.cvat.merger import AnnotationMerger
        from app.cvat.task_service import CVATLabelInfo, TaskMetadata

        meta = TaskMetadata(
            task_id=56,
            task_name="nuScenes 3D",
            data_type="3d_pointcloud",
            total_frames=2,
            active_frames=[0, 1],
            labels=[CVATLabelInfo(id=1, name="car", type="cuboid")],
        )
        # Distinct 3D car at y=22.0 should NOT be dropped even though 2D slice overlaps;
        # Duplicate 3D car at y=10.0 SHOULD be skipped via 3D BEV IoU check.
        t_distinct = CanonicalTrack(
            track_key="pf3d_1",
            label="car",
            keyframes=[TrackedKeyframe(frame=0, shape_type=ShapeType.CUBOID, points=[1.0, 22.0, -1.0, 0.0, 0.0, 1.5, 4.6, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0])],
            attributes={},
        )
        t_dup = CanonicalTrack(
            track_key="pf3d_2",
            label="car",
            keyframes=[TrackedKeyframe(frame=0, shape_type=ShapeType.CUBOID, points=[1.0, 10.0, -1.0, 0.0, 0.0, 1.5, 4.6, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0])],
            attributes={},
        )
        existing = {
            "shapes": [{"id": 99, "type": "cuboid", "frame": 0, "label_id": 1, "source": "manual", "points": [1.0, 10.0, -1.0, 0.0, 0.0, 1.5, 4.6, 1.9, 1.6, 0, 0, 0, 0, 0, 0, 0]}],
            "tracks": [],
            "tags": [],
        }
        merger = AnnotationMerger()
        _, tracks, _, report = merger.validate_and_build_candidates([t_distinct, t_dup], meta)
        final_s, final_t, final_g, _del, rep = merger.apply_merge_strategy(
            [], tracks, [], existing, MergeMode.SAFE_APPEND, report=report
        )
        self.assertEqual(len(final_t), 1)
        self.assertAlmostEqual(float(final_t[0]["shapes"][0]["points"][1]), 22.0, places=2)
        self.assertEqual(rep.duplicate_skipped, 1)

    def test_predict_sequence_reports_progress_per_frame(self) -> None:
        from unittest.mock import MagicMock, patch
        from app.backends.local_models import LocalModelManager
        from app.config.settings import load_settings
        from app.core.enums import BackendType, DataType
        from app.cvat.task_service import CVATLabelInfo, TaskMetadata
        from app.modules.lidar_3d.adapter import Lidar3DDetectionAdapter

        adapter = Lidar3DDetectionAdapter()
        settings = load_settings(root_dir=PROJECT_ROOT)
        local_models = LocalModelManager(settings=settings)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            frames = []
            for fidx in range(3):
                p = tmp_dir / f"frame_{fidx:03d}.bin"
                np.zeros((20, 4), dtype=np.float32).tofile(p)
                frames.append((fidx, p))

            meta = TaskMetadata(
                task_id=56,
                task_name="nuScenes 3D test",
                data_type=DataType.POINTCLOUD_3D,
                total_frames=3,
                active_frames=[0, 1, 2],
                labels=[CVATLabelInfo(id=1, name="car", type="cuboid")],
            )
            events: list[tuple[str, int]] = []
            mock_det = MagicMock()
            mock_det.detect_image.return_value = []
            mock_pipe = MagicMock()
            mock_pipe.config = NuScenesPipelineConfig()
            mock_pipe.extract_frame_candidates.return_value = []

            def fake_refine(records):
                events.append(("refine", len(records)))
                return {f: [] for f, _c, _d in records}

            with patch.object(adapter, "_build_nuscenes_pipeline", return_value=(mock_det, mock_pipe)), patch.object(
                adapter, "_collect_nuscenes_camera_images", return_value={"CAM_FRONT": np.zeros((10, 10, 3), dtype=np.uint8)}
            ), patch.object(
                adapter, "_load_nuscenes_frame_calib", return_value=_make_synthetic_calib()
            ), patch(
                "app.modules.lidar_3d.adapter.load_pointcloud_and_calib",
                return_value=(np.zeros((20, 4), dtype=np.float32), {}),
            ), patch(
                "app.modules.lidar_3d.adapter.NuScenesGlobalTracker.refine_sequence",
                side_effect=fake_refine,
            ):
                adapter.predict_sequence(
                    frames,
                    meta,
                    {"sensor_profile": "nuscenes", "output_mode": "tracks"},
                    BackendType.LOCAL,
                    local_models,
                    on_frame_complete=lambda fidx, _recs: events.append(("frame", fidx)),
                )

            self.assertEqual(events, [("frame", 0), ("frame", 1), ("frame", 2), ("refine", 3)])

    def test_prepare_preserves_existing_manifest_task_id(self) -> None:
        mini_dir = PROJECT_ROOT / "datasets" / "nuscenes" / "v1.0-mini"
        if not mini_dir.is_dir():
            self.skipTest("nuScenes v1.0-mini not downloaded.")
        from scripts.nuscenes_prepare_cvat_task import prepare_scene

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "nuscenes_cvat"
            scene_dir = out_dir / "scene-0061"
            scene_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = scene_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps({"task_id": 56, "job_ids": [49], "task_name": "Keep Me", "run_job_id": "run_xyz"}),
                encoding="utf-8",
            )
            m = prepare_scene(
                dataroot=PROJECT_ROOT / "datasets" / "nuscenes",
                version="v1.0-mini",
                scene_name="scene-0061",
                max_samples=1,
                out_dir=out_dir,
                create_task=False,
                task_name="Ignored Name",
            )
            self.assertEqual(m["task_id"], 56)
            self.assertEqual(m["job_ids"], [49])
            self.assertEqual(m["run_job_id"], "run_xyz")

    def test_close_range_truncated_truck_merges_across_cameras_via_global_component(self) -> None:
        calib = _make_synthetic_calib()
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        ground = _sample_ground_plane(1200)
        # 10.2m truck along Y straddling CAM_FRONT and CAM_FRONT_RIGHT/LEFT close to sensor
        truck_pts = _sample_box_points(1.8, 7.0, -0.1, 2.7, 10.2, 3.4, n=1200)
        points = np.vstack([ground, truck_pts])

        c_front = calib.cameras["CAM_FRONT"]
        c_fr = calib.cameras["CAM_FRONT_RIGHT"]
        dets_by_cam = {
            "CAM_FRONT": [
                # Front nose truncated near border of CAM_FRONT
                Det2D(cls_type="truck", box2d=(4.0, 120.0, 420.0, 780.0), confidence=0.65, branch="seg"),
            ],
            "CAM_FRONT_RIGHT": [
                # Side section truncated on opposite border & misclassified by open_vocab
                Det2D(cls_type="bus", box2d=(1180.0, 100.0, 1598.0, 820.0), confidence=0.35, branch="seg"),
                Det2D(cls_type="trailer", box2d=(1150.0, 90.0, 1599.0, 840.0), confidence=0.92, branch="open_vocab"),
            ],
        }
        # Project real slices inside those boxes; override truck_pts so both cameras see parts of it cleanly:
        # Actually use real projected halves inside the exact CAM_FRONT & CAM_FRONT_RIGHT windows:
        p2f = _project_box2d(truck_pts[truck_pts[:, 1] >= 6.5, :3], c_front)
        p2r = _project_box2d(truck_pts[truck_pts[:, 1] <= 7.5, :3], c_fr)
        dets_by_cam["CAM_FRONT"][0].box2d = (2.0, max(5.0, p2f[1]), min(1590.0, p2f[2]), min(890.0, p2f[3]))
        dets_by_cam["CAM_FRONT_RIGHT"][0].box2d = (max(10.0, p2r[0]), max(5.0, p2r[1]), 1598.0, min(890.0, p2r[3]))
        dets_by_cam["CAM_FRONT_RIGHT"][1].box2d = dets_by_cam["CAM_FRONT_RIGHT"][0].box2d

        cands = pipe.extract_frame_candidates(points, calib, dets_by_cam)
        veh_cands = [c for c in cands if c.cls_type in ("truck", "bus", "trailer", "car")]
        self.assertEqual(len(veh_cands), 1)
        self.assertEqual(veh_cands[0].cls_type, "truck")
        self.assertGreaterEqual(float(veh_cands[0].box7[3]), 8.5)

    def test_lidar_first_dense_truck_covers_full_cab_and_detaches_pedestrian(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker

        calib = _make_synthetic_calib(location="singapore-onenorth", ego_forward_xy=(0.0, 1.0))
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        ground = _sample_ground_plane(1200)

        # 10.0m x 2.8m x 3.4m truck along Y with realistic 1/r^2 density skew:
        # 800 pts on close cargo box (y in [2.0, 9.5]) + 60 pts on front cab (y in [9.5, 12.0])
        rng = np.random.default_rng(101)
        rear_cargo = _sample_box_points(-4.2, 5.75, 0.0, 2.75, 7.5, 3.4, n=800)
        front_cab = np.column_stack(
            [
                rng.uniform(-5.5, -2.9, size=60),
                rng.uniform(9.5, 12.0, size=60),
                rng.uniform(-1.7, 1.2, size=60),
                np.ones(60),
            ]
        ).astype(np.float32)
        # Standing pedestrian touching right flank within ~0.5m
        side_ped = _sample_box_points(-2.35, 7.5, -0.9, 0.55, 0.55, 1.75, n=35)
        points = np.vstack([ground, rear_cargo, front_cab, side_ped])

        c_front = calib.cameras["CAM_FRONT"]
        p2_cab = _project_box2d(front_cab[:, :3], c_front)
        p2_ped = _project_box2d(side_ped[:, :3], c_front)
        dets_by_cam = {
            "CAM_FRONT": [
                Det2D(
                    cls_type="truck",
                    box2d=(max(0.0, p2_cab[0]), max(0.0, p2_cab[1]), min(1599.0, p2_cab[2]), min(899.0, p2_cab[3])),
                    confidence=0.65,
                    branch="seg",
                ),
                Det2D(
                    cls_type="trailer",
                    box2d=(max(0.0, p2_cab[0]), max(0.0, p2_cab[1]), min(1599.0, p2_cab[2]), min(899.0, p2_cab[3])),
                    confidence=0.90,
                    branch="open_vocab",
                ),
                Det2D(cls_type="pedestrian", box2d=p2_ped, confidence=0.72, branch="seg"),
            ]
        }

        cands = pipe.extract_frame_candidates(points, calib, dets_by_cam)
        veh_cands = [c for c in cands if c.cls_type in ("truck", "bus", "trailer", "car")]
        self.assertEqual(len(veh_cands), 1)
        self.assertEqual(veh_cands[0].cls_type, "truck")
        self.assertGreaterEqual(float(veh_cands[0].box7[3]), 9.0)
        self.assertLessEqual(float(veh_cands[0].box7[4]), 3.35)

        # Also verify tracker length & stationarity lock when F0 has a partial rear scan (l=6.5m)
        tracker = NuScenesGlobalTracker(NuScenesPipelineConfig())
        seq_frames = []
        lengths = [6.5, 9.7, 9.9, 9.8]
        counts = [120, 900, 1400, 1100]
        centers_y = [5.2, 7.0, 7.0, 7.05]
        for fidx in range(4):
            cal_f = _make_synthetic_calib(location="singapore-onenorth", ego_forward_xy=(0.0, 1.0))
            cal_f.T_lidar_to_global = np.eye(4, dtype=np.float64)
            cal_f.timestamp = (fidx + 1) * 500_000
            cand_f = FrameCandidate3D(
                cls_type="truck",
                box7=np.array([-4.2, centers_y[fidx], 0.0, lengths[fidx], 2.85, 3.4, math.pi / 2.0]),
                score2d=0.75,
                fused_conf=0.75,
                reproj_iou=0.80 if fidx == 0 else 0.55,
                num_pts=counts[fidx],
                valid_kpts=0,
                yaw_source="lidar_first_lshape",
                flag_color="GREEN",
                branch_attr="A_vehicle_lshape",
                camera="CAM_FRONT",
            )
            seq_frames.append((fidx, cal_f, [cand_f]))

        seq_out = tracker.refine_sequence(seq_frames)
        for fidx in range(4):
            self.assertEqual(len(seq_out[fidx]), 1)
            self.assertGreaterEqual(float(seq_out[fidx][0].cuboid_points[6]), 9.2)
            self.assertAlmostEqual(float(seq_out[fidx][0].cuboid_points[1]), 7.0, delta=0.15)

    def test_uncalibrated_multicam_1080p_task_falls_back_to_360_lidar_only(self) -> None:
        import cv2
        from app.modules.lidar_3d.pose_frustum_runner import PoseFrustum3DEngine

        ground = _sample_ground_plane(1600)
        # Car at (3, 12), Bus at (-3, -28), plus ego hood noise within r < 2.2m
        rng = np.random.default_rng(77)
        x_g = rng.uniform(-12.0, 12.0, size=1200)
        y_g = rng.uniform(-38.0, 22.0, size=1200)
        z_g = np.full(1200, -1.73) + rng.normal(0.0, 0.02, size=1200)
        ground = np.column_stack([x_g, y_g, z_g, np.ones(1200)]).astype(np.float32)

        car_pts = _sample_box_points(3.0, 12.0, -0.95, 1.9, 4.6, 1.55, n=120)
        bus_pts = _sample_box_points(-3.0, -28.0, -0.2, 2.7, 12.0, 3.1, n=800)
        ego_noise = _sample_box_points(0.0, 1.0, -0.9, 0.7, 0.7, 1.6, n=45)
        pts = np.vstack([ground, car_pts, bus_pts, ego_noise])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pc_path = tmp_dir / "frame_000001.pcd"
            header = (
                "# .PCD v0.7 - Point Cloud Data file format\n"
                "VERSION 0.7\n"
                "FIELDS x y z intensity\n"
                "SIZE 4 4 4 4\n"
                "TYPE F F F F\n"
                "COUNT 1 1 1 1\n"
                f"WIDTH {len(pts)}\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                f"POINTS {len(pts)}\n"
                "DATA binary\n"
            ).encode("ascii")
            pc_path.write_bytes(header + np.ascontiguousarray(pts, dtype=np.float32).tobytes())

            blank_1080 = np.zeros((1020, 1920, 3), dtype=np.uint8)
            cv2.imwrite(str(tmp_dir / "frame_000001_context.jpg"), blank_1080)
            cv2.imwrite(str(tmp_dir / "frame_000001_context_cam01.jpg"), blank_1080)
            cv2.imwrite(str(tmp_dir / "frame_000001_context_cam03.jpg"), blank_1080)

            eng = PoseFrustum3DEngine(
                project_root=PROJECT_ROOT,
                seg_weights=PROJECT_ROOT / "weights" / "yolov8s-seg.pt",
                pose_weights=PROJECT_ROOT / "weights" / "yolov8s-pose.pt",
                confidence=0.30,
            )
            preds = eng.predict_pointcloud(0, pc_path, mode="auto")
            self.assertGreaterEqual(len(preds), 2)
            self.assertTrue(all(p.track_id == 0 for p in preds))
            for p in preds:
                self.assertGreaterEqual(math.hypot(p.cuboid_points[0], p.cuboid_points[1]), 2.2)

            has_car = any(
                p.cls_type in ("Car", "Van") and math.hypot(p.cuboid_points[0] - 3.0, p.cuboid_points[1] - 12.0) < 1.5
                for p in preds
            )
            has_bus = any(
                p.cls_type == "Bus"
                and math.hypot(p.cuboid_points[0] - (-3.0), p.cuboid_points[1] - (-28.0)) < 1.5
                and p.cuboid_points[6] >= 9.0
                for p in preds
            )
            self.assertTrue(has_car, f"Expected Car near (3,12), got {[(p.cls_type, p.cuboid_points[:2], p.cuboid_points[6]) for p in preds]}")
            self.assertTrue(has_bus, f"Expected Bus near (-3,-28), got {[(p.cls_type, p.cuboid_points[:2], p.cuboid_points[6]) for p in preds]}")

    def test_lidar_only_front_rear_disambiguation_without_calibration(self) -> None:
        from app.modules.lidar_3d.pose_frustum_runner import ensure_pose_frustum_on_path, lidar_only_cuboids

        ensure_pose_frustum_on_path(PROJECT_ROOT)
        rng = np.random.default_rng(2026)

        def _make_sedan(cx: float, cy: float, facing_sign: float) -> np.ndarray:
            """Create a 4.5m x 1.85m sedan along Y with low front hood (+facing_sign) and high rear roof."""
            # Front hood (1.5m, low z=0.80m) + cabin/roof (2.0m, z=1.45m) + rear trunk (1.0m, z=1.18m)
            gz = -1.73
            hood = np.column_stack([
                rng.uniform(cx - 0.9, cx + 0.9, 100),
                rng.uniform(cy + facing_sign * 0.75, cy + facing_sign * 2.25, 100) if facing_sign > 0 else rng.uniform(cy - 2.25, cy - 0.75, 100),
                rng.uniform(gz + 0.25, gz + 0.82, 100),
                np.ones(100),
            ])
            cabin = np.column_stack([
                rng.uniform(cx - 0.9, cx + 0.9, 140),
                rng.uniform(cy - 1.25, cy + 0.75, 140) if facing_sign > 0 else rng.uniform(cy - 0.75, cy + 1.25, 140),
                rng.uniform(gz + 0.25, gz + 1.48, 140),
                np.ones(140),
            ])
            trunk = np.column_stack([
                rng.uniform(cx - 0.9, cx + 0.9, 90),
                rng.uniform(cy - 2.25, cy - 1.25, 90) if facing_sign > 0 else rng.uniform(cy + 1.25, cy + 2.25, 90),
                rng.uniform(gz + 0.25, gz + 1.18, 90),
                np.ones(90),
            ])
            return np.vstack([hood, cabin, trunk]).astype(np.float32)

        x_g = rng.uniform(-16.0, 12.0, size=1400)
        y_g = rng.uniform(-25.0, 5.0, size=1400)
        z_g = np.full(1400, -1.73) + rng.normal(0.0, 0.02, size=1400)
        ground = np.column_stack([x_g, y_g, z_g, np.ones(1400)]).astype(np.float32)

        # Car 1: dense sedan facing -Y at (2.5, -10.0)
        car_neg = _make_sedan(2.5, -10.0, facing_sign=-1.0)
        # Car 2: symmetric/partial box in adjacent same lane at (-0.5, -9.0) -> inherits -Y via Stage 2
        car_ambig = _sample_box_points(-0.5, -9.0, -1.0, 1.85, 3.8, 1.42, n=120)
        # Car 3: oncoming dense sedan facing +Y in far opposite lane at (-10.0, -12.0)
        car_pos = _make_sedan(-10.0, -12.0, facing_sign=+1.0)

        pts = np.vstack([ground, car_neg, car_ambig, car_pos])
        preds = lidar_only_cuboids(pts, sensor_height=1.73, confidence=0.30)

        def _find(tx: float, ty: float):
            cands = [p for p in preds if math.hypot(p.cuboid_points[0] - tx, p.cuboid_points[1] - ty) < 1.8]
            self.assertTrue(cands, f"Missing car near ({tx},{ty}); got {[(p.cls_type, p.cuboid_points[:2], p.cuboid_points[5]) for p in preds]}")
            return cands[0]

        p_neg = _find(2.5, -10.0)
        p_amb = _find(-0.5, -9.0)
        p_pos = _find(-10.0, -12.0)

        self.assertLess(math.sin(p_neg.cuboid_points[5]), -0.8, f"Expected -Y heading for (2.5,-10), got yaw={math.degrees(p_neg.cuboid_points[5]):.1f}°")
        self.assertLess(math.sin(p_amb.cuboid_points[5]), -0.8, f"Expected -Y heading via neighbor consensus for (-0.5,-9), got yaw={math.degrees(p_amb.cuboid_points[5]):.1f}°")
        self.assertGreater(math.sin(p_pos.cuboid_points[5]), 0.8, f"Expected +Y heading for oncoming (-10,-12), got yaw={math.degrees(p_pos.cuboid_points[5]):.1f}°")

    def test_sparse_vehicles_dropped_by_min_vehicle_points(self) -> None:
        from app.modules.lidar_3d.pose_frustum_runner import ensure_pose_frustum_on_path, lidar_only_cuboids

        ensure_pose_frustum_on_path(PROJECT_ROOT)
        rng = np.random.default_rng(314)
        x_g = rng.uniform(-15.0, 15.0, size=1200)
        y_g = rng.uniform(-30.0, 30.0, size=1200)
        z_g = np.full(1200, -1.73) + rng.normal(0.0, 0.02, size=1200)
        ground = np.column_stack([x_g, y_g, z_g, np.ones(1200)]).astype(np.float32)

        # Dense car (140 pts) kept; sparse car (22 pts) dropped when min_vehicle_pts=50
        dense_car = _sample_box_points(3.0, 10.0, -1.0, 1.9, 4.4, 1.5, n=140)
        sparse_car = _sample_box_points(-6.0, 18.0, -1.0, 1.8, 3.6, 1.45, n=22)
        pts = np.vstack([ground, dense_car, sparse_car])

        preds = lidar_only_cuboids(pts, sensor_height=1.73, confidence=0.30, min_vehicle_pts=50)
        cars = [p for p in preds if p.cls_type in ("Car", "Van")]
        self.assertEqual(len(cars), 1)
        self.assertLess(math.hypot(cars[0].cuboid_points[0] - 3.0, cars[0].cuboid_points[1] - 10.0), 1.5)

        # Also check nuScenes pipeline respects config.min_vehicle_pts
        calib = _make_synthetic_calib()
        cfg = NuScenesPipelineConfig()
        cfg.min_vehicle_pts = 50
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
        sparse_nusc = _sample_box_points(1.2, 16.0, -1.0, 2.0, 4.6, 1.6, n=18)
        pts_nusc = np.vstack([_sample_ground_plane(), sparse_nusc])
        det_box = _project_box2d(sparse_nusc[:, :3], calib.cameras["CAM_FRONT"])
        cands = pipe.extract_frame_candidates(
            pts_nusc,
            calib,
            {"CAM_FRONT": [Det2D(cls_type="car", box2d=det_box, confidence=0.90, branch="seg")]},
        )
        self.assertEqual([c for c in cands if c.cls_type == "car"], [])


if __name__ == "__main__":
    unittest.main()
