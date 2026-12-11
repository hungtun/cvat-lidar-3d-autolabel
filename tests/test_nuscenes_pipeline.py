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

    def test_lane_margin_keeps_the_next_lane_going_our_way(self) -> None:
        yaw_fwd = math.pi / 2.0
        for location, x in (("boston-seaport", -3.0), ("singapore-onenorth", 3.0)):
            cal = _make_synthetic_calib(location=location, ego_forward_xy=(0.0, 1.0))
            pts = _sample_box_points(x, 15.0, -1.0, 1.9, 4.6, 1.6, n=60)[:, :3]
            old = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
            new = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig(lane_same_dir_margin_m=4.0))
            # 3 m to the oncoming side: the old split calls it oncoming, a 4 m margin keeps it going our way.
            self.assertAlmostEqual(old._disambiguate_heading_ego_frame(yaw_fwd, np.array([x, 15.0]), pts, cal),
                                   -math.pi / 2.0, places=2)
            self.assertAlmostEqual(new._disambiguate_heading_ego_frame(yaw_fwd, np.array([x, 15.0]), pts, cal),
                                   math.pi / 2.0, places=2)
            # Further out it is oncoming either way.
            far = np.array([2.0 * x, 15.0])
            self.assertAlmostEqual(new._disambiguate_heading_ego_frame(yaw_fwd, far, pts, cal), -math.pi / 2.0, places=2)

    def test_cross_street_car_faces_the_sensor_when_asked(self) -> None:
        cal = _make_synthetic_calib(location="boston-seaport", ego_forward_xy=(0.0, 1.0))
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig(cross_heading_rule="face_sensor"))
        for x, y in ((12.0, 3.0), (-12.0, 3.0), (10.0, -4.0)):
            pts = _sample_box_points(x, y, -1.0, 4.6, 1.9, 1.6, n=60)[:, :3]
            for yaw in (0.0, math.pi):   # across the ego's axis, either way round
                out = pipe._disambiguate_heading_ego_frame(yaw, np.array([x, y]), pts, cal)
                self.assertLess(math.cos(out) * x, 0.0)   # the front points back towards x = 0

    def test_articulated_truck_splits_into_tractor_and_trailer(self) -> None:
        cfg = NuScenesPipelineConfig(articulated_min_len_m=8.0)
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
        # One 11.3 m box over a tractor and the front of its trailer, heading +y: the front end is y = -4.65.
        box7 = np.array([-3.25, -10.3, -0.23, 11.3, 2.28, 3.72, math.pi / 2.0])
        pts = _sample_box_points(-3.25, -10.3, -0.23, 2.28, 11.3, 3.72, n=200)[:, :3]
        truck, trailer, n_truck, n_trailer = pipe._split_articulated(box7, pts)
        truck_l, trailer_l = cfg.class_priors["truck"][0], cfg.class_priors["trailer"][0]
        self.assertAlmostEqual(truck[3], truck_l)
        self.assertAlmostEqual(truck[1] + 0.5 * truck_l, -4.65, places=6)          # same front
        self.assertAlmostEqual(trailer[3], trailer_l)
        # The trailer's nose sits 1.9 m over the tractor's rear.
        self.assertAlmostEqual(trailer[1] + 0.5 * trailer_l, -4.65 - truck_l + 1.9, places=6)
        self.assertAlmostEqual(trailer[2] - 0.5 * trailer[5], box7[2] - 0.5 * box7[5], places=6)   # same ground
        self.assertGreater(n_truck, 0)
        self.assertGreater(n_trailer, 0)

    def test_free_space_behind_a_long_rigid_truck_is_seen(self) -> None:
        cfg = NuScenesPipelineConfig(articulated_min_len_m=8.0)
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
        # A 9.8 m rigid truck parked at x = -4, heading +y (front at y = 10.9); bottom at z = -2.0.
        box7 = np.array([-4.0, 6.0, -0.3, 9.8, 2.9, 3.4, math.pi / 2.0])
        cluster = _sample_box_points(-4.0, 6.0, -0.3, 2.9, 9.8, 3.4, n=400)[:, :3]
        _truck, trailer, _nt, _ntr = pipe._split_articulated(box7, cluster)
        # A wall 12 m to the left, seen past the truck's rear through where the 14 m trailer would stand.
        ys, zs = np.meshgrid(np.linspace(-6.0, 0.0, 30), np.linspace(-0.5, 0.5, 5))
        wall = np.stack([np.full(ys.size, -12.0), ys.ravel(), zs.ravel()], axis=1)
        seen = pipe._rays_through_trailer_space(trailer, box7, cluster, np.vstack([cluster, wall]))
        self.assertGreater(seen, 40)
        # Nothing beyond: no ray tells the space is empty (a real trailer hidden behind its tractor looks like this).
        self.assertEqual(pipe._rays_through_trailer_space(trailer, box7, cluster, cluster), 0)

    def test_hitched_truck_and_trailer_survive_overlap_removal(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, apply_strict_non_overlap_nms, hitched_pair
        from app.modules.lidar_3d.sequence_postprocess import boxes_conflict

        truck = np.array([-3.4, -7.9, -0.2, 6.42, 2.3, 3.7, math.pi / 2.0])
        trailer = np.array([-3.3, -16.2, -0.1, 14.0, 2.33, 3.9, math.pi / 2.0 + 0.03])
        self.assertTrue(hitched_pair("truck", truck, "trailer", trailer))
        self.assertFalse(boxes_conflict("truck", truck, "trailer", trailer))
        self.assertFalse(hitched_pair("truck", truck, "truck", trailer))           # two trucks: still a clash
        beside = trailer.copy(); beside[0] += 1.5
        self.assertFalse(hitched_pair("truck", truck, "trailer", beside))          # side by side, not hitched
        inside = trailer.copy(); inside[1] = -9.0
        self.assertFalse(hitched_pair("truck", truck, "trailer", inside))          # one on top of the other

        def cand(cls, box, conf):
            return FrameCandidate3D(cls_type=cls, box7=box, score2d=conf, fused_conf=conf, reproj_iou=0.6,
                                    num_pts=300, valid_kpts=0, yaw_source="l_shape", flag_color="GREEN",
                                    branch_attr="A_vehicle_lshape", camera="CAM_BACK")
        kept, _ = apply_strict_non_overlap_nms([cand("truck", truck, 0.8), cand("trailer", trailer, 0.7)],
                                               config=NuScenesPipelineConfig())
        self.assertEqual(sorted(c.cls_type for c in kept), ["trailer", "truck"])

    def test_wall_over_cluster_tells_a_facade_from_a_car(self) -> None:
        from app.modules.lidar_3d.nuscenes_pipeline import _wall_over_cluster

        roof = -1.0 + 0.85
        car = _sample_box_points(-24.0, 0.0, -1.0, 3.8, 1.6, 1.7, n=20)[:, :3]
        # A wall 1 m behind the car (a car parked against a building): nothing straight over the car's points.
        wall_behind = np.array([[-27.0, y, z] for y in np.linspace(-2, 2, 15) for z in np.linspace(-1.5, 4.0, 12)])
        self.assertEqual(_wall_over_cluster(car, np.vstack([car, wall_behind]), roof, gap_m=0.6), 0)
        # Points of a facade seen through a shop window: the wall carries on straight above them.
        foot = np.array([[-24.5, y, -0.8] for y in np.linspace(-1.5, 1.5, 9)])
        facade = np.array([[-24.5, y, z] for y in np.linspace(-1.5, 1.5, 9) for z in np.linspace(-0.8, 4.0, 10)])
        self.assertEqual(_wall_over_cluster(foot, facade, roof, gap_m=0.6), 9)
        # A tree canopy 3 m over a car: the points over the roof count; overhead_ratio decides with the others.
        self.assertEqual(_wall_over_cluster(car, car, roof, gap_m=0.6), 0)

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

    def test_bus_track_takes_the_length_the_camera_checked(self) -> None:
        # A parked shuttle bus: three frames the camera could check (7.4 m), three where its 2D box is cut by the
        # image edge and the fitter kept the prior floor (9.8 m). The camera-checked length wins when asked.
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker

        def frames() -> list:
            out = []
            for fidx in range(6):
                cal = _make_synthetic_calib()
                cal.T_lidar_to_global = np.eye(4, dtype=np.float64)
                cal.timestamp = (fidx + 1) * 500_000
                checked = fidx < 3
                cand = FrameCandidate3D(
                    cls_type="bus",
                    box7=np.array([0.0, 16.0, -0.3, 7.42 if checked else 9.82, 2.56, 3.0, 0.0]),
                    score2d=0.85, fused_conf=0.8, reproj_iou=0.7, num_pts=200, valid_kpts=0,
                    yaw_source="l_shape", flag_color="GREEN", branch_attr="A_vehicle_lshape", camera="CAM_FRONT",
                    camera_size_checked=checked,
                )
                out.append((fidx, cal, [cand]))
            return out

        off = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(frames())
        on = NuScenesGlobalTracker(NuScenesPipelineConfig(camera_size_classes=["bus"])).refine_sequence(frames())
        self.assertGreater(off[0][0].cuboid_points[6], 9.5)
        for f in range(6):
            self.assertAlmostEqual(on[f][0].cuboid_points[6], 7.42, delta=0.05)

    def _walker_frames(self, yaw_seen: float) -> list:
        """A pedestrian walking along +x at 1.4 m/s for 5 frames, its box heading always ``yaw_seen``."""
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D

        frames_in = []
        for fidx in range(5):
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = np.eye(4, dtype=np.float64)
            cal.timestamp = (fidx + 1) * 500_000
            cand = FrameCandidate3D(
                cls_type="pedestrian",
                box7=np.array([6.0 + 0.7 * fidx, 2.0, -0.9, 0.7, 0.65, 1.75, yaw_seen]),
                score2d=0.8, fused_conf=0.75, reproj_iou=0.6, num_pts=40, valid_kpts=0,
                yaw_source="pose", flag_color="GREEN", branch_attr="B_vru", camera="CAM_FRONT",
            )
            frames_in.append((fidx, cal, [cand]))
        return frames_in

    def test_walking_pedestrian_turns_to_its_velocity_when_asked(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker
        from app.modules.lidar_3d.nuscenes_profile import wrap_angle

        seen = math.pi   # the box faces backwards
        off = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(self._walker_frames(seen))
        self.assertLess(abs(wrap_angle(off[2][0].cuboid_points[5] - seen)), math.radians(5.0))

        cfg = NuScenesPipelineConfig(ped_velocity_yaw_min_speed=0.5, ped_velocity_yaw_max_dev_deg=30.0)
        on = NuScenesGlobalTracker(cfg).refine_sequence(self._walker_frames(seen))
        for f in range(5):
            self.assertLessEqual(abs(wrap_angle(on[f][0].cuboid_points[5])), math.radians(30.5))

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
        self.assertTrue(out[2][0].occluded)  # interpolated across the gap: occluded (guideline 4.2)
        self.assertEqual(out[2][0].attributes["lqs_flag"], "REVIEW")
        self.assertEqual(out[2][0].track_id, out[0][0].track_id)
        self.assertAlmostEqual(out[2][0].cuboid_points[1], 14.0, delta=0.6)
        self.assertLess(abs(math.degrees(wrap_angle(out[2][0].cuboid_points[5] - math.pi / 2.0))), 8.0)

    @staticmethod
    def _seq_frame(fidx: int, ego_x: float, boxes_g: list) -> tuple:
        """One sequence frame: ego at (ego_x, 0) heading +X, cars given as world [x, y, yaw]."""
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D

        cal = _make_synthetic_calib()
        cal.T_lidar_to_global = make_T(np.eye(3, dtype=np.float64), [ego_x, 0.0, 0.0])
        cal.timestamp = (fidx + 1) * 500_000
        cands = [
            FrameCandidate3D(
                cls_type="car",
                box7=np.array([x - ego_x, y, -1.0, 4.6, 1.95, 1.65, yaw]),
                score2d=0.85,
                fused_conf=0.80,
                reproj_iou=0.65,
                num_pts=60,
                valid_kpts=0,
                yaw_source="l_shape",
                flag_color="GREEN",
                branch_attr="A_vehicle_lshape",
                camera="CAM_FRONT",
            )
            for x, y, yaw in boxes_g
        ]
        return fidx, cal, cands

    def test_parked_row_keeps_one_locked_track_per_car(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker

        # Ego drives past a row of parked cars 6 m apart (world x = 20, 26, 32). Detections slide
        # along the car axis by up to 1.2 m, and car B is first seen the frame car A is missed:
        # from that frame alone, A -> B looks like one car moving at 12 m/s. Each car is seen
        # 4+ times, so its track is locked to one place.
        cars = [20.0, 26.0, 32.0]
        seen = [
            {0: -0.6},
            {1: 0.9},
            {0: 1.0, 1: -0.5, 2: 0.8},
            {0: 0.2, 1: 0.4, 2: -1.1},
            {0: -0.9, 1: 1.2, 2: 0.6},
            {1: -0.2, 2: 0.1},
        ]
        frames_in = [
            self._seq_frame(f, 2.5 * f, [(cars[k] + dx, 4.0, 0.0) for k, dx in s.items()])
            for f, s in enumerate(seen)
        ]
        out = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(frames_in)

        by_car: dict = {}
        for f, preds in out.items():
            for p in preds:
                x_g = p.cuboid_points[0] + 2.5 * f
                k = min(range(3), key=lambda i: abs(cars[i] - x_g))
                by_car.setdefault(k, []).append((p.track_id, x_g))
        tids = [{t for t, _ in by_car[k]} for k in range(3)]
        for k in range(3):
            self.assertEqual(len(tids[k]), 1, f"car {k} split over tracks {tids[k]}")
            xs = [x for _, x in by_car[k]]
            self.assertLess(max(xs) - min(xs), 1e-6, f"car {k} box moves: {xs}")
            self.assertLess(abs(xs[0] - cars[k]), 1.0)
        self.assertEqual(len(set.union(*tids)), 3)

    def test_parked_truck_keeps_its_track_when_only_its_front_is_seen(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker

        # A 9.8 m truck parked at world x = 30 (front at x = 34.9). Once the ego is past it only the front 6.4 m is
        # seen: the box is shorter and its centre 1.7 m (+ noise) forward of the truck's centre.
        def frame(f: int, ego_x: float, x: float, length: float) -> tuple:
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = make_T(np.eye(3, dtype=np.float64), [ego_x, 0.0, 0.0])
            cal.timestamp = (f + 1) * 500_000
            cand = FrameCandidate3D(
                cls_type="truck", box7=np.array([x - ego_x, 4.0, -0.3, length, 2.9, 3.4, 0.0]), score2d=0.8,
                fused_conf=0.8, reproj_iou=0.6, num_pts=300, valid_kpts=0, yaw_source="l_shape", flag_color="GREEN",
                branch_attr="A_vehicle_lshape", camera="CAM_FRONT",
            )
            return f, cal, [cand]

        frames_in = [frame(f, 4.0 * f, 30.0 + (0.1 if f % 2 else -0.1), 9.8) for f in range(7)]
        frames_in += [frame(f, 4.0 * f, 30.0 + 1.7 + 0.4, 6.4) for f in range(7, 10)]
        out = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(frames_in)
        self.assertEqual(len({p.track_id for f in range(10) for p in out[f]}), 1)

    def test_fast_car_stays_one_track(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker

        # 10 m/s (5 m per frame), detected every frame with along-axis jitter, beside a parked car.
        jitter = [0.0, 0.5, -0.4, 0.3, -0.5, 0.2]
        frames_in = [
            self._seq_frame(f, 0.0, [(5.0 * f + jitter[f], 0.0, 0.0), (15.0, 6.0, 0.0)])
            for f in range(6)
        ]
        out = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(frames_in)
        mover = [min(out[f], key=lambda p: abs(p.cuboid_points[1])) for f in range(6)]
        self.assertEqual(len({p.track_id for p in mover}), 1)
        xs = [p.cuboid_points[0] for p in mover]
        self.assertTrue(all(b - a > 3.0 for a, b in zip(xs, xs[1:])), xs)

    def test_creeping_car_is_not_locked_in_place(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker

        # 1.2 m/s: each step (0.6 m) stays inside the parked gate, the drift does not.
        frames_in = [self._seq_frame(f, 0.0, [(10.0 + 0.6 * f, 3.0, 0.0)]) for f in range(8)]
        out = NuScenesGlobalTracker(NuScenesPipelineConfig()).refine_sequence(frames_in)
        self.assertEqual(len({out[f][0].track_id for f in range(8)}), 1)
        self.assertGreater(out[7][0].cuboid_points[0] - out[0][0].cuboid_points[0], 3.0)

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
                    {"output_mode": "tracks"},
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

    def test_camera_shortens_a_shuttle_bus_below_the_prior_floor(self) -> None:
        # A 7.4 m shuttle bus crossing in front: the LiDAR and the whole 2D box both say 7.4 m, the 10.9 m bus
        # prior floors it at 9.8 m unless the camera may decide.
        calib = _make_synthetic_calib()
        cam = calib.cameras["CAM_FRONT"]
        bus_pts = _sample_box_points(0.0, 14.0, -0.3, 7.4, 2.6, 3.0, n=600)
        points = np.vstack([_sample_ground_plane(1200), bus_pts])
        lengths = {}
        for name, classes in (("prior", []), ("camera", ["bus"])):
            dets = {"CAM_FRONT": [Det2D(cls_type="bus", box2d=_project_box2d(bus_pts[:, :3], cam), confidence=0.9, branch="seg")]}
            pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig(camera_size_classes=classes))
            buses = [c for c in pipe.extract_frame_candidates(points, calib, dets) if c.cls_type == "bus"]
            self.assertEqual(len(buses), 1)
            lengths[name] = float(buses[0].box7[3])
        self.assertGreater(lengths["prior"], 9.5)
        self.assertLess(lengths["camera"], 8.2)

    def _barrier_candidates(self, points: np.ndarray, face_pts: np.ndarray, **cfg) -> list:
        calib = _make_synthetic_calib()
        det = Det2D(cls_type="barrier", box2d=_project_box2d(face_pts[:, :3], calib.cameras["CAM_FRONT"]),
                    confidence=0.6, branch="open_vocab")
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig(**cfg))
        cands = pipe.extract_frame_candidates(points, calib, {"CAM_FRONT": [det]})
        return [c for c in cands if c.cls_type == "barrier"]

    def test_barrier_takes_the_prior_thickness_the_scan_cannot_see(self) -> None:
        # A 2 m jersey barrier across the view at 10 m: the scan only hits the 5 cm face toward the sensor.
        face = _sample_box_points(0.0, 9.7, -1.3, 1.9, 0.05, 1.0, n=80)
        points = np.vstack([_sample_ground_plane(1200), face])
        fit = self._barrier_candidates(points, face, barrier_size_mode="fit")
        prior = self._barrier_candidates(points, face, barrier_size_mode="prior")
        self.assertEqual((len(fit), len(prior)), (1, 1))
        self.assertLess(float(fit[0].box7[3]), 0.45)
        self.assertAlmostEqual(float(prior[0].box7[3]), 0.62, places=2)
        self.assertGreaterEqual(float(prior[0].box7[4]), 2.0)

    def test_wall_rule_drops_a_barrier_at_the_foot_of_a_facade(self) -> None:
        # Points at barrier height that carry on 3 m up: the foot of a wall or a sign, not a barrier. The rule only
        # looks at boxes with at most overhead_max_pts (30) points.
        foot = _sample_box_points(0.0, 9.7, -1.3, 1.9, 0.05, 1.0, n=25)
        wall = _sample_box_points(0.0, 9.7, 0.6, 1.9, 0.05, 2.6, n=200)
        points = np.vstack([_sample_ground_plane(1200), foot, wall])
        self.assertEqual(len(self._barrier_candidates(points, foot, overhead_ratio=0.5)), 1)
        self.assertEqual(
            len(self._barrier_candidates(points, foot, overhead_ratio=0.5, overhead_extra_classes=["barrier"])), 0
        )
        # A real barrier, open sky over it, stays.
        points = np.vstack([_sample_ground_plane(1200), foot])
        self.assertEqual(
            len(self._barrier_candidates(points, foot, overhead_ratio=0.5, overhead_extra_classes=["barrier"])), 1
        )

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

    def test_sparse_vehicles_dropped_by_min_vehicle_points(self) -> None:
        # A sparse vehicle (18 pts) is dropped when config.min_vehicle_pts = 50.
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


    def _car_frame(self, car_age: float, n_key: int = 0):
        """Ground (keyframe scan) and a car whose points are ``car_age`` s old, the first ``n_key`` of them
        from the keyframe scan (age 0). Points carry the age as a 5th column."""
        calib = _make_synthetic_calib()
        ground = _sample_ground_plane()
        car = _sample_box_points(1.2, 16.0, -1.0, 2.0, 4.6, 1.6, n=120)
        ages = np.full(len(car), car_age, dtype=np.float32)
        ages[:n_key] = 0.0
        points = np.vstack([
            np.column_stack([ground, np.zeros(len(ground), dtype=np.float32)]),
            np.column_stack([car, ages]),
        ])
        det = Det2D(cls_type="car", box2d=_project_box2d(car[:, :3], calib.cameras["CAM_FRONT"]),
                    confidence=0.88, branch="seg")
        return points, calib, {"CAM_FRONT": [det]}

    def test_points_with_age_zero_give_the_same_candidates(self) -> None:
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        points, calib, dets = self._car_frame(0.0)
        with_age = pipe.extract_frame_candidates(points, calib, dets)
        without = pipe.extract_frame_candidates(points[:, :4], calib, dets)
        self.assertEqual([(c.cls_type, c.num_pts) for c in with_age], [(c.cls_type, c.num_pts) for c in without])
        np.testing.assert_allclose([c.box7 for c in with_age], [c.box7 for c in without])

    def test_cluster_seen_only_in_older_sweeps_is_not_a_box(self) -> None:
        # The trail a moving car leaves in the sweeps before the keyframe: no keyframe point, no box.
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        points, calib, dets = self._car_frame(0.2)
        self.assertEqual([c for c in pipe.extract_frame_candidates(points, calib, dets) if c.cls_type == "car"], [])

    def test_merged_sweeps_count_keyframe_points_only(self) -> None:
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=NuScenesPipelineConfig())
        points, calib, dets = self._car_frame(0.1, n_key=30)
        cars = [c for c in pipe.extract_frame_candidates(points, calib, dets) if c.cls_type == "car"]
        self.assertEqual(len(cars), 1)
        self.assertLessEqual(cars[0].num_pts, 30)       # the 90 older points shape the box but do not count

    def test_sparse_lidar_anchor_recovers_single_point_cone(self) -> None:
        calib = _make_synthetic_calib()
        ground = _sample_ground_plane()
        # Single non-ground point on a traffic cone at (0.0, 15.0, -1.45), below min_cluster_pts_small=2
        # (plus a distant background cluster elsewhere so the frame has >= 5 non-ground points overall).
        cone_pt = np.array([[0.0, 15.0, -1.45, 1.0]], dtype=np.float32)
        bg_pts = _sample_box_points(-25.0, -20.0, -1.0, 1.0, 1.0, 1.5, n=12)
        cone_corners = _sample_box_points(0.0, 15.07, -1.47, 0.46, 0.47, 0.73, n=24)
        det_box = _project_box2d(cone_corners[:, :3], calib.cameras["CAM_FRONT"])
        points = np.vstack([ground, cone_pt, bg_pts])
        dets = {"CAM_FRONT": [Det2D(cls_type="traffic_cone", box2d=det_box, confidence=0.80, branch="seg")]}

        cfg_off = NuScenesPipelineConfig(enable_monocular_fallback=False, enable_sparse_lidar_anchor=False)
        cands_off = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_off).extract_frame_candidates(points, calib, dets)
        self.assertEqual([c for c in cands_off if c.cls_type == "traffic_cone"], [])

        cfg_on = NuScenesPipelineConfig(enable_monocular_fallback=False, enable_sparse_lidar_anchor=True)
        cands_on = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_on).extract_frame_candidates(points, calib, dets)
        cones = [c for c in cands_on if c.cls_type == "traffic_cone"]
        self.assertEqual(len(cones), 1)
        self.assertEqual(cones[0].yaw_source, "lidar_sparse_prior")
        self.assertAlmostEqual(float(cones[0].box7[1]), 15.07, delta=0.25)

    def test_tracker_multi_frame_lookahead_links_sporadic_moving_bicycle(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker

        # Bicycle moving along +Y at 4 m/s (2 m/frame @ 0.5 s), detected on frames 0, 1, 3, 4 (missed frame 2!).
        # With lookahead=1, frame 0->1 cannot be confirmed by empty frame 2; with lookahead=3, frame 3 confirms it.
        frames_in = []
        for fidx in range(5):
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = np.eye(4, dtype=np.float64)
            cal.timestamp = (fidx + 1) * 500_000
            if fidx == 2:
                frames_in.append((fidx, cal, []))
                continue
            cand = FrameCandidate3D(
                cls_type="bicycle",
                box7=np.array([2.0, 10.0 + 2.0 * fidx, -1.2, 1.8, 0.65, 1.22, -math.pi / 2.0]),
                score2d=0.8, fused_conf=0.75, reproj_iou=0.6, num_pts=20, valid_kpts=0,
                yaw_source="l_shape", flag_color="GREEN", branch_attr="B_pose_guided", camera="CAM_FRONT",
            )
            frames_in.append((fidx, cal, [cand]))

        out_la1 = NuScenesGlobalTracker(NuScenesPipelineConfig(tracker_move_lookahead_frames=1)).refine_sequence(frames_in)
        out_la3 = NuScenesGlobalTracker(NuScenesPipelineConfig(tracker_move_lookahead_frames=3)).refine_sequence(frames_in)
        tids_la1 = {p.track_id for ps in out_la1.values() for p in ps}
        tids_la3 = {p.track_id for ps in out_la3.values() for p in ps}
        self.assertGreater(len(tids_la1), 1)
        self.assertEqual(len(tids_la3), 1)
        # Velocity-aligned heading flips the backwards (-pi/2) initial yaw to +pi/2 (+Y motion).
        self.assertAlmostEqual(float(out_la3[0][0].cuboid_points[5]), math.pi / 2.0, delta=0.2)

    def test_tracker_lookahead_does_not_merge_parked_motorcycle_row(self) -> None:
        from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker

        # Parked row of 3 motorcycles at y=10, 12, 14 (all static!).
        # Frame 0: bike A (y=10); Frame 1: bike B (y=12, A missed); Frame 2: A & B both seen (refutes moving!);
        # Frame 3: bike C (y=14, A & B missed). Three-state lookahead must NOT merge A->B->C as a moving track!
        def _mc(y: float) -> FrameCandidate3D:
            return FrameCandidate3D(
                cls_type="motorcycle",
                box7=np.array([2.0, y, -1.0, 2.0, 0.7, 1.5, math.pi / 2.0]),
                score2d=0.85, fused_conf=0.80, reproj_iou=0.6, num_pts=25, valid_kpts=0,
                yaw_source="l_shape", flag_color="GREEN", branch_attr="B_pose_guided", camera="CAM_FRONT",
            )

        dets_per_f = [[_mc(10.0)], [_mc(12.0)], [_mc(10.0), _mc(12.0)], [_mc(14.0)]]
        frames_in = []
        for fidx, cs in enumerate(dets_per_f):
            cal = _make_synthetic_calib()
            cal.T_lidar_to_global = np.eye(4, dtype=np.float64)
            cal.timestamp = (fidx + 1) * 500_000
            frames_in.append((fidx, cal, cs))

        out = NuScenesGlobalTracker(NuScenesPipelineConfig(tracker_move_lookahead_frames=3)).refine_sequence(frames_in)
        # Frame 2 must still have 2 distinct tracks (A and B never merged into one moving track).
        self.assertEqual(len({p.track_id for p in out[2]}), 2)
        self.assertNotEqual(out[0][0].track_id, out[1][0].track_id)


if __name__ == "__main__":
    unittest.main()
