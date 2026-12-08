"""Pre-label follows the guideline's settings (docs/GUIDELINE_PRELABEL_PLAN.md, acceptance cases)."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from app.backends.local_models import LocalModelManager
from app.config.settings import load_settings
from app.core.enums import BackendType, DataType
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.guideline.settings import Applied, Understanding
from app.modules.lidar_3d.adapter import Lidar3DDetectionAdapter
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, NuScenesPipelineConfig
from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16
from tests.test_nuscenes_pipeline import (
    Det2D,
    _make_synthetic_calib,
    _project_box2d,
    _sample_box_points,
    _sample_ground_plane,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIZES = {"car": (4.6, 1.95, 1.65), "truck": (6.4, 2.3, 2.6), "barrier": (0.6, 2.0, 1.0), "pedestrian": (0.7, 0.7, 1.75),
         "motorcycle": (2.0, 0.7, 1.6), "bicycle": (1.8, 0.65, 1.2), "traffic_cone": (0.45, 0.45, 0.7)}
TEAM_LABELS = ("Car", "Truck", "Pedestrian", "Two_wheels", "Barrier")


def _cand(cls_type, x, y, conf=0.8):
    return FrameCandidate3D(
        cls_type=cls_type, box7=np.array([x, y, -1.0, *SIZES[cls_type], 0.0]), score2d=conf, fused_conf=conf,
        reproj_iou=0.65, num_pts=60, valid_kpts=0, yaw_source="l_shape", flag_color="GREEN",
        branch_attr="A_vehicle_lshape", camera="CAM_FRONT")


def _boxes(out):
    return sum(len(frames) for tracks in out.values() for frames in tracks.values())


def _run(frames, guideline=None, labels=tuple(SIZES), output_mode="tracks"):
    """Adapter from per-frame candidates to what goes to CVAT: {label: {track: [frames with a visible box]}}."""
    adapter = Lidar3DDetectionAdapter()
    manager = LocalModelManager(load_settings(root_dir=PROJECT_ROOT))
    meta = TaskMetadata(
        task_id=1, task_name="t", data_type=DataType.POINTCLOUD_3D, total_frames=len(frames),
        active_frames=list(range(len(frames))), labels=[CVATLabelInfo(id=i, name=n, type="cuboid")
                                                        for i, n in enumerate(labels, start=1)])

    def calib(_root, fidx, *_args):
        cal = _make_synthetic_calib()
        cal.T_lidar_to_global = np.eye(4)
        cal.timestamp = (fidx + 1) * 500_000
        return cal

    with patch("app.modules.lidar_3d.adapter.NuScenesDetector2D", return_value=MagicMock()), patch.object(
        adapter, "_collect_nuscenes_camera_images", return_value={"CAM_FRONT": np.zeros((9, 16, 3), np.uint8)}
    ), patch.object(adapter, "_load_nuscenes_frame_calib", side_effect=calib), patch(
        "app.modules.lidar_3d.adapter.load_pointcloud_and_calib", return_value=(np.zeros((20, 4), np.float32), None)
    ), patch.object(NuScenesFrustumPipeline, "extract_frame_candidates", side_effect=list(frames)):
        records = adapter.predict_sequence(
            [(i, Path(f"{i}.pcd")) for i in range(len(frames))], meta,
            {"guideline": guideline or {}, "output_mode": output_mode},
            BackendType.LOCAL, manager)
    out = {}
    if output_mode == "shapes":
        for i, r in enumerate(records):
            out.setdefault(r.label, {})[str(i)] = [r.frame]
        return out
    for r in records:
        out.setdefault(r.label, {})[r.track_key] = [k.frame for k in r.keyframes if not k.outside]
    return out


def _car_track(seen, n_frames, conf=0.8, cls_type="car"):
    """A car driving at 4 m/s, detected only on the frames in ``seen``."""
    return [[_cand(cls_type, -10.0 + 2.0 * f, 6.0, conf)] if f in seen else [] for f in range(n_frames)]


class GapTests(unittest.TestCase):
    """Case 2: the car is seen up to frame 10 and again later."""

    before = set(range(5, 11))

    def _frames(self, seen, limit, n_frames=19, **kwargs):
        tracks = _run(_car_track(seen, n_frames, **kwargs), {"max_gap_frames": {"car": limit}} if limit is not None else None)
        return sorted(tracks.get(kwargs.get("cls_type", "car"), {}).values())

    def test_gaps_up_to_the_limit_are_filled_under_one_id(self) -> None:
        for missing in (2, 3, 4, 6):
            back = 11 + missing
            seen = self.before | set(range(back, back + 2))
            for limit in (0, 2, 3, 6):
                with self.subTest(missing=missing, limit=limit):
                    tracks = self._frames(seen, limit)
                    boxes = {f for t in tracks for f in t}
                    self.assertEqual(boxes, seen | set(range(11, back)) if missing <= limit else seen)
                    if missing <= max(3, limit):
                        self.assertEqual(len(tracks), 1)

    def test_a_fast_car_is_still_found_after_the_longest_gap(self) -> None:
        # 19.6 m/s: half a second of prediction too little would miss it.
        seen = {0, 1, 2, 3, 10, 11}
        frames = [[_cand("car", -55.0 + 9.8 * f, 6.0)] if f in seen else [] for f in range(12)]
        rules = {"max_gap_frames": {"car": 6}, "max_distance_m": {"car": 60}}
        self.assertEqual(list(_run(frames, rules)["car"].values()), [list(range(12))])

    def test_a_car_that_does_not_come_back_gets_no_box(self) -> None:
        self.assertEqual(self._frames(self.before, 6, n_frames=14), [sorted(self.before)])

    def test_another_car_is_not_joined(self) -> None:
        frames = _car_track(self.before, 19)
        for f in (14, 15, 16):
            frames[f] = [_cand("car", 25.0, -12.0)]
        tracks = sorted(_run(frames, {"max_gap_frames": {"car": 6}})["car"].values())
        self.assertEqual(tracks, [sorted(self.before), [14, 15, 16]])

    def test_a_truck_does_not_join_a_car_that_is_waited_for(self) -> None:
        for missing in (4, 6):
            with self.subTest(missing=missing):
                frames = _car_track(self.before, 19)
                back = [11 + missing, 12 + missing]
                for f in back:
                    frames[f] = [_cand("truck", -10.0 + 2.0 * f, 6.0)]
                out = _run(frames, {"max_gap_frames": {"car": 6}})
                self.assertEqual(list(out["car"].values()), [sorted(self.before)])
                self.assertEqual(sorted(f for t in out["truck"].values() for f in t), back)

    def test_filled_boxes_do_not_weaken_the_track_out_of_existence(self) -> None:
        # The floor for cars is a mean confidence of 0.35; three filled boxes at 0.85 x 0.36 pull the mean under it.
        self.assertEqual(self._frames(self.before | {14}, 3, conf=0.36), [list(range(5, 15))])

    def test_other_classes_keep_the_default(self) -> None:
        seen = self.before | {14, 15}
        self.assertEqual(self._frames(seen, 6, cls_type="truck"), self._frames(seen, None, cls_type="truck"))


class OutputTests(unittest.TestCase):
    def test_case_1_barrier_distance(self) -> None:
        frames = [[_cand("barrier", x, 3.0) for x in (25.0, 35.0, 45.0)] + [_cand("pedestrian", 35.0, -8.0)]] * 3
        for limit, n in ((None, 1), (30, 1), (40, 2)):
            with self.subTest(limit=limit):
                out = _run(frames, {"max_distance_m": {"barrier": limit}} if limit else None)
                self.assertEqual((len(out["barrier"]), len(out["pedestrian"])), (n, 1))

    def test_a_box_moved_past_the_limit_after_tracking_is_dropped(self) -> None:
        def moved(preds_by_frame, **_kwargs):
            return {f: [replace(p, cuboid_points=[p.cuboid_points[0] + 0.5, *p.cuboid_points[1:]]) for p in preds]
                    for f, preds in preds_by_frame.items()}
        frames = [[_cand("barrier", 39.8, 0.0), _cand("barrier", 20.0, 0.0)]] * 3
        for mode in ("tracks", "shapes"):
            with self.subTest(mode), patch("app.modules.lidar_3d.adapter.postprocess_sequence", side_effect=moved):
                self.assertEqual(_boxes(_run(frames, {"max_distance_m": {"barrier": 40}}, output_mode=mode)), 3)

    def test_a_lower_limit_for_one_class_leaves_the_others_alone(self) -> None:
        # Far away the detector takes the truck for a car; the track is a truck on every frame.
        frames = [[_cand("car" if f < 2 else "truck", 34.0 - 2.0 * f, 6.0, 0.6 if f < 2 else 0.9)] for f in range(8)]
        out = _run(frames, {"max_distance_m": {"car": 25}})
        self.assertEqual(list(out["truck"].values()), [list(range(8))])
        self.assertEqual(_run(frames), out)

    def test_class_names_of_the_guideline(self) -> None:
        frames = [[_cand("motorcycle", 10.0, 5.0), _cand("bicycle", 10.0, -5.0), _cand("car", 20.0, 5.0)]] * 3
        names = {"label_name": {"motorcycle": "Two_wheels", "bicycle": "Two_wheels"}}
        self.assertEqual(set(_run(frames, labels=TEAM_LABELS)), {"Car"})
        out = _run(frames, names, TEAM_LABELS)
        self.assertEqual({k: len(v) for k, v in out.items()}, {"Car": 1, "Two_wheels": 2})
        # A task with other names than the guideline still gets its boxes.
        self.assertEqual(set(_run(frames, names)), {"motorcycle", "bicycle", "car"})

    def test_a_skipped_class_gets_no_box(self) -> None:
        frames = [[_cand("traffic_cone", 10.0, 5.0), _cand("car", 20.0, 5.0)]] * 3
        self.assertEqual(set(_run(frames)), {"traffic_cone", "car"})
        self.assertEqual(set(_run(frames, {"skip": {"traffic_cone": True, "car": False}})), {"car"})

    def test_a_single_frame_follows_the_guideline(self) -> None:
        adapter = Lidar3DDetectionAdapter()
        meta = TaskMetadata(task_id=1, task_name="t", data_type=DataType.POINTCLOUD_3D, total_frames=1, active_frames=[0],
                            labels=[CVATLabelInfo(id=i, name=n, type="cuboid") for i, n in enumerate(TEAM_LABELS, 1)])
        preds = [CuboidPrediction3D(c, box7_to_cvat_cuboid16([x, 0, 0, *SIZES[c], 0]), None, 0.8, 1, False, {})
                 for c, x in (("bicycle", 10), ("barrier", 25), ("barrier", 15), ("pedestrian", 10))]
        rules = {"label_name": {"bicycle": "Two_wheels"}, "max_distance_m": {"barrier": 20}, "skip": {"pedestrian": True}}
        with patch.object(adapter, "_predict_nuscenes_frame", return_value=preds):
            shapes = adapter.predict_frame(0, Path("0.pcd"), meta, {"guideline": rules}, BackendType.LOCAL,
                                           LocalModelManager(load_settings(root_dir=PROJECT_ROOT)))
        self.assertEqual([s.label for s in shapes], ["Two_wheels", "Barrier"])

    def test_preflight_names_guideline_classes_the_task_does_not_have(self) -> None:
        adapter = Lidar3DDetectionAdapter()
        manager = LocalModelManager(load_settings(root_dir=PROJECT_ROOT))
        params = {"guideline": {"label_name": {"motorcycle": "Two_wheels", "car": "Car"}}}
        with patch.object(adapter, "_is_builtin_available", return_value=(True, "")):
            for labels, warned, matched in ((("Car",), True, ["Car"]), (("Car", "Two_wheels"), False, ["Car", "Two_wheels"])):
                meta = TaskMetadata(task_id=1, task_name="t", data_type=DataType.POINTCLOUD_3D, total_frames=1, active_frames=[0],
                                    labels=[CVATLabelInfo(id=i, name=n, type="cuboid") for i, n in enumerate(labels, 1)])
                report = adapter.preflight_check(meta, params, BackendType.LOCAL, manager)
                self.assertEqual(any("Two_wheels" in w for w in report.warnings), warned)
                self.assertEqual(report.matched_labels, matched)


class PipelineTests(unittest.TestCase):
    def _process(self, boxes, config):
        """Boxes as (class, x, y, z, l, w, h), each seen by the camera."""
        calib = _make_synthetic_calib()
        points = {i: _sample_box_points(*b[1:], n=90) for i, b in enumerate(boxes)}
        dets = [Det2D(cls_type=b[0], box2d=_project_box2d(points[i][:, :3], calib.cameras["CAM_FRONT"]), confidence=0.85)
                for i, b in enumerate(boxes)]
        pipe = NuScenesFrustumPipeline(PROJECT_ROOT, config=config)
        preds = pipe.process(0, np.vstack([_sample_ground_plane(), *points.values()]), calib, {"CAM_FRONT": dets})
        return sorted(p.cls_type for p in preds)

    def test_distance_limit_is_used_when_boxes_are_fitted(self) -> None:
        car = [("car", 0.0, 24.0, -1.0, 1.9, 4.6, 1.6)]
        self.assertEqual(self._process(car, NuScenesPipelineConfig()), ["car"])
        near = NuScenesPipelineConfig()
        near.class_max_range_m["car"] = 20.0
        self.assertEqual(self._process(car, near), [])

    def test_rider_gets_a_separate_box_when_asked(self) -> None:
        scene = [("bicycle", 0.0, 12.0, -1.25, 0.7, 1.8, 1.1), ("pedestrian", 0.0, 12.0, -0.55, 0.6, 0.6, 0.9)]
        self.assertEqual(self._process(scene, NuScenesPipelineConfig()), ["bicycle"])
        self.assertEqual(self._process(scene, NuScenesPipelineConfig(separate_rider_classes=["motorcycle"])), ["bicycle"])
        self.assertEqual(self._process(scene, NuScenesPipelineConfig(separate_rider_classes=["bicycle"])),
                         ["bicycle", "pedestrian"])

    def test_the_settings_reach_the_pipeline_config(self) -> None:
        rules = Understanding(applied=[
            Applied(setting="max_distance_m", classes=["barrier", "car"], value=40, quote="q"),
            Applied(setting="max_distance_m", classes=["bus"], value=45, quote="q"),
            Applied(setting="max_gap_frames", classes=["car"], value=3, quote="q"),
            Applied(setting="rider_in_box", classes=["bicycle"], value=False, quote="q"),
            Applied(setting="rider_in_box", classes=["motorcycle"], value=True, quote="q")], not_applied=[]).by_class()
        self.assertEqual(rules["max_distance_m"], {"barrier": 40, "car": 40, "bus": 45})
        manager = LocalModelManager(load_settings(root_dir=PROJECT_ROOT))
        _det, pipe = Lidar3DDetectionAdapter()._build_nuscenes_pipeline({"guideline": rules}, manager)
        cfg = pipe.config
        self.assertEqual([cfg.class_max_range_m[c] for c in ("barrier", "car", "bus", "truck")], [40, 50, 50, 50])
        self.assertEqual((cfg.gap_fill_by_class, cfg.separate_rider_classes), ({"car": 3}, ["bicycle"]))
        _det, pipe = Lidar3DDetectionAdapter()._build_nuscenes_pipeline({}, manager)
        self.assertEqual(pipe.config.class_max_range_m["barrier"], 30)
        self.assertEqual((pipe.config.gap_fill_max_frames, pipe.config.gap_fill_by_class), (2, {}))


if __name__ == "__main__":
    unittest.main()
