"""3D LiDAR cuboid detection adapter for nuScenes (LIDAR_TOP + 6 cameras), or an optional isolated worker."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.backends.isolated_worker import IsolatedWorkerRunner
from app.backends.local_models import LocalModelManager
from app.core.enums import AnnotationMethod, BackendType, DataType, ShapeType
from app.core.exceptions import CancelledError, ConfigurationError
from app.core.memory import trim_heap
from app.core.ir import CanonicalShape, CanonicalTrack, IRRecord, TrackedKeyframe
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.base_adapter import (
    AdapterCapability,
    ModuleAdapter,
    ParameterSpec,
    PreflightReport,
)
from app.modules.lidar_3d.nuscenes_detector2d import NuScenesDetector2D, resolve_nuscenes_2d_weights
from app.modules.lidar_3d.optional_weights import missing_optional_weights
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config
from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NuScenesFrameCalib,
    load_nuscenes_sidecar,
    parse_nuscenes_pcd_header,
)
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    find_pose_frustum_root,
    load_pointcloud_and_calib,
)
from app.modules.lidar_3d.ego_motion import bev_keypoints, estimate_sequence_poses
from app.modules.lidar_3d.sequence_postprocess import absorb_riders, clean_barrier_tracks, postprocess_sequence
from app.modules.lidar_3d.barrier_kind import drop_fence_barriers, get_classifier
from app.modules.lidar_3d.heading_camera import cached_image_getter, get_voter, make_camera_vote, resolve_orient_weights
from app.modules.lidar_3d.track_ground import fit_ground_sequence
from app.modules.lidar_3d.track_occlusion import OcclusionConfig, apply_occlusion_rule, stitch_track_pieces
from app.modules.lidar_3d.static_fill import ShapeHeadingConfig, fill_static_tracks, orient_standing_tracks, thin_points
from app.modules.lidar_3d.guideline import guideline_class
from app.modules.lidar_3d.prelabel_hints import low_confidence_cut, track_hints

logger = logging.getLogger(__name__)

_CLASS_SYNONYMS: Dict[str, List[str]] = {
    "car": ["car", "vehicle", "automobile", "sedan", "suv", "van", "truck"],
    "van": ["van", "minivan", "car", "vehicle"],
    "truck": ["truck", "lorry", "heavy_vehicle", "bus", "van", "car", "vehicle"],
    "bus": ["bus", "truck", "vehicle"],
    "pedestrian": ["pedestrian", "person", "human", "walker", "vru"],
    "cyclist": ["cyclist", "bicycle", "bike", "bicyclist", "rider", "motorcycle", "motorbike", "vru"],
    # The annotation guideline puts bicycles and motorcycles (with their riders) in one class, Two_wheels.
    "bicycle": ["bicycle", "two_wheels", "two_wheel", "two_wheeler", "bike", "cyclist"],
    "motorcycle": ["motorcycle", "two_wheels", "two_wheel", "two_wheeler", "motorbike", "cyclist"],
}

_NUSCENES_SEGMENT_ALIASES: Dict[str, str] = {
    "trafficcone": "traffic_cone",
    "construction": "construction_vehicle",
}


def _norm_name(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def _strip_pc_stem(name: str) -> str:
    base = Path(name).name
    low = base.lower()
    for ext in (".pcd.bin", ".pcd", ".bin", ".ply", ".las", ".laz"):
        if low.endswith(ext):
            return base[: -len(ext)]
    return Path(base).stem


def _resolve_3d_label(raw_cls: str, labels: List[CVATLabelInfo]) -> Optional[str]:
    exact_map: Dict[str, str] = {}
    for lbl in labels:
        exact_map[_norm_name(lbl.name)] = lbl.name
    for lbl in labels:
        if "." in lbl.name:
            parts = [p.strip() for p in lbl.name.split(".") if p.strip()]
            for seg in parts[1:] or parts:
                norm_seg = _NUSCENES_SEGMENT_ALIASES.get(_norm_name(seg), _norm_name(seg))
                exact_map.setdefault(norm_seg, lbl.name)
    key = _norm_name(raw_cls)
    if key in exact_map:
        return exact_map[key]
    for alias in _CLASS_SYNONYMS.get(key, []):
        if alias in exact_map:
            return exact_map[alias]
    # Also try singular/plural
    if key.endswith("s") and key[:-1] in exact_map:
        return exact_map[key[:-1]]
    return None


def _labelled(pred: CuboidPrediction3D) -> bool:
    """The guideline labels 8 classes only: a traffic cone (which the pipeline still finds) is left out."""
    return guideline_class(pred.cls_type) is not None


class Lidar3DDetectionAdapter(ModuleAdapter):
    """nuScenes 3D cuboid adapter: LIDAR_TOP + 6 surround cameras (with optional isolated worker override)."""

    module_id = "det_lidar_3d"
    display_name = "3D Object Detection / Cuboids (nuScenes LiDAR + Cameras)"
    method = AnnotationMethod.DETECTION_3D
    supported_data_types = [DataType.POINTCLOUD_3D]
    supported_backends = [BackendType.LOCAL]
    output_shape_types = [ShapeType.CUBOID]
    uses_sequential_pipeline = True

    _PARAMETERS = [
        ParameterSpec(
            name="output_mode",
            label="CVAT Output Structure",
            type="select",
            default="tracks",
            options=["shapes", "tracks"],
            description="Emit per-frame 3D cuboid shapes or multi-frame 3D cuboid tracks linked by global 3D MOT.",
            when_to_use="Keep 'tracks' for driving sequences (eliminates ID switches & yaw flicker); use 'shapes' for standalone frames.",
        ),
        ParameterSpec(
            name="track_anchor_refine",
            label="Track Anchor-Frame Cuboid Refinement",
            type="bool",
            default=True,
            description="Picks the best-observed frame of each object track (dense, complete, close) and propagates its size, class and heading to all other frames, re-anchoring centers on the sensor-facing face.",
            when_to_use="Keep enabled for sequences; disable to get raw per-frame cuboids.",
        ),
        ParameterSpec(
            name="static_fill",
            label="Fill Standing Objects into Missed Frames",
            type="bool",
            default=True,
            description="A standing track (parked car, cone, barrier...) found in 3+ frames is copied into the frames where detection missed it, if that frame still has LiDAR points in the box and no other box there.",
            when_to_use="Keep enabled for sequences with ego pose; disable if poses are poor (copied boxes would drift).",
        ),
        ParameterSpec(
            name="fit_ground",
            label="Fit Ground (box bottoms on the road)",
            type="bool",
            default=True,
            description="Runs Fit ground on the track over every box: its bottom is put on the road around it (kerbs and pavements are not taken for the road), the height is smoothed along the track, and on a sloped road the box takes the road's pitch and roll.",
            when_to_use="Keep enabled; the annotation guideline asks for bottoms that touch the road, neither floating nor sunk.",
        ),
        ParameterSpec(
            name="estimate_ego_motion",
            label="Estimate Ego-Motion from LiDAR (no ego pose)",
            type="bool",
            default=True,
            description="When frames lack ego pose (T_lidar_to_global), registers consecutive LiDAR sweeps (BEV correlation + ICP) so tracking runs in a consistent world frame and static objects stay linked.",
            when_to_use="Keep enabled; only matters when the task has no nuScenes ego pose sidecar.",
        ),
        ParameterSpec(
            name="confidence",
            label="Confidence / LQS Threshold",
            type="float",
            default=0.0,
            min=0.0,
            max=0.95,
            step=0.05,
            description="Global minimum confidence floor (0.0 uses the tuned per-class thresholds).",
            when_to_use="Leave at 0.0 for the tuned per-class thresholds, or raise to filter low-confidence cuboids.",
        ),
        ParameterSpec(
            name="min_vehicle_points",
            label="Min LiDAR Points (Vehicles)",
            type="int",
            default=0,
            min=0,
            max=500,
            step=5,
            description="Drop vehicle cuboids with fewer than N LiDAR points (0 = tuned default).",
            when_to_use="Leave at 0 for auto filtering, or set e.g. 30-100 to skip sparse/far vehicles.",
        ),
        ParameterSpec(
            name="enable_pose_branch",
            label="Enable Pose-Guided VRU Branch",
            type="bool",
            default=True,
            description="Activates Branch B (YOLOv8s-Pose 17-keypoint 3D orientation reasoning) for Pedestrian & Cyclist.",
            when_to_use="Keep enabled for street scenes with pedestrians and cyclists.",
        ),
        ParameterSpec(
            name="vru_heading_mode",
            label="VRU Heading Mode",
            type="select",
            default="full",
            options=["full", "simplified"],
            description=(
                "How pedestrian / cyclist heading is decided from the pose. "
                "full: 17-keypoint 3D pose box fitter. simplified: the pose decides only the heading, "
                "lifting shoulders and hips to 3D when the person is near (< 15 m) and using 2D shoulder "
                "order + nose side against the camera ray (8 directions) when far."
            ),
            when_to_use="Try simplified for far or sparse pedestrians; compare the 180-degree flip rate of both.",
        ),
        ParameterSpec(
            name="enable_anti_flip",
            label="Temporal Anti-Flip Heading Lock",
            type="bool",
            default=True,
            description="Prevents 180-degree yaw flipping across consecutive frames using 3D velocity & track history.",
            when_to_use="Keep enabled on sequential LiDAR frames.",
        ),
        ParameterSpec(
            name="include_heading_pointer",
            label="Include 3D Heading Arrow Cuboid",
            type="bool",
            default=False,
            description="Adds a thin auxiliary cuboid protruding from each object's front face to visualize yaw.",
            when_to_use="Leave off for clean benchmark labels; enable when visually reviewing heading direction.",
        ),
    ]

    def __init__(
        self,
        worker_python: Optional[str | Path] = None,
        worker_script: Optional[str | Path] = None,
        *,
        use_builtin_pose_frustum: bool = True,
    ) -> None:
        self._worker_python = str(worker_python) if worker_python else None
        self._worker_script = str(worker_script) if worker_script else None
        self._use_builtin_pose_frustum = bool(use_builtin_pose_frustum)

    def _resolve_worker_paths(self) -> Tuple[Optional[Path], Optional[Path]]:
        py_raw = (
            self._worker_python
            if self._worker_python is not None
            else os.environ.get("AUTOLABEL_LIDAR_WORKER_PYTHON", "").strip()
        )
        sc_raw = (
            self._worker_script
            if self._worker_script is not None
            else os.environ.get("AUTOLABEL_LIDAR_WORKER_SCRIPT", "").strip()
        )
        py_path = Path(py_raw).expanduser() if py_raw else None
        sc_path = Path(sc_raw).expanduser() if sc_raw else None
        return py_path, sc_path

    def _is_worker_configured(self) -> Tuple[bool, str]:
        py_path, sc_path = self._resolve_worker_paths()
        if py_path is None or sc_path is None:
            return (
                False,
                "Disabled: no isolated 3D LiDAR worker environment "
                "(AUTOLABEL_LIDAR_WORKER_PYTHON) or 3D point cloud checkpoint is configured.",
            )
        if not py_path.is_file() or not sc_path.is_file():
            return (
                False,
                f"Disabled: configured isolated 3D LiDAR worker paths do not exist "
                f"(python={py_path}, script={sc_path}).",
            )
        return True, ""

    def _is_builtin_available(self, local_models: LocalModelManager) -> Tuple[bool, str]:
        if not self._use_builtin_pose_frustum:
            return False, "Built-in Pose-Frustum-3D disabled for this adapter instance."
        pf_root = find_pose_frustum_root(local_models.settings.project_root)
        if pf_root is None:
            return False, "pose-frustum-3d package not found in workspace."
        seg_w = local_models.settings.weights_dir / "yolov8s-seg.pt"
        pose_w = local_models.settings.weights_dir / "yolov8s-pose.pt"
        if not seg_w.is_file():
            seg_w = pf_root / "weights" / "yolov8s-seg.pt"
        if not pose_w.is_file():
            pose_w = pf_root / "weights" / "yolov8s-pose.pt"
        if not seg_w.is_file() or not pose_w.is_file():
            return (
                False,
                "Pose-Frustum-3D weights (yolov8s-seg.pt / yolov8s-pose.pt) not found in weights/.",
            )
        return True, ""

    def _has_explicit_worker_override(self) -> bool:
        if self._worker_python is not None or self._worker_script is not None:
            return True
        return bool(
            os.environ.get("AUTOLABEL_LIDAR_WORKER_PYTHON", "").strip()
            and os.environ.get("AUTOLABEL_LIDAR_WORKER_SCRIPT", "").strip()
        )

    def resolve_required_model_ids(
        self, params: Dict[str, Any], backend_type: BackendType
    ) -> List[str]:
        if self._has_explicit_worker_override() or not self._use_builtin_pose_frustum:
            return []
        return ["pose_frustum_dual_branch"]

    def describe_capability(
        self,
        task_meta: Optional[TaskMetadata],
        local_models: LocalModelManager,
    ) -> AdapterCapability:
        worker_ok, worker_msg = self._is_worker_configured()
        builtin_ok, builtin_msg = self._is_builtin_available(local_models)

        enabled = worker_ok or builtin_ok
        disabled_msg = "" if enabled else (worker_msg if not self._use_builtin_pose_frustum else builtin_msg)

        return AdapterCapability(
            module_id=self.module_id,
            display_name=self.display_name,
            description=(
                "nuScenes 360° cuboid detector: LIDAR_TOP + 6 surround cameras "
                "(L-Shape vehicles, pose-guided pedestrian / cyclist heading, global 3D MOT)."
            ),
            when_to_use=(
                "Use on nuScenes CVAT 3D tasks where every frame carries its calibration and the six "
                "camera images, to generate 3D cuboid shapes or tracks."
            ),
            method=self.method,
            supported_data_types=self.supported_data_types,
            supported_backends=self.supported_backends,
            output_shape_types=self.output_shape_types,
            required_models=["pose_frustum_dual_branch"] if builtin_ok and not worker_ok else [],
            parameters=self._PARAMETERS,
            uses_sequential_pipeline=self.uses_sequential_pipeline,
            enabled=enabled,
            disabled_reason=disabled_msg,
        )

    def preflight_check(
        self,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
    ) -> PreflightReport:
        worker_ok, worker_msg = self._is_worker_configured()
        builtin_ok, builtin_msg = self._is_builtin_available(local_models)
        if not (worker_ok or builtin_ok):
            msg = worker_msg if not self._use_builtin_pose_frustum else builtin_msg
            return PreflightReport(compatible=False, warnings=[msg], summary=msg)
        if not task_meta.labels:
            return PreflightReport(
                compatible=False,
                summary="CVAT task has zero labels defined.",
                warnings=["Create 3D cuboid labels in the CVAT task before running inference."],
            )
        if worker_ok and self._has_explicit_worker_override():
            return PreflightReport(
                compatible=True,
                matched_labels=[lbl.name for lbl in task_meta.labels],
                summary="Isolated 3D LiDAR worker environment verified.",
            )

        canonical_classes = [
            "Car", "Van", "Truck", "Bus", "Pedestrian", "Cyclist",
            "Bicycle", "Motorcycle", "Traffic Cone", "Barrier",
        ]
        matched = sorted(
            {
                m
                for cls_name in canonical_classes
                if (m := _resolve_3d_label(cls_name, task_meta.labels)) is not None
            }
        )
        warnings: List[str] = []
        if not matched:
            warnings.append(
                "Task labels do not match standard 3D driving classes (Car, Van, Truck, Bus, Pedestrian, Cyclist, nuScenes classes). "
                "Ensure at least one matching cuboid label exists on the CVAT task."
            )
        for w in missing_optional_weights(local_models.settings.project_root):
            warnings.append(f"weights/{w.file} is missing on this server: {w.without}.")
        return PreflightReport(
            compatible=bool(matched),
            matched_labels=matched,
            warnings=warnings,
            summary=(
                f"nuScenes pipeline ready: matched {len(matched)} CVAT label(s): {', '.join(matched)}."
                if matched
                else "No matching 3D cuboid labels found on CVAT task."
            ),
        )

    @staticmethod
    def _nuscenes_camera_paths(pc_path: Path) -> Dict[str, Path]:
        prefix = f"{pc_path.stem}_context_"
        files = sorted(pc_path.parent.glob(f"{prefix}*.jpg"))
        if not files:
            return {}
        cam_upper_map = {c.upper(): c for c in NUSC_CAMERAS}
        matched_paths: Dict[str, Path] = {}
        for fpath in files:
            suffix = fpath.stem[len(prefix) :].upper()
            if suffix in cam_upper_map:
                matched_paths[cam_upper_map[suffix]] = fpath
                continue
            for cu, cname in cam_upper_map.items():
                if cu in suffix:
                    matched_paths[cname] = fpath
                    break

        if not matched_paths and len(files) == len(NUSC_CAMERAS):
            for cname, fpath in zip(sorted(NUSC_CAMERAS), files):
                matched_paths[cname] = fpath
        return matched_paths

    @classmethod
    def _collect_nuscenes_camera_images(cls, pc_path: Path) -> Dict[str, np.ndarray]:
        images: Dict[str, np.ndarray] = {}
        for cname, fpath in cls._nuscenes_camera_paths(pc_path).items():
            img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                images[cname] = img
        return images

    @staticmethod
    def _load_nuscenes_frame_calib(
        project_root: Path,
        fidx: int,
        fpath: Path,
        task_meta: TaskMetadata,
    ) -> Optional[NuScenesFrameCalib]:
        calib: Optional[NuScenesFrameCalib] = None
        try:
            calib = parse_nuscenes_pcd_header(fpath.read_bytes()[:16384])
        except OSError:
            calib = None
        if calib is None or calib.T_lidar_to_global is None or not calib.location:
            raw_name = task_meta.frame_names.get(fidx, fpath.name)
            sidecar = load_nuscenes_sidecar(project_root, _strip_pc_stem(raw_name))
            if calib is None:
                calib = sidecar
            elif sidecar is not None:
                if calib.T_lidar_to_global is None:
                    calib.T_lidar_to_global = sidecar.T_lidar_to_global
                if not calib.location:
                    calib.location = sidecar.location
                if calib.timestamp <= 0:
                    calib.timestamp = sidecar.timestamp
                calib.ego_forward_xy = sidecar.ego_forward_xy
        return calib

    @staticmethod
    def _require_full_frame(
        fidx: int,
        fpath: Path,
        calib: Optional[NuScenesFrameCalib],
        cam_images: Dict[str, np.ndarray],
    ) -> None:
        """Every frame needs its calibration and camera images; there is no LiDAR-only fallback."""
        if calib is None or not calib.cameras:
            raise ConfigurationError(
                f"Frame {fidx} ({fpath.name}) has no nuScenes calibration (# NUSCENES_* .pcd header or sidecar)."
            )
        if not cam_images:
            raise ConfigurationError(
                f"Frame {fidx} ({fpath.name}) has no camera images (<frame>_context_CAM_*.jpg)."
            )

    def _predict_nuscenes_frame(
        self,
        fidx: int,
        fpath: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        local_models: LocalModelManager,
        nusc_bundle: Tuple[NuScenesDetector2D, NuScenesFrustumPipeline],
    ) -> List[CuboidPrediction3D]:
        project_root = local_models.settings.project_root
        points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
        if len(points_n) == 0:
            return []

        calib = self._load_nuscenes_frame_calib(project_root, fidx, fpath, task_meta)

        cam_images = self._collect_nuscenes_camera_images(fpath)
        self._require_full_frame(fidx, fpath, calib, cam_images)
        confidence = float(params.get("confidence", 0.0) or 0.0)
        det2d, pipeline = nusc_bundle
        dets_by_cam = {cam_name: det2d.detect_image(img) for cam_name, img in cam_images.items()}
        return pipeline.process(
            fidx,
            points_n,
            calib,
            dets_by_cam,
            global_confidence_floor=confidence,
        )

    def _build_nuscenes_pipeline(
        self,
        params: Dict[str, Any],
        local_models: LocalModelManager,
    ) -> Tuple[NuScenesDetector2D, NuScenesFrustumPipeline]:
        project_root = local_models.settings.project_root
        cfg = load_tuned_config()
        if "enable_pose_branch" in params:
            cfg.enable_pose_branch = bool(params["enable_pose_branch"])
        if "enable_anti_flip" in params:
            cfg.enable_anti_flip = bool(params["enable_anti_flip"])
        if params.get("vru_heading_mode") in ("full", "simplified"):
            cfg.vru_heading_mode = str(params["vru_heading_mode"])
        if "include_heading_pointer" in params:
            cfg.include_heading_pointer = bool(params["include_heading_pointer"])
        if "min_vehicle_points" in params:
            cfg.min_vehicle_pts = max(0, int(params.get("min_vehicle_points") or 0))

        det2d = NuScenesDetector2D(
            project_root,
            local_models=local_models,
            enable_pose=cfg.enable_pose_branch,
        )
        pipeline = NuScenesFrustumPipeline(project_root, config=cfg)
        return det2d, pipeline

    def _predictions_to_shapes(
        self,
        frame_idx: int,
        preds: List[CuboidPrediction3D],
        task_meta: TaskMetadata,
    ) -> List[IRRecord]:
        records: List[IRRecord] = []
        for idx, pred in enumerate(preds, start=1):
            matched_label = _resolve_3d_label(pred.cls_type, task_meta.labels) if _labelled(pred) else None
            if matched_label is None:
                continue
            records.append(
                CanonicalShape(
                    frame=frame_idx,
                    label=matched_label,
                    shape_type=ShapeType.CUBOID,
                    points=pred.cuboid_points,
                    occluded=pred.occluded,
                    group=idx if pred.heading_points else 0,
                    attributes={},  # guideline 3.1: occluded / outside only
                    confidence=pred.confidence,
                    source_module=self.module_id,
                )
            )
            if pred.heading_points:
                records.append(
                    CanonicalShape(
                        frame=frame_idx,
                        label=matched_label,
                        shape_type=ShapeType.CUBOID,
                        points=pred.heading_points,
                        occluded=pred.occluded,
                        group=idx,
                        attributes={},
                        confidence=pred.confidence,
                        source_module=self.module_id,
                    )
                )
        return records

    def _run_isolated_worker_frame(
        self,
        frame_idx: int,
        image_path: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
    ) -> List[IRRecord]:
        py_path, sc_path = self._resolve_worker_paths()
        configured, disabled_msg = self._is_worker_configured()
        if not configured or py_path is None or sc_path is None:
            raise ConfigurationError(disabled_msg)

        runner = IsolatedWorkerRunner(py_path, sc_path)
        response = runner.run(
            {
                "frame_idx": frame_idx,
                "frame_path": str(image_path),
                "task_id": task_meta.task_id,
                "labels": [lbl.name for lbl in task_meta.labels],
                "params": params,
            }
        )

        label_lookup = {lbl.name.strip().lower(): lbl.name for lbl in task_meta.labels}
        records: List[IRRecord] = []
        for item in response.get("predictions", []):
            raw_label = str(item.get("label", "")).strip()
            matched_label = label_lookup.get(raw_label.lower())
            if matched_label is None:
                continue
            points = [float(v) for v in item.get("points", [])]
            if not points:
                continue
            conf = min(1.0, max(0.0, float(item.get("confidence", 1.0))))
            records.append(
                CanonicalShape(
                    frame=frame_idx,
                    label=matched_label,
                    shape_type=ShapeType.CUBOID,
                    points=points,
                    confidence=conf,
                    source_module=self.module_id,
                )
            )
        return records

    def predict_frame(
        self,
        frame_idx: int,
        image_path: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
    ) -> List[IRRecord]:
        if backend_type != BackendType.LOCAL:
            raise ConfigurationError(f"Unsupported backend for LiDAR 3D adapter: {backend_type}")

        if self._has_explicit_worker_override() or not self._use_builtin_pose_frustum:
            return self._run_isolated_worker_frame(frame_idx, image_path, task_meta, params)

        nusc_bundle = self._build_nuscenes_pipeline(params, local_models)
        preds = self._predict_nuscenes_frame(
            frame_idx, image_path, task_meta, params, local_models, nusc_bundle
        )
        return self._predictions_to_shapes(frame_idx, preds, task_meta)

    def predict_sequence(
        self,
        frames: List[Tuple[int, Path]],
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
        *,
        on_frame_complete: Optional[Callable[[int, List[IRRecord]], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[IRRecord]:
        if backend_type != BackendType.LOCAL:
            raise ConfigurationError(f"Unsupported backend for LiDAR 3D adapter: {backend_type}")

        if self._has_explicit_worker_override() or not self._use_builtin_pose_frustum:
            all_recs: List[IRRecord] = []
            for fidx, fpath in frames:
                if should_cancel is not None and should_cancel():
                    raise CancelledError("3D LiDAR inference cancelled by user.")
                recs = self._run_isolated_worker_frame(fidx, fpath, task_meta, params)
                all_recs.extend(recs)
                if on_frame_complete is not None:
                    on_frame_complete(fidx, recs)
            return all_recs

        output_mode = str(params.get("output_mode") or "tracks")
        det2d, pipeline = nusc_bundle = self._build_nuscenes_pipeline(params, local_models)
        pipeline.reset()

        all_shape_recs: List[IRRecord] = []
        tracks_by_id: Dict[int, List[Tuple[int, str, CuboidPrediction3D]]] = {}
        max_frame_idx = max((f for f, _ in frames), default=0)
        preds_by_frame: Dict[int, List[CuboidPrediction3D]] = {}

        project_root = local_models.settings.project_root
        global_conf = float(params.get("confidence", 0.0) or 0.0)

        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]] = []
        bev_cache: Dict[int, np.ndarray] = {}
        fill_points: Dict[int, np.ndarray] = {}
        static_fill = bool(params.get("static_fill", True)) and bool(pipeline.config.static_fill_classes)
        shape_heading = bool(pipeline.config.shape_heading_classes) and pipeline.config.enable_sequence_tracking
        occlusion_rule = pipeline.config.occlusion_rule and pipeline.config.enable_sequence_tracking
        fit_ground = bool(params.get("fit_ground", True)) and pipeline.config.fit_ground
        ground_points: Dict[int, np.ndarray] = {}

        for fidx, fpath in frames:
            if should_cancel is not None and should_cancel():
                raise CancelledError("nuScenes 3D sequence cancelled by user.")
            points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
            if len(points_n) == 0:
                if on_frame_complete is not None:
                    on_frame_complete(fidx, [])
                continue

            calib = self._load_nuscenes_frame_calib(project_root, fidx, fpath, task_meta)
            cam_images = self._collect_nuscenes_camera_images(fpath)
            self._require_full_frame(fidx, fpath, calib, cam_images)
            assert calib is not None

            dets_by_cam = {cn: det2d.detect_image(im) for cn, im in cam_images.items()}
            cands = pipeline.extract_frame_candidates(
                points_n,
                calib,
                dets_by_cam,
                global_confidence_floor=global_conf,
            )
            frame_records.append((fidx, calib, cands))
            bev_cache[fidx] = bev_keypoints(points_n)
            if static_fill or shape_heading or occlusion_rule:
                fill_points[fidx] = thin_points(points_n)
            if fit_ground:
                ground_points[fidx] = np.asarray(points_n[:, :3], dtype=np.float32)
            if on_frame_complete is not None:
                on_frame_complete(fidx, [])

        if (
            bool(params.get("estimate_ego_motion", True))
            and len(frame_records) >= 2
            and all(cal.T_lidar_to_global is None for _f, cal, _c in frame_records)
        ):
            poses, inliers = estimate_sequence_poses(
                [bev_cache[f] for f, _cal, _cands in frame_records]
            )
            for (_f, cal, _cands), pose in zip(frame_records, poses):
                cal.T_lidar_to_global = pose
            mean_inl = float(np.mean(inliers[1:])) if len(inliers) > 1 else 1.0
            total_dist = float(np.linalg.norm(poses[-1][:2, 3]))
            logger.info(
                "Estimated LiDAR ego-motion across %d frames: mean_inlier=%.3f, net_dist=%.2fm",
                len(frame_records),
                mean_inl,
                total_dist,
            )

        if pipeline.config.enable_sequence_tracking and frame_records:
            refined_map = NuScenesGlobalTracker(pipeline.config).refine_sequence(frame_records)
        else:
            path_map = dict(frames)
            refined_map = {
                fidx: self._predict_nuscenes_frame(
                    fidx, path_map[fidx], task_meta, params, local_models, nusc_bundle
                )
                for fidx, _cal, _cands in frame_records
            }

        for fidx, _fpath in frames:
            preds_by_frame[fidx] = refined_map.get(fidx, [])

        # The 2D detectors are done: free them before post-processing loads CLIP and Orient Anything, so the run's
        # peak memory is one set of models, not both (the service shares a small Docker VM with CVAT).
        del det2d, nusc_bundle, bev_cache
        trim_heap()

        # Anchor-frame refinement, then dropping weak tracks, then removing boxes that collide
        # in a frame.
        preds_by_frame = postprocess_sequence(
            preds_by_frame,
            anchor_refine=bool(params.get("track_anchor_refine", True)),
            filter_tracks=True,
        )
        path_map = dict(frames)
        frame_calibs = {f: cal for f, cal, _c in frame_records}
        image_getter = cached_image_getter(lambda f, cam: self._nuscenes_camera_paths(path_map[f]).get(cam))
        if pipeline.config.barrier_fence_margin > 0.0:
            clip_weights = resolve_nuscenes_2d_weights(project_root, local_models).get("clip")
            if clip_weights is None:
                logger.warning("Barrier kind check skipped: offline CLIP weights not found")
            else:
                preds_by_frame, n_fences = drop_fence_barriers(
                    preds_by_frame,
                    frame_calibs,
                    image_getter,
                    get_classifier(str(clip_weights)),
                    fence_margin=pipeline.config.barrier_fence_margin,
                )
                logger.info("Barrier kind check: %d fence / railing tracks dropped", n_fences)
        if static_fill and pipeline.config.enable_sequence_tracking:
            preds_by_frame, n_filled = fill_static_tracks(
                preds_by_frame,
                fill_points,
                {f: cal.T_lidar_to_global for f, cal, _c in frame_records},
                pipeline.config.static_fill_classes,
            )
            logger.info("Static fill: %d boxes of standing tracks added to frames that missed them", n_filled)
        # A person riding a bicycle / motorcycle belongs in the cycle's box, not in a pedestrian box beside it.
        preds_by_frame = absorb_riders(preds_by_frame, margin_m=pipeline.config.rider_absorb_margin_m)
        if pipeline.config.enable_sequence_tracking:
            # Needs track ids: without tracking every barrier would count as a one-frame track.
            preds_by_frame = clean_barrier_tracks(
                preds_by_frame,
                dup_dist_m=pipeline.config.barrier_dup_dist_m,
                dup_heading_deg=pipeline.config.barrier_dup_heading_deg,
                full_conf_frames=pipeline.config.barrier_full_conf_frames,
            )
        camera_vote = None
        if pipeline.config.camera_heading_classes and pipeline.config.enable_sequence_tracking:
            orient_weights = resolve_orient_weights(project_root)
            if orient_weights is None:
                logger.warning("Camera heading skipped: weights/orient_anything_small_crop.pt not found")
            else:
                camera_vote = make_camera_vote(get_voter(str(orient_weights)), frame_calibs, image_getter)
        if shape_heading or camera_vote is not None:
            preds_by_frame, n_turned = orient_standing_tracks(
                preds_by_frame,
                fill_points,
                {f: cal.T_lidar_to_global for f, cal, _c in frame_records},
                pipeline.config.shape_heading_classes if shape_heading else [],
                ShapeHeadingConfig(
                    min_diff_m=pipeline.config.shape_heading_min_diff_m,
                    camera_margin=pipeline.config.camera_heading_margin,
                ),
                camera_classes=pipeline.config.camera_heading_classes,
                camera_vote=camera_vote,
            )
            logger.info("Heading of standing tracks: %d boxes turned to face the vehicle's front", n_turned)
        if occlusion_rule:
            # Guideline 4.2: one id per object while it is hidden for at most 6 keyframes (interpolated, occluded),
            # a new id after a longer gap. Before the fit ground, so the interpolated boxes land on the road too.
            occ_cfg = OcclusionConfig(max_occluded_frames=pipeline.config.max_occluded_frames)
            poses_g = {f: cal.T_lidar_to_global for f, cal, _c in frame_records}
            preds_by_frame, n_joined = stitch_track_pieces(preds_by_frame, poses_g, cfg=occ_cfg)
            preds_by_frame, n_occ, n_split = apply_occlusion_rule(
                preds_by_frame, poses_g, fill_points or None, cfg=occ_cfg
            )
            logger.info(
                "Track ids: %d pieces joined, %d occluded boxes interpolated, %d tracks ended at a long gap",
                n_joined, n_occ, n_split,
            )
        if fit_ground:
            preds_by_frame, n_grounded = fit_ground_sequence(
                preds_by_frame,
                ground_points,
                {f: cal.T_lidar_to_global for f, cal, _c in frame_records},
            )
            ground_points.clear()
            logger.info("Fit ground: %d boxes moved onto the road", n_grounded)

        for fidx, _fpath in frames:
            preds = preds_by_frame.get(fidx, [])
            if output_mode == "tracks":
                for pred in preds:
                    matched_label = _resolve_3d_label(pred.cls_type, task_meta.labels) if _labelled(pred) else None
                    if matched_label is None:
                        continue
                    tid = pred.track_id if pred.track_id > 0 else -(len(tracks_by_id) + 1)
                    tracks_by_id.setdefault(tid, []).append((fidx, matched_label, pred))
            else:
                all_shape_recs.extend(self._predictions_to_shapes(fidx, preds, task_meta))

        if output_mode != "tracks":
            return all_shape_recs

        track_records: List[IRRecord] = []
        for items in tracks_by_id.values():
            items.sort(key=lambda x: x[0])
        conf_cut = low_confidence_cut([[(f, p) for f, _l, p in items] for items in tracks_by_id.values()])
        for tid, items in sorted(tracks_by_id.items()):
            label_name = items[0][1]
            kfs: List[TrackedKeyframe] = []
            for idx, (fidx, _lbl, pred) in enumerate(items):
                kfs.append(
                    TrackedKeyframe(
                        frame=fidx,
                        shape_type=ShapeType.CUBOID,
                        points=pred.cuboid_points,
                        outside=False,
                        occluded=pred.occluded,
                        attributes={},  # guideline 3.1: occluded / outside only
                    )
                )
                next_frame = items[idx + 1][0] if idx + 1 < len(items) else None
                need_outside = (
                    (next_frame is not None and next_frame > fidx + 1)
                    or (next_frame is None and fidx < max_frame_idx)
                )
                if need_outside:
                    kfs.append(
                        TrackedKeyframe(
                            frame=fidx + 1,
                            shape_type=ShapeType.CUBOID,
                            points=pred.cuboid_points,
                            outside=True,
                            occluded=False,  # occluded and outside are never both on
                            attributes={},
                        )
                    )
            if kfs:
                track_records.append(
                    CanonicalTrack(
                        track_key=f"pf3d_{tid}",
                        label=label_name,
                        keyframes=kfs,
                        attributes={},
                        source_module=self.module_id,
                        qc_hints=track_hints([(f, p) for f, _l, p in items], conf_cut),
                    )
                )
        return track_records
