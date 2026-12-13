"""3D LiDAR cuboid detection adapter for nuScenes (LIDAR_TOP + 6 cameras)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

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
from app.modules.lidar_3d.calibration_resolver import CalibrationResolver
from app.modules.lidar_3d.nuscenes_detector2d import NuScenesDetector2D, resolve_nuscenes_2d_weights
from app.modules.lidar_3d.optional_weights import missing_optional_weights
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config
from app.modules.lidar_3d.run_modes import (
    bridge_has_local_gpu,
    in_container_cuda_gpu,
    resolve_in_container_gpu_weights,
    resolve_run_on,
)
from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_DET_CLASSES,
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
from app.modules.lidar_3d.sequence_postprocess import (
    DEFAULT_TRACK_MIN_MEAN_CONF,
    SequenceCleanupConfig,
    absorb_riders,
    calibrate_track_confidence,
    clean_barrier_tracks,
    drop_low_score_tracks,
    postprocess_sequence,
    shift_boxes_radially,
)
from app.modules.lidar_3d.barrier_kind import drop_fence_barriers, get_classifier
from app.modules.lidar_3d.heading_camera import (
    cached_image_getter,
    make_camera_vote,
    resolve_camera_heading_voter,
)
from app.modules.lidar_3d.joint_track_refiner import (
    joint_refiner_config_from_pipeline,
    refine_tracks_jointly,
)
from app.modules.lidar_3d.track_ground import fit_ground_sequence
from app.modules.lidar_3d.track_occlusion import OcclusionConfig, apply_occlusion_rule, stitch_track_pieces
from app.modules.lidar_3d.size_floor import floor_box_sizes
from app.modules.lidar_3d.static_fill import ShapeHeadingConfig, fill_static_tracks, orient_standing_tracks, thin_points
from app.modules.lidar_3d.guideline import guideline_class
from app.modules.lidar_3d.prelabel_hints import low_confidence_cut, track_hints

logger = logging.getLogger(__name__)

_CLASS_SYNONYMS: Dict[str, List[str]] = {
    "car": ["car", "vehicle", "automobile", "sedan", "suv", "van", "truck"],
    "van": ["van", "minivan", "car", "vehicle"],
    "truck": ["truck", "lorry", "heavy_vehicle", "bus", "van", "car", "vehicle"],
    "bus": ["bus", "truck", "vehicle"],
    "trailer": ["trailer"],
    "construction_vehicle": ["construction_vehicle", "construction"],
    "pedestrian": ["pedestrian", "person", "human", "walker", "vru"],
    "cyclist": ["cyclist", "bicycle", "bike", "bicyclist", "rider", "motorcycle", "motorbike", "vru"],
    # The annotation guideline puts bicycles and motorcycles (with their riders) in one class, Two_wheels.
    "bicycle": ["bicycle", "two_wheels", "two_wheel", "two_wheeler", "bike", "cyclist"],
    "motorcycle": ["motorcycle", "two_wheels", "two_wheel", "two_wheeler", "motorbike", "cyclist"],
    "traffic_cone": ["traffic_cone", "trafficcone", "cone"],
    "barrier": ["barrier", "barricade"],
}

GUIDELINE_PROFILES: Tuple[str, ...] = ("vf_guideline", "nuscenes_native")
CALIBRATION_MODES: Tuple[str, ...] = ("auto", "nominal_nuscenes_auto", "nominal_n008", "nominal_n015")
_CAMERA_IMAGE_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
_NUSC_CAMERAS_BY_LEN: Tuple[str, ...] = tuple(sorted(NUSC_CAMERAS, key=len, reverse=True))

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


def _normalize_guideline_profile(params: Optional[Dict[str, Any]]) -> str:
    raw = str((params or {}).get("guideline_profile") or "vf_guideline").strip().lower()
    return "nuscenes_native" if raw == "nuscenes_native" else "vf_guideline"


def _labelled(pred: CuboidPrediction3D, guideline_profile: str = "vf_guideline") -> bool:
    """Whether ``pred`` is included in CVAT output under ``guideline_profile``.

    - ``vf_guideline``: 8 simulated VF classes only (drops ``traffic_cone``).
    - ``nuscenes_native``: all 10 nuScenes detection classes (including ``traffic_cone``).
    """
    if guideline_profile == "nuscenes_native":
        return bool(str(pred.cls_type or "").strip())
    return guideline_class(pred.cls_type) is not None


class Lidar3DDetectionAdapter(ModuleAdapter):
    """nuScenes 3D cuboid adapter: LIDAR_TOP + 6 surround cameras."""

    module_id = "det_lidar_3d"
    display_name = "3D Object Detection / Cuboids (nuScenes LiDAR + Cameras)"
    method = AnnotationMethod.DETECTION_3D
    supported_data_types = [DataType.POINTCLOUD_3D]
    supported_backends = [BackendType.LOCAL]
    output_shape_types = [ShapeType.CUBOID]
    uses_sequential_pipeline = True

    _PARAMETERS = [
        ParameterSpec(
            name="guideline_profile",
            label="Annotation Guideline Profile",
            type="select",
            default="vf_guideline",
            options=["vf_guideline", "nuscenes_native"],
            description=(
                "Selects the annotation guideline applied after 3D tracking. "
                "vf_guideline (simulated VinFast): 8 classes (drops traffic_cone), absorbs riders into Two_wheels, "
                "drops fence-like barriers via CLIP, interpolates <=6 occluded frames, and fits road pitch/roll. "
                "nuscenes_native (standard nuScenes): all 10 classes incl. traffic_cone, keeps riders separate, "
                "skips zero-point occlusion interpolation, and keeps boxes upright (pitch=0, roll=0)."
            ),
            when_to_use="Use vf_guideline for simulated VinFast annotation tasks; use nuscenes_native for official 10-class nuScenes GT tasks.",
        ),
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
            description="Activates Branch B (17-keypoint pose model: yolov8s-pose on CPU, yolo26x-pose on the GPU bridge) for pedestrian heading and rider coupling.",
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
            name="run_on",
            label="Run On",
            type="select",
            default="auto",
            options=["auto", "cpu", "gpu", "cloud"],
            description=(
                "Where camera 2D detection runs (run_modes.py). cpu: this server's processor, YOLO26m-seg. "
                "gpu: the GPU of the computer running the GPU bridge, YOLO26x-seg. cloud: a Google Colab GPU "
                "through the bridge, YOLO26x-seg (uses Colab compute units). auto: the .env default."
            ),
            when_to_use="The dashboard sets it from the person's choice; GET /api/run-modes lists what can run now.",
        ),
        ParameterSpec(
            name="calibration_mode",
            label="Calibration Source Mode",
            type="select",
            default="auto",
            options=["auto", "nominal_nuscenes_auto", "nominal_n008", "nominal_n015"],
            description=(
                "How camera calibration (K, T_lidar_to_cam) is resolved when a task ZIP does not embed "
                "# NUSCENES_* in .pcd headers. auto: reads exact calibration from CVAT ZIP raw files, .pcd header, "
                "mounted nuScenes dataroot, or legacy sidecar (fails explicitly if missing). "
                "nominal_*: opt-in fallback using static nuScenes vehicle rig calibration (n008 Boston / n015 Singapore)."
            ),
            when_to_use="Keep 'auto' for normal CVAT ZIPs with calibration; pick 'nominal_nuscenes_auto' only for quick tests on ZIPs missing calibration files.",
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

    def _is_builtin_available(self, local_models: LocalModelManager) -> Tuple[bool, str]:
        pf_root = find_pose_frustum_root(local_models.settings.project_root)
        if pf_root is None:
            return False, "pose_frustum package not found in workspace."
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

    def resolve_required_model_ids(
        self, params: Dict[str, Any], backend_type: BackendType
    ) -> List[str]:
        return ["pose_frustum_dual_branch"]

    def describe_capability(
        self,
        task_meta: Optional[TaskMetadata],
        local_models: LocalModelManager,
    ) -> AdapterCapability:
        builtin_ok, builtin_msg = self._is_builtin_available(local_models)

        enabled = builtin_ok
        disabled_msg = "" if enabled else builtin_msg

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
            required_models=["pose_frustum_dual_branch"] if builtin_ok else [],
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
        builtin_ok, builtin_msg = self._is_builtin_available(local_models)
        if not builtin_ok:
            return PreflightReport(compatible=False, warnings=[builtin_msg], summary=builtin_msg)
        if not task_meta.labels:
            return PreflightReport(
                compatible=False,
                summary="CVAT task has zero labels defined.",
                warnings=["Create 3D cuboid labels in the CVAT task before running inference."],
            )
        guideline_profile = _normalize_guideline_profile(params)
        nuscenes_native = guideline_profile == "nuscenes_native"
        if nuscenes_native:
            canonical_classes = list(NUSC_DET_CLASSES) + ["van", "cyclist"]
        else:
            canonical_classes = [
                "Car", "Van", "Truck", "Bus", "Trailer", "Construction_vehicle",
                "Pedestrian", "Cyclist", "Bicycle", "Motorcycle", "Barrier",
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
        elif nuscenes_native:
            missing_nusc = [c for c in NUSC_DET_CLASSES if _resolve_3d_label(c, task_meta.labels) is None]
            if missing_nusc:
                warnings.append(
                    f"Guideline 'nuscenes_native' expects 10 nuScenes classes, but this CVAT task has no label for: "
                    f"{', '.join(missing_nusc)} (those detections will be skipped)."
                )
            moto_lbl = _resolve_3d_label("motorcycle", task_meta.labels)
            bike_lbl = _resolve_3d_label("bicycle", task_meta.labels)
            if moto_lbl is not None and moto_lbl == bike_lbl:
                warnings.append(
                    f"In 'nuscenes_native' mode, both 'motorcycle' and 'bicycle' map to the shared label '{moto_lbl}'."
                )
        for w in missing_optional_weights(local_models.settings.project_root):
            warnings.append(f"weights/{w.file} is missing on this server: {w.without}.")

        calibration_mode = str(params.get("calibration_mode") or "auto").strip().lower()
        resolver = CalibrationResolver(local_models.settings.project_root)
        cal_summary = resolver.inspect_task_calibration(
            data_id=getattr(task_meta, "data_id", None),
            active_frames=getattr(task_meta, "active_frames", []) or [],
            frame_names=getattr(task_meta, "frame_names", {}) or {},
            total_frames=int(getattr(task_meta, "total_frames", 0) or 0),
            calibration_mode=calibration_mode,
        )
        warnings.extend(cal_summary.warnings)

        compatible = bool(matched)
        if not cal_summary.has_cameras:
            compatible = False
        elif cal_summary.source == "none" and cal_summary.matched_frames == 0:
            compatible = False

        if not matched:
            summary = "No matching 3D cuboid labels found on CVAT task."
        elif not cal_summary.has_cameras:
            summary = "CVAT task ZIP has no camera images (related_images/) required by 2D->3D Frustum Auto-label."
        elif cal_summary.source == "none" and cal_summary.matched_frames == 0:
            summary = "No camera calibration found in task ZIP or .pcd headers."
        else:
            summary = f"nuScenes pipeline ready ({guideline_profile}): matched {len(matched)} CVAT label(s): {', '.join(matched)}."

        return PreflightReport(
            compatible=compatible,
            matched_labels=matched,
            warnings=warnings,
            summary=summary,
            calibration_summary=cal_summary.detail,
        )

    @staticmethod
    def _nuscenes_camera_paths(pc_path: Path) -> Dict[str, Path]:
        prefix = f"{pc_path.stem}_context_"
        files = sorted(
            p
            for p in pc_path.parent.iterdir()
            if p.is_file() and p.name.startswith(prefix) and p.suffix.lower() in _CAMERA_IMAGE_EXTS
        ) if pc_path.parent.is_dir() else []
        if not files:
            return {}
        cam_upper_map = {c.upper(): c for c in NUSC_CAMERAS}
        cams_by_len = [(c.upper(), c) for c in _NUSC_CAMERAS_BY_LEN]
        matched_paths: Dict[str, Path] = {}
        for fpath in files:
            suffix = fpath.stem[len(prefix) :].upper()
            if suffix in cam_upper_map:
                matched_paths[cam_upper_map[suffix]] = fpath
                continue
            for cu, cname in cams_by_len:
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

    @classmethod
    def _load_nuscenes_frame_calib(
        cls,
        project_root: Path,
        fidx: int,
        fpath: Path,
        task_meta: TaskMetadata,
        *,
        resolver: Optional[CalibrationResolver] = None,
        calibration_mode: str = "auto",
        camera_stems: Tuple[str, ...] = (),
    ) -> Optional[NuScenesFrameCalib]:
        active_resolver = resolver or CalibrationResolver(project_root)
        raw_name = (getattr(task_meta, "frame_names", None) or {}).get(fidx, fpath.name)
        resolved = active_resolver.resolve_frame(
            frame_idx=fidx,
            frame_name=raw_name,
            pc_path=fpath,
            data_id=getattr(task_meta, "data_id", None),
            total_frames=int(getattr(task_meta, "total_frames", 0) or 0),
            camera_stems=camera_stems,
            calibration_mode=calibration_mode,
        )
        return resolved.calib if resolved is not None else None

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
                f"Frame {fidx} ({fpath.name}) has no camera calibration. Include calib/*.json, nuScenes "
                "metadata JSONs, or CVAT/Supervisely .jpg.json sidecars in the CVAT task ZIP (or embed "
                "# NUSCENES_* in the .pcd header, or opt in to calibration_mode='nominal_nuscenes_auto')."
            )
        if not cam_images:
            raise ConfigurationError(
                f"Frame {fidx} ({fpath.name}) has no camera images under related_images/."
            )

    def _predict_nuscenes_frame(
        self,
        fidx: int,
        fpath: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        local_models: LocalModelManager,
        nusc_bundle: Tuple[NuScenesDetector2D, NuScenesFrustumPipeline],
        *,
        resolver: Optional[CalibrationResolver] = None,
    ) -> List[CuboidPrediction3D]:
        project_root = local_models.settings.project_root
        points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
        if len(points_n) == 0:
            return []

        cam_paths = self._nuscenes_camera_paths(fpath)
        cam_stems = tuple(p.stem for p in cam_paths.values())
        calibration_mode = str(params.get("calibration_mode") or "auto").strip().lower()
        calib = self._load_nuscenes_frame_calib(
            project_root,
            fidx,
            fpath,
            task_meta,
            resolver=resolver,
            calibration_mode=calibration_mode,
            camera_stems=cam_stems,
        )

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
        guideline_profile = _normalize_guideline_profile(params)
        cfg = load_tuned_config(guideline_profile=guideline_profile)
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

        backend_override, remote_target = resolve_run_on(params)
        run_on_choice = str(params.get("run_on") or "auto").strip().lower()
        device_override: Optional[str] = None
        unified_override: Optional[str] = None
        pose_override: Optional[str] = None
        if run_on_choice == "cpu":
            device_override = "cpu"
        elif run_on_choice == "gpu" and not bridge_has_local_gpu():
            local_cuda = in_container_cuda_gpu()
            if local_cuda is not None:
                backend_override = "local"
                remote_target = None
                device_override = local_cuda[0]
                unified_override, pose_override = resolve_in_container_gpu_weights(project_root)
        det2d = NuScenesDetector2D.from_env(
            project_root,
            local_models=local_models,
            enable_pose=cfg.enable_pose_branch,
            backend_override=backend_override,
            remote_target=remote_target,
            device_override=device_override,
            unified_model_override=unified_override,
            pose_model_override=pose_override,
        )
        pipeline = NuScenesFrustumPipeline(project_root, config=cfg)
        return det2d, pipeline

    def _predictions_to_shapes(
        self,
        frame_idx: int,
        preds: List[CuboidPrediction3D],
        task_meta: TaskMetadata,
        *,
        guideline_profile: str = "vf_guideline",
    ) -> List[IRRecord]:
        records: List[IRRecord] = []
        for idx, pred in enumerate(preds, start=1):
            matched_label = (
                _resolve_3d_label(pred.cls_type, task_meta.labels)
                if _labelled(pred, guideline_profile)
                else None
            )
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

        guideline_profile = _normalize_guideline_profile(params)
        nusc_bundle = self._build_nuscenes_pipeline(params, local_models)
        preds = self._predict_nuscenes_frame(
            frame_idx, image_path, task_meta, params, local_models, nusc_bundle
        )
        return self._predictions_to_shapes(
            frame_idx, preds, task_meta, guideline_profile=guideline_profile
        )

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

        output_mode = str(params.get("output_mode") or "tracks")
        guideline_profile = _normalize_guideline_profile(params)
        nuscenes_native = guideline_profile == "nuscenes_native"
        det2d, pipeline = nusc_bundle = self._build_nuscenes_pipeline(params, local_models)
        pipeline.reset()

        all_shape_recs: List[IRRecord] = []
        tracks_by_id: Dict[int, List[Tuple[int, str, CuboidPrediction3D]]] = {}
        max_frame_idx = max((f for f, _ in frames), default=0)
        preds_by_frame: Dict[int, List[CuboidPrediction3D]] = {}

        project_root = local_models.settings.project_root
        global_conf = float(params.get("confidence", 0.0) or 0.0)
        calibration_mode = str(params.get("calibration_mode") or "auto").strip().lower()
        calib_resolver = CalibrationResolver(project_root)

        frame_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]] = []
        bev_cache: Dict[int, np.ndarray] = {}
        fill_points: Dict[int, np.ndarray] = {}
        static_fill = bool(params.get("static_fill", True)) and bool(pipeline.config.static_fill_classes)
        shape_heading = bool(pipeline.config.shape_heading_classes) and pipeline.config.enable_sequence_tracking
        occlusion_rule = (
            (not nuscenes_native)
            and pipeline.config.occlusion_rule
            and pipeline.config.enable_sequence_tracking
        )
        fit_ground = bool(params.get("fit_ground", True)) and bool(pipeline.config.fit_ground)
        fit_ground_tilt = bool(getattr(pipeline.config, "fit_ground_tilt", True)) and (not nuscenes_native)
        ground_points: Dict[int, np.ndarray] = {}

        # When using a remote GPU backend, batch-upload the whole sequence's JPGs once (~0 extra RAM)
        # instead of triggering one network round-trip per frame.
        precomputed_dets: Optional[Dict[int, Dict[str, Any]]] = None
        if det2d.prefers_batch and frames:
            if should_cancel is not None and should_cancel():
                raise CancelledError("nuScenes 3D sequence cancelled by user.")
            seq_cam_paths: Dict[int, Dict[str, Path]] = {}
            for fidx, fpath in frames:
                cpaths = self._nuscenes_camera_paths(fpath)
                if cpaths:
                    seq_cam_paths[fidx] = cpaths
            if seq_cam_paths:
                logger.info(
                    "Running batched remote 2D perception for %d frames (%d camera images)...",
                    len(seq_cam_paths),
                    sum(len(v) for v in seq_cam_paths.values()),
                )
                precomputed_dets = det2d.detect_sequence_paths(seq_cam_paths)

        for fidx, fpath in frames:
            if should_cancel is not None and should_cancel():
                raise CancelledError("nuScenes 3D sequence cancelled by user.")
            points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
            if len(points_n) == 0:
                if on_frame_complete is not None:
                    on_frame_complete(fidx, [])
                continue

            cpaths = self._nuscenes_camera_paths(fpath)
            cam_stems = tuple(p.stem for p in cpaths.values())
            calib = self._load_nuscenes_frame_calib(
                project_root,
                fidx,
                fpath,
                task_meta,
                resolver=calib_resolver,
                calibration_mode=calibration_mode,
                camera_stems=cam_stems,
            )
            if precomputed_dets is not None:
                self._require_full_frame(fidx, fpath, calib, cpaths)  # type: ignore[arg-type]
                dets_by_cam = precomputed_dets.pop(fidx, {})
            else:
                cam_images = self._collect_nuscenes_camera_images(fpath)
                self._require_full_frame(fidx, fpath, calib, cam_images)
                dets_by_cam = {cn: det2d.detect_image(im) for cn, im in cam_images.items()}
            assert calib is not None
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
            if fit_ground or bool(getattr(pipeline.config, "enable_joint_track_refiner", False)):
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
                    fidx, path_map[fidx], task_meta, params, local_models, nusc_bundle, resolver=calib_resolver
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
        cleanup_cfg = SequenceCleanupConfig(
            track_min_mean_conf={
                **DEFAULT_TRACK_MIN_MEAN_CONF,
                **(getattr(pipeline.config, "track_min_mean_conf", None) or {}),
            }
        )
        preds_by_frame = postprocess_sequence(
            preds_by_frame,
            anchor_refine=bool(params.get("track_anchor_refine", True)),
            filter_tracks=True,
            config=cleanup_cfg,
            asymmetric_overlaps=bool(getattr(pipeline.config, "asymmetric_overlap_resolution", False)),
        )
        path_map = dict(frames)
        frame_calibs = {f: cal for f, cal, _c in frame_records}
        image_getter = cached_image_getter(lambda f, cam: self._nuscenes_camera_paths(path_map[f]).get(cam))
        if (not nuscenes_native) and pipeline.config.barrier_fence_margin > 0.0:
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
        # Official nuScenes and VF guideline both include the seated rider inside the cycle box:
        # VF uses margin 0.3 m; nuScenes native uses margin 0.0 m (only inside the cycle's own footprint).
        rider_margin = float(getattr(pipeline.config, "rider_absorb_margin_m", -1.0))
        if rider_margin > -1.0:
            preds_by_frame = absorb_riders(preds_by_frame, margin_m=rider_margin)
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
            heading_voter = resolve_camera_heading_voter(
                project_root,
                backend=pipeline.config.camera_heading_backend,
                explicit_weights=pipeline.config.camera_heading_weights or None,
            )
            if heading_voter is not None:
                camera_vote = make_camera_vote(heading_voter, frame_calibs, image_getter)
        if shape_heading or camera_vote is not None:
            preds_by_frame, n_turned = orient_standing_tracks(
                preds_by_frame,
                fill_points,
                {f: cal.T_lidar_to_global for f, cal, _c in frame_records},
                pipeline.config.shape_heading_classes if shape_heading else [],
                ShapeHeadingConfig(
                    min_diff_m=pipeline.config.shape_heading_min_diff_m,
                    camera_margin=pipeline.config.camera_heading_margin,
                    camera_weighted=pipeline.config.camera_heading_weighted,
                    max_spread_m=pipeline.config.heading_standing_spread_m,
                    spread_quantile=pipeline.config.heading_standing_quantile,
                ),
                camera_classes=pipeline.config.camera_heading_classes,
                camera_vote=camera_vote,
            )
            logger.info("Heading of standing tracks: %d boxes turned to face the vehicle's front", n_turned)
        if bool(getattr(pipeline.config, "enable_joint_track_refiner", False)) and pipeline.config.enable_sequence_tracking:
            jr_cfg = joint_refiner_config_from_pipeline(pipeline.config)
            preds_by_frame, jr_stats = refine_tracks_jointly(
                preds_by_frame,
                ground_points,
                {f: cal.T_lidar_to_global for f, cal, _c in frame_records},
                pipeline.config.class_priors,
                pipeline.config.size_bounds,
                cfg=jr_cfg,
                frame_times_s={
                    f: (float(cal.timestamp) * 1e-6 if cal.timestamp > 0 else 0.5 * idx)
                    for idx, (f, cal, _c) in enumerate(frame_records)
                },
            )
            logger.info("Joint L-BFGS track refiner: %s", jr_stats)
        if occlusion_rule:
            # Guideline 4.2: one id per object while it is hidden for at most 6 keyframes (interpolated, occluded),
            # a new id after a longer gap. Before the fit ground, so the interpolated boxes land on the road too.
            occ_cfg = OcclusionConfig(
                max_occluded_frames=pipeline.config.max_occluded_frames,
                rescue_classes=tuple(pipeline.config.stitch_rescue_classes),
                use_hermite=bool(getattr(pipeline.config, "enable_hermite_interp", False)),
            )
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
                tilt=fit_ground_tilt,
            )
            ground_points.clear()
            logger.info("Fit ground (tilt=%s): %d boxes moved onto the road", fit_ground_tilt, n_grounded)
        barrier_shift = float(getattr(pipeline.config, "barrier_radial_shift_m", 0.0) or 0.0)
        if abs(barrier_shift) > 1e-6:
            preds_by_frame = shift_boxes_radially(preds_by_frame, {"barrier": barrier_shift})
        if pipeline.config.size_floor_factors and pipeline.config.enable_sequence_tracking:
            preds_by_frame, n_grown = floor_box_sizes(
                preds_by_frame,
                pipeline.config.class_priors,
                pipeline.config.size_floor_factors,
                centre_classes=() if fit_ground else pipeline.config.size_floor_centre_classes,
                fixed_classes=pipeline.config.prior_size_classes,
            )
            logger.info("Size floor: %d boxes grown to their class prior", n_grown)
        if pipeline.config.label_min_track_score and pipeline.config.enable_sequence_tracking:
            preds_by_frame, n_low, n_low_boxes = drop_low_score_tracks(
                preds_by_frame, pipeline.config.label_min_track_score
            )
            logger.info("Labelling threshold: %d low-score tracks (%d boxes) left out", n_low, n_low_boxes)
        if bool(getattr(pipeline.config, "enable_track_conf_calibration", False)) and pipeline.config.enable_sequence_tracking:
            preds_by_frame = calibrate_track_confidence(
                preds_by_frame,
                mean_blend=float(getattr(pipeline.config, "track_conf_mean_blend", 0.8)),
                len_full=int(getattr(pipeline.config, "track_conf_len_full", 6)),
                len_power=float(getattr(pipeline.config, "track_conf_len_power", 0.50)),
                interp_scale=float(getattr(pipeline.config, "track_conf_interp_scale", 0.80)),
                zero_pts_scale=float(getattr(pipeline.config, "track_conf_zero_pts_scale", 0.70)),
            )

        for fidx, _fpath in frames:
            preds = preds_by_frame.get(fidx, [])
            if output_mode == "tracks":
                for pred in preds:
                    matched_label = (
                        _resolve_3d_label(pred.cls_type, task_meta.labels)
                        if _labelled(pred, guideline_profile)
                        else None
                    )
                    if matched_label is None:
                        continue
                    tid = pred.track_id if pred.track_id > 0 else -(len(tracks_by_id) + 1)
                    tracks_by_id.setdefault(tid, []).append((fidx, matched_label, pred))
            else:
                all_shape_recs.extend(
                    self._predictions_to_shapes(
                        fidx, preds, task_meta, guideline_profile=guideline_profile
                    )
                )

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
