"""3D LiDAR cuboid detection adapter backed by Pose-Frustum-3D (native) or optional isolated worker."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.backends.isolated_worker import IsolatedWorkerRunner
from app.backends.local_models import LocalModelManager
from app.core.enums import AnnotationMethod, BackendType, DataType, ShapeType
from app.core.exceptions import CancelledError, ConfigurationError
from app.core.ir import CanonicalShape, CanonicalTrack, IRRecord, TrackedKeyframe
from app.cvat.task_service import CVATLabelInfo, TaskMetadata
from app.modules.base_adapter import (
    AdapterCapability,
    ModuleAdapter,
    ParameterSpec,
    PreflightReport,
)
from app.modules.lidar_3d.nuscenes_detector2d import NuScenesDetector2D
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config
from app.modules.lidar_3d.nuscenes_tracker import FrameCandidate3D, NuScenesGlobalTracker
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NuScenesFrameCalib,
    NuScenesMultiCamPoseFrustumEngine,
    load_nuscenes_sidecar,
    load_nuscenes_sidecar_index,
    parse_nuscenes_pcd_header,
)
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    PoseFrustum3DEngine,
    ensure_pose_frustum_on_path,
    find_pose_frustum_root,
    lidar_only_cuboids,
    load_pointcloud_and_calib,
)
from app.modules.lidar_3d.ego_motion import bev_keypoints, estimate_sequence_poses
from app.modules.lidar_3d.sequence_postprocess import postprocess_sequence
from app.modules.lidar_3d.track_keyframes import DEFAULT_CENTER_M, KeyframeTolerance, select_keyframes
from app.modules.lidar_3d.qc_rules import (
    QCConfig,
    cvat_cuboid_to_box7,
    low_confidence_cut,
    parse_lqs_score,
    size_clamp_status,
)

logger = logging.getLogger(__name__)

_CLASS_SYNONYMS: Dict[str, List[str]] = {
    "car": ["car", "vehicle", "automobile", "sedan", "suv", "van", "truck"],
    "van": ["van", "minivan", "car", "vehicle"],
    "truck": ["truck", "lorry", "heavy_vehicle", "bus", "van", "car", "vehicle"],
    "bus": ["bus", "truck", "vehicle"],
    "pedestrian": ["pedestrian", "person", "human", "walker", "vru"],
    "cyclist": ["cyclist", "bicycle", "bike", "bicyclist", "rider", "motorcycle", "motorbike", "vru"],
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


def _prelabel_attributes(pred: CuboidPrediction3D) -> Dict[str, str]:
    """Prediction attributes plus ``size_clamped`` (min / max / none) for the reviewer."""
    attrs = dict(pred.attributes or {})
    try:
        box = cvat_cuboid_to_box7(pred.cuboid_points)
        attrs["size_clamped"] = size_clamp_status(pred.cls_type, box)
    except (IndexError, TypeError, ValueError):
        pass
    return attrs


_KEYFRAME_TOLERANCE_RANGE = (0.05, 1.0)

TrackItem = Tuple[int, str, CuboidPrediction3D]   # (frame, CVAT label, prediction)


@dataclass(frozen=True)
class TrackOutputStats:
    """How many observed boxes became track keyframes."""

    boxes: int
    keyframes: int
    review_keyframes: int   # kept inside a run for review: a flag change or a track's least confident box


def keyframe_tolerance_from_params(params: Dict[str, Any]) -> Optional[KeyframeTolerance]:
    """Tolerance for sparse keyframes, or ``None`` to write every observed frame as a keyframe."""
    if not bool(params.get("sparse_keyframes", True)):
        return None
    raw = params.get("keyframe_tolerance_m")
    try:
        center_m = DEFAULT_CENTER_M if raw in (None, "") else float(raw)
    except (TypeError, ValueError):
        logger.warning("Ignoring keyframe_tolerance_m=%r; using %.2f m.", raw, DEFAULT_CENTER_M)
        center_m = DEFAULT_CENTER_M
    lo, hi = _KEYFRAME_TOLERANCE_RANGE
    return KeyframeTolerance.scaled(min(hi, max(lo, center_m)))


def _lqs_score(pred: CuboidPrediction3D) -> Optional[float]:
    return parse_lqs_score((pred.attributes or {}).get("lqs_score"))


# Besides its shape, what a reviewer reads off a prelabel. CVAT shows a keyframe's occluded flag and
# attributes on the frames after it until the next keyframe, so a change of any of them starts one.
_REVIEW_ATTRIBUTES = ("lqs_flag", "lqs_action", "size_clamped")


def _review_state(pred: CuboidPrediction3D, attributes: Dict[str, str], cut: float) -> Tuple[Any, ...]:
    score = _lqs_score(pred)
    flags = tuple(attributes.get(name) for name in _REVIEW_ATTRIBUTES)
    return (bool(pred.occluded), *flags, score is not None and score < cut)


def _least_confident_frame(items: List[TrackItem]) -> Optional[int]:
    """Frame of the track's lowest score, the earliest on a tie: where QC reports the track."""
    scored = [(s, f) for f, _l, p in items if (s := _lqs_score(p)) is not None]
    return min(scored)[1] if scored else None


def _run_keyframes(
    run: List[TrackItem],
    attributes: List[Dict[str, str]],
    cut: float,
    least_confident: Optional[int],
    tolerance: Optional[KeyframeTolerance],
) -> Tuple[List[int], int]:
    """Indices of a run's boxes to write as keyframes, and how many inside the run are kept for review."""
    states = [_review_state(p, a, cut) for (_f, _l, p), a in zip(run, attributes)]
    review = {i for i in range(1, len(run)) if states[i] != states[i - 1]}
    review |= {i for i, (f, _l, _p) in enumerate(run) if f == least_confident}
    inner = len(review - {0, len(run) - 1})
    if tolerance is None:
        return list(range(len(run))), inner
    frames = [f for f, _l, _p in run]
    points = [p.cuboid_points for _f, _l, p in run]
    return select_keyframes(frames, points, tolerance, must_keep=review), inner


def _consecutive_runs(items: List[TrackItem]) -> List[List[TrackItem]]:
    """Split a track's frame-sorted items wherever a frame is missing."""
    runs: List[List[TrackItem]] = []
    for item in items:
        if runs and item[0] == runs[-1][-1][0] + 1:
            runs[-1].append(item)
        else:
            runs.append([item])
    return runs


def _keyframe(
    frame: int, pred: CuboidPrediction3D, attributes: Dict[str, str], *, outside: bool = False,
) -> TrackedKeyframe:
    return TrackedKeyframe(
        frame=frame,
        shape_type=ShapeType.CUBOID,
        points=pred.cuboid_points,
        outside=outside,
        occluded=pred.occluded,
        attributes=attributes,
    )


def build_track_records(
    tracks_by_id: Dict[int, List[TrackItem]],
    max_frame_idx: int,
    *,
    module_id: str,
    tolerance: Optional[KeyframeTolerance],
) -> Tuple[List[CanonicalTrack], TrackOutputStats]:
    """CVAT tracks from per-frame predictions grouped by track id.

    Each run of consecutive frames keeps the keyframes CVAT needs to rebuild the run within
    ``tolerance`` (every frame when it is ``None``). On top of that, a box whose review state
    (occluded, ``lqs_flag``, ``lqs_action``, ``size_clamped``, low confidence) differs from the
    box before it starts a keyframe, so CVAT shows the pipeline's flags on exactly the frames
    they belong to; and each track's least confident box stays a keyframe, so QC's
    ``prelabel_hint`` reports a track at the same frame as without thinning. Low confidence is
    the bottom 15% of the job's box scores, kept between 0.10 and 0.40. A run ending before the
    last frame is closed by an outside keyframe.
    """
    scores = [s for items in tracks_by_id.values() for _f, _l, p in items if (s := _lqs_score(p)) is not None]
    cut = low_confidence_cut(scores, QCConfig())
    records: List[CanonicalTrack] = []
    boxes = keyframes = review_kept = 0
    for tid, items in sorted(tracks_by_id.items()):
        ordered = sorted(items, key=lambda x: x[0])
        least_confident = _least_confident_frame(ordered)
        kfs: List[TrackedKeyframe] = []
        for run in _consecutive_runs(ordered):
            attributes = [_prelabel_attributes(p) for _f, _l, p in run]
            keep, review = _run_keyframes(run, attributes, cut, least_confident, tolerance)
            kfs.extend(_keyframe(run[i][0], run[i][2], attributes[i]) for i in keep)
            boxes, keyframes, review_kept = boxes + len(run), keyframes + len(keep), review_kept + review
            last_frame, _lbl, last_pred = run[-1]
            if last_frame < max_frame_idx:
                kfs.append(_keyframe(last_frame + 1, last_pred, {}, outside=True))
        if kfs:
            records.append(CanonicalTrack(
                track_key=f"pf3d_{tid}", label=ordered[0][1], keyframes=kfs, attributes={}, source_module=module_id,
            ))
    return records, TrackOutputStats(boxes, keyframes, review_kept)


class Lidar3DDetectionAdapter(ModuleAdapter):
    """3D Point Cloud cuboid adapter powered by Pose-Frustum-3D (with optional isolated worker override)."""

    module_id = "det_lidar_3d"
    display_name = "3D Object Detection / Cuboids (Pose-Frustum-3D / LiDAR)"
    method = AnnotationMethod.DETECTION_3D
    supported_data_types = [DataType.POINTCLOUD_3D]
    supported_backends = [BackendType.LOCAL]
    output_shape_types = [ShapeType.CUBOID]
    uses_sequential_pipeline = True

    _PARAMETERS = [
        ParameterSpec(
            name="sensor_profile",
            label="Sensor / Dataset Profile",
            type="select",
            default="auto",
            options=["auto", "kitti", "nuscenes"],
            description="Selects KITTI forward-facing Velodyne or nuScenes 360-degree 6-camera LIDAR_TOP calibration & projection.",
            when_to_use="Keep 'auto' to detect nuScenes vs KITTI automatically, or force 'nuscenes' for nuScenes tasks.",
        ),
        ParameterSpec(
            name="inference_mode",
            label="3D Fusion Mode",
            type="select",
            default="auto",
            options=["auto", "multimodal_only", "lidar_only"],
            description="Auto runs Pose-Frustum-3D Dual-Branch when CVAT context_image exists and falls back to LiDAR-only L-Shape otherwise.",
            when_to_use="Keep 'auto' for general CVAT 3D tasks; use 'lidar_only' for pure point clouds without camera images.",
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
            name="sparse_keyframes",
            label="Sparse Track Keyframes",
            type="bool",
            default=True,
            description=(
                "Writes a track keyframe only where CVAT's interpolation would drift from the pipeline box "
                "past the tolerance, where the pipeline's review flags change (quality flag, clamped size, "
                "low confidence) and at each track's least confident box; CVAT interpolates the frames between, "
                "so a fix on one keyframe carries over to the frames around it."
            ),
            when_to_use="Keep enabled for tracks; disable to write every observed frame as a keyframe.",
        ),
        ParameterSpec(
            name="keyframe_tolerance_m",
            label="Keyframe Tolerance (m)",
            type="float",
            default=DEFAULT_CENTER_M,
            min=_KEYFRAME_TOLERANCE_RANGE[0],
            max=_KEYFRAME_TOLERANCE_RANGE[1],
            step=0.05,
            description=(
                "How far the interpolated box center may drift from the pipeline box before another keyframe "
                "is written. Heading and size tolerances follow it: 5 degrees and 0.10 m at 0.20 m."
            ),
            when_to_use="Raise for fewer keyframes, lower to follow the pipeline boxes more closely.",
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
            description="Global minimum confidence floor (0.0 uses tuned per-class thresholds on nuScenes, 0.32 default on KITTI).",
            when_to_use="Leave at 0.0 for nuScenes tuned per-class thresholds, or raise to filter low-confidence cuboids.",
        ),
        ParameterSpec(
            name="min_vehicle_points",
            label="Min LiDAR Points (Vehicles)",
            type="int",
            default=0,
            min=0,
            max=500,
            step=5,
            description="Drop vehicle cuboids with fewer than N LiDAR points (0 = auto: 50+ pts in LiDAR-only mode, tuned defaults on nuScenes/KITTI).",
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
                "How pedestrian / cyclist heading is decided from the pose (nuScenes 6-camera profile). "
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
            name="sensor_height",
            label="LiDAR Sensor Height (m)",
            type="float",
            default=1.73,
            min=0.50,
            max=3.50,
            step=0.05,
            description="Nominal LiDAR height above ground plane for RANSAC ground removal (KITTI default: 1.73m).",
            when_to_use="Adjust if your vehicle's LiDAR roof mount is higher/lower than KITTI (1.73m).",
        ),
        ParameterSpec(
            name="include_heading_pointer",
            label="Include 3D Heading Arrow Cuboid",
            type="bool",
            default=False,
            description="Adds a thin auxiliary cuboid protruding from each object's front face to visualize yaw.",
            when_to_use="Leave off for clean benchmark labels; enable when visually reviewing heading direction.",
        ),
        ParameterSpec(
            name="calib_path",
            label="Custom KITTI Calibration File (optional)",
            type="string",
            default="",
            description="Optional local path to a KITTI calib.txt file overriding embedded .pcd # CALIB_* headers.",
            when_to_use="Leave blank to use embedded .pcd calibration headers or default KITTI calibration.",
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

    def _resolve_weights(self, local_models: LocalModelManager) -> Tuple[Path, Path]:
        pf_root = find_pose_frustum_root(local_models.settings.project_root)
        seg_w = local_models.settings.weights_dir / "yolov8s-seg.pt"
        pose_w = local_models.settings.weights_dir / "yolov8s-pose.pt"
        if not seg_w.is_file() and pf_root is not None:
            seg_w = pf_root / "weights" / "yolov8s-seg.pt"
        if not pose_w.is_file() and pf_root is not None:
            pose_w = pf_root / "weights" / "yolov8s-pose.pt"
        return seg_w, pose_w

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
                "Dual-Branch Pose-Frustum-3D cuboid detector supporting KITTI and nuScenes 6-camera 360° "
                "(Branch A: L-Shape vehicles; Branch B: Pose-Guided 3D VRU + 3D MOT) with LiDAR-only fallback."
            ),
            when_to_use=(
                "Use on exterior 3D LiDAR CVAT tasks (KITTI or nuScenes .pcd/.bin, with or without related RGB context images) "
                "to generate 3D cuboid shapes or tracks."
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
        return PreflightReport(
            compatible=bool(matched),
            matched_labels=matched,
            warnings=warnings,
            summary=(
                f"Pose-Frustum-3D ready: matched {len(matched)} CVAT label(s): {', '.join(matched)}."
                if matched
                else "No matching 3D cuboid labels found on CVAT task."
            ),
        )

    def _is_nuscenes(
        self,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        local_models: LocalModelManager,
        first_pc_path: Optional[Path] = None,
    ) -> bool:
        profile = str(params.get("sensor_profile") or "auto").strip().lower()
        if profile == "nuscenes":
            return True
        if profile == "kitti":
            return False

        project_root = local_models.settings.project_root
        sidecar_idx = load_nuscenes_sidecar_index(project_root)
        if sidecar_idx:
            for fname in task_meta.frame_names.values():
                if _strip_pc_stem(fname) in sidecar_idx:
                    return True
        if first_pc_path is not None and first_pc_path.is_file():
            try:
                head = first_pc_path.read_bytes()[:4096]
                if b"# NUSCENES_" in head:
                    return True
            except OSError:
                pass
        tname = task_meta.task_name.lower()
        if "nuscenes" in tname or "nusc" in tname:
            return True
        return False

    @staticmethod
    def _collect_nuscenes_camera_images(pc_path: Path) -> Dict[str, np.ndarray]:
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

        images: Dict[str, np.ndarray] = {}
        for cname, fpath in matched_paths.items():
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

    def _predict_nuscenes_frame(
        self,
        fidx: int,
        fpath: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        local_models: LocalModelManager,
        nusc_bundle: Optional[Tuple[NuScenesDetector2D, NuScenesFrustumPipeline]],
    ) -> List[CuboidPrediction3D]:
        project_root = local_models.settings.project_root
        points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
        if len(points_n) == 0:
            return []

        calib = self._load_nuscenes_frame_calib(project_root, fidx, fpath, task_meta)

        cam_images = self._collect_nuscenes_camera_images(fpath)
        mode = str(params.get("inference_mode") or "auto")
        confidence = float(params.get("confidence", 0.0) or 0.0)
        include_heading = bool(params.get("include_heading_pointer", False))
        sensor_height = calib.lidar_height if calib is not None else float(params.get("sensor_height", 1.84))

        if mode == "lidar_only" or (mode == "auto" and (calib is None or not cam_images)):
            if mode == "auto" and (calib is None or not cam_images):
                logger.warning(
                    "nuScenes frame %s (%s): missing calib or camera images; using LiDAR-only L-Shape fallback.",
                    fidx,
                    fpath.name,
                )
            ensure_pose_frustum_on_path(project_root)
            min_veh_pts = max(0, int(params.get("min_vehicle_points") or 0))
            return lidar_only_cuboids(
                points_n,
                sensor_height=sensor_height,
                confidence=(confidence if confidence > 0.0 else 0.30),
                include_heading=include_heading,
                x_range=(-50.0, 50.0),
                y_range=(-50.0, 50.0),
                eps=0.65,
                min_samples=6,
                min_cluster_pts=10,
                min_vehicle_pts=(min_veh_pts if min_veh_pts > 0 else 50),
            )

        if calib is None or not cam_images:
            raise ConfigurationError(
                f"nuScenes multimodal_only requires calibration and surround camera images for frame {fidx}."
            )
        assert nusc_bundle is not None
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

    def _build_nuscenes_engine(
        self,
        params: Dict[str, Any],
        local_models: LocalModelManager,
    ) -> NuScenesMultiCamPoseFrustumEngine:
        seg_w, pose_w = self._resolve_weights(local_models)
        return NuScenesMultiCamPoseFrustumEngine(
            project_root=local_models.settings.project_root,
            seg_weights=seg_w,
            pose_weights=pose_w,
            confidence=float(params.get("confidence", 0.30) or 0.30),
            enable_pose_branch=bool(params.get("enable_pose_branch", True)),
            enable_anti_flip=bool(params.get("enable_anti_flip", True)),
            include_heading_pointer=bool(params.get("include_heading_pointer", False)),
        )

    def _build_engine(
        self,
        params: Dict[str, Any],
        local_models: LocalModelManager,
    ) -> PoseFrustum3DEngine:
        seg_w, pose_w = self._resolve_weights(local_models)
        calib_raw = str(params.get("calib_path") or "").strip()
        calib_p = Path(calib_raw).expanduser() if calib_raw else None
        conf_val = float(params.get("confidence") or 0.0)
        return PoseFrustum3DEngine(
            project_root=local_models.settings.project_root,
            seg_weights=seg_w,
            pose_weights=pose_w,
            confidence=(conf_val if conf_val > 0.0 else 0.32),
            enable_pose_branch=bool(params.get("enable_pose_branch", True)),
            enable_anti_flip=bool(params.get("enable_anti_flip", True)),
            enable_ground_snap=True,
            enable_rider_bike_coupling=True,
            include_heading_pointer=bool(params.get("include_heading_pointer", False)),
            sensor_height=float(params.get("sensor_height", 1.73)),
            calib_path=calib_p,
            min_vehicle_pts=max(0, int(params.get("min_vehicle_points") or 0)),
        )

    def _predictions_to_shapes(
        self,
        frame_idx: int,
        preds: List[CuboidPrediction3D],
        task_meta: TaskMetadata,
    ) -> List[IRRecord]:
        records: List[IRRecord] = []
        for idx, pred in enumerate(preds, start=1):
            matched_label = _resolve_3d_label(pred.cls_type, task_meta.labels)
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
                    attributes=_prelabel_attributes(pred),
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
                        attributes=pred.attributes,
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

        if self._is_nuscenes(task_meta, params, local_models, first_pc_path=image_path):
            mode = str(params.get("inference_mode") or "auto")
            nusc_bundle = None if mode == "lidar_only" else self._build_nuscenes_pipeline(params, local_models)
            preds = self._predict_nuscenes_frame(
                frame_idx, image_path, task_meta, params, local_models, nusc_bundle
            )
            return self._predictions_to_shapes(frame_idx, preds, task_meta)

        engine = self._build_engine(params, local_models)
        mode = str(params.get("inference_mode") or "auto")
        preds = engine.predict_pointcloud(frame_idx, image_path, mode=mode)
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

        first_path = frames[0][1] if frames else None
        use_nuscenes = self._is_nuscenes(task_meta, params, local_models, first_pc_path=first_path)
        mode = str(params.get("inference_mode") or "auto")
        output_mode = str(params.get("output_mode") or "tracks")

        nusc_bundle: Optional[Tuple[NuScenesDetector2D, NuScenesFrustumPipeline]] = None
        kitti_engine: Optional[PoseFrustum3DEngine] = None
        if use_nuscenes:
            if mode != "lidar_only":
                nusc_bundle = self._build_nuscenes_pipeline(params, local_models)
                nusc_bundle[1].reset()
        else:
            kitti_engine = self._build_engine(params, local_models)
            kitti_engine.reset_tracking()

        all_shape_recs: List[IRRecord] = []
        tracks_by_id: Dict[int, List[Tuple[int, str, CuboidPrediction3D]]] = {}
        max_frame_idx = max((f for f, _ in frames), default=0)
        preds_by_frame: Dict[int, List[CuboidPrediction3D]] = {}

        if use_nuscenes and mode != "lidar_only":
            assert nusc_bundle is not None
            det2d, pipeline = nusc_bundle
            project_root = local_models.settings.project_root
            global_conf = float(params.get("confidence", 0.0) or 0.0)
            include_heading = bool(params.get("include_heading_pointer", False))

            multimodal_records: List[Tuple[int, NuScenesFrameCalib, List[FrameCandidate3D]]] = []
            fallback_preds: Dict[int, List[CuboidPrediction3D]] = {}
            bev_cache: Dict[int, np.ndarray] = {}

            for fidx, fpath in frames:
                if should_cancel is not None and should_cancel():
                    raise CancelledError("Pose-Frustum-3D sequence cancelled by user.")
                points_n, _ = load_pointcloud_and_calib(fpath, profile="nuscenes")
                if len(points_n) == 0:
                    fallback_preds[fidx] = []
                    if on_frame_complete is not None:
                        on_frame_complete(fidx, [])
                    continue

                calib = self._load_nuscenes_frame_calib(project_root, fidx, fpath, task_meta)

                cam_images = self._collect_nuscenes_camera_images(fpath)
                if calib is None or not cam_images:
                    if mode == "multimodal_only":
                        raise ConfigurationError(
                            f"nuScenes multimodal_only requires calibration and surround camera images for frame {fidx}."
                        )
                    logger.warning(
                        "nuScenes frame %s (%s): missing calib or camera images; using LiDAR-only fallback.",
                        fidx,
                        fpath.name,
                    )
                    ensure_pose_frustum_on_path(project_root)
                    sensor_h = calib.lidar_height if calib is not None else float(params.get("sensor_height", 1.84))
                    min_veh_pts = max(0, int(params.get("min_vehicle_points") or 0))
                    fallback_preds[fidx] = lidar_only_cuboids(
                        points_n,
                        sensor_height=sensor_h,
                        confidence=(global_conf if global_conf > 0.0 else 0.30),
                        include_heading=include_heading,
                        x_range=(-50.0, 50.0),
                        y_range=(-50.0, 50.0),
                        eps=0.65,
                        min_samples=6,
                        min_cluster_pts=10,
                        min_vehicle_pts=(min_veh_pts if min_veh_pts > 0 else 50),
                    )
                    if on_frame_complete is not None:
                        on_frame_complete(fidx, [])
                    continue

                dets_by_cam = {cn: det2d.detect_image(im) for cn, im in cam_images.items()}
                cands = pipeline.extract_frame_candidates(
                    points_n,
                    calib,
                    dets_by_cam,
                    global_confidence_floor=global_conf,
                )
                multimodal_records.append((fidx, calib, cands))
                bev_cache[fidx] = bev_keypoints(points_n)
                if on_frame_complete is not None:
                    on_frame_complete(fidx, [])

            if (
                bool(params.get("estimate_ego_motion", True))
                and len(multimodal_records) >= 2
                and all(cal.T_lidar_to_global is None for _f, cal, _c in multimodal_records)
            ):
                poses, inliers = estimate_sequence_poses(
                    [bev_cache[f] for f, _cal, _cands in multimodal_records]
                )
                for (_f, cal, _cands), pose in zip(multimodal_records, poses):
                    cal.T_lidar_to_global = pose
                mean_inl = float(np.mean(inliers[1:])) if len(inliers) > 1 else 1.0
                total_dist = float(np.linalg.norm(poses[-1][:2, 3]))
                logger.info(
                    "Estimated LiDAR ego-motion across %d frames: mean_inlier=%.3f, net_dist=%.2fm",
                    len(multimodal_records),
                    mean_inl,
                    total_dist,
                )

            if pipeline.config.enable_sequence_tracking and multimodal_records:
                refined_map = NuScenesGlobalTracker(pipeline.config).refine_sequence(multimodal_records)
            else:
                path_map = dict(frames)
                refined_map = {
                    fidx: self._predict_nuscenes_frame(
                        fidx, path_map[fidx], task_meta, params, local_models, nusc_bundle
                    )
                    for fidx, _cal, _cands in multimodal_records
                }

            for fidx, _fpath in frames:
                preds_by_frame[fidx] = fallback_preds.get(fidx, refined_map.get(fidx, []))
        else:
            for fidx, fpath in frames:
                if should_cancel is not None and should_cancel():
                    raise CancelledError("Pose-Frustum-3D sequence cancelled by user.")
                if use_nuscenes:
                    preds = self._predict_nuscenes_frame(
                        fidx, fpath, task_meta, params, local_models, nusc_bundle
                    )
                else:
                    assert kitti_engine is not None
                    preds = kitti_engine.predict_pointcloud(fidx, fpath, mode=mode)
                preds_by_frame[fidx] = preds
                if on_frame_complete is not None:
                    frame_recs = self._predictions_to_shapes(fidx, preds, task_meta)
                    on_frame_complete(fidx, frame_recs)

        # Anchor-frame refinement, then (nuScenes multimodal only, where the confidences are
        # calibrated) dropping weak tracks, then removing boxes that collide in a frame.
        preds_by_frame = postprocess_sequence(
            preds_by_frame,
            anchor_refine=bool(params.get("track_anchor_refine", True)),
            filter_tracks=bool(use_nuscenes and mode != "lidar_only"),
        )

        for fidx, _fpath in frames:
            preds = preds_by_frame.get(fidx, [])
            if output_mode == "tracks":
                for pred in preds:
                    matched_label = _resolve_3d_label(pred.cls_type, task_meta.labels)
                    if matched_label is None:
                        continue
                    tid = pred.track_id if pred.track_id > 0 else -(len(tracks_by_id) + 1)
                    tracks_by_id.setdefault(tid, []).append((fidx, matched_label, pred))
            else:
                all_shape_recs.extend(self._predictions_to_shapes(fidx, preds, task_meta))

        if output_mode != "tracks":
            return all_shape_recs

        track_records, stats = build_track_records(
            tracks_by_id,
            max_frame_idx,
            module_id=self.module_id,
            tolerance=keyframe_tolerance_from_params(params),
        )
        logger.info(
            "Track keyframes: %d boxes -> %d keyframes (%d kept for review: a flag change or a track's "
            "least confident box).",
            stats.boxes,
            stats.keyframes,
            stats.review_keyframes,
        )
        return list(track_records)
