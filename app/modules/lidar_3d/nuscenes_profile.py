"""nuScenes 3D sensor profile, calibration serialization, and 6-camera Pose-Frustum-3D runner.

Handles the coordinate system differences between nuScenes ``LIDAR_TOP`` and KITTI Velodyne:
- nuScenes uses 360-degree 6-camera surroundings and 5-column ``.pcd.bin`` files.
- ``pose-frustum-3d`` assumes KITTI's forward-facing ``+X`` axis and hardcoded ``(375, 1242)`` image
  bounds in ``compute_2d_reprojection_iou``. We rotate each camera's LiDAR slice into a virtual
  camera-forward ``+X`` frame, run ``AdaptiveDualBranchPipeline`` per camera without fake LiDAR
  discovery, project predictions back into the original ``LIDAR_TOP`` frame, and apply cross-camera
  BEV NMS.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
    ensure_pose_frustum_on_path,
    lidar_only_cuboids,
)

logger = logging.getLogger(__name__)

NUSC_CAMERAS: List[str] = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]

NUSC_DET_CLASSES: List[str] = [
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
]

NUSC_CATEGORY_TO_DET: Dict[str, str] = {
    "vehicle.car": "car",
    "vehicle.truck": "truck",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.trailer": "trailer",
    "vehicle.construction": "construction_vehicle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "vehicle.motorcycle": "motorcycle",
    "vehicle.bicycle": "bicycle",
    "movable_object.trafficcone": "traffic_cone",
    "movable_object.barrier": "barrier",
}

_PATCHED_REPROJ = False


def quat_to_rot(q_wxyz: List[float] | np.ndarray) -> np.ndarray:
    """Convert quaternion ``[w, x, y, z]`` to a ``(3, 3)`` rotation matrix."""
    w, x, y, z = [float(v) for v in q_wxyz[:4]]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def make_T(R: np.ndarray, t: List[float] | np.ndarray) -> np.ndarray:
    """Build a ``(4, 4)`` homogeneous rigid transform from ``(3, 3)`` R and ``(3,)`` t."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def rot_z(theta: float) -> np.ndarray:
    """Build a ``(3, 3)`` rotation matrix about Z."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array(
        [
            [c, -s, 0.0],
            [s, c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def wrap_angle(theta: float) -> float:
    """Wrap angle in radians into ``[-pi, pi]``."""
    return float(math.atan2(math.sin(theta), math.cos(theta)))


@dataclass
class NuScenesCameraCalib:
    """Intrinsic & extrinsic calibration for one nuScenes surround camera."""

    name: str
    K: np.ndarray
    T_lidar_to_cam: np.ndarray
    width: int = 1600
    height: int = 900


@dataclass
class NuScenesFrameCalib:
    """Per-frame nuScenes LIDAR_TOP sensor height and 6-camera calibration."""

    lidar_height: float
    cameras: Dict[str, NuScenesCameraCalib]
    sample_token: str = ""
    T_lidar_to_global: Optional[np.ndarray] = None
    ego_forward_xy: Tuple[float, float] = (0.0, 1.0)
    location: str = ""
    timestamp: int = 0

    def to_json_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "lidar_height": float(self.lidar_height),
            "sample_token": str(self.sample_token),
            "ego_forward_xy": [float(self.ego_forward_xy[0]), float(self.ego_forward_xy[1])],
            "location": str(self.location),
            "timestamp": int(self.timestamp),
            "cameras": {
                cam_name: {
                    "K": cam.K.tolist(),
                    "T_lidar_to_cam": cam.T_lidar_to_cam.tolist(),
                    "width": int(cam.width),
                    "height": int(cam.height),
                }
                for cam_name, cam in self.cameras.items()
            },
        }
        if self.T_lidar_to_global is not None:
            payload["T_lidar_to_global"] = (
                np.asarray(self.T_lidar_to_global, dtype=np.float64).reshape(4, 4).tolist()
            )
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), indent=2)

    @classmethod
    def from_json_dict(cls, data: Dict[str, Any]) -> "NuScenesFrameCalib":
        cams: Dict[str, NuScenesCameraCalib] = {}
        for cam_name, cdata in (data.get("cameras") or {}).items():
            cams[cam_name] = NuScenesCameraCalib(
                name=cam_name,
                K=np.asarray(cdata["K"], dtype=np.float64).reshape(3, 3),
                T_lidar_to_cam=np.asarray(cdata["T_lidar_to_cam"], dtype=np.float64).reshape(4, 4),
                width=int(cdata.get("width", 1600)),
                height=int(cdata.get("height", 900)),
            )
        raw_t_l2g = data.get("T_lidar_to_global")
        t_l2g = (
            np.asarray(raw_t_l2g, dtype=np.float64).reshape(4, 4)
            if raw_t_l2g is not None
            else None
        )
        raw_fwd = data.get("ego_forward_xy") or (0.0, 1.0)
        fwd_x, fwd_y = float(raw_fwd[0]), float(raw_fwd[1])
        fwd_norm = math.hypot(fwd_x, fwd_y)
        ego_forward_xy = (fwd_x / fwd_norm, fwd_y / fwd_norm) if fwd_norm > 1e-6 else (0.0, 1.0)
        return cls(
            lidar_height=float(data.get("lidar_height", 1.84)),
            cameras=cams,
            sample_token=str(data.get("sample_token", "")),
            T_lidar_to_global=t_l2g,
            ego_forward_xy=ego_forward_xy,
            location=str(data.get("location", "")),
            timestamp=int(data.get("timestamp", 0)),
        )

    @classmethod
    def from_json(cls, raw_text: str) -> "NuScenesFrameCalib":
        return cls.from_json_dict(json.loads(raw_text))


def build_nuscenes_pcd_bytes(
    points_n4: np.ndarray,
    calib: Optional[NuScenesFrameCalib] = None,
) -> bytes:
    """Serialize ``(N, 4)`` float32 points into binary PCD v0.7 with optional nuScenes calibration comments."""
    pts = np.asarray(points_n4, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) points array, got {pts.shape}.")
    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    elif pts.shape[1] > 4:
        pts = pts[:, :4]
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    n_pts = pts.shape[0]

    comments: List[str] = []
    if calib is not None:
        comments.append(f"# NUSCENES_PROFILE: {calib.sample_token or 'unknown'}")
        comments.append(f"# NUSCENES_LIDAR_HEIGHT: {float(calib.lidar_height):.6f}")
        for cam_name, cam in calib.cameras.items():
            k_str = " ".join(f"{float(v):.12e}" for v in cam.K.reshape(-1))
            t_str = " ".join(f"{float(v):.12e}" for v in cam.T_lidar_to_cam.reshape(-1))
            comments.append(f"# NUSCENES_K_{cam_name}: {k_str}")
            comments.append(f"# NUSCENES_T_{cam_name}: {t_str}")
            comments.append(f"# NUSCENES_WH_{cam_name}: {int(cam.width)} {int(cam.height)}")
    comment_block = ("\n".join(comments) + "\n") if comments else ""

    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        f"{comment_block}"
        "VERSION 0.7\n"
        "FIELDS x y z intensity\n"
        "SIZE 4 4 4 4\n"
        "TYPE F F F F\n"
        "COUNT 1 1 1 1\n"
        f"WIDTH {n_pts}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n_pts}\n"
        "DATA binary\n"
    ).encode("ascii")
    return header + pts.tobytes()


def parse_nuscenes_pcd_header(raw: bytes) -> Optional[NuScenesFrameCalib]:
    """Parse ``# NUSCENES_*`` comments from a PCD header before ``DATA``."""
    data_idx = -1
    for marker in (b"DATA binary", b"DATA ascii"):
        pos = raw.find(marker)
        if pos >= 0:
            data_idx = pos
            break
    header_bytes = raw[:data_idx] if data_idx >= 0 else raw[:8192]
    header_text = header_bytes.decode("utf-8", errors="ignore")

    is_nusc = False
    sample_token = ""
    lidar_height = 1.84
    ks: Dict[str, np.ndarray] = {}
    ts: Dict[str, np.ndarray] = {}
    whs: Dict[str, Tuple[int, int]] = {}

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if line.startswith("# NUSCENES_PROFILE:"):
            is_nusc = True
            sample_token = line.split(":", 1)[1].strip()
        elif line.startswith("# NUSCENES_LIDAR_HEIGHT:"):
            is_nusc = True
            lidar_height = float(line.split(":", 1)[1].strip())
        elif line.startswith("# NUSCENES_K_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_K_") :].split(":", 1)
            ks[cam_part.strip()] = np.array([float(x) for x in vals_str.split()], dtype=np.float64).reshape(3, 3)
        elif line.startswith("# NUSCENES_T_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_T_") :].split(":", 1)
            ts[cam_part.strip()] = np.array([float(x) for x in vals_str.split()], dtype=np.float64).reshape(4, 4)
        elif line.startswith("# NUSCENES_WH_"):
            is_nusc = True
            cam_part, vals_str = line[len("# NUSCENES_WH_") :].split(":", 1)
            w_s, h_s = vals_str.split()[:2]
            whs[cam_part.strip()] = (int(w_s), int(h_s))

    if not is_nusc:
        return None

    cameras: Dict[str, NuScenesCameraCalib] = {}
    for cam_name in sorted(set(ks) & set(ts)):
        w, h = whs.get(cam_name, (1600, 900))
        cameras[cam_name] = NuScenesCameraCalib(
            name=cam_name,
            K=ks[cam_name],
            T_lidar_to_cam=ts[cam_name],
            width=w,
            height=h,
        )
    return NuScenesFrameCalib(
        lidar_height=lidar_height,
        cameras=cameras,
        sample_token=sample_token,
    )


def load_nuscenes_sidecar_index(project_root: Path) -> Dict[str, str]:
    """Load ``datasets/nuscenes_cvat/calib_index.json`` if present."""
    index_path = project_root / "datasets" / "nuscenes_cvat" / "calib_index.json"
    if not index_path.is_file():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to parse nuScenes calib_index.json: %s", exc)
        return {}


def load_nuscenes_sidecar(project_root: Path, frame_stem: str) -> Optional[NuScenesFrameCalib]:
    """Load per-frame nuScenes calibration from ``datasets/nuscenes_cvat/calib_index.json``."""
    index = load_nuscenes_sidecar_index(project_root)
    rel = index.get(frame_stem)
    if not rel:
        return None
    calib_file = Path(rel)
    if not calib_file.is_absolute():
        calib_file = project_root / "datasets" / "nuscenes_cvat" / calib_file
    if not calib_file.is_file():
        return None
    try:
        return NuScenesFrameCalib.from_json(calib_file.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to load nuScenes sidecar calib %s: %s", calib_file, exc)
        return None


def camera_heading(T_lidar_to_cam: np.ndarray) -> float:
    """Compute camera optical axis azimuth angle ``theta`` in the LiDAR XY plane."""
    R = np.asarray(T_lidar_to_cam[:3, :3], dtype=np.float64)
    forward_lidar = R.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return float(math.atan2(forward_lidar[1], forward_lidar[0]))


def install_image_shape_aware_reprojection_patch() -> None:
    """Monkey-patch ``compute_2d_reprojection_iou`` to honor ``calib._img_shape`` without editing pose-frustum-3d."""
    global _PATCHED_REPROJ
    if _PATCHED_REPROJ:
        return

    import pose_frustum.box_fitting.dual_branch_pipeline as dbp
    import pose_frustum.box_fitting.l_shape_fitter as lsf

    if not hasattr(lsf, "_sual_orig_reproj"):
        lsf._sual_orig_reproj = lsf.compute_2d_reprojection_iou

    orig_fn = lsf._sual_orig_reproj

    def _shape_aware_reprojection_iou(
        box_params: np.ndarray,
        calib: Any,
        target_box2d: np.ndarray,
        img_shape: Optional[Tuple[int, int]] = None,
    ) -> float:
        eff_shape = img_shape or getattr(calib, "_img_shape", None) or (375, 1242)
        return float(orig_fn(box_params, calib, target_box2d, img_shape=eff_shape))

    lsf.compute_2d_reprojection_iou = _shape_aware_reprojection_iou
    dbp.compute_2d_reprojection_iou = _shape_aware_reprojection_iou
    _PATCHED_REPROJ = True


def _cross_camera_bev_nms(preds: List[CuboidPrediction3D]) -> List[CuboidPrediction3D]:
    """Deduplicate overlapping 3D detections predicted across adjacent nuScenes camera views."""
    if len(preds) <= 1:
        return preds

    def _group(cls_name: str) -> str:
        if cls_name in ("Car", "Van", "Truck", "Bus"):
            return "vehicle"
        return "vru"

    ordered = sorted(preds, key=lambda p: p.confidence, reverse=True)
    kept: List[CuboidPrediction3D] = []
    for cand in ordered:
        c_grp = _group(cand.cls_type)
        cx, cy = float(cand.cuboid_points[0]), float(cand.cuboid_points[1])
        thresh = 2.0 if c_grp == "vehicle" else 0.6
        dup = False
        for prev in kept:
            if _group(prev.cls_type) != c_grp:
                continue
            px, py = float(prev.cuboid_points[0]), float(prev.cuboid_points[1])
            if math.hypot(cx - px, cy - py) < thresh:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


class NuScenesMultiCamPoseFrustumEngine:
    """Runs ``AdaptiveDualBranchPipeline`` across nuScenes surround cameras in virtual camera-forward frames."""

    def __init__(
        self,
        *,
        project_root: Path,
        seg_weights: Path,
        pose_weights: Path,
        confidence: float = 0.30,
        enable_pose_branch: bool = True,
        enable_anti_flip: bool = True,
        include_heading_pointer: bool = False,
    ) -> None:
        ensure_pose_frustum_on_path(project_root)
        install_image_shape_aware_reprojection_patch()

        from pose_frustum.box_fitting.dual_branch_pipeline import AdaptiveDualBranchPipeline
        from pose_frustum.calibration.kitti_calib import KITTICalibration
        from pose_frustum.calibration.kitti_dataset import KITTIFrameData
        from pose_frustum.perception_2d.detector_2d import Perception2DWrapper

        self._AdaptiveDualBranchPipeline = AdaptiveDualBranchPipeline
        self._KITTICalibration = KITTICalibration
        self._KITTIFrameData = KITTIFrameData
        self._Perception2DWrapper = Perception2DWrapper

        self.seg_weights = Path(seg_weights)
        self.pose_weights = Path(pose_weights)
        self.confidence = float(confidence)
        self.enable_pose_branch = bool(enable_pose_branch)
        self.enable_anti_flip = bool(enable_anti_flip)
        self.include_heading_pointer = bool(include_heading_pointer)

        # Share one YOLO wrapper across camera pipelines to avoid reloading weights 6x.
        self._shared_perception = Perception2DWrapper(
            backend="ultralytics",
            yolo_det_weights=str(self.seg_weights),
            yolo_pose_weights=str(self.pose_weights),
            conf_threshold=self.confidence,
        )
        # Disable fake raw-LiDAR discovery fallback when YOLO produces 0 detections in a camera view.
        self._shared_perception.infer_frame = (  # type: ignore[method-assign]
            lambda image_bgr, calib=None, non_ground_pts_velo=None: self._shared_perception._infer_with_ultralytics(
                image_bgr
            )
        )
        self._pipelines: Dict[str, Any] = {}

    def _get_pipeline(self, cam_name: str, lidar_height: float):
        pipe = self._pipelines.get(cam_name)
        if pipe is None:
            pipe = self._AdaptiveDualBranchPipeline(
                use_sam_mask=True,
                enable_pose_branch=self.enable_pose_branch,
                enable_anti_flip=self.enable_anti_flip,
                enable_ground_snap=True,
                enable_rider_bike_coupling=True,
            )
            pipe.perception_2d = self._shared_perception
            self._pipelines[cam_name] = pipe
        pipe.ground_remover.sensor_height = float(lidar_height)
        return pipe

    def reset_tracking(self) -> None:
        for pipe in self._pipelines.values():
            pipe.reset_temporal_state()

    def predict(
        self,
        frame_idx: int,
        points_n: np.ndarray,
        calib: NuScenesFrameCalib,
        images: Dict[str, np.ndarray],
    ) -> List[CuboidPrediction3D]:
        """Run Pose-Frustum-3D over each camera present in both ``calib`` and ``images``."""
        if len(points_n) == 0:
            return []

        raw_preds: List[CuboidPrediction3D] = []
        cam_order = [c for c in NUSC_CAMERAS if c in calib.cameras and c in images]
        for extra in sorted(set(calib.cameras) & set(images)):
            if extra not in cam_order:
                cam_order.append(extra)

        for cam_idx, cam_name in enumerate(cam_order):
            cam_cal = calib.cameras[cam_name]
            img = images[cam_name]
            if img is None or img.size == 0:
                continue

            h_img, w_img = img.shape[:2]
            K_eff = cam_cal.K.copy()
            if cam_cal.width > 0 and cam_cal.height > 0 and (w_img != cam_cal.width or h_img != cam_cal.height):
                sx = float(w_img) / float(cam_cal.width)
                sy = float(h_img) / float(cam_cal.height)
                K_eff[0, :] *= sx
                K_eff[1, :] *= sy

            theta = camera_heading(cam_cal.T_lidar_to_cam)
            R_neg = rot_z(-theta)
            R_pos = rot_z(theta)

            pts_k = np.asarray(points_n, dtype=np.float32).copy()
            if pts_k.shape[1] == 3:
                pts_k = np.hstack([pts_k, np.ones((pts_k.shape[0], 1), dtype=np.float32)])
            elif pts_k.shape[1] > 4:
                pts_k = pts_k[:, :4]
            pts_k[:, :3] = (pts_k[:, :3].astype(np.float64) @ R_neg.T).astype(np.float32)

            T_v2c = cam_cal.T_lidar_to_cam @ make_T(R_pos, [0.0, 0.0, 0.0])
            P2 = np.hstack([K_eff, np.zeros((3, 1), dtype=np.float64)])
            kcal = self._KITTICalibration(
                {
                    "P2": P2.reshape(-1),
                    "R0_rect": np.eye(3, dtype=np.float64).reshape(-1),
                    "Tr_velo_to_cam": T_v2c[:3, :4].reshape(-1),
                }
            )
            kcal._img_shape = (h_img, w_img)

            pipe = self._get_pipeline(cam_name, calib.lidar_height)
            frame_data = self._KITTIFrameData(
                sample_id=f"{frame_idx:06d}_{cam_name}",
                image_bgr=img,
                points_velo=pts_k,
                calib=kcal,
                objects_gt=[],
            )
            objs_3d, _, _ = pipe.process_frame(frame_data)

            for obj in objs_3d:
                score = float(obj.lqs.lqs_score)
                if score < self.confidence:
                    continue
                box_k = np.asarray(obj.box_3d[:7], dtype=np.float64).copy()
                center_n = R_pos @ box_k[:3]
                yaw_n = wrap_angle(float(box_k[6]) + theta)
                box_n = np.array(
                    [
                        center_n[0],
                        center_n[1],
                        center_n[2],
                        box_k[3],
                        box_k[4],
                        box_k[5],
                        yaw_n,
                    ],
                    dtype=np.float64,
                )
                cx, cy, cz, l, w, h, yaw = [float(v) for v in box_n]
                yaw_deg = float(np.rad2deg(yaw))
                tid = cam_idx * 100000 + max(1, int(obj.track_id))
                raw_preds.append(
                    CuboidPrediction3D(
                        cls_type=obj.cls_type,
                        cuboid_points=box7_to_cvat_cuboid16(box_n),
                        heading_points=(
                            box7_to_heading_cuboid16(box_n) if self.include_heading_pointer else None
                        ),
                        confidence=min(1.0, max(0.0, score)),
                        track_id=tid,
                        occluded=False,  # visibility is set by annotators, not by QC flags
                        attributes={
                            "track_id": str(tid),
                            "lqs_flag": obj.lqs.flag_color,
                            "lqs_action": obj.lqs.action,
                            "lqs_score": f"{score:.2f}",
                            "branch": obj.branch_used,
                            "yaw_source": obj.yaw_source,
                            "camera": cam_name,
                            "box3d_lidar": (
                                f"xyz=({cx:.1f},{cy:.1f},{cz:.2f})m | "
                                f"lwh=({l:.2f},{w:.2f},{h:.2f})m | yaw={yaw_deg:.1f}deg"
                            ),
                        },
                    )
                )

        return _cross_camera_bev_nms(raw_preds)
