"""Native integration bridge for the ``pose-frustum-3d`` Dual-Branch 3D cuboid pipeline.

Supports two automatic execution paths on CVAT 3D point cloud tasks:
1. **Multimodal Pose-Frustum Dual-Branch** (when companion ``context_image`` RGB frame is present):
   Runs ``AdaptiveDualBranchPipeline`` (RANSAC Ground Removal + YOLOv8s-Seg/Pose + Frustum DBSCAN +
   Branch A L-Shape Vehicles + Branch B Pose-Guided 3D VRU + 3D MOT + LQS scoring).
2. **LiDAR-Only Geometric Fallback** (when the CVAT 3D task has no ``related_images`` / ``context_image``):
   Runs RANSAC Ground Removal + 3D BEV DBSCAN clustering + ``LShapeBoxFitter`` directly on the
   point cloud so pure-LiDAR CVAT tasks still produce valid 3D cuboids.
"""

from __future__ import annotations

import io
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default KITTI calibration fallback when a CVAT .pcd header does not embed # CALIB_* matrices.
DEFAULT_KITTI_CALIB_DICT: Dict[str, np.ndarray] = {
    "P2": np.array(
        [
            7.215377e02, 0.000000e00, 6.095593e02, 4.485728e01,
            0.000000e00, 7.215377e02, 1.728540e02, 2.163791e-01,
            0.000000e00, 0.000000e00, 1.000000e00, 2.745884e-03,
        ],
        dtype=np.float64,
    ),
    "R0_rect": np.array(
        [
            9.999239e-01, 9.837760e-03, -7.445048e-03,
            -9.869795e-03, 9.999421e-01, -4.278459e-03,
            7.402527e-03, 4.351614e-03, 9.999631e-01,
        ],
        dtype=np.float64,
    ),
    "Tr_velo_to_cam": np.array(
        [
            7.533745e-03, -9.999714e-01, -6.166020e-04, -4.069766e-03,
            1.480249e-02, 7.280733e-04, -9.998902e-01, -7.631618e-02,
            9.998621e-01, 7.523790e-03, 1.480755e-02, -2.717806e-01,
        ],
        dtype=np.float64,
    ),
}


def find_pose_frustum_root(project_root: Path) -> Optional[Path]:
    """Locate the ``pose_frustum`` package root (vendored in-repo first, then optional overrides)."""
    candidates: List[Path] = []
    env_dir = os.environ.get("AUTOLABEL_POSE_FRUSTUM_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    candidates.extend([
        project_root,
        Path(__file__).resolve().parents[3],
        project_root / "pose-frustum-3d",
        project_root.parent / "pose-frustum-3d",
    ])
    for candidate in candidates:
        try:
            if (candidate / "pose_frustum" / "box_fitting" / "dual_branch_pipeline.py").is_file():
                return candidate
        except OSError:
            continue
    return None


def ensure_pose_frustum_on_path(project_root: Path) -> Path:
    root = find_pose_frustum_root(project_root)
    if root is None:
        raise FileNotFoundError(
            f"pose-frustum-3d package not found under {project_root / 'pose-frustum-3d'}."
        )
    root_str = str(root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _parse_pcd_bytes(
    pcd_bytes: bytes,
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Parse ASCII or binary PCL ``.pcd`` bytes into ``(N, 4)`` float32 points + optional calib dict."""
    marker_bin = b"DATA binary\n"
    marker_bin_crlf = b"DATA binary\r\n"
    marker_ascii = b"DATA ascii\n"
    marker_ascii_crlf = b"DATA ascii\r\n"

    is_binary = True
    data_offset = -1
    for marker, binary_flag in (
        (marker_bin, True),
        (marker_bin_crlf, True),
        (marker_ascii, False),
        (marker_ascii_crlf, False),
    ):
        idx = pcd_bytes.find(marker)
        if idx >= 0:
            data_offset = idx + len(marker)
            is_binary = binary_flag
            break

    if data_offset < 0:
        raise ValueError("Unsupported or malformed .pcd file (missing DATA binary/ascii header).")

    header_text = pcd_bytes[:data_offset].decode("utf-8", errors="ignore")
    calib_dict: Dict[str, np.ndarray] = {}
    fields: List[str] = ["x", "y", "z", "intensity"]
    sizes: List[int] = []
    types: List[str] = []

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if line.startswith("# CALIB_P2:"):
            calib_dict["P2"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.startswith("# CALIB_R0_rect:"):
            calib_dict["R0_rect"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.startswith("# CALIB_Tr_velo_to_cam:"):
            calib_dict["Tr_velo_to_cam"] = np.array(
                [float(x) for x in line.split(":", 1)[1].strip().split()], dtype=np.float64
            )
        elif line.upper().startswith("FIELDS "):
            fields = line.split()[1:]
        elif line.upper().startswith("SIZE "):
            sizes = [int(x) for x in line.split()[1:]]
        elif line.upper().startswith("TYPE "):
            types = line.split()[1:]

    n_fields = max(3, len(fields))
    payload = pcd_bytes[data_offset:]

    if is_binary:
        all_f32 = (
            (not sizes or all(s == 4 for s in sizes[:n_fields]))
            and (not types or all(t.upper() == "F" for t in types[:n_fields]))
        )
        if all_f32:
            raw_floats = np.frombuffer(payload, dtype=np.float32)
            n_pts = len(raw_floats) // n_fields
            pts = raw_floats[: n_pts * n_fields].reshape(n_pts, n_fields).copy()
        else:
            # Structured dtype for mixed PCD field widths (e.g., x/y/z float32 + rgb uint32)
            dtype_fields = []
            for idx_f, fname in enumerate(fields):
                sz = sizes[idx_f] if idx_f < len(sizes) else 4
                tp = types[idx_f].upper() if idx_f < len(types) else "F"
                kind = {"F": "f", "I": "i", "U": "u"}.get(tp, "f")
                dtype_fields.append((fname, f"<{kind}{sz}"))
            dt = np.dtype(dtype_fields)
            n_pts = len(payload) // dt.itemsize
            arr = np.frombuffer(payload[: n_pts * dt.itemsize], dtype=dt)
            x = arr[fields[0]].astype(np.float32)
            y = arr[fields[1]].astype(np.float32)
            z = arr[fields[2]].astype(np.float32)
            inten = (
                arr[fields[3]].astype(np.float32)
                if len(fields) >= 4
                else np.ones_like(x, dtype=np.float32)
            )
            pts = np.column_stack((x, y, z, inten))
    else:
        text = payload.decode("utf-8", errors="ignore").strip()
        if not text:
            pts = np.empty((0, 4), dtype=np.float32)
        else:
            pts = np.loadtxt(io.StringIO(text), dtype=np.float32)
            if pts.ndim == 1:
                pts = pts.reshape(1, -1)

    if pts.size == 0:
        return np.empty((0, 4), dtype=np.float32), (calib_dict if len(calib_dict) == 3 else None)

    if pts.shape[1] == 3:
        pts = np.hstack([pts, np.ones((pts.shape[0], 1), dtype=np.float32)])
    elif pts.shape[1] > 4:
        pts = pts[:, :4]

    finite_mask = np.all(np.isfinite(pts[:, :3]), axis=1)
    pts = pts[finite_mask]
    calib_out = calib_dict if {"P2", "R0_rect", "Tr_velo_to_cam"}.issubset(calib_dict) else None
    return np.ascontiguousarray(pts, dtype=np.float32), calib_out


def load_pointcloud_and_calib(
    pc_path: Path,
    *,
    calib_override_path: Optional[Path] = None,
    profile: str = "kitti",
) -> Tuple[np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """Load a ``.pcd`` or ``.bin`` point cloud into ``(N, 4)`` float32 + optional calib."""
    suffix = pc_path.suffix.lower()
    raw = pc_path.read_bytes()
    calib_dict: Optional[Dict[str, np.ndarray]] = None

    if suffix == ".pcd" or b"DATA binary" in raw[:1024] or b"DATA ascii" in raw[:1024]:
        pts, calib_dict = _parse_pcd_bytes(raw)
    elif suffix == ".bin":
        floats = np.frombuffer(raw, dtype=np.float32)
        if profile == "nuscenes" and len(floats) % 5 == 0:
            pts = floats.reshape(-1, 5)[:, :4].copy()
        elif len(floats) % 4 == 0:
            pts = floats.reshape(-1, 4).copy()
        elif len(floats) % 3 == 0:
            xyz = floats.reshape(-1, 3).copy()
            pts = np.hstack([xyz, np.ones((len(xyz), 1), dtype=np.float32)])
        else:
            stride = 5 if profile == "nuscenes" else 4
            n_pts = len(floats) // stride
            pts = floats[: n_pts * stride].reshape(n_pts, stride)[:, :4].copy()
        finite_mask = np.all(np.isfinite(pts[:, :3]), axis=1)
        pts = pts[finite_mask]
    else:
        raise ValueError(f"Unsupported 3D point cloud file format: {pc_path.name}")

    if calib_override_path is not None and calib_override_path.is_file():
        calib_dict = None  # Caller will load directly from calib_override_path

    return np.ascontiguousarray(pts, dtype=np.float32), calib_dict


def find_companion_context_image(pc_path: Path) -> Optional[Path]:
    """Find companion ``_context.jpg/.png`` downloaded alongside a CVAT 3D frame."""
    for ext in (".jpg", ".png", ".jpeg"):
        cand = pc_path.with_name(f"{pc_path.stem}_context{ext}")
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


def _is_uncalibrated_non_kitti_context(pc_path: Path, image_bgr: np.ndarray) -> bool:
    """Detect surround or 1080p RGB context images lacking KITTI calibration."""
    if image_bgr is None or image_bgr.size == 0:
        return False
    h_img, w_img = image_bgr.shape[:2]
    aspect = float(w_img) / max(1.0, float(h_img))
    n_multi_cam = len(list(pc_path.parent.glob(f"{pc_path.stem}_context_*.*")))
    return n_multi_cam >= 2 or aspect < 2.4 or w_img > 1500 or h_img > 500


@dataclass
class CuboidPrediction3D:
    """Normalized 3D cuboid prediction produced by Pose-Frustum-3D or LiDAR-only fallback."""

    cls_type: str
    cuboid_points: List[float]          # 16-element CVAT cuboid points
    heading_points: Optional[List[float]]
    confidence: float
    track_id: int
    occluded: bool
    attributes: Dict[str, str]
    num_pts: int = 0
    fit_quality: float = -1.0


def box7_to_cvat_cuboid16(box_3d: np.ndarray) -> List[float]:
    """Convert ``[cx, cy, cz, l, w, h, yaw]`` to CVAT's 16-element cuboid points array."""
    cx, cy, cz, l, w, h, yaw = [float(x) for x in box_3d[:7]]
    return [
        round(cx, 4), round(cy, 4), round(cz, 4),
        0.0, 0.0, round(yaw, 4),
        round(l, 4), round(w, 4), round(h, 4),
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]


def box7_to_heading_cuboid16(box_3d: np.ndarray) -> List[float]:
    """Build optional CVAT heading pointer cuboid protruding from front face along yaw."""
    cx, cy, cz, l, _w, _h, yaw = [float(x) for x in box_3d[:7]]
    arrow_l = float(np.clip(0.55 * l, 0.55, 1.10))
    arrow_cx = float(cx + (0.5 * l + 0.5 * arrow_l) * np.cos(yaw))
    arrow_cy = float(cy + (0.5 * l + 0.5 * arrow_l) * np.sin(yaw))
    return [
        round(arrow_cx, 4), round(arrow_cy, 4), round(cz, 4),
        0.0, 0.0, round(yaw, 4),
        round(arrow_l, 4), 0.05, 0.05,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]


def _observed_completeness(cluster: np.ndarray, box7: np.ndarray) -> float:
    """Estimate BEV footprint completeness in [0, 1] from voxelized cluster span vs box (l, w)."""
    if len(cluster) == 0:
        return 0.0
    vox_xy = _voxelize_bev_points(cluster[:, :2], res=0.20)
    if len(vox_xy) < 3:
        return 0.0
    cx, cy = float(box7[0]), float(box7[1])
    l, w = float(box7[3]), float(box7[4])
    yaw = float(box7[6])
    dxy = vox_xy - np.array([cx, cy], dtype=np.float64)
    c, s = float(np.cos(-yaw)), float(np.sin(-yaw))
    rot_x = c * dxy[:, 0] - s * dxy[:, 1]
    rot_y = s * dxy[:, 0] + c * dxy[:, 1]
    span_l = float(np.percentile(rot_x, 98) - np.percentile(rot_x, 2))
    span_w = float(np.percentile(rot_y, 98) - np.percentile(rot_y, 2))
    comp = min(1.0, span_l / max(l, 1e-3)) * min(1.0, span_w / max(w, 1e-3))
    return float(np.clip(comp, 0.0, 1.0))


def _voxelize_bev_points(pts_xy: np.ndarray, res: float = 0.20) -> np.ndarray:
    """Grid-downsample 2D XY points into uniform spatial voxel centroids."""
    if len(pts_xy) <= 20:
        return np.asarray(pts_xy, dtype=np.float64)
    cell = max(0.05, float(res))
    xy = np.asarray(pts_xy, dtype=np.float64)
    keys = np.floor(xy / cell).astype(np.int32)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(uniq), 2), dtype=np.float64)
    np.add.at(sums, inv, xy)
    counts = np.bincount(inv).astype(np.float64)[:, None]
    return sums / np.maximum(1.0, counts)


def _bev_box_overlap(b1: np.ndarray, b2: np.ndarray) -> Tuple[float, float]:
    """Compute oriented BEV `(IoU, IoS)` for `[cx, cy, cz, l, w, h, yaw]`."""
    dx = float(b1[0] - b2[0])
    dy = float(b1[1] - b2[1])
    max_r = 0.5 * (float(np.hypot(b1[3], b1[4])) + float(np.hypot(b2[3], b2[4])))
    if float(np.hypot(dx, dy)) > max_r + 1e-4:
        return 0.0, 0.0
    r1 = ((float(b1[0]), float(b1[1])), (float(b1[3]), float(b1[4])), float(np.rad2deg(b1[6])))
    r2 = ((float(b2[0]), float(b2[1])), (float(b2[3]), float(b2[4])), float(np.rad2deg(b2[6])))
    inter_area = 0.0
    try:
        res_type, inter_pts = cv2.rotatedRectangleIntersection(r1, r2)
        if res_type != cv2.INTERSECT_NONE and inter_pts is not None and len(inter_pts) >= 3:
            inter_area = float(cv2.contourArea(cv2.convexHull(inter_pts)))
    except Exception:
        inter_area = 0.0
    if inter_area <= 0.0:
        return 0.0, 0.0
    a1 = max(1e-6, float(b1[3] * b1[4]))
    a2 = max(1e-6, float(b2[3] * b2[4]))
    return float(inter_area / max(1e-6, a1 + a2 - inter_area)), float(inter_area / min(a1, a2))


def _wrap_pi(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


def _vote_front_sign_lidar(
    pts_xyz: np.ndarray,
    yaw: float,
    gz: float,
    cls_type: str,
) -> float:
    """Calibration-free 3D hood-vs-roof longitudinal profile vote (>0: +yaw is front, <0: -yaw is front)."""
    if len(pts_xyz) < 15:
        return 0.0
    xy = pts_xyz[:, :2].astype(np.float64)
    z_rel = pts_xyz[:, 2].astype(np.float64) - float(gz)
    u = np.array([float(np.cos(yaw)), float(np.sin(yaw))], dtype=np.float64)
    proj = xy @ u
    p2, p98 = float(np.percentile(proj, 2)), float(np.percentile(proj, 98))
    span = p98 - p2
    if span < 1.3:
        return 0.0

    edges = np.linspace(p2, p98, 5)
    z95: List[float] = []
    for i in range(4):
        m = (proj >= edges[i]) & (proj <= edges[i + 1])
        z95.append(float(np.percentile(z_rel[m], 95)) if int(np.sum(m)) >= 3 else -1.0)

    # Full-body scan: hood end is lower and tall roof/cabin sits closer to rear
    if span >= 3.2 and z95[0] > 0.0 and z95[3] > 0.0:
        z_max = float(np.percentile(z_rel, 98))
        # Flat-roofed buses/box-trucks have weak roof slope; defer to same-lane car consensus unless steep
        if cls_type in ("Bus", "Truck") and z_max >= 2.3 and abs(z95[0] - z95[3]) < 0.35:
            return 0.0
        roof_m = z_rel >= (z_max - 0.30)
        roof_off = (
            (float(np.median(proj[roof_m])) - 0.5 * (p2 + p98)) / max(1.0, span)
            if int(np.sum(roof_m)) >= 5
            else 0.0
        )
        dz = z95[0] - z95[3]
        if abs(dz) < 0.08 and abs(roof_off) < 0.12:
            return 0.0
        roof_w = 1.5 if abs(dz) >= 0.08 else 0.6
        return float(dz * 2.0 - roof_off * roof_w)

    # Partial end-on view: low sloping front hood vs higher vertical rear trunk facing sensor
    c_xy = np.median(xy, axis=0)
    near_is_pos = float(np.dot(c_xy, u)) < 0.0
    z_near = z95[3] if near_is_pos else z95[0]
    z_far = z95[0] if near_is_pos else z95[3]
    if z_near <= 0.0 or z_far <= 0.0:
        return 0.0
    if z_near <= 0.94 and (z_far - z_near) >= 0.28:
        return 1.0 if near_is_pos else -1.0
    if z_near >= 1.02 and (z_far - z_near) <= 0.38:
        return -0.6 if near_is_pos else 0.6
    return 0.0


def _resolve_lidar_only_headings(
    kept_items: List[Tuple[str, np.ndarray, float, int, np.ndarray, float]],
) -> None:
    """Resolve 180-deg front/rear ambiguity using Stage 1 (3D roof/hood) + Stage 2 (same-lane neighbors)."""
    veh_classes = ("Car", "Van", "Truck", "Bus")
    conf_votes = [0.0] * len(kept_items)

    # Stage 1: Individual 3D hood-vs-roof profile
    for idx, (cls_type, box_out, _conf, _n_pts, cluster, gz) in enumerate(kept_items):
        if cls_type not in veh_classes:
            continue
        v = _vote_front_sign_lidar(cluster[:, :3], float(box_out[6]), gz, cls_type)
        if v <= -0.38:
            box_out[6] = _wrap_pi(float(box_out[6]) + float(np.pi))
        conf_votes[idx] = abs(v)

    # Stage 2: Propagate direction to ambiguous / flat-roofed vehicles from nearest confident same-lane neighbors
    for idx, (cls_type, box_out, _conf, _n_pts, _cluster, _gz) in enumerate(kept_items):
        if cls_type not in veh_classes or conf_votes[idx] >= 0.38:
            continue
        yaw_i = float(box_out[6])
        u_i = np.array([float(np.cos(yaw_i)), float(np.sin(yaw_i))], dtype=np.float64)
        n_i = np.array([-u_i[1], u_i[0]], dtype=np.float64)
        c_i = box_out[:2]

        align_vote = 0.0
        for j, (cls_j, box_j, _cj, _nj, _clj, _gzj) in enumerate(kept_items):
            if j == idx or cls_j not in veh_classes or conf_votes[j] < 0.38:
                continue
            yaw_j = float(box_j[6])
            u_j = np.array([float(np.cos(yaw_j)), float(np.sin(yaw_j))], dtype=np.float64)
            dot_u = float(np.dot(u_i, u_j))
            if abs(dot_u) < 0.85:
                continue
            d_ij = box_j[:2] - c_i
            lat_diff = abs(float(np.dot(d_ij, n_i)))
            lon_diff = abs(float(np.dot(d_ij, u_i)))
            w_j = conf_votes[j] * float(np.exp(-lat_diff / 4.5)) * float(np.exp(-lon_diff / 35.0))
            align_vote += w_j if dot_u >= 0.0 else -w_j

        if align_vote < -1e-4:
            box_out[6] = _wrap_pi(yaw_i + float(np.pi))


def lidar_only_cuboids(
    points_velo: np.ndarray,
    *,
    sensor_height: float = 1.73,
    confidence: float = 0.32,
    include_heading: bool = False,
    x_range: Tuple[float, float] = (-50.0, 50.0),
    y_range: Tuple[float, float] = (-50.0, 50.0),
    eps: float = 0.65,
    min_samples: int = 6,
    min_cluster_pts: int = 10,
    min_vehicle_pts: int = 50,
) -> List[CuboidPrediction3D]:
    """Pure-LiDAR RANSAC + 3D DBSCAN + L-Shape cuboid fitting fallback."""
    from sklearn.cluster import DBSCAN

    from pose_frustum.box_fitting.l_shape_fitter import LShapeBoxFitter
    from pose_frustum.pointcloud_proc.ground_removal import RANSACGroundRemover

    if len(points_velo) < 15:
        return []

    ground_remover = RANSACGroundRemover(sensor_height=float(sensor_height))
    fitter = LShapeBoxFitter()

    ground_res = ground_remover.process(points_velo)
    ng = ground_res.non_ground_points
    if len(ng) < 10:
        return []

    a, b, c, d = [float(v) for v in ground_res.plane_model]
    denom = c if abs(c) >= 1e-3 else 1.0
    gz_all = -(a * ng[:, 0] + b * ng[:, 1] + d) / denom
    h_rel_all = ng[:, 2] - gz_all
    r_xy = np.hypot(ng[:, 0], ng[:, 1])

    roi_mask = (
        (r_xy >= 2.3)
        & (ng[:, 0] >= float(x_range[0]))
        & (ng[:, 0] <= float(x_range[1]))
        & (ng[:, 1] >= float(y_range[0]))
        & (ng[:, 1] <= float(y_range[1]))
        & (h_rel_all >= 0.15)
        & (h_rel_all <= 4.20)
    )
    roi = ng[roi_mask]
    if len(roi) < 10:
        return []

    scaled = roi[:, :3].astype(np.float64).copy()
    scaled[:, 2] *= 0.65
    labels = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(scaled)

    size_clamps: Dict[str, Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = {
        "Bus": ((8.5, 14.5), (2.2, 3.2), (2.5, 4.0)),
        "Truck": ((5.2, 12.0), (1.9, 3.1), (2.1, 3.8)),
        "Van": ((3.8, 5.8), (1.75, 2.35), (1.8, 2.5)),
        "Car": ((3.6, 5.5), (1.65, 2.3), (1.35, 2.2)),
        "Cyclist": ((1.15, 2.3), (0.50, 1.1), (1.1, 2.1)),
        "Pedestrian": ((0.45, 1.0), (0.45, 0.95), (1.25, 2.1)),
    }

    eff_veh_pts = max(int(min_cluster_pts), int(min_vehicle_pts)) if int(min_vehicle_pts) > 0 else max(int(min_cluster_pts), 50)
    class_min_pts: Dict[str, int] = {
        "Bus": max(eff_veh_pts, int(round(eff_veh_pts * 1.8))),
        "Truck": max(eff_veh_pts, int(round(eff_veh_pts * 1.4))),
        "Van": eff_veh_pts,
        "Car": eff_veh_pts,
        "Cyclist": max(int(min_cluster_pts), 25, eff_veh_pts // 2),
        "Pedestrian": max(int(min_cluster_pts), 16, eff_veh_pts // 3),
    }

    raw_items: List[Tuple[str, np.ndarray, float, int, np.ndarray, float]] = []
    for lbl in sorted(set(labels.tolist())):
        if lbl < 0:
            continue
        cluster = roi[labels == lbl]
        if len(cluster) < int(min_cluster_pts):
            continue

        med_xy = np.median(cluster[:, :2], axis=0)
        gz = ground_res.get_ground_z(float(med_xy[0]), float(med_xy[1]))
        z_min = float(np.percentile(cluster[:, 2], 5) - gz)
        z_max = float(np.percentile(cluster[:, 2], 98) - gz)
        if z_min > 0.90 or z_max < 0.80 or z_max > 4.20:
            continue

        vox_xy = _voxelize_bev_points(cluster[:, :2], res=0.20)
        if len(vox_xy) < 3:
            continue
        centered = vox_xy - np.mean(vox_xy, axis=0)
        cov = np.cov(centered, rowvar=False)
        _evals, evecs = np.linalg.eigh(cov)
        rot_v = centered @ evecs
        spans = np.percentile(rot_v, 98, axis=0) - np.percentile(rot_v, 2, axis=0)
        major = float(np.max(spans))
        minor = float(np.min(spans))
        if major > 15.0 or minor > 4.2 or major < 0.35:
            continue

        if major >= 8.5 and minor >= 1.8 and z_max >= 2.4:
            cls_type = "Bus"
            fit_cls = "Truck"
        elif major >= 5.2 and minor >= 1.6 and z_max >= 2.0:
            cls_type = "Truck"
            fit_cls = "Truck"
        elif 2.2 <= major < 5.8 and 1.1 <= minor <= 2.6 and 1.1 <= z_max <= 2.5:
            cls_type = "Van" if z_max >= 1.85 else "Car"
            fit_cls = cls_type
        elif 1.1 <= major < 2.4 and 0.45 <= minor <= 1.2 and 0.95 <= z_max <= 2.1:
            cls_type = "Cyclist"
            fit_cls = "Cyclist"
        elif 0.35 <= major <= 1.1 and 0.25 <= minor <= 1.0 and 1.2 <= z_max <= 2.15 and z_min <= 0.45:
            cls_type = "Pedestrian"
            fit_cls = "Pedestrian"
        else:
            continue

        if len(cluster) < class_min_pts.get(cls_type, int(min_cluster_pts)):
            continue

        box_3d = fitter.fit_3d_box(
            points_3d=cluster,
            ground_z=gz,
            cls_type=fit_cls,
            method="l_shape",
        )
        if box_3d is None:
            continue

        box_out = np.asarray(box_3d[:7], dtype=np.float64).copy()
        (l_lo, l_hi), (w_lo, w_hi), (h_lo, h_hi) = size_clamps[cls_type]
        if cls_type in ("Bus", "Truck", "Van", "Car"):
            yaw = float(box_out[6])
            c_y, s_y = float(np.cos(-yaw)), float(np.sin(-yaw))
            R_y = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.float64)
            rot_y = vox_xy @ R_y.T
            mn_r = np.percentile(rot_y, 2, axis=0)
            mx_r = np.percentile(rot_y, 98, axis=0)
            if float(mx_r[1] - mn_r[1]) > float(mx_r[0] - mn_r[0]) * 1.15:
                yaw = float(np.arctan2(np.sin(yaw + 0.5 * np.pi), np.cos(yaw + 0.5 * np.pi)))
                c_y, s_y = float(np.cos(-yaw)), float(np.sin(-yaw))
                R_y = np.array([[c_y, -s_y], [s_y, c_y]], dtype=np.float64)
                rot_y = vox_xy @ R_y.T
                mn_r = np.percentile(rot_y, 2, axis=0)
                mx_r = np.percentile(rot_y, 98, axis=0)
            obs_l = float(mx_r[0] - mn_r[0])
            obs_w = float(mx_r[1] - mn_r[1])
            new_l = float(np.clip(max(float(box_out[3]), obs_l), l_lo, l_hi))
            new_w = float(np.clip(max(float(box_out[4]), obs_w), w_lo, w_hi))
            new_h = float(np.clip(max(float(box_out[5]), z_max), h_lo, h_hi))
            cx_r = (
                0.5 * float(mn_r[0] + mx_r[0])
                if obs_l >= 0.70 * new_l
                else (
                    float(mn_r[0]) + 0.5 * new_l
                    if abs(float(mn_r[0])) < abs(float(mx_r[0]))
                    else float(mx_r[0]) - 0.5 * new_l
                )
            )
            cy_r = (
                0.5 * float(mn_r[1] + mx_r[1])
                if obs_w >= 0.70 * new_w
                else (
                    float(mn_r[1]) + 0.5 * new_w
                    if abs(float(mn_r[1])) < abs(float(mx_r[1]))
                    else float(mx_r[1]) - 0.5 * new_w
                )
            )
            c_world = np.array([cx_r, cy_r], dtype=np.float64) @ R_y
            box_out[0] = float(c_world[0])
            box_out[1] = float(c_world[1])
            box_out[2] = float(gz + 0.5 * new_h)
            box_out[3] = new_l
            box_out[4] = new_w
            box_out[5] = new_h
            box_out[6] = yaw

        conf = float(min(0.95, max(0.35, len(cluster) / 60.0)))
        if conf < float(confidence):
            continue
        raw_items.append((cls_type, box_out, conf, len(cluster), cluster, gz))

    # Strict BEV non-overlap NMS
    raw_items.sort(key=lambda it: (it[2], it[3]), reverse=True)
    kept_items: List[Tuple[str, np.ndarray, float, int, np.ndarray, float]] = []
    for cls_type, box_out, conf, n_pts, cluster, gz in raw_items:
        overlap = False
        for _kcls, kbox, _kconf, _kn, _kcl, _kgz in kept_items:
            iou, ios = _bev_box_overlap(box_out, kbox)
            if iou >= 0.15 or ios >= 0.35:
                overlap = True
                break
        if not overlap:
            kept_items.append((cls_type, box_out, conf, n_pts, cluster, gz))

    # Calibration-free 180-deg front/rear heading disambiguation
    _resolve_lidar_only_headings(kept_items)

    preds: List[CuboidPrediction3D] = []
    for cls_type, box_out, conf, n_pts, cluster, _gz in kept_items:
        cx, cy, cz, l, w, h, yaw = [float(v) for v in box_out[:7]]
        yaw_deg = float(np.rad2deg(yaw))
        preds.append(
            CuboidPrediction3D(
                cls_type=cls_type,
                cuboid_points=box7_to_cvat_cuboid16(box_out),
                heading_points=(
                    box7_to_heading_cuboid16(box_out) if include_heading else None
                ),
                confidence=conf,
                track_id=0,
                occluded=False,
                attributes={
                    "lqs_flag": "YELLOW",
                    "lqs_action": "ONE_CLICK_VERIFY",
                    "lqs_score": f"{conf:.2f}",
                    "branch": "LiDAR_Only_LShape",
                    "yaw_source": "l_shape",
                    "box3d_lidar": f"xyz=({cx:.1f},{cy:.1f},{cz:.2f})m | lwh=({l:.2f},{w:.2f},{h:.2f})m | yaw={yaw_deg:.1f}deg",
                },
                num_pts=int(n_pts),
                fit_quality=_observed_completeness(cluster, box_out),
            )
        )
    return preds


class PoseFrustum3DEngine:
    """Stateful session runner wrapping ``AdaptiveDualBranchPipeline`` + LiDAR-only fallback."""

    def __init__(
        self,
        *,
        project_root: Path,
        seg_weights: Path,
        pose_weights: Path,
        confidence: float = 0.32,
        enable_pose_branch: bool = True,
        enable_anti_flip: bool = True,
        enable_ground_snap: bool = True,
        enable_rider_bike_coupling: bool = True,
        include_heading_pointer: bool = False,
        sensor_height: float = 1.73,
        calib_path: Optional[Path] = None,
        min_vehicle_pts: int = 0,
    ) -> None:
        ensure_pose_frustum_on_path(project_root)

        from pose_frustum.box_fitting.dual_branch_pipeline import AdaptiveDualBranchPipeline
        from pose_frustum.box_fitting.l_shape_fitter import LShapeBoxFitter
        from pose_frustum.calibration.kitti_calib import KITTICalibration
        from pose_frustum.calibration.kitti_dataset import KITTIFrameData
        from pose_frustum.perception_2d.detector_2d import Perception2DWrapper
        from pose_frustum.pointcloud_proc.ground_removal import RANSACGroundRemover

        self._KITTICalibration = KITTICalibration
        self._KITTIFrameData = KITTIFrameData
        self._LShapeBoxFitter = LShapeBoxFitter
        self._RANSACGroundRemover = RANSACGroundRemover

        self.confidence = float(confidence)
        self.include_heading_pointer = bool(include_heading_pointer)
        self.sensor_height = float(sensor_height)
        self.calib_override_path = calib_path if (calib_path and calib_path.is_file()) else None
        self.min_vehicle_pts = max(0, int(min_vehicle_pts))

        self.pipeline = AdaptiveDualBranchPipeline(
            use_sam_mask=True,
            enable_pose_branch=bool(enable_pose_branch),
            enable_anti_flip=bool(enable_anti_flip),
            enable_ground_snap=bool(enable_ground_snap),
            enable_rider_bike_coupling=bool(enable_rider_bike_coupling),
        )
        # Re-bind Perception2DWrapper to consolidated weights/ paths and chosen confidence
        self.pipeline.perception_2d = Perception2DWrapper(
            backend="ultralytics",
            yolo_det_weights=str(seg_weights),
            yolo_pose_weights=str(pose_weights),
            conf_threshold=self.confidence,
        )
        self.pipeline.ground_remover.sensor_height = self.sensor_height
        self._lidar_only_fitter = LShapeBoxFitter()
        self._lidar_only_ground = RANSACGroundRemover(sensor_height=self.sensor_height)

    def reset_tracking(self) -> None:
        self.pipeline.reset_temporal_state()

    def _run_lidar_only_fallback(
        self,
        points_velo: np.ndarray,
    ) -> List[CuboidPrediction3D]:
        """Pure-LiDAR RANSAC + 3D DBSCAN + L-Shape cuboid fitting when no RGB context image exists."""
        return lidar_only_cuboids(
            points_velo,
            sensor_height=self.sensor_height,
            confidence=self.confidence,
            include_heading=self.include_heading_pointer,
            x_range=(-50.0, 50.0),
            y_range=(-50.0, 50.0),
            eps=0.65,
            min_samples=6,
            min_cluster_pts=10,
            min_vehicle_pts=(self.min_vehicle_pts if self.min_vehicle_pts > 0 else 50),
        )

    def predict_pointcloud(
        self,
        frame_idx: int,
        pc_path: Path,
        *,
        context_image_path: Optional[Path] = None,
        mode: str = "auto",
    ) -> List[CuboidPrediction3D]:
        """Run 3D cuboid inference on one frame (multimodal Pose-Frustum or LiDAR-only fallback)."""
        points_velo, embedded_calib = load_pointcloud_and_calib(
            pc_path, calib_override_path=self.calib_override_path
        )
        if len(points_velo) == 0:
            return []

        ctx_path = context_image_path or find_companion_context_image(pc_path)
        image_bgr: Optional[np.ndarray] = None
        if mode != "lidar_only" and ctx_path is not None and ctx_path.is_file():
            image_bgr = cv2.imread(str(ctx_path), cv2.IMREAD_COLOR)

        if image_bgr is None or mode == "lidar_only":
            if mode == "multimodal_only":
                raise RuntimeError(
                    f"Frame {frame_idx} has no companion context_image for multimodal Pose-Frustum-3D."
                )
            logger.info(
                "Frame %s (%s): no context_image found; running LiDAR-only RANSAC+DBSCAN+L-Shape fallback.",
                frame_idx,
                pc_path.name,
            )
            return self._run_lidar_only_fallback(points_velo)

        has_kitti_calib = self.calib_override_path is not None or embedded_calib is not None
        if not has_kitti_calib and mode == "auto" and _is_uncalibrated_non_kitti_context(pc_path, image_bgr):
            h_img, w_img = image_bgr.shape[:2]
            logger.warning(
                "Frame %s (%s): uncalibrated non-KITTI context image (%dx%d); switching automatically to 360° LiDAR-only detection.",
                frame_idx,
                pc_path.name,
                w_img,
                h_img,
            )
            return self._run_lidar_only_fallback(points_velo)

        if self.calib_override_path is not None:
            calib = self._KITTICalibration(self.calib_override_path)
        elif embedded_calib is not None:
            calib = self._KITTICalibration(embedded_calib)
        else:
            calib = self._KITTICalibration(DEFAULT_KITTI_CALIB_DICT)

        frame_data = self._KITTIFrameData(
            sample_id=f"{frame_idx:06d}",
            image_bgr=image_bgr,
            points_velo=points_velo,
            calib=calib,
            objects_gt=[],
        )
        objs_3d, _, _ = self.pipeline.process_frame(frame_data)
        if not objs_3d and not has_kitti_calib and mode == "auto" and len(points_velo) >= 2000:
            logger.warning(
                "Frame %s (%s): multimodal KITTI fallback yielded 0 boxes on uncalibrated point cloud; running 360° LiDAR-only fallback.",
                frame_idx,
                pc_path.name,
            )
            return self._run_lidar_only_fallback(points_velo)

        preds: List[CuboidPrediction3D] = []
        for obj in objs_3d:
            score = float(obj.lqs.lqs_score)
            if score < self.confidence:
                continue
            if (
                self.min_vehicle_pts > 0
                and str(obj.cls_type).lower() in ("car", "van", "truck", "bus", "trailer", "construction_vehicle")
                and int(getattr(obj, "num_points", self.min_vehicle_pts)) < self.min_vehicle_pts
            ):
                continue
            cx, cy, cz, l, w, h, yaw = [float(v) for v in obj.box_3d[:7]]
            yaw_deg = float(np.rad2deg(yaw))
            preds.append(
                CuboidPrediction3D(
                    cls_type=obj.cls_type,
                    cuboid_points=box7_to_cvat_cuboid16(obj.box_3d),
                    heading_points=(
                        box7_to_heading_cuboid16(obj.box_3d) if self.include_heading_pointer else None
                    ),
                    confidence=min(1.0, max(0.0, score)),
                    track_id=int(obj.track_id),
                    occluded=False,  # visibility is set by annotators, not by QC flags
                    attributes={
                        "track_id": str(obj.track_id),
                        "lqs_flag": obj.lqs.flag_color,
                        "lqs_action": obj.lqs.action,
                        "lqs_score": f"{score:.2f}",
                        "branch": obj.branch_used,
                        "yaw_source": obj.yaw_source,
                        "box3d_lidar": f"xyz=({cx:.1f},{cy:.1f},{cz:.2f})m | lwh=({l:.2f},{w:.2f},{h:.2f})m | yaw={yaw_deg:.1f}deg",
                    },
                    num_pts=int(getattr(obj, "num_points", 0) or 0),
                )
            )
        return preds
