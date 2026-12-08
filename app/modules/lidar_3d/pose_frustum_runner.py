"""Shared helpers from the vendored ``pose_frustum`` package for the nuScenes pipeline.

Locates ``pose_frustum`` and puts it on ``sys.path``, loads ``.pcd`` / ``.bin`` point clouds,
and defines the cuboid prediction record plus its conversion to CVAT cuboid points.
"""

from __future__ import annotations

import io
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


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
            if (candidate / "pose_frustum" / "box_fitting" / "l_shape_fitter.py").is_file():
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


@dataclass
class CuboidPrediction3D:
    """Normalized 3D cuboid prediction produced by the nuScenes pipeline."""

    cls_type: str
    cuboid_points: List[float]          # 16-element CVAT cuboid points
    heading_points: Optional[List[float]]
    confidence: float
    track_id: int
    occluded: bool
    attributes: Dict[str, str]
    num_pts: int = 0
    fit_quality: float = -1.0
    interpolated: bool = False          # fills a gap between two observations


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
