"""Automatic 3D LiDAR + camera calibration resolver for prepared and manual CVAT ZIP tasks.

Resolution order (strictly read-only):
  1. CVAT extracted ZIP directory (``<AUTOLABEL_CVAT_DATA_DIR>/data/<data_id>/raw/``):
     - (1a) CVAT v2.85 ``manifest.jsonl`` (``related_image_metadata``) and per-image sidecars
       ``related_images/*/*.json`` (``cvat-image-meta`` and Supervisely ``meta.sensorsData``).
     - (1b) Raw nuScenes metadata JSON tables inside the ZIP (``calibrated_sensor.json``,
       ``ego_pose.json``, ``sample_data.json``, ``sensor.json``, ``sample.json``).
     - (1c) ``calib/*.json`` or ``calib.json`` / ``calibration.json`` inside the ZIP.
     - (1d) ``calib/*.txt`` (KITTI format ``P2`` / ``R0_rect`` / ``Tr_velo_to_cam``).
  2. Embedded ``# NUSCENES_*`` comments in the ``.pcd`` header (backward compatible).
  3. Server-mounted nuScenes dataroot auto-match (``AUTOLABEL_NUSCENES_DATAROOT`` or
     ``datasets/nuscenes``) by LIDAR filename, 16-digit timestamp, camera filename, or scene index.
  4. Legacy sidecar ``datasets/nuscenes_cvat/calib_index.json``.
  5. Opt-in static nominal nuScenes rig fallback (``nominal_nuscenes_auto`` / ``nominal_n008`` /
     ``nominal_n015`` from ``nuscenes_nominal_rigs.json``) — never used silently in ``auto`` mode.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    load_nuscenes_sidecar,
    make_T,
    parse_nuscenes_pcd_header,
    quat_to_rot,
)

logger = logging.getLogger(__name__)

_NUSC_CAMERAS_BY_LEN: Tuple[str, ...] = tuple(sorted(NUSC_CAMERAS, key=len, reverse=True))
_TIMESTAMP_16_RE = re.compile(r"(?<!\d)(\d{16})(?!\d)")
_SCENE_FRAME_RE = re.compile(r"(scene-\d{4})[_-](\d+)", re.IGNORECASE)
_VEHICLE_PREFIX_RE = re.compile(r"\b(n\d{3})-", re.IGNORECASE)
_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")
_NUSC_REQUIRED_TABLES = (
    "calibrated_sensor.json",
    "ego_pose.json",
    "sample_data.json",
    "sensor.json",
    "sample.json",
)
_NOMINAL_RIGS_PATH = Path(__file__).resolve().parent / "nuscenes_nominal_rigs.json"


def _strip_pc_stem(name: str) -> str:
    base = Path(name).name
    low = base.lower()
    for ext in (".pcd.bin", ".pcd", ".bin", ".ply", ".las", ".laz"):
        if low.endswith(ext):
            return base[: -len(ext)]
    return Path(base).stem


def _match_camera_name(name: str) -> Optional[str]:
    upper = Path(name).name.upper()
    for cam in _NUSC_CAMERAS_BY_LEN:
        if cam in upper:
            return cam
    return None


def _as_3x3(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if arr.size < 9 or not np.all(np.isfinite(arr[:9])):
        return None
    return arr[:9].reshape(3, 3)


def _as_4x4(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    except Exception:
        return None
    if arr.size == 12 and np.all(np.isfinite(arr)):
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :] = arr.reshape(3, 4)
        return mat
    if arr.size >= 16 and np.all(np.isfinite(arr[:16])):
        return arr[:16].reshape(4, 4)
    return None


def _extract_timestamp_16(text: str) -> Optional[str]:
    m = _TIMESTAMP_16_RE.search(text or "")
    return m.group(1) if m else None


def _extract_vehicle_prefix(texts: Sequence[str]) -> Optional[str]:
    for t in texts:
        m = _VEHICLE_PREFIX_RE.search(t or "")
        if m:
            return m.group(1).lower()
    return None


@dataclass
class ResolvedFrameCalib:
    calib: NuScenesFrameCalib
    source: str
    detail: str = ""


@dataclass
class TaskCalibrationSummary:
    source: str
    detail: str
    matched_frames: int
    total_frames: int
    has_ego_pose: bool = False
    has_cameras: bool = True
    warnings: List[str] = field(default_factory=list)


class _NuScenesTableIndex:
    """Pure-JSON nuScenes metadata index (does not require ``samples/`` files on disk)."""

    def __init__(self, meta_dir: Path, label: str) -> None:
        self.meta_dir = meta_dir
        self.label = label
        self._load(meta_dir)

    def _load(self, meta_dir: Path) -> None:
        def read_tbl(name: str, optional: bool = False) -> List[Dict[str, Any]]:
            p = meta_dir / f"{name}.json"
            if not p.is_file():
                if optional:
                    return []
                raise FileNotFoundError(str(p))
            return json.loads(p.read_text(encoding="utf-8"))

        self.samples_by_tok: Dict[str, Dict[str, Any]] = {r["token"]: r for r in read_tbl("sample")}
        self.cs_by_tok: Dict[str, Dict[str, Any]] = {r["token"]: r for r in read_tbl("calibrated_sensor")}
        self.ep_by_tok: Dict[str, Dict[str, Any]] = {r["token"]: r for r in read_tbl("ego_pose")}
        self.sensor_by_tok: Dict[str, Dict[str, Any]] = {r["token"]: r for r in read_tbl("sensor")}
        self.scenes: List[Dict[str, Any]] = read_tbl("scene", optional=True)
        self.scenes_by_tok: Dict[str, Dict[str, Any]] = {s["token"]: s for s in self.scenes}
        self.logs_by_tok: Dict[str, Dict[str, Any]] = {r["token"]: r for r in read_tbl("log", optional=True)}

        self.sd_by_sample_chan: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.by_lidar_stem: Dict[str, str] = {}
        self.by_timestamp: Dict[str, str] = {}
        self.by_cam_stem: Dict[str, str] = {}

        for sd in read_tbl("sample_data"):
            if not sd.get("is_key_frame", False):
                continue
            cs = self.cs_by_tok.get(sd["calibrated_sensor_token"], {})
            sensor = self.sensor_by_tok.get(cs.get("sensor_token", ""), {})
            chan = str(sensor.get("channel") or "")
            if not chan:
                continue
            stok = str(sd["sample_token"])
            self.sd_by_sample_chan[(stok, chan)] = sd
            fname = str(sd.get("filename") or "")
            stem = _strip_pc_stem(fname) if chan == "LIDAR_TOP" else Path(fname).stem
            if chan == "LIDAR_TOP":
                if stem:
                    self.by_lidar_stem[stem.lower()] = stok
                ts = str(sd.get("timestamp") or "")
                if ts:
                    self.by_timestamp[ts] = stok
                smp_ts = str(self.samples_by_tok.get(stok, {}).get("timestamp") or "")
                if smp_ts:
                    self.by_timestamp.setdefault(smp_ts, stok)
            elif chan in NUSC_CAMERAS and stem:
                self.by_cam_stem[stem.lower()] = stok

        self.scene_tokens: Dict[str, List[str]] = {}
        for sc in self.scenes:
            sname = str(sc.get("name") or "").lower()
            cur = str(sc.get("first_sample_token") or "")
            toks: List[str] = []
            seen: set[str] = set()
            while cur and cur not in seen and cur in self.samples_by_tok:
                seen.add(cur)
                toks.append(cur)
                cur = str(self.samples_by_tok[cur].get("next") or "")
            if sname and toks:
                self.scene_tokens[sname] = toks

        self._calib_cache: Dict[str, NuScenesFrameCalib] = {}

    def match_token(
        self,
        *,
        frame_name: str = "",
        frame_idx: Optional[int] = None,
        total_frames: Optional[int] = None,
        camera_stems: Sequence[str] = (),
        allow_positional: bool = False,
    ) -> Optional[str]:
        stem = _strip_pc_stem(frame_name).lower() if frame_name else ""
        if stem and stem in self.by_lidar_stem:
            return self.by_lidar_stem[stem]
        ts = _extract_timestamp_16(frame_name)
        if ts and ts in self.by_timestamp:
            return self.by_timestamp[ts]
        for cstem in camera_stems:
            low = Path(cstem).stem.lower()
            if low in self.by_cam_stem:
                return self.by_cam_stem[low]
            cts = _extract_timestamp_16(low)
            if cts and cts in self.by_timestamp:
                return self.by_timestamp[cts]
        if stem:
            m = _SCENE_FRAME_RE.search(stem)
            if m:
                sname = m.group(1).lower()
                sidx = int(m.group(2))
                toks = self.scene_tokens.get(sname)
                if toks and 0 <= sidx < len(toks):
                    return toks[sidx]
        if allow_positional and frame_idx is not None:
            # Safe only when the metadata bundle carries a single scene (e.g. a per-scene ZIP).
            if len(self.scene_tokens) == 1:
                toks = next(iter(self.scene_tokens.values()))
                if 0 <= frame_idx < len(toks):
                    return toks[frame_idx]
            elif not self.scene_tokens and total_frames and len(self.samples_by_tok) == total_frames:
                ordered = sorted(self.samples_by_tok.values(), key=lambda r: int(r.get("timestamp", 0)))
                if 0 <= frame_idx < len(ordered):
                    return str(ordered[frame_idx]["token"])
        return None

    def build_calib(self, sample_token: str) -> Optional[NuScenesFrameCalib]:
        cached = self._calib_cache.get(sample_token)
        if cached is not None:
            return cached
        sd_lidar = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if sd_lidar is None:
            return None
        cs_lidar = self.cs_by_tok.get(sd_lidar["calibrated_sensor_token"])
        ep_lidar = self.ep_by_tok.get(sd_lidar["ego_pose_token"])
        if cs_lidar is None or ep_lidar is None:
            return None
        T_l2e = make_T(quat_to_rot(cs_lidar["rotation"]), cs_lidar["translation"])
        T_e2g = make_T(quat_to_rot(ep_lidar["rotation"]), ep_lidar["translation"])
        T_l2g = T_e2g @ T_l2e
        fwd_lidar = T_l2e[:3, :3].T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        norm = math.hypot(float(fwd_lidar[0]), float(fwd_lidar[1]))
        ego_fwd_xy = (float(fwd_lidar[0]) / norm, float(fwd_lidar[1]) / norm) if norm > 1e-6 else (0.0, 1.0)
        lidar_height = float(cs_lidar["translation"][2])

        cameras: Dict[str, NuScenesCameraCalib] = {}
        for cam_name in NUSC_CAMERAS:
            sd_cam = self.sd_by_sample_chan.get((sample_token, cam_name))
            if sd_cam is None:
                continue
            cs_cam = self.cs_by_tok.get(sd_cam["calibrated_sensor_token"])
            ep_cam = self.ep_by_tok.get(sd_cam["ego_pose_token"])
            if cs_cam is None or ep_cam is None:
                continue
            K = _as_3x3(cs_cam.get("camera_intrinsic"))
            if K is None:
                continue
            T_c2e = make_T(quat_to_rot(cs_cam["rotation"]), cs_cam["translation"])
            T_ec2g = make_T(quat_to_rot(ep_cam["rotation"]), ep_cam["translation"])
            T_l2c = np.linalg.inv(T_c2e) @ np.linalg.inv(T_ec2g) @ T_l2g
            cameras[cam_name] = NuScenesCameraCalib(
                name=cam_name,
                K=K,
                T_lidar_to_cam=T_l2c,
                width=int(sd_cam.get("width") or 1600),
                height=int(sd_cam.get("height") or 900),
            )
        if not cameras:
            return None

        smp = self.samples_by_tok.get(sample_token, {})
        sc = self.scenes_by_tok.get(smp.get("scene_token", ""), {})
        lg = self.logs_by_tok.get(sc.get("log_token", ""), {})
        calib = NuScenesFrameCalib(
            lidar_height=lidar_height,
            cameras=cameras,
            sample_token=sample_token,
            T_lidar_to_global=T_l2g,
            ego_forward_xy=ego_fwd_xy,
            location=str(lg.get("location") or ""),
            timestamp=int(smp.get("timestamp") or sd_lidar.get("timestamp") or 0),
        )
        self._calib_cache[sample_token] = calib
        return calib


def _parse_single_camera_json(data: Dict[str, Any], default_cam: str) -> Tuple[Optional[NuScenesCameraCalib], Optional[np.ndarray]]:
    """Parse one CVAT image-meta, Supervisely sensorsData, or generic camera JSON object."""
    pose = _as_4x4(data.get("T_lidar_to_global") or data.get("ego_pose") or data.get("pose"))
    K: Optional[np.ndarray] = None
    T_l2c: Optional[np.ndarray] = None
    w = int(data.get("width") or 0)
    h = int(data.get("height") or 0)
    cam_name = str(data.get("camera_name") or data.get("name") or default_cam)

    # (1) CVAT image-meta format: {"format": "cvat-image-meta", "camera": {"intrinsic_matrix", "extrinsic_matrix"}}
    if isinstance(data.get("camera"), dict):
        cam = data["camera"]
        K = _as_3x3(cam.get("intrinsic_matrix") or cam.get("intrinsic") or cam.get("K"))
        T_l2c = _as_4x4(
            cam.get("extrinsic_matrix")
            or cam.get("T_lidar_to_cam")
            or cam.get("lidar_to_cam")
            or cam.get("extrinsic")
        )
        w = int(cam.get("width") or w or 1600)
        h = int(cam.get("height") or h or 900)
        cam_name = str(cam.get("name") or cam_name)
        if pose is None:
            pose = _as_4x4(cam.get("ego_pose") or cam.get("T_lidar_to_global"))

    # (2) Supervisely sidecar: {"meta": {"sensorsData": {"intrinsicMatrix", "extrinsicMatrix"}}}
    if (K is None or T_l2c is None) and isinstance(data.get("meta"), dict):
        sd = data["meta"].get("sensorsData")
        if isinstance(sd, dict):
            K = _as_3x3(sd.get("intrinsicMatrix") or sd.get("intrinsic_matrix"))
            T_l2c = _as_4x4(sd.get("extrinsicMatrix") or sd.get("extrinsic_matrix"))
            w = int(sd.get("width") or data["meta"].get("width") or w or 1600)
            h = int(sd.get("height") or data["meta"].get("height") or h or 900)
            if pose is None:
                pose = _as_4x4(sd.get("egoPose") or sd.get("T_lidar_to_global"))

    # (3) Flat camera JSON: {"K": ..., "T_lidar_to_cam": ...}
    if K is None or T_l2c is None:
        K = _as_3x3(data.get("K") or data.get("intrinsic") or data.get("intrinsic_matrix"))
        T_l2c = _as_4x4(
            data.get("T_lidar_to_cam")
            or data.get("T")
            or data.get("extrinsic_matrix")
            or data.get("extrinsic")
        )
        w = int(w or 1600)
        h = int(h or 900)

    if K is None or T_l2c is None:
        return None, pose
    matched = _match_camera_name(cam_name) or cam_name
    return NuScenesCameraCalib(name=matched, K=K, T_lidar_to_cam=T_l2c, width=w, height=h), pose


def _parse_frame_calib_json_dict(data: Dict[str, Any]) -> Optional[NuScenesFrameCalib]:
    """Parse a per-frame or static-rig calib dict (NuScenesFrameCalib schema or flexible variant)."""
    if not isinstance(data, dict):
        return None
    raw_cams = data.get("cameras")
    if isinstance(raw_cams, dict) and raw_cams:
        cams: Dict[str, NuScenesCameraCalib] = {}
        for cname, cdata in raw_cams.items():
            if not isinstance(cdata, dict):
                continue
            K = _as_3x3(cdata.get("K") or cdata.get("intrinsic") or cdata.get("intrinsic_matrix"))
            T_l2c = _as_4x4(
                cdata.get("T_lidar_to_cam")
                or cdata.get("T")
                or cdata.get("extrinsic_matrix")
                or cdata.get("extrinsic")
            )
            if K is None or T_l2c is None:
                continue
            norm_cam = _match_camera_name(cname) or str(cname)
            cams[norm_cam] = NuScenesCameraCalib(
                name=norm_cam,
                K=K,
                T_lidar_to_cam=T_l2c,
                width=int(cdata.get("width") or 1600),
                height=int(cdata.get("height") or 900),
            )
        if not cams:
            return None
        pose = _as_4x4(data.get("T_lidar_to_global") or data.get("pose") or data.get("ego_pose"))
        raw_fwd = data.get("ego_forward_xy") or (0.0, 1.0)
        fx, fy = float(raw_fwd[0]), float(raw_fwd[1])
        fn = math.hypot(fx, fy)
        ego_fwd = (fx / fn, fy / fn) if fn > 1e-6 else (0.0, 1.0)
        return NuScenesFrameCalib(
            lidar_height=float(data.get("lidar_height", 1.84)),
            cameras=cams,
            sample_token=str(data.get("sample_token", "")),
            T_lidar_to_global=pose,
            ego_forward_xy=ego_fwd,
            location=str(data.get("location", "")),
            timestamp=int(data.get("timestamp", 0)),
        )

    # Single-camera JSON fallback.
    single_cam, pose = _parse_single_camera_json(data, "CAM_FRONT")
    if single_cam is not None:
        return NuScenesFrameCalib(
            lidar_height=float(data.get("lidar_height", 1.84)),
            cameras={single_cam.name: single_cam},
            T_lidar_to_global=pose,
        )
    return None


def _parse_kitti_calib_txt(text: str) -> Optional[NuScenesFrameCalib]:
    """Parse KITTI ``calib/*.txt`` (``P2``, ``R0_rect``, ``Tr_velo_to_cam``) into ``NuScenesFrameCalib``."""
    vals: Dict[str, np.ndarray] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        toks = [t for t in v.strip().split() if t]
        try:
            arr = np.array([float(t) for t in toks], dtype=np.float64)
        except ValueError:
            continue
        vals[k.strip()] = arr
    p2 = vals.get("P2")
    tr = vals.get("Tr_velo_to_cam")
    if p2 is None or p2.size < 12 or tr is None or tr.size < 12:
        return None
    P2 = p2[:12].reshape(3, 4)
    K = P2[:3, :3].copy()
    R0 = np.eye(4, dtype=np.float64)
    r0_raw = vals.get("R0_rect")
    if r0_raw is not None and r0_raw.size >= 9:
        R0[:3, :3] = r0_raw[:9].reshape(3, 3)
    Tr = np.eye(4, dtype=np.float64)
    Tr[:3, :] = tr[:12].reshape(3, 4)
    # Fold P2's camera-frame baseline translation (K^-1 @ P2[:, 3]) into T_lidar_to_cam.
    T_shift = np.eye(4, dtype=np.float64)
    try:
        T_shift[:3, 3] = np.linalg.solve(K, P2[:, 3])
    except np.linalg.LinAlgError:
        pass
    T_l2c = T_shift @ R0 @ Tr
    cam = NuScenesCameraCalib(name="CAM_FRONT", K=K, T_lidar_to_cam=T_l2c, width=1242, height=375)
    return NuScenesFrameCalib(lidar_height=1.73, cameras={"CAM_FRONT": cam})


def _find_nuscenes_meta_dir(root: Path, max_depth: int = 3) -> Optional[Path]:
    """Search ``root`` up to ``max_depth`` levels for a folder holding the 5 core nuScenes JSON tables."""
    if not root.is_dir():
        return None
    queue: List[Tuple[Path, int]] = [(root, 0)]
    while queue:
        cur, depth = queue.pop(0)
        if all((cur / tbl).is_file() for tbl in _NUSC_REQUIRED_TABLES):
            return cur
        if depth >= max_depth:
            continue
        try:
            for child in sorted(cur.iterdir()):
                if child.is_dir() and not child.name.startswith(".") and child.name != "__MACOSX":
                    queue.append((child, depth + 1))
        except OSError:
            continue
    return None


class _CvatRawZipIndex:
    """Read-only index over one CVAT task's extracted ZIP folder (``/cvat_data/data/<data_id>/raw``)."""

    def __init__(self, raw_dir: Path) -> None:
        self.raw_dir = raw_dir
        self.nusc_index: Optional[_NuScenesTableIndex] = None
        self.sidecar_by_stem: Dict[str, NuScenesFrameCalib] = {}
        self.calib_json_by_stem: Dict[str, NuScenesFrameCalib] = {}
        self.calib_json_by_idx: Dict[int, NuScenesFrameCalib] = {}
        self.static_rig_calib: Optional[NuScenesFrameCalib] = None
        self.kitti_by_stem: Dict[str, NuScenesFrameCalib] = {}
        self.kitti_static: Optional[NuScenesFrameCalib] = None
        self.related_cam_stems_by_stem: Dict[str, List[str]] = {}
        self.first_pcd_path: Optional[Path] = None
        self.has_related_images: bool = False
        self._scan()

    def _scan(self) -> None:
        # 1. Inspect manifest.jsonl for related_images + optional related_image_metadata.
        manifest_path = self.raw_dir / "manifest.jsonl"
        if manifest_path.is_file():
            self._scan_manifest(manifest_path)

        # 2. Scan related_images/ folders for camera filenames and per-image sidecar JSONs.
        rel_root = self.raw_dir / "related_images"
        if rel_root.is_dir():
            for folder in sorted(rel_root.iterdir()):
                if not folder.is_dir():
                    continue
                # CVAT names related_images folder "<stem>_pcd" or "<stem>".
                fname = folder.name
                stem = fname[:-4] if fname.lower().endswith("_pcd") else fname
                stem_key = stem.lower()
                cam_stems: List[str] = self.related_cam_stems_by_stem.setdefault(stem_key, [])
                cams_from_sidecar: Dict[str, NuScenesCameraCalib] = {}
                sidecar_pose: Optional[np.ndarray] = None
                for entry in sorted(folder.iterdir()):
                    if not entry.is_file():
                        continue
                    low = entry.name.lower()
                    if entry.suffix.lower() in _IMAGE_EXTS:
                        self.has_related_images = True
                        cam_stems.append(entry.stem)
                    elif low.endswith(".json"):
                        try:
                            obj = json.loads(entry.read_text(encoding="utf-8"))
                        except Exception:
                            continue
                        if not isinstance(obj, dict):
                            continue
                        default_cam = _match_camera_name(entry.name) or entry.stem
                        cam_c, pose_c = _parse_single_camera_json(obj, default_cam)
                        if cam_c is not None:
                            cams_from_sidecar[cam_c.name] = cam_c
                        if pose_c is not None and sidecar_pose is None:
                            sidecar_pose = pose_c
                if cams_from_sidecar and stem_key not in self.sidecar_by_stem:
                    self.sidecar_by_stem[stem_key] = NuScenesFrameCalib(
                        lidar_height=1.84,
                        cameras=cams_from_sidecar,
                        T_lidar_to_global=sidecar_pose,
                    )

        # 3. Locate first .pcd file (used by preflight to peek for # NUSCENES_* headers).
        pc_dir = self.raw_dir / "pointcloud"
        if pc_dir.is_dir():
            for p in sorted(pc_dir.iterdir()):
                if p.is_file() and p.suffix.lower() == ".pcd":
                    self.first_pcd_path = p
                    break
        if self.first_pcd_path is None:
            for p in sorted(self.raw_dir.glob("*.pcd")):
                if p.is_file():
                    self.first_pcd_path = p
                    break

        # 4. Detect raw nuScenes metadata JSON tables inside the ZIP.
        meta_dir = _find_nuscenes_meta_dir(self.raw_dir, max_depth=3)
        if meta_dir is not None:
            try:
                rel_label = str(meta_dir.relative_to(self.raw_dir))
                if rel_label == ".":
                    rel_label = "ZIP root"
                self.nusc_index = _NuScenesTableIndex(meta_dir, label=f"nuScenes metadata ({rel_label})")
            except Exception as exc:
                logger.warning("Failed to index nuScenes metadata in %s: %s", meta_dir, exc)

        # 5. Detect calib/*.json, calib.json, calibration.json, calib/*.txt.
        calib_dirs = [d for d in (self.raw_dir / "calib", self.raw_dir / "calibration") if d.is_dir()]
        for cdir in calib_dirs:
            for entry in sorted(cdir.iterdir()):
                if not entry.is_file():
                    continue
                suf = entry.suffix.lower()
                if suf == ".json":
                    self._load_calib_json_file(entry)
                elif suf == ".txt":
                    try:
                        parsed = _parse_kitti_calib_txt(entry.read_text(encoding="utf-8", errors="ignore"))
                    except OSError:
                        parsed = None
                    if parsed is not None:
                        key = entry.stem.lower()
                        if key in ("calib", "calibration"):
                            self.kitti_static = parsed
                        else:
                            self.kitti_by_stem[key] = parsed
        for top_name in ("calib.json", "calibration.json"):
            top_file = self.raw_dir / top_name
            if top_file.is_file():
                self._load_calib_json_file(top_file)

    def _scan_manifest(self, manifest_path: Path) -> None:
        try:
            lines = manifest_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return
        for line in lines:
            line = line.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            name = rec.get("name")
            if not name:
                continue
            stem_key = _strip_pc_stem(str(name)).lower()
            meta = rec.get("meta")
            if not isinstance(meta, dict):
                continue
            rel_imgs = meta.get("related_images") or []
            if rel_imgs:
                self.has_related_images = True
                cam_stems = self.related_cam_stems_by_stem.setdefault(stem_key, [])
                for r in rel_imgs:
                    cam_stems.append(Path(str(r)).stem)
            rel_meta = meta.get("related_image_metadata")
            if isinstance(rel_meta, dict) and rel_meta:
                cams: Dict[str, NuScenesCameraCalib] = {}
                pose: Optional[np.ndarray] = None
                for img_key, mdata in rel_meta.items():
                    if not isinstance(mdata, dict):
                        continue
                    default_cam = _match_camera_name(str(img_key)) or Path(str(img_key)).stem
                    cam_c, pose_c = _parse_single_camera_json(mdata, default_cam)
                    if cam_c is not None:
                        cams[cam_c.name] = cam_c
                    if pose_c is not None and pose is None:
                        pose = pose_c
                if cams:
                    self.sidecar_by_stem[stem_key] = NuScenesFrameCalib(
                        lidar_height=1.84,
                        cameras=cams,
                        T_lidar_to_global=pose,
                    )

    def _load_calib_json_file(self, path: Path) -> None:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        # Combined multi-frame file: {"frames": {"0": {...}, ...}} or top-level stem keys.
        if isinstance(obj.get("frames"), dict):
            for k, v in obj["frames"].items():
                parsed = _parse_frame_calib_json_dict(v)
                if parsed is None:
                    continue
                ks = str(k).strip()
                if ks.isdigit():
                    self.calib_json_by_idx[int(ks)] = parsed
                else:
                    self.calib_json_by_stem[_strip_pc_stem(ks).lower()] = parsed
            return
        direct = _parse_frame_calib_json_dict(obj)
        if direct is not None:
            stem = path.stem.lower()
            if stem in ("calib", "calibration", "rig", "static"):
                self.static_rig_calib = direct
            else:
                self.calib_json_by_stem[stem] = direct
                if stem.isdigit():
                    self.calib_json_by_idx[int(stem)] = direct
            return
        # Map keyed directly by frame stem / index: {"scene-0103_000": {"cameras": ...}, ...}
        found_any = False
        for k, v in obj.items():
            if not isinstance(v, dict):
                continue
            parsed = _parse_frame_calib_json_dict(v)
            if parsed is None:
                continue
            found_any = True
            ks = str(k).strip()
            if ks.isdigit():
                self.calib_json_by_idx[int(ks)] = parsed
            else:
                self.calib_json_by_stem[_strip_pc_stem(ks).lower()] = parsed
        if found_any:
            return

    def resolve_frame(
        self,
        *,
        frame_idx: int,
        frame_name: str,
        total_frames: int,
        camera_stems: Sequence[str] = (),
    ) -> Optional[ResolvedFrameCalib]:
        stem_key = _strip_pc_stem(frame_name).lower() if frame_name else f"frame_{frame_idx:06d}"
        all_cam_stems = list(camera_stems) + list(self.related_cam_stems_by_stem.get(stem_key, ()))

        # (1a) CVAT v2.85 manifest / Supervisely per-image sidecar JSONs
        if stem_key in self.sidecar_by_stem:
            return ResolvedFrameCalib(
                calib=self.sidecar_by_stem[stem_key],
                source="cvat_zip_sidecar",
                detail="CVAT/Supervisely related_images sidecar",
            )

        # (1b) Raw nuScenes metadata JSON tables inside ZIP
        if self.nusc_index is not None:
            tok = self.nusc_index.match_token(
                frame_name=frame_name,
                frame_idx=frame_idx,
                total_frames=total_frames,
                camera_stems=all_cam_stems,
                allow_positional=True,
            )
            if tok is not None:
                cal = self.nusc_index.build_calib(tok)
                if cal is not None:
                    return ResolvedFrameCalib(
                        calib=cal,
                        source="cvat_zip_nuscenes",
                        detail=self.nusc_index.label,
                    )

        # (1c) calib/*.json or calib.json
        for key in (stem_key, f"{frame_idx:06d}", str(frame_idx)):
            if key in self.calib_json_by_stem:
                return ResolvedFrameCalib(
                    calib=self.calib_json_by_stem[key],
                    source="cvat_zip_calib_json",
                    detail="calib/*.json in CVAT ZIP",
                )
        if frame_idx in self.calib_json_by_idx:
            return ResolvedFrameCalib(
                calib=self.calib_json_by_idx[frame_idx],
                source="cvat_zip_calib_json",
                detail="calib.json in CVAT ZIP",
            )
        if self.static_rig_calib is not None:
            return ResolvedFrameCalib(
                calib=self.static_rig_calib,
                source="cvat_zip_calib_json",
                detail="static calib.json in CVAT ZIP",
            )

        # (1d) calib/*.txt (KITTI)
        for key in (stem_key, f"{frame_idx:06d}", str(frame_idx)):
            if key in self.kitti_by_stem:
                return ResolvedFrameCalib(
                    calib=self.kitti_by_stem[key],
                    source="cvat_zip_kitti",
                    detail="calib/*.txt (KITTI) in CVAT ZIP",
                )
        if self.kitti_static is not None:
            return ResolvedFrameCalib(
                calib=self.kitti_static,
                source="cvat_zip_kitti",
                detail="calib.txt (KITTI) in CVAT ZIP",
            )
        return None


class CalibrationResolver:
    """Unified calibration lookup across CVAT raw ZIPs, PCD headers, nuScenes dataroot, sidecars, and nominal rigs."""

    def __init__(
        self,
        project_root: Path,
        *,
        cvat_data_dir: Optional[Path] = None,
        nuscenes_dataroot: Optional[Path] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        if cvat_data_dir is not None:
            self.cvat_data_dir: Optional[Path] = Path(cvat_data_dir)
        else:
            env_cvat = os.environ.get("AUTOLABEL_CVAT_DATA_DIR", "").strip()
            self.cvat_data_dir = Path(env_cvat) if env_cvat else Path("/cvat_data")

        if nuscenes_dataroot is not None:
            self.nuscenes_dataroot: Optional[Path] = Path(nuscenes_dataroot)
        else:
            env_nusc = os.environ.get("AUTOLABEL_NUSCENES_DATAROOT", "").strip()
            self.nuscenes_dataroot = Path(env_nusc) if env_nusc else (self.project_root / "datasets" / "nuscenes")

        self._lock = threading.Lock()
        self._raw_cache: Dict[int, Tuple[float, _CvatRawZipIndex]] = {}
        self._dataroot_index: Optional[_NuScenesTableIndex] = None
        self._dataroot_checked = False
        self._nominal_rigs: Optional[Dict[str, Any]] = None

    def _safe_cvat_raw_dir(self, data_id: Optional[int]) -> Optional[Path]:
        if data_id is None or self.cvat_data_dir is None:
            return None
        try:
            did = int(data_id)
        except (TypeError, ValueError):
            return None
        if did <= 0:
            return None
        try:
            root = self.cvat_data_dir.resolve()
            if not root.is_dir():
                return None
            candidate = (root / "data" / str(did) / "raw").resolve()
            candidate.relative_to(root)
            return candidate if candidate.is_dir() else None
        except (OSError, ValueError):
            return None

    def _get_raw_index(self, data_id: Optional[int]) -> Optional[_CvatRawZipIndex]:
        raw_dir = self._safe_cvat_raw_dir(data_id)
        if raw_dir is None:
            return None
        try:
            mtime = raw_dir.stat().st_mtime
        except OSError:
            return None
        did = int(data_id)  # type: ignore[arg-type]
        with self._lock:
            cached = self._raw_cache.get(did)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        idx = _CvatRawZipIndex(raw_dir)
        with self._lock:
            self._raw_cache[did] = (mtime, idx)
        return idx

    def _get_dataroot_index(self) -> Optional[_NuScenesTableIndex]:
        with self._lock:
            if self._dataroot_checked:
                return self._dataroot_index
        idx: Optional[_NuScenesTableIndex] = None
        if self.nuscenes_dataroot is not None and self.nuscenes_dataroot.is_dir():
            meta_dir = _find_nuscenes_meta_dir(self.nuscenes_dataroot, max_depth=2)
            if meta_dir is not None:
                try:
                    idx = _NuScenesTableIndex(meta_dir, label=f"server nuScenes dataroot ({meta_dir.name})")
                except Exception as exc:
                    logger.warning("Failed to load nuScenes dataroot index at %s: %s", meta_dir, exc)
        with self._lock:
            self._dataroot_index = idx
            self._dataroot_checked = True
        return idx

    def _load_nominal_rig(self, calibration_mode: str, hints: Sequence[str]) -> Optional[ResolvedFrameCalib]:
        mode = str(calibration_mode or "auto").strip().lower()
        if mode == "auto":
            return None
        if self._nominal_rigs is None:
            if not _NOMINAL_RIGS_PATH.is_file():
                return None
            try:
                self._nominal_rigs = json.loads(_NOMINAL_RIGS_PATH.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load nominal nuScenes rigs: %s", exc)
                self._nominal_rigs = {}
        rigs = (self._nominal_rigs or {}).get("rigs") or {}
        if not rigs:
            return None
        if mode == "nominal_n008":
            rig_key = "n008"
        elif mode == "nominal_n015":
            rig_key = "n015"
        elif mode == "nominal_nuscenes_auto":
            detected = _extract_vehicle_prefix(hints)
            rig_key = detected if detected in rigs else str(self._nominal_rigs.get("default") or next(iter(rigs)))
        else:
            return None
        rig = rigs.get(rig_key)
        if not isinstance(rig, dict):
            return None
        calib = _parse_frame_calib_json_dict(rig)
        if calib is None:
            return None
        return ResolvedFrameCalib(
            calib=calib,
            source="nominal_nuscenes",
            detail=f"nominal nuScenes rig ({rig_key} / {rig.get('location', 'unknown')})",
        )

    def resolve_frame(
        self,
        *,
        frame_idx: int,
        frame_name: str,
        pc_path: Optional[Path] = None,
        data_id: Optional[int] = None,
        total_frames: int = 0,
        camera_stems: Sequence[str] = (),
        calibration_mode: str = "auto",
    ) -> Optional[ResolvedFrameCalib]:
        """Resolve calibration for a single frame using the 5-tier priority chain."""
        stem = _strip_pc_stem(frame_name) if frame_name else (pc_path.stem if pc_path else f"frame_{frame_idx:06d}")

        # Tier 1: Automatically read directly from CVAT's extracted ZIP folder (read-only).
        raw_idx = self._get_raw_index(data_id)
        if raw_idx is not None:
            hit = raw_idx.resolve_frame(
                frame_idx=frame_idx,
                frame_name=frame_name or stem,
                total_frames=total_frames,
                camera_stems=camera_stems,
            )
            if hit is not None:
                return hit

        # Tier 2: Embedded # NUSCENES_* comments inside .pcd header (prepared tasks).
        pcd_calib: Optional[NuScenesFrameCalib] = None
        if pc_path is not None and pc_path.is_file():
            try:
                pcd_calib = parse_nuscenes_pcd_header(pc_path.read_bytes()[:32768])
            except OSError:
                pcd_calib = None
        if pcd_calib is not None and pcd_calib.cameras:
            # Enrich missing location/ego_forward/timestamp from legacy sidecar or dataroot if available.
            if pcd_calib.T_lidar_to_global is None or not pcd_calib.location:
                sidecar = load_nuscenes_sidecar(self.project_root, stem)
                if sidecar is None:
                    dr = self._get_dataroot_index()
                    if dr is not None:
                        tok = dr.match_token(frame_name=frame_name or stem, camera_stems=camera_stems, allow_positional=False)
                        if tok is not None:
                            sidecar = dr.build_calib(tok)
                if sidecar is not None:
                    if pcd_calib.T_lidar_to_global is None:
                        pcd_calib.T_lidar_to_global = sidecar.T_lidar_to_global
                    if not pcd_calib.location:
                        pcd_calib.location = sidecar.location
                    if pcd_calib.timestamp <= 0:
                        pcd_calib.timestamp = sidecar.timestamp
                    pcd_calib.ego_forward_xy = sidecar.ego_forward_xy
            return ResolvedFrameCalib(calib=pcd_calib, source="pcd_header", detail="# NUSCENES_* in .pcd header")

        # Tier 3: Auto-match mounted nuScenes dataroot by filename / timestamp / camera name / scene stem.
        dr = self._get_dataroot_index()
        if dr is not None:
            all_cam_stems = list(camera_stems)
            if raw_idx is not None:
                all_cam_stems.extend(raw_idx.related_cam_stems_by_stem.get(stem.lower(), ()))
            tok = dr.match_token(
                frame_name=frame_name or stem,
                frame_idx=frame_idx,
                total_frames=total_frames,
                camera_stems=all_cam_stems,
                allow_positional=False,
            )
            if tok is not None:
                cal = dr.build_calib(tok)
                if cal is not None:
                    return ResolvedFrameCalib(calib=cal, source="dataroot_match", detail=dr.label)

        # Tier 4: Legacy datasets/nuscenes_cvat/calib_index.json sidecar.
        legacy = load_nuscenes_sidecar(self.project_root, stem)
        if legacy is not None and legacy.cameras:
            return ResolvedFrameCalib(
                calib=legacy,
                source="legacy_sidecar",
                detail="datasets/nuscenes_cvat/calib_index.json",
            )

        # Tier 5: Opt-in nominal nuScenes rig fallback (never silent in "auto" mode).
        hints = [frame_name or stem, *camera_stems]
        if raw_idx is not None:
            hints.extend(raw_idx.related_cam_stems_by_stem.get(stem.lower(), ()))
        return self._load_nominal_rig(calibration_mode, hints)

    def resolve_task_frames(
        self,
        *,
        frames: Iterable[int],
        frame_names: Dict[int, str],
        data_id: Optional[int] = None,
        total_frames: int = 0,
        calibration_mode: str = "auto",
    ) -> Tuple[Dict[int, ResolvedFrameCalib], str]:
        """Resolve calibration for multiple frames without requiring downloaded PCDs (uses raw/ + dataroot + sidecar)."""
        raw_idx = self._get_raw_index(data_id)
        out: Dict[int, ResolvedFrameCalib] = {}
        source_counts: Dict[str, int] = {}
        for f in frames:
            fi = int(f)
            fname = frame_names.get(fi, f"frame_{fi:06d}.pcd")
            pc_path: Optional[Path] = None
            if raw_idx is not None:
                cand = raw_idx.raw_dir / fname
                if cand.is_file():
                    pc_path = cand
                else:
                    alt = raw_idx.raw_dir / "pointcloud" / Path(fname).name
                    if alt.is_file():
                        pc_path = alt
            hit = self.resolve_frame(
                frame_idx=fi,
                frame_name=fname,
                pc_path=pc_path,
                data_id=data_id,
                total_frames=total_frames or len(frame_names),
                calibration_mode=calibration_mode,
            )
            if hit is not None:
                out[fi] = hit
                source_counts[hit.source] = source_counts.get(hit.source, 0) + 1
        dominant = max(source_counts, key=source_counts.get) if source_counts else "none"
        return out, dominant

    def inspect_task_calibration(
        self,
        *,
        data_id: Optional[int],
        active_frames: Sequence[int],
        frame_names: Dict[int, str],
        total_frames: int,
        calibration_mode: str = "auto",
    ) -> TaskCalibrationSummary:
        """Fast preflight inspection of calibration and camera availability for a CVAT task."""
        n_total = len(active_frames)
        if n_total == 0:
            return TaskCalibrationSummary(
                source="unknown",
                detail="",
                matched_frames=0,
                total_frames=0,
            )

        raw_idx = self._get_raw_index(data_id)
        has_cameras = True
        if raw_idx is not None and not raw_idx.has_related_images:
            has_cameras = False

        resolved, dominant = self.resolve_task_frames(
            frames=active_frames,
            frame_names=frame_names,
            data_id=data_id,
            total_frames=total_frames,
            calibration_mode=calibration_mode,
        )
        matched = len(resolved)
        has_ego = any(r.calib.T_lidar_to_global is not None for r in resolved.values())
        warnings: List[str] = []

        if not has_cameras:
            warnings.append(
                "This task ZIP has no camera images under related_images/. "
                "LiDAR tools (Fit ground, Snap, Track, Check-ID, Global Map) still work, "
                "but 2D->3D Frustum Auto-label requires surround camera images."
            )

        if matched > 0:
            sample_detail = next(iter(resolved.values())).detail
            if dominant == "nominal_nuscenes":
                warnings.append(
                    f"Using opt-in fallback calibration: {sample_detail}. "
                    "Exact calibration in the task ZIP (calib/*.json, nuScenes metadata, or .jpg.json sidecars) "
                    "gives higher 3D projection accuracy."
                )
                badge = f"Calibration: {sample_detail} ({matched}/{n_total} frames, fallback)"
            elif dominant.startswith("cvat_zip_"):
                badge = f"Calibration: auto-detected from CVAT ZIP ({sample_detail}, {matched}/{n_total} frames)"
            elif dominant == "pcd_header":
                badge = f"Calibration: embedded in .pcd header ({matched}/{n_total} frames)"
            elif dominant == "dataroot_match":
                badge = f"Calibration: auto-matched from {sample_detail} ({matched}/{n_total} frames)"
            else:
                badge = f"Calibration: {sample_detail} ({matched}/{n_total} frames)"
            if matched < n_total:
                warnings.append(
                    f"Calibration matched {matched}/{n_total} active frames; missing frames will fail during inference."
                )
            return TaskCalibrationSummary(
                source=dominant,
                detail=badge,
                matched_frames=matched,
                total_frames=n_total,
                has_ego_pose=has_ego,
                has_cameras=has_cameras,
                warnings=warnings,
            )

        # Nothing matched yet. Only flag a hard calibration missing warning when we actually could inspect raw_dir
        # (so remote/non-mounted deployments with # NUSCENES_* headers inside .pcd still work without false alarms).
        if raw_idx is not None:
            warnings.append(
                "No camera calibration found in this task ZIP or .pcd headers. "
                "Include calib/*.json, nuScenes metadata JSONs (v1.0-mini/*.json), or CVAT/Supervisely "
                ".jpg.json sidecars in the task ZIP — or select calibration_mode='nominal_nuscenes_auto' for quick testing."
            )
            return TaskCalibrationSummary(
                source="none",
                detail="Calibration: missing (plain .pcd without calib files in ZIP)",
                matched_frames=0,
                total_frames=n_total,
                has_ego_pose=False,
                has_cameras=has_cameras,
                warnings=warnings,
            )

        return TaskCalibrationSummary(
            source="unknown",
            detail="",
            matched_frames=0,
            total_frames=n_total,
            has_ego_pose=False,
            has_cameras=has_cameras,
            warnings=warnings,
        )


def serialize_cameras_for_api(calib: NuScenesFrameCalib) -> Dict[str, Dict[str, Any]]:
    """Convert ``NuScenesFrameCalib.cameras`` into the JSON schema expected by CVAT UI projection."""
    out: Dict[str, Dict[str, Any]] = {}
    for cname, cam in calib.cameras.items():
        out[cname] = {
            "name": cname,
            "K": [float(v) for v in np.asarray(cam.K, dtype=np.float64).reshape(9)],
            "T": [float(v) for v in np.asarray(cam.T_lidar_to_cam, dtype=np.float64).reshape(16)],
            "width": int(cam.width),
            "height": int(cam.height),
        }
    return out
