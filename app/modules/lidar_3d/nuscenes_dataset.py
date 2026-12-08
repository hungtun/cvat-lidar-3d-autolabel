"""Pure-Python/NumPy reader for nuScenes mini keyframes and annotations.

Loads nuScenes JSON metadata tables and keyframe sensor files without requiring
``nuscenes-devkit`` or ``pyquaternion``. GT annotation reading lives in
``load_gt()`` strictly for offline analysis, tuning, and evaluation; inference
pipelines must only consume ``load_sample()``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_CAMERAS,
    NUSC_CATEGORY_TO_DET,
    NuScenesCameraCalib,
    NuScenesFrameCalib,
    make_T,
    quat_to_rot,
    wrap_angle,
)

MINI_TRAIN_SCENES: List[str] = [
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
]

MINI_VAL_SCENES: List[str] = [
    "scene-0103",
    "scene-0916",
]


@dataclass
class NuScenesSampleInput:
    """Sensor-only inputs for a single nuScenes keyframe in LIDAR_TOP frame."""

    sample_token: str
    scene_name: str
    timestamp: int
    location: str
    points: np.ndarray  # (N, 4) float32 [x, y, z, intensity]; (N, 5) with the age column (points_with_age)
    calib: NuScenesFrameCalib
    images: Dict[str, np.ndarray]  # BGR images keyed by CAM_*
    # Seconds before the keyframe at which each point was measured (0 for the keyframe's own scan, > 0 for the
    # earlier sweeps merged into ``points``). None when only the keyframe scan was loaded.
    point_age_s: Optional[np.ndarray] = None


def resolve_nuscenes_dataroot(dataroot: Path | str, version: str = "v1.0-mini") -> Path:
    """Resolve the directory directly containing ``<version>/`` and ``samples/``."""
    root = Path(dataroot).expanduser().resolve()
    if (root / version).is_dir():
        return root
    nested = root / "nuscenes"
    if (nested / version).is_dir():
        return nested
    raise FileNotFoundError(f"Could not find nuScenes metadata folder {version!r} under {root}.")


def _load_table(meta_dir: Path, name: str) -> List[Dict[str, Any]]:
    path = meta_dir / f"{name}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing nuScenes metadata table: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class NuScenesMini:
    """Lightweight nuScenes dataset reader backed purely by JSON tables + NumPy."""

    def __init__(
        self, dataroot: Path | str, version: str = "v1.0-mini", *, n_sweeps: int = 1, sweep_min_range_m: float = 0.0,
        points_with_age: bool = False,
    ) -> None:
        """``n_sweeps`` > 1 merges that many LIDAR_TOP scans (the keyframe and the sweeps before it, about
        0.05 s apart) into every sample's points, moved into the keyframe's LIDAR_TOP frame with the ego poses.
        Points of the earlier sweeps closer than ``sweep_min_range_m`` (bird's-eye) are left out: near objects have
        points enough, and moving ones would leave a trail. With ``points_with_age`` a sample's points get a 5th
        column, each point's age in seconds (0 = the keyframe's own scan), which the pipeline uses to tell the
        scans apart."""
        self.root = resolve_nuscenes_dataroot(dataroot, version)
        self.version = version
        self.meta_dir = self.root / version
        self.n_sweeps = max(1, int(n_sweeps))
        self.sweep_min_range_m = max(0.0, float(sweep_min_range_m))
        self.points_with_age = bool(points_with_age)

        self.scenes: List[Dict[str, Any]] = _load_table(self.meta_dir, "scene")
        self.scenes_by_name: Dict[str, Dict[str, Any]] = {s["name"]: s for s in self.scenes}
        self.scenes_by_tok: Dict[str, Dict[str, Any]] = {s["token"]: s for s in self.scenes}
        self.samples_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "sample")
        }
        self.logs_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "log")
        }
        self.cs_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "calibrated_sensor")
        }
        self.ep_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "ego_pose")
        }
        self.sensor_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "sensor")
        }
        self.inst_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "instance")
        }
        self.cat_by_tok: Dict[str, Dict[str, Any]] = {
            r["token"]: r for r in _load_table(self.meta_dir, "category")
        }
        attr_path = self.meta_dir / "attribute.json"
        self.attr_name_by_tok: Dict[str, str] = (
            {r["token"]: str(r["name"]) for r in _load_table(self.meta_dir, "attribute")} if attr_path.is_file() else {}
        )

        self.sd_by_sample_chan: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.sd_by_tok: Dict[str, Dict[str, Any]] = {}
        for sd in _load_table(self.meta_dir, "sample_data"):
            self.sd_by_tok[sd["token"]] = sd
            if not sd.get("is_key_frame", False):
                continue
            cs = self.cs_by_tok.get(sd["calibrated_sensor_token"], {})
            sensor = self.sensor_by_tok.get(cs.get("sensor_token", ""), {})
            chan = str(sensor.get("channel") or "")
            if chan:
                self.sd_by_sample_chan[(sd["sample_token"], chan)] = sd

        self.anns_by_sample: Dict[str, List[Dict[str, Any]]] = {}
        self.ann_by_tok: Dict[str, Dict[str, Any]] = {}
        for ann in _load_table(self.meta_dir, "sample_annotation"):
            self.anns_by_sample.setdefault(ann["sample_token"], []).append(ann)
            self.ann_by_tok[ann["token"]] = ann

    def scene_names(self) -> List[str]:
        return [s["name"] for s in self.scenes]

    def scene_sample_tokens(self, scene_name: str, max_samples: Optional[int] = None) -> List[str]:
        scene_rec = self.scenes_by_name.get(scene_name)
        if scene_rec is None:
            raise ValueError(f"Scene {scene_name!r} not found. Available: {self.scene_names()}")
        tokens: List[str] = []
        cur_tok = str(scene_rec.get("first_sample_token") or "")
        while cur_tok:
            smp = self.samples_by_tok.get(cur_tok)
            if smp is None:
                break
            tokens.append(cur_tok)
            if max_samples is not None and len(tokens) >= max_samples:
                break
            cur_tok = str(smp.get("next") or "")
        return tokens

    def split_sample_tokens(
        self,
        split: str = "mini_train",
        max_samples_per_scene: Optional[int] = None,
    ) -> List[str]:
        if split == "mini_train":
            scenes = [s for s in MINI_TRAIN_SCENES if s in self.scenes_by_name]
        elif split == "mini_val":
            scenes = [s for s in MINI_VAL_SCENES if s in self.scenes_by_name]
        elif split == "all":
            scenes = self.scene_names()
        elif split in self.scenes_by_name:
            scenes = [split]
        else:
            raise ValueError(f"Unknown nuScenes split or scene: {split!r}")

        out: List[str] = []
        for sname in scenes:
            out.extend(self.scene_sample_tokens(sname, max_samples=max_samples_per_scene))
        return out

    def sample_meta(self, sample_token: str) -> Dict[str, Any]:
        smp = self.samples_by_tok[sample_token]
        scene_rec = self.scenes_by_tok.get(smp["scene_token"], {})
        log_rec = self.logs_by_tok.get(scene_rec.get("log_token", ""), {})
        return {
            "sample_token": sample_token,
            "scene_name": str(scene_rec.get("name", "")),
            "timestamp": int(smp.get("timestamp", 0)),
            "location": str(log_rec.get("location", "")),
        }

    def lidar_path(self, sample_token: str) -> Path:
        sd_lidar = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if sd_lidar is None:
            raise RuntimeError(f"Sample {sample_token} missing LIDAR_TOP keyframe.")
        return self.root / sd_lidar["filename"]

    def image_paths(self, sample_token: str) -> Dict[str, Path]:
        paths: Dict[str, Path] = {}
        for cam_name in NUSC_CAMERAS:
            sd_cam = self.sd_by_sample_chan.get((sample_token, cam_name))
            if sd_cam is None:
                continue
            img_path = self.root / sd_cam["filename"]
            if img_path.is_file():
                paths[cam_name] = img_path
        return paths

    def _lidar_transforms(self, sample_token: str) -> Tuple[np.ndarray, np.ndarray, float, Tuple[float, float]]:
        sd_lidar = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if sd_lidar is None:
            raise RuntimeError(f"Sample {sample_token} missing LIDAR_TOP keyframe.")
        cs_lidar = self.cs_by_tok[sd_lidar["calibrated_sensor_token"]]
        ep_lidar = self.ep_by_tok[sd_lidar["ego_pose_token"]]
        T_lidar_to_ego = make_T(quat_to_rot(cs_lidar["rotation"]), cs_lidar["translation"])
        T_ego_l_to_global = make_T(quat_to_rot(ep_lidar["rotation"]), ep_lidar["translation"])
        T_lidar_to_global = T_ego_l_to_global @ T_lidar_to_ego
        # In nuScenes ego coordinates +X is ego forward -> transform back into LIDAR_TOP frame.
        fwd_lidar = T_lidar_to_ego[:3, :3].T @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        norm = math.hypot(float(fwd_lidar[0]), float(fwd_lidar[1]))
        ego_fwd_xy = (
            (float(fwd_lidar[0]) / norm, float(fwd_lidar[1]) / norm) if norm > 1e-6 else (0.0, 1.0)
        )
        lidar_height = float(cs_lidar["translation"][2])
        return T_lidar_to_ego, T_lidar_to_global, lidar_height, ego_fwd_xy

    def build_frame_calib(self, sample_token: str) -> NuScenesFrameCalib:
        meta = self.sample_meta(sample_token)
        _T_l2e, T_lidar_to_global, lidar_height, ego_fwd_xy = self._lidar_transforms(sample_token)

        cameras: Dict[str, NuScenesCameraCalib] = {}
        for cam_name in NUSC_CAMERAS:
            sd_cam = self.sd_by_sample_chan.get((sample_token, cam_name))
            if sd_cam is None:
                continue
            img_path = self.root / sd_cam["filename"]
            if not img_path.is_file():
                continue
            cs_cam = self.cs_by_tok[sd_cam["calibrated_sensor_token"]]
            ep_cam = self.ep_by_tok[sd_cam["ego_pose_token"]]
            T_cam_to_ego = make_T(quat_to_rot(cs_cam["rotation"]), cs_cam["translation"])
            T_ego_c_to_global = make_T(quat_to_rot(ep_cam["rotation"]), ep_cam["translation"])
            T_lidar_to_cam = (
                np.linalg.inv(T_cam_to_ego) @ np.linalg.inv(T_ego_c_to_global) @ T_lidar_to_global
            )
            K = np.asarray(cs_cam["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
            cameras[cam_name] = NuScenesCameraCalib(
                name=cam_name,
                K=K,
                T_lidar_to_cam=T_lidar_to_cam,
                width=int(sd_cam.get("width") or 1600),
                height=int(sd_cam.get("height") or 900),
            )

        return NuScenesFrameCalib(
            lidar_height=lidar_height,
            cameras=cameras,
            sample_token=sample_token,
            T_lidar_to_global=T_lidar_to_global,
            ego_forward_xy=ego_fwd_xy,
            location=meta["location"],
            timestamp=meta["timestamp"],
        )

    def _sd_lidar_to_global(self, sd: Dict[str, Any]) -> np.ndarray:
        cs = self.cs_by_tok[sd["calibrated_sensor_token"]]
        ep = self.ep_by_tok[sd["ego_pose_token"]]
        return make_T(quat_to_rot(ep["rotation"]), ep["translation"]) @ make_T(quat_to_rot(cs["rotation"]), cs["translation"])

    def load_lidar_points(self, sample_token: str, n_sweeps: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Points ``(N, 4)`` [x, y, z, intensity] in the keyframe's LIDAR_TOP frame, and each point's age in seconds.

        With ``n_sweeps`` > 1 the sweeps recorded before the keyframe (following ``prev`` within the scene) are
        added after the keyframe's own points; every sweep is moved through the global frame with its own ego
        pose, so static objects line up. Moving objects leave a trail of up to ``(n_sweeps - 1) * 0.05`` s.
        """
        n = self.n_sweeps if n_sweeps is None else max(1, int(n_sweeps))
        key = self.sd_by_sample_chan.get((sample_token, "LIDAR_TOP"))
        if key is None:
            raise RuntimeError(f"Sample {sample_token} missing LIDAR_TOP keyframe.")
        points = np.fromfile(str(self.root / key["filename"]), dtype=np.float32).reshape(-1, 5)[:, :4].copy()
        if n == 1:
            return points, np.zeros(len(points), dtype=np.float32)
        to_key = np.linalg.inv(self._sd_lidar_to_global(key))
        parts, ages = [points], [np.zeros(len(points), dtype=np.float32)]
        sd = key
        for _ in range(n - 1):
            prev = sd.get("prev")
            if not prev or prev not in self.sd_by_tok:
                break
            sd = self.sd_by_tok[prev]
            path = self.root / sd["filename"]
            if not path.is_file():
                break
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 5)[:, :4].copy()
            M = to_key @ self._sd_lidar_to_global(sd)
            pts[:, :3] = (pts[:, :3].astype(np.float64) @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
            if self.sweep_min_range_m > 0:
                pts = pts[np.hypot(pts[:, 0], pts[:, 1]) >= self.sweep_min_range_m]
            parts.append(pts)
            ages.append(np.full(len(pts), (key["timestamp"] - sd["timestamp"]) * 1e-6, dtype=np.float32))
        return np.concatenate(parts), np.concatenate(ages)

    def load_sample(self, sample_token: str, *, load_images: bool = True) -> NuScenesSampleInput:
        meta = self.sample_meta(sample_token)
        points, ages = self.load_lidar_points(sample_token)
        if self.points_with_age:
            points = np.column_stack([points, ages]).astype(np.float32)
        calib = self.build_frame_calib(sample_token)

        images: Dict[str, np.ndarray] = {}
        if load_images:
            for cam_name, img_path in self.image_paths(sample_token).items():
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    images[cam_name] = img

        return NuScenesSampleInput(
            sample_token=sample_token,
            scene_name=meta["scene_name"],
            timestamp=meta["timestamp"],
            location=meta["location"],
            points=points,
            calib=calib,
            images=images,
            point_age_s=ages if self.n_sweeps > 1 else None,
        )

    def _ann_velocity(self, ann: Dict[str, Any]) -> Optional[List[float]]:
        """Global-frame XY velocity (m/s) from the previous/next annotation, as the nuScenes devkit does."""
        prev = self.ann_by_tok.get(ann.get("prev") or "")
        nxt = self.ann_by_tok.get(ann.get("next") or "")
        first = prev or ann
        last = nxt or ann
        if first is last:
            return None
        t0 = self.samples_by_tok.get(first["sample_token"], {}).get("timestamp")
        t1 = self.samples_by_tok.get(last["sample_token"], {}).get("timestamp")
        if t0 is None or t1 is None:
            return None
        dt = (float(t1) - float(t0)) * 1e-6
        if dt <= 0.0:
            return None
        if prev is not None and nxt is not None and dt > 3.0:
            # Same cap as the devkit: very long gaps make the estimate meaningless.
            return None
        dx = float(last["translation"][0]) - float(first["translation"][0])
        dy = float(last["translation"][1]) - float(first["translation"][1])
        return [round(dx / dt, 4), round(dy / dt, 4)]

    def load_gt(self, sample_token: str) -> List[Dict[str, Any]]:
        """Offline-only helper converting GT boxes to LIDAR_TOP ``[cx, cy, cz, l, w, h, yaw]``."""
        _T_l2e, T_lidar_to_global, _h, _fwd = self._lidar_transforms(sample_token)
        T_global_to_lidar = np.linalg.inv(T_lidar_to_global)

        gt_objs: List[Dict[str, Any]] = []
        for ann in self.anns_by_sample.get(sample_token, []):
            inst = self.inst_by_tok.get(ann["instance_token"])
            if inst is None:
                continue
            cat = self.cat_by_tok.get(inst["category_token"])
            if cat is None:
                continue
            det_cls = NUSC_CATEGORY_TO_DET.get(cat["name"])
            if det_cls is None:
                continue

            center_g = np.array([*ann["translation"], 1.0], dtype=np.float64)
            center_l = (T_global_to_lidar @ center_g)[:3]
            R_obj_g = quat_to_rot(ann["rotation"])
            R_obj_l = T_global_to_lidar[:3, :3] @ R_obj_g
            x_axis_l = R_obj_l @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
            yaw_l = wrap_angle(math.atan2(float(x_axis_l[1]), float(x_axis_l[0])))

            w_n, l_n, h_n = [float(v) for v in ann["size"][:3]]
            gt_objs.append(
                {
                    "category": det_cls,
                    "raw_category": cat["name"],
                    "box": [
                        round(float(center_l[0]), 4),
                        round(float(center_l[1]), 4),
                        round(float(center_l[2]), 4),
                        round(l_n, 4),
                        round(w_n, 4),
                        round(h_n, 4),
                        round(yaw_l, 4),
                    ],
                    "num_lidar_pts": int(ann.get("num_lidar_pts", 0)),
                    "num_radar_pts": int(ann.get("num_radar_pts", 0)),
                    "instance_token": str(ann.get("instance_token", "")),
                    "visibility_token": str(ann.get("visibility_token", "")),
                    "velocity": self._ann_velocity(ann),
                    # e.g. cycle.with_rider, vehicle.parked: the guideline ground truth reads these.
                    "attributes": [
                        self.attr_name_by_tok[t] for t in ann.get("attribute_tokens") or [] if t in self.attr_name_by_tok
                    ],
                }
            )
        return gt_objs
