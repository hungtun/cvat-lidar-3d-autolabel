"""2D perception for nuScenes 6-camera fusion.

Primary path (``AUTOLABEL_DET2D_UNIFIED_MODEL`` set, see ``from_env``): one fine-tuned 10-class nuImages
instance-segmentation model (``nuimages_10cls_yolo26x_seg.pt`` on GPU/MPS, ``nuimages_10cls_yolo26m_seg.onnx`` / ``.pt``
on CPU) plus a pose model (``AUTOLABEL_DET2D_POSE_MODEL``, default ``yolov8s-pose.pt``). With
``AUTOLABEL_DET2D_BACKEND=remote_http`` the batch runs on the GPU bridge (``det2d_remote_client.py``) with an
optional fall back to the local model.

Legacy fallback (no unified model configured; still what the Azure deploy ships):
1. ``yolov8s-seg.pt``: distinct COCO mapping for pedestrian, bicycle, car, motorcycle, bus, truck.
2. ``yolov8s-pose.pt``: 17-keypoint human skeletons (full image + 3x ROI crop) for pedestrians.
3. ``yolov8s-worldv2.pt`` (+ offline ``clip/ViT-B-32.pt``): open-vocabulary detection for
   ``traffic_cone``, ``barrier``, ``construction_vehicle``, and ``trailer``; ``nuimages_det_yolov8s.pt`` takes over
   barrier and construction_vehicle when present.

Detections are stored cleanly at low confidence thresholds and optionally cached per
``(sample_token, camera)`` for rapid offline nuScenes pipeline tuning without calling GT.
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CACHE_VERSION: str = "nusc_det2d_v1_imgsz1280"
# Class order of the nuImages-trained detector (scripts/nuimages_to_yolo.py).
NUIMAGES_CLASSES: Tuple[str, ...] = ("traffic_cone", "barrier", "construction_vehicle", "trailer")
# Classes the trained detector takes over from YOLO-World by default (docs/TRACKING.md, section 13): it lifts barrier
# and construction-vehicle AP; YOLO-World stays better for trailers and on par for traffic cones.
NUIMAGES_REPLACE_CLASSES: Tuple[str, ...] = ("barrier", "construction_vehicle")

# Full 10-class nuScenes order emitted by unified fine-tuned detectors (YOLO26-seg / RT-DETR-x).
UNIFIED_NUSC_CLASSES: Tuple[str, ...] = (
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
)

SEG_CLASS_MAP: Dict[int, str] = {
    0: "pedestrian",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

WORLD_PROMPTS: List[str] = [
    "traffic cone",
    "construction barrier",
    "concrete barrier",
    "road barrier",
    "excavator",
    "construction vehicle",
    "trailer",
    "semi trailer",
]

WORLD_PROMPT_TO_CLS: Dict[str, str] = {
    "traffic cone": "traffic_cone",
    "construction barrier": "barrier",
    "concrete barrier": "barrier",
    "road barrier": "barrier",
    "excavator": "construction_vehicle",
    "construction vehicle": "construction_vehicle",
    "trailer": "trailer",
    "semi trailer": "trailer",
}


@dataclass
class Det2D:
    """Normalized 2D detection on one nuScenes surround camera image."""

    cls_type: str
    box2d: Tuple[float, float, float, float]  # (x1, y1, x2, y2) pixels
    confidence: float
    mask_poly: Optional[np.ndarray] = None  # (M, 2) float32 or None
    keypoints: Optional[np.ndarray] = None  # (17, 3) float32 [x, y, conf] or None
    branch: str = "seg"


def _bbox_iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / max(1e-9, union))


def _nms_same_class(dets: List[Det2D], iou_thresh: float = 0.55) -> List[Det2D]:
    if len(dets) <= 1:
        return dets
    by_cls: Dict[str, List[Det2D]] = {}
    for d in dets:
        by_cls.setdefault(d.cls_type, []).append(d)
    kept: List[Det2D] = []
    for _cls, group in by_cls.items():
        group_sorted = sorted(group, key=lambda x: x.confidence, reverse=True)
        cls_kept: List[Det2D] = []
        for cand in group_sorted:
            if all(_bbox_iou_xyxy(cand.box2d, prev.box2d) < iou_thresh for prev in cls_kept):
                cls_kept.append(cand)
        kept.extend(cls_kept)
    return kept


def resolve_nuscenes_2d_weights(
    project_root: Path | str,
    local_models: Optional[Any] = None,
) -> Dict[str, Optional[Path]]:
    """Resolve local weight paths for seg, pose, worldv2, and offline CLIP."""
    root = Path(project_root).expanduser().resolve()
    weights_dir = root / "weights"

    def _pick(model_id: str, rel_fallback: str) -> Optional[Path]:
        if local_models is not None:
            try:
                p = Path(local_models.resolve_model_path(model_id))
                if p.is_file():
                    return p
            except Exception:
                pass
        p2 = weights_dir / rel_fallback
        return p2 if p2.is_file() else None

    clip_path: Optional[Path] = None
    if local_models is not None:
        try:
            cp = Path(local_models.resolve_dependency_path("yolov8s_worldv2", "clip_vit_b32"))
            if cp.is_file():
                clip_path = cp
        except Exception:
            pass
    if clip_path is None:
        cp2 = weights_dir / "clip" / "ViT-B-32.pt"
        if cp2.is_file():
            clip_path = cp2

    return {
        "seg": _pick("yolov8s_seg", "yolov8s-seg.pt"),
        "pose": _pick("yolov8s_pose", "yolov8s-pose.pt"),
        "world": _pick("yolov8s_worldv2", "yolov8s-worldv2.pt"),
        "clip": clip_path,
        # Optional 4-class detector trained on nuImages (legacy path; trained with the former train_nuimages_det.py).
        "nuimages": _pick("nuimages_det_yolov8s", "nuimages_det_yolov8s.pt"),
    }


class NuScenesDetector2D:
    """Lazy-loaded multi-model 2D detector with disk-cache support."""

    def __init__(
        self,
        project_root: Path | str,
        *,
        local_models: Optional[Any] = None,
        seg_conf: float = 0.05,
        pose_conf: float = 0.10,
        pose_only_conf: float = 0.55,
        world_conf: float = 0.03,
        imgsz: int = 1280,
        device: Optional[str] = None,
        enable_pose: bool = True,
        enable_world: bool = True,
        enable_nuimages: bool = True,
        nuimages_conf: float = 0.15,
        nuimages_classes: Sequence[str] = NUIMAGES_REPLACE_CLASSES,
        backend: str = "local",
        remote_url: Optional[str] = None,
        remote_token: Optional[str] = None,
        remote_timeout_s: float = 600.0,
        fallback_to_local: bool = True,
        unified_model_path: Optional[Path | str] = None,
        unified_max_det: int = 300,
        pose_model_path: Optional[Path | str] = None,
        remote_target: Optional[str] = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        self.local_models = local_models
        self.seg_conf = float(seg_conf)
        self.pose_conf = float(pose_conf)
        self.pose_only_conf = float(pose_only_conf)
        self.world_conf = float(world_conf)
        self.imgsz = int(imgsz)
        self.device = device
        self.enable_pose = bool(enable_pose)
        self.enable_world = bool(enable_world)
        self.nuimages_conf = float(nuimages_conf)
        backend_norm = str(backend or "local").strip().lower()
        if backend_norm not in ("local", "remote_http"):
            raise ValueError(f"Unsupported det2d backend={backend!r}; choose 'local' or 'remote_http'.")
        self.backend: str = backend_norm
        self.remote_url: Optional[str] = str(remote_url).strip().rstrip("/") if remote_url else None
        self.remote_token: Optional[str] = str(remote_token).strip() if remote_token else None
        self.remote_timeout_s: float = float(remote_timeout_s)
        self.fallback_to_local: bool = bool(fallback_to_local)
        # Which GPU of the bridge runs the batch: "local" (the bridge computer's own) or "colab".
        self.remote_target: Optional[str] = str(remote_target).strip().lower() if remote_target else None
        self.unified_max_det: int = int(unified_max_det)
        self._unified_path: Optional[Path] = None
        if unified_model_path is not None and str(unified_model_path).strip():
            up = Path(unified_model_path).expanduser()
            if not up.is_absolute():
                up = (self.project_root / up).resolve()
            if up.is_file():
                self._unified_path = up
            else:
                logger.warning("Configured unified_model_path does not exist (%s); using default multi-branch weights.", up)
        self._pose_override_path: Optional[Path] = None
        if pose_model_path is not None and str(pose_model_path).strip():
            pp = Path(pose_model_path).expanduser()
            if not pp.is_absolute():
                pp = (self.project_root / pp).resolve()
            if pp.is_file():
                self._pose_override_path = pp
        # When weights/nuimages_det_yolov8s.pt exists it replaces YOLO-World for the classes in nuimages_classes;
        # YOLO-World keeps the others.
        self.nuimages_classes: Tuple[str, ...] = tuple(c for c in nuimages_classes if c in NUIMAGES_CLASSES)
        self._nuimages_path: Optional[Path] = (
            resolve_nuscenes_2d_weights(self.project_root, local_models).get("nuimages")
            if enable_nuimages and self.nuimages_classes and self._unified_path is None
            else None
        )
        if self._unified_path is not None:
            self.cache_version = f"nusc_det2d_unified_{self._unified_path.stem}_imgsz{self.imgsz}"
        else:
            self.cache_version = CACHE_VERSION
            if self._nuimages_path is not None:
                self.cache_version += "_nuim_" + "".join(c[0] for c in self.nuimages_classes)

        self._seg_model: Any = None
        self._unified_model: Any = None
        self._unified_is_rtdetr: bool = False
        self._pose_model: Any = None
        self._world_model: Any = None
        self._nuimages_model: Any = None
        self._models_loaded = False
        self._resolved_device: str = "cpu"

    @classmethod
    def from_env(
        cls,
        project_root: Path | str,
        *,
        local_models: Optional[Any] = None,
        enable_pose: bool = True,
        backend_override: Optional[str] = None,
        remote_target: Optional[str] = None,
        device_override: Optional[str] = None,
        unified_model_override: Optional[Path | str] = None,
        pose_model_override: Optional[Path | str] = None,
    ) -> "NuScenesDetector2D":
        """Build ``NuScenesDetector2D`` configured by ``AUTOLABEL_DET2D_*`` env vars.

        Env vars (all optional; defaults match legacy local multi-branch inference):
        - ``AUTOLABEL_DET2D_BACKEND``: ``local`` | ``remote_http`` (default: ``remote_http`` if URL set else ``local``)
        - ``AUTOLABEL_DET2D_REMOTE_URL``: e.g. ``http://host.docker.internal:8777`` (demo bridge or GPU server)
        - ``AUTOLABEL_DET2D_REMOTE_TOKEN``: optional bearer token
        - ``AUTOLABEL_DET2D_REMOTE_TIMEOUT``: request timeout seconds (default: ``600``)
        - ``AUTOLABEL_DET2D_FALLBACK_LOCAL``: ``1``/``true`` (default) or ``0``/``false``
        - ``AUTOLABEL_DET2D_UNIFIED_MODEL``: path to single 10-class ``.pt``/``.onnx`` (enterprise GPU or CPU fallback)
        - ``AUTOLABEL_DET2D_POSE_MODEL``: optional override pose weights path (e.g. ``weights/yolo26x-pose.pt``)
        - ``AUTOLABEL_DET2D_IMGSZ``: inference resolution (default: ``1280``)
        - ``AUTOLABEL_DET2D_MAX_DET``: max detections per image for unified model (default: ``300``)
        """
        remote_url = os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", "").strip() or None
        remote_token = os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "").strip() or None
        env_backend = os.environ.get("AUTOLABEL_DET2D_BACKEND", "").strip().lower()
        ov = (backend_override or "").strip().lower()
        if ov in ("local", "remote_http"):
            backend = ov
        elif env_backend in ("local", "remote_http"):
            backend = env_backend
        else:
            backend = "remote_http" if remote_url else "local"

        fb_raw = os.environ.get("AUTOLABEL_DET2D_FALLBACK_LOCAL", "1").strip().lower()
        fallback = fb_raw not in ("0", "false", "no", "off")
        try:
            timeout_s = float(os.environ.get("AUTOLABEL_DET2D_REMOTE_TIMEOUT", "600") or "600")
        except ValueError:
            timeout_s = 600.0
        try:
            imgsz = int(os.environ.get("AUTOLABEL_DET2D_IMGSZ", "1280") or "1280")
        except ValueError:
            imgsz = 1280
        try:
            max_det = int(os.environ.get("AUTOLABEL_DET2D_MAX_DET", "300") or "300")
        except ValueError:
            max_det = 300

        unified_raw = (
            str(unified_model_override).strip()
            if unified_model_override is not None and str(unified_model_override).strip()
            else (os.environ.get("AUTOLABEL_DET2D_UNIFIED_MODEL", "").strip() or None)
        )
        pose_raw = (
            str(pose_model_override).strip()
            if pose_model_override is not None and str(pose_model_override).strip()
            else (os.environ.get("AUTOLABEL_DET2D_POSE_MODEL", "").strip() or None)
        )
        return cls(
            project_root,
            local_models=local_models,
            imgsz=imgsz,
            device=device_override,
            enable_pose=enable_pose,
            backend=backend,
            remote_url=remote_url,
            remote_token=remote_token,
            remote_timeout_s=timeout_s,
            fallback_to_local=fallback,
            unified_model_path=unified_raw,
            unified_max_det=max_det,
            pose_model_path=pose_raw,
            remote_target=remote_target,
        )

    @property
    def prefers_batch(self) -> bool:
        """True when sequence callers should use ``detect_sequence_paths`` in one batch round-trip."""
        return self.backend == "remote_http" and bool(self.remote_url)

    def _select_device(self) -> str:
        if self.device:
            return str(self.device)
        if self.local_models is not None:
            try:
                return str(self.local_models.select_device())
            except Exception:
                pass
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _ensure_models(self) -> None:
        if self._models_loaded:
            return
        os.environ.setdefault("YOLO_OFFLINE", "True")
        from ultralytics import YOLO

        from app.modules.lidar_3d.det2d_remote_worker import lift_nms_time_limit

        lift_nms_time_limit()
        paths = resolve_nuscenes_2d_weights(self.project_root, self.local_models)
        self._resolved_device = self._select_device()

        pose_path = self._pose_override_path or paths["pose"]
        if self.enable_pose and pose_path is not None:
            self._pose_model = YOLO(str(pose_path))

        if self._unified_path is not None:
            self._unified_is_rtdetr = "rtdetr" in self._unified_path.name.lower()
            if self._unified_is_rtdetr:
                from ultralytics import RTDETR

                self._unified_model = RTDETR(str(self._unified_path))
            else:
                if self._unified_path.suffix.lower() == ".onnx" and "seg" in self._unified_path.stem.lower():
                    self._unified_model = YOLO(str(self._unified_path), task="segment")
                else:
                    self._unified_model = YOLO(str(self._unified_path))
            self._models_loaded = True
            return

        seg_path = paths["seg"]
        if seg_path is None:
            raise FileNotFoundError(
                f"Missing yolov8s-seg.pt weights under {self.project_root / 'weights'}."
            )
        self._seg_model = YOLO(str(seg_path))

        if self.enable_world and paths["world"] is not None:
            world_path = paths["world"]
            clip_path = paths["clip"]
            if clip_path is not None:
                import ultralytics.nn.text_model as tm

                prev_dir = tm.WEIGHTS_DIR
                # Ultralytics CLIP loader checks WEIGHTS_DIR / "clip" / "ViT-B-32.pt".
                tm.WEIGHTS_DIR = clip_path.parent.parent
                try:
                    w_model = YOLO(str(world_path))
                    w_model.set_classes(WORLD_PROMPTS)
                finally:
                    tm.WEIGHTS_DIR = prev_dir
            else:
                w_model = YOLO(str(world_path))
                w_model.set_classes(WORLD_PROMPTS)
            self._world_model = w_model

        if self._nuimages_path is not None:
            self._nuimages_model = YOLO(str(self._nuimages_path))

        self._models_loaded = True

    def detect_image(self, image_bgr: np.ndarray) -> List[Det2D]:
        """Run seg + pose (+ ROI crop) + YOLO-World on a single BGR camera image."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        self._ensure_models()
        h_img, w_img = image_bgr.shape[:2]

        seg_dets: List[Det2D] = []
        if self._unified_model is not None:
            u_kwargs: Dict[str, Any] = {
                "conf": self.seg_conf,
                "imgsz": self.imgsz,
                "max_det": self.unified_max_det,
                "device": self._resolved_device,
                "verbose": False,
            }
            if not self._unified_is_rtdetr:
                u_kwargs["iou"] = 0.55
            u_res = self._unified_model.predict(image_bgr, **u_kwargs)
            if u_res:
                r0 = u_res[0]
                boxes = getattr(r0, "boxes", None)
                masks = getattr(r0, "masks", None)
                masks_xy = getattr(masks, "xy", None) if masks is not None else None
                names = getattr(r0, "names", None) or {}
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for i in range(len(xyxy)):
                        ci = int(clss[i])
                        raw_name = names.get(ci) if isinstance(names, dict) else None
                        det_cls = str(raw_name).strip().lower() if raw_name is not None else None
                        if det_cls not in UNIFIED_NUSC_CLASSES:
                            det_cls = UNIFIED_NUSC_CLASSES[ci] if 0 <= ci < len(UNIFIED_NUSC_CLASSES) else None
                        if det_cls is None:
                            continue
                        poly: Optional[np.ndarray] = None
                        if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 3:
                            poly = np.asarray(masks_xy[i], dtype=np.float32)
                        b = tuple(float(v) for v in xyxy[i][:4])
                        seg_dets.append(
                            Det2D(
                                cls_type=det_cls,
                                box2d=(b[0], b[1], b[2], b[3]),
                                confidence=float(confs[i]),
                                mask_poly=poly,
                                keypoints=None,
                                branch="seg",
                            )
                        )
        else:
            seg_res = self._seg_model.predict(
                image_bgr,
                conf=self.seg_conf,
                iou=0.55,
                imgsz=self.imgsz,
                device=self._resolved_device,
                verbose=False,
            )
            if seg_res:
                r0 = seg_res[0]
                boxes = getattr(r0, "boxes", None)
                masks = getattr(r0, "masks", None)
                masks_xy = getattr(masks, "xy", None) if masks is not None else None
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for i in range(len(xyxy)):
                        det_cls = SEG_CLASS_MAP.get(int(clss[i]))
                        if det_cls is None:
                            continue
                        poly = None
                        if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 3:
                            poly = np.asarray(masks_xy[i], dtype=np.float32)
                        b = tuple(float(v) for v in xyxy[i][:4])
                        seg_dets.append(
                            Det2D(
                                cls_type=det_cls,
                                box2d=(b[0], b[1], b[2], b[3]),
                                confidence=float(confs[i]),
                                mask_poly=poly,
                                keypoints=None,
                                branch="seg",
                            )
                        )

        # Pose detection & attachment to pedestrian seg boxes + pose-only recovery
        if self._pose_model is not None:
            pose_res = self._pose_model.predict(
                image_bgr,
                conf=self.pose_conf,
                iou=0.55,
                imgsz=self.imgsz,
                device=self._resolved_device,
                verbose=False,
            )
            pose_boxes: List[Tuple[float, float, float, float]] = []
            pose_confs: List[float] = []
            pose_kpts: List[np.ndarray] = []
            if pose_res:
                pr0 = pose_res[0]
                pboxes = getattr(pr0, "boxes", None)
                pkpts = getattr(pr0, "keypoints", None)
                if (
                    pboxes is not None
                    and pkpts is not None
                    and len(pboxes) > 0
                    and pkpts.data is not None
                ):
                    p_xyxy = pboxes.xyxy.cpu().numpy()
                    p_conf = pboxes.conf.cpu().numpy()
                    p_kd = pkpts.data.cpu().numpy()
                    for i in range(len(p_xyxy)):
                        b = (
                            float(p_xyxy[i][0]),
                            float(p_xyxy[i][1]),
                            float(p_xyxy[i][2]),
                            float(p_xyxy[i][3]),
                        )
                        pose_boxes.append(b)
                        pose_confs.append(float(p_conf[i]))
                        pose_kpts.append(np.asarray(p_kd[i], dtype=np.float32))

            used_pose = set()
            for det in seg_dets:
                if det.cls_type != "pedestrian":
                    continue
                best_i = -1
                best_iou = 0.25
                for pi, pb in enumerate(pose_boxes):
                    iou = _bbox_iou_xyxy(det.box2d, pb)
                    if iou >= best_iou:
                        best_iou = iou
                        best_i = pi
                if best_i >= 0:
                    det.keypoints = pose_kpts[best_i]
                    used_pose.add(best_i)

            # ROI crop pose for unmatched seg pedestrians (3x ROI boost)
            for det in seg_dets:
                if det.cls_type != "pedestrian" or det.keypoints is not None:
                    continue
                x1, y1, x2, y2 = det.box2d
                bw = x2 - x1
                bh = y2 - y1
                if bw < 14.0 or bh < 26.0:
                    continue
                pad_x = 0.22 * bw
                pad_y = 0.15 * bh
                cx1 = max(0, int(math.floor(x1 - pad_x)))
                cy1 = max(0, int(math.floor(y1 - pad_y)))
                cx2 = min(w_img, int(math.ceil(x2 + pad_x)))
                cy2 = min(h_img, int(math.ceil(y2 + pad_y)))
                if cx2 - cx1 < 16 or cy2 - cy1 < 24:
                    continue
                crop = image_bgr[cy1:cy2, cx1:cx2]
                crop_res = self._pose_model.predict(
                    crop,
                    conf=self.pose_conf,
                    imgsz=320,
                    device=self._resolved_device,
                    verbose=False,
                )
                if not crop_res:
                    continue
                cr0 = crop_res[0]
                ckpts = getattr(cr0, "keypoints", None)
                cboxes = getattr(cr0, "boxes", None)
                if ckpts is not None and cboxes is not None and len(cboxes) > 0 and ckpts.data is not None:
                    kdata = ckpts.data.cpu().numpy()
                    # Choose person whose center is closest to the center of the crop
                    ccx = 0.5 * (cx2 - cx1)
                    ccy = 0.5 * (cy2 - cy1)
                    cxyxy = cboxes.xyxy.cpu().numpy()
                    best_ci = 0
                    best_d = float("inf")
                    for ci in range(len(cxyxy)):
                        mx = 0.5 * (float(cxyxy[ci][0]) + float(cxyxy[ci][2]))
                        my = 0.5 * (float(cxyxy[ci][1]) + float(cxyxy[ci][3]))
                        d = (mx - ccx) ** 2 + (my - ccy) ** 2
                        if d < best_d:
                            best_d = d
                            best_ci = ci
                    chosen = np.asarray(kdata[best_ci], dtype=np.float32).copy()
                    chosen[:, 0] += float(cx1)
                    chosen[:, 1] += float(cy1)
                    det.keypoints = chosen

            # High-confidence pose-only pedestrians missed by YOLO-seg
            ped_seg_boxes = [d.box2d for d in seg_dets if d.cls_type == "pedestrian"]
            for pi, pb in enumerate(pose_boxes):
                if pi in used_pose or pose_confs[pi] < self.pose_only_conf:
                    continue
                if any(_bbox_iou_xyxy(pb, sb) >= 0.25 for sb in ped_seg_boxes):
                    continue
                seg_dets.append(
                    Det2D(
                        cls_type="pedestrian",
                        box2d=pb,
                        confidence=pose_confs[pi],
                        mask_poly=None,
                        keypoints=pose_kpts[pi],
                        branch="pose",
                    )
                )

        # Open-vocabulary branch (traffic_cone, barrier, construction_vehicle, trailer)
        world_dets: List[Det2D] = []
        if self._world_model is not None:
            w_res = self._world_model.predict(
                image_bgr,
                conf=self.world_conf,
                iou=0.55,
                imgsz=self.imgsz,
                device=self._resolved_device,
                verbose=False,
            )
            if w_res:
                wr0 = w_res[0]
                wboxes = getattr(wr0, "boxes", None)
                if wboxes is not None and len(wboxes) > 0:
                    xyxy = wboxes.xyxy.cpu().numpy()
                    confs = wboxes.conf.cpu().numpy()
                    clss = wboxes.cls.cpu().numpy().astype(int)
                    for i in range(len(xyxy)):
                        c_idx = int(clss[i])
                        if c_idx < 0 or c_idx >= len(WORLD_PROMPTS):
                            continue
                        det_cls = WORLD_PROMPT_TO_CLS.get(WORLD_PROMPTS[c_idx])
                        if det_cls is None:
                            continue
                        b = tuple(float(v) for v in xyxy[i][:4])
                        world_dets.append(
                            Det2D(
                                cls_type=det_cls,
                                box2d=(b[0], b[1], b[2], b[3]),
                                confidence=float(confs[i]),
                                mask_poly=None,
                                keypoints=None,
                                branch="open_vocab",
                            )
                        )
            world_dets = _nms_same_class(world_dets, iou_thresh=0.55)

        if self._nuimages_model is not None:
            world_dets = [d for d in world_dets if d.cls_type not in self.nuimages_classes]
            world_dets.extend(self._detect_nuimages(image_bgr))

        return seg_dets + world_dets

    def _detect_nuimages(self, image_bgr: np.ndarray) -> List[Det2D]:
        res = self._nuimages_model.predict(
            image_bgr,
            conf=self.nuimages_conf,
            iou=0.55,
            imgsz=self.imgsz,
            device=self._resolved_device,
            verbose=False,
        )
        dets: List[Det2D] = []
        boxes = getattr(res[0], "boxes", None) if res else None
        if boxes is None or len(boxes) == 0:
            return dets
        names = getattr(res[0], "names", None) or {}
        for b, c, k in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.cls.cpu().numpy().astype(int)):
            cls_type = names.get(int(k)) if isinstance(names, dict) else None
            if cls_type not in NUIMAGES_CLASSES:
                cls_type = NUIMAGES_CLASSES[int(k)] if 0 <= int(k) < len(NUIMAGES_CLASSES) else None
            if cls_type not in self.nuimages_classes:
                continue
            dets.append(
                Det2D(
                    cls_type=cls_type,
                    box2d=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    confidence=float(c),
                    mask_poly=None,
                    keypoints=None,
                    branch="nuimages",
                )
            )
        return dets

    def detect_sequence_paths(
        self,
        frames_by_idx: Mapping[int, Mapping[str, Path]],
    ) -> Dict[int, Dict[str, List[Det2D]]]:
        """Run 2D perception over a full task sequence from image file paths (low RAM).

        In ``remote_http`` mode, packs JPGs into one uncompressed ``.tar`` and performs a single
        HTTP call to the GPU bridge / microservice. Automatically falls back to local streaming
        inference if ``fallback_to_local=True`` and the remote call fails.
        """
        if not frames_by_idx:
            return {}
        if self.backend == "remote_http":
            if not self.remote_url:
                msg = "det2d backend='remote_http' selected but remote_url is not configured (set AUTOLABEL_DET2D_REMOTE_URL)."
                if not self.fallback_to_local:
                    raise RuntimeError(msg)
                logger.warning("%s Falling back to local 2D detector.", msg)
            else:
                from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DClient, RemoteDet2DError

                client = RemoteDet2DClient(
                    self.remote_url,
                    token=self.remote_token,
                    timeout_s=self.remote_timeout_s,
                    imgsz=self.imgsz,
                    conf=self.seg_conf,
                    max_det=self.unified_max_det,
                    enable_pose=self.enable_pose,
                    target=self.remote_target,
                )
                try:
                    _ver, nested, _meta = client.infer_sequence_paths(frames_by_idx)
                    return nested
                except RemoteDet2DError as exc:
                    if not self.fallback_to_local:
                        raise
                    logger.warning("Remote GPU det2d failed (%s); falling back to local 2D detector.", exc)

        out: Dict[int, Dict[str, List[Det2D]]] = {}
        for fidx in sorted(frames_by_idx.keys()):
            per_cam: Dict[str, List[Det2D]] = {}
            for cam_name, path in frames_by_idx[fidx].items():
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None or img.size == 0:
                    continue
                per_cam[cam_name] = self.detect_image(img)
            out[int(fidx)] = per_cam
        return out

    def has_cache(self, cache_file: Path) -> bool:
        """True when ``cache_file`` holds detections of this detector's cache version."""
        try:
            payload = pickle.loads(Path(cache_file).read_bytes())
        except Exception:
            return False
        return isinstance(payload, dict) and payload.get("version") == self.cache_version

    def detect_sample(
        self,
        sample_token: str,
        images_by_cam: Dict[str, np.ndarray],
        *,
        cache_dir: Optional[Path | str] = None,
        cameras: Optional[Sequence[str]] = None,
    ) -> Dict[str, List[Det2D]]:
        """Run or load cached 2D detections for all 6 surround cameras of a sample."""
        cache_root = Path(cache_dir) if cache_dir is not None else None
        if cache_root is not None:
            cache_root.mkdir(parents=True, exist_ok=True)

        cam_list = list(cameras) if cameras is not None else list(images_by_cam.keys())
        out: Dict[str, List[Det2D]] = {}
        for cam_name in cam_list:
            img = images_by_cam.get(cam_name)
            cache_file = (
                cache_root / f"{sample_token}_{cam_name}.pkl" if cache_root is not None else None
            )
            if cache_file is not None and cache_file.is_file():
                try:
                    payload = pickle.loads(cache_file.read_bytes())
                    if isinstance(payload, dict) and payload.get("version") == self.cache_version:
                        out[cam_name] = list(payload.get("dets", []))
                        continue
                except Exception as exc:
                    logger.warning("Corrupt det2d cache %s (%s); recomputing.", cache_file, exc)

            if img is None:
                continue
            dets = self.detect_image(img)
            out[cam_name] = dets
            if cache_file is not None:
                try:
                    cache_file.write_bytes(
                        pickle.dumps(
                            {"version": self.cache_version, "dets": dets},
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                    )
                except Exception as exc:
                    logger.warning("Failed writing det2d cache %s: %s", cache_file, exc)
        return out


# Make math available for ROI crop clamping above without delaying module import.
import math  # noqa: E402
