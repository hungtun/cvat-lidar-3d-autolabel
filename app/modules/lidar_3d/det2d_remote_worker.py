#!/usr/bin/env python3
"""Standalone GPU 2D perception worker (runs on Colab VM OR an enterprise GPU server).

Intentionally has **zero** ``app.*`` imports so a single file can be uploaded to a fresh Colab VM
or served behind FastAPI on an on-prem GPU node.

Supports:
- Unified 10-class (or 9-class) Ultralytics segmentation/detection models (``yolo26x-seg``,
  ``yolo26m-seg``, ``yolo11x-seg``, ``yolo11l-seg``, etc.)
- Transformer detectors (``rtdetr-x``, ``rtdetr-l``) with optional ``SAM 2.1`` instance mask
  refinement (``sam2.1_b.pt`` / ``sam2.1_l.pt``) prompted by detected bounding boxes
- Optional VRU 17-keypoint pose model (``yolo26x-pose``, ``yolo26l-pose``, ``yolo11m-pose``)
  including 3x ROI crop recovery for unmatched pedestrians (matching ``NuScenesDetector2D``)

Always emits ``branch="seg"`` for unified detector outputs so downstream weights/rules in
``nuscenes_pipeline.py`` remain active, and writes gzip-compressed JSON (schema ``vf_det2d_v1``)
— **never** ``pickle`` — for cross-version Python/NumPy safety.

CLI usage::

    python det2d_remote_worker.py \\
        --input-tar /content/task_imgs.tar \\
        --output /content/det2d_result.json.gz \\
        --model /content/weights/nuimages_10cls_yolo26x_seg.pt \\
        --pose-model yolo26x-pose.pt \\
        --imgsz 1280 --conf 0.05 --max-det 300
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

WIRE_SCHEMA = "vf_det2d_v1"

NUSC_CLASSES: Tuple[str, ...] = (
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

# COCO class mapping fallback if a pretrained COCO checkpoint is passed for smoke testing.
COCO_TO_NUSC: Dict[str, str] = {
    "person": "pedestrian",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
}

DEFAULT_SAM_CLASSES: Tuple[str, ...] = (
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
)

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _bbox_iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(0.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return float(inter / max(1e-9, area_a + area_b - inter))


def _norm_cls_name(raw_name: Optional[str], cls_idx: int) -> Optional[str]:
    if raw_name is not None:
        key = str(raw_name).strip().lower().replace("-", "_").replace(" ", "_")
        if key in NUSC_CLASSES:
            return key
        if key in COCO_TO_NUSC:
            return COCO_TO_NUSC[key]
        return None
    if 0 <= cls_idx < len(NUSC_CLASSES):
        return NUSC_CLASSES[cls_idx]
    return None


def _simplify_poly(poly_xy: np.ndarray, eps_px: float = 1.2, max_points: int = 96) -> Optional[List[float]]:
    if poly_xy is None or len(poly_xy) < 3:
        return None
    pts = np.asarray(poly_xy, dtype=np.float32).reshape(-1, 2)
    if eps_px > 0.0 and len(pts) > 12:
        c = pts.reshape(-1, 1, 2)
        eps = float(eps_px)
        simp = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        while len(simp) > max_points and eps < 12.0:
            eps *= 1.5
            simp = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(simp) >= 3:
            pts = simp
    return [round(float(v), 1) for v in pts.ravel().tolist()]


def _encode_kpts(kp: np.ndarray) -> List[float]:
    arr = np.asarray(kp, dtype=np.float32).reshape(17, 3)
    out: List[float] = []
    for x, y, sc in arr.tolist():
        out.append(round(float(x), 1))
        out.append(round(float(y), 1))
        out.append(round(float(sc), 4))
    return out


def lift_nms_time_limit(seconds_per_image: float = 60.0) -> None:
    """Stop Ultralytics from dropping detections when NMS is slow.

    ``ultralytics.utils.nms.non_max_suppression`` gives a batch ``2 + 0.05 * batch`` seconds and, once past it,
    breaks out of its loop: every later image of the batch comes back with no boxes, with only a log warning. On a
    slow or memory-starved host (Apple MPS under swap, a busy CPU) that silently cut a run's boxes by more than
    half. Callers here would rather wait, so the limit is raised to ``seconds_per_image`` per image.
    """
    try:
        from ultralytics.utils import nms as _nms
    except Exception:
        return
    fn = _nms.non_max_suppression
    if getattr(fn, "_vf_no_time_limit", False):
        return

    def non_max_suppression(*args: Any, **kwargs: Any) -> Any:
        kwargs["max_time_img"] = max(float(kwargs.get("max_time_img", 0.0) or 0.0), seconds_per_image)
        return fn(*args, **kwargs)

    non_max_suppression._vf_no_time_limit = True  # type: ignore[attr-defined]
    _nms.non_max_suppression = non_max_suppression


class LoadedWorkerModels:
    """Reusable in-memory model bundle for warm Colab sessions or FastAPI GPU servers."""

    def __init__(
        self,
        model_path: str,
        *,
        model_type: str = "auto",
        pose_model_path: Optional[str] = None,
        sam_model_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        import torch
        from ultralytics import RTDETR, SAM, YOLO

        lift_nms_time_limit()
        self.device = device or (
            "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        )
        self.model_path = str(model_path)
        self.pose_model_path = str(pose_model_path) if pose_model_path else None
        self.sam_model_path = str(sam_model_path) if sam_model_path else None

        mt = model_type.lower().strip()
        if mt == "auto":
            mt = "rtdetr" if "rtdetr" in Path(self.model_path).name.lower() else "yolo"
        self.model_type = mt

        self.det_model = RTDETR(self.model_path) if mt == "rtdetr" else YOLO(self.model_path)
        self.pose_model = YOLO(self.pose_model_path) if self.pose_model_path else None
        self.sam_model = SAM(self.sam_model_path) if self.sam_model_path else None

    def infer_image_paths(
        self,
        entries: Sequence[Tuple[str, Path]],
        *,
        imgsz: int = 1280,
        conf: float = 0.05,
        iou: float = 0.55,
        max_det: int = 300,
        batch: int = 8,
        pose_imgsz: int = 1280,
        pose_conf: float = 0.10,
        pose_only_conf: float = 0.55,
        pose_roi_crop: bool = True,
        sam_classes: Sequence[str] = DEFAULT_SAM_CLASSES,
        sam_min_conf: float = 0.10,
        sam_override_masks: bool = True,
        half: Optional[bool] = None,
        version: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run detection (+ optional SAM 2.1 + optional pose) over ``[(key, path), ...]``."""
        t0 = time.perf_counter()
        use_half = self.device.startswith("cuda") if half is None else bool(half)
        sam_cls_set = set(sam_classes)
        items: Dict[str, List[Dict[str, Any]]] = {}

        # Process in micro-batches so VRAM stays predictable even at imgsz=1600 on 24 GB GPUs.
        bs = max(1, int(batch))
        for start in range(0, len(entries), bs):
            chunk = entries[start : start + bs]
            paths = [str(p) for _k, p in chunk]
            det_kwargs: Dict[str, Any] = {
                "conf": float(conf),
                "imgsz": int(imgsz),
                "max_det": int(max_det),
                "device": self.device,
                "half": use_half,
                "verbose": False,
            }
            if self.model_type != "rtdetr":
                det_kwargs["iou"] = float(iou)
            det_results = self.det_model.predict(paths, **det_kwargs)

            pose_results: Optional[List[Any]] = None
            if self.pose_model is not None:
                pose_results = self.pose_model.predict(
                    paths,
                    conf=float(pose_conf),
                    iou=0.55,
                    imgsz=int(pose_imgsz),
                    device=self.device,
                    half=use_half,
                    verbose=False,
                )

            for idx, (key, img_path) in enumerate(chunk):
                r0 = det_results[idx] if idx < len(det_results) else None
                rows: List[Dict[str, Any]] = []
                if r0 is not None:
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
                            det_cls = _norm_cls_name(raw_name, ci)
                            if det_cls is None:
                                continue
                            b = xyxy[i][:4]
                            row: Dict[str, Any] = {
                                "c": det_cls,
                                "b": [round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1)],
                                "s": round(float(confs[i]), 4),
                                "br": "seg",
                            }
                            if masks_xy is not None and i < len(masks_xy) and len(masks_xy[i]) >= 3:
                                mp = _simplify_poly(masks_xy[i])
                                if mp is not None:
                                    row["m"] = mp
                            rows.append(row)

                # Optional SAM 2.1 mask prompting (for bbox-only detectors OR overriding seg masks when testing SAM 2.1).
                if self.sam_model is not None and rows:
                    prompt_idxs = [
                        i
                        for i, r in enumerate(rows)
                        if (sam_override_masks or "m" not in r)
                        and r["c"] in sam_cls_set
                        and r["s"] >= float(sam_min_conf)
                    ]
                    if prompt_idxs:
                        prompt_bboxes = [rows[i]["b"] for i in prompt_idxs]
                        sam_res = self.sam_model.predict(
                            str(img_path),
                            bboxes=prompt_bboxes,
                            device=self.device,
                            verbose=False,
                        )
                        if sam_res:
                            s_masks = getattr(sam_res[0], "masks", None)
                            s_xy = getattr(s_masks, "xy", None) if s_masks is not None else None
                            if s_xy is not None:
                                for pi, row_i in enumerate(prompt_idxs):
                                    if pi < len(s_xy) and len(s_xy[pi]) >= 3:
                                        mp = _simplify_poly(s_xy[pi])
                                        if mp is not None:
                                            rows[row_i]["m"] = mp

                # Optional VRU 17-keypoint pose attachment + batched ROI crop recovery + pose-only fallback.
                if self.pose_model is not None and pose_results is not None and idx < len(pose_results):
                    pr0 = pose_results[idx]
                    pboxes = getattr(pr0, "boxes", None)
                    pkpts = getattr(pr0, "keypoints", None)
                    pose_boxes: List[List[float]] = []
                    pose_confs: List[float] = []
                    pose_kpts: List[np.ndarray] = []
                    if pboxes is not None and pkpts is not None and len(pboxes) > 0 and pkpts.data is not None:
                        pxy = pboxes.xyxy.cpu().numpy()
                        pc = pboxes.conf.cpu().numpy()
                        pk = pkpts.data.cpu().numpy()
                        for i in range(len(pxy)):
                            pose_boxes.append([float(v) for v in pxy[i][:4]])
                            pose_confs.append(float(pc[i]))
                            pose_kpts.append(np.asarray(pk[i], dtype=np.float32))

                    used_pose = set()
                    for r in rows:
                        if r["c"] != "pedestrian":
                            continue
                        best_i, best_iou = -1, 0.25
                        for pi, pb in enumerate(pose_boxes):
                            ov = _bbox_iou_xyxy(r["b"], pb)
                            if ov >= best_iou:
                                best_iou, best_i = ov, pi
                        if best_i >= 0:
                            r["k"] = _encode_kpts(pose_kpts[best_i])
                            used_pose.add(best_i)

                    if pose_roi_crop:
                        unmatched = [r for r in rows if r["c"] == "pedestrian" and "k" not in r]
                        if unmatched:
                            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                            if img_bgr is not None and img_bgr.size > 0:
                                h_img, w_img = img_bgr.shape[:2]
                                crops: List[np.ndarray] = []
                                crop_meta: List[Tuple[Dict[str, Any], int, int, int, int]] = []
                                for r in unmatched:
                                    x1, y1, x2, y2 = r["b"]
                                    bw, bh = x2 - x1, y2 - y1
                                    if bw < 14.0 or bh < 26.0:
                                        continue
                                    cx1 = max(0, int(math.floor(x1 - 0.22 * bw)))
                                    cy1 = max(0, int(math.floor(y1 - 0.15 * bh)))
                                    cx2 = min(w_img, int(math.ceil(x2 + 0.22 * bw)))
                                    cy2 = min(h_img, int(math.ceil(y2 + 0.15 * bh)))
                                    if cx2 - cx1 < 16 or cy2 - cy1 < 24:
                                        continue
                                    crops.append(img_bgr[cy1:cy2, cx1:cx2])
                                    crop_meta.append((r, cx1, cy1, cx2, cy2))
                                if crops:
                                    c_res_list = self.pose_model.predict(
                                        crops,
                                        conf=float(pose_conf),
                                        imgsz=320,
                                        device=self.device,
                                        half=use_half,
                                        verbose=False,
                                    )
                                    for cr0, (r, cx1, cy1, cx2, cy2) in zip(c_res_list, crop_meta):
                                        ckpts = getattr(cr0, "keypoints", None)
                                        cboxes = getattr(cr0, "boxes", None)
                                        if ckpts is None or cboxes is None or len(cboxes) == 0 or ckpts.data is None:
                                            continue
                                        kdata = ckpts.data.cpu().numpy()
                                        cxy = cboxes.xyxy.cpu().numpy()
                                        ccx, ccy = 0.5 * (cx2 - cx1), 0.5 * (cy2 - cy1)
                                        best_ci = int(
                                            np.argmin(
                                                (0.5 * (cxy[:, 0] + cxy[:, 2]) - ccx) ** 2
                                                + (0.5 * (cxy[:, 1] + cxy[:, 3]) - ccy) ** 2
                                            )
                                        )
                                        chosen = np.asarray(kdata[best_ci], dtype=np.float32).copy()
                                        chosen[:, 0] += float(cx1)
                                        chosen[:, 1] += float(cy1)
                                        r["k"] = _encode_kpts(chosen)

                    ped_boxes = [r["b"] for r in rows if r["c"] == "pedestrian"]
                    for pi, pb in enumerate(pose_boxes):
                        if pi in used_pose or pose_confs[pi] < float(pose_only_conf):
                            continue
                        if any(_bbox_iou_xyxy(pb, sb) >= 0.25 for sb in ped_boxes):
                            continue
                        rows.append(
                            {
                                "c": "pedestrian",
                                "b": [round(v, 1) for v in pb],
                                "s": round(float(pose_confs[pi]), 4),
                                "br": "pose",
                                "k": _encode_kpts(pose_kpts[pi]),
                            }
                        )

                items[key] = rows

        elapsed = time.perf_counter() - t0
        ver = version or self.default_version(imgsz=imgsz)
        return {
            "schema": WIRE_SCHEMA,
            "version": ver,
            "meta": {
                "model": Path(self.model_path).name,
                "model_type": self.model_type,
                "pose_model": Path(self.pose_model_path).name if self.pose_model_path else None,
                "sam_model": Path(self.sam_model_path).name if self.sam_model_path else None,
                "imgsz": int(imgsz),
                "conf": float(conf),
                "max_det": int(max_det),
                "device": self.device,
                "num_images": len(entries),
                "elapsed_s": round(elapsed, 3),
            },
            "items": items,
        }

    def default_version(self, *, imgsz: int) -> str:
        stem = Path(self.model_path).stem
        parts = [f"remote_{stem}_imgsz{int(imgsz)}"]
        if self.sam_model_path:
            parts.append(Path(self.sam_model_path).stem)
        if self.pose_model_path:
            parts.append(Path(self.pose_model_path).stem)
        return "_".join(parts)


def collect_tar_images(tar_path: Path, extract_dir: Path) -> List[Tuple[str, Path]]:
    """Safely extract image files from a ``.tar`` archive and return sorted ``(member_key, path)``."""
    entries: List[Tuple[str, Path]] = []
    root = extract_dir.resolve()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            raw_name = member.name
            if raw_name.startswith("/"):
                raise ValueError(f"Unsafe absolute tar member path: {member.name!r}")
            name = raw_name
            while name.startswith("./"):
                name = name[2:]
            if ".." in Path(name).parts:
                raise ValueError(f"Unsafe tar member path traversal: {member.name!r}")
            if not name or not name.lower().endswith(_IMAGE_EXTS):
                continue
            dst = (root / name).resolve()
            if root not in dst.parents:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            dst.write_bytes(src_fh.read())
            # Strip extension to get canonical key (or keep POSIX relative key without leading ./).
            key = Path(name).with_suffix("").as_posix()
            entries.append((key, dst))
    entries.sort(key=lambda t: t[0])
    return entries


def save_payload_gz(payload: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=5))
    tmp.replace(out_path)


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone GPU 2D detector worker (Colab / enterprise GPU).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-tar", type=Path, help="uncompressed .tar of camera images")
    src.add_argument("--input-dir", type=Path, help="directory of camera images")
    ap.add_argument("--output", required=True, type=Path, help="output .json.gz path")
    ap.add_argument("--model", required=True, help="path or Ultralytics name of primary detector (.pt)")
    ap.add_argument("--model-type", choices=["auto", "yolo", "rtdetr"], default="auto")
    ap.add_argument("--pose-model", default=None, help="optional VRU pose model (e.g. yolo26x-pose.pt)")
    ap.add_argument("--sam-model", default=None, help="optional SAM 2.1 model (e.g. sam2.1_b.pt / sam2.1_l.pt)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.55)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pose-imgsz", type=int, default=1280)
    ap.add_argument("--pose-conf", type=float, default=0.10)
    ap.add_argument("--pose-only-conf", type=float, default=0.55)
    ap.add_argument("--no-pose-roi-crop", action="store_true")
    ap.add_argument("--sam-min-conf", type=float, default=0.10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-half", action="store_true")
    ap.add_argument("--version", default=None, help="explicit cache version tag written into payload")
    args = ap.parse_args(argv)

    bundle = LoadedWorkerModels(
        args.model,
        model_type=args.model_type,
        pose_model_path=args.pose_model,
        sam_model_path=args.sam_model,
        device=args.device,
    )

    with tempfile.TemporaryDirectory(prefix="vf_det2d_") as tmp:
        if args.input_tar is not None:
            entries = collect_tar_images(args.input_tar, Path(tmp))
        else:
            root = args.input_dir.resolve()
            entries = sorted(
                (p.relative_to(root).with_suffix("").as_posix(), p)
                for p in root.rglob("*")
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
            )
        payload = bundle.infer_image_paths(
            entries,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            max_det=args.max_det,
            batch=args.batch,
            pose_imgsz=args.pose_imgsz,
            pose_conf=args.pose_conf,
            pose_only_conf=args.pose_only_conf,
            pose_roi_crop=not args.no_pose_roi_crop,
            sam_min_conf=args.sam_min_conf,
            half=False if args.no_half else None,
            version=args.version,
        )
        save_payload_gz(payload, args.output)
        meta = payload["meta"]
        total_dets = sum(len(v) for v in payload["items"].values())
        print(
            f"[det2d_worker] {meta['num_images']} imgs -> {total_dets} dets in {meta['elapsed_s']:.2f}s "
            f"({meta['device']}, imgsz={meta['imgsz']}, version={payload['version']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
