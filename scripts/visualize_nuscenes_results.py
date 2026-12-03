#!/usr/bin/env python3
"""Render BEV + 6-camera projection visualizations and compute nuScenes 3D metrics (OpenCV only)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from app.config.settings import load_settings
from app.core.enums import ShapeType
from app.core.ir import CanonicalShape, CanonicalTrack
from app.cvat.track_interpolation import frames_between_keyframes
from app.modules.lidar_3d.nuscenes_eval import (
    evaluate_nuscenes,
    evaluate_temporal_and_overlap,
    format_eval_table,
)
from app.modules.lidar_3d.nuscenes_profile import NUSC_CAMERAS, NUSC_DET_CLASSES, NuScenesFrameCalib
from app.modules.lidar_3d.pose_frustum_runner import _parse_pcd_bytes
from app.pipeline.run_store import RunStore

_CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "car": (255, 200, 0),
    "truck": (0, 165, 255),
    "bus": (0, 255, 255),
    "trailer": (255, 140, 120),
    "construction_vehicle": (0, 100, 200),
    "pedestrian": (255, 0, 255),
    "motorcycle": (0, 120, 255),
    "bicycle": (60, 110, 255),
    "traffic_cone": (50, 220, 255),
    "barrier": (220, 220, 80),
}

_UNSUPPORTED_GT_CLASSES: set[str] = set()

_CAM_MOSAIC_ORDER = [
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT",
    "CAM_BACK",
    "CAM_BACK_RIGHT",
]

_CUBOID_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def _normalize_pred_cls(label: str) -> str:
    low = label.strip().lower()
    if "." in low:
        low = low.split(".")[-1]
    if low in ("van", "automobile"):
        return "car"
    if low == "cyclist":
        return "bicycle"
    if low == "person":
        return "pedestrian"
    return low


def _box_corners_3d(box: List[float]) -> np.ndarray:
    cx, cy, cz, l, w, h, yaw = [float(v) for v in box[:7]]
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    xs = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2], dtype=np.float64)
    ys = np.array([-w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2], dtype=np.float64)
    zs = np.array([-h / 2, -h / 2, -h / 2, -h / 2, h / 2, h / 2, h / 2, h / 2], dtype=np.float64)
    local = np.vstack((xs, ys, zs))
    return (Rz @ local).T + np.array([cx, cy, cz], dtype=np.float64)


def _draw_bev(
    points: np.ndarray,
    gt_objs: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    frame_idx: int,
    stem: str,
) -> np.ndarray:
    size = 1000
    half = size // 2
    scale = 10.0  # 10 px/m -> +-50 m
    canvas = np.full((size, size, 3), 22, dtype=np.uint8)

    def to_px(x: float, y: float) -> Tuple[int, int]:
        return int(round(half + x * scale)), int(round(half - y * scale))

    # Range rings & grid
    for r_m in (15, 30, 45):
        cv2.circle(canvas, (half, half), int(r_m * scale), (50, 55, 65), 1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, f"{r_m}m", (half + 4, half - int(r_m * scale) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (110, 120, 135), 1)
    cv2.line(canvas, (0, half), (size, half), (45, 50, 58), 1)
    cv2.line(canvas, (half, 0), (half, size), (45, 50, 58), 1)

    # LiDAR points
    if len(points) > 0:
        in_rng = (np.abs(points[:, 0]) <= 50.0) & (np.abs(points[:, 1]) <= 50.0)
        sub = points[in_rng]
        pxs = np.clip(np.round(half + sub[:, 0] * scale).astype(np.int32), 0, size - 1)
        pys = np.clip(np.round(half - sub[:, 1] * scale).astype(np.int32), 0, size - 1)
        canvas[pys, pxs] = (120, 125, 130)

    # Ego marker (nuScenes front is +Y)
    ego_pts = np.array([to_px(-0.9, -2.0), to_px(0.9, -2.0), to_px(0.9, 2.0), to_px(0.0, 2.8), to_px(-0.9, 2.0)], dtype=np.int32)
    cv2.polylines(canvas, [ego_pts], True, (255, 255, 255), 2, lineType=cv2.LINE_AA)

    def draw_box(box: List[float], color: Tuple[int, int, int], thickness: int) -> None:
        corners = _box_corners_3d(box)
        base_uv = np.array([to_px(float(corners[k, 0]), float(corners[k, 1])) for k in range(4)], dtype=np.int32)
        cv2.polylines(canvas, [base_uv], True, color, thickness, lineType=cv2.LINE_AA)
        cx, cy, _, l, _, _, yaw = [float(v) for v in box[:7]]
        p0 = to_px(cx, cy)
        p1 = to_px(cx + max(0.8, 0.65 * l) * math.cos(yaw), cy + max(0.8, 0.65 * l) * math.sin(yaw))
        cv2.line(canvas, p0, p1, color, thickness, lineType=cv2.LINE_AA)

    for g in gt_objs:
        if math.hypot(g["box"][0], g["box"][1]) <= 50.0 and g.get("num_lidar_pts", 0) >= 1:
            draw_box(g["box"], (0, 210, 0), 1)

    for p in preds:
        col = _CLASS_COLORS_BGR.get(p["cls"], (255, 220, 80))
        draw_box(p["box"], col, 2)
        tid = int(p.get("track_id", -1))
        if tid > 0:
            tx, ty = to_px(float(p["box"][0]), float(p["box"][1]))
            cv2.putText(canvas, f"#{tid}", (tx + 3, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, lineType=cv2.LINE_AA)

    # Legend
    cv2.rectangle(canvas, (10, 10), (430, 180), (15, 18, 25), -1)
    cv2.rectangle(canvas, (10, 10), (430, 180), (80, 90, 110), 1)
    cv2.putText(canvas, f"Frame #{frame_idx} ({stem}) | +-50m BEV", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1)
    cv2.putText(canvas, f"GT (green, thin): {len(gt_objs)} | Pred (thick): {len(preds)}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 230, 180), 1)
    lx, ly = 20, 78
    for cname, col in _CLASS_COLORS_BGR.items():
        short_name = "const_veh" if cname == "construction_vehicle" else cname
        cv2.rectangle(canvas, (lx, ly - 10), (lx + 12, ly + 2), col, -1)
        cv2.putText(canvas, short_name, (lx + 16, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (220, 225, 230), 1)
        lx += 135
        if lx > 340:
            lx = 20
            ly += 21
    return canvas


def _draw_cam_mosaic(
    cam_images: Dict[str, np.ndarray],
    calib: NuScenesFrameCalib,
    preds: List[Dict[str, Any]],
    frame_idx: int,
) -> np.ndarray:
    tile_w, tile_h = 533, 300
    tiles: List[np.ndarray] = []
    for cam_name in _CAM_MOSAIC_ORDER:
        img = cam_images.get(cam_name)
        cam_cal = calib.cameras.get(cam_name)
        if img is None:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
            cv2.putText(tile, f"{cam_name} (missing)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            tiles.append(tile)
            continue

        vis = img.copy()
        ih, iw = vis.shape[:2]
        if cam_cal is not None:
            K = cam_cal.K
            T = cam_cal.T_lidar_to_cam
            for p in preds:
                corners_l = _box_corners_3d(p["box"])
                hom = np.hstack([corners_l, np.ones((8, 1), dtype=np.float64)])
                corners_c = (hom @ T.T)[:, :3]
                if np.sum(corners_c[:, 2] > 0.3) < 6 or np.min(corners_c[:, 2]) <= 0.1:
                    continue
                proj = (corners_c @ K.T)
                uv = proj[:, :2] / proj[:, 2:3]
                if np.all((uv[:, 0] < 0) | (uv[:, 0] >= iw) | (uv[:, 1] < 0) | (uv[:, 1] >= ih)):
                    continue
                col = _CLASS_COLORS_BGR.get(p["cls"], (255, 220, 80))
                pts_i = uv.astype(np.int32)
                for a, b in _CUBOID_EDGES:
                    cv2.line(vis, tuple(pts_i[a]), tuple(pts_i[b]), col, 2, lineType=cv2.LINE_AA)
                tx = int(np.clip(np.min(uv[:, 0]), 4, iw - 120))
                ty = int(np.clip(np.min(uv[:, 1]) - 6, 20, ih - 8))
                cv2.putText(vis, f"{p['cls']} {p['conf']:.2f}", (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, lineType=cv2.LINE_AA)

        tile = cv2.resize(vis, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (220, 24), (15, 18, 24), -1)
        cv2.putText(tile, f"#{frame_idx} {cam_name}", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        tiles.append(tile)

    top = np.hstack(tiles[:3])
    bot = np.hstack(tiles[3:6])
    return np.vstack([top, bot])


def _greedy_match(
    preds: List[Dict[str, Any]],
    gts: List[Dict[str, Any]],
    *,
    class_aware: bool,
    dist_thresh: float = 2.0,
) -> Tuple[int, int, int, List[float]]:
    used_gt: set[int] = set()
    tp = 0
    errors: List[float] = []
    ordered = sorted(preds, key=lambda p: p["conf"], reverse=True)
    for p in ordered:
        best_j = -1
        best_d = dist_thresh + 1e-6
        px, py = float(p["box"][0]), float(p["box"][1])
        for j, g in enumerate(gts):
            if j in used_gt:
                continue
            if class_aware and p["cls"] != g["category"]:
                continue
            d = math.hypot(px - float(g["box"][0]), py - float(g["box"][1]))
            if d <= dist_thresh and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            used_gt.add(best_j)
            tp += 1
            errors.append(best_d)
    fp = len(ordered) - tp
    fn = len(gts) - tp
    return tp, fp, fn, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Visualize nuScenes 3D auto-labeling results & metrics.")
    parser.add_argument("--scene", default="scene-0061")
    parser.add_argument("--manifest-dir", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes_cvat")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    manifest_path = args.manifest_dir / args.scene / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_wdir = Path(manifest["run_workspace_dir"])
    zip_path = Path(manifest["zip_path"])

    settings = load_settings(root_dir=PROJECT_ROOT)
    store = RunStore(settings.workspaces_dir)
    preds_by_frame: Dict[int, List[Dict[str, Any]]] = {}
    for rec in store.iter_records(run_wdir):
        if isinstance(rec, CanonicalShape) and rec.shape_type == ShapeType.CUBOID and len(rec.points) >= 9:
            pts = rec.points
            box = [pts[0], pts[1], pts[2], pts[6], pts[7], pts[8], pts[5]]
            preds_by_frame.setdefault(rec.frame, []).append(
                {
                    "cls": _normalize_pred_cls(rec.label),
                    "raw_label": rec.label,
                    "box": box,
                    "conf": float(rec.confidence),
                    "camera": str((rec.attributes or {}).get("camera") or ""),
                    "track_id": -1,
                }
            )
        elif isinstance(rec, CanonicalTrack):
            tid = -1
            if rec.track_key.startswith("pf3d_"):
                try:
                    tid = int(rec.track_key.split("_", 1)[1])
                except ValueError:
                    tid = -1
            kfs = sorted(
                (k for k in rec.keyframes if k.shape_type == ShapeType.CUBOID and len(k.points) >= 9),
                key=lambda k: k.frame,
            )
            # Sparse keyframes: CVAT shows the frames between keyframes by interpolation.
            frame_boxes = [(int(k.frame), k.points, i) for i, k in enumerate(kfs) if not k.outside]
            frame_boxes += frames_between_keyframes([(int(k.frame), k.points, k.outside) for k in kfs])
            for frame_idx, pts, src in frame_boxes:
                attrs = kfs[src].attributes or {}
                box = [pts[0], pts[1], pts[2], pts[6], pts[7], pts[8], pts[5]]
                try:
                    conf_val = float(attrs.get("lqs_score") or 0.7)
                except ValueError:
                    conf_val = 0.7
                preds_by_frame.setdefault(frame_idx, []).append(
                    {
                        "cls": _normalize_pred_cls(rec.label),
                        "raw_label": rec.label,
                        "box": box,
                        "conf": conf_val,
                        "camera": str(attrs.get("camera") or ""),
                        "track_id": tid,
                    }
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_eval_gt: List[Tuple[int, Dict[str, Any]]] = []
    all_eval_pred: List[Tuple[int, Dict[str, Any]]] = []
    unsupported_gt_counts: Dict[str, int] = {}
    per_cls_tp: Dict[str, int] = {}
    per_cls_fp: Dict[str, int] = {}
    per_cls_fn: Dict[str, int] = {}
    tot_tp = tot_fp = tot_fn = 0
    tot_ag_tp = tot_ag_fp = tot_ag_fn = 0
    all_errs: List[float] = []

    nusc_preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    nusc_gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    eval_preds_by_idx: Dict[int, List[Dict[str, Any]]] = {}
    calibs_by_idx: Dict[int, Any] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        zip_names = set(zf.namelist())
        for fentry in manifest["frames"]:
            fidx = int(fentry["idx"])
            stem = fentry["stem"]
            pcd_raw = zf.read(f"pointcloud/{stem}.pcd")
            pts, _ = _parse_pcd_bytes(pcd_raw)
            calib = NuScenesFrameCalib.from_json(Path(fentry["calib_path"]).read_text(encoding="utf-8"))
            gt_all = json.loads(Path(fentry["gt_path"]).read_text(encoding="utf-8"))
            preds = preds_by_frame.get(fidx, [])

            nusc_gts_by_frame[stem] = gt_all
            eval_list = [
                {
                    "category": p["cls"],
                    "confidence": p["conf"],
                    "box": p["box"],
                    "track_id": p.get("track_id", -1),
                }
                for p in preds
            ]
            nusc_preds_by_frame[stem] = eval_list
            eval_preds_by_idx[fidx] = eval_list
            calibs_by_idx[fidx] = calib

            cam_imgs: Dict[str, np.ndarray] = {}
            for cam_name in NUSC_CAMERAS:
                cand = f"related_images/{stem}_pcd/{cam_name}.jpg"
                if cand in zip_names:
                    arr = np.frombuffer(zf.read(cand), dtype=np.uint8)
                    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if im is not None:
                        cam_imgs[cam_name] = im

            bev = _draw_bev(pts, gt_all, preds, fidx, stem)
            cv2.imwrite(str(args.out_dir / f"bev_{fidx:03d}.png"), bev)
            mosaic = _draw_cam_mosaic(cam_imgs, calib, preds, fidx)
            cv2.imwrite(str(args.out_dir / f"cams_{fidx:03d}.png"), mosaic)

            gt_eval = [
                g for g in gt_all
                if math.hypot(g["box"][0], g["box"][1]) <= 50.0 and g.get("num_lidar_pts", 0) >= 1
            ]
            for g in gt_eval:
                if g["category"] in _UNSUPPORTED_GT_CLASSES:
                    unsupported_gt_counts[g["category"]] = unsupported_gt_counts.get(g["category"], 0) + 1

            gt_supported = [g for g in gt_eval if g["category"] not in _UNSUPPORTED_GT_CLASSES]
            tp, fp, fn, errs = _greedy_match(preds, gt_supported, class_aware=True)
            tot_tp += tp
            tot_fp += fp
            tot_fn += fn
            all_errs.extend(errs)

            ag_tp, ag_fp, ag_fn, _ = _greedy_match(preds, gt_supported, class_aware=False)
            tot_ag_tp += ag_tp
            tot_ag_fp += ag_fp
            tot_ag_fn += ag_fn

            classes_seen = {p["cls"] for p in preds} | {g["category"] for g in gt_supported}
            for cls_name in classes_seen:
                c_p = [p for p in preds if p["cls"] == cls_name]
                c_g = [g for g in gt_supported if g["category"] == cls_name]
                ctp, cfp, cfn, _ = _greedy_match(c_p, c_g, class_aware=True)
                per_cls_tp[cls_name] = per_cls_tp.get(cls_name, 0) + ctp
                per_cls_fp[cls_name] = per_cls_fp.get(cls_name, 0) + cfp
                per_cls_fn[cls_name] = per_cls_fn.get(cls_name, 0) + cfn

            all_eval_gt.extend((fidx, g) for g in gt_supported)
            all_eval_pred.extend((fidx, p) for p in preds)

    def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    per_class = {
        c: _prf(per_cls_tp.get(c, 0), per_cls_fp.get(c, 0), per_cls_fn.get(c, 0))
        for c in sorted(set(per_cls_tp) | set(per_cls_fp) | set(per_cls_fn))
    }
    nusc_metrics = evaluate_nuscenes(nusc_preds_by_frame, nusc_gts_by_frame, classes=NUSC_DET_CLASSES)
    temporal_stats = evaluate_temporal_and_overlap(eval_preds_by_idx, calibs_by_idx)
    metrics = {
        "scene": args.scene,
        "frames": len(manifest["frames"]),
        "total_predictions": len(all_eval_pred),
        "total_supported_gt_50m": len(all_eval_gt),
        "overall_class_aware_2m": _prf(tot_tp, tot_fp, tot_fn),
        "overall_class_agnostic_2m": _prf(tot_ag_tp, tot_ag_fp, tot_ag_fn),
        "mean_center_error_m": round(float(np.mean(all_errs)), 3) if all_errs else None,
        "per_class": per_class,
        "unsupported_gt_classes_in_50m": unsupported_gt_counts,
        "nuscenes_eval": nusc_metrics,
        "temporal_and_overlap": temporal_stats,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Saved BEV & 6-cam visualizations to {args.out_dir}")
    print(format_eval_table(nusc_metrics, title=f"nuScenes Eval ({args.scene})"))
    print(f"Temporal & overlap: {temporal_stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
