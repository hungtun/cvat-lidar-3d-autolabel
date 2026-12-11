"""Official-style nuScenes 3D detection evaluation metrics in LIDAR_TOP coordinates.

Implements range filtering per nuScenes class, LiDAR/Radar non-empty GT filtering,
multi-threshold 2D center-distance Average Precision (0.5m, 1.0m, 2.0m, 4.0m) with
101-point precision interpolation (min precision/recall = 0.1), true-positive error
metrics (ATE, ASE, AOE at 2.0m), F1/Precision/Recall at 2.0m, and ``NDS_proxy``.

Also reports the 180-degree flip rate: the share of true positives at 2.0m whose
heading is off by more than ``FLIP_THRESHOLD_RAD`` (the box points backwards). It is
broken down per class, per range bin and, when GT carries a speed, for static objects.
This is the number the pose-guided VRU heading is meant to move.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES, wrap_angle

CLASS_RANGE_M: Dict[str, float] = {
    "car": 50.0,
    "truck": 50.0,
    "bus": 50.0,
    "trailer": 50.0,
    "construction_vehicle": 50.0,
    "pedestrian": 40.0,
    "motorcycle": 40.0,
    "bicycle": 40.0,
    "traffic_cone": 40.0,
    "barrier": 30.0,
}

DISTANCE_THRESHOLDS_M: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
TP_EVAL_DIST_M: float = 2.0
MIN_PRECISION: float = 0.1
MIN_RECALL: float = 0.1

# A heading error above 150 degrees counts as a 180-degree flip.
FLIP_THRESHOLD_RAD: float = math.radians(150.0)
# Range bins (metres from the LiDAR) used for the flip-rate breakdown.
RANGE_BINS_M: Tuple[Tuple[float, float], ...] = ((0.0, 20.0), (20.0, 30.0), (30.0, float("inf")))
# GT speed below this (m/s) counts as static, when GT has a velocity.
STATIC_SPEED_MPS: float = 0.2
# Classes without a meaningful front/back (excluded from flip statistics).
NO_HEADING_CLASSES: Tuple[str, ...] = ("traffic_cone", "barrier")
VRU_CLASSES: Tuple[str, ...] = ("pedestrian", "bicycle", "motorcycle")


def _box_range_m(box: Sequence[float]) -> float:
    return math.hypot(float(box[0]), float(box[1]))


def _is_valid_gt(gt: Dict[str, Any], cls_name: str) -> bool:
    max_r = CLASS_RANGE_M.get(cls_name, 50.0)
    if _box_range_m(gt["box"]) > max_r:
        return False
    if "num_lidar_pts" in gt or "num_radar_pts" in gt:
        n_pts = int(gt.get("num_lidar_pts", 0)) + int(gt.get("num_radar_pts", 0))
        if n_pts < 1:
            return False
    return True


def _is_valid_pred(pred: Dict[str, Any], cls_name: str) -> bool:
    max_r = CLASS_RANGE_M.get(cls_name, 50.0)
    return _box_range_m(pred["box"]) <= max_r


def _center_dist_2d(b1: Sequence[float], b2: Sequence[float]) -> float:
    return math.hypot(float(b1[0]) - float(b2[0]), float(b1[1]) - float(b2[1]))


def _scale_error_ase(p_box: Sequence[float], g_box: Sequence[float]) -> float:
    pl, pw, ph = max(1e-4, float(p_box[3])), max(1e-4, float(p_box[4])), max(1e-4, float(p_box[5]))
    gl, gw, gh = max(1e-4, float(g_box[3])), max(1e-4, float(g_box[4])), max(1e-4, float(g_box[5]))
    inter = min(pl, gl) * min(pw, gw) * min(ph, gh)
    union = pl * pw * ph + gl * gw * gh - inter
    return float(1.0 - inter / max(1e-9, union))


def _axial_err(err_rad: float) -> float:
    """Heading error folded to the box axis (mod 180 deg): separates a tilted body axis from a 180-deg flip."""
    err = abs(float(err_rad))
    return min(err, abs(math.pi - err))


def _orientation_error_aoe(p_yaw: float, g_yaw: float, cls_name: str) -> float:
    diff = abs(wrap_angle(float(p_yaw) - float(g_yaw)))
    if cls_name == "barrier":
        diff = min(diff, abs(math.pi - diff))
    return float(diff)


def _rect_corners_ccw(cx: float, cy: float, l: float, w: float, yaw: float) -> List[Tuple[float, float]]:
    """4 BEV corners of an oriented rectangle in counter-clockwise order."""
    hl, hw = 0.5 * l, 0.5 * w
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + c * hl - s * (-hw), cy + s * hl + c * (-hw)),
        (cx + c * hl - s * hw, cy + s * hl + c * hw),
        (cx + c * (-hl) - s * hw, cy + s * (-hl) + c * hw),
        (cx + c * (-hl) - s * (-hw), cy + s * (-hl) + c * (-hw)),
    ]


def _clip_convex_polygon(
    subject: List[Tuple[float, float]], clip: List[Tuple[float, float]]
) -> List[Tuple[float, float]]:
    """Sutherland-Hodgman clipping of a CCW convex polygon by a CCW clip polygon."""
    output = subject
    for i in range(len(clip)):
        if not output:
            return []
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % len(clip)]
        ex, ey = bx - ax, by - ay
        inp = output
        output = []
        sx, sy = inp[-1]
        s_in = ex * (sy - ay) - ey * (sx - ax) >= -1e-12
        for px, py in inp:
            p_in = ex * (py - ay) - ey * (px - ax) >= -1e-12
            if p_in != s_in:
                dx, dy = px - sx, py - sy
                denom = ex * dy - ey * dx
                if abs(denom) > 1e-15:
                    t = (ex * (ay - sy) - ey * (ax - sx)) / denom
                    output.append((sx + t * dx, sy + t * dy))
            if p_in:
                output.append((px, py))
            sx, sy, s_in = px, py, p_in
    return output


def _poly_area(pts: Sequence[Tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    return 0.5 * abs(area)


def rotated_iou_3d(b1: Sequence[float], b2: Sequence[float]) -> float:
    """Exact upright rotated 3D IoU for two ``[cx, cy, cz, l, w, h, yaw]`` boxes."""
    x1, y1, z1, l1, w1, h1, yaw1 = (float(v) for v in b1[:7])
    x2, y2, z2, l2, w2, h2, yaw2 = (float(v) for v in b2[:7])
    if l1 <= 0.0 or w1 <= 0.0 or h1 <= 0.0 or l2 <= 0.0 or w2 <= 0.0 or h2 <= 0.0:
        return 0.0
    # Fast bounding-sphere / Z rejection before polygon clipping.
    z_ov = min(z1 + 0.5 * h1, z2 + 0.5 * h2) - max(z1 - 0.5 * h1, z2 - 0.5 * h2)
    if z_ov <= 0.0:
        return 0.0
    r1 = 0.5 * math.hypot(l1, w1)
    r2 = 0.5 * math.hypot(l2, w2)
    if math.hypot(x1 - x2, y1 - y2) >= r1 + r2:
        return 0.0
    p1 = _rect_corners_ccw(x1, y1, l1, w1, yaw1)
    p2 = _rect_corners_ccw(x2, y2, l2, w2, yaw2)
    inter_poly = _clip_convex_polygon(p1, p2)
    inter_bev = _poly_area(inter_poly)
    if inter_bev <= 0.0:
        return 0.0
    inter_vol = inter_bev * z_ov
    union_vol = l1 * w1 * h1 + l2 * w2 * h2 - inter_vol
    return float(max(0.0, min(1.0, inter_vol / max(1e-12, union_vol))))


def _gt_speed(gt: Dict[str, Any]) -> Optional[float]:
    vel = gt.get("velocity")
    if vel is None or len(vel) < 2:
        return None
    vx, vy = float(vel[0]), float(vel[1])
    if not (math.isfinite(vx) and math.isfinite(vy)):
        return None
    return math.hypot(vx, vy)


def _range_bin_label(r: float) -> str:
    for lo, hi in RANGE_BINS_M:
        if lo <= r < hi:
            return f"{lo:.0f}-{hi:.0f}m" if math.isfinite(hi) else f"{lo:.0f}m+"
    return f"{RANGE_BINS_M[-1][0]:.0f}m+"


def _accumulate_matches(
    preds_by_frame: Dict[str, List[Dict[str, Any]]],
    gts_by_frame: Dict[str, List[Dict[str, Any]]],
    cls_name: str,
    dist_th: float,
    tp_details: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Match sorted predictions of one class against GT per frame at ``dist_th``.

    When ``tp_details`` is given, one dict per true positive is appended to it with the
    GT range, the heading error and the GT speed (None when unknown).
    """
    all_preds: List[Tuple[str, float, List[float]]] = []
    gt_per_frame: Dict[str, List[List[float]]] = {}
    gt_speed_per_frame: Dict[str, List[Optional[float]]] = {}
    total_gt = 0

    all_frames = set(gts_by_frame.keys()) | set(preds_by_frame.keys())
    for fid in sorted(all_frames):
        valid_gts = [
            g
            for g in gts_by_frame.get(fid, [])
            if str(g.get("category")) == cls_name and _is_valid_gt(g, cls_name)
        ]
        frame_gts = [[float(v) for v in g["box"][:7]] for g in valid_gts]
        gt_per_frame[fid] = frame_gts
        gt_speed_per_frame[fid] = [_gt_speed(g) for g in valid_gts]
        total_gt += len(frame_gts)

        for p in preds_by_frame.get(fid, []):
            if str(p.get("category")) != cls_name:
                continue
            if not _is_valid_pred(p, cls_name):
                continue
            all_preds.append((fid, float(p.get("confidence", 0.5)), [float(v) for v in p["box"][:7]]))

    all_preds.sort(key=lambda item: item[1], reverse=True)
    matched_gt: Dict[str, set[int]] = {fid: set() for fid in all_frames}

    n_p = len(all_preds)
    tp = np.zeros(n_p, dtype=np.float64)
    fp = np.zeros(n_p, dtype=np.float64)
    trans_errs = np.full(n_p, np.nan, dtype=np.float64)
    scale_errs = np.full(n_p, np.nan, dtype=np.float64)
    orient_errs = np.full(n_p, np.nan, dtype=np.float64)

    for idx, (fid, _score, p_box) in enumerate(all_preds):
        frame_gts = gt_per_frame.get(fid, [])
        taken = matched_gt[fid]
        best_j = -1
        best_d = float("inf")
        for j, g_box in enumerate(frame_gts):
            if j in taken:
                continue
            d = _center_dist_2d(p_box, g_box)
            if d < best_d:
                best_d = d
                best_j = j

        if best_j >= 0 and best_d <= dist_th:
            taken.add(best_j)
            tp[idx] = 1.0
            g_box = frame_gts[best_j]
            trans_errs[idx] = best_d
            scale_errs[idx] = _scale_error_ase(p_box, g_box)
            orient_errs[idx] = _orientation_error_aoe(p_box[6], g_box[6], cls_name)
            if tp_details is not None:
                tp_details.append({
                    "range_m": _box_range_m(g_box),
                    "orient_err": float(orient_errs[idx]),
                    "speed": gt_speed_per_frame[fid][best_j],
                    "iou_3d": rotated_iou_3d(p_box, g_box),
                })
        else:
            fp[idx] = 1.0

    return tp, fp, trans_errs, scale_errs, orient_errs, total_gt


def _compute_101pt_ap(tp: np.ndarray, fp: np.ndarray, total_gt: int) -> float:
    if total_gt <= 0 or len(tp) == 0:
        return 0.0
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    rec = cum_tp / float(total_gt)
    prec = cum_tp / np.maximum(1.0, cum_tp + cum_fp)

    # Interpolate precision onto 101 recall points (monotonically decreasing envelope).
    recall_grid = np.linspace(0.0, 1.0, 101)
    prec_interp = np.zeros_like(recall_grid)
    for k, r_thr in enumerate(recall_grid):
        mask = rec >= r_thr
        if np.any(mask):
            prec_interp[k] = float(np.max(prec[mask]))

    min_idx = int(round(100 * MIN_RECALL)) + 1
    clipped = prec_interp[min_idx:] - MIN_PRECISION
    clipped[clipped < 0.0] = 0.0
    if len(clipped) == 0:
        return 0.0
    return float(np.mean(clipped) / (1.0 - MIN_PRECISION))


def _flip_stats(details: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Count heading flips among true positives, overall, per range bin and for static GT."""
    n = len(details)
    flips = sum(1 for d in details if d["orient_err"] > FLIP_THRESHOLD_RAD)
    by_range: Dict[str, Dict[str, Any]] = {}
    for lo, hi in RANGE_BINS_M:
        label = _range_bin_label(lo)
        sub = [d for d in details if lo <= d["range_m"] < hi]
        sub_flips = sum(1 for d in sub if d["orient_err"] > FLIP_THRESHOLD_RAD)
        by_range[label] = {
            "tp": len(sub),
            "flips": sub_flips,
            "flip_rate": round(sub_flips / len(sub), 4) if sub else None,
        }
    static = [d for d in details if d["speed"] is not None and d["speed"] < STATIC_SPEED_MPS]
    static_flips = sum(1 for d in static if d["orient_err"] > FLIP_THRESHOLD_RAD)
    return {
        "tp": n,
        "flips": flips,
        "flip_rate": round(flips / n, 4) if n else None,
        "by_range": by_range,
        "static_tp": len(static),
        "static_flips": static_flips,
        "static_flip_rate": round(static_flips / len(static), 4) if static else None,
    }


def evaluate_nuscenes(
    preds_by_frame: Dict[str, List[Dict[str, Any]]],
    gts_by_frame: Dict[str, List[Dict[str, Any]]],
    classes: Sequence[str] = NUSC_DET_CLASSES,
) -> Dict[str, Any]:
    """Compute nuScenes-style mAP, ATE/ASE/AOE, F1@2m, and ``NDS_proxy``."""
    per_class: Dict[str, Dict[str, Any]] = {}
    class_aps: List[float] = []
    class_ates: List[float] = []
    class_ases: List[float] = []
    class_aoes: List[float] = []
    class_ious: List[float] = []

    total_tp_2m = 0
    total_fp_2m = 0
    total_gt_all = 0
    total_pred_all = 0
    all_tp_details: List[Dict[str, Any]] = []
    vru_tp_details: List[Dict[str, Any]] = []
    all_iou_3d: List[float] = []
    all_yaw_rad: List[float] = []

    for cls_name in classes:
        aps_by_dist: Dict[str, float] = {}
        ap_vals: List[float] = []

        # Primary 2.0m stats + TP errors
        tp_details: List[Dict[str, Any]] = []
        tp2, fp2, te2, se2, oe2, n_gt = _accumulate_matches(
            preds_by_frame, gts_by_frame, cls_name, TP_EVAL_DIST_M, tp_details
        )
        flip = None if cls_name in NO_HEADING_CLASSES else _flip_stats(tp_details)
        if flip is not None:
            all_tp_details.extend(tp_details)
            if cls_name in VRU_CLASSES:
                vru_tp_details.extend(tp_details)
        tp_count = int(np.sum(tp2))
        fp_count = int(np.sum(fp2))
        n_pred = len(tp2)
        fn_count = max(0, n_gt - tp_count)

        prec2 = float(tp_count / n_pred) if n_pred > 0 else 0.0
        rec2 = float(tp_count / n_gt) if n_gt > 0 else 0.0
        f1_2 = (2.0 * prec2 * rec2 / (prec2 + rec2)) if (prec2 + rec2) > 0 else 0.0

        valid_tp = tp2 > 0.5
        ate = float(np.nanmean(te2[valid_tp])) if np.any(valid_tp) else 1.0
        ase = float(np.nanmean(se2[valid_tp])) if np.any(valid_tp) else 1.0
        aoe: Optional[float]
        if cls_name == "traffic_cone":
            aoe = None
        else:
            aoe = float(np.nanmean(oe2[valid_tp])) if np.any(valid_tp) else math.pi

        for d_th in DISTANCE_THRESHOLDS_M:
            if abs(d_th - TP_EVAL_DIST_M) < 1e-6:
                ap_d = _compute_101pt_ap(tp2, fp2, n_gt)
            else:
                tp_d, fp_d, _, _, _, _ = _accumulate_matches(
                    preds_by_frame, gts_by_frame, cls_name, d_th
                )
                ap_d = _compute_101pt_ap(tp_d, fp_d, n_gt)
            aps_by_dist[f"{d_th:.1f}m"] = round(ap_d, 4)
            ap_vals.append(ap_d)

        cls_ious = [float(d["iou_3d"]) for d in tp_details]
        all_iou_3d.extend(cls_ious)
        cls_axial = [_axial_err(d["orient_err"]) for d in tp_details] if cls_name != "traffic_cone" else []
        if cls_name != "traffic_cone":
            all_yaw_rad.extend(float(d["orient_err"]) for d in tp_details)
        iou3d_mean = float(np.mean(cls_ious)) if cls_ious else 0.0
        iou3d_med = float(np.median(cls_ious)) if cls_ious else 0.0
        rec_iou025 = float(sum(1 for v in cls_ious if v >= 0.25) / n_gt) if n_gt > 0 else 0.0
        rec_iou050 = float(sum(1 for v in cls_ious if v >= 0.50) / n_gt) if n_gt > 0 else 0.0

        cls_ap = float(np.mean(ap_vals)) if n_gt > 0 else 0.0
        if n_gt > 0:
            class_aps.append(cls_ap)
            class_ates.append(ate)
            class_ases.append(ase)
            if aoe is not None:
                class_aoes.append(aoe)
            if cls_ious:
                class_ious.append(iou3d_mean)

        total_tp_2m += tp_count
        total_fp_2m += fp_count
        total_gt_all += n_gt
        total_pred_all += n_pred

        per_class[cls_name] = {
            "gt_count": n_gt,
            "pred_count": n_pred,
            "tp_2m": tp_count,
            "fp_2m": fp_count,
            "fn_2m": fn_count,
            "precision_2m": round(prec2, 4),
            "recall_2m": round(rec2, 4),
            "f1_2m": round(f1_2, 4),
            "ap": round(cls_ap, 4),
            "ap_by_dist": aps_by_dist,
            "ate": round(ate, 4),
            "ase": round(ase, 4),
            "aoe": None if aoe is None else round(aoe, 4),
            "yaw_err_deg": None if aoe is None else round(math.degrees(aoe), 2),
            "axial_yaw_err_median_deg": round(math.degrees(float(np.median(cls_axial))), 2) if cls_axial else None,
            "iou_3d_mean": round(iou3d_mean, 4) if cls_ious else None,
            "iou_3d_median": round(iou3d_med, 4) if cls_ious else None,
            "recall_iou3d_025": round(rec_iou025, 4),
            "recall_iou3d_050": round(rec_iou050, 4),
            "flip": flip,
        }

    mAP = float(np.mean(class_aps)) if class_aps else 0.0
    mATE = float(np.mean(class_ates)) if class_ates else 1.0
    mASE = float(np.mean(class_ases)) if class_ases else 1.0
    mAOE = float(np.mean(class_aoes)) if class_aoes else 1.0

    # Matches user plan formula: (5*mAP + sum(1 - min(1, err))) / 8 over ATE, ASE, AOE.
    tp_score = (
        (1.0 - min(1.0, mATE))
        + (1.0 - min(1.0, mASE))
        + (1.0 - min(1.0, mAOE))
    )
    nds_proxy = (5.0 * mAP + tp_score) / 8.0

    micro_p = float(total_tp_2m / total_pred_all) if total_pred_all > 0 else 0.0
    micro_r = float(total_tp_2m / total_gt_all) if total_gt_all > 0 else 0.0
    micro_f1 = (
        (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    )

    return {
        "frames": len(set(gts_by_frame.keys()) | set(preds_by_frame.keys())),
        "gt_total": total_gt_all,
        "pred_total": total_pred_all,
        "tp_2m": total_tp_2m,
        "precision_2m": round(micro_p, 4),
        "recall_2m": round(micro_r, 4),
        "f1_2m": round(micro_f1, 4),
        "mAP": round(mAP, 4),
        "mATE": round(mATE, 4),
        "mASE": round(mASE, 4),
        "mAOE": round(mAOE, 4),
        "mAOE_deg": round(math.degrees(mAOE), 2),
        "yaw_err_mean_deg": round(math.degrees(float(np.mean(all_yaw_rad))), 2) if all_yaw_rad else None,
        "axial_yaw_err_median_deg": (
            round(math.degrees(float(np.median([_axial_err(v) for v in all_yaw_rad]))), 2) if all_yaw_rad else None
        ),
        "mIoU_3d": round(float(np.mean(class_ious)), 4) if class_ious else 0.0,
        "iou_3d_mean": round(float(np.mean(all_iou_3d)), 4) if all_iou_3d else 0.0,
        "iou_3d_median": round(float(np.median(all_iou_3d)), 4) if all_iou_3d else 0.0,
        "recall_iou3d_025": round(sum(1 for v in all_iou_3d if v >= 0.25) / max(1, total_gt_all), 4),
        "recall_iou3d_050": round(sum(1 for v in all_iou_3d if v >= 0.50) / max(1, total_gt_all), 4),
        "NDS_proxy": round(nds_proxy, 4),
        "flip": _flip_stats(all_tp_details),
        "flip_vru": _flip_stats(vru_tp_details),
        "per_class": per_class,
    }


def format_eval_table(metrics: Dict[str, Any], title: str = "nuScenes Evaluation") -> str:
    """Format an evaluation summary dict into an aligned ASCII table."""
    iou3d_hdr = ""
    if "iou_3d_mean" in metrics:
        iou3d_hdr = (
            f" | IoU3D={metrics['iou_3d_mean']:.3f} (med {metrics.get('iou_3d_median', 0.0):.3f})"
            f" R@0.5={metrics.get('recall_iou3d_050', 0.0):.3f}"
        )
    lines = [
        f"=== {title} ({metrics['frames']} frames) ===",
        (
            f"NDS_proxy={metrics['NDS_proxy']:.4f} | mAP={metrics['mAP']:.4f} | "
            f"mATE={metrics['mATE']:.3f}m | mASE={metrics['mASE']:.3f} | "
            f"mAOE={metrics['mAOE']:.3f}rad ({math.degrees(metrics['mAOE']):.1f}deg){iou3d_hdr} | "
            f"P@2m={metrics['precision_2m']:.3f} R@2m={metrics['recall_2m']:.3f} F1@2m={metrics['f1_2m']:.3f} "
            f"(TP={metrics['tp_2m']}/{metrics['gt_total']} pred={metrics['pred_total']})"
        ),
        (
            f"{'Class':<22} {'GT':>4} {'Pred':>5} {'TP':>4} {'P@2m':>6} {'R@2m':>6} "
            f"{'F1@2m':>6} {'AP':>6} {'IoU3D':>6} {'ATE':>6} {'ASE':>6} {'AOE':>6} {'Flip%':>6}"
        ),
        "-" * 106,
    ]
    for cls_name, row in metrics["per_class"].items():
        if row["gt_count"] == 0 and row["pred_count"] == 0:
            continue
        aoe_str = "  n/a" if row["aoe"] is None else f"{row['aoe']:6.3f}"
        iou_v = row.get("iou_3d_mean")
        iou_str = "  n/a" if iou_v is None else f"{iou_v:6.3f}"
        flip = row.get("flip")
        flip_str = "   n/a" if not flip or flip["flip_rate"] is None else f"{100 * flip['flip_rate']:6.1f}"
        lines.append(
            f"{cls_name:<22} {row['gt_count']:4d} {row['pred_count']:5d} {row['tp_2m']:4d} "
            f"{row['precision_2m']:6.3f} {row['recall_2m']:6.3f} {row['f1_2m']:6.3f} "
            f"{row['ap']:6.3f} {iou_str} {row['ate']:6.3f} {row['ase']:6.3f} {aoe_str} {flip_str}"
        )
    for key, name in (("flip", "all classes"), ("flip_vru", "pedestrian + 2-wheelers")):
        stats = metrics.get(key)
        if not stats or not stats["tp"]:
            continue
        bins = ", ".join(
            f"{label}: {b['flips']}/{b['tp']}" for label, b in stats["by_range"].items() if b["tp"]
        )
        static = (
            f"; static {stats['static_flips']}/{stats['static_tp']}" if stats["static_tp"] else ""
        )
        lines.append(
            f"180-deg flips ({name}): {stats['flips']}/{stats['tp']} = {100 * stats['flip_rate']:.1f}% "
            f"[{bins}{static}]"
        )
    return "\n".join(lines)


def evaluate_temporal_and_overlap(
    preds_by_frame: Dict[Any, List[Dict[str, Any]]],
    calibs_by_frame: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    """Compute physical overlap pairs and static-vehicle yaw stability metrics."""
    from app.modules.lidar_3d.nuscenes_tracker import (
        RIGID_VEHICLE_CLASSES,
        bev_oriented_overlap,
        box_lidar_to_global,
    )

    from app.modules.lidar_3d.sequence_postprocess import boxes_conflict

    overlap_pairs = 0
    conflict_pairs = 0
    track_frames: Dict[int, List[Tuple[int, np.ndarray]]] = {}

    frame_keys = sorted(preds_by_frame.keys(), key=lambda k: (str(type(k)), k))
    for seq_i, fk in enumerate(frame_keys):
        preds = preds_by_frame.get(fk, [])
        veh_boxes = [
            p["box"] for p in preds if str(p.get("category")) in RIGID_VEHICLE_CLASSES
        ]
        for i in range(len(veh_boxes)):
            for j in range(i + 1, len(veh_boxes)):
                _iou, ios = bev_oriented_overlap(veh_boxes[i], veh_boxes[j])
                if ios >= 0.25:
                    overlap_pairs += 1
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                if boxes_conflict(
                    str(preds[i].get("category")), preds[i]["box"],
                    str(preds[j].get("category")), preds[j]["box"],
                ):
                    conflict_pairs += 1

        cal = calibs_by_frame.get(fk) if calibs_by_frame else None
        T_l2g = getattr(cal, "T_lidar_to_global", None) if cal is not None else None
        for p in preds:
            tid = int(p.get("track_id", -1))
            if tid <= 0:
                continue
            b = np.asarray(p["box"][:7], dtype=np.float64)
            if T_l2g is not None:
                b = box_lidar_to_global(b, np.asarray(T_l2g, dtype=np.float64))
            track_frames.setdefault(tid, []).append((seq_i, b))

    static_yaw_jumps: List[float] = []
    gt15_count = 0
    lengths = [len(v) for v in track_frames.values()]
    for obs in track_frames.values():
        obs.sort(key=lambda x: x[0])
        for k in range(1, len(obs)):
            if obs[k][0] - obs[k - 1][0] != 1:
                continue
            b0, b1 = obs[k - 1][1], obs[k][1]
            disp = math.hypot(float(b1[0] - b0[0]), float(b1[1] - b0[1]))
            if disp < 0.50:
                jump_deg = abs(math.degrees(wrap_angle(float(b1[6]) - float(b0[6]))))
                static_yaw_jumps.append(jump_deg)
                if jump_deg > 15.0:
                    gt15_count += 1

    return {
        "vehicle_overlap_pairs": overlap_pairs,
        # Any two boxes in a frame that cannot both be real (all class pairs, see boxes_conflict).
        "conflict_pairs": conflict_pairs,
        "track_count": len(track_frames),
        "mean_track_length": round(float(np.mean(lengths)), 2) if lengths else 0.0,
        "static_pair_count": len(static_yaw_jumps),
        "static_yaw_jump_deg_mean": (
            round(float(np.mean(static_yaw_jumps)), 3) if static_yaw_jumps else 0.0
        ),
        "static_yaw_jump_gt15_count": gt15_count,
    }
