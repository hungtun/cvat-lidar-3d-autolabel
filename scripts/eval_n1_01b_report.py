#!/usr/bin/env python3
"""Dual-benchmark report for N1-01B (Cuboid 2D->3D Frustum on nuScenes).

Runs a **single** 3D pass per scene on a chosen ``--cache-dir`` and produces **two clearly separated tables**:

1. **Bảng 1 — Chuẩn nuScenes thuần (10 class, ``nuscenes_native=True``):**
   Evaluated against official nuScenes GT (tắt 4 luật riêng của guideline mô phỏng: ``drop_fence_barriers``,
   ``absorb_riders``, ``apply_occlusion_rule``, ``fit_ground_sequence``) so ``mAP``, ``NDS_proxy``,
   ``IoU 3D``, and ``Yaw error (°)`` are measured cleanly without cross-taxonomy penalties.

2. **Bảng 2 — Mô phỏng Guideline trên nuScenes (8 class — *không phải dữ liệu VF thật*):**
   Applies full guideline postprocessing and scores against guideline-converted nuScenes GT
   (``datasets/nuscenes_cvat/guideline_gt/``) reporting ``mAP``, ``Recall``, ``Precision``,
   ``IoU 3D``, ``Yaw error (°)``, ``Flip%``, ``Size within tol``, ``Bottom ≤ 10 cm``, and ``ID switches``.

Examples::

    # Baseline report (current C3 + legacy 2D cache) on held-out mini_val:
    python scripts/eval_n1_01b_report.py --split mini_val --label "Baseline C3 (legacy 2D)" \\
        --out datasets/nuscenes_cvat/eval/n1_01b_baseline_mini_val

    # Pilot report (YOLO26x-seg) with automatic baseline -> pilot delta comparison:
    python scripts/eval_n1_01b_report.py --split mini_val --label "Pilot C3 + YOLO26x-seg" \\
        --cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280 --cache-only \\
        --compare datasets/nuscenes_cvat/eval/n1_01b_baseline_mini_val.json \\
        --out datasets/nuscenes_cvat/eval/n1_01b_yolo26x_mini_val
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import guideline_gt_eval as gge  # noqa: E402
import nuscenes_tune_eval as te  # noqa: E402

from app.modules.lidar_3d import guideline as gl  # noqa: E402
from app.modules.lidar_3d.guideline_eval import YAW_BANDS, GuidelineScore  # noqa: E402
from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, evaluate_temporal_and_overlap  # noqa: E402
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config  # noqa: E402
from app.modules.lidar_3d.sequence_postprocess import drop_low_score_tracks  # noqa: E402


def _fmt(v: Any, digits: int = 4, suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}{suffix}"


def _delta(cur: Any, base: Any, digits: int = 4, suffix: str = "") -> str:
    if cur is None or base is None:
        return "—"
    d = float(cur) - float(base)
    return f"{d:+.{digits}f}{suffix}"


# Package C weights of 2026-12-11 were trained on everything but scene-0103 and scene-0916. The clean_1212 weights saw no
# mini scene, but thresholds and class sizes were still chosen on mini_train.
OVERLAP_NOTE = (
    "cả 8 scene mini_train nằm trong dữ liệu huấn luyện Gói C (FrustumPointNetLite, LetterboxHeading2DNet) và là nơi "
    "chọn ngưỡng, nên số ở đây lạc quan. Chỉ mini_val (scene-0103, scene-0916) được giữ riêng."
)
TUNED_NOTE = (
    "model 3D và model hướng chưa thấy 8 scene mini_train khi train, nhưng ngưỡng và kích thước chuẩn được chọn ở đó."
)


def scene_condition(description: str) -> str:
    """Day / night / rain from a nuScenes scene description ("Night, after rain, many peds, ...")."""
    words = description.lower()
    parts = ["đêm" if "night" in words else "ngày"]
    if "rain" in words:
        parts.append("mưa")
    return " + ".join(parts)


def _pct(v: Any, digits: int = 1) -> str:
    return "—" if v is None else f"{100.0 * float(v):.{digits}f}%"


def _definitions(nusc: Dict[str, Any], sim: Dict[str, Any], det2d_source: str) -> List[str]:
    cls_1 = [c for c, r in nusc["per_class"].items() if r["gt_count"]]
    cls_2 = [c for c, r in sim[gl.TAXONOMY]["per_class"].items() if r["gt"]]
    return [
        "## Cách đọc số",
        "",
        f"- **Box 2D đầu vào:** {det2d_source}. Không dùng box chiếu từ GT.",
        f"- **mAP trung bình trên các class có GT trong split này:** Bảng 1 là {len(cls_1)} class "
        f"({', '.join(cls_1)}); Bảng 2 là {len(cls_2)} class ({', '.join(cls_2)}). mAP tính theo khoảng cách tâm "
        "(0,5 / 1 / 2 / 4 m) nên không cho biết hộp có khít không; xem IoU 3D và mục \"Hộp dùng được ngay\".",
        "- **mAOE và Yaw mean:** mAOE là trung bình của từng class; Yaw mean là trung bình trên mọi hộp khớp, nên class "
        "đông (xe con, người đi bộ) nặng ký hơn.",
        "- **Size trong dung sai:** cả dài, rộng, cao lệch GT không quá 5% (xe) hoặc 10% (class khác), cùng lúc.",
        "- **Bảng 2 (8 class\\*):** \\* GT nuScenes quy đổi tự động sang 8 class của guideline, không phải dữ liệu VF thật.",
        "- **ID switch:** số lần một vật GT đổi sang ID dự đoán khác; MOTA và IDF1 là bản đã chuẩn hoá.",
        "",
    ]


def _work_left_sections(sim: Dict[str, Any], label_set: Optional[Dict[str, Any]]) -> List[str]:
    """What is left for the annotator: usable boxes, heading tail, breakdowns, and the set written to CVAT."""
    lines: List[str] = []
    if label_set:
        a_nusc, a_sim = label_set["nuscenes_native"], label_set["guideline_simulated"]
        lines += [
            "---", "", "## Bộ nhãn đưa lên CVAT (sau ngưỡng gán nhãn)", "",
            "mAP muốn giữ mọi hộp dù điểm thấp, còn người gán nhãn phải xoá từng hộp thừa. Vì vậy các track điểm thấp "
            "(`label_min_track_score`) vẫn được tính ở Bảng 1 và 2 nhưng không ghi vào CVAT.", "",
            "| Bảng 2 (guideline) | Đầy đủ | Đưa lên CVAT |", "| :--- | ---: | ---: |",
        ]
        ft, at, fk, ak = sim[gl.TAXONOMY], a_sim[gl.TAXONOMY], sim[gl.TRACK], a_sim[gl.TRACK]
        for name, x, y, pct in (
            ("Precision", ft["precision"], at["precision"], True), ("Recall", ft["recall"], at["recall"], True),
            ("mAP", ft["mAP"], at["mAP"], False),
            ("Track sai hoàn toàn", fk["false_tracks"], ak["false_tracks"], None),
            ("Track dự đoán", sim[gl.SIZE]["pred_tracks"], a_sim[gl.SIZE]["pred_tracks"], None),
            ("ID switch", fk["id_switches"], ak["id_switches"], None),
            ("MOTA", fk["MOTA"], ak["MOTA"], False), ("IDF1", fk["IDF1"], ak["IDF1"], False),
        ):
            f = (lambda v: str(v)) if pct is None else (_pct if pct else _fmt)
            lines.append(f"| {name} | {f(x)} | {f(y)} |")
        lines += ["", "| Precision / Recall theo class (Bảng 1) | Đầy đủ | Đưa lên CVAT |", "| :--- | ---: | ---: |"]
        full_rows = label_set["nuscenes_full_per_class"]
        for c, r in a_nusc["per_class"].items():
            o = full_rows[c]
            if o["gt_count"]:
                lines.append(f"| `{c}` | {_fmt(o['precision_2m'], 3)} / {_fmt(o['recall_2m'], 3)} | "
                             f"{_fmt(r['precision_2m'], 3)} / {_fmt(r['recall_2m'], 3)} |")
        lines.append("")
    if "usable_boxes" not in sim:
        return lines
    lines += [
        "---", "", "## Hộp dùng được ngay (Bảng 2)", "",
        "Tỉ lệ hộp đạt cùng lúc IoU, hướng, kích thước và đáy.", "",
        "| Mức | Điều kiện | Trên hộp khớp | Trên mọi vật GT | IoU đạt | Yaw đạt | Size đạt | Đáy đạt |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, key in (("Duyệt luôn", "strict"), ("Chỉnh nhẹ", "loose")):
        u = sim["usable_boxes"][key]
        tol = u["size_tolerance_x"]
        cond = (f"IoU ≥ {u['min_iou']}, yaw ≤ {u['max_yaw_deg']:.0f}°, size ≤ {5 * tol:.0f}% (xe) / {10 * tol:.0f}%, "
                f"đáy ≤ {100 * u['max_bottom_m']:.0f} cm")
        lines.append(f"| {name} | {cond} | **{_pct(u['share_of_matched'])}** | {_pct(u['share_of_gt'])} | "
                     f"{_pct(u['iou_ok'])} | {_pct(u['yaw_ok'])} | {_pct(u['size_ok'])} | {_pct(u['bottom_ok'])} |")
    lines += ["", "Hộp có cả ba chiều lệch không quá: "
              + ", ".join(f"{k} → {_pct(v)}" for k, v in sim["size_within"].items()) + "."]
    bands = [b[0] for b in YAW_BANDS]
    lines += ["", "## Phân bố sai số hướng (Bảng 2)", "", "| Class | Hộp khớp | " + " | ".join(f"{b}°" for b in bands) + " |",
              "| :--- | ---: |" + " ---: |" * len(bands)]
    for c, row in sim["yaw_distribution"].items():
        lines.append(f"| {'Tất cả' if c == 'all' else f'`{c}`'} | {row['matched']} | "
                     + " | ".join(_pct(row[b]) for b in bands) + " |")
    if sim.get("by_object"):
        lines += ["", "## Đếm theo vật (Bảng 2)", "",
                  "Kích thước và hướng được sửa một lần cho cả track, nên một vật sai ở 27 frame chỉ là một lần sửa. "
                  "Vật được tính theo đa số hộp khớp của nó.", "",
                  "| Class | Vật GT | Tìm thấy | Vật bị lật | Hộp bị lật | Size đạt | Size lệch ≤ 2 lần dung sai | "
                  "Duyệt luôn | Chỉnh nhẹ |", "| :--- |" + " ---: |" * 8]
        for c, o in sim["by_object"].items():
            n = o["found"]
            lines.append(
                f"| {'Tất cả' if c == 'all' else f'`{c}`'} | {o['objects']} | {n} | {o['flipped_objects']} | "
                f"{o['flipped_boxes']} | " + " | ".join(
                    f"{o[k]} ({_pct(o[k] / n if n else None)})" for k in
                    ("size_ok_objects", "size_near_objects", "usable_strict_objects", "usable_loose_objects")) + " |")
    if sim.get("pedestrian_heading"):
        lines += ["", "## Hướng người đi bộ: đang đi và đứng yên (Bảng 2)", "",
                  "| | Vật | Hộp khớp | Yaw median | " + " | ".join(f"{b}°" for b in bands) + " |",
                  "| :--- |" + " ---: |" * (3 + len(bands))]
        for k, row in sim["pedestrian_heading"].items():
            lines.append(f"| {'Đang đi' if k == 'walking' else 'Đứng yên'} | {row['objects']} | {row['matched']} | "
                         f"{row['yaw_err_median_deg']}° | " + " | ".join(_pct(row[b]) for b in bands) + " |")
    for key, title, first in (("range", "Theo khoảng cách", "Khoảng cách"),
                              ("points_in_gt_box", "Theo số điểm LiDAR trong hộp GT", "Số điểm"),
                              ("condition", "Theo điều kiện", "Điều kiện")):
        rows = sim["breakdown"].get(key) or {}
        if not rows:
            continue
        lines += ["", f"## {title} (Bảng 2)", "",
                  f"| {first} | GT | Recall | Precision | IoU 3D | R@IoU0.5 | Yaw median | Lật | Size đạt | Đáy ≤ 10 cm | "
                  "Duyệt luôn | Chỉnh nhẹ |",
                  "| :--- |" + " ---: |" * 11]
        for name, r in rows.items():
            lines.append(
                f"| {name} | {r['gt']} | {_fmt(r['recall'], 3)} | {_fmt(r['precision'], 3)} | {_fmt(r['iou_3d_mean'], 3)} | "
                f"{_fmt(r['recall_iou3d_050'], 3)} | {_fmt(r['yaw_err_median_deg'], 1, '°')} | {_pct(r['flipped_share'])} | "
                f"{_pct(r['size_within_tolerance'])} | {_pct(r['bottom_within_10cm'])} | {_pct(r['usable_strict'])} | "
                f"{_pct(r['usable_loose'])} |")
    lines.append("")
    return lines


def render_report_markdown(
    report: Dict[str, Any],
    *,
    baseline: Optional[Dict[str, Any]] = None,
) -> str:
    """Render both N1-01B tables (official nuScenes + simulated VF guideline on nuScenes)."""
    nusc = report["nuscenes_native"]
    sim = report["guideline_simulated"]
    base_nusc = baseline.get("nuscenes_native") if baseline else None
    base_sim = baseline.get("guideline_simulated") if baseline else None

    sim_t = sim[gl.TAXONOMY]
    sim_c = sim[gl.CUBOID]
    sim_h = sim[gl.HEADING]
    sim_s = sim[gl.SIZE]
    sim_k = sim[gl.TRACK]

    lines: List[str] = [
        f"# Báo cáo Đánh giá N1-01B — {report['label']}",
        "",
        f"- **Split:** `{report['split']}` ({nusc['frames']} frames) | **Cache:** `{report['cache_dir']}`",
        f"- **Thời gian chạy đánh giá:** {report['elapsed_s']:.1f}s",
    ]
    if report.get("overlap_note"):
        lines.append(f"- **Không phải tập độc lập:** {report['overlap_note']}")
    if baseline:
        lines.append(f"- **So sánh với baseline:** `{baseline.get('label', 'baseline')}`")
    lines += [
        "",
        "> **Lưu ý minh bạch:** Bảng 2 chấm theo bộ luật **Mô phỏng Guideline trên dữ liệu `nuScenes`** "
        "(GT `nuScenes` được quy đổi tự động sang 8 class + che khuất `≤ 6` frame + lọc hàng rào), "
        "**không phải dữ liệu thu thập thật của VinFast**.",
        "",
        "---",
        "",
        *(_definitions(nusc, sim, report["det2d_source"]) if report.get("det2d_source") else []),
        "## Tóm tắt 3 chỉ số chính đề bài `N1-01B`",
        "",
    ]

    if baseline:
        lines += [
            "| Chỉ số N1-01B | Bảng 1: Chuẩn nuScenes (10 cls) | Δ vs Baseline | Bảng 2: Mô phỏng VF trên nuScenes (8 cls) | Δ vs Baseline |",
            "| :--- | :---: | :---: | :---: | :---: |",
            f"| **IoU 3D (mean / median)** | {_fmt(nusc.get('iou_3d_mean'), 3)} / {_fmt(nusc.get('iou_3d_median'), 3)} | "
            f"{_delta(nusc.get('iou_3d_mean'), base_nusc.get('iou_3d_mean') if base_nusc else None, 3)} | "
            f"{_fmt(sim_c.get('iou_3d_mean'), 3)} / {_fmt(sim_c.get('iou_3d_median'), 3)} | "
            f"{_delta(sim_c.get('iou_3d_mean'), base_sim[gl.CUBOID].get('iou_3d_mean') if base_sim else None, 3)} |",
            f"| **Recall @ IoU 3D ≥ 0.25 / 0.50** | {_fmt(nusc.get('recall_iou3d_025'), 3)} / {_fmt(nusc.get('recall_iou3d_050'), 3)} | "
            f"{_delta(nusc.get('recall_iou3d_050'), base_nusc.get('recall_iou3d_050') if base_nusc else None, 3)} | "
            f"{_fmt(sim_c.get('recall_iou3d_025'), 3)} / {_fmt(sim_c.get('recall_iou3d_050'), 3)} | "
            f"{_delta(sim_c.get('recall_iou3d_050'), base_sim[gl.CUBOID].get('recall_iou3d_050') if base_sim else None, 3)} |",
            f"| **Sai số orientation Yaw (mean)** | {_fmt(nusc.get('yaw_err_mean_deg'), 2, '°')} (mAOE {_fmt(nusc.get('mAOE_deg'), 1, '°')}) | "
            f"{_delta(nusc.get('yaw_err_mean_deg'), base_nusc.get('yaw_err_mean_deg') if base_nusc else None, 2, '°')} | "
            f"{_fmt(sim_h.get('heading_error_mean_deg'), 2, '°')} (lật {_fmt(100 * (sim_h.get('flipped_share') or 0.0), 1, '%')}) | "
            f"{_delta(sim_h.get('heading_error_mean_deg'), base_sim[gl.HEADING].get('heading_error_mean_deg') if base_sim else None, 2, '°')} |",
            f"| **Sai số trục Yaw (mod 180°, median)** | {_fmt(nusc.get('axial_yaw_err_median_deg'), 2, '°')} | "
            f"{_delta(nusc.get('axial_yaw_err_median_deg'), base_nusc.get('axial_yaw_err_median_deg') if base_nusc else None, 2, '°')} | "
            f"{_fmt(sim_h.get('axial_yaw_err_median_deg'), 2, '°')} | "
            f"{_delta(sim_h.get('axial_yaw_err_median_deg'), base_sim[gl.HEADING].get('axial_yaw_err_median_deg') if base_sim else None, 2, '°')} |",
            f"| **mAP / NDS_proxy** | {_fmt(nusc.get('mAP'), 4)} / {_fmt(nusc.get('NDS_proxy'), 4)} | "
            f"{_delta(nusc.get('NDS_proxy'), base_nusc.get('NDS_proxy') if base_nusc else None, 4)} | "
            f"mAP {_fmt(sim_t.get('mAP'), 4)} | "
            f"{_delta(sim_t.get('mAP'), base_sim[gl.TAXONOMY].get('mAP') if base_sim else None, 4)} |",
            f"| **Recall / Precision @ 2 m** | {_fmt(nusc.get('recall_2m'), 3)} / {_fmt(nusc.get('precision_2m'), 3)} | "
            f"{_delta(nusc.get('recall_2m'), base_nusc.get('recall_2m') if base_nusc else None, 3)} | "
            f"{_fmt(sim_t.get('recall'), 3)} / {_fmt(sim_t.get('precision'), 3)} | "
            f"{_delta(sim_t.get('recall'), base_sim[gl.TAXONOMY].get('recall') if base_sim else None, 3)} |",
        ]
    else:
        lines += [
            "| Chỉ số N1-01B | Bảng 1: Chuẩn nuScenes (10 cls, native) | Bảng 2: Mô phỏng VF trên nuScenes (8 cls) |",
            "| :--- | :---: | :---: |",
            f"| **IoU 3D (mean / median)** | {_fmt(nusc.get('iou_3d_mean'), 3)} / {_fmt(nusc.get('iou_3d_median'), 3)} | "
            f"{_fmt(sim_c.get('iou_3d_mean'), 3)} / {_fmt(sim_c.get('iou_3d_median'), 3)} |",
            f"| **Recall @ IoU 3D ≥ 0.25 / 0.50** | {_fmt(nusc.get('recall_iou3d_025'), 3)} / {_fmt(nusc.get('recall_iou3d_050'), 3)} | "
            f"{_fmt(sim_c.get('recall_iou3d_025'), 3)} / {_fmt(sim_c.get('recall_iou3d_050'), 3)} |",
            f"| **Sai số orientation Yaw (mean)** | {_fmt(nusc.get('yaw_err_mean_deg'), 2, '°')} (mAOE {_fmt(nusc.get('mAOE_deg'), 1, '°')}) | "
            f"{_fmt(sim_h.get('heading_error_mean_deg'), 2, '°')} (lật {_fmt(100 * (sim_h.get('flipped_share') or 0.0), 1, '%')}) |",
            f"| **Sai số trục Yaw (mod 180°, median)** | {_fmt(nusc.get('axial_yaw_err_median_deg'), 2, '°')} | "
            f"{_fmt(sim_h.get('axial_yaw_err_median_deg'), 2, '°')} |",
            f"| **mAP / NDS_proxy** | {_fmt(nusc.get('mAP'), 4)} / {_fmt(nusc.get('NDS_proxy'), 4)} | mAP {_fmt(sim_t.get('mAP'), 4)} |",
            f"| **Recall / Precision @ 2 m** | {_fmt(nusc.get('recall_2m'), 3)} / {_fmt(nusc.get('precision_2m'), 3)} | "
            f"{_fmt(sim_t.get('recall'), 3)} / {_fmt(sim_t.get('precision'), 3)} |",
        ]

    tb, tp = report.get("time_baseline_sec"), report.get("time_pilot_sec")
    if tb is not None or tp is not None:
        saving = f" (giảm {100.0 * (tb - tp) / tb:.1f}%)" if tb and tp and tb > 0 else ""
        lines.append(f"| **Thời gian / cuboid (CVAT)** | Baseline tay: {_fmt(tb, 1, ' s')} | Pilot: {_fmt(tp, 1, ' s')}{saving} |")
    else:
        lines.append("| **Thời gian / cuboid (CVAT)** | *Đo thực nghiệm trên task CVAT (`--time-baseline-sec` / `--time-pilot-sec`)* | *—* |")

    lines += [
        "",
        "---",
        "",
        "## Bảng 1 — Chuẩn `nuScenes` thuần (10 class, tắt 4 luật riêng của guideline)",
        "",
        f"mAP **{_fmt(nusc['mAP'])}** · NDS_proxy **{_fmt(nusc['NDS_proxy'])}** · "
        f"IoU 3D **{_fmt(nusc['iou_3d_mean'], 3)}** (med {_fmt(nusc['iou_3d_median'], 3)}) · "
        f"mATE {_fmt(nusc['mATE'], 3, ' m')} · mASE {_fmt(nusc['mASE'], 3)} · "
        f"mAOE {_fmt(nusc['mAOE'], 3, ' rad')} ({_fmt(nusc['mAOE_deg'], 1, '°')}) · "
        f"TP {nusc['tp_2m']}/{nusc['gt_total']} (Pred {nusc['pred_total']})",
        "",
        "| Class | GT | Pred | TP@2m | Recall | Precision | AP | IoU 3D | R@IoU0.5 | ATE (m) | Yaw err (°) | Flip% |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls_name, row in nusc["per_class"].items():
        if row["gt_count"] == 0 and row["pred_count"] == 0:
            continue
        flip = row.get("flip")
        flip_s = "—" if not flip or flip.get("flip_rate") is None else f"{100.0 * flip['flip_rate']:.1f}%"
        lines.append(
            f"| `{cls_name}` | {row['gt_count']} | {row['pred_count']} | {row['tp_2m']} | "
            f"{_fmt(row['recall_2m'], 3)} | {_fmt(row['precision_2m'], 3)} | {_fmt(row['ap'], 3)} | "
            f"{_fmt(row.get('iou_3d_mean'), 3)} | {_fmt(row.get('recall_iou3d_050'), 3)} | "
            f"{_fmt(row['ate'], 3)} | {_fmt(row.get('yaw_err_deg'), 1)} | {flip_s} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Bảng 2 — Mô phỏng Guideline trên `nuScenes` (8 class — *không phải dữ liệu VF thật*)",
        "",
        f"mAP **{_fmt(sim_t['mAP'])}** · Recall **{_fmt(sim_t['recall'], 3)}** · Precision **{_fmt(sim_t['precision'], 3)}** · "
        f"IoU 3D **{_fmt(sim_c.get('iou_3d_mean'), 3)}** (med {_fmt(sim_c.get('iou_3d_median'), 3)}) · "
        f"Yaw err **{_fmt(sim_h.get('heading_error_mean_deg'), 2, '°')}** (lật {_fmt(100 * (sim_h.get('flipped_share') or 0.0), 1, '%')}) · "
        f"Size OK {_fmt(100 * (sim_c.get('size_within_tolerance') or 0.0), 1, '%')} · "
        f"Bottom ≤10 cm {_fmt(100 * (sim_c.get('bottom_within_10cm') or 0.0), 1, '%')} · "
        f"ID switches {sim_k['id_switches']} (MOTA {_fmt(sim_k.get('MOTA'), 3)}, IDF1 {_fmt(sim_k.get('IDF1'), 3)}, "
        f"{sim_k['gt_tracks']} track GT) · Tracks >5% {_fmt(100 * (sim_s.get('tracks_over_5pct') or 0.0), 1, '%')}",
        "",
        "| Class (Guideline 8 cls) | GT | AP | Recall | Precision | IoU 3D | Size within tol |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls_name, row in sim_t["per_class"].items():
        lines.append(
            f"| `{cls_name}` | {row['gt']} | {_fmt(row.get('AP'), 3)} | {_fmt(row.get('recall'), 3)} | "
            f"{_fmt(row.get('precision'), 3)} | {_fmt(row.get('iou_3d_mean'), 3)} | "
            f"{_fmt(row.get('size_within_tolerance'), 3)} |"
        )
    lines.append("")
    lines += _work_left_sections(sim, report.get("label_set"))
    return "\n".join(lines)


def _configs(config: Optional[Path]) -> tuple:
    """The pipeline settings of Table 1 and Table 2."""
    out = []
    for profile in ("nuscenes_native", "vf_guideline"):
        cfg = load_tuned_config(config, guideline_profile=profile) if config else load_tuned_config(guideline_profile=profile)
        te._load_priors_into_cfg(cfg, te.EVAL_DIR)
        out.append(cfg)
    return tuple(out)


class SceneRunner:
    """Runs both profiles on one scene. Each worker process keeps one, so models load once."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.ds = NuScenesMini(dataroot=args.dataroot, version=args.ds_version)
        self.cfg_nusc, self.cfg_vf = cfg_nusc, cfg_vf = _configs(args.config)
        shared_frontend = (
            cfg_nusc.use_mask_classes == cfg_vf.use_mask_classes
            and cfg_nusc.dense_large_length_classes == cfg_vf.dense_large_length_classes
            and cfg_nusc.enable_sparse_lidar_anchor == cfg_vf.enable_sparse_lidar_anchor
            and cfg_nusc.tracker_move_lookahead_frames == cfg_vf.tracker_move_lookahead_frames
            and cfg_nusc.conf_thresholds == cfg_vf.conf_thresholds
            and cfg_nusc.barrier_size_mode == cfg_vf.barrier_size_mode
            and cfg_nusc.enable_frustum_pointnet == cfg_vf.enable_frustum_pointnet
            and cfg_nusc.frustum_pointnet_mode == cfg_vf.frustum_pointnet_mode
            and cfg_nusc.frustum_pointnet_classes == cfg_vf.frustum_pointnet_classes
            and cfg_nusc.frustum_pointnet_min_iou == cfg_vf.frustum_pointnet_min_iou
            and cfg_nusc.frustum_pointnet_min_pts == cfg_vf.frustum_pointnet_min_pts
            and cfg_nusc.frustum_pointnet_iou_blend == cfg_vf.frustum_pointnet_iou_blend
            and cfg_nusc.frustum_pointnet_box_expand == cfg_vf.frustum_pointnet_box_expand
            and cfg_nusc.frustum_pointnet_use_mask == cfg_vf.frustum_pointnet_use_mask
            and cfg_nusc.frustum_pointnet_ego_heading_classes == cfg_vf.frustum_pointnet_ego_heading_classes
            and cfg_nusc.frustum_pointnet_max_pts == cfg_vf.frustum_pointnet_max_pts
        )
        self.shared_frontend = shared_frontend
        self.pipeline_nusc = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_nusc)
        self.pipeline_vf = self.pipeline_nusc if shared_frontend else NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_vf)

    def run(self, sname: str, first_index: int) -> Dict[str, Any]:
        """Predictions of one scene; frame numbers start at ``first_index`` so that they stay unique in the split."""
        ds, cfg_nusc, cfg_vf = self.ds, self.cfg_nusc, self.cfg_vf
        ts = time.perf_counter()
        pre = te._preload_cached_samples(
            ds, ds.scene_sample_tokens(sname), self.args.cache_dir,
            cache_version=self.args.cache_version, cache_only=self.args.cache_only,
        )
        items = [(first_index + f, tok, smp, dets) for f, tok, smp, dets, _gts in pre]
        seq_input = [(f, s.points, s.calib, d) for f, _t, s, d in items]
        raw_seq_nusc = self.pipeline_nusc.process_sequence(seq_input, global_confidence_floor=0.0)
        # Branch 1: official nuScenes native profile (10 classes, upright boxes, no VF-only filters).
        seq_native = te.postprocess_scene(
            ds, cfg_nusc, items, copy.deepcopy(raw_seq_nusc) if self.shared_frontend else raw_seq_nusc,
            nuscenes_native=True,
        )
        native_kept, _, _ = drop_low_score_tracks(
            seq_native, cfg_nusc.label_min_track_score, calibrated=cfg_nusc.enable_track_conf_calibration
        )
        # Branch 2: simulated VF guideline profile on nuScenes (8 classes).
        raw_seq_vf = (
            raw_seq_nusc
            if self.shared_frontend
            else self.pipeline_vf.process_sequence(seq_input, global_confidence_floor=0.0)
        )
        seq_guideline = te.postprocess_scene(ds, cfg_vf, items, raw_seq_vf, nuscenes_native=False)
        guideline_kept, _, _ = drop_low_score_tracks(
            seq_guideline, cfg_vf.label_min_track_score, calibrated=cfg_vf.enable_track_conf_calibration
        )
        return {
            "scene": sname,
            "first_index": first_index,
            "seconds": time.perf_counter() - ts,
            "preds": {tok: te._preds_to_eval_dicts(seq_native.get(f, [])) for f, tok, _s, _d in items},
            "kept": {tok: te._preds_to_eval_dicts(native_kept.get(f, [])) for f, tok, _s, _d in items},
            "guideline": seq_guideline,
            "guideline_kept": guideline_kept,
        }


_RUNNER: Optional[SceneRunner] = None


def _run_scene(args: argparse.Namespace, sname: str, first_index: int) -> Dict[str, Any]:
    """One scene, read from ``--work-dir`` when an interrupted run already finished it."""
    global _RUNNER
    saved = args.work_dir / f"{sname}.pkl" if args.work_dir else None
    if saved is not None and saved.is_file():
        out = pickle.loads(saved.read_bytes())
        if out["first_index"] == first_index:
            return out
    if _RUNNER is None or _RUNNER.args != args:
        _RUNNER = SceneRunner(args)
    out = _RUNNER.run(sname, first_index)
    if saved is not None:
        tmp = saved.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
        tmp.replace(saved)
    return out


def _check_work_dir(args: argparse.Namespace, cfgs: tuple) -> None:
    """Refuse to mix scenes of two configurations in one ``--work-dir``."""
    args.work_dir.mkdir(parents=True, exist_ok=True)
    key = json.dumps([repr(c) for c in cfgs] + [str(args.cache_dir), str(args.dataroot)])
    mark = args.work_dir / "config.json"
    if mark.is_file() and mark.read_text(encoding="utf-8") != key:
        raise SystemExit(f"{args.work_dir} holds scenes of another configuration; pick a new --work-dir.")
    mark.write_text(key, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate dual N1-01B evaluation report (official nuScenes + simulated guideline).")
    ap.add_argument("--split", default="mini_val", choices=["mini_val", "mini_train", "all"])
    ap.add_argument("--label", default="Current Pipeline")
    ap.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    ap.add_argument("--ds-version", default="v1.0-mini", help="metadata folder under --dataroot")
    ap.add_argument("--scenes-file", type=Path, default=None, help="score these scenes instead of --split")
    ap.add_argument("--split-name", default=None, help="name of the --scenes-file set, as written in the report")
    ap.add_argument("--gt-dir", type=Path, default=gge.GT_DIR, help="guideline GT of the scenes")
    ap.add_argument("--jobs", type=int, default=1, help="scenes scored at the same time")
    ap.add_argument("--work-dir", type=Path, default=None, help="keep finished scenes here, to resume an interrupted run")
    ap.add_argument("--cache-dir", type=Path, default=te.CACHE_DIR)
    ap.add_argument("--cache-version", default=None)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None, help="optional baseline .json produced by this script")
    ap.add_argument("--out", type=Path, default=None, help="output path prefix (writes <out>.json and <out>.md)")
    ap.add_argument(
        "--det2d-source",
        default="YOLO26x-seg 1280 (10 class, train trên nuImages, đã loại các chuyến xe của nuScenes-mini)",
        help="where the 2D boxes in --cache-dir come from, as written in the report",
    )
    ap.add_argument("--time-baseline-sec", type=float, default=None, help="measured manual sec/cuboid on CVAT")
    ap.add_argument("--time-pilot-sec", type=float, default=None, help="measured pilot sec/cuboid on CVAT")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = NuScenesMini(dataroot=args.dataroot, version=args.ds_version)
    gt_by_token = gge.load_gt_by_token(args.gt_dir)
    if not gt_by_token:
        raise SystemExit("No guideline GT found. Run: .venv/bin/python scripts/guideline_gt_eval.py --stage convert")

    cfg_nusc, cfg_vf = _configs(args.config)
    if args.work_dir:
        _check_work_dir(args, (cfg_nusc, cfg_vf))
    names = args.scenes_file.read_text(encoding="utf-8").split() if args.scenes_file else []
    if not names:
        for tok in ds.split_sample_tokens(args.split):
            name = ds.sample_meta(tok)["scene_name"]
            if name not in names:
                names.append(name)
    tokens_of = {n: ds.scene_sample_tokens(n) for n in names}
    missing = [tok for toks in tokens_of.values() for tok in toks if tok not in gt_by_token]
    if missing:
        raise SystemExit(f"No guideline GT for {len(missing)} samples in {args.gt_dir}; run guideline_gt_eval.py --stage convert.")
    jobs, start = [], 0
    for n in names:
        jobs.append((n, start))
        start += len(tokens_of[n])

    gts_nusc: Dict[str, List[Dict[str, Any]]] = {}
    preds_nusc: Dict[str, List[Dict[str, Any]]] = {}
    ordered_preds: Dict[int, List[Dict[str, Any]]] = {}
    ordered_calibs: Dict[int, Any] = {}
    g_score = GuidelineScore()
    # The same boxes without the low-score tracks, i.e. what the adapter writes to CVAT.
    kept_nusc: Dict[str, List[Dict[str, Any]]] = {}
    g_kept = GuidelineScore()

    pool = ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) if args.jobs > 1 else None
    if pool is not None:
        futures = [pool.submit(_run_scene, args, n, first) for n, first in jobs]
        results = (f.result() for f in futures)
    else:
        results = (_run_scene(args, n, first) for n, first in jobs)
    for done, out in enumerate(results, start=1):
        sname, first = out["scene"], out["first_index"]
        frames = {first + k: tok for k, tok in enumerate(tokens_of[sname])}
        smps = {f: ds.load_sample(tok, load_images=False) for f, tok in frames.items()}
        for f, tok in frames.items():
            gts_nusc[tok] = ds.load_gt(tok)
            preds_nusc[tok] = ordered_preds[f] = out["preds"][tok]
            kept_nusc[tok] = out["kept"][tok]
            ordered_calibs[f] = smps[f].calib
        extra = {
            "points_by_frame": {f: s.points for f, s in smps.items()},
            "condition": scene_condition(str(ds.scenes_by_name[sname].get("description") or "")),
            "poses_by_frame": {f: s.calib.T_lidar_to_global for f, s in smps.items()},
        }
        scene_gt = {f: gt_by_token[tok] for f, tok in frames.items()}
        g_score.add_scene(sname, out["guideline"], scene_gt, **extra)
        g_kept.add_scene(sname, out["guideline_kept"], scene_gt, **extra)
        print(f"[eval] {done}/{len(jobs)} {sname}: {len(frames)} frames ({out['seconds']:.1f}s)", flush=True)
    if pool is not None:
        pool.shutdown()

    nusc_metrics = evaluate_nuscenes(preds_nusc, gts_nusc)
    nusc_metrics["temporal_and_overlap"] = evaluate_temporal_and_overlap(ordered_preds, ordered_calibs)
    sim_metrics = g_score.report()

    report: Dict[str, Any] = {
        "label": args.label,
        "split": (args.split_name or args.scenes_file.stem) if args.scenes_file else args.split,
        "cache_dir": str(args.cache_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "time_baseline_sec": args.time_baseline_sec,
        "time_pilot_sec": args.time_pilot_sec,
        "nuscenes_native": nusc_metrics,
        "guideline_simulated": sim_metrics,
        "det2d_source": args.det2d_source,
    }
    if args.split != "mini_val" and not args.scenes_file:
        clean = "clean_1212" in str(cfg_nusc.frustum_pointnet_weights)
        if cfg_nusc.enable_frustum_pointnet:
            report["overlap_note"] = TUNED_NOTE if clean else OVERLAP_NOTE
    if any(cfg_nusc.label_min_track_score.values()) or any(cfg_vf.label_min_track_score.values()):
        report["label_set"] = {
            "nuscenes_native": evaluate_nuscenes(kept_nusc, gts_nusc),
            "guideline_simulated": g_kept.report(),
            "nuscenes_full_per_class": nusc_metrics["per_class"],
        }
    baseline = json.loads(args.compare.read_text(encoding="utf-8")) if args.compare and args.compare.is_file() else None
    md = render_report_markdown(report, baseline=baseline)

    out_prefix = args.out or (te.EVAL_DIR / f"n1_01b_report_{args.split}")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = out_prefix.with_suffix(".json")
    md_path = out_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"Saved: {json_path} & {md_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
