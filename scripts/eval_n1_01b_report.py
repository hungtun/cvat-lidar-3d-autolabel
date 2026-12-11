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
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import guideline_gt_eval as gge  # noqa: E402
import nuscenes_tune_eval as te  # noqa: E402

from app.modules.lidar_3d import guideline as gl  # noqa: E402
from app.modules.lidar_3d.guideline_eval import GuidelineScore  # noqa: E402
from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_eval import evaluate_nuscenes, evaluate_temporal_and_overlap  # noqa: E402
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config  # noqa: E402


def _fmt(v: Any, digits: int = 4, suffix: str = "") -> str:
    if v is None:
        return "—"
    return f"{float(v):.{digits}f}{suffix}"


def _delta(cur: Any, base: Any, digits: int = 4, suffix: str = "") -> str:
    if cur is None or base is None:
        return "—"
    d = float(cur) - float(base)
    return f"{d:+.{digits}f}{suffix}"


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
        f"ID switches {sim_k['id_switches']} · Tracks >5% {_fmt(100 * (sim_s.get('tracks_over_5pct') or 0.0), 1, '%')}",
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
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate dual N1-01B evaluation report (official nuScenes + simulated guideline).")
    ap.add_argument("--split", default="mini_val", choices=["mini_val", "mini_train", "all"])
    ap.add_argument("--label", default="Current Pipeline")
    ap.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    ap.add_argument("--cache-dir", type=Path, default=te.CACHE_DIR)
    ap.add_argument("--cache-version", default=None)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None, help="optional baseline .json produced by this script")
    ap.add_argument("--out", type=Path, default=None, help="output path prefix (writes <out>.json and <out>.md)")
    ap.add_argument("--time-baseline-sec", type=float, default=None, help="measured manual sec/cuboid on CVAT")
    ap.add_argument("--time-pilot-sec", type=float, default=None, help="measured pilot sec/cuboid on CVAT")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = NuScenesMini(dataroot=args.dataroot, version="v1.0-mini")
    gt_by_token = gge.load_gt_by_token()
    if not gt_by_token:
        raise SystemExit("No guideline GT found. Run: .venv/bin/python scripts/guideline_gt_eval.py --stage convert")

    cfg_nusc = (
        load_tuned_config(args.config, guideline_profile="nuscenes_native")
        if args.config is not None
        else load_tuned_config(guideline_profile="nuscenes_native")
    )
    cfg_vf = (
        load_tuned_config(args.config, guideline_profile="vf_guideline")
        if args.config is not None
        else load_tuned_config(guideline_profile="vf_guideline")
    )
    te._load_priors_into_cfg(cfg_nusc, te.EVAL_DIR)
    te._load_priors_into_cfg(cfg_vf, te.EVAL_DIR)
    tokens = ds.split_sample_tokens(args.split)
    pre = te._preload_cached_samples(
        ds,
        tokens,
        args.cache_dir,
        cache_version=args.cache_version,
        cache_only=args.cache_only,
    )

    scenes: Dict[str, list] = {}
    gts_nusc: Dict[str, List[Dict[str, Any]]] = {}
    for fidx, tok, smp, dets, gts in pre:
        scenes.setdefault(smp.scene_name, []).append((fidx, tok, smp, dets))
        gts_nusc[tok] = gts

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
    pipeline_nusc = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_nusc)
    pipeline_vf = pipeline_nusc if shared_frontend else NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg_vf)
    preds_nusc: Dict[str, List[Dict[str, Any]]] = {}
    ordered_preds: Dict[int, List[Dict[str, Any]]] = {}
    ordered_calibs: Dict[int, Any] = {}
    g_score = GuidelineScore()

    for sname, items in scenes.items():
        ts = time.perf_counter()
        seq_input = [(f, s.points, s.calib, d) for f, _t, s, d in items]
        raw_seq_nusc = pipeline_nusc.process_sequence(seq_input, global_confidence_floor=0.0)
        # Branch 1: official nuScenes native profile (10 classes, upright boxes, no VF-only filters).
        seq_native = te.postprocess_scene(
            ds, cfg_nusc, items, copy.deepcopy(raw_seq_nusc) if shared_frontend else raw_seq_nusc, nuscenes_native=True
        )
        for fidx, tok, smp, _dets in items:
            p_dicts = te._preds_to_eval_dicts(seq_native.get(fidx, []))
            preds_nusc[tok] = p_dicts
            ordered_preds[fidx] = p_dicts
            ordered_calibs[fidx] = smp.calib

        # Branch 2: simulated VF guideline profile on nuScenes (8 classes).
        raw_seq_vf = (
            raw_seq_nusc
            if shared_frontend
            else pipeline_vf.process_sequence(seq_input, global_confidence_floor=0.0)
        )
        seq_guideline = te.postprocess_scene(ds, cfg_vf, items, raw_seq_vf, nuscenes_native=False)
        g_score.add_scene(sname, seq_guideline, {f: gt_by_token[tok] for f, tok, _s, _d in items})
        print(f"[eval] {sname}: {len(items)} frames ({time.perf_counter() - ts:.1f}s)", flush=True)

    nusc_metrics = evaluate_nuscenes(preds_nusc, gts_nusc)
    nusc_metrics["temporal_and_overlap"] = evaluate_temporal_and_overlap(ordered_preds, ordered_calibs)
    sim_metrics = g_score.report()

    report: Dict[str, Any] = {
        "label": args.label,
        "split": args.split,
        "cache_dir": str(args.cache_dir),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "time_baseline_sec": args.time_baseline_sec,
        "time_pilot_sec": args.time_pilot_sec,
        "nuscenes_native": nusc_metrics,
        "guideline_simulated": sim_metrics,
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
