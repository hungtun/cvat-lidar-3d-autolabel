#!/usr/bin/env python3
"""Offline nuScenes GT prior extraction, 2D detection caching, tuning, and evaluation.

Strictly separates train/val splits:
- ``priors`` & ``tune`` run ONLY on ``mini_train`` (8 scenes).
- ``eval`` reports held-out ``mini_val`` (``scene-0103``, ``scene-0916``)
  plus ``scene-0061`` (first 10 frames matching CVAT Task #56).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_OFFLINE", "True")
os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from app.modules.lidar_3d.nuscenes_dataset import (
    MINI_TRAIN_SCENES,
    MINI_VAL_SCENES,
    NuScenesMini,
)
from app.modules.lidar_3d.nuscenes_detector2d import NuScenesDetector2D, resolve_nuscenes_2d_weights
from app.modules.lidar_3d.nuscenes_eval import (
    CLASS_RANGE_M,
    evaluate_nuscenes,
    evaluate_temporal_and_overlap,
    format_eval_table,
)
from app.modules.lidar_3d.nuscenes_pipeline import (
    DEFAULT_CLASS_PRIORS,
    TUNED_CONFIG_PATH,
    NuScenesFrustumPipeline,
    NuScenesPipelineConfig,
    load_tuned_config,
)
from app.modules.lidar_3d.nuscenes_tracker import NuScenesGlobalTracker, apply_strict_non_overlap_nms
from app.modules.lidar_3d.nuscenes_profile import (
    NUSC_DET_CLASSES,
    parse_nuscenes_pcd_header,
)
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.sequence_postprocess import (
    DEFAULT_TRACK_MIN_MEAN_CONF,
    SequenceCleanupConfig,
    absorb_riders,
    calibrate_track_confidence,
    clean_barrier_tracks,
    postprocess_sequence,
    shift_boxes_radially,
)
from app.modules.lidar_3d.barrier_kind import drop_fence_barriers, get_classifier
from app.modules.lidar_3d.heading_camera import (
    cached_image_getter,
    make_camera_vote,
    resolve_camera_heading_voter,
)
from app.modules.lidar_3d.joint_track_refiner import (
    joint_refiner_config_from_pipeline,
    refine_tracks_jointly,
)
from app.modules.lidar_3d.track_ground import fit_ground_sequence
from app.modules.lidar_3d.track_occlusion import OcclusionConfig, apply_occlusion_rule, stitch_track_pieces
from app.modules.lidar_3d.size_floor import floor_box_sizes
from app.modules.lidar_3d.static_fill import ShapeHeadingConfig, fill_static_tracks, orient_standing_tracks, thin_points

EVAL_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "eval"
CACHE_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "cache" / "det2d"


def _cuboid_pts_to_box7(pts: List[float]) -> List[float]:
    arr = np.asarray(pts[:16], dtype=np.float64)
    return [float(arr[0]), float(arr[1]), float(arr[2]), float(arr[6]), float(arr[7]), float(arr[8]), float(arr[5])]


_LEGACY_CLS_MAP: Dict[str, str] = {
    "car": "car",
    "van": "car",
    "automobile": "car",
    "truck": "truck",
    "bus": "bus",
    "trailer": "trailer",
    "construction_vehicle": "construction_vehicle",
    "pedestrian": "pedestrian",
    "person": "pedestrian",
    "cyclist": "bicycle",
    "bicycle": "bicycle",
    "motorcycle": "motorcycle",
    "traffic_cone": "traffic_cone",
    "barrier": "barrier",
}


def _normalize_eval_cls(raw: str) -> str:
    low = str(raw).strip().lower()
    if "." in low:
        low = low.split(".")[-1]
    return _LEGACY_CLS_MAP.get(low, low)


def _preds_to_eval_dicts(preds: List[CuboidPrediction3D]) -> List[Dict[str, Any]]:
    return [
        {
            "category": _normalize_eval_cls(p.cls_type),
            "confidence": float(p.confidence),
            "box": _cuboid_pts_to_box7(p.cuboid_points),
            "track_id": int(p.track_id),
        }
        for p in preds
    ]


def stage_priors(ds: NuScenesMini, out_dir: Path) -> Dict[str, Any]:
    """Compute true nuScenes GT size priors strictly on ``mini_train``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens = ds.split_sample_tokens("mini_train")
    dims_by_cls: Dict[str, List[List[float]]] = {c: [] for c in NUSC_DET_CLASSES}
    pts_by_cls: Dict[str, List[int]] = {c: [] for c in NUSC_DET_CLASSES}

    for tok in tokens:
        for gt in ds.load_gt(tok):
            cls_name = gt["category"]
            box = gt["box"]
            r = (box[0] ** 2 + box[1] ** 2) ** 0.5
            n_pts = int(gt.get("num_lidar_pts", 0)) + int(gt.get("num_radar_pts", 0))
            if r > CLASS_RANGE_M.get(cls_name, 50.0) or n_pts < 1:
                continue
            dims_by_cls[cls_name].append([float(box[3]), float(box[4]), float(box[5])])
            pts_by_cls[cls_name].append(int(gt.get("num_lidar_pts", 0)))

    summary: Dict[str, Any] = {}
    print(f"=== mini_train GT Size Priors ({len(tokens)} frames) ===")
    print(f"{'Class':<22} {'N':>5} {'Med[l,w,h]':<22} {'P10[l,w,h]':<22} {'P90[l,w,h]':<22} {'MedPts':>6}")
    print("-" * 104)
    for cls_name in NUSC_DET_CLASSES:
        arr = np.asarray(dims_by_cls[cls_name], dtype=np.float64)
        if len(arr) == 0:
            summary[cls_name] = {
                "count": 0,
                "median_lwh": list(DEFAULT_CLASS_PRIORS[cls_name]),
            }
            print(f"{cls_name:<22} {0:5d} {'n/a':<22}")
            continue
        med = np.median(arr, axis=0)
        p10 = np.percentile(arr, 10, axis=0)
        p90 = np.percentile(arr, 90, axis=0)
        med_pts = int(np.median(pts_by_cls[cls_name]))
        summary[cls_name] = {
            "count": int(len(arr)),
            "median_lwh": [round(float(v), 3) for v in med],
            "p10_lwh": [round(float(v), 3) for v in p10],
            "p90_lwh": [round(float(v), 3) for v in p90],
            "median_lidar_pts": med_pts,
        }
        print(
            f"{cls_name:<22} {len(arr):5d} "
            f"[{med[0]:4.2f},{med[1]:4.2f},{med[2]:4.2f}]     "
            f"[{p10[0]:4.2f},{p10[1]:4.2f},{p10[2]:4.2f}]     "
            f"[{p90[0]:4.2f},{p90[1]:4.2f},{p90[2]:4.2f}]     {med_pts:6d}"
        )

    out_path = out_dir / "mini_train_priors.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved priors -> {out_path}")
    return summary


def stage_cache(
    ds: NuScenesMini,
    cache_dir: Path,
    split: str = "all",
    max_samples_per_scene: Optional[int] = None,
) -> None:
    """Pre-compute & cache multi-model Det2D outputs for offline tuning."""
    tokens = ds.split_sample_tokens(split, max_samples_per_scene=max_samples_per_scene)
    detector = NuScenesDetector2D(PROJECT_ROOT)
    cache_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    n_computed = 0
    for idx, tok in enumerate(tokens, start=1):
        img_paths = ds.image_paths(tok)
        # A cache written by another detector version (e.g. before the nuImages weights) does not count.
        all_cached = all(detector.has_cache(cache_dir / f"{tok}_{cam}.pkl") for cam in img_paths)
        if all_cached:
            if idx % 50 == 0 or idx == len(tokens):
                print(f"[cache] {idx}/{len(tokens)} (cached)", flush=True)
            continue
        smp = ds.load_sample(tok, load_images=True)
        detector.detect_sample(tok, smp.images, cache_dir=cache_dir)
        n_computed += 1
        elapsed = time.time() - t_start
        rate = elapsed / max(1, n_computed)
        rem_imgs = len(tokens) - idx
        if idx == 1 or idx % 10 == 0 or idx == len(tokens):
            print(
                f"[cache] {idx}/{len(tokens)} (ran={n_computed}, avg={rate:.2f}s/sample, "
                f"est_rem={rem_imgs * rate / 60:.1f}m)",
                flush=True,
            )


def _make_cache_detector(cache_dir: Path, cache_version: Optional[str] = None) -> NuScenesDetector2D:
    """Create a ``NuScenesDetector2D`` whose ``cache_version`` matches ``cache_manifest.json`` when present.

    Prevents evaluating an isolated remote/Colab cache directory from silently seeing a version mismatch
    and overwriting it with legacy local YOLOv8s detections.
    """
    det = NuScenesDetector2D(PROJECT_ROOT)
    if cache_version:
        det.cache_version = str(cache_version)
        return det
    manifest_path = Path(cache_dir) / "cache_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ver = str(manifest.get("version") or "").strip()
            if ver:
                det.cache_version = ver
                print(f"[cache] Using version from {manifest_path.name}: {ver}", flush=True)
        except Exception as exc:
            print(f"[cache] WARNING: failed reading {manifest_path}: {exc}", flush=True)
    return det


def _evaluate_pipeline_tokens(
    ds: NuScenesMini,
    tokens: List[str],
    cfg: NuScenesPipelineConfig,
    cache_dir: Path,
    detector: Optional[NuScenesDetector2D] = None,
    postprocess: bool = True,
    cache_only: bool = False,
    nuscenes_native: bool = False,
) -> Dict[str, Any]:
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
    det = detector or _make_cache_detector(cache_dir)
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    calibs_ordered: List[Tuple[str, Any]] = []

    scenes_grouped: List[Tuple[str, List[Tuple[int, str, Any, Dict[str, Any]]]]] = []
    cur_scene: Optional[str] = None
    cur_list: List[Tuple[int, str, Any, Dict[str, Any]]] = []

    for fidx, tok in enumerate(tokens):
        img_paths = ds.image_paths(tok)
        # A cache written by another detector version (e.g. before the nuImages weights) does not count.
        missing = [cam for cam in img_paths if not det.has_cache(cache_dir / f"{tok}_{cam}.pkl")]
        if cache_only and missing:
            raise FileNotFoundError(
                f"--cache-only set, missing/version-mismatched cache in {cache_dir} for {tok} cams={missing} "
                f"(expected version={det.cache_version!r})."
            )
        all_cached = not missing
        smp = ds.load_sample(tok, load_images=(not all_cached))
        dets_by_cam = det.detect_sample(
            tok, smp.images, cache_dir=cache_dir, cameras=list(img_paths.keys())
        )
        gts_by_frame[tok] = ds.load_gt(tok)
        calibs_ordered.append((tok, smp.calib))

        if smp.scene_name != cur_scene:
            if cur_list:
                scenes_grouped.append((str(cur_scene), cur_list))
            cur_scene = smp.scene_name
            cur_list = []
        cur_list.append((fidx, tok, smp, dets_by_cam))
    if cur_list:
        scenes_grouped.append((str(cur_scene), cur_list))

    ordered_preds: Dict[int, List[Dict[str, Any]]] = {}
    ordered_calibs: Dict[int, Any] = {}
    tok_by_idx: Dict[int, str] = {}
    for _sname, items in scenes_grouped:
        seq_input = [(fidx, smp.points, smp.calib, dets) for fidx, _tok, smp, dets in items]
        seq_out = pipeline.process_sequence(seq_input, global_confidence_floor=0.0)
        if postprocess:
            seq_out = postprocess_scene(ds, cfg, items, seq_out, nuscenes_native=nuscenes_native)
        for fidx, tok, smp, _dets in items:
            p_dicts = _preds_to_eval_dicts(seq_out.get(fidx, []))
            preds_by_frame[tok] = p_dicts
            ordered_preds[fidx] = p_dicts
            ordered_calibs[fidx] = smp.calib
            tok_by_idx[fidx] = tok

    metrics = evaluate_nuscenes(preds_by_frame, gts_by_frame)
    metrics["temporal_and_overlap"] = evaluate_temporal_and_overlap(ordered_preds, ordered_calibs)
    return metrics


def postprocess_scene(
    ds: NuScenesMini,
    cfg: NuScenesPipelineConfig,
    items: List[Tuple[int, str, Any, Dict[str, Any]]],
    seq_out: Dict[int, List[CuboidPrediction3D]],
    *,
    nuscenes_native: bool = False,
) -> Dict[int, List[CuboidPrediction3D]]:
    """The clean-up the CVAT adapter runs on a scene's tracked boxes before writing the prelabels, in its order.

    ``items`` are the scene's ``(frame, sample token, sample, 2D detections)``.

    When ``nuscenes_native=True``, skips the 4 guideline-only rules that conflict with official nuScenes GT
    (``drop_fence_barriers``, ``absorb_riders``, ``apply_occlusion_rule`` zero-point interpolation, and
    ``fit_ground_sequence`` sloped pitch/roll) while keeping tracking cleanup, static fill, and heading votes.
    """
    # Same clean-up the CVAT adapter runs before writing the prelabels.
    cleanup_cfg = SequenceCleanupConfig(
        track_min_mean_conf={
            **DEFAULT_TRACK_MIN_MEAN_CONF,
            **(getattr(cfg, "track_min_mean_conf", None) or {}),
        }
    )
    seq_out = postprocess_sequence(
        seq_out,
        config=cleanup_cfg,
        asymmetric_overlaps=bool(getattr(cfg, "asymmetric_overlap_resolution", False)),
    )
    if not nuscenes_native and cfg.barrier_fence_margin > 0.0:
        clip_weights = resolve_nuscenes_2d_weights(PROJECT_ROOT).get("clip")
        if clip_weights is not None:
            tok_of_f = {fidx: tok for fidx, tok, _smp, _dets in items}
            seq_out, _n_fences = drop_fence_barriers(
                seq_out,
                {fidx: smp.calib for fidx, _tok, smp, _dets in items},
                cached_image_getter(lambda f, cam: ds.image_paths(tok_of_f[f]).get(cam)),
                get_classifier(str(clip_weights)),
                fence_margin=cfg.barrier_fence_margin,
            )
    if cfg.static_fill_classes:
        seq_out, _n_filled = fill_static_tracks(
            seq_out,
            {fidx: smp.points for fidx, _tok, smp, _dets in items},
            {fidx: smp.calib.T_lidar_to_global for fidx, _tok, smp, _dets in items},
            cfg.static_fill_classes,
        )
    rider_margin = float(getattr(cfg, "rider_absorb_margin_m", -1.0))
    if rider_margin > -1.0:
        seq_out = absorb_riders(seq_out, margin_m=rider_margin)
    seq_out = clean_barrier_tracks(
        seq_out,
        dup_dist_m=cfg.barrier_dup_dist_m,
        dup_heading_deg=cfg.barrier_dup_heading_deg,
        full_conf_frames=cfg.barrier_full_conf_frames,
    )
    camera_vote = None
    heading_voter = (
        resolve_camera_heading_voter(
            PROJECT_ROOT,
            backend=cfg.camera_heading_backend,
            explicit_weights=cfg.camera_heading_weights or None,
        )
        if cfg.camera_heading_classes
        else None
    )
    if heading_voter is not None:
        tok_of = {fidx: tok for fidx, tok, _smp, _dets in items}
        camera_vote = make_camera_vote(
            heading_voter,
            {fidx: smp.calib for fidx, _tok, smp, _dets in items},
            cached_image_getter(lambda f, cam: ds.image_paths(tok_of[f]).get(cam)),
        )
    if cfg.shape_heading_classes or camera_vote is not None:
        seq_out, _n_turned = orient_standing_tracks(
            seq_out,
            {fidx: smp.points for fidx, _tok, smp, _dets in items},
            {fidx: smp.calib.T_lidar_to_global for fidx, _tok, smp, _dets in items},
            cfg.shape_heading_classes,
            ShapeHeadingConfig(
                min_diff_m=cfg.shape_heading_min_diff_m,
                camera_margin=cfg.camera_heading_margin,
                camera_weighted=cfg.camera_heading_weighted,
                max_spread_m=cfg.heading_standing_spread_m,
                spread_quantile=cfg.heading_standing_quantile,
            ),
            camera_classes=cfg.camera_heading_classes,
            camera_vote=camera_vote,
        )
    if bool(getattr(cfg, "enable_joint_track_refiner", False)):
        jr_cfg = joint_refiner_config_from_pipeline(cfg)
        seq_out, _jr_stats = refine_tracks_jointly(
            seq_out,
            {fidx: smp.points for fidx, _tok, smp, _dets in items},
            {fidx: smp.calib.T_lidar_to_global for fidx, _tok, smp, _dets in items},
            cfg.class_priors,
            cfg.size_bounds,
            cfg=jr_cfg,
            frame_times_s={
                fidx: (float(smp.calib.timestamp) * 1e-6 if smp.calib.timestamp > 0 else 0.5 * idx)
                for idx, (fidx, _tok, smp, _dets) in enumerate(items)
            },
        )
    if not nuscenes_native and cfg.occlusion_rule:
        occ_cfg = OcclusionConfig(
            max_occluded_frames=cfg.max_occluded_frames,
            rescue_classes=tuple(cfg.stitch_rescue_classes),
            use_hermite=bool(getattr(cfg, "enable_hermite_interp", False)),
        )
        poses_g = {fidx: smp.calib.T_lidar_to_global for fidx, _tok, smp, _dets in items}
        seq_out, _n_joined = stitch_track_pieces(seq_out, poses_g, cfg=occ_cfg)
        seq_out, _n_occ, _n_split = apply_occlusion_rule(
            seq_out, poses_g, {fidx: thin_points(smp.points) for fidx, _tok, smp, _dets in items}, cfg=occ_cfg
        )
    grounded = bool(cfg.fit_ground)
    ground_tilt = bool(getattr(cfg, "fit_ground_tilt", True)) and (not nuscenes_native)
    if grounded:
        seq_out, _n_grounded = fit_ground_sequence(
            seq_out,
            {fidx: smp.points for fidx, _tok, smp, _dets in items},
            {fidx: smp.calib.T_lidar_to_global for fidx, _tok, smp, _dets in items},
            tilt=ground_tilt,
        )
    barrier_shift = float(getattr(cfg, "barrier_radial_shift_m", 0.0) or 0.0)
    if abs(barrier_shift) > 1e-6:
        seq_out = shift_boxes_radially(seq_out, {"barrier": barrier_shift})
    if cfg.size_floor_factors:
        seq_out, _n_grown = floor_box_sizes(
            seq_out,
            cfg.class_priors,
            cfg.size_floor_factors,
            centre_classes=() if grounded else cfg.size_floor_centre_classes,
            fixed_classes=cfg.prior_size_classes,
        )
    if bool(getattr(cfg, "enable_track_conf_calibration", False)):
        seq_out = calibrate_track_confidence(
            seq_out,
            mean_blend=float(getattr(cfg, "track_conf_mean_blend", 0.8)),
            len_full=int(getattr(cfg, "track_conf_len_full", 6)),
            len_power=float(getattr(cfg, "track_conf_len_power", 0.50)),
            interp_scale=float(getattr(cfg, "track_conf_interp_scale", 0.80)),
            zero_pts_scale=float(getattr(cfg, "track_conf_zero_pts_scale", 0.70)),
        )
    return seq_out


def _load_priors_into_cfg(cfg: NuScenesPipelineConfig, out_dir: Path) -> None:
    priors_path = out_dir / "mini_train_priors.json"
    if not priors_path.is_file():
        return
    data = json.loads(priors_path.read_text(encoding="utf-8"))
    for cls_name, info in data.items():
        if cls_name in cfg.class_priors and isinstance(info.get("median_lwh"), list):
            med = [float(v) for v in info["median_lwh"][:3]]
            cfg.class_priors[cls_name] = [round(v, 3) for v in med]


def _preload_cached_samples(
    ds: NuScenesMini,
    tokens: List[str],
    cache_dir: Path,
    *,
    cache_version: Optional[str] = None,
    cache_only: bool = False,
) -> List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]:
    det = _make_cache_detector(cache_dir, cache_version=cache_version)
    items = []
    for fidx, tok in enumerate(tokens):
        img_paths = ds.image_paths(tok)
        # A cache written by another detector version (e.g. before the nuImages weights) does not count.
        missing = [cam for cam in img_paths if not det.has_cache(cache_dir / f"{tok}_{cam}.pkl")]
        if cache_only and missing:
            raise FileNotFoundError(
                f"--cache-only set, missing/version-mismatched cache in {cache_dir} for {tok} cams={missing} "
                f"(expected version={det.cache_version!r})."
            )
        all_cached = not missing
        smp = ds.load_sample(tok, load_images=(not all_cached))
        dets_by_cam = det.detect_sample(
            tok, smp.images, cache_dir=cache_dir, cameras=list(img_paths.keys())
        )
        gts = ds.load_gt(tok)
        items.append((fidx, tok, smp, dets_by_cam, gts))
    return items


def _group_preloaded_scenes(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]
) -> List[List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]]:
    cur_scene: Optional[str] = None
    cur_items: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]] = []
    batches: List[List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]]] = []
    for item in preloaded:
        sname = item[2].scene_name
        if sname != cur_scene:
            if cur_items:
                batches.append(cur_items)
            cur_scene = sname
            cur_items = []
        cur_items.append(item)
    if cur_items:
        batches.append(cur_items)
    return batches


def _eval_preloaded(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]],
    cfg: NuScenesPipelineConfig,
) -> Dict[str, Any]:
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    for items in _group_preloaded_scenes(preloaded):
        seq_input = [(fidx, smp.points, smp.calib, dets) for fidx, _tok, smp, dets, _gts in items]
        seq_out = pipeline.process_sequence(seq_input, global_confidence_floor=0.0)
        for fidx, tok, _smp, _dets, gts in items:
            preds_by_frame[tok] = _preds_to_eval_dicts(seq_out.get(fidx, []))
            gts_by_frame[tok] = gts
    return evaluate_nuscenes(preds_by_frame, gts_by_frame)


def _extract_surrogate_batches(
    preloaded: List[Tuple[int, str, Any, Dict[str, Any], List[Dict[str, Any]]]],
    base_cfg: NuScenesPipelineConfig,
    floor_conf: float = 0.06,
) -> List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]]:
    low_cfg = copy.deepcopy(base_cfg)
    for k in list(low_cfg.conf_thresholds.keys()):
        low_cfg.conf_thresholds[k] = min(float(low_cfg.conf_thresholds[k]), floor_conf)
    low_cfg.monocular_min_conf = min(float(low_cfg.monocular_min_conf), 0.35)
    low_cfg.nms_bev_iou_same = max(float(low_cfg.nms_bev_iou_same), 0.30)
    low_cfg.nms_bev_ios_same = max(float(low_cfg.nms_bev_ios_same), 0.50)
    low_cfg.nms_bev_iou_cross = max(float(low_cfg.nms_bev_iou_cross), 0.30)
    low_cfg.nms_bev_ios_cross = max(float(low_cfg.nms_bev_ios_cross), 0.50)

    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=low_cfg)
    out_batches: List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]] = []
    for items in _group_preloaded_scenes(preloaded):
        batch = []
        for fidx, tok, smp, dets, gts in items:
            cands = pipeline.extract_frame_candidates(
                smp.points, smp.calib, dets, global_confidence_floor=0.0
            )
            batch.append((fidx, tok, smp.calib, cands, gts))
        out_batches.append(batch)
    return out_batches


def _eval_surrogate_batches(
    batches: List[List[Tuple[int, str, Any, List[Any], List[Dict[str, Any]]]]],
    cfg: NuScenesPipelineConfig,
) -> Dict[str, Any]:
    preds_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    gts_by_frame: Dict[str, List[Dict[str, Any]]] = {}
    tracker = NuScenesGlobalTracker(cfg)
    veh_set = {"car", "truck", "bus", "trailer", "construction_vehicle"}

    for items in batches:
        seq_records = []
        for fidx, tok, calib, cands, gts in items:
            filtered = []
            for c in cands:
                thr = float(cfg.conf_thresholds.get(c.cls_type, 0.20))
                if c.score2d < thr:
                    continue
                if c.is_monocular and (not cfg.enable_monocular_fallback or c.score2d < cfg.monocular_min_conf):
                    continue
                gate = cfg.reproj_iou_gate_vehicle if c.cls_type in veh_set else cfg.reproj_iou_gate_other
                if c.reproj_iou < gate:
                    continue
                filtered.append(c)
            kept, _ = apply_strict_non_overlap_nms(filtered, config=cfg)
            seq_records.append((fidx, calib, kept))
            gts_by_frame[tok] = gts

        seq_out = tracker.refine_sequence(seq_records)
        for fidx, tok, _calib, _cands, _gts in items:
            preds_by_frame[tok] = _preds_to_eval_dicts(seq_out.get(fidx, []))
    return evaluate_nuscenes(preds_by_frame, gts_by_frame)


def stage_tune(
    ds: NuScenesMini,
    out_dir: Path,
    cache_dir: Path,
    *,
    cache_version: Optional[str] = None,
    cache_only: bool = False,
) -> NuScenesPipelineConfig:
    """Tune geometry, per-class thresholds, and tracker/NMS strictly on ``mini_train``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (out_dir / "mini_train_priors.json").is_file():
        stage_priors(ds, out_dir)

    train_tokens = ds.split_sample_tokens("mini_train")
    print(f"Preloading {len(train_tokens)} mini_train samples + cached det2d ...", flush=True)
    preloaded = _preload_cached_samples(
        ds, train_tokens, cache_dir, cache_version=cache_version, cache_only=cache_only
    )
    geom_scenes = {"scene-0061", "scene-0553", "scene-0757", "scene-1094"}
    preloaded_geom = [it for it in preloaded if it[2].scene_name in geom_scenes]

    cfg = NuScenesPipelineConfig()
    _load_priors_into_cfg(cfg, out_dir)

    init_metrics = _eval_preloaded(preloaded, cfg)
    print(format_eval_table(init_metrics, title="Initial mini_train (323 frames before tuning)"))
    tune_log: List[Dict[str, Any]] = [
        {"step": "initial_323", "NDS_proxy": init_metrics["NDS_proxy"], "mAP": init_metrics["mAP"], "f1_2m": init_metrics["f1_2m"]}
    ]

    # Phase A: Geometry & clustering selection on 4 representative train scenes (161 consecutive frames)
    geom_best = _eval_preloaded(preloaded_geom, cfg)
    best_geom_nds = float(geom_best["NDS_proxy"])

    def _try_geom(label: str, mutators: List[Tuple[str, Any]]) -> None:
        nonlocal cfg, best_geom_nds, geom_best
        chosen = "keep"
        for desc, fn in mutators:
            trial = copy.deepcopy(cfg)
            fn(trial)
            m = _eval_preloaded(preloaded_geom, trial)
            nds = float(m["NDS_proxy"])
            if nds > best_geom_nds + 2e-4:
                best_geom_nds = nds
                geom_best = m
                cfg = trial
                chosen = desc
        tune_log.append({"step": label, "chosen": chosen, "geom_NDS_proxy": round(best_geom_nds, 4), "mAP": geom_best["mAP"]})
        print(f"[tune-geom:{label}] best={chosen} -> geom_NDS={best_geom_nds:.4f} mAP={geom_best['mAP']:.4f}", flush=True)

    _try_geom(
        "use_mask_classes",
        [
            ("all_seg", lambda c: setattr(c, "use_mask_classes", ["car", "truck", "bus", "pedestrian", "motorcycle", "bicycle"])),
            ("ped_only_mask", lambda c: setattr(c, "use_mask_classes", ["pedestrian", "motorcycle", "bicycle"])),
            ("no_masks", lambda c: setattr(c, "use_mask_classes", [])),
        ],
    )
    _try_geom(
        "dbscan_eps",
        [
            ("tight", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.55), setattr(c, "dbscan_eps_vru", 0.40), setattr(c, "dbscan_eps_small", 0.35))),
            ("medium", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.65), setattr(c, "dbscan_eps_vru", 0.45), setattr(c, "dbscan_eps_small", 0.40))),
            ("wide", lambda c: (setattr(c, "dbscan_eps_vehicle", 0.80), setattr(c, "dbscan_eps_vru", 0.52), setattr(c, "dbscan_eps_small", 0.48))),
        ],
    )
    _try_geom(
        "reproj_gate",
        [
            ("relaxed", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.12), setattr(c, "reproj_iou_gate_other", 0.08), setattr(c, "min_cluster_pts_large", 3))),
            ("balanced", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.16), setattr(c, "reproj_iou_gate_other", 0.10), setattr(c, "min_cluster_pts_large", 4))),
            ("strict", lambda c: (setattr(c, "reproj_iou_gate_vehicle", 0.22), setattr(c, "reproj_iou_gate_other", 0.14), setattr(c, "min_cluster_pts_large", 5))),
        ],
    )
    _try_geom(
        "barrier_split",
        [
            ("split_off", lambda c: setattr(c, "enable_barrier_split", False)),
            ("split_2.4_1.4", lambda c: (setattr(c, "enable_barrier_split", True), setattr(c, "barrier_split_len_m", 2.4), setattr(c, "barrier_seg_len_m", 1.4))),
            ("split_2.8_1.7", lambda c: (setattr(c, "enable_barrier_split", True), setattr(c, "barrier_split_len_m", 2.8), setattr(c, "barrier_seg_len_m", 1.7))),
        ],
    )

    # Phase B: Fast full-323-frame optimization over cached 3D candidates for conf thresholds, NMS & tracker
    print("Extracting full 323-frame permissive 3D candidate pool for Phase B tuning ...", flush=True)
    surrogate_batches = _extract_surrogate_batches(preloaded, cfg, floor_conf=0.06)
    sur_best = _eval_surrogate_batches(surrogate_batches, cfg)
    best_nds = float(sur_best["NDS_proxy"])

    def _try_surrogate(label: str, mutators: List[Tuple[str, Any]]) -> None:
        nonlocal cfg, best_nds, sur_best
        chosen = "keep"
        for desc, fn in mutators:
            trial = copy.deepcopy(cfg)
            fn(trial)
            m = _eval_surrogate_batches(surrogate_batches, trial)
            nds = float(m["NDS_proxy"])
            if nds > best_nds + 1e-4:
                best_nds = nds
                sur_best = m
                cfg = trial
                chosen = desc
        tune_log.append({"step": label, "chosen": chosen, "NDS_proxy": round(best_nds, 4), "mAP": sur_best["mAP"], "f1_2m": sur_best["f1_2m"]})
        print(f"[tune:{label}] best={chosen} -> NDS_proxy={best_nds:.4f} mAP={sur_best['mAP']:.4f} F1@2m={sur_best['f1_2m']:.4f}", flush=True)

    for round_idx in (1, 2):
        _try_surrogate(
            f"r{round_idx}_monocular_fallback",
            [
                ("mono_off", lambda c: setattr(c, "enable_monocular_fallback", False)),
                ("mono_0.40", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.40))),
                ("mono_0.50", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.50))),
                ("mono_0.60", lambda c: (setattr(c, "enable_monocular_fallback", True), setattr(c, "monocular_min_conf", 0.60))),
            ],
        )
        for cls_name in NUSC_DET_CLASSES:
            if cls_name == "barrier":
                cand_vals = [0.06, 0.10, 0.14, 0.20, 0.28]
            elif cls_name in ("traffic_cone", "trailer", "construction_vehicle", "bicycle", "motorcycle"):
                cand_vals = [0.08, 0.14, 0.22, 0.30, 0.40]
            else:
                cand_vals = [0.12, 0.18, 0.25, 0.32, 0.40]
            _try_surrogate(
                f"r{round_idx}_conf_{cls_name}",
                [(f"{v:.2f}", (lambda v_: lambda c: c.conf_thresholds.__setitem__(cls_name, v_))(v)) for v in cand_vals],
            )
        _try_surrogate(
            f"r{round_idx}_nms_bev",
            [
                ("nms_strict", lambda c: (setattr(c, "nms_bev_iou_same", 0.05), setattr(c, "nms_bev_ios_same", 0.18), setattr(c, "nms_bev_iou_cross", 0.05), setattr(c, "nms_bev_ios_cross", 0.20))),
                ("nms_balanced", lambda c: (setattr(c, "nms_bev_iou_same", 0.08), setattr(c, "nms_bev_ios_same", 0.22), setattr(c, "nms_bev_iou_cross", 0.08), setattr(c, "nms_bev_ios_cross", 0.25))),
                ("nms_tight_0.15", lambda c: (setattr(c, "nms_bev_iou_same", 0.10), setattr(c, "nms_bev_ios_same", 0.28), setattr(c, "nms_bev_iou_cross", 0.10), setattr(c, "nms_bev_ios_cross", 0.30))),
            ],
        )
        _try_surrogate(
            f"r{round_idx}_seq_tracking",
            [
                ("static_0.6_gap1_sf0.38", lambda c: (setattr(c, "static_disp_thresh_m", 0.60), setattr(c, "gap_fill_max_frames", 1), setattr(c, "single_frame_min_conf", 0.38))),
                ("static_0.8_gap2_sf0.34", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 2), setattr(c, "single_frame_min_conf", 0.34))),
                ("static_0.8_gap2_sf0.28", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 2), setattr(c, "single_frame_min_conf", 0.28))),
                ("static_0.8_gap0_sf0.34", lambda c: (setattr(c, "static_disp_thresh_m", 0.80), setattr(c, "gap_fill_max_frames", 0), setattr(c, "single_frame_min_conf", 0.34))),
            ],
        )

    final_metrics = _eval_preloaded(preloaded, cfg)
    print(format_eval_table(final_metrics, title="Final Tuned mini_train (323 frames exact)"))
    tune_log.append({"step": "final_exact_323", "NDS_proxy": final_metrics["NDS_proxy"], "mAP": final_metrics["mAP"], "f1_2m": final_metrics["f1_2m"]})
    TUNED_CONFIG_PATH.write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (out_dir / "tune_log.json").write_text(json.dumps(tune_log, indent=2), encoding="utf-8")
    print(f"Saved tuned config -> {TUNED_CONFIG_PATH}")
    return cfg


def _flip_line(stats: Dict[str, Any]) -> str:
    if not stats or not stats.get("tp"):
        return "n/a"
    static = (
        f", static {stats['static_flips']}/{stats['static_tp']}" if stats.get("static_tp") else ""
    )
    return f"{stats['flips']}/{stats['tp']} = {100 * stats['flip_rate']:.1f}%{static}"


def stage_eval(
    ds: NuScenesMini,
    out_dir: Path,
    cache_dir: Path,
    vru_heading_mode: str = "full",
    *,
    cache_version: Optional[str] = None,
    cache_only: bool = False,
    config_path: Optional[Path] = None,
    nuscenes_native: bool = False,
) -> None:
    """Evaluate tuned pipeline on held-out ``mini_val`` and ``scene-0061`` (10f & full).

    With ``vru_heading_mode="simplified"`` results are saved with a ``_simplified`` suffix and,
    when the ``full`` results exist, the pedestrian / two-wheeler flip rates are compared.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_tuned_config(config_path) if config_path is not None else load_tuned_config()
    cfg.vru_heading_mode = vru_heading_mode
    suffix = "" if vru_heading_mode == "full" else f"_{vru_heading_mode}"
    if nuscenes_native:
        suffix += "_native"
    if ds.n_sweeps > 1:
        # Merged sweeps: own result files, so the single-scan results are kept for comparison.
        suffix += f"_sweeps{ds.n_sweeps}" + (f"_from{ds.sweep_min_range_m:g}m" if ds.sweep_min_range_m > 0 else "")
    det = _make_cache_detector(cache_dir, cache_version=cache_version)

    for tag, tokens in (
        ("mini_val", ds.split_sample_tokens("mini_val")),
        ("scene0061_10f", ds.scene_sample_tokens("scene-0061", max_samples=10)),
        ("scene0061_full", ds.scene_sample_tokens("scene-0061")),
    ):
        metrics = _evaluate_pipeline_tokens(
            ds,
            tokens,
            cfg,
            cache_dir,
            detector=det,
            cache_only=cache_only,
            nuscenes_native=nuscenes_native,
        )
        print(format_eval_table(metrics, title=f"Tuned Pipeline ({tag}, VRU heading: {vru_heading_mode})"))
        print(f"Temporal & overlap [{tag}]: {metrics.get('temporal_and_overlap', {})}")
        (out_dir / f"tuned_{tag}{suffix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        full_path = out_dir / f"tuned_{tag}.json"
        if suffix and full_path.is_file():
            full = json.loads(full_path.read_text(encoding="utf-8"))
            print(f"180-deg flips, pedestrian + 2-wheelers [{tag}]:")
            print(f"  full       : {_flip_line(full.get('flip_vru', {}))}")
            print(f"  {vru_heading_mode:<11}: {_flip_line(metrics.get('flip_vru', {}))}")

        # baseline_<tag>.json: metrics of the retired per-camera Dual-Branch engine, kept from older runs.
        base_path = out_dir / f"baseline_{tag}.json"
        if base_path.is_file():
            base = json.loads(base_path.read_text(encoding="utf-8"))
            print(
                f"Comparison [{tag}]: NDS_proxy {base['NDS_proxy']:.4f} -> {metrics['NDS_proxy']:.4f} "
                f"(Δ={metrics['NDS_proxy'] - base['NDS_proxy']:+.4f}) | "
                f"mAP {base['mAP']:.4f} -> {metrics['mAP']:.4f} | "
                f"F1@2m {base['f1_2m']:.4f} -> {metrics['f1_2m']:.4f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="nuScenes offline GT priors, cache, tuning & eval.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["priors", "cache", "tune", "eval"],
    )
    parser.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    parser.add_argument("--version", default="v1.0-mini")
    parser.add_argument("--split", default="all")
    parser.add_argument("--max-samples-per-scene", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--cache-version", default=None, help="override expected cache version (auto-reads cache_manifest.json)")
    parser.add_argument("--cache-only", action="store_true", help="fail instead of recomputing if cache files are missing")
    parser.add_argument("--config", type=Path, default=None, help="optional pipeline config JSON override for eval")
    parser.add_argument(
        "--nuscenes-native",
        action="store_true",
        help="eval stage: skip the 4 VF-guideline-only rules (fence filter, absorb riders, 0-pt occlusion, sloped fit_ground)",
    )
    parser.add_argument(
        "--vru-heading-mode",
        choices=["full", "simplified"],
        default="full",
        help="eval stage: pedestrian / cyclist heading from the full pose fitter or the simplified one",
    )
    parser.add_argument(
        "--sweeps",
        type=int,
        default=1,
        help="LiDAR scans merged into each keyframe (the keyframe and the sweeps before it); > 1 also gives the "
        "pipeline each point's age, see docs/TRACKING.md",
    )
    parser.add_argument(
        "--sweep-min-range",
        type=float,
        default=0.0,
        help="with --sweeps: points of the older sweeps closer than this (m) are left out",
    )
    args = parser.parse_args()

    ds = NuScenesMini(
        dataroot=args.dataroot,
        version=args.version,
        n_sweeps=args.sweeps,
        sweep_min_range_m=args.sweep_min_range,
        points_with_age=args.sweeps > 1,
    )
    if args.stage == "priors":
        stage_priors(ds, args.out_dir)
    elif args.stage == "cache":
        stage_cache(ds, args.cache_dir, split=args.split, max_samples_per_scene=args.max_samples_per_scene)
    elif args.stage == "tune":
        stage_tune(
            ds,
            args.out_dir,
            args.cache_dir,
            cache_version=args.cache_version,
            cache_only=args.cache_only,
        )
    elif args.stage == "eval":
        stage_eval(
            ds,
            args.out_dir,
            args.cache_dir,
            vru_heading_mode=args.vru_heading_mode,
            cache_version=args.cache_version,
            cache_only=args.cache_only,
            config_path=args.config,
            nuscenes_native=args.nuscenes_native,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
