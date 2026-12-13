#!/usr/bin/env python3
"""Extract Package C training datasets from nuScenes (v1.0-mini or v1.0-trainval / partial blobs).

Produces two compact, leak-free datasets ready for Colab A100/T4 or local training:
1. **Frustum-PointNet Lite shards** (``frustum_{train,val}_shard_*.npz``):
   Canonical frustum point clouds (N=128, 8 channels incl. ``z_above_ground`` & 2D mask flag)
   paired with per-point 3D foreground segmentation masks and amodal 3D boxes.
   - Always enforces ``n_sweeps=1`` by default to match CVAT 1-sweep ``.pcd`` density.
   - Supports optional ``--det2d-cache-dir`` to train on real YOLO26x-seg masks/bboxes matched to GT,
     falling back to realistic jittered GT projections when cache is absent.
2. **Letterbox 2D Heading dataset** (``heading_crops/{train,val}/*.jpg`` + ``heading_{train,val}.jsonl``):
   160x160 aspect-preserving letterbox RGB crops paired with exact allocentric viewing angles
   ``alloc_rad`` (matching ``heading_camera.best_view``) for standing/moving vehicles & two-wheelers.

Strict zero-leakage guarantee:
- ``MINI_VAL_SCENES`` (``scene-0103``, ``scene-0916``) are NEVER written to any ``train`` split.
- ``--holdout-scenes-file`` (one scene name per line) keeps an evaluation set out of BOTH splits, together with every
  other scene of the same drives (nuScenes logs): a parked car can show up again in the next scene of a drive. The
  train / early-stopping split is then made by drive too. ``split_scenes.json`` records what went where.
- Works seamlessly on partial ``v1.0-trainval`` downloads (``--skip-missing`` skips unloaded blobs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.frustum_pointnet import (
    CLASS_RANGE_LIMIT_M,
    CLASS_TO_IDX,
    NUM_FRUSTUM_POINTS,
    encode_heading_bin,
    extract_frustum_sample,
    lidar_to_frustum_box7,
)
from app.modules.lidar_3d.heading_2d_model import (
    HEADING_SIZE_CLASS_TO_IDX,
    INPUT_SIZE,
    letterbox_rgb,
)
from app.modules.lidar_3d.heading_camera import best_view
from app.modules.lidar_3d.nuscenes_dataset import (
    MINI_TRAIN_SCENES,
    MINI_VAL_SCENES,
    NuScenesMini,
)
from app.modules.lidar_3d.nuscenes_pipeline import (
    NuScenesFrustumPipeline,
    _LocalGroundEstimator,
    _box_corners_3d,
    project_lidar_points_to_cam,
)
from app.modules.lidar_3d.nuscenes_profile import NUSC_DET_CLASSES, wrap_angle

FORBIDDEN_TRAIN_SCENES = frozenset(MINI_VAL_SCENES)


def _points_in_box7(pts_xyz: np.ndarray, box7: Sequence[float], margin_m: float = 0.08) -> np.ndarray:
    """Boolean mask of ``(N, 3)`` points inside oriented 3D box7 (grown by ``margin_m``)."""
    if len(pts_xyz) == 0:
        return np.zeros((0,), dtype=bool)
    cx, cy, cz, l, w, h, yaw = (float(v) for v in box7[:7])
    dx = pts_xyz[:, 0] - cx
    dy = pts_xyz[:, 1] - cy
    dz = pts_xyz[:, 2] - cz
    c, s = math.cos(yaw), math.sin(yaw)
    u = c * dx + s * dy
    v = -s * dx + c * dy
    return (
        (np.abs(u) <= 0.5 * l + margin_m)
        & (np.abs(v) <= 0.5 * w + margin_m)
        & (np.abs(dz) <= 0.5 * h + margin_m)
    )


def _project_box7_hull_2d(box7: Sequence[float], cam) -> Optional[Tuple[Tuple[float, float, float, float], np.ndarray, float]]:
    """Project 3D box corners to 2D bbox, convex-hull silhouette polygon, and visible area fraction."""
    corners = _box_corners_3d(box7)
    homog = np.hstack([corners, np.ones((8, 1), dtype=np.float64)])
    pts_cam = (np.asarray(cam.T_lidar_to_cam, dtype=np.float64) @ homog.T)[:3, :]
    z = pts_cam[2, :]
    if np.any(z < 0.5):
        return None
    uv = (np.asarray(cam.K, dtype=np.float64) @ pts_cam)
    uv = (uv[:2, :] / z[None, :]).T
    x0, y0 = float(uv[:, 0].min()), float(uv[:, 1].min())
    x1, y1 = float(uv[:, 0].max()), float(uv[:, 1].max())
    cx0, cy0 = max(0.0, x0), max(0.0, y0)
    cx1, cy1 = min(float(cam.width), x1), min(float(cam.height), y1)
    if cx1 - cx0 < 10.0 or cy1 - cy0 < 10.0:
        return None
    vis = ((cx1 - cx0) * (cy1 - cy0)) / max((x1 - x0) * (y1 - y0), 1e-6)
    uv_clip = np.column_stack([
        np.clip(uv[:, 0], 0.0, float(cam.width)),
        np.clip(uv[:, 1], 0.0, float(cam.height)),
    ]).astype(np.float32)
    hull = cv2.convexHull(uv_clip).reshape(-1, 2)
    return (cx0, cy0, cx1, cy1), hull, float(vis)


def _jitter_box2d(
    box2d: Tuple[float, float, float, float],
    width: float,
    height: float,
    rng: np.random.Generator,
    shift_frac: float = 0.08,
    scale_frac: float = 0.10,
) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box2d
    bw, bh = max(x2 - x1, 2.0), max(y2 - y1, 2.0)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    cx += float(rng.uniform(-shift_frac, shift_frac)) * bw
    cy += float(rng.uniform(-shift_frac, shift_frac)) * bh
    nw = bw * float(rng.uniform(1.0 - scale_frac, 1.0 + scale_frac))
    nh = bh * float(rng.uniform(1.0 - scale_frac, 1.0 + scale_frac))
    nx1 = float(np.clip(cx - 0.5 * nw, 0.0, width - 2.0))
    ny1 = float(np.clip(cy - 0.5 * nh, 0.0, height - 2.0))
    nx2 = float(np.clip(cx + 0.5 * nw, nx1 + 2.0, width))
    ny2 = float(np.clip(cy + 0.5 * nh, ny1 + 2.0, height))
    return (nx1, ny1, nx2, ny2)


def _box2d_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return float(inter / max(aa + ab - inter, 1e-6))


def _split_scenes(ds: NuScenesMini, version: str, val_ratio: float) -> Tuple[List[str], List[str]]:
    all_names = ds.scene_names()
    if version == "v1.0-mini":
        tr = [s for s in MINI_TRAIN_SCENES if s in all_names]
        va = [s for s in MINI_VAL_SCENES if s in all_names]
        return tr, va
    tr, va = [], []
    for s in sorted(all_names):
        if s in FORBIDDEN_TRAIN_SCENES:
            # On v1.0-trainval, completely omit MINI_VAL_SCENES from BOTH train & val (100% zero leakage, not even early-stopping!)
            continue
        h = int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        if h < val_ratio:
            va.append(s)
        else:
            tr.append(s)
    return tr, va


def split_scenes_by_drive(
    log_of_scene: Dict[str, str], holdout: Sequence[str], val_ratio: float
) -> Tuple[List[str], List[str], List[str]]:
    """``(train, val, left out)`` scene names, with whole drives (logs) kept together.

    A drive with any ``holdout`` scene is left out of train and val. Raises on an unknown scene name, so that a typo
    cannot silently let an evaluation scene into the training data.
    """
    unknown = sorted(set(holdout) - set(log_of_scene))
    if unknown:
        raise ValueError(f"Hold-out scenes not in this dataset: {unknown[:5]} ({len(unknown)} in total)")
    held_logs = {log_of_scene[s] for s in holdout}
    train: List[str] = []
    val: List[str] = []
    left_out: List[str] = []
    for s in sorted(log_of_scene):
        log = log_of_scene[s]
        if log in held_logs:
            left_out.append(s)
            continue
        h = int(hashlib.md5(log.encode("utf-8")).hexdigest()[:8], 16) / float(0xFFFFFFFF)
        (val if h < val_ratio else train).append(s)
    return train, val, left_out


def _read_scene_list(path: str) -> List[str]:
    names = [ln.split("#")[0].strip() for ln in Path(path).expanduser().read_text(encoding="utf-8").splitlines()]
    return [n for n in names if n]


class _ShardWriter:
    def __init__(self, out_dir: Path, prefix: str, shard_size: int = 8192, *, append: bool = False) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_size = max(128, int(shard_size))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(self.out_dir.glob(f"{self.prefix}_shard_*.npz")) if append else []
        self._next_idx = len(existing)
        self._buf: Dict[str, List[np.ndarray]] = {
            "pt_feats": [],
            "valid_mask": [],
            "global_feats": [],
            "gt_seg": [],
            "gt_box_f": [],
            "gt_head_bin": [],
            "gt_head_res": [],
            "cls_idx": [],
            "theta_ray": [],
        }
        self.shard_paths: List[str] = [str(p.relative_to(self.out_dir)) for p in existing]
        self.total_count: int = 0
        self.class_counts: Dict[str, int] = {c: 0 for c in NUSC_DET_CLASSES}

    def add(
        self,
        *,
        pt_feats: np.ndarray,
        valid_mask: np.ndarray,
        global_feats: np.ndarray,
        gt_seg: np.ndarray,
        gt_box_f: np.ndarray,
        gt_head_bin: int,
        gt_head_res: float,
        cls_idx: int,
        theta_ray: float,
    ) -> None:
        self._buf["pt_feats"].append(pt_feats.astype(np.float32))
        self._buf["valid_mask"].append(valid_mask.astype(np.float32))
        self._buf["global_feats"].append(global_feats.astype(np.float32))
        self._buf["gt_seg"].append(gt_seg.astype(np.float32))
        self._buf["gt_box_f"].append(gt_box_f.astype(np.float32))
        self._buf["gt_head_bin"].append(np.int64(gt_head_bin))
        self._buf["gt_head_res"].append(np.float32(gt_head_res))
        self._buf["cls_idx"].append(np.int64(cls_idx))
        self._buf["theta_ray"].append(np.float32(theta_ray))
        self.total_count += 1
        self.class_counts[NUSC_DET_CLASSES[cls_idx]] += 1
        if len(self._buf["cls_idx"]) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._buf["cls_idx"]:
            return
        idx = self._next_idx
        self._next_idx += 1
        path = self.out_dir / f"{self.prefix}_shard_{idx:04d}.npz"
        np.savez_compressed(
            path,
            pt_feats=np.stack(self._buf["pt_feats"], axis=0),
            valid_mask=np.stack(self._buf["valid_mask"], axis=0),
            global_feats=np.stack(self._buf["global_feats"], axis=0),
            gt_seg=np.stack(self._buf["gt_seg"], axis=0),
            gt_box_f=np.stack(self._buf["gt_box_f"], axis=0),
            gt_head_bin=np.array(self._buf["gt_head_bin"], dtype=np.int64),
            gt_head_res=np.array(self._buf["gt_head_res"], dtype=np.float32),
            cls_idx=np.array(self._buf["cls_idx"], dtype=np.int64),
            theta_ray=np.array(self._buf["theta_ray"], dtype=np.float32),
        )
        self.shard_paths.append(str(path.relative_to(self.out_dir)))
        for k in self._buf:
            self._buf[k].clear()


def _load_cached_dets_for_sample(cache_dir: Optional[Path], sample_token: str, cams: Sequence[str]) -> Dict[str, List[Any]]:
    if cache_dir is None:
        return {}
    import pickle

    out: Dict[str, List[Any]] = {}
    for cam in cams:
        p = cache_dir / f"{sample_token}_{cam}.pkl"
        if not p.is_file():
            continue
        try:
            payload = pickle.loads(p.read_bytes())
            dets = payload.get("dets") if isinstance(payload, dict) else payload
            if isinstance(dets, list):
                out[cam] = dets
        except Exception:
            continue
    return out


def extract_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    t0 = time.perf_counter()
    ds = NuScenesMini(args.dataroot, args.version, n_sweeps=args.n_sweeps)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.det2d_cache_dir).expanduser().resolve() if args.det2d_cache_dir else None

    if args.holdout_scenes_file:
        log_file = {
            row["token"]: row["logfile"]
            for row in json.loads((Path(args.dataroot) / args.version / "log.json").read_text(encoding="utf-8"))
        }
        log_of_scene = {name: log_file[row["log_token"]] for name, row in ds.scenes_by_name.items()}
        holdout = sorted(set(_read_scene_list(args.holdout_scenes_file)) | (FORBIDDEN_TRAIN_SCENES & set(log_of_scene)))
        train_scenes, val_scenes, left_out = split_scenes_by_drive(log_of_scene, holdout, args.val_ratio)
        (out_dir / "split_scenes.json").write_text(
            json.dumps({"holdout": holdout, "left_out": left_out, "train": train_scenes, "val": val_scenes}, indent=1),
            encoding="utf-8",
        )
        print(
            f"Split by drive: train {len(train_scenes)} / val {len(val_scenes)} scenes; "
            f"{len(holdout)} held out, {len(left_out) - len(holdout)} more left out for sharing their drives",
            flush=True,
        )
    else:
        train_scenes, val_scenes = _split_scenes(ds, args.version, args.val_ratio)
    if args.max_scenes > 0:
        train_scenes = train_scenes[: args.max_scenes]
        val_scenes = val_scenes[: max(1, min(len(val_scenes), args.max_scenes))]

    # Hard zero-leakage assertion
    leak = set(train_scenes) & FORBIDDEN_TRAIN_SCENES
    if leak:
        raise RuntimeError(f"Leakage guard triggered! MINI_VAL scenes found in train split: {sorted(leak)}")

    split_map = {"train": train_scenes, "val": val_scenes}
    if args.split in ("train", "val"):
        split_map = {args.split: split_map[args.split]}

    pipe_ground = NuScenesFrustumPipeline(PROJECT_ROOT)
    rng = np.random.default_rng(args.seed)
    summary: Dict[str, Any] = {
        "version": args.version,
        "n_sweeps": args.n_sweeps,
        "splits": {},
    }

    wtag = f"_w{args.worker_id}" if args.num_workers > 1 else ""
    seen_path = out_dir / f"seen_tokens{wtag}.txt"
    seen_tokens: set[str] = set()
    if args.append and seen_path.is_file():
        seen_tokens = {ln.strip() for ln in seen_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    new_seen_tokens: List[str] = []

    for split_name, scene_list in split_map.items():
        if args.num_workers > 1:
            scene_list = [s for i, s in enumerate(scene_list) if (i % args.num_workers) == args.worker_id]
        if split_name == "train":
            assert not (set(scene_list) & FORBIDDEN_TRAIN_SCENES)
        f_writer = _ShardWriter(out_dir / "frustum", f"frustum_{split_name}{wtag}", shard_size=args.shard_size, append=args.append) if args.extract_frustum else None
        h_crop_dir = out_dir / "heading_crops" / split_name
        h_manifest_path = out_dir / f"heading_{split_name}{wtag}.jsonl"
        h_records: List[Dict[str, Any]] = []
        h_class_counts: Dict[str, int] = {c: 0 for c in HEADING_SIZE_CLASS_TO_IDX}
        if args.extract_heading:
            h_crop_dir.mkdir(parents=True, exist_ok=True)

        frames_done = 0
        frames_skipped = 0
        for s_idx, sname in enumerate(scene_list):
            tokens = ds.scene_sample_tokens(sname)
            for tok in tokens:
                if tok in seen_tokens:
                    frames_skipped += 1
                    continue
                # Skip samples whose sensor files belong to unloaded nuScenes trainval blobs.
                lidar_sd = ds.sd_by_sample_chan.get((tok, "LIDAR_TOP"))
                if lidar_sd is None or not (ds.root / lidar_sd["filename"]).is_file():
                    frames_skipped += 1
                    continue
                img_paths = ds.image_paths(tok)
                if args.extract_heading and not any(Path(p).is_file() for p in img_paths.values()):
                    frames_skipped += 1
                    continue

                smp = ds.load_sample(tok, load_images=bool(args.extract_heading))
                gts = ds.load_gt(tok)
                if not gts:
                    continue
                seen_tokens.add(tok)
                new_seen_tokens.append(tok)
                frames_done += 1

                # Precompute fast frame ground & camera projections once per keyframe
                pts_xyz = smp.points[:, :3].astype(np.float64)
                r_xy = np.hypot(pts_xyz[:, 0], pts_xyz[:, 1])
                keep = (r_xy >= 1.5) & (np.abs(pts_xyz[:, 0]) <= 60.0) & (np.abs(pts_xyz[:, 1]) <= 60.0)
                pts_clean = pts_xyz[keep]
                if len(pts_clean) < 10:
                    continue

                if args.extract_frustum and f_writer is not None:
                    ground_est, _gmask = pipe_ground._fit_ground(pts_clean, smp.calib.lidar_height)
                    z_ground_arr = (
                        ground_est.ground_z_batch(pts_clean[:, :2])
                        if isinstance(ground_est, _LocalGroundEstimator)
                        else np.array([ground_est.ground_z(float(p[0]), float(p[1])) for p in pts_clean[:, :2]], dtype=np.float32)
                    )
                    proj_cache = {
                        cn: project_lidar_points_to_cam(pts_clean, cam)
                        for cn, cam in smp.calib.cameras.items()
                    }
                    cached_dets = _load_cached_dets_for_sample(cache_dir, tok, list(smp.calib.cameras.keys()))

                    for gt in gts:
                        cls_type = str(gt["category"])
                        cls_idx = CLASS_TO_IDX.get(cls_type, -1)
                        if cls_idx < 0:
                            continue
                        box7 = np.asarray(gt["box"], dtype=np.float64)
                        if math.hypot(float(box7[0]), float(box7[1])) > CLASS_RANGE_LIMIT_M.get(cls_type, 55.0):
                            continue
                        in_gt_all = _points_in_box7(pts_clean, box7, margin_m=0.08)
                        n_gt_pts = int(np.count_nonzero(in_gt_all))
                        if n_gt_pts < args.min_gt_pts:
                            continue

                        # Choose best camera seeing this GT box
                        best_cam = None
                        best_proj = None
                        for cn, cam in smp.calib.cameras.items():
                            pr = _project_box7_hull_2d(box7, cam)
                            if pr is None:
                                continue
                            if best_proj is None or pr[2] > best_proj[2]:
                                best_cam = (cn, cam)
                                best_proj = pr
                        if best_cam is None or best_proj is None or best_proj[2] < 0.30:
                            continue
                        cn, cam = best_cam
                        gt_b2d, gt_hull, _vis = best_proj

                        # Collect (box2d, mask_poly, conf) sources: real cached YOLO26x det if matched + jittered GT
                        sources: List[Tuple[Tuple[float, float, float, float], Optional[np.ndarray], float]] = []
                        if cn in cached_dets:
                            best_det = None
                            best_diou = 0.0
                            for d in cached_dets[cn]:
                                if getattr(d, "cls_type", None) != cls_type:
                                    continue
                                di = _box2d_iou(d.box2d, gt_b2d)
                                if di > best_diou:
                                    best_diou = di
                                    best_det = d
                            if best_det is not None and best_diou >= 0.45:
                                b2 = tuple(float(v) for v in best_det.box2d[:4])
                                sources.append((b2, getattr(best_det, "mask_poly", None), float(best_det.confidence)))

                        # Always jitter GT projections on train (prevents overfitting to exact 3D-projected box corners!)
                        n_copies = 1 if split_name == "val" else max(1, int(args.jitter_copies))
                        if not sources or split_name == "train":
                            for c_i in range(n_copies):
                                b2 = (
                                    _jitter_box2d(gt_b2d, cam.width, cam.height, rng, shift_frac=0.05, scale_frac=0.07)
                                    if split_name == "val"
                                    else _jitter_box2d(gt_b2d, cam.width, cam.height, rng, shift_frac=0.10, scale_frac=0.14)
                                )
                                conf_sim = float(rng.uniform(0.45, 0.96)) if split_name == "train" else 0.85
                                sources.append((b2, gt_hull, conf_sim))

                        for b2, mpoly, conf_val in sources:
                            fs = extract_frustum_sample(
                                pts_clean,
                                z_ground_arr,
                                cam,
                                b2,
                                cls_type,
                                conf_val,
                                mask_poly=mpoly,
                                proj_cache_cam=proj_cache[cn],
                                n_points=NUM_FRUSTUM_POINTS,
                                min_pts=args.min_gt_pts,
                                rng=rng if split_name == "train" else None,
                            )
                            if fs is None:
                                continue
                            gt_seg_raw = in_gt_all[fs.raw_indices].astype(np.float32)
                            if int(np.count_nonzero(gt_seg_raw > 0.5)) < 2:
                                continue
                            gt_seg = np.zeros((NUM_FRUSTUM_POINTS,), dtype=np.float32)
                            gt_seg[: len(gt_seg_raw)] = gt_seg_raw
                            gt_box_f = lidar_to_frustum_box7(box7, fs.theta_ray)
                            h_bin, h_res = encode_heading_bin(float(gt_box_f[6]))
                            f_writer.add(
                                pt_feats=fs.pt_feats,
                                valid_mask=fs.valid_mask,
                                global_feats=fs.global_feats,
                                gt_seg=gt_seg,
                                gt_box_f=gt_box_f,
                                gt_head_bin=h_bin,
                                gt_head_res=h_res,
                                cls_idx=cls_idx,
                                theta_ray=fs.theta_ray,
                            )

                if args.extract_heading:
                    for g_i, gt in enumerate(gts):
                        cls_type = str(gt["category"])
                        h_cls_idx = HEADING_SIZE_CLASS_TO_IDX.get(cls_type, -1)
                        if h_cls_idx < 0:
                            continue
                        vis_tok = str(gt.get("visibility_token") or "")
                        if vis_tok and vis_tok not in ("2", "3", "4"):
                            continue
                        box7 = np.asarray(gt["box"], dtype=np.float64)
                        dist_m = math.hypot(float(box7[0]), float(box7[1]))
                        if dist_m > CLASS_RANGE_LIMIT_M.get(cls_type, 50.0):
                            continue
                        bv = best_view(box7, smp.calib)
                        if bv is None:
                            continue
                        cn, (x0, y0, x1, y1), vis, alloc = bv
                        if vis < args.heading_min_vis or min(x1 - x0, y1 - y0) < args.heading_min_px:
                            continue
                        img_bgr = smp.images.get(cn)
                        if img_bgr is None:
                            continue
                        mx, my = 0.10 * (x1 - x0), 0.10 * (y1 - y0)
                        xa, ya = int(max(0.0, x0 - mx)), int(max(0.0, y0 - my))
                        xb, yb = int(min(float(img_bgr.shape[1]), x1 + mx)), int(min(float(img_bgr.shape[0]), y1 + my))
                        if xb - xa < 8 or yb - ya < 8:
                            continue
                        crop_rgb = cv2.cvtColor(img_bgr[ya:yb, xa:xb], cv2.COLOR_BGR2RGB)
                        sq_rgb = letterbox_rgb(crop_rgb, size=INPUT_SIZE)
                        crop_name = f"{sname}_{tok[:8]}_{g_i:03d}.jpg"
                        crop_path = h_crop_dir / crop_name
                        cv2.imwrite(str(crop_path), cv2.cvtColor(sq_rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                        h_records.append(
                            {
                                "rel_path": str(crop_path.relative_to(out_dir)),
                                "scene": sname,
                                "sample_token": tok,
                                "cls_type": cls_type,
                                "cls_idx": h_cls_idx,
                                "alloc_rad": round(float(wrap_angle(alloc)), 6),
                                "lwh": [round(float(v), 3) for v in box7[3:6]],
                                "instance": str(gt.get("instance_token") or ""),
                                "dist_m": round(dist_m, 2),
                                "vis": round(float(vis), 3),
                            }
                        )
                        h_class_counts[cls_type] += 1

            if (s_idx + 1) % 10 == 0 or (s_idx + 1) == len(scene_list):
                print(
                    f"[{split_name}] scenes {s_idx + 1}/{len(scene_list)} | frames={frames_done} (skipped={frames_skipped}) | "
                    f"frustums={f_writer.total_count if f_writer else 0} | heading_crops={len(h_records)}",
                    flush=True,
                )

        if f_writer is not None:
            f_writer.flush()
        if args.extract_heading:
            mode = "a" if (args.append and h_manifest_path.is_file()) else "w"
            with h_manifest_path.open(mode, encoding="utf-8") as fh:
                for r in h_records:
                    fh.write(json.dumps(r) + "\n")

        summary["splits"][split_name] = {
            "n_scenes": len(scene_list),
            "frames_done": frames_done,
            "frames_skipped": frames_skipped,
            "frustum_samples": f_writer.total_count if f_writer else 0,
            "frustum_shards": f_writer.shard_paths if f_writer else [],
            "frustum_class_counts": f_writer.class_counts if f_writer else {},
            "heading_crops": len(h_records),
            "heading_manifest": str(h_manifest_path.relative_to(out_dir)) if args.extract_heading else None,
            "heading_class_counts": h_class_counts if args.extract_heading else {},
        }

    if new_seen_tokens:
        with seen_path.open("a" if args.append else "w", encoding="utf-8") as sf:
            for t in new_seen_tokens:
                sf.write(t + "\n")

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved Package C dataset manifest -> {manifest_path} ({summary['elapsed_s']:.1f}s)", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="Extract Frustum-PointNet & Letterbox 2D Heading datasets from nuScenes.")
    p.add_argument("--dataroot", type=str, default=str(PROJECT_ROOT / "datasets" / "nuscenes"))
    p.add_argument("--version", type=str, default="v1.0-mini", help="v1.0-mini or v1.0-trainval")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--split", type=str, default="both", choices=["train", "val", "both"])
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument(
        "--holdout-scenes-file", type=str, default="",
        help="Scene names (one per line) to keep out of train and val, with every scene of the same drives.",
    )
    p.add_argument("--n-sweeps", type=int, default=1, help="Keep 1 to match CVAT 1-sweep PCDs.")
    p.add_argument("--det2d-cache-dir", type=str, default="", help="Optional YOLO26x-seg cache dir for realistic masks/boxes.")
    p.add_argument("--jitter-copies", type=int, default=2, help="Number of jittered 2D projections per GT on train.")
    p.add_argument("--min-gt-pts", type=int, default=3)
    p.add_argument("--shard-size", type=int, default=8192)
    p.add_argument("--heading-min-vis", type=float, default=0.45)
    p.add_argument("--heading-min-px", type=float, default=16.0)
    p.add_argument("--max-scenes", type=int, default=0, help="Limit scenes per split (0 = all).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-frustum", dest="extract_frustum", action="store_false", default=True)
    p.add_argument("--no-heading", dest="extract_heading", action="store_false", default=True)
    p.add_argument("--append", action="store_true", help="Append shards & JSONL manifests (for streaming nuScenes blobs one-by-one on Colab).")
    p.add_argument("--num-workers", type=int, default=1, help="Shard scenes across N independent processes.")
    p.add_argument("--worker-id", type=int, default=0, help="0-based worker index when --num-workers > 1.")
    args = p.parse_args()
    extract_dataset(args)


if __name__ == "__main__":
    main()
