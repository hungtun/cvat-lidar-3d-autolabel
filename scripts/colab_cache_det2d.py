#!/usr/bin/env python3
"""Build an **isolated** offline ``nuScenes v1.0-mini`` 2D detection cache for 3D benchmarking.

Processes **one scene per tar batch** (~240 JPGs, ~35 MB) so runs are resumable (scenes whose
cache files already exist are skipped), never overwrite the baseline cache directory
``datasets/nuscenes_cvat/cache/det2d``, and transfer ``vf_det2d_v1`` ``.json.gz`` (no ``pickle``
across Python/NumPy runtimes).

Writes standard local ``{sample_token}_{cam}.pkl`` files (pickled with the **local** Python/NumPy
runtime for fast evaluation in ``nuscenes_tune_eval.py`` & ``guideline_gt_eval.py``) plus a
``cache_manifest.json`` describing the exact detector version and parameters.

Examples::

    # Colab GPU (uploads local best.pt once, keeps GPU warm across all 10 scenes, auto-stops after):
    python scripts/colab_cache_det2d.py --via colab --gpu T4 \\
        --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model yolo26x-pose.pt \\
        --imgsz 1280 --out-cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280

    # Test imgsz=1600 native width recall boost:
    python scripts/colab_cache_det2d.py --via colab --gpu T4 \\
        --model weights/nuimages_10cls_yolo26x_seg.pt --pose-model yolo26x-pose.pt \\
        --imgsz 1600 --out-cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1600

    # RT-DETR-x + SAM 2.1 Large challenger (rtdetr weights were deleted on 2026-12-10 after the run was abandoned;
    # retrain with scripts/colab_train_2d.py --model rtdetr-x to try again):
    python scripts/colab_cache_det2d.py --via colab --gpu A100 \\
        --model weights/nuimages_10cls_rtdetr_x.pt --sam-model sam2.1_l.pt \\
        --pose-model yolo26x-pose.pt --imgsz 1280 \\
        --out-cache-dir datasets/nuscenes_cvat/cache/det2d_rtdetrx_sam2l_1280

    # Local CPU/MPS benchmark (e.g. measure YOLO26m-seg fallback speed directly on this host):
    python scripts/colab_cache_det2d.py --via local \\
        --model weights/nuimages_10cls_yolo26m_seg.pt --pose-model weights/yolov8s-pose.pt \\
        --imgsz 1280 --out-cache-dir datasets/nuscenes_cvat/cache/det2d_yolo26m_seg_1280

    # Existing HTTP bridge / enterprise GPU microservice:
    python scripts/colab_cache_det2d.py --via http --remote-url http://127.0.0.1:8777 \\
        --out-cache-dir datasets/nuscenes_cvat/cache/det2d_remote
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.det2d_codec import loads_det2d_payload, write_det2d_json_gz  # noqa: E402
from app.modules.lidar_3d.det2d_remote_client import RemoteDet2DClient, pack_image_paths_tar  # noqa: E402
from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_detector2d import Det2D  # noqa: E402

BASELINE_CACHE_DIR = (PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "cache" / "det2d").resolve()
DEFAULT_COLAB_BIN = shutil.which("colab") or "/Library/Frameworks/Python.framework/Versions/3.13/bin/colab"


def _scene_is_cached(cache_dir: Path, pairs: List[Tuple[str, str, Path]], expected_version: Optional[str]) -> bool:
    for tok, cam, _p in pairs:
        f = cache_dir / f"{tok}_{cam}.pkl"
        if not f.is_file():
            return False
        if expected_version:
            try:
                pl = pickle.loads(f.read_bytes())
                if not isinstance(pl, dict) or pl.get("version") != expected_version:
                    return False
            except Exception:
                return False
    return True


def _write_scene_cache(
    cache_dir: Path,
    version: str,
    items: Dict[str, List[Det2D]],
    pairs: List[Tuple[str, str, Path]],
) -> int:
    cache_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for tok, cam, _p in pairs:
        key = f"{tok}_{cam}"
        dets = items.get(key, [])
        dst = cache_dir / f"{tok}_{cam}.pkl"
        dst.write_bytes(pickle.dumps({"version": version, "dets": dets}, protocol=pickle.HIGHEST_PROTOCOL))
        written += 1
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description="Build isolated nuScenes det2d benchmark cache via Colab/HTTP/local.")
    ap.add_argument("--via", choices=["colab", "http", "local"], default="colab")
    ap.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    ap.add_argument("--version-ds", default="v1.0-mini")
    ap.add_argument("--split", default="all", choices=["all", "mini_train", "mini_val"])
    ap.add_argument("--scenes", nargs="*", default=None, help="explicit scene names (overrides --split)")
    ap.add_argument("--out-cache-dir", required=True, type=Path, help="isolated cache directory to populate")
    ap.add_argument("--allow-overwrite-default", action="store_true", help="allow writing into baseline cache/det2d")
    ap.add_argument("--force", action="store_true", help="recompute even if scene cache files already exist")
    ap.add_argument("--save-json-gz", type=Path, default=None, help="optional combined .json.gz archive of all dets")
    ap.add_argument("--cache-version", default=None, help="override version tag stored inside .pkl & manifest")

    # Model options (for --via colab and --via local)
    ap.add_argument("--model", type=Path, default=None, help="local .pt/.onnx model path")
    ap.add_argument("--remote-model", default=None, help="Colab-side weight path/name (e.g. Drive path or yolo26x-seg.pt)")
    ap.add_argument("--model-type", choices=["auto", "yolo", "rtdetr"], default="auto")
    ap.add_argument("--pose-model", default="yolo26x-pose.pt", help="pose model name/path ('' to disable)")
    ap.add_argument("--local-pose-model", type=Path, default=None)
    ap.add_argument("--sam-model", default=None, help="optional SAM 2.1 model (e.g. sam2.1_b.pt / sam2.1_l.pt)")
    ap.add_argument("--local-sam-model", type=Path, default=None)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="--via local device override")

    # Colab options
    ap.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    ap.add_argument("--session", default="vf-cache-det2d")
    ap.add_argument("--gpu", default="T4", choices=["T4", "L4", "G4", "A100", "H100"], help="Colab GPU (T4 is the easiest to get)")
    ap.add_argument("--high-mem", action="store_true")
    ap.add_argument("--keep-session", action="store_true")
    ap.add_argument("--exec-timeout", type=float, default=600.0)

    # HTTP options
    ap.add_argument("--remote-url", default=os.environ.get("AUTOLABEL_DET2D_REMOTE_URL", ""))
    ap.add_argument("--remote-token", default=os.environ.get("AUTOLABEL_DET2D_REMOTE_TOKEN", "") or None)
    args = ap.parse_args()

    out_dir = args.out_cache_dir.expanduser().resolve()
    if out_dir == BASELINE_CACHE_DIR and not args.allow_overwrite_default:
        raise SystemExit(
            f"Refusing to overwrite baseline cache {BASELINE_CACHE_DIR}. "
            "Pick a dedicated --out-cache-dir (e.g. datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280) "
            "or pass --allow-overwrite-default."
        )

    ds = NuScenesMini(dataroot=args.dataroot, version=args.version_ds)
    if args.scenes:
        scene_names = list(args.scenes)
    else:
        tokens = ds.split_sample_tokens(args.split)
        seen = set()
        scene_names = []
        for tok in tokens:
            meta = ds.sample_meta(tok) if hasattr(ds, "sample_meta") else None
            sn = meta["scene_name"] if isinstance(meta, dict) else (getattr(meta, "scene_name", None) or ds.load_sample(tok, load_images=False).scene_name)
            if sn not in seen:
                seen.add(sn)
                scene_names.append(sn)

    pose_arg = args.pose_model.strip() if args.pose_model else None
    colab_runner = None
    http_client = None
    local_bundle = None

    if args.via == "colab":
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
        from colab_gpu_bridge import ColabSessionRunner  # noqa: E402

        colab_runner = ColabSessionRunner(
            colab_bin=args.colab_bin,
            session=args.session,
            gpu=args.gpu,
            local_model=args.model,
            remote_model=args.remote_model,
            model_type=args.model_type,
            pose_model=pose_arg,
            sam_model=args.sam_model,
            local_pose_model=args.local_pose_model,
            local_sam_model=args.local_sam_model,
            default_imgsz=args.imgsz,
            default_conf=args.conf,
            default_max_det=args.max_det,
            batch=args.batch,
            exec_timeout=args.exec_timeout,
            idle_minutes=0.0,
            high_mem=args.high_mem,
        )
    elif args.via == "http":
        if not args.remote_url:
            raise SystemExit("--remote-url is required with --via http")
        http_client = RemoteDet2DClient(
            args.remote_url,
            token=args.remote_token,
            timeout_s=args.exec_timeout,
            imgsz=args.imgsz,
            conf=args.conf,
            max_det=args.max_det,
            enable_pose=bool(pose_arg),
        )
    else:
        from app.modules.lidar_3d.det2d_remote_worker import LoadedWorkerModels  # noqa: E402

        m = str(args.model) if args.model else args.remote_model
        if not m:
            raise SystemExit("--model is required with --via local")
        local_bundle = LoadedWorkerModels(
            m,
            model_type=args.model_type,
            pose_model_path=str(args.local_pose_model) if args.local_pose_model else pose_arg,
            sam_model_path=str(args.local_sam_model) if args.local_sam_model else args.sam_model,
            device=args.device,
        )

    combined_items: Dict[str, List[Det2D]] = {}
    final_version = args.cache_version or ""
    last_meta: Dict[str, Any] = {}
    t_all = time.perf_counter()

    try:
        for sn in scene_names:
            toks = ds.scene_sample_tokens(sn)
            pairs: List[Tuple[str, str, Path]] = []
            for tok in toks:
                for cam, path in sorted(ds.image_paths(tok).items()):
                    pairs.append((tok, cam, Path(path)))

            if not args.force and _scene_is_cached(out_dir, pairs, args.cache_version):
                print(f"[skip] {sn}: all {len(pairs)} camera files already cached in {out_dir.name}", flush=True)
                continue

            t0 = time.perf_counter()
            entries = [(f"{tok}_{cam}", p) for tok, cam, p in pairs]
            if args.via == "local":
                assert local_bundle is not None
                from app.modules.lidar_3d.det2d_codec import decode_det2d  # noqa: E402

                pl = local_bundle.infer_image_paths(
                    entries,
                    imgsz=args.imgsz,
                    conf=args.conf,
                    max_det=args.max_det,
                    batch=args.batch,
                    version=args.cache_version,
                )
                ver = args.cache_version or str(pl["version"])
                items = {k: [decode_det2d(r) for r in rows] for k, rows in pl["items"].items()}
                meta = dict(pl["meta"])
            elif args.via == "http":
                assert http_client is not None
                ver, items, meta = http_client.infer_paths(entries)
                if args.cache_version:
                    ver = args.cache_version
            else:
                assert colab_runner is not None
                with tempfile.TemporaryDirectory(prefix=f"vf_cache_{sn}_") as tmp:
                    tar_path = Path(tmp) / f"{sn}.tar"
                    pack_image_paths_tar(entries, tar_path)
                    gz_bytes = colab_runner.infer_tar_bytes(
                        tar_path.read_bytes(),
                        imgsz=args.imgsz,
                        conf=args.conf,
                        max_det=args.max_det,
                        enable_pose=bool(pose_arg),
                    )
                ver, items, meta = loads_det2d_payload(gz_bytes)
                if args.cache_version:
                    ver = args.cache_version

            n_written = _write_scene_cache(out_dir, ver, items, pairs)
            n_dets = sum(len(v) for v in items.values())
            final_version = ver
            last_meta = meta
            if args.save_json_gz is not None:
                combined_items.update(items)
            print(
                f"[ok] {sn}: {n_written} imgs -> {n_dets} dets in {time.perf_counter() - t0:.1f}s "
                f"(worker={meta.get('elapsed_s', '?')}s, version={ver})",
                flush=True,
            )
    finally:
        if colab_runner is not None and not args.keep_session:
            colab_runner.stop()

    if final_version:
        manifest = {
            "version": final_version,
            "via": args.via,
            "scenes": scene_names,
            "total_elapsed_s": round(time.perf_counter() - t_all, 2),
            "meta": last_meta,
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cache_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[done] Cache manifest written: {out_dir / 'cache_manifest.json'} (version={final_version})", flush=True)
        print(
            f"Evaluate with:\n"
            f"  .venv/bin/python scripts/nuscenes_tune_eval.py --stage eval --cache-dir {out_dir} --cache-only\n"
            f"  .venv/bin/python scripts/guideline_gt_eval.py --stage score --split mini_val --cache-dir {out_dir}",
            flush=True,
        )

    if args.save_json_gz is not None and combined_items:
        write_det2d_json_gz(args.save_json_gz, combined_items, version=final_version, meta=last_meta)
        print(f"[done] Saved portable archive: {args.save_json_gz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
