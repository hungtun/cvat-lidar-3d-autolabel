"""nuScenes ground truth rewritten to the team's annotation guideline, and auto label scored against it.

    python scripts/guideline_gt_eval.py --stage convert            # all 10 v1.0-mini scenes
    python scripts/guideline_gt_eval.py --stage score --split mini_val

``convert`` writes ``datasets/nuscenes_cvat/guideline_gt/<scene>.json`` (boxes per sample token, with the
guideline's class, track id and occluded flag; see ``app/modules/lidar_3d/guideline_gt.py`` for the rules) and a
``summary.json``. Barriers the camera shows as fences are left out with the same CLIP check auto label uses.

``score`` runs auto label on the cached 2D detections of a split, with the same post-processing as the CVAT adapter
(``nuscenes_tune_eval.postprocess_scene``), and scores it along the guideline's reviewer criteria
(``guideline_eval.py``): ``datasets/nuscenes_cvat/eval/guideline_score_<split>.json`` and ``.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import nuscenes_tune_eval as te  # noqa: E402

from app.modules.lidar_3d.barrier_kind import drop_fence_barriers, get_classifier  # noqa: E402
from app.modules.lidar_3d.guideline_eval import GuidelineScore, report_markdown  # noqa: E402
from app.modules.lidar_3d.guideline_gt import convert_scene, scene_summary, size_table_share  # noqa: E402
from app.modules.lidar_3d.heading_camera import cached_image_getter  # noqa: E402
from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_detector2d import resolve_nuscenes_2d_weights  # noqa: E402
from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config  # noqa: E402
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16  # noqa: E402

GT_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "guideline_gt"


def fence_instances(ds: NuScenesMini, tokens: List[str], gts: List[List[Dict[str, Any]]], margin: float) -> set:
    """nuScenes barrier objects the camera shows as a fence or railing (auto label's CLIP check, on the GT)."""
    weights = resolve_nuscenes_2d_weights(PROJECT_ROOT).get("clip")
    if weights is None or margin <= 0.0:
        print("[convert] CLIP weights not found: fences are kept", flush=True)
        return set()
    ids: Dict[str, int] = {}
    preds: Dict[int, List[CuboidPrediction3D]] = {}
    for f, frame_gts in enumerate(gts):
        preds[f] = []
        for g in frame_gts:
            if g["category"] != "barrier":
                continue
            tid = ids.setdefault(g["instance_token"], len(ids) + 1)
            preds[f].append(CuboidPrediction3D(
                cls_type="barrier", cuboid_points=box7_to_cvat_cuboid16(g["box"]), heading_points=None,
                confidence=1.0, track_id=tid, occluded=False, attributes={}, num_pts=int(g["num_lidar_pts"]),
            ))
    if not ids:
        return set()
    kept, _n = drop_fence_barriers(
        preds,
        {f: ds.build_frame_calib(tok) for f, tok in enumerate(tokens)},
        cached_image_getter(lambda f, cam: ds.image_paths(tokens[f]).get(cam)),
        get_classifier(str(weights)),
        fence_margin=margin,
    )
    left = {p.track_id for ps in kept.values() for p in ps}
    return {inst for inst, tid in ids.items() if tid not in left}


def stage_convert(ds: NuScenesMini, scenes: List[str], gt_dir: Path = GT_DIR) -> None:
    cfg = load_tuned_config()
    gt_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {}
    for name in scenes:
        t0 = time.time()
        tokens = ds.scene_sample_tokens(name)
        gts = [ds.load_gt(tok) for tok in tokens]
        fences = fence_instances(ds, tokens, gts, cfg.barrier_fence_margin)
        scene = convert_scene(list(enumerate(gts)), drop_instances=fences)
        out = {
            "scene": name,
            "guideline": "3D_Cuboid_Annotation_Guideline_V1",
            "frames": [{"index": f, "token": tokens[f], "boxes": scene.frames[f]} for f in range(len(tokens))],
        }
        (gt_dir / f"{name}.json").write_text(json.dumps(out), encoding="utf-8")
        summary[name] = {**scene_summary(scene), "fence_barrier_objects": len(fences),
                         "share_in_size_table": size_table_share(scene)}
        print(f"[convert] {name}: {summary[name]['boxes']} boxes, {summary[name]['tracks']} tracks, "
              f"{summary[name]['occluded_boxes']} occluded ({time.time() - t0:.1f}s)", flush=True)
    (gt_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def load_gt_by_token(gt_dir: Path = GT_DIR) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(gt_dir.glob("scene-*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for fr in data["frames"]:
            out[fr["token"]] = fr["boxes"]
    return out


def stage_score(
    ds: NuScenesMini,
    split: str,
    *,
    cache_dir: Path | None = None,
    out_dir: Path | None = None,
    cache_version: str | None = None,
    cache_only: bool = False,
    config_path: Path | None = None,
) -> Dict[str, Any]:
    gt_by_token = load_gt_by_token()
    if not gt_by_token:
        raise SystemExit("No guideline GT: run --stage convert first.")
    cfg = load_tuned_config(config_path) if config_path is not None else load_tuned_config()
    eff_cache = cache_dir if cache_dir is not None else te.CACHE_DIR
    eff_out = out_dir if out_dir is not None else te.EVAL_DIR
    te._load_priors_into_cfg(cfg, te.EVAL_DIR)
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
    pre = te._preload_cached_samples(
        ds,
        ds.split_sample_tokens(split),
        eff_cache,
        cache_version=cache_version,
        cache_only=cache_only,
    )
    scenes: Dict[str, list] = {}
    for fidx, tok, smp, dets, _gts in pre:
        scenes.setdefault(smp.scene_name, []).append((fidx, tok, smp, dets))
    score = GuidelineScore()
    for name, items in scenes.items():
        missing = [tok for _f, tok, _s, _d in items if tok not in gt_by_token]
        if missing:
            raise SystemExit(f"{name}: no guideline GT for {len(missing)} samples; run --stage convert.")
        t0 = time.time()
        seq = pipeline.process_sequence([(f, s.points, s.calib, d) for f, _t, s, d in items],
                                        global_confidence_floor=0.0)
        seq = te.postprocess_scene(ds, cfg, items, seq)
        score.add_scene(name, seq, {f: gt_by_token[tok] for f, tok, _s, _d in items})
        print(f"[score] {name}: {len(items)} frames ({time.time() - t0:.1f}s)", flush=True)
    rep = score.report()
    eff_out.mkdir(parents=True, exist_ok=True)
    (eff_out / f"guideline_score_{split}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = report_markdown(rep, f"Auto label vs guideline GT ({split})")
    (eff_out / f"guideline_score_{split}.md").write_text(md, encoding="utf-8")
    print(md)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", required=True, choices=["convert", "score"])
    ap.add_argument("--split", default="mini_val", help="score: mini_val, mini_train or all")
    ap.add_argument("--scenes", nargs="*", help="convert: these scenes only (default: all)")
    ap.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    ap.add_argument("--cache-dir", type=Path, default=te.CACHE_DIR)
    ap.add_argument("--out-dir", type=Path, default=te.EVAL_DIR)
    ap.add_argument("--cache-version", default=None)
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--ds-version", default="v1.0-mini", help="metadata folder under --dataroot")
    ap.add_argument("--gt-dir", type=Path, default=GT_DIR, help="convert: write the guideline GT here")
    args = ap.parse_args()
    ds = NuScenesMini(dataroot=args.dataroot, version=args.ds_version)
    if args.stage == "convert":
        stage_convert(ds, args.scenes or ds.scene_names(), args.gt_dir)
    else:
        stage_score(
            ds,
            args.split,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            cache_version=args.cache_version,
            cache_only=args.cache_only,
            config_path=args.config,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
