#!/usr/bin/env python3
"""Seconds per cuboid on CVAT: drawing by hand, reviewing the algorithm's boxes, reviewing the model's boxes.

Three short clips of scene-0103 (no model was trained on it), three ways to label each, so nine tasks:

    manual      an empty task
    algorithm   prelabels with both self-trained 3D models off (geometry + Orient Anything headings)
    model       prelabels of the current pipeline

One person labels three tasks, a different clip and a different way each time, in the order of ``ORDERS``: nobody
sees a clip twice, and over three people every clip is done in every way. The point clouds are cut at 30 m, so "label
everything you see" means the same for everybody.

    python scripts/timing_study.py prelabels      # run both pipelines (a few minutes, CPU)
    python scripts/timing_study.py tasks          # create the CVAT project and its nine tasks
    python scripts/timing_study.py report         # time from the review log, quality against the GT

The time is the ``work`` time of the review log (``app/pipeline/review_log.py``): active in the job, pauses over 20 s
left out. ``report`` scores the labels too, because a fast job with wrong boxes is not a saving.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (PROJECT_ROOT, PROJECT_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from app.modules.lidar_3d import guideline as gl  # noqa: E402
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7  # noqa: E402

SCENE = "scene-0103"
CLIPS: Dict[str, Tuple[int, int]] = {"A": (15, 19), "B": (20, 24), "C": (25, 29)}   # first and last sample, 5 frames
WAYS = ("manual", "algorithm", "model")
WAY_NAMES = {"manual": "Vẽ tay", "algorithm": "Duyệt nhãn thuật toán", "model": "Duyệt nhãn có model"}
# Person -> tasks in working order. Each way is once first, once second and once third.
ORDERS: Dict[int, Tuple[Tuple[str, str], ...]] = {
    1: (("manual", "A"), ("algorithm", "B"), ("model", "C")),
    2: (("algorithm", "C"), ("model", "A"), ("manual", "B")),
    3: (("model", "B"), ("manual", "C"), ("algorithm", "A")),
}
# At 20 m the two prelabel sets are equally good (the model helps where points are few), which would say nothing about
# the model; the guideline's full 40-50 m takes over an hour by hand. 30 m keeps sparse objects (28 % of the boxes).
RADIUS_M = 30.0
EDGE_M = 1.5            # objects this close to the cut may be half visible: not scored either way
PROJECT_NAME = "N1-01B đo thời gian gán nhãn"
OUT_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "timing_study"


def in_reach(box: Sequence[float], margin: float = 0.0) -> bool:
    return math.hypot(box[0], box[1]) <= RADIUS_M + margin


# --- Prelabels -----------------------------------------------------------------------------------------------


def algorithm_overrides(raw: Dict[str, Any]) -> Dict[str, Any]:
    """The tuned config without the two self-trained 3D models, with the size rules tuned for that case."""
    cfg = json.loads(json.dumps(raw))
    cfg.update(enable_frustum_pointnet=False, camera_heading_backend="orient_anything", prior_size_classes=[])
    cfg["size_floor_factors"]["car"] = [1.0, 0.95, 1.0]
    return cfg


def stage_prelabels(a: argparse.Namespace) -> None:
    import nuscenes_tune_eval as te
    from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini
    from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config
    from app.modules.lidar_3d.sequence_postprocess import drop_low_score_tracks

    ds = NuScenesMini(a.dataroot, "v1.0-mini")
    pre = te._preload_cached_samples(ds, ds.scene_sample_tokens(SCENE), a.cache_dir, cache_version=None, cache_only=True)
    items = [(f, tok, smp, dets) for f, tok, smp, dets, _g in pre]
    raw = json.loads((PROJECT_ROOT / "app/modules/lidar_3d/nuscenes_tuned_config.json").read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, Dict[int, List[Dict[str, Any]]]] = {}
    for way, conf in (("algorithm", algorithm_overrides(raw)), ("model", raw)):
        path = OUT_DIR / f"config_{way}.json"
        path.write_text(json.dumps(conf, indent=2, ensure_ascii=False), encoding="utf-8")
        cfg = load_tuned_config(path, guideline_profile="vf_guideline")
        te._load_priors_into_cfg(cfg, te.EVAL_DIR)
        seq = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg).process_sequence(
            [(f, s.points, s.calib, d) for f, _t, s, d in items], global_confidence_floor=0.0)
        seq = te.postprocess_scene(ds, cfg, items, seq)
        seq, _, _ = drop_low_score_tracks(seq, cfg.label_min_track_score, calibrated=cfg.enable_track_conf_calibration)
        out[way] = {f: [{"track_id": p.track_id, "label": gl.guideline_class(p.cls_type), "occluded": bool(p.occluded),
                         "points": [float(v) for v in p.cuboid_points], "confidence": float(p.confidence)}
                        for p in seq.get(f, []) if gl.guideline_class(p.cls_type)] for f, *_ in items}
        print(f"[{way}] {sum(len(v) for v in out[way].values())} boxes on {len(items)} frames", flush=True)
    (OUT_DIR / "prelabels.pkl").write_bytes(pickle.dumps(out))


def clip_tracks(frames: Dict[int, List[Dict[str, Any]]], first: int, last: int) -> List[Dict[str, Any]]:
    """CVAT tracks (label names, clip frame numbers) of the prelabels within reach."""
    rows: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for f in range(first, last + 1):
        for p in frames.get(f, []):
            if in_reach(cvat_cuboid_to_box7(p["points"])):
                rows[int(p["track_id"])].append((f - first, p))
    tracks = []
    for _tid, seen in sorted(rows.items()):
        shapes = []
        for i, (f, p) in enumerate(seen):
            kf = {"type": "cuboid", "frame": f, "points": p["points"], "occluded": p["occluded"], "outside": False,
                  "z_order": 0, "rotation": 0.0, "attributes": []}
            shapes.append(kf)
            nxt = seen[i + 1][0] if i + 1 < len(seen) else None
            if nxt != f + 1 and f + 1 <= last - first:
                shapes.append({**kf, "frame": f + 1, "outside": True})
        tracks.append({"label": seen[0][1]["label"], "frame": seen[0][0], "group": 0, "source": "auto",
                       "attributes": [], "shapes": shapes})
    return tracks


# --- CVAT tasks ----------------------------------------------------------------------------------------------


def _client() -> Any:
    from app.config import load_settings
    from app.cvat.client import CVATClient

    s = load_settings(root_dir=PROJECT_ROOT)
    return s, CVATClient(s.cvat_host, username=s.cvat_username, password=s.cvat_password, token=s.cvat_token,
                         org=s.cvat_org, verify_ssl=s.cvat_verify_ssl)


def stage_tasks(a: argparse.Namespace) -> None:
    from cvat_sdk import make_client
    from cvat_sdk.api_client import models

    from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini
    from app.modules.lidar_3d.nuscenes_profile import build_nuscenes_pcd_bytes

    plan_path = OUT_DIR / "plan.json"
    if plan_path.is_file():
        raise SystemExit(f"{plan_path} exists: the tasks were created already. Delete the project in CVAT and this "
                         "file to start again.")
    prelabels = pickle.loads((OUT_DIR / "prelabels.pkl").read_bytes())
    ds = NuScenesMini(a.dataroot, "v1.0-mini")
    tokens = ds.scene_sample_tokens(SCENE)
    s, api = _client()
    plan: Dict[str, Any] = {"scene": SCENE, "radius_m": RADIUS_M, "tasks": []}
    with tempfile.TemporaryDirectory() as tmp, make_client(
        s.cvat_host, credentials=(s.cvat_username, s.cvat_password)
    ) as client:
        if s.cvat_org:
            client.organization_slug = s.cvat_org
        zips = {}
        for clip, (first, last) in CLIPS.items():
            zips[clip] = Path(tmp) / f"clip_{clip}.zip"
            with zipfile.ZipFile(zips[clip], "w", zipfile.ZIP_DEFLATED) as zf:
                for f in range(first, last + 1):
                    stem = f"{SCENE}_{f:03d}"        # same names as the scene's own task, so its calibration is found
                    smp = ds.load_sample(tokens[f], load_images=False)
                    pts = smp.points[np.hypot(smp.points[:, 0], smp.points[:, 1]) <= RADIUS_M]
                    zf.writestr(f"pointcloud/{stem}.pcd", build_nuscenes_pcd_bytes(pts, smp.calib))
                    for cam, img in ds.image_paths(tokens[f]).items():
                        zf.write(img, arcname=f"related_images/{stem}_pcd/{cam}{img.suffix.lower()}")
        project = client.projects.create(models.ProjectWriteRequest(
            name=PROJECT_NAME, labels=[models.PatchedLabelRequest(name=c, type="cuboid") for c in gl.CLASSES]))
        plan["project_id"] = int(project.id)
        for person, order in ORDERS.items():
            for step, (way, clip) in enumerate(order, 1):
                # The name does not say which prelabels these are: knowing it would change how hard people check.
                kind = "Vẽ tay" if way == "manual" else "Duyệt nhãn máy"
                name = f"Người {person} · bài {step} · {kind} · đoạn {clip}"
                task = client.tasks.create_from_data(
                    spec=models.TaskWriteRequest(name=name, project_id=project.id), resources=[str(zips[clip])],
                    data_params={"image_quality": 95, "sorting_method": "natural"})
                job_id = int(task.get_jobs()[0].id)
                n = 0
                if way != "manual":
                    ids = {str(l["name"]): int(l["id"]) for l in api.get_job_labels(job_id)}
                    tracks = clip_tracks(prelabels[way], *CLIPS[clip])
                    for t in tracks:
                        t["label_id"] = ids[t.pop("label")]
                    api.patch_job_annotations(job_id, "create", {"version": 0, "tags": [], "shapes": [], "tracks": tracks})
                    n = len(tracks)
                plan["tasks"].append({"person": person, "step": step, "way": way, "clip": clip,
                                      "task_id": int(task.id), "job_id": job_id, "prelabel_tracks": n})
                plan_path.write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
                print(f"task #{task.id} job #{job_id}: {name} ({n} prelabel tracks)", flush=True)
    api.close()


# --- Report --------------------------------------------------------------------------------------------------


def boxes_per_frame(ann: Dict[str, Any], names: Dict[int, str], n_frames: int) -> Dict[int, List[Dict[str, Any]]]:
    """Every visible cuboid per frame, interpolated frames included (CVAT's API only returns the keyframes)."""
    out: Dict[int, List[Dict[str, Any]]] = {f: [] for f in range(n_frames)}
    for i, sh in enumerate(ann.get("shapes") or []):
        if sh["type"] == "cuboid" and not sh.get("outside"):
            out[sh["frame"]].append({"track_id": -1 - i, "label": names[sh["label_id"]], "box": cvat_cuboid_to_box7(sh["points"])})
    for tid, tr in enumerate(ann.get("tracks") or [], 1):
        kfs = sorted((k for k in tr["shapes"] if k["type"] == "cuboid"), key=lambda k: k["frame"])
        for k, nxt in zip(kfs, [*kfs[1:], None]):
            if k.get("outside"):
                continue
            a = np.asarray(cvat_cuboid_to_box7(k["points"]), dtype=float)
            end = n_frames if nxt is None else nxt["frame"]
            # Towards an "outside" keyframe the box stays as it was.
            b = a if nxt is None or nxt.get("outside") else np.asarray(cvat_cuboid_to_box7(nxt["points"]), dtype=float)
            turn = (b[6] - a[6] + math.pi) % (2 * math.pi) - math.pi
            for f in range(k["frame"], min(end, n_frames)):
                t = 0.0 if nxt is None else (f - k["frame"]) / (nxt["frame"] - k["frame"])
                box = a + t * (b - a)
                box[6] = a[6] + t * turn
                out[f].append({"track_id": tid, "label": names[tr["label_id"]], "box": [float(v) for v in box]})
    return out


def score_clip(boxes: Dict[int, List[Dict[str, Any]]], gt: Dict[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Quality of one labelled clip against the guideline GT, within the cut of the point cloud."""
    from app.modules.lidar_3d.guideline_eval import GuidelineScore
    from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16

    # Boxes near the cut count when they match something and are never held against the annotator.
    inner = {f: [g for g in v if in_reach(g["box"], -EDGE_M)] for f, v in gt.items()}
    edge = {f: [g for g in v if not in_reach(g["box"], -EDGE_M)] for f, v in gt.items()}
    preds = {}
    for f, rows in boxes.items():
        preds[f] = [
            CuboidPrediction3D(cls_type=b["label"], cuboid_points=box7_to_cvat_cuboid16(np.asarray(b["box"])),
                               heading_points=None, confidence=1.0, track_id=b["track_id"], occluded=False, attributes={})
            for b in rows
            if in_reach(b["box"], -EDGE_M) and not any(
                math.hypot(b["box"][0] - g["box"][0], b["box"][1] - g["box"][1]) < 1.0 for g in edge[f])
        ]
    s = GuidelineScore()
    s.add_scene("clip", preds, inner)
    rep = s.report()
    good = sum(r["kind"] == "tp" and r["iou"] >= 0.5 for r in s.rows)
    return {
        "gt_boxes": rep["gt_boxes"], "recall": rep[gl.TAXONOMY]["recall"], "precision": rep[gl.TAXONOMY]["precision"],
        "iou_mean": rep[gl.CUBOID].get("iou_3d_mean"), "boxes_iou_050": good,
        "size_ok": rep[gl.CUBOID].get("size_within_tolerance"), "flipped": rep[gl.HEADING].get("flipped_share"),
        "usable_loose": rep["usable_boxes"]["loose"]["share_of_matched"],
    }


def stage_report(a: argparse.Namespace) -> None:
    import guideline_gt_eval as gge
    from app.modules.lidar_3d.nuscenes_dataset import NuScenesMini
    from app.pipeline.review_log import ReviewLogStore, summarize

    plan = json.loads((OUT_DIR / "plan.json").read_text(encoding="utf-8"))
    ds = NuScenesMini(a.dataroot, "v1.0-mini")
    tokens, gt_all = ds.scene_sample_tokens(SCENE), gge.load_gt_by_token()
    s, api = _client()
    store = ReviewLogStore(s.workspaces_dir)
    rows: List[Dict[str, Any]] = []
    for t in plan["tasks"]:
        first, last = CLIPS[t["clip"]]
        n = last - first + 1
        names = {int(l["id"]): str(l["name"]) for l in api.get_job_labels(t["job_id"])}
        boxes = boxes_per_frame(api.get_job_annotations(t["job_id"]), names, n)
        q = score_clip(boxes, {f: gt_all[tokens[first + f]] for f in range(n)})
        log = summarize(store.read(t["job_id"]))
        rows.append({**t, "work_s": log["work_s"], "draw_s": log["draw_s"],
                     "boxes": sum(len(v) for v in boxes.values()), **q})
    api.close()
    md = render(rows, a.min_work)
    (OUT_DIR / "report.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "report.md").write_text(md, encoding="utf-8")
    print(md)


def render(rows: List[Dict[str, Any]], min_work_s: float) -> str:
    def f(v: Optional[float], d: int = 1, pct: bool = False) -> str:
        return "—" if v is None else f"{100 * v:.{d}f}%" if pct else f"{v:.{d}f}"

    done = [r for r in rows if r["work_s"] >= min_work_s and r["boxes"]]
    lines = ["# Thời gian gán nhãn trên CVAT", "",
             f"Đã làm {len(done)}/{len(rows)} bài. Thời gian là lúc có thao tác trong job, bỏ khoảng dừng trên 20 giây. "
             f"Vật trong {RADIUS_M:.0f} m, {SCENE}. \"Hộp đúng\" là hộp có IoU 3D ≥ 0,5 với GT.", "",
             "| Cách | Bài | Phút | Hộp | Giây / hộp | Giây / hộp đúng | Recall | Precision | IoU 3D | Size đạt | Lật |",
             "| --- |" + " ---: |" * 10]
    per: Dict[str, float] = {}
    for way in WAYS:
        g = [r for r in done if r["way"] == way]
        if not g:
            lines.append(f"| {WAY_NAMES[way]} | 0 |" + " — |" * 9)
            continue
        work, n, good = (sum(r[k] for r in g) for k in ("work_s", "boxes", "boxes_iou_050"))
        per[way] = work / good if good else float("nan")

        def mean(k: str) -> Optional[float]:
            v = [r[k] for r in g if r[k] is not None]
            return float(np.mean(v)) if v else None

        lines.append(f"| {WAY_NAMES[way]} | {len(g)} | {work / 60:.1f} | {n} | {work / n:.1f} | {f(per[way])} | "
                     f"{f(mean('recall'), 1, True)} | {f(mean('precision'), 1, True)} | {f(mean('iou_mean'), 3)} | "
                     f"{f(mean('size_ok'), 1, True)} | {f(mean('flipped'), 1, True)} |")
    if per.get("manual"):
        lines += [""] + [f"- {WAY_NAMES[w]} so với vẽ tay: {100 * (per[w] / per['manual'] - 1):+.0f}% giây mỗi hộp đúng."
                         for w in ("algorithm", "model") if w in per]
    people = {r["person"] for r in done}
    if len(done) < len(rows):
        lines += ["", f"Mới có {len(people)} người, nên chênh lệch còn lẫn khác biệt giữa người và giữa các đoạn."]
    lines += ["", "| Người | Bài | Cách | Đoạn | Job | Phút | Phút ở chế độ vẽ | Hộp | Hộp đúng | GT |",
              "| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    lines += [f"| {r['person']} | {r['step']} | {WAY_NAMES[r['way']]} | {r['clip']} | {r['job_id']} | "
              f"{r['work_s'] / 60:.1f} | {r['draw_s'] / 60:.1f} | {r['boxes']} | {r['boxes_iou_050']} | {r['gt_boxes']} |"
              for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["prelabels", "tasks", "report"])
    p.add_argument("--dataroot", type=Path, default=PROJECT_ROOT / "datasets" / "nuscenes")
    p.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "datasets/nuscenes_cvat/cache/det2d_yolo26x_seg_1280")
    p.add_argument("--min-work", type=float, default=60.0, help="Jobs with less active time (s) count as not done.")
    a = p.parse_args()
    {"prelabels": stage_prelabels, "tasks": stage_tasks, "report": stage_report}[a.stage](a)


if __name__ == "__main__":
    main()
