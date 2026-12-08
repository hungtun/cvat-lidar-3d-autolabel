#!/usr/bin/env python3
"""Measure the annotation tools on nuScenes-mini GT (docs/VINFAST_TOOLS_PLAN.md, sections 3 and 6).

Every measurement starts from ground-truth boxes, damages them the way an annotator or the auto label
pipeline would, runs the tool, and compares the result with the ground truth:

``ground``   shift each box up or down by 0.3-1.5 m, run Fit ground; share of boxes whose bottom ends
             within 10 cm of the GT bottom, by ground source.
``snap``     move the centre +/-0.5 m, turn yaw +/-15 deg, scale the size +/-20 %; run Snap; centre error,
             IoU, ASE, AOE before and after.
``track``    damage every frame of GT tracks; run Snap the sequence; ADE / ASE / AOE before and after.
``checkid``  cut GT tracks (drop 5-20 frames, new ID after the gap); precision / recall of the CheckID
             merge proposals.

Tune on the mini train scenes, report on all of them and on the two val scenes (``--scenes val``).

``--gt guideline`` measures against the nuScenes GT rewritten to the annotation guideline
(``scripts/guideline_gt_eval.py --stage convert``): 8 classes, riders inside the Two_wheels box, the guideline's
ranges, and its track ids (an object hidden more than 6 frames comes back as a new track). Without it the raw
nuScenes GT is used.

    .venv/bin/python scripts/eval_tools.py ground --scenes train
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.modules.lidar_3d.nuscenes_dataset import MINI_TRAIN_SCENES, MINI_VAL_SCENES, NuScenesMini  # noqa: E402
from app.modules.lidar_3d.nuscenes_eval import _orientation_error_aoe, _scale_error_ase  # noqa: E402
from app.modules.lidar_3d.nuscenes_tracker import bev_oriented_overlap  # noqa: E402
from app.modules.lidar_3d.tools import ground  # noqa: E402
from app.modules.lidar_3d.tools.snap import SnapConfig, snap_box  # noqa: E402
from app.modules.lidar_3d.tools.boxes import bottom_centre  # noqa: E402
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud  # noqa: E402
from app.modules.lidar_3d.tools.base import ToolBox, ToolContext, ToolInput  # noqa: E402
from app.modules.lidar_3d.tools.boxes import box9_to_points, points_to_box9  # noqa: E402

DATAROOT = PROJECT_ROOT / "datasets" / "nuscenes"
GUIDELINE_GT_DIR = PROJECT_ROOT / "datasets" / "nuscenes_cvat" / "guideline_gt"


@dataclass
class GTBox:
    frame: int
    category: str
    box9: np.ndarray     # LiDAR frame, pitch = roll = 0
    instance: str
    n_points: int


@dataclass
class Scene:
    name: str
    clouds: Dict[int, FrameCloud]
    gt: Dict[int, List[GTBox]]


def _guideline_gt(name: str) -> Dict[str, List[Dict[str, Any]]]:
    """Guideline GT boxes of a scene by sample token, in ``load_gt`` form: the class as a lower-case label
    (``two_wheels``...) and the guideline track as the instance."""
    path = GUIDELINE_GT_DIR / f"{name}.json"
    if not path.is_file():
        raise SystemExit(f"No guideline GT for {name}: run scripts/guideline_gt_eval.py --stage convert")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {fr["token"]: [{"category": b["label"].lower(), "box": b["box"], "num_lidar_pts": b["num_lidar_pts"],
                           "instance_token": f"{name}#{b['track_id']}"} for b in fr["boxes"]]
            for fr in data["frames"]}


def load_scene(ds: NuScenesMini, name: str, max_frames: Optional[int] = None, gt_source: str = "nuscenes") -> Scene:
    clouds: Dict[int, FrameCloud] = {}
    gt: Dict[int, List[GTBox]] = {}
    guideline = _guideline_gt(name) if gt_source == "guideline" else None
    for i, token in enumerate(ds.scene_sample_tokens(name, max_samples=max_frames)):
        sample = ds.load_sample(token, load_images=False)
        pts = np.ascontiguousarray(sample.points[:, :3], dtype=np.float32)
        clouds[i] = FrameCloud(job_id=0, frame=i, points=pts, pose=np.asarray(sample.calib.T_lidar_to_global))
        boxes = []
        for obj in (guideline[token] if guideline is not None else ds.load_gt(token)):
            b = [float(v) for v in obj["box"]]
            boxes.append(GTBox(
                frame=i, category=obj["category"], box9=np.array(b + [0.0, 0.0]),
                instance=obj["instance_token"], n_points=int(obj["num_lidar_pts"]),
            ))
        gt[i] = boxes
    return Scene(name, clouds, gt)


def scene_names(which: str) -> List[str]:
    if which == "train":
        return list(MINI_TRAIN_SCENES)
    if which == "val":
        return list(MINI_VAL_SCENES)
    if which == "all":
        return list(MINI_TRAIN_SCENES) + list(MINI_VAL_SCENES)
    return [s.strip() for s in which.split(",") if s.strip()]


def pct(n: int, d: int) -> str:
    return f"{100.0 * n / d:5.1f}%" if d else "   - "


# --------------------------------------------------------------------------------------
# ground
# --------------------------------------------------------------------------------------


def make_ground_config(overrides: Sequence[str]) -> ground.GroundConfig:
    cfg = ground.GroundConfig()
    for item in overrides:
        key, _, value = item.partition("=")
        current = getattr(cfg, key)
        setattr(cfg, key, type(current)(value))
    return cfg


def eval_ground(scenes: Sequence[Scene], args: argparse.Namespace) -> Dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    cfg = make_ground_config(args.set)
    rows: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for scene in scenes:
        frames = sorted(scene.clouds)
        datum_cache: Dict[int, Dict[int, ground.DatumPlane]] = {}
        for f in frames:
            cloud = scene.clouds[f]

            def neighbours(f: int = f) -> List[Tuple[FrameCloud, ground.DatumPlane]]:
                near = {g: scene.clouds[g] for g in frames if abs(g - f) <= cfg.neighbour_frames}
                if f not in datum_cache:
                    datum_cache[f] = ground.datum_plane_corrections(near, f, cfg)
                corr = datum_cache[f]
                return [(near[g], corr[g]) for g in sorted(near) if g != f and g in corr]

            for gt in scene.gt[f]:
                dist = math.hypot(gt.box9[0], gt.box9[1])
                if gt.n_points < args.min_points or dist > args.max_range:
                    continue
                shift = rng.uniform(0.3, 1.5) * rng.choice([-1.0, 1.0])
                damaged = gt.box9.copy()
                damaged[2] += shift
                others = [o.box9 for o in scene.gt[f] if o is not gt]
                res = ground.fit_ground(damaged, cloud, neighbours=neighbours, cfg=cfg, exclude=others)
                # Where the tool lands when it starts from the GT box: the shift should not change it.
                ref = ground.fit_ground(gt.box9, cloud, neighbours=neighbours, cfg=cfg, exclude=others)
                gt_bottom = float(gt.box9[2] - gt.box9[5] / 2)
                end = damaged if res.box9 is None else res.box9
                err = abs(float(bottom_centre(end)[2]) - gt_bottom)
                ref_end = gt.box9 if ref.box9 is None else ref.box9
                recovered = abs(float(bottom_centre(end)[2]) - float(bottom_centre(ref_end)[2])) < 0.10
                rows.append({
                    "scene": scene.name, "frame": f, "category": gt.category, "dist": dist,
                    "source": res.source or "none", "err": err, "shift": shift, "recovered": recovered,
                    "why": res.why_not(), "kerb": "kerb" in res.detail,
                    "roll_deg": abs(math.degrees(res.roll)),
                })
    elapsed = time.perf_counter() - started
    errs = np.array([r["err"] for r in rows])
    ok = errs < 0.10
    print(f"\nFit ground: {len(rows)} boxes, {elapsed:.1f} s ({1000 * elapsed / max(1, len(rows)):.1f} ms/box)")
    rec = np.array([r["recovered"] for r in rows])
    print(f"  |dz bottom| < 10 cm vs GT: {pct(int(ok.sum()), len(rows))}   median {np.median(errs) * 100:.1f} cm   "
          f"p90 {np.percentile(errs, 90) * 100:.1f} cm")
    print(f"  same result as from the GT box (within 10 cm): {pct(int(rec.sum()), len(rows))}")
    kerb = [r for r in rows if r["kerb"]]
    if kerb:
        ek = np.array([r["err"] for r in kerb])
        print(f"  kerb (3b): {len(kerb)} boxes rolled, <10 cm {pct(int((ek < 0.10).sum()), len(kerb))}, "
              f"median roll {np.median([r['roll_deg'] for r in kerb]):.1f} deg")
        by_cat: Dict[str, int] = {}
        for r in kerb:
            by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        print("    " + ", ".join(f"{k} {n}" for k, n in sorted(by_cat.items(), key=lambda kv: -kv[1])))
    print("  by source:")
    for src in list(ground.SOURCES) + ["none"]:
        sel = [r for r in rows if r["source"] == src]
        if not sel:
            continue
        e = np.array([r["err"] for r in sel])
        print(f"    {src:5s} {len(sel):6d} boxes ({pct(len(sel), len(rows))})   <10 cm {pct(int((e < 0.10).sum()), len(sel))}"
              f"   median {np.median(e) * 100:5.1f} cm")
    print("  by class:")
    for cat in sorted({r["category"] for r in rows}):
        e = np.array([r["err"] for r in rows if r["category"] == cat])
        print(f"    {cat:22s} {len(e):6d}   <10 cm {pct(int((e < 0.10).sum()), len(e))}")
    print("  by range:")
    for lo, hi in ((0, 20), (20, 35), (35, 50), (50, 80)):
        e = np.array([r["err"] for r in rows if lo <= r["dist"] < hi])
        if len(e):
            print(f"    {lo:2d}-{hi:2d} m {len(e):6d}   <10 cm {pct(int((e < 0.10).sum()), len(e))}")
    if args.verbose:
        worst = sorted(rows, key=lambda r: -r["err"])[:15]
        for r in worst:
            print(f"    worst {r['scene']} f{r['frame']} {r['category']} {r['dist']:.0f} m {r['source']} "
                  f"err {r['err']:.2f} shift {r['shift']:+.2f} {r['why']}")
    return {
        "boxes": len(rows),
        "within_10cm": float(ok.mean()) if len(rows) else 0.0,
        "recovered": float(rec.mean()) if len(rows) else 0.0,
        "median_cm": float(np.median(errs) * 100) if len(rows) else 0.0,
        "kerb_boxes": sum(1 for r in rows if r["kerb"]),
        "by_source": {
            src: {
                "boxes": len(sel := [r for r in rows if r["source"] == src]),
                "within_10cm": float(np.mean([r["err"] < 0.10 for r in sel])) if sel else 0.0,
            }
            for src in list(ground.SOURCES) + ["none"]
        },
    }


# --------------------------------------------------------------------------------------
# snap
# --------------------------------------------------------------------------------------


def damage(box9: np.ndarray, rng: np.random.Generator, centre_m: float = 0.5, yaw_deg: float = 15.0,
           size: float = 0.2) -> np.ndarray:
    out = box9.copy()
    out[0] += rng.uniform(-centre_m, centre_m)
    out[1] += rng.uniform(-centre_m, centre_m)
    out[6] += math.radians(rng.uniform(-yaw_deg, yaw_deg))
    out[3:6] *= 1.0 + rng.uniform(-size, size, 3)
    return out


def box_errors(box: np.ndarray, gt: GTBox) -> Dict[str, float]:
    iou, _ios = bev_oriented_overlap(box[:7], gt.box9[:7])
    return {
        "centre": math.hypot(box[0] - gt.box9[0], box[1] - gt.box9[1]),
        "iou": iou,
        "ase": _scale_error_ase(box, gt.box9),
        "aoe": math.degrees(_orientation_error_aoe(box[6], gt.box9[6], gt.category)),
    }


def eval_snap(scenes: Sequence[Scene], args: argparse.Namespace) -> Dict[str, Any]:
    rng = np.random.default_rng(args.seed)
    gcfg = make_ground_config(args.set)
    cfg = SnapConfig()
    rows: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for scene in scenes:
        for f in sorted(scene.clouds)[:: args.stride]:
            cloud = scene.clouds[f]
            for gt in scene.gt[f]:
                dist = math.hypot(gt.box9[0], gt.box9[1])
                if gt.n_points < args.min_points or dist > args.max_range:
                    continue
                start = damage(gt.box9, rng, size=args.size_damage)
                others = [o.box9 for o in scene.gt[f] if o is not gt]
                before = box_errors(start, gt)
                before["swallow"] = any(bev_oriented_overlap(start[:7], o[:7])[1] > 0.3 for o in others)
                row: Dict[str, Any] = {"scene": scene.name, "frame": f, "category": gt.category, "dist": dist,
                                       "n_points": gt.n_points, "before": before}
                for mode in ("keep", "measure"):
                    res = snap_box(start, gt.category, cloud, measure=mode == "measure", exclude=others,
                                   cfg=cfg, gcfg=gcfg)
                    end = start if res.box9 is None else res.box9
                    err = box_errors(end, gt)
                    # Swallowed a neighbour: the snapped box covers another GT box more than the GT box does.
                    err["swallow"] = any(bev_oriented_overlap(end[:7], o[:7])[1] > 0.3 for o in others)
                    err["note"] = res.note
                    row[mode] = err
                rows.append(row)
    elapsed = time.perf_counter() - started
    print(f"\nSnap: {len(rows)} boxes (GT with >= {args.min_points} points, <= {args.max_range:.0f} m), "
          f"{elapsed:.1f} s ({1000 * elapsed / max(1, len(rows)) / 2:.1f} ms per snap)")

    def line(name: str, items: List[Dict[str, Any]], key: str) -> str:
        c = np.array([r[key]["centre"] for r in items])
        iou = np.array([r[key]["iou"] for r in items])
        ase = np.array([r[key]["ase"] for r in items])
        aoe = np.array([r[key]["aoe"] for r in items])
        sw = sum(1 for r in items if r[key].get("swallow"))
        return (f"  {name:16s} centre<0.3 m {pct(int((c < 0.3).sum()), len(c))}  median {np.median(c):.2f} m  "
                f"BEV IoU {np.mean(iou):.2f}  ASE {np.mean(ase):.3f}  AOE {np.median(aoe):4.1f}°  overlaps {sw}")

    for title, items in [("all", rows)] + [
        (f"{lo}-{hi} pts", [r for r in rows if lo <= r["n_points"] < hi]) for lo, hi in ((5, 20), (20, 100), (100, 10**6))
    ] + [(cat, [r for r in rows if r["category"] == cat]) for cat in sorted({r["category"] for r in rows})]:
        if not items:
            continue
        print(f" {title} ({len(items)} boxes)")
        for key, name in (("before", "damaged"), ("keep", "Snap this frame"), ("measure", "Snap + measure")):
            print(line(name, items, key))
    notes: Dict[str, int] = {}
    for r in rows:
        for n in str(r["measure"]["note"]).split(","):
            if n.strip():
                notes[n.strip()] = notes.get(n.strip(), 0) + 1
    print("  notes (Snap + measure):", notes)
    if args.verbose:
        for r in sorted(rows, key=lambda r: -r["measure"]["centre"])[:15]:
            print(f"    worst {r['scene']} f{r['frame']} {r['category']} {r['dist']:.0f} m {r['n_points']} pts "
                  f"centre {r['before']['centre']:.2f} -> {r['measure']['centre']:.2f} {r['measure']['note']}")
    out: Dict[str, Any] = {"boxes": len(rows)}
    for key in ("before", "keep", "measure"):
        c = np.array([r[key]["centre"] for r in rows])
        out[key] = {
            "centre_within_0_3": float((c < 0.3).mean()) if len(c) else 0.0,
            "bev_iou": float(np.mean([r[key]["iou"] for r in rows])) if rows else 0.0,
            "ase": float(np.mean([r[key]["ase"] for r in rows])) if rows else 0.0,
            "aoe_median_deg": float(np.median([r[key]["aoe"] for r in rows])) if rows else 0.0,
        }
        out[key]["overlaps_other_gt"] = sum(1 for r in rows if r[key].get("swallow"))
    return out


# --------------------------------------------------------------------------------------
# track: Snap the sequence, Fix 180° flips
# --------------------------------------------------------------------------------------


class SceneClouds:
    """Stands in for the point cloud cache: the scene's frames are loaded already."""

    def __init__(self, scene: Scene) -> None:
        self.scene = scene

    def get(self, job_id: int, frame: int) -> FrameCloud:
        return self.scene.clouds[frame]

    def get_many(self, job_id: int, frames) -> Dict[int, FrameCloud]:
        return {int(f): self.scene.clouds[int(f)] for f in frames if int(f) in self.scene.clouds}


def gt_tracks(scene: Scene) -> Dict[str, List[GTBox]]:
    out: Dict[str, List[GTBox]] = {}
    for f in sorted(scene.gt):
        for gt in scene.gt[f]:
            out.setdefault(gt.instance, []).append(gt)
    return out


def global_centres(scene: Scene, boxes: Sequence[Tuple[int, np.ndarray]]) -> np.ndarray:
    return np.array([scene.clouds[f].to_global(np.asarray(b, dtype=np.float64)[None, :3])[0, :2] for f, b in boxes])


def eval_track(scenes: Sequence[Scene], args: argparse.Namespace) -> Dict[str, Any]:
    from dataclasses import fields

    from app.modules.lidar_3d.tools.track import SequenceConfig, plan_flips, run_snap_sequence

    known = {f.name: f.type for f in fields(SequenceConfig)}
    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        if key in known:
            overrides[key] = int(value) if known[key] in (int, "int") else float(value)
    rng = np.random.default_rng(args.seed)
    rows: List[Dict[str, Any]] = []
    tracks_done: List[Dict[str, Any]] = []
    flip_tp = flip_fp = flip_fn = 0
    started = time.perf_counter()
    for scene in scenes:
        ctx = ToolContext(job_id=1, clouds=SceneClouds(scene))  # type: ignore[arg-type]
        frames = sorted(scene.clouds)
        ids = {inst: i + 1 for i, inst in enumerate(sorted({g.instance for f in scene.gt for g in scene.gt[f]}))}
        for inst, track in gt_tracks(scene).items():
            pts = np.median([g.n_points for g in track])
            dist = np.median([math.hypot(g.box9[0], g.box9[1]) for g in track])
            if len(track) < 5 or pts < args.min_points or dist > args.max_range:
                continue
            cid = ids[inst]
            scale = 1.0 + rng.uniform(-args.size_damage, args.size_damage, 3)
            starts = []
            for g in track:
                b = g.box9.copy()
                b[0] += rng.uniform(-0.5, 0.5)
                b[1] += rng.uniform(-0.5, 0.5)
                b[6] += math.radians(rng.uniform(-10, 10))
                bottom = b[2] - b[5] / 2
                b[3:6] = g.box9[3:6] * scale
                b[2] = bottom + b[5] / 2
                starts.append(ToolBox(cid, g.category, g.frame, box9_to_points(b)))
            context = [ToolBox(ids[o.instance], o.category, o.frame, box9_to_points(o.box9))
                       for g in track for o in scene.gt[g.frame] if o.instance != inst]
            req = ToolInput(job_id=1, boxes=starts, context=context, frame_range=(frames[0], frames[-1]))
            t0 = time.perf_counter()
            res = run_snap_sequence(ctx, req, SequenceConfig(**overrides))
            took = time.perf_counter() - t0
            out = {p.frame: points_to_box9(p.points) for p in res.proposals}
            for g, st in zip(track, starts):
                end = out.get(g.frame, st.box9)
                rows.append({"category": g.category, "n_points": g.n_points,
                             "before": box_errors(st.box9, g), "after": box_errors(end, g)})
            gt_g = global_centres(scene, [(g.frame, g.box9) for g in track])
            standing = float(np.linalg.norm(gt_g[-1] - gt_g[0])) < 0.5 and float(np.ptp(gt_g, axis=0).max()) < 0.5
            res_g = global_centres(scene, [(g.frame, out.get(g.frame, st.box9)) for g, st in zip(track, starts)])
            tracks_done.append({"category": track[0].category, "frames": len(track), "seconds": took,
                                "standing": standing,
                                "spread_gt": float(np.ptp(gt_g, axis=0).max()),
                                "spread_after": float(np.ptp(res_g, axis=0).max()),
                                "mean_error_after": float(np.mean(np.linalg.norm(res_g - gt_g, axis=1)))})
            # Fix 180° flips on the GT track with two frames turned around.
            flipped = sorted(rng.choice([g.frame for g in track], size=2, replace=False).tolist())
            boxes = []
            for g in track:
                b = g.box9.copy()
                if g.frame in flipped:
                    b[6] += math.pi
                boxes.append(ToolBox(cid, g.category, g.frame, box9_to_points(b)))
            clouds = {g.frame: scene.clouds[g.frame] for g in track}
            if g.category not in ("pedestrian", "traffic_cone", "barrier"):
                plan = plan_flips(boxes, clouds, 0.5)
                found = set(plan.flips)
                flip_tp += len(found & set(flipped))
                flip_fp += len(found - set(flipped))
                flip_fn += len(set(flipped) - found)
    elapsed = time.perf_counter() - started
    print(f"\nSnap the sequence: {len(tracks_done)} tracks, {len(rows)} boxes (GT tracks with >= 5 frames, "
          f"median >= {args.min_points} points, <= {args.max_range:.0f} m), {elapsed:.1f} s")

    def line(name: str, items: List[Dict[str, Any]], key: str) -> str:
        c = np.array([r[key]["centre"] for r in items])
        return (f"  {name:10s} ADE {np.mean(c):.2f} m  centre<0.3 m {pct(int((c < 0.3).sum()), len(c))}  "
                f"BEV IoU {np.mean([r[key]['iou'] for r in items]):.2f}  "
                f"ASE {np.mean([r[key]['ase'] for r in items]):.3f}  "
                f"AOE {np.median([r[key]['aoe'] for r in items]):4.1f}°")

    for title, items in [("all", rows)] + [
        (f"{lo}-{hi} pts", [r for r in rows if lo <= r["n_points"] < hi]) for lo, hi in ((0, 5), (5, 20), (20, 100), (100, 10**6))
    ] + [(cat, [r for r in rows if r["category"] == cat]) for cat in sorted({r["category"] for r in rows})]:
        if not items:
            continue
        print(f" {title} ({len(items)} boxes)")
        print(line("damaged", items, "before"))
        print(line("sequence", items, "after"))
    standing = [t for t in tracks_done if t["standing"]]
    if standing:
        print(f" standing tracks: {len(standing)}; spread of the centres GT {np.median([t['spread_gt'] for t in standing]):.2f} m, "
              f"after {np.median([t['spread_after'] for t in standing]):.2f} m (median); "
              f"mean error after {np.median([t['mean_error_after'] for t in standing]):.2f} m")
    secs = np.array([t["seconds"] / t["frames"] for t in tracks_done])
    if len(secs):
        print(f" time: {1000 * np.median(secs):.0f} ms per frame (median), longest track "
              f"{max(t['seconds'] for t in tracks_done):.1f} s")
    prec = flip_tp / max(1, flip_tp + flip_fp)
    rec = flip_tp / max(1, flip_tp + flip_fn)
    print(f" Fix 180° flips (2 frames turned per track, vehicles and two-wheelers): precision {prec:.2f}, "
          f"recall {rec:.2f} ({flip_tp} found, {flip_fp} wrong, {flip_fn} missed)")
    out: Dict[str, Any] = {"tracks": len(tracks_done), "boxes": len(rows)}
    for key in ("before", "after"):
        c = np.array([r[key]["centre"] for r in rows])
        out[key] = {
            "ade": float(np.mean(c)) if len(c) else 0.0,
            "centre_within_0_3": float((c < 0.3).mean()) if len(c) else 0.0,
            "ase": float(np.mean([r[key]["ase"] for r in rows])) if rows else 0.0,
            "aoe_median_deg": float(np.median([r[key]["aoe"] for r in rows])) if rows else 0.0,
        }
    out["standing_spread_after_m"] = float(np.median([t["spread_after"] for t in standing])) if standing else None
    out["flips"] = {"precision": prec, "recall": rec}
    return out


# --------------------------------------------------------------------------------------
# checkid: cut GT tracks, find the cuts again
# --------------------------------------------------------------------------------------


def eval_checkid(scenes: Sequence[Scene], args: argparse.Namespace) -> Dict[str, Any]:
    from app.modules.lidar_3d.tools.base import by_frame, by_object
    from app.modules.lidar_3d.tools.check_id import check_id

    rng = np.random.default_rng(args.seed)
    results: List[Tuple[float, bool, Dict[str, Any]]] = []
    true_pairs = 0
    tracks_total = 0
    started = time.perf_counter()
    for scene in scenes:
        boxes: List[ToolBox] = []
        truth = set()
        next_id = 1
        for inst, track in gt_tracks(scene).items():
            ids = [next_id] * len(track)
            next_id += 1
            n = len(track)
            if n >= 15 and rng.random() < 0.5:
                gap = int(rng.integers(5, min(20, n - 6) + 1))
                start = int(rng.integers(3, n - gap - 3 + 1))
                kept = list(range(start)) + list(range(start + gap, n))
                track = [track[i] for i in kept]
                ids = [ids[0]] * start + [next_id] * (len(track) - start)
                truth.add((ids[0], next_id))
                next_id += 1
            for g, cid in zip(track, ids):
                boxes.append(ToolBox(cid, g.category, g.frame, box9_to_points(g.box9), server_id=cid))
        tracks = by_object(boxes)
        tracks_total += len(tracks)
        true_pairs += len(truth)
        out = check_id(tracks, scene.clouds, others=by_frame(boxes), reviewed={}, dt=0.5)
        for c in out["pairs"]:
            results.append((c["score"], (c["from_id"], c["to_id"]) in truth, c))
    elapsed = time.perf_counter() - started
    results.sort(key=lambda r: -r[0])
    found = sum(1 for r in results if r[1])
    print(f"\nCheckID: {tracks_total} tracks, {true_pairs} cut on purpose (5-20 frames dropped), "
          f"{len(results)} pairs proposed, {elapsed:.1f} s")
    out_d: Dict[str, Any] = {"tracks": tracks_total, "cuts": true_pairs, "proposed": len(results)}
    for k in (5, 10, 20, true_pairs, len(results)):
        top = results[:k]
        if not top:
            continue
        prec = sum(1 for r in top if r[1]) / len(top)
        print(f"  top {k:3d}: precision {prec:.2f}")
        out_d[f"precision_top_{k}"] = prec
    for thr in (0.3, 0.5, 0.7):
        sel = [r for r in results if r[0] >= thr]
        prec = sum(1 for r in sel if r[1]) / max(1, len(sel))
        rec = sum(1 for r in sel if r[1]) / max(1, true_pairs)
        print(f"  score >= {thr}: {len(sel)} pairs, precision {prec:.2f}, recall {rec:.2f}")
        out_d[f"score_{thr}"] = {"pairs": len(sel), "precision": prec, "recall": rec}
    print(f"  recall over all proposals: {found}/{true_pairs}")
    if args.verbose:
        for score, ok, c in results[:30]:
            print(f"    {'OK ' if ok else 'BAD'} {score:.2f} #{c['from_id']} -> #{c['to_id']} {c['label']}/{c['to_label']} "
                  f"gap {c['gap_frames']} {c['reason']} {c['parts']}")
    return out_d


_PRED_CLASS = {"van": "car", "automobile": "car", "person": "pedestrian", "cyclist": "bicycle"}


def _pred_class(raw: str) -> str:
    low = str(raw).strip().lower().split(".")[-1]
    return _PRED_CLASS.get(low, low)


def auto_label_tracks(ds: NuScenesMini, scene: Scene) -> List[ToolBox]:
    """The auto label pipeline's tracks on a scene, as the CVAT upload would write them (tuned config, cached
    2D detections, the adapter's clean-up chain, only the guideline's classes)."""
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import nuscenes_tune_eval as te

    from app.modules.lidar_3d.guideline import guideline_class
    from app.modules.lidar_3d.nuscenes_pipeline import NuScenesFrustumPipeline, load_tuned_config

    cfg = load_tuned_config()
    te._load_priors_into_cfg(cfg, te.EVAL_DIR)
    tokens = ds.scene_sample_tokens(scene.name, max_samples=len(scene.clouds))
    items = [(f, tok, smp, dets) for f, tok, smp, dets, _gt in te._preload_cached_samples(ds, tokens, te.CACHE_DIR)]
    pipeline = NuScenesFrustumPipeline(PROJECT_ROOT, config=cfg)
    seq = pipeline.process_sequence([(f, s.points, s.calib, d) for f, _t, s, d in items], global_confidence_floor=0.0)
    out = te.postprocess_scene(ds, cfg, items, seq)
    boxes = []
    for f, preds in out.items():
        for p in preds:
            if guideline_class(p.cls_type) is None:
                continue
            tid = int(p.track_id)
            boxes.append(ToolBox(tid, _pred_class(p.cls_type), int(f), [float(v) for v in p.cuboid_points[:16]],
                                 server_id=tid))
    return boxes


def instance_of_tracks(scene: Scene, boxes: Sequence[ToolBox], match_m: float = 2.0) -> Dict[int, Optional[str]]:
    """The GT instance each auto track follows: on every frame each box takes the nearest unclaimed GT box of
    its class family within ``match_m`` (bird's-eye centre distance); a track's instance is the one it took on
    at least half of its frames, else None."""
    from app.modules.lidar_3d.tools.snap import family

    votes: Dict[int, Dict[Optional[str], int]] = {}
    per_frame: Dict[int, List[ToolBox]] = {}
    for b in boxes:
        per_frame.setdefault(b.frame, []).append(b)
    for f, frame_boxes in per_frame.items():
        gts = scene.gt.get(f, [])
        pairs = []
        for i, b in enumerate(frame_boxes):
            for j, g in enumerate(gts):
                if family(b.label) != family(g.category):
                    continue
                d = math.hypot(b.box9[0] - g.box9[0], b.box9[1] - g.box9[1])
                if d <= match_m:
                    pairs.append((d, i, j))
        taken_b, taken_g, got = set(), set(), {}
        for d, i, j in sorted(pairs):
            if i in taken_b or j in taken_g:
                continue
            taken_b.add(i)
            taken_g.add(j)
            got[i] = gts[j].instance
        for i, b in enumerate(frame_boxes):
            v = votes.setdefault(b.client_id, {})
            v[got.get(i)] = v.get(got.get(i), 0) + 1
    out: Dict[int, Optional[str]] = {}
    for tid, v in votes.items():
        best = max(((k, n) for k, n in v.items() if k is not None), key=lambda kv: kv[1], default=(None, 0))
        out[tid] = best[0] if best[1] * 2 >= sum(v.values()) else None
    return out


def eval_checkid_real(scenes: Sequence[Scene], args: argparse.Namespace) -> Dict[str, Any]:
    """CheckID on the auto label pipeline's own tracks: a proposed pair is right when both tracks follow the
    same GT instance; the pairs to find are consecutive tracks of one instance at most 20 frames apart."""
    from app.modules.lidar_3d.tools.base import by_frame, by_object
    from app.modules.lidar_3d.tools.check_id import CheckIdConfig, check_id

    from dataclasses import fields

    ds = NuScenesMini(DATAROOT)
    cfg = CheckIdConfig()
    known = {f.name for f in fields(CheckIdConfig)}
    for item in args.set:
        key, value = item.split("=", 1)
        if key in known:
            setattr(cfg, key, type(getattr(cfg, key))(value))
    max_gap = cfg.max_gap_frames
    results: List[Tuple[float, bool, Dict[str, Any], str]] = []
    kinds: Dict[str, int] = {}
    truth_total = 0
    tracks_total = 0
    started = time.perf_counter()
    for scene in scenes:
        t0 = time.perf_counter()
        cached = args.tracks_dir / f"{scene.name}.pkl" if args.tracks_dir else None
        if cached is not None and cached.is_file():
            boxes = pickle.loads(cached.read_bytes())
        else:
            boxes = auto_label_tracks(ds, scene)
            if cached is not None:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_bytes(pickle.dumps(boxes))
        t_pipe = time.perf_counter() - t0
        tracks = by_object(boxes)
        inst = instance_of_tracks(scene, boxes)
        spans = {tid: (min(b.frame for b in tb), max(b.frame for b in tb)) for tid, tb in tracks.items()}
        truth = set()
        by_inst: Dict[str, List[int]] = {}
        for tid, i in inst.items():
            if i is not None:
                by_inst.setdefault(i, []).append(tid)
        for tids in by_inst.values():
            tids.sort(key=lambda t: spans[t][0])
            for a, b in zip(tids, tids[1:]):
                gap = spans[b][0] - spans[a][1] - 1
                if 0 <= gap <= max_gap:
                    truth.add((a, b))
        out = check_id(tracks, scene.clouds, others=by_frame(boxes), reviewed={}, dt=0.5, cfg=cfg)
        hit = 0
        for c in out["pairs"]:
            a, b = c["from_id"], c["to_id"]
            ok = inst.get(a) is not None and inst.get(a) == inst.get(b)
            hit += ok
            kind = ("right" if ok else "two GT objects" if inst.get(a) and inst.get(b)
                    else "both without GT" if inst.get(a) is None and inst.get(b) is None else "one without GT")
            kinds[kind] = kinds.get(kind, 0) + 1
            c["kind"] = kind
            results.append((c["score"], ok, c, scene.name))
        matched = sum(1 for i in inst.values() if i is not None)
        print(f"  {scene.name}: {len(tracks)} tracks ({matched} follow a GT object), {len(truth)} pairs to find, "
              f"{len(out['pairs'])} proposed, {hit} right; pipeline {t_pipe:.0f} s")
        truth_total += len(truth)
        tracks_total += len(tracks)
        for a, b in truth:
            results.append((-1.0, True, {"from_id": a, "to_id": b, "truth_only": True}, scene.name))
    elapsed = time.perf_counter() - started
    proposals = sorted((r for r in results if r[0] >= 0), key=lambda r: -r[0])
    truth_keys = {(r[3], r[2]["from_id"], r[2]["to_id"]) for r in results if r[0] < 0}
    found = sum(1 for r in proposals if (r[3], r[2]["from_id"], r[2]["to_id"]) in truth_keys)
    print(f"\nCheckID on auto label tracks: {tracks_total} tracks, {truth_total} pairs to find, "
          f"{len(proposals)} proposed, {elapsed:.0f} s")
    out_d: Dict[str, Any] = {"tracks": tracks_total, "to_find": truth_total, "proposed": len(proposals)}
    for k in (5, 10, 20, 50, len(proposals)):
        top = proposals[:k]
        if not top:
            continue
        prec = sum(1 for r in top if r[1]) / len(top)
        print(f"  top {k:3d}: precision {prec:.2f}")
        out_d[f"precision_top_{k}"] = prec
    for thr in (0.3, 0.5, 0.7):
        sel = [r for r in proposals if r[0] >= thr]
        prec = sum(1 for r in sel if r[1]) / max(1, len(sel))
        rec = sum(1 for r in sel if (r[3], r[2]["from_id"], r[2]["to_id"]) in truth_keys) / max(1, truth_total)
        print(f"  score >= {thr}: {len(sel)} pairs, precision {prec:.2f}, recall {rec:.2f}")
        out_d[f"score_{thr}"] = {"pairs": len(sel), "precision": prec, "recall": rec}
    print(f"  recall over all proposals: {found}/{truth_total}")
    print("  proposals by kind: " + ", ".join(f"{k} {n}" for k, n in sorted(kinds.items(), key=lambda kv: -kv[1])))
    # Two tracks that follow no GT object are often both false detections: precision without those pairs.
    real = [r for r in proposals if r[2].get("kind") != "both without GT"]
    for k in (10, 20):
        if real[:k]:
            print(f"  top {k:3d} without pairs of two GT-less tracks: precision "
                  f"{sum(1 for r in real[:k] if r[1]) / len(real[:k]):.2f}")
    out_d["kinds"] = kinds
    out_d["seconds"] = round(elapsed, 1)
    if args.verbose:
        for score, ok, c, name in proposals[:30]:
            print(f"    {'OK ' if ok else 'BAD'} {score:.2f} {name} #{c['from_id']} -> #{c['to_id']} {c['label']} "
                  f"gap {c['gap_frames']} {c['reason']}")
    return out_d


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["ground", "snap", "track", "checkid", "checkid-real"])
    parser.add_argument("--scenes", default="train", help="train, val, all, or names separated by commas")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-points", type=int, default=1, help="skip GT boxes with fewer LiDAR points")
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    parser.add_argument("--size-damage", type=float, default=0.2,
                        help="snap, track: size scaled by up to +/- this share (track: the same on every frame)")
    parser.add_argument("--json", type=Path, default=None, help="also write the numbers to this file")
    parser.add_argument("--set", action="append", default=[], help="config override, e.g. --set ring_m=1.5")
    parser.add_argument("--tracks-dir", type=Path, default=None,
                        help="checkid-real: keep the auto label tracks of each scene here and reuse them")
    parser.add_argument("--gt", choices=["nuscenes", "guideline"], default="nuscenes",
                        help="ground truth: raw nuScenes, or rewritten to the annotation guideline")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    ds = NuScenesMini(DATAROOT)
    scenes = [load_scene(ds, name, args.max_frames, args.gt) for name in scene_names(args.scenes)]
    print(f"Scenes: {', '.join(s.name for s in scenes)} ({sum(len(s.clouds) for s in scenes)} frames)")
    result = {"ground": eval_ground, "snap": eval_snap, "track": eval_track, "checkid": eval_checkid,
              "checkid-real": eval_checkid_real}[args.what](scenes, args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
