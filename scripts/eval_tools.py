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

    .venv/bin/python scripts/eval_tools.py ground --scenes train
"""

from __future__ import annotations

import argparse
import json
import math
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

DATAROOT = PROJECT_ROOT / "datasets" / "nuscenes"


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


def load_scene(ds: NuScenesMini, name: str, max_frames: Optional[int] = None) -> Scene:
    clouds: Dict[int, FrameCloud] = {}
    gt: Dict[int, List[GTBox]] = {}
    for i, token in enumerate(ds.scene_sample_tokens(name, max_samples=max_frames)):
        sample = ds.load_sample(token, load_images=False)
        pts = np.ascontiguousarray(sample.points[:, :3], dtype=np.float32)
        clouds[i] = FrameCloud(job_id=0, frame=i, points=pts, pose=np.asarray(sample.calib.T_lidar_to_global))
        boxes = []
        for obj in ds.load_gt(token):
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
        datum_cache: Dict[int, Dict[int, float]] = {}
        for f in frames:
            cloud = scene.clouds[f]

            def neighbours(f: int = f) -> List[Tuple[FrameCloud, float]]:
                near = {g: scene.clouds[g] for g in frames if abs(g - f) <= cfg.neighbour_frames}
                if f not in datum_cache:
                    datum_cache[f] = ground.datum_corrections(near, f, cfg)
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
                    "why": res.why_not(),
                })
    elapsed = time.perf_counter() - started
    errs = np.array([r["err"] for r in rows])
    ok = errs < 0.10
    print(f"\nFit ground: {len(rows)} boxes, {elapsed:.1f} s ({1000 * elapsed / max(1, len(rows)):.1f} ms/box)")
    rec = np.array([r["recovered"] for r in rows])
    print(f"  |dz bottom| < 10 cm vs GT: {pct(int(ok.sum()), len(rows))}   median {np.median(errs) * 100:.1f} cm   "
          f"p90 {np.percentile(errs, 90) * 100:.1f} cm")
    print(f"  same result as from the GT box (within 10 cm): {pct(int(rec.sum()), len(rows))}")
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
# main
# --------------------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["ground", "snap"])
    parser.add_argument("--scenes", default="train", help="train, val, all, or names separated by commas")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--min-points", type=int, default=1, help="skip GT boxes with fewer LiDAR points")
    parser.add_argument("--max-range", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1, help="use every n-th frame")
    parser.add_argument("--size-damage", type=float, default=0.2, help="snap: size scaled by up to +/- this share")
    parser.add_argument("--json", type=Path, default=None, help="also write the numbers to this file")
    parser.add_argument("--set", action="append", default=[], help="config override, e.g. --set ring_m=1.5")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    ds = NuScenesMini(DATAROOT)
    scenes = [load_scene(ds, name, args.max_frames) for name in scene_names(args.scenes)]
    print(f"Scenes: {', '.join(s.name for s in scenes)} ({sum(len(s.clouds) for s in scenes)} frames)")
    result = {"ground": eval_ground, "snap": eval_snap}[args.what](scenes, args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
