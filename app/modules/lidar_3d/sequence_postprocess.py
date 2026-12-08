"""Last clean-up of a labelled sequence before it is written to CVAT.

Runs after tracking and the anchor-frame refiner, on the final per-frame cuboids:

1. ``filter_weak_tracks`` drops whole tracks whose mean confidence is below a per-class floor.
   On nuScenes these are mostly ghost boxes (no GT within 4 m): car tracks with a mean confidence
   under 0.35 are almost never real. Judging the track, not each box, keeps real tracks that have
   a few weak frames.
2. ``resolve_overlaps`` removes boxes that physically collide with a stronger box in the same
   frame. The tracker's NMS runs before the anchor refiner, and the refiner grows boxes to the
   anchor frame's size and moves their centres, so collisions can appear after it; this pass also
   covers class pairs the NMS had no rule for (two-wheeler in a car, stacked barriers).

``postprocess_sequence`` runs the refiner and both steps in the order the adapter uses.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence

import numpy as np

from app.modules.lidar_3d.nuscenes_tracker import bev_oriented_overlap, hitched_pair, point_in_obb_2d
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.track_anchor_refiner import refine_tracks_with_anchor_frame

VEHICLE = frozenset({"car", "van", "truck", "bus", "trailer", "construction_vehicle"})
TWO_WHEELER = frozenset({"bicycle", "motorcycle", "cyclist"})

# Minimum mean confidence over a track, per class: the value that maximises F1 @ 2 m per class
# on the 8 nuScenes mini_train scenes; checked on mini_val (see docs/TRACKING.md, section 4).
# 0.0 = no floor (barrier, trailer and construction vehicles gained nothing from one).
DEFAULT_TRACK_MIN_MEAN_CONF: Dict[str, float] = {
    "car": 0.35,
    "truck": 0.45,
    "bus": 0.55,
    "trailer": 0.0,
    "construction_vehicle": 0.0,
    "pedestrian": 0.25,
    "motorcycle": 0.25,
    "bicycle": 0.38,
    "traffic_cone": 0.20,
    "barrier": 0.0,
}


@dataclass
class SequenceCleanupConfig:
    track_min_mean_conf: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_TRACK_MIN_MEAN_CONF)
    )
    # Classes whose track is judged by its observed boxes only. Gap-filled boxes have a lowered confidence, so a
    # guideline that asks for longer gaps could otherwise push the whole track under the floor.
    observed_only: FrozenSet[str] = frozenset()


def _group(cls_type: str) -> str:
    low = cls_type.strip().lower()
    if low in VEHICLE:
        return "vehicle"
    if low in TWO_WHEELER:
        return "two_wheeler"
    if low == "person":
        return "pedestrian"
    return low


def cuboid_to_box7(pred: CuboidPrediction3D) -> np.ndarray:
    p = pred.cuboid_points
    return np.array(
        [float(p[0]), float(p[1]), float(p[2]), float(p[6]), float(p[7]), float(p[8]), float(p[5])],
        dtype=np.float64,
    )


def boxes_conflict(cls_a: str, box_a: Sequence[float], cls_b: str, box_b: Sequence[float]) -> bool:
    """True when two cuboids in one frame cannot both be real objects."""
    if hitched_pair(cls_a, box_a, cls_b, box_b):
        return False
    ga, gb = _group(cls_a), _group(cls_b)
    iou, ios = bev_oriented_overlap(box_a, box_b)
    pair = tuple(sorted((ga, gb)))

    if pair == ("vehicle", "vehicle"):
        return iou >= 0.05 or ios >= 0.20
    if pair == ("two_wheeler", "two_wheeler"):
        return iou >= 0.15 or ios >= 0.35
    if pair == ("two_wheeler", "vehicle"):
        return ios >= 0.30
    if pair == ("barrier", "barrier"):
        return iou >= 0.20 or ios >= 0.40
    if pair == ("barrier", "two_wheeler"):
        return ios >= 0.40
    if "vehicle" in pair:
        # A pedestrian, cone or barrier standing inside a vehicle footprint.
        small, big = (box_a, box_b) if gb == "vehicle" else (box_b, box_a)
        return point_in_obb_2d(float(small[0]), float(small[1]), big, shrink=0.92) or ios >= 0.50
    if ga == gb and ga in ("pedestrian", "traffic_cone"):
        centre_d = math.hypot(float(box_a[0]) - float(box_b[0]), float(box_a[1]) - float(box_b[1]))
        return iou >= 0.20 or ios >= 0.45 or centre_d < 0.40
    return False


def _track_stats(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]], observed_only: FrozenSet[str]
) -> Dict[int, Dict[str, float]]:
    confs: Dict[int, List[float]] = {}
    for preds in preds_by_frame.values():
        for p in preds:
            if p.track_id > 0 and not (p.interpolated and p.cls_type in observed_only):
                confs.setdefault(int(p.track_id), []).append(float(p.confidence))
    return {tid: {"n": len(v), "mean_conf": float(np.mean(v))} for tid, v in confs.items()}


def filter_weak_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    config: Optional[SequenceCleanupConfig] = None,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Drop tracks (or untracked boxes) whose mean confidence is under the class floor."""
    cfg = config or SequenceCleanupConfig()
    stats = _track_stats(preds_by_frame, cfg.observed_only)
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        kept: List[CuboidPrediction3D] = []
        for p in preds:
            st = stats.get(int(p.track_id)) if p.track_id > 0 else None
            mean_conf = st["mean_conf"] if st else float(p.confidence)
            if mean_conf >= cfg.track_min_mean_conf.get(p.cls_type.strip().lower(), 0.0):
                kept.append(p)
        out[fidx] = kept
    return out


def resolve_overlaps(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    config: Optional[SequenceCleanupConfig] = None,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Per frame, keep the stronger of every pair of physically colliding cuboids.

    Strength: boxes with LiDAR points first, then the track's mean confidence (+0.15 for tracks
    of 3+ frames), then the box's own confidence.
    """
    stats = _track_stats(preds_by_frame, (config or SequenceCleanupConfig()).observed_only)
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        boxes = [cuboid_to_box7(p) for p in preds]

        def strength(i: int) -> tuple:
            p = preds[i]
            st = stats.get(int(p.track_id)) if p.track_id > 0 else None
            mean_conf = st["mean_conf"] if st else float(p.confidence)
            long_bonus = 0.15 if st and st["n"] >= 3 else 0.0
            return (int(p.num_pts) > 0, mean_conf + long_bonus + 0.1 * float(p.confidence))

        kept: List[int] = []
        for i in sorted(range(len(preds)), key=strength, reverse=True):
            if all(not boxes_conflict(preds[i].cls_type, boxes[i], preds[k].cls_type, boxes[k]) for k in kept):
                kept.append(i)
        out[fidx] = [preds[i] for i in sorted(kept)]
    return out


def postprocess_sequence(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    *,
    anchor_refine: bool = True,
    filter_tracks: bool = True,
    config: Optional[SequenceCleanupConfig] = None,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Anchor-frame refinement, weak-track filter, then overlap resolution."""
    out = preds_by_frame
    if anchor_refine and len(out) >= 2:
        out = refine_tracks_with_anchor_frame(out)
    if filter_tracks:
        out = filter_weak_tracks(out, config)
    return resolve_overlaps(out, config)
