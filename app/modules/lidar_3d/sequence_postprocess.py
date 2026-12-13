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

``clean_barrier_tracks`` runs last, after the static fill (docs/TRACKING.md, section 14): barriers in a row share
one heading, so a barrier box near a stronger one but turned more than 15 degrees away is a duplicate, and a barrier
seen in only a few frames is less likely to be real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_tracker import bev_oriented_overlap, hitched_pair, point_in_obb_2d
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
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


def _track_stats(preds_by_frame: Dict[int, List[CuboidPrediction3D]]) -> Dict[int, Dict[str, float]]:
    confs: Dict[int, List[float]] = {}
    for preds in preds_by_frame.values():
        for p in preds:
            if p.track_id > 0:
                confs.setdefault(int(p.track_id), []).append(float(p.confidence))
    return {tid: {"n": len(v), "mean_conf": float(np.mean(v))} for tid, v in confs.items()}


def filter_weak_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    config: Optional[SequenceCleanupConfig] = None,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Drop tracks (or untracked boxes) whose mean confidence is under the class floor."""
    cfg = config or SequenceCleanupConfig()
    stats = _track_stats(preds_by_frame)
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
    *,
    asymmetric: bool = False,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Per frame, keep the stronger of every pair of physically colliding cuboids.

    Strength: boxes with LiDAR points first, then the track's mean confidence (+0.15 for tracks
    of 3+ frames), then the box's own confidence.

    When ``asymmetric=True``, small scene elements (barrier, traffic_cone, pedestrian) never
    suppress a rigid vehicle, and a barrier never suppresses a two-wheeler — matching
    ``apply_strict_non_overlap_nms`` so a high-confidence barrier beside a construction vehicle
    or bicycle does not delete the larger object.
    """
    stats = _track_stats(preds_by_frame)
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
            gi = _group(preds[i].cls_type)
            blocked = False
            for k in kept:
                if asymmetric:
                    gk = _group(preds[k].cls_type)
                    if gi == "vehicle" and gk in ("barrier", "traffic_cone", "pedestrian"):
                        continue
                    if gi == "two_wheeler" and gk == "barrier":
                        continue
                if boxes_conflict(preds[i].cls_type, boxes[i], preds[k].cls_type, boxes[k]):
                    blocked = True
                    break
            if not blocked:
                kept.append(i)
        out[fidx] = [preds[i] for i in sorted(kept)]
    return out


def postprocess_sequence(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    *,
    anchor_refine: bool = True,
    filter_tracks: bool = True,
    config: Optional[SequenceCleanupConfig] = None,
    asymmetric_overlaps: bool = False,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Anchor-frame refinement, weak-track filter, then overlap resolution."""
    out = preds_by_frame
    if anchor_refine and len(out) >= 2:
        out = refine_tracks_with_anchor_frame(out)
    if filter_tracks:
        out = filter_weak_tracks(out, config)
    return resolve_overlaps(out, asymmetric=asymmetric_overlaps)


def shift_boxes_radially(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    shifts_by_class: Dict[str, float],
) -> Dict[int, List[CuboidPrediction3D]]:
    """Shift box XY centres radially away from the LiDAR origin by a per-class offset (metres).

    Compensates single-surface front-face bias (e.g. barriers where LiDAR only illuminates the
    near face of a ~0.62 m block) after tracking without affecting the 2D reprojection gate.
    """
    active = {k.strip().lower(): float(v) for k, v in shifts_by_class.items() if abs(float(v)) > 1e-6}
    if not active:
        return preds_by_frame
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        row: List[CuboidPrediction3D] = []
        for p in preds:
            dr = active.get(p.cls_type.strip().lower(), 0.0)
            if abs(dr) <= 1e-6:
                row.append(p)
                continue
            box = cuboid_to_box7(p)
            r = math.hypot(float(box[0]), float(box[1]))
            if r > 0.5:
                box[0] += dr * (float(box[0]) / r)
                box[1] += dr * (float(box[1]) / r)
                row.append(
                    replace(
                        p,
                        cuboid_points=box7_to_cvat_cuboid16(box),
                        heading_points=(
                            box7_to_heading_cuboid16(box) if p.heading_points is not None else None
                        ),
                    )
                )
            else:
                row.append(p)
        out[fidx] = row
    return out


def calibrate_track_confidence(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    *,
    mean_blend: float = 0.8,
    len_full: int = 6,
    len_power: float = 0.50,
    interp_scale: float = 0.80,
    zero_pts_scale: float = 0.70,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Calibrate per-box confidence using track-level consistency and LiDAR support.

    Blends frame confidence with track mean confidence and gently scales short tracks,
    interpolated boxes, and zero-point boxes so multi-frame LiDAR-backed objects rank above
    transient single-frame noise in precision-recall evaluation without deleting any boxes.
    """
    stats = _track_stats(preds_by_frame)
    blend = float(np.clip(mean_blend, 0.0, 1.0))
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        row: List[CuboidPrediction3D] = []
        for p in preds:
            st = stats.get(int(p.track_id)) if p.track_id > 0 else None
            n = int(st["n"]) if st else 1
            mean_c = float(st["mean_conf"]) if st else float(p.confidence)
            c = (1.0 - blend) * float(p.confidence) + blend * mean_c
            if len_full > 1 and n < len_full:
                c *= (float(n) / float(len_full)) ** float(len_power)
            attrs = p.attributes or {}
            if attrs.get("interp") == "1" or attrs.get("static_fill") == "1":
                c *= float(interp_scale)
            if int(p.num_pts) == 0:
                c *= float(zero_pts_scale)
            row.append(replace(p, confidence=round(float(np.clip(c, 0.001, 0.999)), 4)))
        out[fidx] = row
    return out


def drop_low_score_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    min_score: Mapping[str, float],
    *,
    calibrated: bool = False,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int, int]:
    """Leave out whole tracks that are more likely wrong than worth reviewing; return the rest, tracks and boxes dropped.

    mAP wants every candidate, however unsure, because extra low-confidence boxes cost it nothing; an annotator has
    to delete each of them. So this runs only on the boxes written to CVAT, not on those mAP is computed from.

    A track's score is the mean of its boxes' :func:`calibrate_track_confidence` (short tracks, interpolated boxes
    and boxes without points count less). ``min_score`` is per class; 0 or a missing class keeps everything. Pass
    ``calibrated=True`` when the confidences already are. Boxes without a track id are scored one by one.
    """
    if not any(float(v) > 0.0 for v in min_score.values()):
        return preds_by_frame, 0, 0
    scores: Dict[Any, List[float]] = {}
    scored = preds_by_frame if calibrated else calibrate_track_confidence(preds_by_frame)
    for fidx, preds in scored.items():
        for i, p in enumerate(preds):
            scores.setdefault(int(p.track_id) if p.track_id > 0 else (fidx, i), []).append(float(p.confidence))
    out: Dict[int, List[CuboidPrediction3D]] = {}
    dropped: set = set()
    n_boxes = 0
    for fidx, preds in preds_by_frame.items():
        row: List[CuboidPrediction3D] = []
        for i, p in enumerate(preds):
            key = int(p.track_id) if p.track_id > 0 else (fidx, i)
            vals = scores[key]
            if sum(vals) / len(vals) < float(min_score.get(p.cls_type, 0.0)):
                dropped.add(key)
                n_boxes += 1
            else:
                row.append(p)
        out[fidx] = row
    return out, len(dropped), n_boxes


def _heading_gap_deg(yaw_a: float, yaw_b: float) -> float:
    """Angle between two box axes, ignoring front/back (0..90 degrees)."""
    return math.degrees(abs((yaw_b - yaw_a + math.pi / 2.0) % math.pi - math.pi / 2.0))


def clean_barrier_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    *,
    dup_dist_m: float = 1.5,
    dup_heading_deg: float = 15.0,
    full_conf_frames: int = 5,
    cls_type: str = "barrier",
) -> Dict[int, List[CuboidPrediction3D]]:
    """Drop duplicate barrier boxes and lower the confidence of barriers seen in few frames.

    - Confidence: a barrier of a track with ``n`` boxes in the sequence keeps ``sqrt(min(1, n / full_conf_frames))``
      of its confidence (untracked boxes count as ``n = 1``). Real barriers stand in view for many frames;
      on nuScenes mini_train, tracks of 1-4 boxes are 13 % real.
    - Duplicates: per frame, barriers are taken longest track first; a box whose centre is within ``dup_dist_m`` of a
      kept barrier and whose axis is more than ``dup_heading_deg`` off it is dropped. Neighbouring real barriers
      differ by a median 1.7 degrees, duplicates by 27.

    ``dup_heading_deg <= 0`` turns the duplicate rule off and ``full_conf_frames <= 1`` the confidence rule.
    """
    lengths: Dict[int, int] = {}
    for preds in preds_by_frame.values():
        for p in preds:
            if p.cls_type == cls_type and p.track_id > 0:
                lengths[int(p.track_id)] = lengths.get(int(p.track_id), 0) + 1
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        others = [p for p in preds if p.cls_type != cls_type]
        bars = []
        for p in preds:
            if p.cls_type != cls_type:
                continue
            n = lengths.get(int(p.track_id), 1) if p.track_id > 0 else 1
            if full_conf_frames > 1 and n < full_conf_frames:
                p = replace(p, confidence=float(p.confidence) * math.sqrt(n / float(full_conf_frames)))
            bars.append((n, p))
        bars.sort(key=lambda t: (-t[0], -float(t[1].confidence)))
        kept: List[CuboidPrediction3D] = []
        kept_boxes: List[np.ndarray] = []
        for _n, p in bars:
            box = cuboid_to_box7(p)
            if dup_heading_deg > 0 and any(
                math.hypot(box[0] - k[0], box[1] - k[1]) < dup_dist_m and _heading_gap_deg(k[6], box[6]) > dup_heading_deg
                for k in kept_boxes
            ):
                continue
            kept.append(p)
            kept_boxes.append(box)
        out[fidx] = others + kept
    return out



def _centre_in_footprint(box: Sequence[float], other: Sequence[float], margin_m: float) -> bool:
    dx, dy = float(box[0]) - float(other[0]), float(box[1]) - float(other[1])
    c, s = math.cos(float(other[6])), math.sin(float(other[6]))
    return (abs(dx * c + dy * s) <= float(other[3]) / 2.0 + margin_m
            and abs(-dx * s + dy * c) <= float(other[4]) / 2.0 + margin_m)


def absorb_riders(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    *,
    margin_m: float = 0.3,
    track_frac: float = 0.5,
    max_height_m: float = 2.2,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Fold the person riding a bicycle or motorcycle into the cycle's box.

    nuScenes puts the rider in the cycle's box and has no pedestrian box for it. The 2D detector sees a person and
    a bike, and when the frame-level rider coupling (``_couple_riders_to_bikes``) misses, both get a box, side by
    side. On nuScenes mini, pedestrian boxes whose centre lies in a cycle's footprint grown by 0.3 m were all false
    positives (val 25, train 20), while true pedestrians next to cycles stood further out (docs/TRACKING.md,
    section 18).

    - A pedestrian box whose centre lies in a cycle box of the same frame, grown by ``margin_m``, is dropped, and the
      cycle box's top is raised to the rider's top (bottom kept, height at most ``max_height_m``).
    - A pedestrian track with at least ``track_frac`` of its boxes dropped this way is a rider: its other boxes go too.
    ``margin_m`` <= -1 turns it off.
    """
    if margin_m <= -1.0:
        return preds_by_frame
    hits: Dict[int, int] = {}
    totals: Dict[int, int] = {}
    riders: Dict[int, Dict[int, List[int]]] = {}  # frame -> cycle index -> rider indices
    for fidx, preds in preds_by_frame.items():
        cycles = [(k, cuboid_to_box7(p)) for k, p in enumerate(preds) if p.cls_type in TWO_WHEELER]
        for i, p in enumerate(preds):
            if p.cls_type != "pedestrian":
                continue
            if p.track_id > 0:
                totals[p.track_id] = totals.get(p.track_id, 0) + 1
            if not cycles:
                continue
            box = cuboid_to_box7(p)
            inside = [(k, cb) for k, cb in cycles if _centre_in_footprint(box, cb, margin_m)]
            if not inside:
                continue
            k, _cb = min(inside, key=lambda kc: math.hypot(box[0] - kc[1][0], box[1] - kc[1][1]))
            riders.setdefault(fidx, {}).setdefault(k, []).append(i)
            if p.track_id > 0:
                hits[p.track_id] = hits.get(p.track_id, 0) + 1
    rider_tracks = {tid for tid, n in hits.items() if n >= track_frac * totals[tid]}
    out: Dict[int, List[CuboidPrediction3D]] = {}
    for fidx, preds in preds_by_frame.items():
        on_cycle = riders.get(fidx, {})
        drop = {i for idx in on_cycle.values() for i in idx}
        drop |= {i for i, p in enumerate(preds) if p.cls_type == "pedestrian" and p.track_id in rider_tracks}
        new: List[CuboidPrediction3D] = []
        for i, p in enumerate(preds):
            if i in drop:
                continue
            if i in on_cycle:
                b = cuboid_to_box7(p)
                bottom, top = b[2] - b[5] / 2.0, b[2] + b[5] / 2.0
                for r in on_cycle[i]:
                    rb = cuboid_to_box7(preds[r])
                    top = max(top, rb[2] + rb[5] / 2.0)
                h = min(top - bottom, max(max_height_m, float(b[5])))
                if h > b[5] + 1e-6:
                    b[5], b[2] = h, bottom + h / 2.0
                    p = replace(
                        p,
                        cuboid_points=box7_to_cvat_cuboid16(b),
                        heading_points=(box7_to_heading_cuboid16(b) if p.heading_points is not None else None),
                    )
            new.append(p)
        out[fidx] = new
    return out
