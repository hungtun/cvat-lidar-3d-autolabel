"""Put standing objects back into the frames where detection missed them.

A parked car, a cone or a barrier stays at one place in the world while the ego drives past it. In a
frame where it is far or half hidden it has a handful of LiDAR points and the camera-first detector
often misses it, yet the same object was found in other frames of the sequence. The tracker gives such a
track one world position (``nuscenes_tracker``: stationary tracks), so the box is known for every frame:

1. A track is standing when it has at least ``min_frames`` boxes and its world centres stay within
   ``max_spread_m`` of their median.
2. For every frame of the sequence without a box of that track, the world box is moved into the frame
   through the frame's pose. It is added when
   - it is within the class's range (``CLASS_MAX_RANGE_M``),
   - at least ``min_pts`` LiDAR points of that frame lie in the box, above its bottom by ``z_skip_m``
     (ground hits do not count; no point means hidden or gone),
   - it collides with no box of the frame (``boxes_conflict``, the rule of the last clean-up) and overlaps none
     by more than ``max_ios`` (IoS in BEV), boxes added before included.
3. The added box keeps the track id, class and attributes; its confidence is the track's median times
   ``conf_scale``.

On nuScenes mini (mini_train to choose, mini_val held out; docs/TRACKING.md, section 11) this raised mAP
0.256 -> 0.293 (train) and 0.439 -> 0.557 (val). Refitting the box on the points of all frames was
also tried and made the centre worse on mini_val, so the box itself is left as the tracker made it.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_pipeline import CLASS_MAX_RANGE_M
from app.modules.lidar_3d.nuscenes_tracker import bev_oriented_overlap
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7
from app.modules.lidar_3d.sequence_postprocess import boxes_conflict


@dataclass
class StaticFillConfig:
    min_frames: int = 3
    max_spread_m: float = 0.3
    min_pts: int = 1
    z_skip_m: float = 0.15
    margin_m: float = 0.1
    max_ios: float = 0.3
    conf_scale: float = 0.8
    default_range_m: float = 50.0


def _yaw_of(pose: np.ndarray) -> float:
    return math.atan2(float(pose[1, 0]), float(pose[0, 0]))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def box_to_world(box7: Sequence[float], pose: np.ndarray) -> np.ndarray:
    c = pose @ np.array([box7[0], box7[1], box7[2], 1.0], dtype=np.float64)
    return np.array([c[0], c[1], c[2], box7[3], box7[4], box7[5], _wrap(float(box7[6]) + _yaw_of(pose))])


def box_from_world(box_w: Sequence[float], pose: np.ndarray) -> np.ndarray:
    c = np.linalg.inv(pose) @ np.array([box_w[0], box_w[1], box_w[2], 1.0], dtype=np.float64)
    return np.array([c[0], c[1], c[2], box_w[3], box_w[4], box_w[5], _wrap(float(box_w[6]) - _yaw_of(pose))])


def count_support(points: np.ndarray, box7: Sequence[float], margin_m: float, z_skip_m: float) -> int:
    """Points inside the box (grown by ``margin_m`` sideways), above its bottom by ``z_skip_m``."""
    if points is None or len(points) == 0:
        return 0
    cx, cy, cz, l, w, h, yaw = (float(v) for v in box7[:7])
    pts = np.asarray(points, dtype=np.float64)[:, :3]
    bottom = cz - h / 2.0
    zmask = (pts[:, 2] > bottom + z_skip_m) & (pts[:, 2] < cz + h / 2.0 + margin_m)
    if not zmask.any():
        return 0
    p = pts[zmask]
    dx, dy = p[:, 0] - cx, p[:, 1] - cy
    c, s = math.cos(yaw), math.sin(yaw)
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return int(np.sum((np.abs(u) <= l / 2.0 + margin_m) & (np.abs(v) <= w / 2.0 + margin_m)))


def thin_points(points: np.ndarray, voxel_m: float = 0.1) -> np.ndarray:
    """One point per occupied voxel (xyz, float32): enough for ``count_support`` with ``min_pts`` = 1."""
    pts = np.asarray(points, dtype=np.float32)[:, :3]
    if len(pts) == 0:
        return pts
    keys = np.floor(pts / float(voxel_m)).astype(np.int32)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def _standing_tracks(
    preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
    poses: Mapping[int, np.ndarray],
    classes: Iterable[str],
    cfg: StaticFillConfig,
) -> Dict[Tuple[int, str], Tuple[List[Tuple[int, int]], np.ndarray]]:
    wanted = set(classes)
    tracks: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
    for f, preds in preds_by_frame.items():
        if f not in poses:
            continue
        for i, p in enumerate(preds):
            if p.track_id > 0 and p.cls_type in wanted:
                tracks.setdefault((p.track_id, p.cls_type), []).append((f, i))
    out: Dict[Tuple[int, str], Tuple[List[Tuple[int, int]], np.ndarray]] = {}
    for key, items in tracks.items():
        if len(items) < cfg.min_frames:
            continue
        world = np.array(
            [box_to_world(cvat_cuboid_to_box7(preds_by_frame[f][i].cuboid_points), poses[f]) for f, i in items]
        )
        med = np.median(world[:, :2], axis=0)
        spread = np.linalg.norm(world[:, :2] - med, axis=1)
        if float(np.quantile(spread, getattr(cfg, "spread_quantile", 1.0))) > cfg.max_spread_m:
            continue
        out[key] = (sorted(items), world)
    return out


def fill_static_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    points_by_frame: Mapping[int, np.ndarray],
    poses: Mapping[int, Optional[np.ndarray]],
    classes: Iterable[str],
    config: Optional[StaticFillConfig] = None,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int]:
    """Copy standing tracks into the frames that miss them. Returns the new per-frame lists and the count added.

    ``points_by_frame`` and ``poses`` (``T_lidar_to_global``) are per frame; frames without either are skipped.
    """
    cfg = config or StaticFillConfig()
    valid_poses = {f: np.asarray(p, dtype=np.float64) for f, p in poses.items() if p is not None}
    out = {f: list(v) for f, v in preds_by_frame.items()}
    classes = list(classes)
    if not classes or len(valid_poses) < 2:
        return out, 0
    frames = sorted(f for f in valid_poses if f in points_by_frame)
    boxes_by_frame = {f: [(p.cls_type, cvat_cuboid_to_box7(p.cuboid_points)) for p in out.get(f, [])] for f in frames}
    added = 0
    for (_tid, cls), (items, world) in sorted(_standing_tracks(out, valid_poses, classes, cfg).items()):
        have = {f for f, _ in items}
        box_w = world[len(world) // 2].copy()
        box_w[:3] = np.median(world[:, :3], axis=0)
        f0, i0 = items[0]
        template = preds_by_frame[f0][i0]
        conf = float(np.median([preds_by_frame[f][i].confidence for f, i in items])) * cfg.conf_scale
        max_range = float(CLASS_MAX_RANGE_M.get(cls, cfg.default_range_m))
        for f in frames:
            if f in have:
                continue
            box = box_from_world(box_w, valid_poses[f])
            if math.hypot(box[0], box[1]) > max_range:
                continue
            if count_support(points_by_frame[f], box, cfg.margin_m, cfg.z_skip_m) < cfg.min_pts:
                continue
            if any(
                bev_oriented_overlap(box, other)[1] > cfg.max_ios or boxes_conflict(cls, box, other_cls, other)
                for other_cls, other in boxes_by_frame[f]
            ):
                continue
            out.setdefault(f, []).append(
                dataclasses.replace(
                    template,
                    cuboid_points=box7_to_cvat_cuboid16(box),
                    heading_points=(box7_to_heading_cuboid16(box) if template.heading_points is not None else None),
                    confidence=conf,
                    num_pts=0,
                    attributes=dict(template.attributes or {}),
                )
            )
            boxes_by_frame[f].append((cls, tuple(float(v) for v in box)))
            added += 1
    return out, added


@dataclass
class ShapeHeadingConfig:
    """Settings of ``orient_standing_tracks`` (docs/TRACKING.md, section 16)."""

    min_frames: int = 2
    max_spread_m: float = 0.3
    # Share of the boxes that must stay within ``max_spread_m``. With 1.0 a single badly placed box hides a parked
    # car from both cues (docs/EXPERIMENT_LOG.md, K.11).
    spread_quantile: float = 1.0
    margin_m: float = 0.1
    z_margin_m: float = 0.2
    min_pts: int = 30
    min_end_pts: int = 5
    min_diff_m: float = 0.05
    # Camera vote: the track's mean p_front must be this far from 0.5 to decide.
    camera_margin: float = 0.1
    # Weight each box's vote by how sure it is (|p_front - 0.5|). The DINOv2 preprocessing keeps the middle square
    # of a crop, so a side view of a long vehicle loses both ends and gives a vote near 0.5 or a wrong sure one,
    # while end-on views keep the whole vehicle; a plain mean lets the many unsure side views drown the sure ones
    # (docs/TRACKING.md, section 24).
    camera_weighted: bool = False


def _shape_front_sign(
    box_w: np.ndarray,
    points_by_frame: Mapping[int, np.ndarray],
    poses: Mapping[int, np.ndarray],
    cfg: ShapeHeadingConfig,
) -> int:
    """+1 when the box's heading end is the lower one (a car's hood), -1 when it is the higher one, 0 undecided.

    The points of every frame inside the world box are put together. The ends are the outer thirds of their spread
    along the box axis (2nd to 98th percentile; the box itself is often longer than the part the scan sees), and an
    end's height is the 90th percentile of its points above the box bottom.
    """
    cx, cy, cz, l, w, h, yaw = (float(v) for v in box_w[:7])
    ux, uy = math.cos(yaw), math.sin(yaw)
    along, height = [], []
    for f, pose in poses.items():
        pts = points_by_frame.get(f)
        if pts is None or len(pts) == 0:
            continue
        p = np.asarray(pts, dtype=np.float64)[:, :3] @ pose[:3, :3].T + pose[:3, 3]
        dx, dy = p[:, 0] - cx, p[:, 1] - cy
        a = dx * ux + dy * uy
        c = -dx * uy + dy * ux
        m = (
            (np.abs(a) <= l / 2.0 + cfg.margin_m)
            & (np.abs(c) <= w / 2.0 + cfg.margin_m)
            & (np.abs(p[:, 2] - cz) <= h / 2.0 + cfg.z_margin_m)
        )
        along.append(a[m])
        height.append(p[m, 2] - (cz - h / 2.0))
    if not along:
        return 0
    a = np.concatenate(along)
    z = np.concatenate(height)
    if len(a) < cfg.min_pts:
        return 0
    lo, hi = np.percentile(a, 2), np.percentile(a, 98)
    third = (hi - lo) / 3.0
    front, rear = z[a > hi - third], z[a < lo + third]
    if len(front) < cfg.min_end_pts or len(rear) < cfg.min_end_pts:
        return 0
    diff = float(np.percentile(rear, 90) - np.percentile(front, 90))
    if diff > cfg.min_diff_m:
        return 1
    if diff < -cfg.min_diff_m:
        return -1
    return 0


def orient_standing_tracks(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    points_by_frame: Mapping[int, np.ndarray],
    poses: Mapping[int, Optional[np.ndarray]],
    classes: Iterable[str],
    config: Optional[ShapeHeadingConfig] = None,
    *,
    camera_classes: Iterable[str] = (),
    camera_vote: Optional[Callable[[Sequence[Tuple[int, np.ndarray]]], List[Optional[float]]]] = None,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int]:
    """Turn standing tracks so that every box points to the vehicle's front.

    A parked vehicle gives no motion, and seen from one side its box is almost symmetric, so its heading is a coin
    toss between the two ends (most 180 degree flips on nuScenes mini are standing vehicles). Two cues decide:

    - Camera (``camera_classes``, needs ``camera_vote``): for each box of the track, the probability that its
      heading is the front, from its camera crop (``heading_camera``, Orient Anything). The track's mean, with the
      boxes turned to a common reference, decides when it is more than ``camera_margin`` from 0.5.
    - Shape (``classes``, cars): the hood is lower than the roof and the boot (shape priors, Engelmann et al.,
      GCPR 2016); with the points of all frames together even a far car has enough of them. Used when the camera
      does not decide.

    Every box of a decided track is set to point to the front end (turned by 180 degrees where it does not).
    ``camera_vote`` takes (frame, box7) pairs and gives p_front or None per pair. Returns the new per-frame lists
    and the boxes turned.
    """
    cfg = config or ShapeHeadingConfig()
    valid_poses = {f: np.asarray(p, dtype=np.float64) for f, p in poses.items() if p is not None}
    out = {f: list(v) for f, v in preds_by_frame.items()}
    shape_cls = set(classes)
    cam_cls = set(camera_classes) if camera_vote is not None else set()
    if not (shape_cls or cam_cls) or not valid_poses:
        return out, 0
    used_poses = {f: valid_poses[f] for f in valid_poses if f in points_by_frame}
    tracks = sorted(_standing_tracks(out, valid_poses, shape_cls | cam_cls, cfg).items())
    requests: List[Tuple[int, np.ndarray]] = []
    owners: List[Tuple[int, int]] = []
    for t, ((_tid, cls), (items, _world)) in enumerate(tracks):
        if cls in cam_cls:
            for j, (f, i) in enumerate(items):
                requests.append((f, np.asarray(cvat_cuboid_to_box7(out[f][i].cuboid_points), dtype=np.float64)))
                owners.append((t, j))
    votes: Dict[int, List[Tuple[int, float]]] = {}
    if requests:
        assert camera_vote is not None
        for (t, j), pf in zip(owners, camera_vote(requests)):
            if pf is not None:
                votes.setdefault(t, []).append((j, float(pf)))
    turned = 0
    for t, ((_tid, cls), (items, world)) in enumerate(tracks):
        box_w = world[len(world) // 2].copy()
        box_w[:3] = np.median(world[:, :3], axis=0)
        ref = float(box_w[6])
        sign = 0
        if votes.get(t):
            q = np.array(
                [pf if abs(_wrap(float(world[j][6]) - ref)) <= math.pi / 2.0 else 1.0 - pf for j, pf in votes[t]]
            )
            if cfg.camera_weighted:
                w = np.abs(q - 0.5) + 1e-6
                mean_q = float(np.sum(w * q) / np.sum(w))
            else:
                mean_q = float(np.mean(q))
            sign = 1 if mean_q > 0.5 + cfg.camera_margin else -1 if mean_q < 0.5 - cfg.camera_margin else 0
        if sign == 0 and cls in shape_cls:
            sign = _shape_front_sign(box_w, points_by_frame, used_poses, cfg)
        if sign == 0:
            continue
        front_yaw = ref if sign > 0 else _wrap(ref + math.pi)
        for (f, i), wb in zip(items, world):
            if abs(_wrap(float(wb[6]) - front_yaw)) <= math.pi / 2.0:
                continue
            p = out[f][i]
            box = np.asarray(cvat_cuboid_to_box7(p.cuboid_points), dtype=np.float64)
            box[6] = _wrap(float(box[6]) + math.pi)
            out[f][i] = dataclasses.replace(
                p,
                cuboid_points=box7_to_cvat_cuboid16(box),
                heading_points=(box7_to_heading_cuboid16(box) if p.heading_points is not None else None),
            )
            turned += 1
    return out, turned
