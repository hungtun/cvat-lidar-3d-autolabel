"""Fit ground for auto label: every box's bottom on the road under it, the way the Fit ground on the track tool does.

The annotation guideline asks for a box whose bottom touches the road, neither floating nor sunk, with a height
that changes smoothly along a track. The pipeline sets each box's height from its own frame's ground estimate;
this step runs :func:`app.modules.lidar_3d.tools.ground_tools.fit_ground_track` on every track instead, which
fits the road around the box (this frame, then with the neighbouring frames, then the road under the ego, then a
grid of lowest points), rejects a road found on a kerb or a pavement, and smooths the height over the track (a
standing object gets one height, a moving one a sliding median).

With ``tilt`` (the default) a box on a sloped road takes the road's pitch and roll, so its bottom lies on the
road in the side and front views; on a road flatter than ``GroundConfig.min_tilt_deg`` it stays flat. Without
``tilt`` only the height of the box changes. Yaw and size are never changed. A box whose ground could not be
found keeps its place.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_heading_cuboid16
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7
from app.modules.lidar_3d.tools.base import ToolBox
from app.modules.lidar_3d.tools.boxes import bottom_centre, box9_to_points
from app.modules.lidar_3d.tools.ground import GroundConfig
from app.modules.lidar_3d.tools.ground_tools import fit_ground_track
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud

logger = logging.getLogger(__name__)

MIN_MOVE_M = 0.01      # a box moved less than this ...
MIN_TURN_RAD = 0.002   # ... and turned less than this is left as it was


def fit_ground_sequence(
    preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
    points_by_frame: Mapping[int, np.ndarray],
    poses: Mapping[int, Optional[np.ndarray]],
    *,
    classes: Optional[Iterable[str]] = None,
    cfg: Optional[GroundConfig] = None,
    max_move_m: float = 1.0,
    tilt: bool = True,
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int]:
    """Return the predictions with their heights fitted to the road, and how many boxes moved.

    ``points_by_frame`` are the LiDAR points of each frame (the same frame as the boxes) and ``poses`` the
    LiDAR -> global transforms; a frame without either is left as it is. ``classes`` limits the step to those
    classes (all when None). A fitted bottom further than ``max_move_m`` from the pipeline's is not trusted.
    """
    cfg = cfg or GroundConfig()
    wanted = None if classes is None else {str(c) for c in classes}
    clouds: Dict[int, FrameCloud] = {}
    for f, pts in points_by_frame.items():
        pose = poses.get(f)
        if pose is None or pts is None or len(pts) == 0:
            continue
        xyz = np.asarray(pts, dtype=np.float32)[:, :3]
        xyz = xyz[np.all(np.isfinite(xyz), axis=1)]
        clouds[f] = FrameCloud(job_id=0, frame=int(f), points=xyz, pose=np.asarray(pose, dtype=np.float64))
    out: Dict[int, List[CuboidPrediction3D]] = {f: list(ps) for f, ps in preds_by_frame.items()}
    if not clouds:
        return out, 0

    # One ToolBox per prediction; an untracked box is its own one-frame track.
    boxes_of: Dict[int, List[ToolBox]] = {}
    where: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (client id, frame) -> (frame, index in out[frame])
    others: Dict[int, List[ToolBox]] = {}
    next_free = -1
    for f in sorted(out):
        if f not in clouds:
            continue
        for i, p in enumerate(out[f]):
            cid = int(p.track_id) if p.track_id > 0 else next_free
            if p.track_id <= 0:
                next_free -= 1
            box = ToolBox(client_id=cid, label=p.cls_type, frame=int(f), points=list(p.cuboid_points))
            others.setdefault(f, []).append(box)
            if wanted is None or p.cls_type in wanted:
                boxes_of.setdefault(cid, []).append(box)
                where[(cid, int(f))] = (f, i)

    frames = sorted(clouds)
    k = int(cfg.neighbour_frames)
    neighbours_of = {f: [g for g in frames if g != f and abs(g - f) <= k] for f in frames}

    moved = 0
    for cid, boxes in boxes_of.items():
        try:
            results = fit_ground_track(
                boxes, clouds, others=others, anchors={}, neighbours_of=neighbours_of, cfg=cfg, tilt=tilt,
            )
        except (ValueError, np.linalg.LinAlgError) as exc:  # one odd track must not stop the run
            logger.warning("Fit ground skipped track %s: %s", cid, exc)
            continue
        for box, res, _note in results:
            if res.box9 is None:
                continue
            dz = float(bottom_centre(res.box9)[2] - bottom_centre(box.box9)[2])
            turned = float(np.max(np.abs(res.box9[7:9] - box.box9[7:9])))
            if abs(dz) > max_move_m or (abs(dz) < MIN_MOVE_M and turned < MIN_TURN_RAD):
                continue
            f, i = where[(cid, box.frame)]
            p = out[f][i]
            pts = [round(v, 4) for v in box9_to_points(res.box9, p.cuboid_points)]
            b7 = np.asarray(cvat_cuboid_to_box7(pts), dtype=np.float64)
            out[f][i] = dataclasses.replace(
                p,
                cuboid_points=pts,
                heading_points=box7_to_heading_cuboid16(b7) if p.heading_points is not None else None,
            )
            moved += 1
    return out, moved
