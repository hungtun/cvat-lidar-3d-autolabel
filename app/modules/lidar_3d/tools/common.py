"""Pieces every point cloud tool needs: other objects on a frame, neighbouring frames, anchors, report rows."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.tools.base import ToolBox, ToolContext, ToolInput, by_frame
from app.modules.lidar_3d.tools.boxes import points_in_box
from app.modules.lidar_3d.tools.ground import AnchorPlane, DatumPlane, GroundConfig, datum_plane_corrections
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud


def require_boxes(req: ToolInput, what: str = "a cuboid") -> None:
    if not req.boxes:
        raise ConfigurationError(f"Nothing to work on: select {what} first.")


def option(req: ToolInput, name: str, default: Any, kind: type = float, low: Any = None, high: Any = None) -> Any:
    """``req.options[name]`` converted to ``kind`` and checked against ``[low, high]``."""
    raw = req.options.get(name, default)
    try:
        value = kind(raw)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Option '{name}' must be a {kind.__name__}, got {raw!r}.") from exc
    if (low is not None and value < low) or (high is not None and value > high):
        raise ConfigurationError(f"Option '{name}' must be within [{low}, {high}], got {value}.")
    return value


def exclude_for(others: Dict[int, List[ToolBox]], frame: int, client_id: int) -> List[np.ndarray]:
    """Boxes of the other objects on ``frame`` (``others`` from :func:`boxes_by_frame`)."""
    return [b.box9 for b in others.get(frame, []) if b.client_id != client_id]


def boxes_by_frame(req: ToolInput) -> Dict[int, List[ToolBox]]:
    """Every box the request carries (worked-on and context), by frame; a box seen twice is kept once."""
    seen: Dict[Tuple[int, int], ToolBox] = {}
    for b in list(req.context) + list(req.boxes):
        seen[(b.client_id, b.frame)] = b
    return by_frame(seen.values())


def anchors_by_frame(req: ToolInput) -> Dict[int, List[AnchorPlane]]:
    out: Dict[int, List[AnchorPlane]] = {}
    for a in req.anchors:
        out.setdefault(a.frame, []).append(AnchorPlane.from_box9(a.client_id, a.box9))
    return out


def neighbour_frames(req: ToolInput, frame: int, k: int) -> List[int]:
    """Frames within ``k`` of ``frame`` that the job has (needs ``frame_range``)."""
    if req.frame_range is None or k <= 0:
        return []
    lo, hi = req.frame_range
    return [f for f in range(max(lo, frame - k), min(hi, frame + k) + 1) if f != frame]


def neighbour_loader(
    ctx: ToolContext, req: ToolInput, frame: int, cfg: GroundConfig,
) -> Callable[[], List[Tuple[FrameCloud, DatumPlane]]]:
    """Loads the neighbouring frames of ``frame`` on first call, with their height/tilt corrections."""
    cache: Dict[str, List[Tuple[FrameCloud, DatumPlane]]] = {}

    def load() -> List[Tuple[FrameCloud, DatumPlane]]:
        if "v" not in cache:
            frames = neighbour_frames(req, frame, cfg.neighbour_frames)
            if not frames:
                cache["v"] = []
            else:
                clouds = ctx.clouds_for(frames + [frame])
                corr = datum_plane_corrections(clouds, frame, cfg)
                cache["v"] = [(clouds[f], corr[f]) for f in frames if f in corr]
        return cache["v"]

    return load


def count_points(cloud: FrameCloud, box9: Sequence[float]) -> int:
    b = np.asarray(box9, dtype=np.float64)
    reach = 0.5 * math.sqrt(b[3] ** 2 + b[4] ** 2 + b[5] ** 2) + 0.1
    d2 = (cloud.points[:, 0] - b[0]) ** 2 + (cloud.points[:, 1] - b[1]) ** 2
    near = cloud.points[d2 <= reach * reach]
    return int(points_in_box(near, b).sum()) if len(near) else 0


def deg(rad: float) -> float:
    return round(math.degrees(float(rad)), 1)


def counts_text(counts: Dict[str, int]) -> str:
    return ", ".join(f"{name} {n}" for name, n in counts.items() if n)


def frames_text(frames: Iterable[int]) -> str:
    """``3-7, 9, 12-13`` for a set of frames."""
    fs = sorted(set(frames))
    if not fs:
        return "-"
    parts: List[str] = []
    start = prev = fs[0]
    for f in fs[1:] + [None]:  # type: ignore[list-item]
        if f is not None and f == prev + 1:
            prev = f
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        if f is not None:
            start = prev = f
    return ", ".join(parts)


def frame_dt(req: ToolInput) -> float:
    """Seconds between two frames (nuScenes keyframes: 0.5 s); a request may set ``frame_dt``."""
    return option(req, "frame_dt", 0.5, float, 0.01, 10.0)


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def global_xy(cloud: FrameCloud, box9: Sequence[float]) -> np.ndarray:
    return cloud.to_global(np.asarray([box9[:3]], dtype=np.float64))[0, :2]


def global_yaw(cloud: FrameCloud, yaw: float) -> float:
    h = cloud.pose[:3, :3] @ np.array([math.cos(yaw), math.sin(yaw), 0.0])
    return math.atan2(float(h[1]), float(h[0]))


def lidar_yaw(cloud: FrameCloud, yaw_global: float) -> float:
    h = cloud.pose[:3, :3].T @ np.array([math.cos(yaw_global), math.sin(yaw_global), 0.0])
    return math.atan2(float(h[1]), float(h[0]))
