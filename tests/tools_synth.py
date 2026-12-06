"""Synthetic point clouds for the annotation tool tests: roads, kerbs, cars, people, frames with poses."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from app.modules.lidar_3d.tools.base import ToolBox, ToolContext
from app.modules.lidar_3d.tools.boxes import box9_to_points, rotation_matrix
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud


def pose(tx: float = 0.0, ty: float = 0.0, yaw: float = 0.0, tz: float = 0.0) -> np.ndarray:
    p = np.eye(4)
    p[:3, :3] = rotation_matrix(yaw)
    p[:3, 3] = [tx, ty, tz]
    return p


def road(
    x0: float, x1: float, y0: float, y1: float,
    plane=(0.0, 0.0, -1.8), step: float = 0.2, noise: float = 0.01, seed: int = 0,
) -> np.ndarray:
    """Points of the plane ``z = a x + b y + c`` on a grid over ``[x0, x1] x [y0, y1]``."""
    rng = np.random.default_rng(seed)
    xs = np.arange(x0, x1, step)
    ys = np.arange(y0, y1, step)
    g = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape(-1, 2)
    a, b, c = plane
    z = a * g[:, 0] + b * g[:, 1] + c + rng.normal(0.0, noise, len(g))
    return np.column_stack([g, z])


def drop_disc(points: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    keep = (points[:, 0] - cx) ** 2 + (points[:, 1] - cy) ** 2 > r * r
    return points[keep]


def drop_rect(points: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    inside = (points[:, 0] >= x0) & (points[:, 0] <= x1) & (points[:, 1] >= y0) & (points[:, 1] <= y1)
    return points[~inside]


def box_surface(box9: Sequence[float], step: float = 0.1, faces: str = "all", seed: int = 0) -> np.ndarray:
    """Points on the faces of a box (``faces``: 'all', or letters of the visible ones: f b l r t)."""
    cx, cy, cz, l, w, h, yaw = [float(v) for v in box9[:7]]
    pitch = float(box9[7]) if len(box9) > 7 else 0.0
    roll = float(box9[8]) if len(box9) > 8 else 0.0
    us = np.arange(-l / 2, l / 2 + 1e-9, step)
    vs = np.arange(-w / 2, w / 2 + 1e-9, step)
    zs = np.arange(-h / 2 + 0.25, h / 2 + 1e-9, step)  # lowest 25 cm: wheels / under the body, seen rarely
    parts = []
    want = "fblrt" if faces == "all" else faces
    if "f" in want:
        g = np.stack(np.meshgrid(vs, zs, indexing="ij"), -1).reshape(-1, 2)
        parts.append(np.column_stack([np.full(len(g), l / 2), g[:, 0], g[:, 1]]))
    if "b" in want:
        g = np.stack(np.meshgrid(vs, zs, indexing="ij"), -1).reshape(-1, 2)
        parts.append(np.column_stack([np.full(len(g), -l / 2), g[:, 0], g[:, 1]]))
    if "l" in want:
        g = np.stack(np.meshgrid(us, zs, indexing="ij"), -1).reshape(-1, 2)
        parts.append(np.column_stack([g[:, 0], np.full(len(g), w / 2), g[:, 1]]))
    if "r" in want:
        g = np.stack(np.meshgrid(us, zs, indexing="ij"), -1).reshape(-1, 2)
        parts.append(np.column_stack([g[:, 0], np.full(len(g), -w / 2), g[:, 1]]))
    if "t" in want:
        g = np.stack(np.meshgrid(us, vs, indexing="ij"), -1).reshape(-1, 2)
        parts.append(np.column_stack([g[:, 0], g[:, 1], np.full(len(g), h / 2)]))
    local = np.concatenate(parts)
    rng = np.random.default_rng(seed)
    local = local + rng.normal(0.0, 0.01, local.shape)
    return local @ rotation_matrix(yaw, pitch, roll).T + [cx, cy, cz]


def visible_faces(box9: Sequence[float], sensor=(0.0, 0.0)) -> str:
    """Faces of a level box the sensor sees (letters for :func:`box_surface`); the roof is always seen."""
    cx, cy, _cz, l, w, _h, yaw = [float(v) for v in box9[:7]]
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = sensor[0] - cx, sensor[1] - cy
    u, v = dx * c + dy * s, -dx * s + dy * c
    faces = "t"
    faces += "f" if u > l / 2 else "b" if u < -l / 2 else ""
    faces += "l" if v > w / 2 else "r" if v < -w / 2 else ""
    return faces


def wheels(box9: Sequence[float]) -> np.ndarray:
    """A few points where the four wheels touch the road (what keeps a car from sinking)."""
    cx, cy, cz, l, w, h, yaw = [float(v) for v in box9[:7]]
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for du in (-0.35 * l, 0.35 * l):
        for dv in (-0.4 * w, 0.4 * w):
            for dz in (0.02, 0.06, 0.10, 0.14, 0.18):
                pts.append([cx + du * c - dv * s, cy + du * s + dv * c, cz - h / 2 + dz])
    return np.asarray(pts)


def car_on(plane, x: float, y: float, yaw: float = 0.0, lwh=(4.5, 1.9, 1.6)) -> np.ndarray:
    """A level box9 standing on ``plane`` at ``(x, y)``."""
    a, b, c = plane
    l, w, h = lwh
    return np.array([x, y, a * x + b * y + c + h / 2, l, w, h, yaw, 0.0, 0.0])


def cloud(points: np.ndarray, frame: int = 0, p: Optional[np.ndarray] = None, job_id: int = 1) -> FrameCloud:
    return FrameCloud(
        job_id=job_id, frame=frame, points=np.ascontiguousarray(points, dtype=np.float32),
        pose=pose() if p is None else p,
    )


def tool_box(box9: Sequence[float], client_id: int = 1, frame: int = 0, label: str = "car") -> ToolBox:
    return ToolBox(client_id=client_id, label=label, frame=frame, points=box9_to_points(box9))


class FakeClouds:
    """Stands in for PointCloudCache: frames are given up front."""

    def __init__(self, clouds: Dict[int, FrameCloud]) -> None:
        self.clouds = clouds
        self.requested: List[int] = []

    def get(self, job_id: int, frame: int) -> FrameCloud:
        return self.get_many(job_id, [frame])[frame]

    def get_many(self, job_id: int, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        out = {}
        for f in frames:
            self.requested.append(int(f))
            out[int(f)] = self.clouds[int(f)]
        return out


def context(clouds: Dict[int, FrameCloud], job_id: int = 1) -> ToolContext:
    return ToolContext(job_id=job_id, clouds=FakeClouds(clouds))  # type: ignore[arg-type]
