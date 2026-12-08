"""What every tool takes and returns, and the list of tools the sidecar offers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from app.modules.lidar_3d.tools.boxes import points_to_box9
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud, PointCloudCache


@dataclass(frozen=True)
class ToolBox:
    """One box as the UI sees it (unsaved edits included). ``points`` are CVAT cuboid points."""

    client_id: int
    label: str
    frame: int
    points: List[float]
    server_id: Optional[int] = None

    @property
    def box9(self) -> np.ndarray:
        return points_to_box9(self.points)


@dataclass
class ToolInput:
    job_id: int
    # The boxes the tool works on.
    boxes: List[ToolBox]
    frame: Optional[int] = None
    frames: Optional[List[int]] = None
    options: Dict[str, Any] = field(default_factory=dict)
    # Boxes the tool may read but does not change: the other objects on the same frames (their points are
    # not this object's), and the same object on other frames (its motion).
    context: List[ToolBox] = field(default_factory=list)
    # Ground anchors: boxes the annotator marked as sitting on the ground, on the frames where they exist.
    anchors: List[ToolBox] = field(default_factory=list)
    # First and last frame of the job, so a tool can read neighbouring frames.
    frame_range: Optional[Tuple[int, int]] = None

    def has_frame(self, frame: int) -> bool:
        if self.frame_range is None:
            return False
        return self.frame_range[0] <= frame <= self.frame_range[1]


def by_object(boxes: Iterable[ToolBox]) -> Dict[int, List[ToolBox]]:
    """Boxes grouped by object (client id), each list sorted by frame."""
    out: Dict[int, List[ToolBox]] = {}
    for box in boxes:
        out.setdefault(box.client_id, []).append(box)
    for items in out.values():
        items.sort(key=lambda b: b.frame)
    return out


def by_frame(boxes: Iterable[ToolBox]) -> Dict[int, List[ToolBox]]:
    out: Dict[int, List[ToolBox]] = {}
    for box in boxes:
        out.setdefault(box.frame, []).append(box)
    return out


@dataclass
class Proposal:
    client_id: int
    frame: int
    points: List[float]


@dataclass
class ToolResult:
    proposals: List[Proposal]
    report: List[Dict[str, Any]]
    summary: str


@dataclass
class ToolContext:
    job_id: int
    clouds: PointCloudCache

    def cloud(self, frame: int) -> FrameCloud:
        return self.clouds.get(self.job_id, frame)

    def clouds_for(self, frames: Iterable[int]) -> Dict[int, FrameCloud]:
        return self.clouds.get_many(self.job_id, frames)


ToolRun = Callable[[ToolContext, ToolInput], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    id: str
    title: str
    run: ToolRun
    # Shown only in development builds of the UI.
    dev_only: bool = False


def registered_tools() -> Dict[str, ToolSpec]:
    """Tools by id. The UI enables a menu entry only when its tool is listed here."""
    from app.modules.lidar_3d.tools import ground_tools, heading, raise_test, snap_tools, track

    specs = [
        snap_tools.SNAP_FRAME,
        snap_tools.SNAP_MEASURE,
        snap_tools.SNAP_ALL,
        ground_tools.FIT_GROUND,
        ground_tools.FIT_GROUND_ALL,
        heading.ALIGN_HEADING,
        heading.CHECK_HEADING,
        ground_tools.FIT_GROUND_TRACK,
        track.SNAP_SEQUENCE,
        track.FIX_FLIPS,
        track.ALIGN_HEADING_TRACK,
        track.ANALYZE_TRACK,
        raise_test.SPEC,
    ]
    return {spec.id: spec for spec in specs}
