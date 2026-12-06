"""Heading against motion: Align heading to motion, Check heading (this frame), and the track versions'
shared parts (docs/VINFAST_TOOLS_PLAN.md, phases 4 and 6).

Motion comes from the object's box on the neighbouring frames, in global coordinates (the ego moves): a
straight line fitted to the centres within ``half_window`` frames. Under ``min_speed`` m/s (about 1 m/s) the
direction is noise and nothing is changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.modules.lidar_3d.tools.base import Proposal, ToolBox, ToolContext, ToolInput, ToolResult, ToolSpec
from app.modules.lidar_3d.tools.boxes import box9_to_points
from app.modules.lidar_3d.tools.common import frame_dt, global_xy, global_yaw, lidar_yaw, option, require_boxes, wrap
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud

MIN_SPEED = 1.0          # m/s
HALF_WINDOW = 2          # frames on each side used for the motion
OFF_DEG = 30.0           # heading further than this from the motion is reported
BACKWARDS_DEG = 150.0    # ... and this far is "backwards"
ALIGNED_DEG = 2.0        # closer than this: already aligned, no proposal


@dataclass
class Motion:
    velocity: np.ndarray  # global, m/s
    frames: int           # frames used

    @property
    def speed(self) -> float:
        return float(np.linalg.norm(self.velocity))

    @property
    def yaw(self) -> float:
        return math.atan2(float(self.velocity[1]), float(self.velocity[0]))


def motion_at(frame: int, positions: Dict[int, np.ndarray], dt: float, half_window: int = HALF_WINDOW) -> Optional[Motion]:
    """Velocity at ``frame`` from the global centres on frames within ``half_window`` (least squares line)."""
    near = sorted(f for f in positions if abs(f - frame) <= half_window)
    if len(near) < 2 or near[-1] - near[0] < 1:
        return None
    t = np.array([(f - frame) * dt for f in near])
    xy = np.array([positions[f] for f in near])
    A = np.column_stack([t, np.ones(len(t))])
    sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
    return Motion(velocity=sol[0], frames=len(near))


def object_positions(
    boxes: Sequence[ToolBox], clouds: Dict[int, FrameCloud],
) -> Dict[int, np.ndarray]:
    return {b.frame: global_xy(clouds[b.frame], b.box9) for b in boxes if b.frame in clouds}


def track_of(req: ToolInput, client_id: int) -> List[ToolBox]:
    """The object on every frame the request carries (worked-on boxes first, context for the rest)."""
    seen: Dict[int, ToolBox] = {}
    for b in list(req.context) + list(req.boxes):
        if b.client_id == client_id:
            seen[b.frame] = b
    return [seen[f] for f in sorted(seen)]


def _frames_for_motion(req: ToolInput, boxes: Sequence[ToolBox], half_window: int) -> List[int]:
    wanted = set()
    for box in boxes:
        for other in track_of(req, box.client_id):
            if abs(other.frame - box.frame) <= half_window:
                wanted.add(other.frame)
    return sorted(wanted)


def heading_offset(box: ToolBox, cloud: FrameCloud, motion: Motion) -> float:
    """Box heading minus motion direction, in [-pi, pi]."""
    return wrap(global_yaw(cloud, float(box.box9[6])) - motion.yaw)


def run_align_heading(ctx: ToolContext, req: ToolInput) -> ToolResult:
    require_boxes(req)
    dt = frame_dt(req)
    min_speed = option(req, "min_speed", MIN_SPEED, float, 0.0, 50.0)
    clouds = ctx.clouds_for(_frames_for_motion(req, req.boxes, HALF_WINDOW))
    proposals: List[Proposal] = []
    rows = []
    for box in sorted(req.boxes, key=lambda b: (b.frame, b.client_id)):
        positions = object_positions(track_of(req, box.client_id), clouds)
        motion = motion_at(box.frame, positions, dt)
        row = {"client_id": box.client_id, "frame": box.frame, "label": box.label}
        if motion is None:
            row["note"] = "no neighbouring frame with this object"
        elif motion.speed < min_speed:
            row["note"] = f"standing still ({motion.speed:.1f} m/s)"
        else:
            off = heading_offset(box, clouds[box.frame], motion)
            row["speed"] = round(motion.speed, 1)
            row["heading_change"] = round(-math.degrees(off), 1)
            if abs(math.degrees(off)) < ALIGNED_DEG:
                row["note"] = "already aligned"
            else:
                new = box.box9.copy()
                new[6] = lidar_yaw(clouds[box.frame], motion.yaw)
                proposals.append(Proposal(box.client_id, box.frame, box9_to_points(new, box.points)))
        rows.append(row)
    if proposals:
        turns = [abs(r["heading_change"]) for r in rows if "heading_change" in r and r.get("note") is None]
        summary = f"Heading aligned to motion on {len(proposals)} box(es), turned up to {max(turns):.0f}°."
    else:
        summary = "Nothing to align: " + (rows[0].get("note", "") if rows else "no box") + "."
    return ToolResult(proposals=proposals, report=rows, summary=summary)


def judge(off_rad: float) -> str:
    off = abs(math.degrees(off_rad))
    if off >= BACKWARDS_DEG:
        return f"backwards ({off:.0f}° from the motion)"
    if off > OFF_DEG:
        return f"off by {off:.0f}°"
    return f"ok ({off:.0f}°)"


def run_check_heading(ctx: ToolContext, req: ToolInput) -> ToolResult:
    require_boxes(req)
    dt = frame_dt(req)
    min_speed = option(req, "min_speed", MIN_SPEED, float, 0.0, 50.0)
    clouds = ctx.clouds_for(_frames_for_motion(req, req.boxes, HALF_WINDOW))
    rows = []
    bad = 0
    for box in sorted(req.boxes, key=lambda b: (b.frame, b.client_id)):
        motion = motion_at(box.frame, object_positions(track_of(req, box.client_id), clouds), dt)
        row = {"client_id": box.client_id, "frame": box.frame, "label": box.label}
        if motion is None:
            row["note"] = "no neighbouring frame with this object"
        elif motion.speed < min_speed:
            row["note"] = f"standing still ({motion.speed:.1f} m/s): heading not checked"
        else:
            verdict = judge(heading_offset(box, clouds[box.frame], motion))
            row["speed"] = round(motion.speed, 1)
            row["note"] = verdict
            bad += 0 if verdict.startswith("ok") else 1
        rows.append(row)
    checked = sum(1 for r in rows if "speed" in r)
    if not checked:
        summary = "Heading not checked: " + (rows[0].get("note", "") if rows else "no box") + "."
    elif bad:
        summary = f"Heading checked on {checked} box(es): {bad} do not follow the motion."
    else:
        summary = f"Heading checked on {checked} box(es): all follow the motion."
    return ToolResult(proposals=[], report=rows, summary=summary)


ALIGN_HEADING = ToolSpec(id="align-heading", title="Align heading to motion", run=run_align_heading)
CHECK_HEADING = ToolSpec(id="check-heading", title="Check heading", run=run_check_heading)


def track_motions(
    track: Sequence[ToolBox], clouds: Dict[int, FrameCloud], dt: float, half_window: int = HALF_WINDOW,
) -> Dict[int, Optional[Motion]]:
    positions = object_positions(track, clouds)
    return {b.frame: motion_at(b.frame, positions, dt, half_window) for b in track}


def moving_frames(motions: Dict[int, Optional[Motion]], min_speed: float) -> List[int]:
    return [f for f, m in motions.items() if m is not None and m.speed >= min_speed]

