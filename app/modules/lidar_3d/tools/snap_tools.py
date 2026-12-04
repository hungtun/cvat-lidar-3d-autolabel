"""Snap this frame, Snap + measure size, Snap every box of this frame (Auto ▸ This frame)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

import numpy as np

from app.modules.lidar_3d.tools.base import Proposal, ToolBox, ToolContext, ToolInput, ToolResult, ToolSpec
from app.modules.lidar_3d.tools.boxes import box9_to_points
from app.modules.lidar_3d.tools.common import (
    boxes_by_frame,
    count_points,
    exclude_for,
    neighbour_loader,
    require_boxes,
)
from app.modules.lidar_3d.tools.ground import GroundConfig
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud
from app.modules.lidar_3d.tools.snap import SnapConfig, SnapResult, snap_box


def snap_row(box: ToolBox, cloud: FrameCloud, res: SnapResult) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "client_id": box.client_id,
        "frame": box.frame,
        "label": box.label,
        "points_before": count_points(cloud, box.box9),
        "quality": res.quality,
    }
    if res.box9 is not None:
        row["points_after"] = count_points(cloud, res.box9)
        if res.ground is not None and res.ground.source:
            row["ground"] = res.ground.source
        row["size"] = " × ".join(f"{v:.2f}" for v in res.box9[3:6])
    if res.note:
        row["note"] = res.note
    return row


def snap_summary(rows: List[Dict[str, Any]], proposals: int, verb: str = "Snapped") -> str:
    done = [r for r in rows if "points_after" in r]
    if not done:
        return "No box snapped: " + (rows[0].get("note", "no points") if rows else "nothing to do") + "."
    before = sum(r["points_before"] for r in done)
    after = sum(r["points_after"] for r in done)
    notes = Counter(n.strip() for r in rows for n in str(r.get("note", "")).split(",") if n.strip())
    text = f"{verb} {proposals} box(es). Points in box {before} → {after}."
    if notes:
        text += " " + ", ".join(f"{name}: {n}" for name, n in notes.most_common())
        text += "."
    return text


def _run_snap(ctx: ToolContext, req: ToolInput, measure: bool) -> ToolResult:
    require_boxes(req)
    gcfg = GroundConfig()
    cfg = SnapConfig()
    clouds = ctx.clouds_for(sorted({b.frame for b in req.boxes}))
    others = boxes_by_frame(req)
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    loaders: Dict[int, Any] = {}
    for box in sorted(req.boxes, key=lambda b: (b.frame, b.client_id)):
        cloud = clouds[box.frame]
        loaders.setdefault(box.frame, neighbour_loader(ctx, req, box.frame, gcfg))
        res = snap_box(
            box.box9, box.label, cloud, measure=measure,
            exclude=exclude_for(others, box.frame, box.client_id),
            neighbours=loaders[box.frame], cfg=cfg, gcfg=gcfg,
        )
        rows.append(snap_row(box, cloud, res))
        if res.box9 is not None:
            proposals.append(Proposal(box.client_id, box.frame, box9_to_points(res.box9, box.points)))
    return ToolResult(proposals=proposals, report=rows, summary=snap_summary(rows, len(proposals)))


def run_snap_frame(ctx: ToolContext, req: ToolInput) -> ToolResult:
    return _run_snap(ctx, req, measure=False)


def run_snap_measure(ctx: ToolContext, req: ToolInput) -> ToolResult:
    return _run_snap(ctx, req, measure=True)


def run_snap_all(ctx: ToolContext, req: ToolInput) -> ToolResult:
    """Every box of the frame, the one with most points first. A snapped box owns its new points; a box not
    snapped yet shares the points near it: each goes to the nearer box centre (``snap.box_distance``)."""
    require_boxes(req, "a frame with cuboids")
    measure = bool(req.options.get("measure", False))
    gcfg = GroundConfig()
    cfg = SnapConfig()
    frames = sorted({b.frame for b in req.boxes})
    clouds = ctx.clouds_for(frames)
    context = boxes_by_frame(req)
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    for frame in frames:
        cloud = clouds[frame]
        loader = neighbour_loader(ctx, req, frame, gcfg)
        todo = [b for b in req.boxes if b.frame == frame]
        todo.sort(key=lambda b: -count_points(cloud, b.box9))
        todo_ids = {b.client_id for b in todo}
        # Boxes of the frame the tool does not change are taken as placed.
        placed: Dict[int, np.ndarray] = {
            b.client_id: b.box9 for b in context.get(frame, []) if b.client_id not in todo_ids}
        waiting: Dict[int, np.ndarray] = {b.client_id: b.box9 for b in todo}
        for box in todo:
            waiting.pop(box.client_id, None)
            res = snap_box(box.box9, box.label, cloud, measure=measure, exclude=list(placed.values()),
                           rivals=list(waiting.values()), neighbours=loader, cfg=cfg, gcfg=gcfg)
            rows.append(snap_row(box, cloud, res))
            placed[box.client_id] = res.box9 if res.box9 is not None else box.box9
            if res.box9 is not None:
                proposals.append(Proposal(box.client_id, box.frame, box9_to_points(res.box9, box.points)))
    rows.sort(key=lambda r: (r["frame"], r["client_id"]))
    return ToolResult(proposals=proposals, report=rows, summary=snap_summary(rows, len(proposals)))


SNAP_FRAME = ToolSpec(id="snap-frame", title="Snap this frame", run=run_snap_frame)
SNAP_MEASURE = ToolSpec(id="snap-measure", title="Snap + measure size", run=run_snap_measure)
SNAP_ALL = ToolSpec(id="snap-all", title="Snap every box of this frame", run=run_snap_all)

