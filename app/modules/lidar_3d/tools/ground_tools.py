"""Fit ground and Fit ground on the track (Auto ▸ menu), on top of :mod:`ground`.

Options: ``tilt`` (default true: pitch / roll follow the road), ``force`` (``"L3"``: anchors only, used by
Follow mode).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.core.exceptions import ConfigurationError
from app.modules.lidar_3d.tools.base import Proposal, ToolBox, ToolContext, ToolInput, ToolResult, ToolSpec, by_object
from app.modules.lidar_3d.tools.boxes import bottom_centre, box9_to_points, box_rotation
from app.modules.lidar_3d.tools.common import (
    anchors_by_frame,
    boxes_by_frame,
    count_points,
    counts_text,
    deg,
    exclude_for,
    neighbour_frames,
    neighbour_loader,
    require_boxes,
)
from app.modules.lidar_3d.tools.ground import (
    SOURCE_TEXT,
    SOURCE_WEIGHT,
    SOURCES,
    AnchorPlane,
    DatumPlane,
    GroundConfig,
    GroundResult,
    datum_corrections,
    datum_plane_corrections,
    fit_ground,
    place_on_plane,
    plane_from_point_normal,
)
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud
from app.modules.lidar_3d.track_math import weighted_median

STATIC_SPREAD_M = 1.0   # a track whose centre stays within this is standing still
SMOOTH_HALF_WINDOW = 2  # frames on each side for the sliding median of a moving track
SMOOTH_NOTE_M = 0.02    # report smoothing that moves the bottom more than this


def _options(req: ToolInput) -> Tuple[bool, Optional[str]]:
    tilt = bool(req.options.get("tilt", True))
    force = req.options.get("force")
    if force is not None and force not in SOURCES:
        raise ConfigurationError(f"Unknown ground source '{force}'; use one of {', '.join(SOURCES)}.")
    if force == "L3" and not req.anchors:
        raise ConfigurationError("No ground anchor: set one with Alt+B on a box that sits on the ground.")
    return tilt, force


def _row(box: ToolBox, cloud: FrameCloud, res: GroundResult, note: str = "") -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "client_id": box.client_id,
        "frame": box.frame,
        "label": box.label,
        "points_before": count_points(cloud, box.box9),
    }
    if res.box9 is None:
        row["note"] = note or ("No ground found. " + res.why_not())
        return row
    row.update({
        "points_after": count_points(cloud, res.box9),
        "ground": res.source,
        "dz": round(res.dz, 3),
        "pitch": deg(res.pitch),
        "roll": deg(res.roll),
    })
    detail = "; ".join(x for x in (res.detail, note) if x)
    if detail:
        row["note"] = detail
    return row


def _summary(rows: List[Dict[str, Any]], proposals: int, unit: str = "frame") -> str:
    label = "box(es)" if unit == "box" else f"{unit}(s)"
    fitted = [r for r in rows if "ground" in r]
    failed = len(rows) - len(fitted)
    if not fitted:
        return f"No ground found on {len(rows)} {label}. " + (rows[0].get("note", "") if rows else "")
    sources = Counter(r["ground"] for r in fitted)
    main = sources.most_common(1)[0][0]
    dzs = [r["dz"] for r in fitted]
    tilt = max(max(abs(r["pitch"]), abs(r["roll"])) for r in fitted)
    names = list(SOURCES) + ["track"]
    text = (
        f"Ground fitted on {len(fitted)} {label}. Mostly {SOURCE_TEXT.get(main, 'the track')} "
        f"({counts_text({s: sources[s] for s in names})}). "
        f"Δz {min(dzs):+.2f} … {max(dzs):+.2f} m, pitch / roll up to {tilt:.1f}°."
    )
    if failed:
        text += f" No ground on {failed} {label}."
    if proposals < len(fitted):
        text += f" {len(fitted) - proposals} box(es) already on the ground."
    return text


def _changed(before: Sequence[float], after: Sequence[float]) -> bool:
    return bool(np.max(np.abs(np.asarray(before[:9]) - np.asarray(after[:9]))) > 1e-4)


# --------------------------------------------------------------------------------------
# Fit ground (one frame)
# --------------------------------------------------------------------------------------


def _run_fit_ground(
    ctx: ToolContext,
    req: ToolInput,
    cfg: Optional[GroundConfig] = None,
    *,
    what: str = "a cuboid",
    unit: str = "frame",
) -> ToolResult:
    require_boxes(req, what)
    cfg = cfg or GroundConfig()
    tilt, force = _options(req)
    clouds = ctx.clouds_for(sorted({b.frame for b in req.boxes}))
    others = boxes_by_frame(req)
    anchors = anchors_by_frame(req)
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    loaders: Dict[int, Any] = {}
    for box in sorted(req.boxes, key=lambda b: (b.frame, b.client_id)):
        cloud = clouds[box.frame]
        if box.frame not in loaders:
            loaders[box.frame] = neighbour_loader(ctx, req, box.frame, cfg)
        res = fit_ground(
            box.box9, cloud,
            neighbours=loaders[box.frame],
            anchors=[a for a in anchors.get(box.frame, []) if a.client_id != box.client_id],
            exclude=exclude_for(others, box.frame, box.client_id),
            cfg=cfg, force=force, tilt=tilt,
        )
        rows.append(_row(box, cloud, res))
        if res.box9 is not None and _changed(box.box9, res.box9):
            proposals.append(Proposal(box.client_id, box.frame, box9_to_points(res.box9, box.points)))
    return ToolResult(proposals=proposals, report=rows, summary=_summary(rows, len(proposals), unit=unit))


def run_fit_ground(ctx: ToolContext, req: ToolInput, cfg: Optional[GroundConfig] = None) -> ToolResult:
    return _run_fit_ground(ctx, req, cfg, what="a cuboid", unit="frame")


def run_fit_ground_all(ctx: ToolContext, req: ToolInput, cfg: Optional[GroundConfig] = None) -> ToolResult:
    return _run_fit_ground(ctx, req, cfg, what="a frame with cuboids", unit="box")


# --------------------------------------------------------------------------------------
# Fit ground on the track
# --------------------------------------------------------------------------------------


@dataclass
class _FrameGround:
    box: ToolBox
    res: GroundResult
    bottom_g: Optional[np.ndarray] = None   # bottom centre, global, heights corrected to the track's datum
    normal_g: Optional[np.ndarray] = None   # up axis, global
    weight: float = 0.0


def fit_ground_track(
    boxes: Sequence[ToolBox],
    clouds: Dict[int, FrameCloud],
    *,
    others: Dict[int, List[ToolBox]],
    anchors: Dict[int, List[AnchorPlane]],
    neighbours_of: Dict[int, List[int]],
    cfg: GroundConfig,
    force: Optional[str] = None,
    tilt: bool = True,
    pinned: Optional[set[int]] = None,
) -> List[Tuple[ToolBox, GroundResult, str]]:
    """Fit every frame of one object, then smooth the ground over time.

    Each frame is fitted on its own (L2 uses the track's neighbouring frames). Heights are then compared in a
    datum shared by all frames (:func:`datum_corrections`): a standing object gets the weighted median of
    every frame, a moving one a sliding weighted median over five frames. Frames where no source passed take
    the ground of their neighbours. Returns ``(box, result, note)`` per frame.
    """
    pinned_frames = pinned or set()
    track = sorted(boxes, key=lambda b: b.frame)
    ref = track[0].frame
    corr = datum_corrections(clouds, ref, cfg)
    plane_corr_cache: Dict[int, Dict[int, DatumPlane]] = {}
    items: List[_FrameGround] = []
    for box in track:
        f = box.frame
        cloud = clouds[f]
        if f in pinned_frames:
            res = GroundResult(box9=box.box9.copy(), source="manual", dz=0.0)
            item = _FrameGround(box, res)
            if f in corr:
                b_l = bottom_centre(box.box9)
                item.bottom_g = cloud.to_global(b_l[None, :])[0] + [0.0, 0.0, corr[f]]
                item.normal_g = cloud.pose[:3, :3] @ (box_rotation(box.box9) @ np.array([0.0, 0.0, 1.0]))
                item.weight = 2.0
            items.append(item)
            continue
        near = [g for g in neighbours_of.get(f, []) if g in clouds and g in corr and f in corr]

        def loader(f: int = f, near: List[int] = near) -> List[Tuple[FrameCloud, DatumPlane]]:
            if not near:
                return []
            if f not in plane_corr_cache:
                plane_corr_cache[f] = datum_plane_corrections({g: clouds[g] for g in near + [f]}, f, cfg)
            pc = plane_corr_cache[f]
            return [(clouds[g], pc[g]) for g in near if g in pc]

        res = fit_ground(
            box.box9, cloud,
            neighbours=loader,
            anchors=[a for a in anchors.get(f, []) if a.client_id != box.client_id],
            exclude=exclude_for(others, f, box.client_id),
            cfg=cfg, force=force, tilt=tilt,
        )
        item = _FrameGround(box, res)
        if res.box9 is not None and f in corr:
            b_l = bottom_centre(res.box9)
            item.bottom_g = cloud.to_global(b_l[None, :])[0] + [0.0, 0.0, corr[f]]
            item.normal_g = cloud.pose[:3, :3] @ (box_rotation(res.box9) @ np.array([0.0, 0.0, 1.0]))
            item.weight = SOURCE_WEIGHT.get(res.source or "", 0.1)
        items.append(item)

    known = [it for it in items if it.bottom_g is not None]
    if not known:
        return [(it.box, it.res, "") for it in items]

    centres = np.array([clouds[it.box.frame].to_global(it.box.box9[None, :3])[0, :2] for it in items])
    static = float(np.max(np.linalg.norm(centres - centres.mean(axis=0), axis=1))) <= STATIC_SPREAD_M

    out: List[Tuple[ToolBox, GroundResult, str]] = []
    for i, it in enumerate(items):
        f = it.box.frame
        if f in pinned_frames:
            out.append((it.box, it.res, "★ manual reference (kept)"))
            continue
        if f not in corr:
            out.append((it.box, it.res, "heights of this frame could not be matched to the track"))
            continue
        if static:
            window = known
        else:
            window = [o for o in known if abs(items.index(o) - i) <= SMOOTH_HALF_WINDOW]
        if not window:
            out.append((it.box, it.res, ""))
            continue
        z = weighted_median([o.bottom_g[2] for o in window], [o.weight for o in window])
        n = np.sum([o.weight * o.normal_g for o in window], axis=0)
        n /= np.linalg.norm(n)
        cloud = clouds[f]
        start = it.res.box9 if it.res.box9 is not None else it.box.box9
        foot_l = bottom_centre(start)
        foot_g = cloud.to_global(foot_l[None, :])[0]
        point_l = cloud.to_lidar(np.array([[foot_g[0], foot_g[1], z - corr[f]]]))[0]
        normal_l = cloud.pose[:3, :3].T @ n
        plane = plane_from_point_normal(point_l, normal_l)
        new = place_on_plane(start, plane, tilt=tilt, min_tilt_deg=cfg.min_tilt_deg)
        old_bottom = float(bottom_centre(it.box.box9)[2])
        if it.res.box9 is None:
            res = GroundResult(
                box9=new, source="track", plane=plane, detail="from the neighbouring frames",
                dz=float(bottom_centre(new)[2]) - old_bottom, tried=it.res.tried,
            )
            out.append((it.box, res, ""))
            continue
        moved = float(bottom_centre(new)[2] - bottom_centre(it.res.box9)[2])
        res = GroundResult(
            box9=new, source=it.res.source, plane=plane, detail=it.res.detail,
            dz=float(bottom_centre(new)[2]) - old_bottom, n_points=it.res.n_points, rms=it.res.rms,
            sunk_share=it.res.sunk_share, tried=it.res.tried,
        )
        note = f"smoothed {moved * 100:+.0f} cm" if abs(moved) > SMOOTH_NOTE_M else ""
        out.append((it.box, res, note))
    return out


def run_fit_ground_track(ctx: ToolContext, req: ToolInput, cfg: Optional[GroundConfig] = None) -> ToolResult:
    require_boxes(req, "a track")
    cfg = cfg or GroundConfig()
    tilt, force = _options(req)
    objects = by_object(req.boxes)
    neighbours_of: Dict[int, List[int]] = {}
    wanted = set()
    for items in objects.values():
        for b in items:
            near = neighbour_frames(req, b.frame, cfg.neighbour_frames)
            neighbours_of[b.frame] = near
            wanted.add(b.frame)
            wanted.update(near)
    clouds = ctx.clouds_for(sorted(wanted))
    others = boxes_by_frame(req)
    anchors = anchors_by_frame(req)
    raw_pinned = req.options.get("pinned_frames") or []
    pinned_frames = {
        int(v) for v in raw_pinned if isinstance(v, (int, float)) and not isinstance(v, bool)
    } if isinstance(raw_pinned, (list, tuple, set)) else set()
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    for items in objects.values():
        results = fit_ground_track(
            items, clouds, others=others, anchors=anchors, neighbours_of=neighbours_of,
            cfg=cfg, force=force, tilt=tilt, pinned=pinned_frames,
        )
        for box, res, note in results:
            row = _row(box, clouds[box.frame], res, note)
            rows.append(row)
            if box.frame in pinned_frames:
                continue
            if res.box9 is not None and _changed(box.box9, res.box9):
                proposals.append(Proposal(box.client_id, box.frame, box9_to_points(res.box9, box.points)))
    rows.sort(key=lambda r: (r["frame"], r["client_id"]))
    return ToolResult(proposals=proposals, report=rows, summary=_summary(rows, len(proposals)))


FIT_GROUND = ToolSpec(id="fit-ground", title="Fit ground", run=run_fit_ground)
FIT_GROUND_ALL = ToolSpec(id="fit-ground-all", title="Fit ground every box of this frame", run=run_fit_ground_all)
FIT_GROUND_TRACK = ToolSpec(id="fit-ground-track", title="Fit ground on the track", run=run_fit_ground_track)
