"""Tools for a whole track (docs/BAO_CAO_HE_THONG.md, section 5.2): Snap the sequence, Fix 180° flips, Align
heading to motion (track) and Analyze track.

**Snap the sequence** works in global coordinates (the ego moves, the object may not):

1. Snap + measure every frame (:func:`snap.snap_box`).
2. The seed is the frame seen best (quality).
3. One size for the track: per side, a weighted quantile of the frames that measured it (weights: quality).
   Partial views measure short, so the quantile is a little above the median.
4. Snap every frame again with that size, from the current estimate.
5. Every frame gives one position: the snapped box when its points were found within the single-frame
   move limit of the annotator's box, else the annotator's box itself, with less trust. A standing object
   (moves less than ``static_spread_m`` over the track) gets one position and one heading: weighted
   medians, the heading by axis (mod 180°) with the front most of the boxes have. A moving object goes
   through a constant-velocity Kalman filter and RTS smoother that weighs each frame by its trust
   (``nuscenes_tracker.rts_smooth`` has one noise level for all frames, which cannot tell a snapped frame
   from a frame without points); its heading is a sliding weighted median.
6. Steps 4–5 repeat until no box moves more than ``converged_m``.
7. Fit ground on the track (:func:`ground_tools.fit_ground_track`).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.track_math import axis_yaw, rts_weighted, weighted_quantile
from app.modules.lidar_3d.qc_rules import QCConfig, QCCuboid, check_track_flips, check_track_sizes
from app.modules.lidar_3d.tools.base import (
    Proposal,
    ToolBox,
    ToolContext,
    ToolInput,
    ToolResult,
    ToolSpec,
    by_object,
)
from app.modules.lidar_3d.tools.boxes import box9_to_points, points_in_box
from app.modules.lidar_3d.tools.common import (
    anchors_by_frame,
    boxes_by_frame,
    count_points,
    exclude_for,
    frame_dt,
    frames_text,
    global_xy,
    global_yaw,
    lidar_yaw,
    neighbour_frames,
    option,
    require_boxes,
    wrap,
)
from app.modules.lidar_3d.tools.ground import DatumPlane, GroundConfig, GroundResult, datum_plane_corrections
from app.modules.lidar_3d.tools.ground_tools import fit_ground_track
from app.modules.lidar_3d.tools.heading import MIN_SPEED, run_align_heading, track_motions
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud
from app.modules.lidar_3d.tools import limits
from app.modules.lidar_3d.tools.snap import SnapConfig, SnapResult, _class_ranges, family, snap_box


@dataclass
class SequenceConfig:
    iterations: int = 3
    converged_m: float = 0.05
    size_quantile: float = 0.6       # length and width: partial views measure short
    height_quantile: float = 0.6
    min_size_frames: int = 2         # fewer frames measured a side: the boxes' own median size stays
    static_spread_m: float = 1.0     # moves less than this over the whole track: standing
    # Trust in a frame's position (standard deviation, m): a snapped box from snap_std_best (quality 1) to
    # snap_std_worst (quality 0); the annotator's box where no points were found.
    snap_std_best: float = 0.1
    snap_std_worst: float = 0.5
    box_std: float = 0.6
    accel_std: float = 1.8           # Kalman: m/s^2
    outlier_sigmas: float = 3.0      # a snapped frame this many sigmas off the smoothed path is not used
    # A snapped frame is used only when this share of its cluster lies in the annotator's box (grown by
    # inside_margin_m).
    min_inside_share: float = 0.3
    inside_margin_m: float = 0.3
    yaw_half_window: int = 2         # moving: sliding median of the heading over this many frames each side
    # Paper A (arXiv:2609.34103): optional joint analytical L-BFGS-B pass before fit_ground_track.
    use_joint_lbfgs: bool = False
    lbfgs_optimize_size: bool = False


@dataclass
class SequenceFrame:
    box: ToolBox
    current: np.ndarray                     # box9, LiDAR frame of this frame
    snap: Optional[SnapResult] = None       # last snap of this frame
    how: str = "snapped"                    # snapped / from the track (no usable points)
    seed: bool = False
    ground: Optional[GroundResult] = None
    ground_note: str = ""
    outlier: bool = False                   # snapped, but far off the track: not used


@dataclass
class SequenceResult:
    frames: List[SequenceFrame]
    size: Tuple[float, float, float]
    size_frames: int                        # frames that measured at least one side
    seed: Optional[int]
    iterations: int
    static: bool
    notes: List[str] = field(default_factory=list)


Loader = Callable[[], List[Tuple[FrameCloud, float]]]


def with_size(box9: np.ndarray, size: Sequence[float]) -> np.ndarray:
    """``box9`` resized, keeping its bottom centre where it is."""
    out = np.asarray(box9, dtype=np.float64).copy()
    bottom = out[2] - out[5] / 2.0
    out[3:6] = size
    out[2] = bottom + out[5] / 2.0
    return out


def in_own_box(snap: SnapResult, own: np.ndarray, cfg: SequenceConfig) -> bool:
    """The object's points are at least partly in the annotator's box: a cluster beside it (a wall, a bush
    next to a sparse object) is something else."""
    if snap.cluster is None or not len(snap.cluster.points):
        return False
    return bool(points_in_box(snap.cluster.points, own, cfg.inside_margin_m).mean() >= cfg.min_inside_share)


def lock_size(
    label: str, frames: Sequence[SequenceFrame], cfg: SequenceConfig, snap_cfg: SnapConfig,
) -> Tuple[Tuple[float, float, float], int]:
    """One size for the track from the frames that measured each side (weights: quality); a side no frame
    measured keeps the median of the boxes' own sizes. Clamped to the class."""
    _cls, ranges = _class_ranges(label, frames[0].box.box9, snap_cfg)
    own = np.median(np.array([f.box.box9[3:6] for f in frames]), axis=0)
    size = []
    used = set()
    for d, name in enumerate(("length", "width", "height")):
        vals, ws = [], []
        for f in frames:
            if (f.snap is not None and f.snap.box9 is not None and name in f.snap.measured
                    and in_own_box(f.snap, f.box.box9, cfg)):
                vals.append(float(f.snap.box9[3 + d]))
                ws.append(max(f.snap.quality, 0.05))
                used.add(f.box.frame)
        q = cfg.height_quantile if d == 2 else cfg.size_quantile
        value = weighted_quantile(vals, ws, q) if len(vals) >= cfg.min_size_frames else float(own[d])
        size.append(float(np.clip(value, ranges[d, 0], ranges[d, 1])))
    return (size[0], size[1], size[2]), len(used)


def _weighted_median_xy(xy: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.array([weighted_quantile(xy[:, 0], w, 0.5), weighted_quantile(xy[:, 1], w, 0.5)])


def is_static(times: np.ndarray, xy: np.ndarray, spread_m: float) -> bool:
    """Standing when the straight-line motion fitted to the centres covers less than ``spread_m``."""
    if len(xy) < 2 or float(times[-1] - times[0]) <= 0:
        return True
    A = np.column_stack([times - times[0], np.ones(len(times))])
    sol, *_ = np.linalg.lstsq(A, xy, rcond=None)
    travel = float(np.linalg.norm(sol[0])) * float(times[-1] - times[0])
    return travel < spread_m


def _running_median(values: np.ndarray, weights: np.ndarray, half: int) -> np.ndarray:
    out = values.copy()
    for i in range(len(values)):
        lo, hi = max(0, i - half), min(len(values), i + half + 1)
        out[i] = weighted_quantile(values[lo:hi], weights[lo:hi], 0.5)
    return out


def _pinned_set(req: ToolInput) -> set[int]:
    raw = req.options.get("pinned_frames") or []
    if not isinstance(raw, (list, tuple, set)):
        return set()
    return {int(v) for v in raw if isinstance(v, (int, float)) and not isinstance(v, bool)}


def smooth_track(
    frames: List[SequenceFrame], clouds: Dict[int, FrameCloud], dt: float, cfg: SequenceConfig,
    move_limit: float, pinned: Optional[set[int]] = None,
) -> Tuple[Dict[int, np.ndarray], bool]:
    """New box9 per frame (see the module's step 5). Returns ``(boxes, static)``."""
    pinned_frames = pinned or set()
    times = np.array([f.box.frame * dt for f in frames])
    xy = np.zeros((len(frames), 2))
    yaw = np.zeros(len(frames))
    std = np.zeros(len(frames))
    bases: List[np.ndarray] = []
    for i, f in enumerate(frames):
        f.outlier = False
        cloud = clouds[f.box.frame]
        own_xy = global_xy(cloud, f.box.box9)
        own_yaw = global_yaw(cloud, float(f.box.box9[6]))
        if f.box.frame in pinned_frames:
            xy[i], yaw[i], std[i] = own_xy, own_yaw, 0.02
            f.how = "manual"
            bases.append(f.box.box9.copy())
            continue
        snapped = f.snap is not None and f.snap.box9 is not None
        if snapped:
            s_xy = global_xy(cloud, f.snap.box9)
            snapped = float(np.linalg.norm(s_xy - own_xy)) <= move_limit
        if snapped:
            snapped = in_own_box(f.snap, with_size(f.box.box9, f.current[3:6]), cfg)
        if snapped:
            xy[i] = s_xy
            yaw[i] = own_yaw + wrap(global_yaw(cloud, float(f.snap.box9[6])) - own_yaw)
            q = float(np.clip(f.snap.quality, 0.0, 1.0))
            std[i] = cfg.snap_std_best + (cfg.snap_std_worst - cfg.snap_std_best) * (1.0 - q)
            f.how = "snapped"
            bases.append(f.snap.box9)
        else:
            xy[i], yaw[i], std[i] = own_xy, own_yaw, cfg.box_std
            f.how = "from the track"
            bases.append(f.current)
    w = 1.0 / std ** 2
    seen = np.array([f.how in ("snapped", "manual") for f in frames])
    if seen.sum() >= 2:
        static = is_static(times[seen], xy[seen], cfg.static_spread_m)
    else:
        static = is_static(times, xy, cfg.static_spread_m)

    if static:
        centre = _weighted_median_xy(xy, w)
        xy_s = np.repeat(centre[None, :], len(frames), axis=0)
        axis = axis_yaw(yaw, w)
        # Pinned manual reference frames dominate the front/back heading vote if present.
        votes = sum(
            (100.0 if f.box.frame in pinned_frames else 1.0)
            * math.cos(global_yaw(clouds[f.box.frame], float(f.box.box9[6])) - axis)
            for f in frames
        )
        yaw_s = np.full(len(frames), axis if votes >= 0 else wrap(axis + math.pi))
    else:
        xy_s, _vel = rts_weighted(times, xy, std, cfg.accel_std)
        # A snapped frame far off the smoothed path holds something else: it falls back to the annotator's box.
        off = np.linalg.norm(xy - xy_s, axis=1) > cfg.outlier_sigmas * np.sqrt(std ** 2 + cfg.snap_std_best ** 2)
        off &= np.array([f.how == "snapped" for f in frames])
        if off.any():
            for i in np.nonzero(off)[0]:
                f = frames[i]
                xy[i] = global_xy(clouds[f.box.frame], f.box.box9)
                yaw[i] = global_yaw(clouds[f.box.frame], float(f.box.box9[6]))
                std[i] = cfg.box_std
                f.how = "from the track"
                f.outlier = True
                bases[i] = f.current
            w = 1.0 / std ** 2
            xy_s, _vel = rts_weighted(times, xy, std, cfg.accel_std)
        yaw_s = _running_median(np.unwrap(yaw), w, cfg.yaw_half_window)

    out: Dict[int, np.ndarray] = {}
    for i, f in enumerate(frames):
        if f.box.frame in pinned_frames:
            out[f.box.frame] = f.box.box9.copy()
            continue
        cloud = clouds[f.box.frame]
        base = bases[i]
        z_g = float(cloud.to_global(base[None, :3])[0, 2])
        p_l = cloud.to_lidar(np.array([[xy_s[i, 0], xy_s[i, 1], z_g]]))[0]
        new = np.asarray(base, dtype=np.float64).copy()
        new[0], new[1] = p_l[0], p_l[1]
        new[6] = lidar_yaw(cloud, float(yaw_s[i]))
        out[f.box.frame] = new
    return out, static


def snap_sequence(
    track: Sequence[ToolBox],
    clouds: Dict[int, FrameCloud],
    *,
    others: Dict[int, List[ToolBox]],
    anchors: Dict[int, list],
    neighbours_of: Dict[int, List[int]],
    loaders: Dict[int, Loader],
    dt: float,
    cfg: Optional[SequenceConfig] = None,
    snap_cfg: Optional[SnapConfig] = None,
    gcfg: Optional[GroundConfig] = None,
    lock: bool = True,
    pinned: Optional[set[int]] = None,
) -> SequenceResult:
    cfg = cfg or SequenceConfig()
    # Multi-frame snap_sequence keeps variance yaw (avoids sparse-frame hull jitter during size lock)
    # while benefiting from Paper B2 WYSIWYG 3D free-space ray-casting (+0.5% <0.3m, +0.004 BEV IoU).
    snap_cfg = snap_cfg or SnapConfig(yaw_criterion="variance", free_space_weight=0.35)
    gcfg = gcfg or GroundConfig()
    pinned_frames = pinned or set()
    items = sorted(track, key=lambda b: b.frame)
    label = items[0].label
    frames = [SequenceFrame(box=b, current=b.box9.copy()) for b in items]
    pinned_objs = [f for f in frames if f.box.frame in pinned_frames]

    def snap_all(measure: bool) -> None:
        for f in frames:
            if f.box.frame in pinned_frames:
                continue
            n = f.box.frame
            f.snap = snap_box(
                f.current, label, clouds[n], measure=measure,
                exclude=exclude_for(others, n, f.box.client_id), neighbours=loaders.get(n),
                cfg=snap_cfg, gcfg=gcfg,
            )

    # 1-3. Measure every frame, pick the seed, lock the size (preferring user's manually edited frame(s)).
    snap_all(measure=lock and not pinned_objs)
    seen = [f for f in frames if f.snap is not None and f.snap.box9 is not None]
    seed = pinned_objs[-1] if pinned_objs else (
        max(seen, key=lambda f: (f.snap.quality, len(f.snap.cluster.points))) if seen else None
    )
    if seed is not None:
        seed.seed = True
    if pinned_objs:
        size = tuple(float(v) for v in np.median([f.box.box9[3:6] for f in pinned_objs], axis=0))
        size_frames = len(pinned_objs)
    elif lock:
        size, size_frames = lock_size(label, frames, cfg, snap_cfg)
    else:
        size, size_frames = tuple(float(v) for v in np.median([f.box.box9[3:6] for f in frames], axis=0)), 0
    for f in frames:
        if f.box.frame not in pinned_frames:
            f.current = with_size(f.current, size)

    # 4-6. Snap with the locked size, smooth, repeat. A snapped box further than one Snap may move from the
    # annotator's box is a piece of something else.
    move_limit = snap_cfg.margin_m + snap_cfg.margin_share * max(size[0], size[1])
    static = False
    done = 0
    for done in range(1, cfg.iterations + 1):
        snap_all(measure=False)
        new, static = smooth_track(frames, clouds, dt, cfg, move_limit, pinned=pinned_frames)
        non_pinned = [f for f in frames if f.box.frame not in pinned_frames]
        moved = max(
            (math.hypot(new[f.box.frame][0] - f.current[0], new[f.box.frame][1] - f.current[1]) for f in non_pinned),
            default=0.0,
        )
        for f in frames:
            if f.box.frame in pinned_frames:
                f.current = f.box.box9.copy()
            else:
                f.current = with_size(new[f.box.frame], size)
        if moved < cfg.converged_m:
            break

    # 6b. Optional Paper A joint analytical L-BFGS-B pass across the whole track (keeps pinned frames locked).
    if cfg.use_joint_lbfgs and len(frames) >= 2:
        from app.modules.lidar_3d.joint_track_refiner import JointRefinerConfig, refine_tracks_jointly
        from app.modules.lidar_3d.nuscenes_pipeline import DEFAULT_CLASS_PRIORS
        from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D, box7_to_cvat_cuboid16

        cls_name = limits.class_for_label(label) or label.strip().lower()
        prior_map = dict(DEFAULT_CLASS_PRIORS)
        if cls_name not in prior_map:
            prior_map[cls_name] = [float(size[0]), float(size[1]), float(size[2])]
        _c, rng = _class_ranges(label, frames[0].current, snap_cfg)
        bounds_map = {
            cls_name: (
                float(min(rng[0, 0] / max(prior_map[cls_name][0], 1e-3), rng[1, 0] / max(prior_map[cls_name][1], 1e-3))),
                float(max(rng[0, 1] / max(prior_map[cls_name][0], 1e-3), rng[1, 1] / max(prior_map[cls_name][1], 1e-3))),
            )
        }
        preds_in: Dict[int, List[CuboidPrediction3D]] = {}
        pts_in: Dict[int, np.ndarray] = {}
        poses_in: Dict[int, Optional[np.ndarray]] = {}
        times_in: Dict[int, float] = {}
        for f in frames:
            n = f.box.frame
            b7 = [float(f.current[0]), float(f.current[1]), float(f.current[2]),
                  float(f.current[3]), float(f.current[4]), float(f.current[5]), float(f.current[6])]
            frame_preds = [
                CuboidPrediction3D(
                    cls_type=cls_name,
                    cuboid_points=box7_to_cvat_cuboid16(b7),
                    heading_points=None,
                    confidence=0.85,
                    track_id=1,
                    occluded=(f.how != "snapped" and n not in pinned_frames),
                    attributes={},
                    num_pts=count_points(clouds[n], f.current),
                )
            ]
            # Include neighboring boxes on the frame so without_boxes excludes neighbor points.
            for ob in exclude_for(others, n, f.box.client_id):
                ob7 = [float(ob[0]), float(ob[1]), float(ob[2]),
                       float(ob[3]), float(ob[4]), float(ob[5]), float(ob[6])]
                frame_preds.append(
                    CuboidPrediction3D(
                        cls_type="__other__",
                        cuboid_points=box7_to_cvat_cuboid16(ob7),
                        heading_points=None,
                        confidence=1.0,
                        track_id=None,
                        occluded=False,
                        attributes={},
                        num_pts=0,
                    )
                )
            preds_in[n] = frame_preds
            pts_in[n] = clouds[n].points
            poses_in[n] = clouds[n].pose
            times_in[n] = float(n) * float(dt)
        jr_cfg = JointRefinerConfig(
            enabled_classes=(cls_name,),
            optimize_static=False,
            optimize_moving=True,
            optimize_size=bool(cfg.lbfgs_optimize_size and not pinned_objs),
            crop_margin_xy_m=0.35,
            w_init_pos=0.05,
            w_init_yaw=0.10,
            max_center_shift_m=0.55,
            min_pts_per_obs_frame=6,
            min_total_pts=20,
            use_free_space_verify=True,
        )
        refined_map, _jr_stats = refine_tracks_jointly(
            preds_in,
            pts_in,
            poses_in,
            prior_map,
            bounds_map,
            cfg=jr_cfg,
            pinned_by_track={1: pinned_frames} if pinned_frames else None,
            frame_times_s=times_in,
        )
        for f in frames:
            if f.box.frame in pinned_frames:
                continue
            rp = refined_map[f.box.frame][0].cuboid_points
            f.current = np.array(
                [rp[0], rp[1], rp[2], rp[6], rp[7], rp[8], rp[5], f.current[7], f.current[8]],
                dtype=np.float64,
            )
        if cfg.lbfgs_optimize_size and not pinned_objs:
            size = (float(frames[0].current[3]), float(frames[0].current[4]), float(size[2]))

    # 7. Ground for the whole track (keeping manually pinned frames untouched).
    boxes = [ToolBox(f.box.client_id, label, f.box.frame, box9_to_points(f.current, f.box.points), f.box.server_id)
             for f in frames]
    grounded = fit_ground_track(
        boxes, clouds, others=others, anchors=anchors, neighbours_of=neighbours_of, cfg=gcfg, pinned=pinned_frames,
    )
    for f, (_box, res, note) in zip(frames, grounded):
        if f.box.frame in pinned_frames:
            f.current = f.box.box9.copy()
            f.ground_note = "★ manual reference (kept)"
            continue
        f.ground, f.ground_note = res, note
        if res.box9 is not None:
            f.current = res.box9
    return SequenceResult(frames=frames, size=size, size_frames=size_frames,
                          seed=seed.box.frame if seed else None, iterations=done, static=static)


def _changed(before: np.ndarray, after: np.ndarray) -> bool:
    d = np.abs(np.asarray(before[:6]) - np.asarray(after[:6]))
    turn = max(abs(wrap(float(after[k]) - float(before[k]))) for k in (6, 7, 8))
    return bool(d.max() > 0.005 or turn > math.radians(0.2))


def _sequence_rows(res: SequenceResult, clouds: Dict[int, FrameCloud]) -> List[Dict[str, Any]]:
    rows = []
    for f in res.frames:
        cloud = clouds[f.box.frame]
        row: Dict[str, Any] = {
            "client_id": f.box.client_id,
            "frame": f.box.frame,
            "label": f.box.label,
            "points_before": count_points(cloud, f.box.box9),
            "points_after": count_points(cloud, f.current),
            "quality": f.snap.quality if f.snap is not None and f.snap.box9 is not None else 0.0,
            "size": " × ".join(f"{v:.2f}" for v in f.current[3:6]),
        }
        if f.ground is not None and f.ground.source:
            row["ground"] = f.ground.source
        if abs(float(f.current[7])) > 1e-6 or abs(float(f.current[8])) > 1e-6:
            row["pitch_roll"] = f"{math.degrees(f.current[7]):+.1f}° / {math.degrees(f.current[8]):+.1f}°"
        notes = []
        if f.seed:
            notes.append("seed")
        if f.outlier:
            notes.append("snap off the track: from the track")
        elif f.how not in ("snapped", "manual"):
            notes.append("no points: from the track")
        if f.snap is not None:
            notes += [n for n in f.snap.notes if n != "guessed (no cluster)"]
        if f.ground_note:
            notes.append(f.ground_note)
        if notes:
            row["note"] = ", ".join(notes)
        rows.append(row)
    return rows


def _sequence_summary(res: SequenceResult, rows: List[Dict[str, Any]], proposals: int) -> str:
    f0 = res.frames[0].box
    hows = Counter(f.how for f in res.frames)
    before = sum(r["points_before"] for r in rows)
    after = sum(r["points_after"] for r in rows)
    grounds = Counter(r.get("ground", "none") for r in rows)
    text = (f"Snap the sequence #{f0.client_id} {f0.label}: {len(res.frames)} frame(s)"
            + (f", seed frame {res.seed}" if res.seed is not None else ", no frame with points")
            + (f", {hows['from the track']} without points" if hows["from the track"] else "")
            + f", {res.iterations} iteration(s)"
            + (", standing" if res.static else "")
            + f". Points in box {before} → {after}. Size " + " × ".join(f"{v:.2f}" for v in res.size)
            + (f" (from {res.size_frames} frame(s))" if res.size_frames else " (kept)")
            + ". Ground: " + ", ".join(f"{k} {n}" for k, n in grounds.most_common()) + ".")
    if not proposals:
        text += " Nothing changed."
    return text


def _prefetch(ctx: ToolContext, req: ToolInput, gcfg: GroundConfig) -> Tuple[Dict[int, FrameCloud], Dict[int, List[int]]]:
    neighbours_of: Dict[int, List[int]] = {}
    wanted = set()
    for b in req.boxes:
        near = neighbour_frames(req, b.frame, gcfg.neighbour_frames)
        neighbours_of[b.frame] = near
        wanted.add(b.frame)
        wanted.update(near)
    return ctx.clouds_for(sorted(wanted)), neighbours_of


def _loaders(clouds: Dict[int, FrameCloud], neighbours_of: Dict[int, List[int]], gcfg: GroundConfig) -> Dict[int, Loader]:
    """Neighbouring frames for L2, with height/tilt corrections, computed on first use."""
    cache: Dict[int, Dict[int, DatumPlane]] = {}

    def make(f: int) -> Loader:
        def load() -> List[Tuple[FrameCloud, DatumPlane]]:
            near = [g for g in neighbours_of.get(f, []) if g in clouds]
            if not near:
                return []
            if f not in cache:
                cache[f] = datum_plane_corrections({g: clouds[g] for g in near + [f]}, f, gcfg)
            corr = cache[f]
            return [(clouds[g], corr[g]) for g in near if g in corr]
        return load

    return {f: make(f) for f in neighbours_of}


def run_snap_sequence(ctx: ToolContext, req: ToolInput, cfg: Optional[SequenceConfig] = None) -> ToolResult:
    require_boxes(req, "a track")
    gcfg = GroundConfig()
    cfg = cfg or SequenceConfig()
    cfg.iterations = option(req, "iterations", cfg.iterations, int, 1, 10)
    lock = bool(req.options.get("lock_size", True))
    dt = frame_dt(req)
    clouds, neighbours_of = _prefetch(ctx, req, gcfg)
    loaders = _loaders(clouds, neighbours_of, gcfg)
    others = boxes_by_frame(req)
    anchors = anchors_by_frame(req)
    pinned_frames = _pinned_set(req)
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    summaries: List[str] = []
    for items in by_object(req.boxes).values():
        res = snap_sequence(items, clouds, others=others, anchors=anchors, neighbours_of=neighbours_of,
                            loaders=loaders, dt=dt, cfg=cfg, gcfg=gcfg, lock=lock, pinned=pinned_frames)
        track_rows = _sequence_rows(res, clouds)
        n = 0
        for f in res.frames:
            if f.box.frame in pinned_frames:
                continue
            if _changed(f.box.box9, f.current):
                proposals.append(Proposal(f.box.client_id, f.box.frame, box9_to_points(f.current, f.box.points)))
                n += 1
        rows += track_rows
        summaries.append(_sequence_summary(res, track_rows, n))
    rows.sort(key=lambda r: (r["client_id"], r["frame"]))
    return ToolResult(proposals=proposals, report=rows, summary=" ".join(summaries))


# --- Fix 180° flips -------------------------------------------------------------------------------------

WHOLE_TRACK_BACKWARDS = 0.8  # this share of the moving frames against the motion: reversing, or all wrong


@dataclass
class FlipPlan:
    flips: List[int]                    # frames to turn by 180°
    reason: Dict[int, str]
    note: str = ""                      # why nothing was done, when that is the case


def plan_flips(
    track: Sequence[ToolBox],
    clouds: Dict[int, FrameCloud],
    dt: float,
    min_speed: float = MIN_SPEED,
    pinned: Optional[set[int]] = None,
) -> FlipPlan:
    """Frames whose box faces the wrong way. Moving frames are judged against the motion; standing frames
    against the nearest judged frame (as fixed); an object that never moves, against the front most of its
    boxes have (with manually pinned frames taking precedence)."""
    pinned_frames = pinned or set()
    items = sorted(track, key=lambda b: b.frame)
    yaw_g = {b.frame: global_yaw(clouds[b.frame], float(b.box9[6])) for b in items}
    motions = track_motions(items, clouds, dt)
    moving = [b.frame for b in items if motions.get(b.frame) is not None and motions[b.frame].speed >= min_speed]
    fixed: Dict[int, float] = {b.frame: yaw_g[b.frame] for b in items if b.frame in pinned_frames}
    reason: Dict[int, str] = {}
    flips: List[int] = []
    if moving and not fixed:
        backwards = [f for f in moving if abs(wrap(yaw_g[f] - motions[f].yaw)) > math.pi / 2]
        if len(moving) >= 3 and len(backwards) >= WHOLE_TRACK_BACKWARDS * len(moving):
            return FlipPlan([], {}, "the whole track faces against its motion (reversing?): not changed, "
                                    "use Align heading to motion if it is wrong")
        for f in moving:
            if f in backwards:
                flips.append(f)
                reason[f] = "against the motion"
                fixed[f] = wrap(yaw_g[f] + math.pi)
            else:
                fixed[f] = yaw_g[f]
    elif not fixed:
        axis = axis_yaw(list(yaw_g.values()), [1.0] * len(yaw_g))
        votes = sum(math.cos(y - axis) for y in yaw_g.values())
        ref = axis if votes >= 0 else wrap(axis + math.pi)
        for b in items:
            f = b.frame
            if abs(wrap(yaw_g[f] - ref)) > math.pi / 2:
                flips.append(f)
                reason[f] = "against the rest of the track"
                fixed[f] = wrap(yaw_g[f] + math.pi)
            else:
                fixed[f] = yaw_g[f]
        return FlipPlan(sorted(flips), reason)
    order = [b.frame for b in items]
    for f in order:
        if f in fixed:
            continue
        judged = [g for g in fixed if (g in pinned_frames or g in moving)]
        nearest = min(judged, key=lambda g: (0 if g in pinned_frames else 1, abs(g - f), g))
        if abs(wrap(yaw_g[f] - fixed[nearest])) > math.pi / 2:
            flips.append(f)
            reason[f] = f"against reference frame {nearest}" if nearest in pinned_frames else f"against frame {nearest}"
    return FlipPlan(sorted(flips), reason)


def run_fix_flips(ctx: ToolContext, req: ToolInput) -> ToolResult:
    require_boxes(req, "a track")
    dt = frame_dt(req)
    min_speed = option(req, "min_speed", MIN_SPEED, float, 0.0, 50.0)
    pinned_frames = _pinned_set(req)
    clouds = ctx.clouds_for(sorted({b.frame for b in list(req.boxes) + list(req.context)}))
    proposals: List[Proposal] = []
    rows: List[Dict[str, Any]] = []
    summaries: List[str] = []
    for cid, items in by_object(req.boxes).items():
        plan = plan_flips(items, clouds, dt, min_speed, pinned=pinned_frames)
        for b in items:
            if b.frame in pinned_frames:
                rows.append({
                    "client_id": cid,
                    "frame": b.frame,
                    "label": b.label,
                    "note": "★ manual reference (kept)",
                })
                continue
            row: Dict[str, Any] = {"client_id": cid, "frame": b.frame, "label": b.label}
            if b.frame in plan.flips:
                new = b.box9.copy()
                new[6] = wrap(float(new[6]) + math.pi)
                proposals.append(Proposal(cid, b.frame, box9_to_points(new, b.points)))
                row["note"] = f"turned 180° ({plan.reason[b.frame]})"
                rows.append(row)
        if plan.note:
            summaries.append(f"#{cid}: {plan.note}.")
        elif plan.flips:
            summaries.append(f"#{cid}: turned {len(plan.flips)} frame(s) by 180°: {frames_text(plan.flips)}.")
        else:
            summaries.append(f"#{cid}: no flip found on {len(items)} frame(s).")
    return ToolResult(proposals=proposals, report=rows, summary=" ".join(summaries))


def run_align_heading_track(ctx: ToolContext, req: ToolInput) -> ToolResult:
    """Align heading to motion on every frame of the track (keeping manually pinned frames untouched)."""
    require_boxes(req, "a track")
    pinned_frames = _pinned_set(req)
    res = run_align_heading(ctx, req)
    if not pinned_frames:
        return res
    res.proposals = [p for p in res.proposals if p.frame not in pinned_frames]
    for r in res.report:
        if r.get("frame") in pinned_frames:
            r["note"] = "★ manual reference (kept)"
    return res


# --- Analyze track (read-only) --------------------------------------------------------------------------

MAX_ACCEL = {"vehicle": 6.0, "two_wheeler": 6.0, "pedestrian": 4.0, "other": 4.0}  # m/s^2
MIN_SPEED_JUMP = 3.0  # m/s: smaller changes are annotation noise at 2 Hz


def speed_jumps(track: Sequence[ToolBox], clouds: Dict[int, FrameCloud], dt: float, max_accel: float) -> List[Tuple[int, float, float]]:
    """``(frame, speed before, speed after)`` where the velocity changes faster than ``max_accel``."""
    items = sorted(track, key=lambda b: b.frame)
    pos = [(b.frame, global_xy(clouds[b.frame], b.box9)) for b in items]
    vel = []
    for (f0, p0), (f1, p1) in zip(pos, pos[1:]):
        vel.append((f0, f1, (p1 - p0) / ((f1 - f0) * dt)))
    out = []
    for (a0, a1, va), (b0, b1, vb) in zip(vel, vel[1:]):
        dv = float(np.linalg.norm(vb - va))
        span = 0.5 * ((a1 - a0) + (b1 - b0)) * dt
        if dv >= MIN_SPEED_JUMP and dv / span >= max_accel:
            out.append((a1, float(np.linalg.norm(va)), float(np.linalg.norm(vb))))
    return out


def run_analyze_track(ctx: ToolContext, req: ToolInput) -> ToolResult:
    require_boxes(req, "a track")
    dt = frame_dt(req)
    clouds = ctx.clouds_for(sorted({b.frame for b in req.boxes}))
    qc = QCConfig()
    rows: List[Dict[str, Any]] = []
    summaries: List[str] = []
    for cid, items in by_object(req.boxes).items():
        label = items[0].label
        found: Counter = Counter()

        def add(frame: int, issue: str, note: str) -> None:
            rows.append({"client_id": cid, "frame": frame, "label": label, "issue": issue, "note": note})
            found[issue] += 1

        qboxes = []
        for b in items:
            g = clouds[b.frame].to_global(b.box9[None, :3])[0]
            qboxes.append(QCCuboid(frame=b.frame, label=label, track_id=cid,
                                   box=(g[0], g[1], g[2], *map(float, b.box9[3:6]),
                                        global_yaw(clouds[b.frame], float(b.box9[6])))))
        for issue in check_track_flips(qboxes, qc):
            add(issue.frame, "flip", f"heading turns {issue.value:.0f}° from the frame before")
        by_f = {b.frame: b for b in items}
        for issue in check_track_sizes(qboxes, qc):
            b = by_f[issue.frame]
            add(issue.frame, "size", f"size {' × '.join(f'{v:.2f}' for v in b.box9[3:6])} is "
                                      f"{100 * issue.value:.0f}% off the track's median")
        accel = MAX_ACCEL.get(family(limits.class_for_label(label)), 4.0)
        for frame, before, after in speed_jumps(items, clouds, dt, accel):
            add(frame, "speed", f"speed jumps {before:.1f} → {after:.1f} m/s")
        frames = [b.frame for b in items]
        missing = sorted(set(range(frames[0], frames[-1] + 1)) - set(frames))
        if missing:
            add(missing[0], "missing", f"not on frame(s) {frames_text(missing)}")
            found["missing"] += len(missing) - 1
        for b in items:
            if count_points(clouds[b.frame], b.box9) == 0:
                add(b.frame, "empty", "no LiDAR point in the box")
        head = f"Track #{cid} {label}, {len(items)} frame(s) ({frames_text(frames)})"
        if not found:
            summaries.append(head + ": no problem found.")
            continue
        names = {"flip": "flip(s)", "size": "size outlier(s)", "speed": "speed jump(s)",
                 "missing": "missing frame(s)", "empty": "frame(s) without points"}
        summaries.append(head + ": " + ", ".join(f"{found[k]} {names[k]}" for k in names if found[k]) + ".")
    rows.sort(key=lambda r: (r["client_id"], r["frame"]))
    return ToolResult(proposals=[], report=rows, summary=" ".join(summaries))


SNAP_SEQUENCE = ToolSpec(id="snap-sequence", title="Snap the sequence", run=run_snap_sequence)
FIX_FLIPS = ToolSpec(id="fix-flips", title="Fix 180° flips", run=run_fix_flips)
ALIGN_HEADING_TRACK = ToolSpec(id="align-heading-track", title="Align heading to motion (track)",
                               run=run_align_heading_track)
ANALYZE_TRACK = ToolSpec(id="analyze-track", title="Analyze track", run=run_analyze_track)
