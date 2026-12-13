"""Occlusion and track IDs the way the annotation guideline asks (section 4.2).

The guideline:

* an object hidden for a while that comes back on its path keeps its ``track_id``; the hidden keyframes get a box
  interpolated from the keyframes around them, with the same size, and ``occluded`` on, for at most 6 keyframes;
* hidden longer, or not sure it is the same object: the old track ends and a new track (a new id) starts;
* a ``track_id`` is never used again, and ``occluded`` and ``outside`` are never both on.

Two steps do this on the auto-label output:

:func:`stitch_track_pieces` joins pieces of one object the tracker cut in two (it lost the object for a few frames,
or gave a few of its frames another id): same class, the later piece starts within ``stitch_max_gap_frames`` of
where the earlier one was heading, with the same size and axis, and no other piece fits nearly as well (in a group
of pedestrians a wrong join is worse than a cut track). The joined track takes the size of its better-seen piece,
and a vehicle's lighter piece is turned round when the two pieces point opposite ways.

:func:`apply_occlusion_rule` then closes every gap left inside a track. A gap of at most ``max_occluded_frames``
frames is filled with boxes interpolated in the world frame (so the ego's motion does not bend the path), ``occluded``
and with ``lqs_flag`` REVIEW. A longer gap, or one whose path leaves the class's range, runs into another box or
joins two ends pointing opposite ways, ends the track: the boxes after it get a new id. Given the LiDAR points, every
occluded box (these and the tracker's own short gap fills) the LiDAR still sees is turned back to not occluded: the
object was there, the detector missed it.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.nuscenes_tracker import (
    CLASS_RANGE_LIMIT_M,
    RIGID_VEHICLE_CLASSES,
    TWO_WHEELER_CLASSES,
    bev_oriented_overlap,
    hitched_pair,
)
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
from app.modules.lidar_3d.sequence_postprocess import _group, cuboid_to_box7
from app.modules.lidar_3d.static_fill import box_from_world, box_to_world, count_support
from app.modules.lidar_3d.track_math import cubic_hermite_xy_yaw, interp_angle

PredsByFrame = Dict[int, List[CuboidPrediction3D]]

# Marks left in a prediction's attributes for the Auto QC hints (prelabel_hints.py); they are not uploaded.
MARK_INTERP = "interp"                # interpolated across a gap (here or by the tracker)
MARK_JOINED = "joined"                # first box of a piece joined onto the track before it
MARK_UNSURE_SPLIT = "unsure_split"    # first box of a track started because the gap before was doubtful
HEADED_CLASSES = RIGID_VEHICLE_CLASSES + TWO_WHEELER_CLASSES


@dataclass
class OcclusionConfig:
    # Guideline 4.2: hidden for at most this many keyframes -> same id, interpolated, occluded.
    max_occluded_frames: int = 6
    # Two pieces of one object are joined across at most this many missing frames.
    stitch_max_gap_frames: int = 6
    # Where the second piece may start, around where the first was heading (m): base, plus per missing frame a
    # fixed part and a share of the speed (m per frame). A parked car gets a tight window, a fast one a wide one.
    stitch_gate_m: Dict[str, float] = field(
        default_factory=lambda: {
            "vehicle": 1.2, "two_wheeler": 0.8, "pedestrian": 0.4, "barrier": 0.4, "traffic_cone": 0.3,
        }
    )
    stitch_gate_per_frame_m: Dict[str, float] = field(
        default_factory=lambda: {
            "vehicle": 0.1, "two_wheeler": 0.1, "pedestrian": 0.1, "barrier": 0.05, "traffic_cone": 0.05,
        }
    )
    stitch_gate_speed_share: float = 0.3
    # A link is taken only when it costs at most this share of the next best link of either of its ends: in a
    # group of pedestrians two people can both fit, and a wrong join is worse than a cut track.
    stitch_ambiguity_ratio: float = 0.6
    # The pieces' velocities may differ by this share of the faster one, plus this many m per frame.
    stitch_speed_share: float = 0.5
    stitch_speed_slack_mpf: float = 0.5
    stitch_max_size_ratio: float = 1.3     # per dimension
    stitch_max_axis_deg: float = 35.0      # box axis, mod 180 degrees (not checked for pedestrians)
    stitch_gap_penalty_m: float = 0.3      # added to a link's cost per missing frame: real boxes beat a gap
    # An interpolated box is visible (not occluded) when the LiDAR has at least this share of the points the
    # track's own boxes on either side have, and at least `visible_min_pts`.
    visible_share: float = 0.2
    visible_min_pts: int = 3
    interp_conf_factor: float = 0.85
    # An interpolated box overlapping another box this much (BEV IoU or share of the smaller one) is in that
    # object's place. Looser than the duplicate clean-up: cars parked in a row nearly touch.
    clash_iou: float = 0.2
    clash_ios: float = 0.4
    # Use C1 cubic Hermite spline (from endpoint world velocities) for moving tracks instead of straight lines.
    use_hermite: bool = False
    # Rescue links for these classes (docs/EXPERIMENT_LOG.md K.20): a piece that starts at most
    # `rescue_max_gap_frames` after another ends, within `rescue_gate_m` of where it was heading and of nearly the
    # same size, is the same object even when the axis or the speed gate above refuses it (one of the pieces had the
    # wrong axis, often a far car seen end-on). Taken after the normal links, only with no rival nearly as close.
    rescue_classes: Tuple[str, ...] = ()
    rescue_max_gap_frames: int = 1
    rescue_gate_m: float = 2.5
    rescue_max_size_ratio: float = 1.15

    def speed_slack(self, fast_mpf: float) -> float:
        """How much two pieces' velocities (m per frame) may differ, the faster one going ``fast_mpf``."""
        return self.stitch_speed_share * fast_mpf + self.stitch_speed_slack_mpf


@dataclass
class _Piece:
    tid: int
    cls: str
    rows: List[Tuple[int, int, int]]          # (position in the sequence, frame, index in that frame's list)
    world: List[np.ndarray]                   # world box7 of each row

    @property
    def first(self) -> int:
        return self.rows[0][0]

    @property
    def last(self) -> int:
        return self.rows[-1][0]


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _box7(pts: Sequence[float]) -> np.ndarray:
    return np.array([pts[0], pts[1], pts[2], pts[6], pts[7], pts[8], pts[5]], dtype=np.float64)


def _pose(poses: Mapping[int, Optional[np.ndarray]], f: int) -> np.ndarray:
    p = poses.get(f)
    return np.eye(4, dtype=np.float64) if p is None else np.asarray(p, dtype=np.float64)


def _pieces(preds: PredsByFrame, order: List[int], poses: Mapping[int, Optional[np.ndarray]]) -> Dict[int, _Piece]:
    out: Dict[int, _Piece] = {}
    for pos, f in enumerate(order):
        T = _pose(poses, f)
        for i, p in enumerate(preds.get(f, [])):
            if p.track_id <= 0:
                continue
            pc = out.setdefault(int(p.track_id), _Piece(int(p.track_id), p.cls_type, [], []))
            pc.rows.append((pos, f, i))
            pc.world.append(box_to_world(cuboid_to_box7(p), T))
    return out


def _velocity(world: List[np.ndarray], positions: List[int], at_end: bool) -> Optional[np.ndarray]:
    """World xy velocity (m per frame) over the last (or first) few boxes; None for a one-box piece."""
    if len(world) < 2:
        return None
    k = min(4, len(world))
    idx = list(range(len(world) - k, len(world))) if at_end else list(range(k))
    a, b = idx[0], idx[-1]
    span = positions[b] - positions[a]
    if span <= 0:
        return None
    return (world[b][:2] - world[a][:2]) / float(span)


def _axis_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % math.pi)
    return math.degrees(min(d, math.pi - d))


def _join_cost(a: _Piece, b: _Piece, cfg: OcclusionConfig) -> Optional[float]:
    """How far b's start is from where a was heading (m), or None when they cannot be one object."""
    gap = b.first - a.last - 1
    if gap < 0 or gap > cfg.stitch_max_gap_frames or a.cls != b.cls:
        return None
    grp = _group(a.cls)
    size_a = np.median(np.asarray([w[3:6] for w in a.world]), axis=0)
    size_b = np.median(np.asarray([w[3:6] for w in b.world]), axis=0)
    ratio = np.maximum(size_a, size_b) / np.maximum(np.minimum(size_a, size_b), 1e-3)
    if float(np.max(ratio)) > cfg.stitch_max_size_ratio:
        return None
    end_a, start_b = a.world[-1], b.world[0]
    if grp != "pedestrian" and _axis_diff_deg(float(end_a[6]), float(start_b[6])) > cfg.stitch_max_axis_deg:
        return None
    va = _velocity(a.world, [r[0] for r in a.rows], at_end=True)
    vb = _velocity(b.world, [r[0] for r in b.rows], at_end=False)
    speeds = [float(np.linalg.norm(v)) for v in (va, vb) if v is not None]
    fast = max(speeds) if speeds else 0.0
    if va is not None and vb is not None and float(np.linalg.norm(va - vb)) > cfg.speed_slack(fast):
        return None
    steps = gap + 1
    errs = []
    if va is not None:
        errs.append(float(np.linalg.norm(end_a[:2] + va * steps - start_b[:2])))
    if vb is not None:
        errs.append(float(np.linalg.norm(start_b[:2] - vb * steps - end_a[:2])))
    if not errs:
        errs.append(float(np.linalg.norm(end_a[:2] - start_b[:2])))
    err = min(errs)
    gate = (
        cfg.stitch_gate_m.get(grp, 0.4)
        + (cfg.stitch_gate_per_frame_m.get(grp, 0.1) + cfg.stitch_gate_speed_share * fast) * steps
    )
    return err if err <= gate else None


def _weight(preds: PredsByFrame, piece: _Piece) -> float:
    return float(sum(max(1, preds[f][i].num_pts) for _pos, f, i in piece.rows))


def _runs(pieces: Mapping[int, _Piece]) -> List[_Piece]:
    """Each track cut at its gaps into runs of consecutive frames, in order of their first frame."""
    runs: List[_Piece] = []
    for pc in pieces.values():
        cur = _Piece(pc.tid, pc.cls, [], [])
        for row, w in zip(pc.rows, pc.world):
            if cur.rows and row[0] != cur.last + 1:
                runs.append(cur)
                cur = _Piece(pc.tid, pc.cls, [], [])
            cur.rows.append(row)
            cur.world.append(w)
        runs.append(cur)
    runs.sort(key=lambda r: (r.first, r.tid))
    return runs


RESCUE_COST = 5e5   # after every normal link, before the tracker's own links (1e6)


def _rescue_links(runs: List[_Piece], links: List[Tuple[float, int, int]], cfg: OcclusionConfig) -> List[Tuple[float, int, int]]:
    """Links the normal gates refused between pieces of a rescue class (see ``OcclusionConfig.rescue_classes``)."""
    if not cfg.rescue_classes:
        return []
    normal = {(ia, ib) for cost, ia, ib in links if cost < 1e6}
    cands = []
    for ia, a in enumerate(runs):
        if a.cls not in cfg.rescue_classes:
            continue
        va = _velocity(a.world, [r[0] for r in a.rows], at_end=True)
        size_a = np.median(np.asarray([w[3:6] for w in a.world]), axis=0)
        for ib, b in enumerate(runs):
            gap = b.first - a.last - 1
            if b.cls != a.cls or gap < 0 or gap > cfg.rescue_max_gap_frames or (ia, ib) in normal or a.tid == b.tid:
                continue
            size_b = np.median(np.asarray([w[3:6] for w in b.world]), axis=0)
            if float(np.max(np.maximum(size_a, size_b) / np.maximum(np.minimum(size_a, size_b), 1e-3))) > cfg.rescue_max_size_ratio:
                continue
            heading = a.world[-1][:2] + (va * (gap + 1) if va is not None else 0.0)
            dist = float(np.linalg.norm(heading - b.world[0][:2]))
            if dist <= cfg.rescue_gate_m:
                cands.append((dist, ia, ib))
    out = []
    for dist, ia, ib in cands:
        rivals = [d for d, xa, xb in cands if (xa == ia or xb == ib) and (xa, xb) != (ia, ib)]
        if all(d >= 1.5 * dist + 0.3 for d in rivals):
            out.append((RESCUE_COST + dist, ia, ib))
    return out


def stitch_track_pieces(
    preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
    poses: Mapping[int, Optional[np.ndarray]],
    *,
    cfg: Optional[OcclusionConfig] = None,
) -> Tuple[PredsByFrame, int]:
    """Join tracks that are one object cut in two; return the predictions and how many joins were made.

    Every track is cut at its gaps into runs, and the runs are linked again, cheapest link first: a link costs how
    far the later run starts from where the earlier one was heading, plus ``stitch_gap_penalty_m`` per missing
    frame, so a short piece the tracker gave its own id in the middle of another track's gap goes back into that
    track. The tracker's own links across gaps stay when nothing better claims either end; whether such a gap is
    filled or ends the track is :func:`apply_occlusion_rule`'s call.
    """
    cfg = cfg or OcclusionConfig()
    out: PredsByFrame = {f: list(ps) for f, ps in preds_by_frame.items()}
    order = sorted(out)
    runs = _runs(_pieces(out, order, poses))
    links = []
    for ia, a in enumerate(runs):
        for ib, b in enumerate(runs):
            if b.first <= a.last:
                continue
            gap = b.first - a.last - 1
            cost = _join_cost(a, b, cfg)
            own = a.tid == b.tid and not any(r.tid == a.tid and a.last < r.first < b.first for r in runs)
            if cost is not None:
                links.append((cost + cfg.stitch_gap_penalty_m * gap, ia, ib))
            if own:
                links.append((1e6 + gap, ia, ib))  # the tracker's link: kept when nothing better claims its ends
    links += _rescue_links(runs, links, cfg)
    # Ambiguous links (another candidate nearly as good at either end) are dropped before choosing.
    best_out: Dict[int, List[float]] = {}
    best_in: Dict[int, List[float]] = {}
    for cost, ia, ib in links:
        if cost < RESCUE_COST:
            best_out.setdefault(ia, []).append(cost)
            best_in.setdefault(ib, []).append(cost)

    def clear(cost: float, ia: int, ib: int) -> bool:
        for costs in (best_out.get(ia, []), best_in.get(ib, [])):
            rivals = sorted(costs)
            rivals.remove(cost)
            if rivals and cost > cfg.stitch_ambiguity_ratio * rivals[0]:
                return False
        return True

    nxt: Dict[int, int] = {}
    prev: Dict[int, int] = {}
    for cost, ia, ib in sorted(links):
        if ia in nxt or ib in prev or (cost < RESCUE_COST and not clear(cost, ia, ib)):
            continue
        nxt[ia], prev[ib] = ib, ia

    taken = set()
    next_id = max([0] + [r.tid for r in runs]) + 1
    joins = 0
    for head in [i for i in range(len(runs)) if i not in prev]:
        chain = [head]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        members = [runs[i] for i in chain]
        tid = members[0].tid
        if tid in taken:
            tid, next_id = next_id, next_id + 1
        taken.add(tid)
        mixed = len({m.tid for m in members}) > 1
        joins += sum(1 for x, y in zip(members, members[1:]) if x.tid != y.tid)
        best = max(members, key=lambda pc: (_weight(out, pc), len(pc.rows)))
        size = np.median(np.asarray([w[3:6] for w in best.world]), axis=0)
        ref_yaw = float(best.world[len(best.world) // 2][6])
        joined_at = {members[k].rows[0] for k in range(1, len(members)) if members[k].tid != members[k - 1].tid}
        for pc in members:
            flip = resize = False
            if mixed and pc.tid != best.tid:
                if pc.cls in HEADED_CLASSES:
                    flip = math.cos(float(pc.world[len(pc.world) // 2][6]) - ref_yaw) < 0.0
                sizes = np.asarray([w[3:6] for w in pc.world])
                resize = bool(np.any(np.abs(sizes / size - 1.0) > 0.05))
            for _pos, f, i in pc.rows:
                p = out[f][i]
                pts = list(p.cuboid_points)
                if resize:
                    pts[6:9] = [round(float(v), 4) for v in size]
                if flip:
                    pts[5] = round(_wrap(float(pts[5]) + math.pi), 4)
                heading = p.heading_points
                if heading is not None and (resize or flip):
                    heading = box7_to_heading_cuboid16(_box7(pts))
                attrs = p.attributes
                if (_pos, f, i) in joined_at:
                    attrs = {**(p.attributes or {}), MARK_JOINED: "1"}
                out[f][i] = dataclasses.replace(
                    p, track_id=tid, cuboid_points=pts, heading_points=heading, attributes=attrs
                )
    return out, joins


def _clash(cls: str, box: Sequence[float], other_cls: str, other: Sequence[float], cfg: OcclusionConfig) -> bool:
    if hitched_pair(cls, box, other_cls, other):
        return False
    iou, ios = bev_oriented_overlap(box, other)
    return iou >= cfg.clash_iou or ios >= cfg.clash_ios


def apply_occlusion_rule(
    preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
    poses: Mapping[int, Optional[np.ndarray]],
    points_by_frame: Optional[Mapping[int, np.ndarray]] = None,
    *,
    cfg: Optional[OcclusionConfig] = None,
) -> Tuple[PredsByFrame, int, int]:
    """Fill short gaps inside tracks with occluded boxes and split tracks at long ones.

    Returns the predictions, how many boxes were added and how many tracks were split. ``points_by_frame`` (LiDAR
    points in each frame's box frame, thinned is fine) lets an added box the LiDAR still sees stay not occluded;
    without it every added box is occluded.
    """
    cfg = cfg or OcclusionConfig()
    out: PredsByFrame = {f: list(ps) for f, ps in preds_by_frame.items()}
    order = sorted(out)
    pieces = _pieces(out, order, poses)
    next_id = max([0] + list(pieces)) + 1
    added: Dict[int, List[CuboidPrediction3D]] = {}
    renames: Dict[Tuple[int, int], int] = {}      # (frame, index) -> new id
    unsure: set = set()                           # first boxes of tracks started because of a doubtful gap
    n_added = n_split = 0

    for pc in pieces.values():
        tid = pc.tid
        for k in range(len(pc.rows) - 1):
            (pos0, f0, i0), (pos1, f1, i1) = pc.rows[k], pc.rows[k + 1]
            gap = pos1 - pos0 - 1
            if gap > 0:
                fill, why = None, "long"
                if gap <= cfg.max_occluded_frames:
                    fill, why = _interpolate(out, pc, k, order, poses, added, cfg)
                if fill is None:
                    tid, next_id, n_split = next_id, next_id + 1, n_split + 1
                    if why == "unsure":
                        unsure.add((f1, i1))
                else:
                    for f, p in fill:
                        added.setdefault(f, []).append(dataclasses.replace(p, track_id=tid))
                    n_added += len(fill)
            if tid != pc.tid:
                renames[(f1, i1)] = tid

    for (f, i), tid in renames.items():
        attrs = dict(out[f][i].attributes or {})
        if (f, i) in unsure:
            attrs[MARK_UNSURE_SPLIT] = "1"
        out[f][i] = dataclasses.replace(out[f][i], track_id=tid, attributes=attrs)
    for f, ps in added.items():
        out[f].extend(ps)
    if points_by_frame:
        _mark_visible(out, order, points_by_frame, cfg)
    return out, n_added, n_split


def _mark_visible(
    out: PredsByFrame, order: List[int], points_by_frame: Mapping[int, np.ndarray], cfg: OcclusionConfig
) -> None:
    """An interpolated (occluded) box the LiDAR still sees is the detector's miss, not an occlusion: turn
    ``occluded`` off there. Seen means at least ``visible_share`` of the points inside the track's nearest seen
    boxes before and after, and at least ``visible_min_pts``."""
    support: Dict[Tuple[int, int], Optional[int]] = {}

    def seen(f: int, i: int) -> Optional[int]:
        if (f, i) not in support:
            pts = points_by_frame.get(f)
            support[(f, i)] = None if pts is None else count_support(pts, cuboid_to_box7(out[f][i]), 0.1, 0.3)
        return support[(f, i)]

    rows_of: Dict[int, List[Tuple[int, int]]] = {}
    for f in order:
        for i, p in enumerate(out[f]):
            if p.track_id > 0:
                rows_of.setdefault(int(p.track_id), []).append((f, i))
    for rows in rows_of.values():
        for k, (f, i) in enumerate(rows):
            if not out[f][i].occluded:
                continue
            n = seen(f, i)
            if n is None:
                continue
            refs = []
            for step in (-1, 1):
                j = k + step
                while 0 <= j < len(rows) and out[rows[j][0]][rows[j][1]].occluded:
                    j += step
                if 0 <= j < len(rows):
                    r = seen(*rows[j])
                    if r is not None:
                        refs.append(r)
            if not refs:
                continue
            visible = n >= max(cfg.visible_min_pts, cfg.visible_share * float(np.mean(refs)))
            out[f][i] = dataclasses.replace(out[f][i], occluded=not visible, num_pts=int(n))


def _interpolate(
    out: PredsByFrame,
    pc: _Piece,
    k: int,
    order: List[int],
    poses: Mapping[int, Optional[np.ndarray]],
    added: Mapping[int, List[CuboidPrediction3D]],
    cfg: OcclusionConfig,
) -> Tuple[Optional[List[Tuple[int, CuboidPrediction3D]]], str]:
    """Boxes for the frames between row k and row k+1 of a piece, and "", or None and why the gap must end the
    track ("range": the path leaves the class's range; "unsure": maybe not the same object)."""
    (pos0, f0, i0), (pos1, f1, i1) = pc.rows[k], pc.rows[k + 1]
    p0, p1 = out[f0][i0], out[f1][i1]
    w0, w1 = pc.world[k], pc.world[k + 1]
    yaw1 = float(w1[6])
    if pc.cls in HEADED_CLASSES and math.cos(yaw1 - float(w0[6])) < 0.0:
        return None, "unsure"  # the two sides point opposite ways: not sure it is the same object
    max_r = CLASS_RANGE_LIMIT_M.get(pc.cls, 50.0)
    conf = round(cfg.interp_conf_factor * min(p0.confidence, p1.confidence), 4)
    fill: List[Tuple[int, CuboidPrediction3D]] = []
    gap_positions = list(range(pos0 + 1, pos1))
    alphas = [(pos - pos0) / float(pos1 - pos0) for pos in gap_positions]
    if cfg.use_hermite and len(gap_positions) > 0:
        # Estimate endpoint world velocities (m per frame; 2 Hz -> *2.0 for m/s, using dt_gap = steps * 0.5)
        v0_pf = _velocity(pc.world[: k + 1], [r[0] for r in pc.rows[: k + 1]], at_end=True)
        v1_pf = _velocity(pc.world[k + 1 :], [r[0] for r in pc.rows[k + 1 :]], at_end=False)
        v0_mps = (v0_pf * 2.0) if v0_pf is not None else None
        v1_mps = (v1_pf * 2.0) if v1_pf is not None else None
        dt_gap = 0.5 * float(pos1 - pos0)
        h_xy, h_yaw = cubic_hermite_xy_yaw(
            w0[:2], v0_mps, float(w0[6]), w1[:2], v1_mps, yaw1, dt_gap, alphas
        )
    else:
        h_xy, h_yaw = None, None
    for idx_g, (pos, a) in enumerate(zip(gap_positions, alphas)):
        f = order[pos]
        wb = (1.0 - a) * w0 + a * w1
        if h_xy is not None and h_yaw is not None:
            wb[0] = float(h_xy[idx_g, 0])
            wb[1] = float(h_xy[idx_g, 1])
            wb[6] = float(h_yaw[idx_g])
        else:
            wb[6] = interp_angle(float(w0[6]), yaw1, a)
        box = box_from_world(wb, _pose(poses, f))
        if math.hypot(float(box[0]), float(box[1])) > max_r:
            return None, "range"  # out of range on the way: the object left, so the track ends (outside)
        others = list(out.get(f, [])) + list(added.get(f, []))
        if any(_clash(pc.cls, box, o.cls_type, cuboid_to_box7(o), cfg) for o in others):
            return None, "unsure"  # its path runs into another box: not sure it is the same object
        pts = box7_to_cvat_cuboid16(box)
        pts[3] = round((1.0 - a) * float(p0.cuboid_points[3]) + a * float(p1.cuboid_points[3]), 4)
        pts[4] = round((1.0 - a) * float(p0.cuboid_points[4]) + a * float(p1.cuboid_points[4]), 4)
        attrs = dict(p0.attributes or {})
        attrs["lqs_flag"] = "REVIEW"
        attrs["lqs_score"] = f"{conf:.2f}"
        attrs[MARK_INTERP] = "1"
        fill.append((f, CuboidPrediction3D(
            cls_type=p0.cls_type,
            cuboid_points=pts,
            heading_points=box7_to_heading_cuboid16(box) if p0.heading_points is not None else None,
            confidence=conf,
            track_id=pc.tid,
            occluded=True,
            attributes=attrs,
            num_pts=0,
            fit_quality=0.0,
        )))
    return fill, ""
