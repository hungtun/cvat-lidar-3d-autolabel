"""Track anchor-frame cuboid refinement.

For each object track across a sequence, selects the best-observed ("anchor")
frame based on point density, geometric completeness, detection confidence,
sensor range, and size consistency, then propagates the anchor's dimensions
(l, w, h), consensus class, and discrete heading to all other frames in the
track while re-anchoring centers on the sensor-facing face and preserving ground
bottom z.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from app.modules.lidar_3d.nuscenes_profile import wrap_angle
from app.modules.lidar_3d.track_math import weighted_median as _weighted_median
from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)

logger = logging.getLogger(__name__)

RIGID_CLASSES = frozenset({"car", "van", "truck", "bus", "trailer", "construction_vehicle"})
HEAVY_CLASSES = frozenset({"truck", "bus", "trailer", "construction_vehicle"})
TWO_WHEEL_CLASSES = frozenset({"bicycle", "motorcycle", "cyclist"})
PED_CLASSES = frozenset({"pedestrian", "person"})
CONE_CLASSES = frozenset({"traffic_cone"})
BARRIER_CLASSES = frozenset({"barrier"})


@dataclass
class TrackAnchorConfig:
    """Configuration for track anchor-frame cuboid refinement."""

    max_track_age: int = 2
    gate_vehicle_m: float = 3.0
    gate_two_wheeler_m: float = 2.0
    gate_pedestrian_m: float = 1.5
    gate_other_m: float = 1.2
    min_track_len: int = 2
    reanchor_center: bool = True
    snap_yaw: bool = True
    unify_class: bool = True


def _assoc_group(cls_type: str) -> str:
    low = cls_type.strip().lower()
    if low in RIGID_CLASSES:
        return "vehicle"
    if low in TWO_WHEEL_CLASSES:
        return "two_wheeler"
    if low in PED_CLASSES:
        return "pedestrian"
    return low


def _base_gate(group: str, cfg: TrackAnchorConfig) -> float:
    if group == "vehicle":
        return float(cfg.gate_vehicle_m)
    if group == "two_wheeler":
        return float(cfg.gate_two_wheeler_m)
    if group == "pedestrian":
        return float(cfg.gate_pedestrian_m)
    return float(cfg.gate_other_m)


def _decode_box7(pred: CuboidPrediction3D) -> Optional[np.ndarray]:
    p = pred.cuboid_points
    if len(p) < 9:
        return None
    return np.array(
        [
            float(p[0]),
            float(p[1]),
            float(p[2]),
            float(p[6]),
            float(p[7]),
            float(p[8]),
            float(p[5]),
        ],
        dtype=np.float64,
    )


def _allowed_yaw_offsets(cls_low: str) -> Tuple[float, ...]:
    if cls_low in RIGID_CLASSES:
        return (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi)
    if cls_low in TWO_WHEEL_CLASSES or cls_low in BARRIER_CLASSES:
        return (0.0, math.pi)
    return (0.0,)


def _obs_quality(pred: CuboidPrediction3D, box7: np.ndarray) -> float:
    cls_low = pred.cls_type.strip().lower()
    if cls_low in HEAVY_CLASSES:
        cap = 800.0
    elif cls_low in RIGID_CLASSES:
        cap = 400.0
    elif cls_low in TWO_WHEEL_CLASSES:
        cap = 120.0
    elif cls_low in PED_CLASSES:
        cap = 80.0
    else:
        cap = 40.0

    n = int(pred.num_pts)
    pts_term = min(1.0, math.log1p(n) / math.log1p(cap)) if n > 0 else 0.5
    complete = float(pred.fit_quality) if float(pred.fit_quality) >= 0.0 else 0.6
    conf_term = 0.5 + 0.5 * float(np.clip(pred.confidence, 0.0, 1.0))

    r = math.hypot(float(box7[0]), float(box7[1]))
    range_term = 1.0 / (1.0 + (max(0.0, r - 25.0) / 25.0) ** 2)
    if r < 2.5:
        range_term *= 0.5

    q = pts_term * (0.35 + 0.65 * complete) * conf_term * range_term
    attrs = pred.attributes or {}
    if attrs.get("yaw_source") == "track_interp" or (n == 0 and float(pred.fit_quality) == 0.0):
        q = min(q, 0.05)
    return float(q)


@dataclass
class _Entry:
    fidx: int
    pos: int
    pred: CuboidPrediction3D
    box7: Optional[np.ndarray]


@dataclass
class _AssocTrack:
    track_id: int
    group: str
    obs: List[_Entry]
    vel: np.ndarray
    missed: int = 0


def _associate_untracked(
    entries: List[_Entry],
    sorted_frames: List[int],
    start_tid: int,
    cfg: TrackAnchorConfig,
) -> Dict[int, List[_Entry]]:
    """Associate `track_id <= 0` detections across frames using constant-velocity Hungarian."""
    by_frame: Dict[int, List[_Entry]] = {f: [] for f in sorted_frames}
    for ent in entries:
        if ent.box7 is not None:
            by_frame[ent.fidx].append(ent)

    active: List[_AssocTrack] = []
    finished: List[_AssocTrack] = []
    next_tid = start_tid

    for fidx in sorted_frames:
        dets = by_frame.get(fidx, [])
        vels = [tr.vel for tr in active if len(tr.obs) >= 2]
        scene_vel = (
            np.median(np.asarray(vels, dtype=np.float64), axis=0)
            if vels
            else np.zeros(2, dtype=np.float64)
        )

        matched_det_indices = set()
        matched_tr_ids = set()

        groups = sorted(
            {_assoc_group(d.pred.cls_type) for d in dets} | {t.group for t in active}
        )
        for grp in groups:
            tr_indices = [i for i, t in enumerate(active) if t.group == grp]
            det_indices = [j for j, d in enumerate(dets) if _assoc_group(d.pred.cls_type) == grp]
            if not tr_indices or not det_indices:
                continue

            base_g = _base_gate(grp, cfg)
            cost_mat = np.full((len(tr_indices), len(det_indices)), 1e6, dtype=np.float64)
            for r_i, ti in enumerate(tr_indices):
                tr = active[ti]
                last_ent = tr.obs[-1]
                assert last_ent.box7 is not None
                gap = max(1, fidx - last_ent.fidx)
                pred_xy = last_ent.box7[:2] + tr.vel * float(gap)
                gate = base_g * (1.0 + 0.25 * float(gap - 1))
                h_t = float(last_ent.box7[5])
                f_t = max(float(last_ent.box7[3]), float(last_ent.box7[4]))
                for c_j, dj in enumerate(det_indices):
                    d_box = dets[dj].box7
                    assert d_box is not None
                    dist = float(np.linalg.norm(d_box[:2] - pred_xy))
                    if dist > gate:
                        continue
                    h_d = float(d_box[5])
                    if abs(h_d - h_t) > max(0.6, 0.30 * max(h_d, h_t)):
                        continue
                    f_d = max(float(d_box[3]), float(d_box[4]))
                    if max(f_d, f_t) / max(1e-3, min(f_d, f_t)) > 2.8:
                        continue
                    cost_mat[r_i, c_j] = dist

            row_ind, col_ind = linear_sum_assignment(cost_mat)
            for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist()):
                if cost_mat[r_i, c_j] >= 1e5:
                    continue
                tr = active[tr_indices[r_i]]
                dj = det_indices[c_j]
                det_ent = dets[dj]
                assert det_ent.box7 is not None
                last_ent = tr.obs[-1]
                assert last_ent.box7 is not None
                gap = max(1, fidx - last_ent.fidx)
                v_inst = (det_ent.box7[:2] - last_ent.box7[:2]) / float(gap)
                tr.vel = v_inst if len(tr.obs) == 1 else (0.65 * v_inst + 0.35 * tr.vel)
                tr.obs.append(det_ent)
                tr.missed = 0
                matched_det_indices.add(dj)
                matched_tr_ids.add(tr.track_id)

        still_active: List[_AssocTrack] = []
        for tr in active:
            if tr.track_id in matched_tr_ids:
                still_active.append(tr)
            else:
                tr.missed += 1
                if tr.missed > cfg.max_track_age:
                    finished.append(tr)
                else:
                    still_active.append(tr)

        for dj, det_ent in enumerate(dets):
            if dj in matched_det_indices:
                continue
            still_active.append(
                _AssocTrack(
                    track_id=next_tid,
                    group=_assoc_group(det_ent.pred.cls_type),
                    obs=[det_ent],
                    vel=scene_vel.copy(),
                )
            )
            next_tid += 1

        active = still_active

    finished.extend(active)
    return {tr.track_id: tr.obs for tr in finished}


def _reanchor_xy(
    cx_old: float,
    cy_old: float,
    l_old: float,
    w_old: float,
    l_new: float,
    w_new: float,
    yaw: float,
) -> Tuple[float, float]:
    ux, uy = math.cos(yaw), math.sin(yaw)
    vx, vy = -math.sin(yaw), math.cos(yaw)
    rel_x, rel_y = -cx_old, -cy_old

    cx, cy = cx_old, cy_old
    dot_u = rel_x * ux + rel_y * uy
    if abs(dot_u) > 0.5 * l_old:
        shift_u = math.copysign(1.0, dot_u) * 0.5 * (l_old - l_new)
        cx += shift_u * ux
        cy += shift_u * uy

    dot_v = rel_x * vx + rel_y * vy
    if abs(dot_v) > 0.5 * w_old:
        shift_v = math.copysign(1.0, dot_v) * 0.5 * (w_old - w_new)
        cx += shift_v * vx
        cy += shift_v * vy

    return cx, cy


def _rebuild_pred(
    orig: CuboidPrediction3D,
    new_box7: np.ndarray,
    track_id: int,
    cls_type: str,
) -> CuboidPrediction3D:
    attrs = dict(orig.attributes) if orig.attributes else {}
    if "box3d_lidar" in attrs:
        cx, cy, cz, l, w, h, yaw = [float(v) for v in new_box7[:7]]
        yaw_deg = float(np.rad2deg(yaw))
        attrs["box3d_lidar"] = (
            f"xyz=({cx:.1f},{cy:.1f},{cz:.2f})m | "
            f"lwh=({l:.2f},{w:.2f},{h:.2f})m | yaw={yaw_deg:.1f}deg"
        )
    heading_pts = (
        box7_to_heading_cuboid16(new_box7) if orig.heading_points is not None else None
    )
    return replace(
        orig,
        cls_type=cls_type,
        cuboid_points=box7_to_cvat_cuboid16(new_box7),
        heading_points=heading_pts,
        track_id=track_id,
        attributes=attrs,
    )


def refine_tracks_with_anchor_frame(
    preds_by_frame: Dict[int, List[CuboidPrediction3D]],
    config: Optional[TrackAnchorConfig] = None,
) -> Dict[int, List[CuboidPrediction3D]]:
    """Refine tracked cuboids by propagating each track's best-observed anchor frame."""
    cfg = config or TrackAnchorConfig()
    sorted_frames = sorted(preds_by_frame.keys())
    out: Dict[int, List[CuboidPrediction3D]] = {
        fidx: list(preds_by_frame[fidx]) for fidx in preds_by_frame
    }
    if not sorted_frames:
        return out

    preset_tracks: Dict[int, List[_Entry]] = {}
    untracked_entries: List[_Entry] = []
    max_existing_tid = 0

    for fidx in sorted_frames:
        for pos, pred in enumerate(preds_by_frame[fidx]):
            box7 = _decode_box7(pred)
            ent = _Entry(fidx=fidx, pos=pos, pred=pred, box7=box7)
            if pred.track_id > 0 and box7 is not None:
                preset_tracks.setdefault(int(pred.track_id), []).append(ent)
                if int(pred.track_id) > max_existing_tid:
                    max_existing_tid = int(pred.track_id)
            elif box7 is not None:
                untracked_entries.append(ent)

    assoc_tracks = _associate_untracked(
        untracked_entries, sorted_frames, start_tid=max_existing_tid + 1, cfg=cfg
    )

    all_tracks: List[Tuple[int, List[_Entry]]] = list(preset_tracks.items()) + list(
        assoc_tracks.items()
    )
    refined_count = 0

    for tid, track_obs in all_tracks:
        track_obs.sort(key=lambda e: (e.fidx, e.pos))
        if len(track_obs) < cfg.min_track_len:
            for ent in track_obs:
                out[ent.fidx][ent.pos] = replace(
                    ent.pred,
                    track_id=tid,
                    attributes=dict(ent.pred.attributes) if ent.pred.attributes else {},
                )
            continue

        refined_count += 1
        boxes = [ent.box7 for ent in track_obs if ent.box7 is not None]
        if len(boxes) != len(track_obs):
            continue

        qualities = [_obs_quality(ent.pred, ent.box7) for ent in track_obs]  # type: ignore[arg-type]

        # Anchor selection
        q_max = max(qualities)
        top = [i for i in range(len(track_obs)) if qualities[i] >= 0.6 * q_max]
        if len(top) >= 2:
            top_ls = [float(boxes[i][3]) for i in top]
            top_ws = [float(boxes[i][4]) for i in top]
            top_hs = [float(boxes[i][5]) for i in top]
            top_qs = [qualities[i] for i in top]
            ml = max(1e-6, _weighted_median(top_ls, top_qs))
            mw = max(1e-6, _weighted_median(top_ws, top_qs))
            mh = max(1e-6, _weighted_median(top_hs, top_qs))
            scores: Dict[int, Tuple[float, int, int]] = {}
            for i in top:
                b = boxes[i]
                d = max(
                    abs(float(b[3]) - ml) / ml,
                    abs(float(b[4]) - mw) / mw,
                    abs(float(b[5]) - mh) / mh,
                )
                consistency = math.exp(-((d / 0.25) ** 2))
                scores[i] = (qualities[i] * consistency, int(track_obs[i].pred.num_pts), -i)
            anchor_idx = max(top, key=lambda i: scores[i])
        else:
            anchor_idx = max(
                range(len(track_obs)),
                key=lambda i: (qualities[i], int(track_obs[i].pred.num_pts), -i),
            )

        anchor_ent = track_obs[anchor_idx]
        anchor_box = boxes[anchor_idx]
        l_new, w_new, h_new = float(anchor_box[3]), float(anchor_box[4]), float(anchor_box[5])
        anchor_yaw = wrap_angle(float(anchor_box[6]))

        # Weighted class vote
        cls_votes: Dict[str, float] = {}
        for ent, q in zip(track_obs, qualities):
            cls_votes[ent.pred.cls_type] = cls_votes.get(ent.pred.cls_type, 0.0) + q
        winning_cls = max(cls_votes.items(), key=lambda kv: kv[1])[0]
        cls_low = winning_cls.strip().lower()

        logger.debug(
            "Track %d (%s): anchor frame=%d lwh=(%.2f, %.2f, %.2f) obs=%d",
            tid,
            winning_cls,
            anchor_ent.fidx,
            l_new,
            w_new,
            h_new,
            len(track_obs),
        )

        # Discrete yaw snapping outward from anchor
        n_obs = len(track_obs)
        resolved_yaws = [wrap_angle(float(b[6])) for b in boxes]
        swapped = [False] * n_obs

        if cfg.snap_yaw:
            resolved_yaws[anchor_idx] = anchor_yaw
            if cls_low in CONE_CLASSES:
                for k in range(n_obs):
                    resolved_yaws[k] = anchor_yaw
            else:
                offsets = _allowed_yaw_offsets(cls_low)
                for k in range(anchor_idx + 1, n_obs):
                    ref = resolved_yaws[k - 1]
                    raw_y = float(boxes[k][6])
                    best_off = min(
                        offsets,
                        key=lambda off: abs(wrap_angle(raw_y + off - ref)),
                    )
                    resolved_yaws[k] = wrap_angle(raw_y + best_off)
                    if abs(abs(best_off) - 0.5 * math.pi) < 1e-3:
                        swapped[k] = True
                for k in range(anchor_idx - 1, -1, -1):
                    ref = resolved_yaws[k + 1]
                    raw_y = float(boxes[k][6])
                    best_off = min(
                        offsets,
                        key=lambda off: abs(wrap_angle(raw_y + off - ref)),
                    )
                    resolved_yaws[k] = wrap_angle(raw_y + best_off)
                    if abs(abs(best_off) - 0.5 * math.pi) < 1e-3:
                        swapped[k] = True

        can_reanchor = cfg.reanchor_center and (cls_low in RIGID_CLASSES or cls_low in TWO_WHEEL_CLASSES)

        for k, ent in enumerate(track_obs):
            orig_cls = winning_cls if cfg.unify_class else ent.pred.cls_type
            old_b = boxes[k]
            if k == anchor_idx:
                out[ent.fidx][ent.pos] = _rebuild_pred(ent.pred, old_b, tid, orig_cls)
                continue

            cx_old, cy_old, cz_old = float(old_b[0]), float(old_b[1]), float(old_b[2])
            l_old = float(old_b[4]) if swapped[k] else float(old_b[3])
            w_old = float(old_b[3]) if swapped[k] else float(old_b[4])
            h_old = float(old_b[5])
            yaw_k = resolved_yaws[k]

            if can_reanchor:
                cx_new, cy_new = _reanchor_xy(
                    cx_old, cy_old, l_old, w_old, l_new, w_new, yaw_k
                )
            else:
                cx_new, cy_new = cx_old, cy_old

            cz_new = (cz_old - 0.5 * h_old) + 0.5 * h_new
            new_b = np.array(
                [cx_new, cy_new, cz_new, l_new, w_new, h_new, yaw_k],
                dtype=np.float64,
            )
            out[ent.fidx][ent.pos] = _rebuild_pred(ent.pred, new_b, tid, orig_cls)

    logger.info(
        "Track anchor refinement: %d tracks total, %d refined (>= %d frames)",
        len(all_tracks),
        refined_count,
        cfg.min_track_len,
    )
    return out
