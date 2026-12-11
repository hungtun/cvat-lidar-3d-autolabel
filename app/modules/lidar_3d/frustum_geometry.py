"""Training-free 2D-to-3D frustum geometry primitives (FGR ICRA 2021 + SLF ECCV 2024).

Pure NumPy / OpenCV helpers designed to run on CPU inside ``NuScenesFrustumPipeline``:

1. ``adaptive_region_grow`` (FGR Stage I): depth-adaptive ellipsoidal region growing inside a
   2D frustum so distant sparse 32-beam clusters do not fragment while near clusters stay crisp.
2. ``frustum_side_lines_bev``, ``locate_key_vertex_rot``, ``propose_fgr_frustum_box_rot``
   (FGR Stage II): exact 6-DoF projective left/right frustum side planes sliced at vehicle height
   and intersected with the two key edges radiating from the cluster's L-corner key vertex.
3. ``build_camera_occlusion_maps``, ``compute_occluded_mask_dice`` (SLF mask alignment):
   depth-sorted per-camera visibility masks ``O_i`` and ROI-cropped occlusion-aware Dice score.
4. ``front_surface_ray_score`` (SLF point-to-front-surface alignment): vectorized 2D slab
   ray-OBB intersection from the LiDAR origin so points are rewarded for hugging sensor-facing
   walls and penalized for clinging to occluded back walls.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class DetMaskOcclusion:
    """Downsampled per-detection target mask and depth-sorted visibility mask."""

    y_mask: np.ndarray        # uint8 (sh, sw), visible pixels of this detection (0/1)
    o_mask: np.ndarray        # uint8 (sh, sw), 1 where NOT occluded by a closer detection
    area_y: int               # precomputed sum(y_mask)
    edge_occ_ratio: float     # fraction of left/right box borders blocked by closer detections
    scale: float
    has_seg_mask: bool


# ---------------------------------------------------------------------------
# Module 1 — FGR Stage I: Depth-Adaptive Region Growing
# ---------------------------------------------------------------------------

def adaptive_region_grow(
    pts_xyz: np.ndarray,
    pts_2d: np.ndarray,
    box2d: Sequence[float],
    *,
    base_eps_xy: float = 0.32,
    slope_xy: float = 0.018,
    max_eps_xy: float = 1.25,
    base_eps_z: float = 0.28,
    slope_z: float = 0.028,
    max_eps_z: float = 1.50,
    max_span_m: Optional[float] = None,
    min_cluster_pts: int = 3,
) -> np.ndarray:
    """Cluster frustum points via depth-adaptive ellipsoidal region growing.

    Args:
        pts_xyz: ``(N, >=3)`` LiDAR points in sensor coordinates.
        pts_2d: ``(N, 2)`` projected image coordinates ``(u, v)``.
        box2d: ``(x1, y1, x2, y2)`` 2D bounding box in pixels.
        base_eps_xy: minimum horizontal link radius (m).
        slope_xy: extra horizontal radius per meter of range.
        max_eps_xy: upper clamp for horizontal radius (m).
        base_eps_z: minimum vertical link radius (m).
        slope_z: extra vertical radius per meter of range (nuScenes 32-beam gap ~0.023 * r).
        max_eps_z: upper clamp for vertical radius (m).
        max_span_m: optional max BEV diagonal span (m) per cluster to prevent wall leakage.
        min_cluster_pts: minimum cluster size; smaller components are labeled ``-1``.

    Returns:
        ``(N,)`` ``int32`` cluster labels (``-1`` for noise).
    """
    n = len(pts_xyz)
    if n == 0:
        return np.empty((0,), dtype=np.int32)
    if n < min_cluster_pts:
        return np.full((n,), -1, dtype=np.int32)

    xyz = np.asarray(pts_xyz[:, :3], dtype=np.float64)
    uv = np.asarray(pts_2d[:, :2], dtype=np.float64)
    ranges = np.hypot(xyz[:, 0], xyz[:, 1])
    eps_xy = np.clip(base_eps_xy + slope_xy * ranges, base_eps_xy, max_eps_xy)
    eps_z = np.clip(base_eps_z + slope_z * ranges, base_eps_z, max_eps_z)

    x1, y1, x2, y2 = [float(v) for v in box2d[:4]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    d2d = np.hypot((uv[:, 0] - cx) / bw, (uv[:, 1] - cy) / bh)
    order = np.argsort(d2d + 0.015 * ranges)

    labels = np.full(n, -1, dtype=np.int32)
    tree = None
    max_r = max(max_eps_xy, max_eps_z)
    if n > 400:
        try:
            from scipy.spatial import cKDTree  # type: ignore

            tree = cKDTree(xyz)
        except Exception:
            tree = None

    cid = 0
    for seed_raw in order:
        seed = int(seed_raw)
        if labels[seed] != -1:
            continue
        q: deque[int] = deque([seed])
        labels[seed] = cid
        members: List[int] = [seed]
        mn_xy = xyz[seed, :2].copy()
        mx_xy = xyz[seed, :2].copy()

        while q:
            u = q.popleft()
            if tree is not None:
                cand_list = tree.query_ball_point(xyz[u], r=max_r)
                cand = np.asarray([idx for idx in cand_list if labels[idx] == -1], dtype=np.int32)
            else:
                cand = np.flatnonzero(labels == -1)
            if len(cand) == 0:
                break
            diff = xyz[cand] - xyz[u]
            exy = 0.5 * (eps_xy[u] + eps_xy[cand])
            ez = 0.5 * (eps_z[u] + eps_z[cand])
            metric = (diff[:, 0] ** 2 + diff[:, 1] ** 2) / (exy ** 2) + (diff[:, 2] ** 2) / (ez ** 2)
            hits = cand[metric <= 1.0]
            if len(hits) == 0:
                continue
            if max_span_m is None:
                labels[hits] = cid
                hit_list = hits.tolist()
                members.extend(hit_list)
                q.extend(hit_list)
            else:
                for v_raw in hits:
                    v_i = int(v_raw)
                    n_mn = np.minimum(mn_xy, xyz[v_i, :2])
                    n_mx = np.maximum(mx_xy, xyz[v_i, :2])
                    if float(np.hypot(n_mx[0] - n_mn[0], n_mx[1] - n_mn[1])) > max_span_m:
                        continue
                    mn_xy, mx_xy = n_mn, n_mx
                    labels[v_i] = cid
                    members.append(v_i)
                    q.append(v_i)

        if len(members) < min_cluster_pts:
            labels[members] = -1
        else:
            cid += 1

    return labels


# ---------------------------------------------------------------------------
# Module 2 — FGR Stage II: Key Vertex & Exact 6-DoF Frustum-Ray Intersection
# ---------------------------------------------------------------------------

def frustum_side_lines_bev(
    K: np.ndarray,
    T_lidar_to_cam: np.ndarray,
    box2d: Sequence[float],
    z_mid: float,
) -> Tuple[Tuple[np.ndarray, float], Tuple[np.ndarray, float]]:
    """Compute inward-facing unit BEV lines ``(n_xy, c)`` for left/right 2D box edges at ``z = z_mid``.

    In ``LIDAR_TOP`` coordinates, a point ``(x, y, z_mid)`` lies inside the frustum horizontally
    iff ``n_xy @ [x, y] + c >= 0`` for both returned lines.
    """
    u_min, _v_min, u_max, _v_max = [float(v) for v in box2d[:4]]
    K_f = np.asarray(K, dtype=np.float64)
    R_l2c = np.asarray(T_lidar_to_cam[:3, :3], dtype=np.float64)
    t_l2c = np.asarray(T_lidar_to_cam[:3, 3], dtype=np.float64)

    lines: List[Tuple[np.ndarray, float]] = []
    for line_2d in (
        np.array([1.0, 0.0, -u_min], dtype=np.float64),
        np.array([-1.0, 0.0, u_max], dtype=np.float64),
    ):
        n_c = K_f.T @ line_2d
        n_l = R_l2c.T @ n_c
        d_l = float(n_c @ t_l2c)
        n_xy = n_l[:2]
        norm = float(np.hypot(n_xy[0], n_xy[1]))
        if norm > 1e-9:
            lines.append((n_xy / norm, (float(n_l[2]) * float(z_mid) + d_l) / norm))
        else:
            lines.append((np.zeros(2, dtype=np.float64), 0.0))
    return lines[0], lines[1]


def locate_key_vertex_rot(
    pts_rot: np.ndarray,
    mn_x: float,
    mx_x: float,
    mn_y: float,
    mx_y: float,
) -> Tuple[float, float, float, float]:
    """Return FGR key vertex ``(vx, vy)`` and inward axis signs ``(sx, sy)`` in rotated box frame."""
    corners = (
        (mn_x, mn_y, 1.0, 1.0),
        (mn_x, mx_y, 1.0, -1.0),
        (mx_x, mn_y, -1.0, 1.0),
        (mx_x, mx_y, -1.0, -1.0),
    )
    best = corners[0]
    best_dist = float("inf")
    px = pts_rot[:, 0]
    py = pts_rot[:, 1]
    for vx, vy, sx, sy in corners:
        s_dist = float(np.sum(np.hypot(px - vx, py - vy)))
        if s_dist < best_dist:
            best_dist = s_dist
            best = (vx, vy, sx, sy)
    return best


def propose_fgr_frustum_box_rot(
    pts_rot: np.ndarray,
    R_world_to_box: np.ndarray,
    mn_x: float,
    mx_x: float,
    mn_y: float,
    mx_y: float,
    left_line: Tuple[np.ndarray, float],
    right_line: Tuple[np.ndarray, float],
    l_range: Tuple[float, float],
    w_range: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """Intersect the two FGR key edges with left/right frustum BEV lines.

    Returns ``(cx_r, cy_r, cand_l, cand_w)`` in rotated box coordinates, or ``None`` if the view
    is degenerate (rays parallel to edges) or inconsistent.
    """
    if len(pts_rot) == 0:
        return None
    if float(np.hypot(*left_line[0])) < 1e-6 or float(np.hypot(*right_line[0])) < 1e-6:
        return None

    vx, vy, sx, sy = locate_key_vertex_rot(pts_rot, mn_x, mx_x, mn_y, mx_y)
    obs_l = max(0.0, mx_x - mn_x)
    obs_w = max(0.0, mx_y - mn_y)
    l_lo, l_hi = float(l_range[0]), float(l_range[1])
    w_lo, w_hi = float(w_range[0]), float(w_range[1])

    # pts_rot = pts_world @ R^T  =>  n_world @ pts_world = (R @ n_world) @ pts_rot
    lines_rot = (
        (R_world_to_box @ left_line[0], float(left_line[1])),
        (R_world_to_box @ right_line[0], float(right_line[1])),
    )
    v_pt = np.array([vx, vy], dtype=np.float64)

    def _ray_hit(direction: np.ndarray, line: Tuple[np.ndarray, float]) -> Optional[float]:
        n_r, c_r = line
        denom = float(n_r @ direction)
        # Ray exits an inward-facing half-plane strictly when denom < 0.
        if denom >= -0.08:
            return None
        val = float(n_r @ v_pt + c_r)
        if val < -0.35:
            return None
        return max(0.0, -val / denom)

    dx = np.array([sx, 0.0], dtype=np.float64)
    dy = np.array([0.0, sy], dtype=np.float64)

    cands: List[Tuple[float, float, float, float, float]] = []
    for l_idx, r_idx in ((0, 1), (1, 0)):
        a = _ray_hit(dx, lines_rot[l_idx])
        b = _ray_hit(dy, lines_rot[r_idx])
        if a is None and b is None:
            continue
        raw_l = obs_l if a is None else max(obs_l, a)
        raw_w = obs_w if b is None else max(obs_w, b)
        cand_l = float(np.clip(raw_l, l_lo, l_hi))
        cand_w = float(np.clip(raw_w, w_lo, w_hi))
        cx_r = vx + 0.5 * sx * cand_l
        cy_r = vy + 0.5 * sy * cand_w

        # Rank assignments by how naturally the raw ray hits stay within class bounds.
        pen = 0.0
        if a is None:
            pen += 1.5
        else:
            pen += max(0.0, a - l_hi) + max(0.0, l_lo - a)
        if b is None:
            pen += 1.5
        else:
            pen += max(0.0, b - w_hi) + max(0.0, w_lo - b)

        # Lightly penalize corners protruding outside the frustum planes.
        ex_x = vx + sx * cand_l
        ex_y = vy + sy * cand_w
        for px_c, py_c in ((vx, vy), (ex_x, vy), (vx, ex_y), (ex_x, ex_y)):
            for n_r, c_r in lines_rot:
                signed = float(n_r[0] * px_c + n_r[1] * py_c + c_r)
                if signed < -0.25:
                    pen += 0.5 * (-0.25 - signed)

        cands.append((pen, cx_r, cy_r, cand_l, cand_w))

    if not cands:
        return None
    cands.sort(key=lambda item: item[0])
    _pen, cx_r, cy_r, cand_l, cand_w = cands[0]
    return cx_r, cy_r, cand_l, cand_w


# ---------------------------------------------------------------------------
# Module 3 — SLF: Depth-Sorted Occlusion Maps & Occlusion-Aware Mask Dice
# ---------------------------------------------------------------------------

def build_camera_occlusion_maps(
    boxes_2d: Sequence[Sequence[float]],
    det_masks_full: Sequence[Optional[np.ndarray]],
    det_depths: Sequence[float],
    img_w: int,
    img_h: int,
    *,
    scale: float = 0.25,
    depth_margin_m: float = 0.8,
) -> List[DetMaskOcclusion]:
    """Build downsampled target masks and non-occluded visibility masks per detection in one camera."""
    sw = max(32, int(round(img_w * scale)))
    sh = max(32, int(round(img_h * scale)))
    n = len(boxes_2d)
    if n == 0:
        return []

    raw_masks: List[np.ndarray] = []
    has_seg: List[bool] = []
    for box2d, full_m in zip(boxes_2d, det_masks_full):
        if full_m is not None:
            resized = cv2.resize(full_m.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
            bin_m = (resized > 0).astype(np.uint8)
            if int(np.sum(bin_m)) > 0:
                raw_masks.append(bin_m)
                has_seg.append(True)
                continue
        m = np.zeros((sh, sw), dtype=np.uint8)
        x1, y1, x2, y2 = [float(v) for v in box2d[:4]]
        ix1 = max(0, min(sw - 1, int(round(x1 * scale))))
        iy1 = max(0, min(sh - 1, int(round(y1 * scale))))
        ix2 = max(ix1 + 1, min(sw, int(round(x2 * scale))))
        iy2 = max(iy1 + 1, min(sh, int(round(y2 * scale))))
        m[iy1:iy2, ix1:ix2] = 1
        raw_masks.append(m)
        has_seg.append(False)

    order = sorted(range(n), key=lambda i: det_depths[i] if np.isfinite(det_depths[i]) else float("inf"))
    results: List[Optional[DetMaskOcclusion]] = [None] * n

    for pos, i in enumerate(order):
        depth_i = float(det_depths[i])
        occluder = np.zeros((sh, sw), dtype=np.uint8)
        if np.isfinite(depth_i):
            for prev in range(pos):
                j = order[prev]
                dj = float(det_depths[j])
                if np.isfinite(dj) and dj < depth_i - depth_margin_m:
                    occluder |= raw_masks[j]

        o_mask = (1 - occluder).astype(np.uint8)
        # For rectangular box fallbacks (no polygon mask), strip pixels owned by closer occluders
        # so the target mask represents only the visible portion of detection i.
        if has_seg[i]:
            y_mask = raw_masks[i]
        else:
            clipped = (raw_masks[i] & o_mask).astype(np.uint8)
            y_mask = clipped if int(np.sum(clipped)) >= 4 else raw_masks[i]

        x1, y1, x2, y2 = [float(v) for v in boxes_2d[i][:4]]
        ix1 = max(0, min(sw - 1, int(round(x1 * scale)) - 1))
        ix2 = max(ix1, min(sw - 1, int(round(x2 * scale)) + 1))
        iy1 = max(0, min(sh - 1, int(round(y1 * scale))))
        iy2 = max(iy1 + 1, min(sh, int(round(y2 * scale))))
        border_hits = int(occluder[iy1:iy2, ix1].sum()) + int(occluder[iy1:iy2, ix2].sum())
        border_len = max(1, 2 * (iy2 - iy1))
        edge_occ = border_hits / float(border_len)

        results[i] = DetMaskOcclusion(
            y_mask=y_mask,
            o_mask=o_mask,
            area_y=int(np.sum(y_mask)),
            edge_occ_ratio=edge_occ,
            scale=scale,
            has_seg_mask=has_seg[i],
        )

    return [r for r in results if r is not None]


def compute_occluded_mask_dice(
    corners_3d: np.ndarray,
    K: np.ndarray,
    T_lidar_to_cam: np.ndarray,
    occ: DetMaskOcclusion,
) -> float:
    """ROI-cropped occlusion-aware Dice similarity between projected 3D cuboid hull and target mask."""
    if occ.area_y <= 0:
        return 0.0
    homog = np.hstack([corners_3d, np.ones((8, 1), dtype=np.float64)])
    pts_cam = (T_lidar_to_cam @ homog.T)[:3, :]
    valid = pts_cam[2, :] > 0.25
    if int(np.sum(valid)) < 3:
        return 0.0

    uv_h = K @ pts_cam[:, valid]
    uv = (uv_h[:2, :] / pts_cam[2, valid]).T * occ.scale
    sh, sw = occ.y_mask.shape[:2]

    bx1 = max(0, int(np.floor(np.min(uv[:, 0]))))
    by1 = max(0, int(np.floor(np.min(uv[:, 1]))))
    bx2 = min(sw, int(np.ceil(np.max(uv[:, 0]))) + 1)
    by2 = min(sh, int(np.ceil(np.max(uv[:, 1]))) + 1)
    if bx2 <= bx1 or by2 <= by1:
        return 0.0

    local_uv = np.round(uv - np.array([bx1, by1], dtype=np.float64)).astype(np.int32)
    hull = cv2.convexHull(local_uv)
    proj_roi = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    cv2.fillConvexPoly(proj_roi, hull, 1)

    vis_proj = proj_roi & occ.o_mask[by1:by2, bx1:bx2]
    area_proj = int(np.count_nonzero(vis_proj))
    if area_proj == 0:
        return 0.0
    inter = int(np.count_nonzero(vis_proj & occ.y_mask[by1:by2, bx1:bx2]))
    return (2.0 * inter) / float(area_proj + occ.area_y)


# ---------------------------------------------------------------------------
# Module 4 — SLF: Vectorized Front-Surface Ray Intersection Score
# ---------------------------------------------------------------------------

def front_surface_ray_score(
    pts_rot: np.ndarray,
    cx_r: float,
    cy_r: float,
    cand_l: float,
    cand_w: float,
    *,
    tau_m: float = 0.30,
) -> float:
    """Measure how tightly rotated BEV points lie on the sensor-facing walls of a candidate OBB.

    Uses exact 2D slab ray-AABB intersection for rays cast from the LiDAR origin ``(0, 0)``
    through each point ``p_k``. Points matching the first-hit front wall get score ``~1.0``;
    points lying on an occluded back wall are penalized by the box depth along the ray.
    """
    if len(pts_rot) == 0:
        return 0.0

    u = pts_rot[:, 0]
    v = pts_rot[:, 1]
    r_norm = np.hypot(u, v)
    hl = 0.5 * cand_l
    hw = 0.5 * cand_w
    xmin, xmax = cx_r - hl, cx_r + hl
    ymin, ymax = cy_r - hw, cy_r + hw

    eps = 1e-9
    nz_u = np.abs(u) > eps
    nz_v = np.abs(v) > eps
    safe_u = np.where(nz_u, u, 1.0)
    safe_v = np.where(nz_v, v, 1.0)

    in_x0 = (xmin <= 0.0) & (0.0 <= xmax)
    in_y0 = (ymin <= 0.0) & (0.0 <= ymax)
    tx1 = np.where(nz_u, xmin / safe_u, -np.inf if in_x0 else np.inf)
    tx2 = np.where(nz_u, xmax / safe_u, np.inf if in_x0 else -np.inf)
    ty1 = np.where(nz_v, ymin / safe_v, -np.inf if in_y0 else np.inf)
    ty2 = np.where(nz_v, ymax / safe_v, np.inf if in_y0 else -np.inf)

    t_enter = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    t_exit = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    hits = (t_exit >= np.maximum(t_enter, 0.0)) & (t_enter > 0.0) & np.isfinite(t_enter)

    # Rays that miss laterally are penalized by their exterior Euclidean distance + small margin
    # so boxes cannot improve score by shrinking away from points.
    dx_out = np.maximum(np.maximum(xmin - u, 0.0), u - xmax)
    dy_out = np.maximum(np.maximum(ymin - v, 0.0), v - ymax)
    d_miss = np.hypot(dx_out, dy_out) + 0.25

    safe_t = np.where(hits, t_enter, 1.0)
    d_front = np.where(hits, np.abs(1.0 - safe_t) * r_norm, d_miss)
    return float(np.mean(np.exp(-np.minimum(d_front, 5.0) / max(1e-3, float(tau_m)))))


# ---------------------------------------------------------------------------
# Module 5 — WYSIWYG (CVPR 2020): 3D Free-Space Ray-Casting Visibility Penalty
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameRayIndex:
    """Azimuth-sorted frame LiDAR hits for O(log M + K) 3D free-space ray queries."""

    az_sorted: np.ndarray   # (M,) float64 in [-pi, pi], sorted ascending
    xyz_sorted: np.ndarray  # (M, 3) float64
    r_xy_sorted: np.ndarray  # (M,) float64 horizontal range


def build_frame_ray_index(
    pts_xyz: np.ndarray,
    *,
    min_range_m: float = 1.5,
    max_range_m: float = 65.0,
) -> FrameRayIndex:
    """Index all keyframe LiDAR returns by azimuth once per frame (~1 ms)."""
    pts = np.asarray(pts_xyz[:, :3], dtype=np.float64)
    if len(pts) == 0:
        empty = np.empty((0,), dtype=np.float64)
        return FrameRayIndex(empty, np.empty((0, 3), dtype=np.float64), empty)
    r_xy = np.hypot(pts[:, 0], pts[:, 1])
    keep = (r_xy >= float(min_range_m)) & (r_xy <= float(max_range_m))
    pts = pts[keep]
    r_xy = r_xy[keep]
    if len(pts) == 0:
        empty = np.empty((0,), dtype=np.float64)
        return FrameRayIndex(empty, np.empty((0, 3), dtype=np.float64), empty)
    az = np.arctan2(pts[:, 1], pts[:, 0])
    order = np.argsort(az)
    return FrameRayIndex(az[order], pts[order], r_xy[order])


def slice_wedge_rays(
    ray_index: FrameRayIndex,
    center_xy: Sequence[float],
    pad_radius_m: float,
) -> np.ndarray:
    """Slice frame rays inside the angular wedge of a circle ``(center_xy, pad_radius_m)``
    whose hit lies beyond the near edge of the circle (candidate free-space rays)."""
    if len(ray_index.az_sorted) == 0:
        return np.empty((0, 3), dtype=np.float64)
    cx, cy = float(center_xy[0]), float(center_xy[1])
    r_c = float(np.hypot(cx, cy))
    if r_c < 0.5:
        return np.empty((0, 3), dtype=np.float64)
    az_c = float(np.arctan2(cy, cx))
    half_az = float(np.arcsin(min(0.99, float(pad_radius_m) / max(r_c, 0.5)))) + 0.04
    lo = az_c - half_az
    hi = az_c + half_az

    az = ray_index.az_sorted
    if lo >= -np.pi and hi <= np.pi:
        i0 = int(np.searchsorted(az, lo, side="left"))
        i1 = int(np.searchsorted(az, hi, side="right"))
        xyz = ray_index.xyz_sorted[i0:i1]
        r_xy = ray_index.r_xy_sorted[i0:i1]
    else:
        parts_xyz = []
        parts_r = []
        if lo < -np.pi:
            i0 = int(np.searchsorted(az, lo + 2.0 * np.pi, side="left"))
            parts_xyz.append(ray_index.xyz_sorted[i0:])
            parts_r.append(ray_index.r_xy_sorted[i0:])
            i1 = int(np.searchsorted(az, min(hi, np.pi), side="right"))
            parts_xyz.append(ray_index.xyz_sorted[:i1])
            parts_r.append(ray_index.r_xy_sorted[:i1])
        else:
            i0 = int(np.searchsorted(az, max(lo, -np.pi), side="left"))
            parts_xyz.append(ray_index.xyz_sorted[i0:])
            parts_r.append(ray_index.r_xy_sorted[i0:])
            i1 = int(np.searchsorted(az, hi - 2.0 * np.pi, side="right"))
            parts_xyz.append(ray_index.xyz_sorted[:i1])
            parts_r.append(ray_index.r_xy_sorted[:i1])
        xyz = np.vstack(parts_xyz) if parts_xyz else np.empty((0, 3), dtype=np.float64)
        r_xy = np.concatenate(parts_r) if parts_r else np.empty((0,), dtype=np.float64)

    if len(xyz) == 0:
        return xyz
    min_r = max(0.0, r_c - float(pad_radius_m))
    return xyz[r_xy > min_r]


def free_space_ray_penalty(
    box7: Sequence[float],
    wedge_xyz: np.ndarray,
    *,
    z_margin_bot: float = 0.35,
    z_margin_top_frac: float = 0.40,
    behind_clearance_m: float = 0.30,
    min_penetration_m: float = 0.12,
    min_wedge_rays: int = 8,
    max_depth_m: float = 1.5,
) -> float:
    """Compute WYSIWYG 3D free-space violation in ``[0, 1]`` for rays passing THROUGH ``box7``.

    Tests every ray ``r(t) = t * p_hit`` in ``wedge_xyz`` against the opaque lower-body core of
    ``box7`` (excluding undercarriage clearance below ``z_margin_bot`` and glass windows in the
    upper ``z_margin_top_frac`` of box height). Any ray that enters and exits the core and hits
    a background surface at least ``behind_clearance_m`` further proves the traversed box volume
    is empty air.
    """
    if len(wedge_xyz) == 0:
        return 0.0
    cx, cy, cz, l, w, h, yaw = [float(v) for v in box7[:7]]
    if l <= 0.1 or w <= 0.1 or h <= 0.1:
        return 0.0

    z_bot = cz - 0.5 * h
    z_lo = z_bot + min(float(z_margin_bot), 0.25 * h)
    z_hi = z_bot + max(0.55 * h, h * (1.0 - float(z_margin_top_frac)))
    if z_hi <= z_lo + 0.05:
        z_hi = z_bot + 0.80 * h

    # Rotate wedge endpoints into box-aligned sensor frame (sensor origin stays at (0, 0, 0))
    c, s = float(np.cos(-yaw)), float(np.sin(-yaw))
    u = c * wedge_xyz[:, 0] - s * wedge_xyz[:, 1]
    v = s * wedge_xyz[:, 0] + c * wedge_xyz[:, 1]
    z = wedge_xyz[:, 2]
    cx_r = c * cx - s * cy
    cy_r = s * cx + c * cy

    hl = 0.5 * l
    hw = 0.5 * w
    xmin, xmax = cx_r - hl, cx_r + hl
    ymin, ymax = cy_r - hw, cy_r + hw

    eps = 1e-9
    nz_u = np.abs(u) > eps
    nz_v = np.abs(v) > eps
    nz_z = np.abs(z) > eps
    su = np.where(nz_u, u, 1.0)
    sv = np.where(nz_v, v, 1.0)
    sz = np.where(nz_z, z, 1.0)

    in_x0 = (xmin <= 0.0) & (0.0 <= xmax)
    in_y0 = (ymin <= 0.0) & (0.0 <= ymax)
    in_z0 = (z_lo <= 0.0) & (0.0 <= z_hi)

    tx1 = np.where(nz_u, xmin / su, -np.inf if in_x0 else np.inf)
    tx2 = np.where(nz_u, xmax / su, np.inf if in_x0 else -np.inf)
    ty1 = np.where(nz_v, ymin / sv, -np.inf if in_y0 else np.inf)
    ty2 = np.where(nz_v, ymax / sv, np.inf if in_y0 else -np.inf)
    tz1 = np.where(nz_z, z_lo / sz, -np.inf if in_z0 else np.inf)
    tz2 = np.where(nz_z, z_hi / sz, np.inf if in_z0 else -np.inf)

    t_enter = np.maximum(np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2)), np.minimum(tz1, tz2))
    t_exit = np.minimum(np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2)), np.maximum(tz1, tz2))

    r_3d = np.sqrt(u * u + v * v + z * z)
    hits_box = (t_exit > t_enter) & (t_enter > 0.0) & (t_enter < 1.0) & np.isfinite(t_exit)
    n_intersect = int(np.count_nonzero(hits_box))
    if n_intersect == 0:
        return 0.0

    behind_m = (1.0 - t_exit) * r_3d
    pen_m = (t_exit - t_enter) * r_3d
    viol = hits_box & (behind_m >= float(behind_clearance_m)) & (pen_m >= float(min_penetration_m))
    n_viol = int(np.count_nonzero(viol))
    if n_viol == 0:
        return 0.0

    # Weight violation depth by fraction of rays intersecting this box's core that passed straight through
    depths = np.minimum(pen_m[viol], float(max_depth_m)) / float(max_depth_m)
    denom = float(max(int(min_wedge_rays), n_intersect))
    return float(np.clip(float(np.sum(depths)) / denom, 0.0, 1.0))

