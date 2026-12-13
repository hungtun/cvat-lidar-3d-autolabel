"""Fit ground: put a box's bottom on the road under it (docs/BAO_CAO_HE_THONG.md, section 5.2).

Ground sources, tried in order until one passes its checks:

=====  ==========================================================================================
L1     ring of points around the box's footprint, this frame, RANSAC plane
L2     the same ring with the neighbouring frames merged in (heights corrected, see below)
L3     ground anchors: boxes the annotator marked as sitting on the ground (median of the anchors,
       or the line between two anchors when the box lies between them)
L4     the road plane under the ego vehicle, extended to the box
L5     plane through the lowest points of a grid around the box
=====  ==========================================================================================

L1 and L2 must see at least ``min_points`` road points on three sides of the box, slope under 15° and fit
within 5 cm RMS. Every source must then leave under 2 % of the object's points under the new bottom; a
road found on a kerb or a pavement fails that check and the next source is tried.

A plane is ``z = a*x + b*y + c`` in the LiDAR frame of the box's frame. The box keeps its yaw and the
position of its bottom centre; its height above the plane and its pitch / roll follow the plane.

**Heights across frames.** nuScenes ego poses have ``z = 0`` on every frame, so the same patch of road seen
from two frames sits at different global heights: 3-6 cm per frame of distance on the scenes of nuScenes
mini, up to 0.2 m three frames apart. The offset is the same over the whole patch (about 1 cm is left after
removing it), so :func:`datum_corrections` measures it on the road two consecutive frames both see and
chains it; merged frames and track smoothing use the corrected heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from app.modules.lidar_3d.ground_field import GroundField, GroundFieldConfig, build_ground_field
from app.modules.lidar_3d.qc_rules import fit_ground_plane
from app.modules.lidar_3d.tools.boxes import bottom_centre, box_rotation, points_in_box
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud

Plane = Tuple[float, float, float]  # z = a*x + b*y + c

SOURCES = ("L1", "L2", "L3", "L1b", "L2b", "L4", "L5")
SOURCE_TEXT = {
    "L1": "road around the box",
    "L2": "road around the box over neighbouring frames",
    "L3": "ground anchor",
    "L1b": "partial road around the box (locked slope)",
    "L2b": "partial road over neighbouring frames (locked slope)",
    "L4": "local ground elevation field",
    "L5": "road plane under the ego vehicle",
}
# How much a source is trusted when frames of a track are smoothed together.
SOURCE_WEIGHT = {"L1": 1.0, "L2": 0.85, "L3": 1.0, "L1b": 0.65, "L2b": 0.55, "L4": 0.45, "L5": 0.20}


@dataclass
class GroundConfig:
    ring_gap_m: float = 0.15        # ring starts this far outside the footprint
    ring_m: float = 2.5             # ring width
    z_window_m: float = 2.5         # ring points considered: current bottom +/- this
    layer_cell_m: float = 0.5       # lowest layer: points within layer_band_m of their cell's lowest point
    layer_band_m: float = 0.15
    inlier_m: float = 0.05
    min_points: int = 20
    min_sides: int = 3
    max_slope_deg: float = 15.0
    level_dev_deg: float = 5.0      # a road level near a box tilts at most this much from the road under the ego
    max_layers: int = 3             # road levels looked for around a box (road, kerb, pavement)
    column_tol_m: float = 0.05      # a level may sit this much above the object's lowest points ...
    touch_m: float = 0.25           # ... and "touches" the object when its lowest points are this close above
    kerb_min_m: float = 0.10        # 3b: wheels on two levels this far apart (a kerb) tilt the box sideways ...
    kerb_max_m: float = 0.35        # ... up to a kerb this high
    kerb_min_width_m: float = 1.2   # only boxes this wide (vehicles) stand across a kerb
    kerb_strip_m: float = 0.5       # wheel strip along each long side, inside the footprint
    kerb_fit_m: float = 0.06        # a side's lowest points this close to the ground beside it stand on it
    kerb_beside_m: float = 1.0      # ground beside a side: this wide a strip of the ring
    kerb_min_points: int = 10
    exclude_margin_m: float = 0.10  # points within this of another object's box are that object's
    grid_band_m: float = 1.0        # L5: the plane at the box stays this close to the ego road plane
    max_rms_m: float = 0.05
    max_sunk_share: float = 0.02
    neighbour_frames: int = 3
    anchor_max_m: float = 40.0
    ego_radius_m: float = 25.0      # road plane under the ego: points this close to the sensor
    ego_max_m: float = 35.0         # ... used for boxes up to this far
    grid_cell_m: float = 2.0
    grid_radius_m: float = 12.0
    grid_min_cells: int = 4
    min_tilt_deg: float = 0.5       # flatter than this: pitch and roll are set to 0
    ransac_iterations: int = 100
    # GroundField + partial-ring (L1b/L2b) + 3-DOF datum alignment parameters
    field_cell_m: float = 1.0
    field_plane_radius_m: float = 6.0
    field_plane_expand_m: float = 12.0
    field_plane_min_cells: int = 6
    field_min_conf: float = 0.03
    partial_min_points: int = 8
    partial_max_rms_m: float = 0.06
    partial_max_field_gap_m: float = 0.45
    datum_min_plane_cells: int = 20
    datum_max_tilt_deg: float = 2.0
    datum_max_chain_tilt_deg: float = 3.0


# --------------------------------------------------------------------------------------
# Planes
# --------------------------------------------------------------------------------------


def plane_z(plane: Plane, x: Any, y: Any) -> Any:
    a, b, c = plane
    return a * x + b * y + c


def plane_normal(plane: Plane) -> np.ndarray:
    a, b, _c = plane
    n = np.array([-a, -b, 1.0], dtype=np.float64)
    return n / np.linalg.norm(n)


def plane_slope_deg(plane: Plane) -> float:
    return math.degrees(math.atan(math.hypot(plane[0], plane[1])))


def plane_from_point_normal(point: Sequence[float], normal: Sequence[float]) -> Plane:
    n = np.asarray(normal, dtype=np.float64)
    if n[2] < 0:
        n = -n
    if n[2] < 1e-6:
        raise ValueError("A vertical plane is not a ground plane.")
    a, b = -n[0] / n[2], -n[1] / n[2]
    c = float(point[2]) - a * float(point[0]) - b * float(point[1])
    return float(a), float(b), float(c)


def lsq_plane(pts: np.ndarray) -> Optional[Plane]:
    if len(pts) < 3:
        return None
    A = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
    sol, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    return float(sol[0]), float(sol[1]), float(sol[2])


def ransac_plane(
    pts: np.ndarray,
    inlier_m: float,
    max_slope_deg: float,
    iterations: int = 100,
    seed: int = 0,
    ref_normal: Optional[np.ndarray] = None,
) -> Optional[Tuple[Plane, np.ndarray]]:
    """Dominant plane of ``pts`` within ``max_slope_deg`` of ``ref_normal`` (default: vertical), refined by least
    squares on its inliers."""
    n = len(pts)
    if n < 3:
        return None
    P = np.asarray(pts, dtype=np.float64)[:, :3]
    rng = np.random.default_rng(seed)
    ref = np.array([0.0, 0.0, 1.0]) if ref_normal is None else np.asarray(ref_normal, dtype=np.float64)
    min_nz = math.cos(math.radians(max_slope_deg))
    best_mask: Optional[np.ndarray] = None
    best_count = 0
    for _ in range(iterations):
        p0, p1, p2 = P[rng.choice(n, 3, replace=False)]
        nrm = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(nrm))
        if norm < 1e-9:
            continue
        nrm /= norm
        if nrm[2] < 0:
            nrm = -nrm
        if float(nrm @ ref) < min_nz:
            continue
        mask = np.abs((P - p0) @ nrm) < inlier_m
        count = int(mask.sum())
        if count > best_count:
            best_count, best_mask = count, mask
    if best_mask is None or best_count < 3:
        return None
    plane = lsq_plane(P[best_mask])
    if plane is None:
        return None
    mask = np.abs(P[:, 2] - plane_z(plane, P[:, 0], P[:, 1])) < inlier_m
    if mask.sum() >= 3:
        plane = lsq_plane(P[mask]) or plane
        mask = np.abs(P[:, 2] - plane_z(plane, P[:, 0], P[:, 1])) < inlier_m
    if float(plane_normal(plane) @ ref) < min_nz:
        return None
    return plane, mask


# --------------------------------------------------------------------------------------
# Box footprint helpers
# --------------------------------------------------------------------------------------


def local_uv(points: np.ndarray, box9: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Coordinates of points along (u) and across (v) the box's heading, from the box centre (BEV)."""
    c, s = math.cos(float(box9[6])), math.sin(float(box9[6]))
    dx = points[:, 0] - float(box9[0])
    dy = points[:, 1] - float(box9[1])
    return dx * c + dy * s, -dx * s + dy * c


def crop_xy(points: np.ndarray, centre: Sequence[float], radius: float) -> np.ndarray:
    d2 = (points[:, 0] - float(centre[0])) ** 2 + (points[:, 1] - float(centre[1])) ** 2
    return points[d2 <= radius * radius]


def lowest_layer(pts: np.ndarray, cell: float, band: float) -> np.ndarray:
    """Points within ``band`` of the lowest point of their BEV cell: drops what stands on the road."""
    if len(pts) == 0:
        return pts
    keys = np.floor(pts[:, :2] / cell).astype(np.int64)
    order = np.lexsort((pts[:, 2], keys[:, 1], keys[:, 0]))
    k = keys[order]
    z = pts[order, 2]
    first = np.ones(len(z), dtype=bool)
    first[1:] = np.any(k[1:] != k[:-1], axis=1)
    cell_id = np.cumsum(first) - 1
    zmin = z[first][cell_id]
    return pts[order][z <= zmin + band]


def without_boxes(points: np.ndarray, boxes: Sequence[Sequence[float]], margin: float) -> np.ndarray:
    """``points`` minus those inside any of ``boxes`` (grown by ``margin``)."""
    if len(points) == 0 or not boxes:
        return points
    keep = np.ones(len(points), dtype=bool)
    for box in boxes:
        keep &= ~points_in_box(points, box, margin)
    return points[keep]


def sunk_share(points: np.ndarray, box9: Sequence[float], plane: Plane, margin: float) -> Tuple[float, int]:
    """Share of the object's points (in the footprint, above the road) that a box on ``plane`` leaves under it.

    Returns ``(share, sunk_count)``. Points within ``margin`` of the plane are the road itself.
    """
    if len(points) == 0:
        return 0.0, 0
    near = crop_xy(points, box9, 0.5 * math.hypot(float(box9[3]), float(box9[4])) + 0.1)
    if len(near) == 0:
        return 0.0, 0
    u, v = local_uv(near, box9)
    foot = (np.abs(u) <= 0.5 * float(box9[3]) - 0.05) & (np.abs(v) <= 0.5 * float(box9[4]) - 0.05)
    p = near[foot]
    if len(p) == 0:
        return 0.0, 0
    rel = p[:, 2] - plane_z(plane, p[:, 0], p[:, 1])
    sunk = int(np.count_nonzero((rel < -margin) & (rel > -0.6)))
    above = int(np.count_nonzero((rel >= margin) & (rel <= float(box9[5]) + 0.3)))
    total = sunk + above
    return (sunk / total if total else 0.0), sunk


def place_on_plane(box9: Sequence[float], plane: Plane, tilt: bool = True, min_tilt_deg: float = 0.5) -> np.ndarray:
    """The box with its bottom centre on ``plane`` (same x, y) and, with ``tilt``, its pitch / roll along it.

    The box's up axis is ``R @ e_z = (sin p, -sin r cos p, cos r cos p)`` for ``R = Rx(r) Ry(p) Rz(yaw)``,
    so the plane normal ``n`` gives ``p = asin(n_x)`` and ``r = atan2(-n_y, n_z)``.
    """
    b = np.asarray(box9, dtype=np.float64).copy()
    foot = bottom_centre(b)
    n = plane_normal(plane)
    if not tilt or plane_slope_deg(plane) < min_tilt_deg:
        n = np.array([0.0, 0.0, 1.0])
    pitch = math.asin(float(np.clip(n[0], -1.0, 1.0)))
    roll = math.atan2(-float(n[1]), float(n[2]))
    bz = float(plane_z(plane, foot[0], foot[1]))
    centre = np.array([foot[0], foot[1], bz]) + n * (float(b[5]) / 2.0)
    b[0:3] = centre
    b[7] = pitch
    b[8] = roll
    return b


# --------------------------------------------------------------------------------------
# Per-frame values: GroundField, road plane under the ego vehicle, datum alignment
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DatumPlane:
    """Relative 3-DOF height/tilt adjustment ``dz(x, y)`` in global coordinates."""

    da: float
    db: float
    dc: float
    ox: float = 0.0
    oy: float = 0.0

    def at(self, x: Any, y: Any) -> Any:
        return self.da * (x - self.ox) + self.db * (y - self.oy) + self.dc

    def tilt_deg(self) -> float:
        return math.degrees(math.atan(math.hypot(self.da, self.db)))

    def __neg__(self) -> "DatumPlane":
        return DatumPlane(-self.da, -self.db, -self.dc, self.ox, self.oy)

    def __sub__(self, other: "DatumPlane") -> "DatumPlane":
        # Assumes both planes share the same origin (ox, oy); re-evaluate at (ox, oy) if different
        dc_other = float(other.at(self.ox, self.oy)) if (other.ox != self.ox or other.oy != self.oy) else other.dc
        return DatumPlane(self.da - other.da, self.db - other.db, self.dc - dc_other, self.ox, self.oy)


DatumShift = Union[float, DatumPlane]


def ground_field(cloud: FrameCloud, cfg: GroundConfig) -> GroundField:
    """Shared Patchwork/GroundGrid ground field for ``cloud``, cached on ``cloud.memo``."""
    key = f"ground_field:{cfg.field_cell_m}"
    if key not in cloud.memo:
        gf_cfg = GroundFieldConfig(
            cell_size_m=float(cfg.field_cell_m),
            local_plane_radius_m=float(cfg.field_plane_radius_m),
            local_plane_expand_m=float(cfg.field_plane_expand_m),
            local_plane_min_cells=int(cfg.field_plane_min_cells),
        )
        cloud.memo[key] = build_ground_field(cloud.points, gf_cfg)
    return cloud.memo[key]


def ego_plane(cloud: FrameCloud, cfg: GroundConfig) -> Optional[Plane]:
    """Road plane around the sensor (L5 fallback), fitted once per frame."""
    key = f"ego_plane:{cfg.ego_radius_m}:{cfg.field_cell_m}"
    if key not in cloud.memo:
        pts = cloud.points.astype(np.float64)
        r = np.hypot(pts[:, 0], pts[:, 1])
        near_mask = (r > 2.5) & (r < cfg.ego_radius_m)
        gf = ground_field(cloud, cfg)
        g_near = pts[near_mask & gf.ground_mask]
        plane: Optional[Plane] = None
        if len(g_near) >= 50:
            rough = lsq_plane(g_near)
            if rough is not None and plane_slope_deg(rough) <= cfg.max_slope_deg:
                inl = g_near[np.abs(g_near[:, 2] - plane_z(rough, g_near[:, 0], g_near[:, 1])) < 0.08]
                cand = lsq_plane(inl) if len(inl) >= 50 else rough
                if cand is not None and plane_slope_deg(cand) <= cfg.max_slope_deg:
                    plane = cand
        if plane is None:
            near = pts[near_mask]
            rough = fit_ground_plane(near, inlier_m=0.12)
            if rough is not None:
                inl = near[np.abs(near[:, 2] - plane_z(rough, near[:, 0], near[:, 1])) < 0.08]
                plane = lsq_plane(inl) if len(inl) >= 50 else rough
        cloud.memo[key] = plane
    return cloud.memo[key]


def road_cells(cloud: FrameCloud, cfg: GroundConfig, cell: float = 1.0, radius: float = 35.0) -> Dict[Tuple[int, int], float]:
    """Median global height of the road in 1 m cells around the sensor."""
    key = f"road_cells:{cell}:{radius}:{cfg.field_cell_m}"
    if key not in cloud.memo:
        cells: Dict[Tuple[int, int], float] = {}
        pts = cloud.points.astype(np.float64)
        r = np.hypot(pts[:, 0], pts[:, 1])
        in_r = (r > 2.5) & (r < radius)
        gf = ground_field(cloud, cfg)
        road = pts[in_r & gf.ground_mask]
        if len(road) < 15:
            plane = ego_plane(cloud, cfg)
            if plane is not None:
                sub = pts[in_r]
                road = sub[np.abs(sub[:, 2] - plane_z(plane, sub[:, 0], sub[:, 1])) < 0.15]
            else:
                road = np.zeros((0, 3), dtype=np.float64)
        if len(road):
            g = cloud.to_global(road)
            keys = np.floor(g[:, :2] / cell).astype(np.int64)
            order = np.lexsort((keys[:, 1], keys[:, 0]))
            keys, z = keys[order], g[order, 2]
            first = np.ones(len(z), dtype=bool)
            first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
            starts = np.flatnonzero(first)
            ends = np.append(starts[1:], len(z))
            for s0, e0 in zip(starts, ends):
                if e0 - s0 >= 4:
                    cells[(int(keys[s0, 0]), int(keys[s0, 1]))] = float(np.median(z[s0:e0]))
        cloud.memo[key] = cells
    return cloud.memo[key]


def vertical_offset(a: FrameCloud, b: FrameCloud, cfg: GroundConfig, min_cells: int = 15) -> Optional[float]:
    """Global height of the road seen from ``b`` minus the same road seen from ``a``; None without overlap."""
    ca, cb = road_cells(a, cfg), road_cells(b, cfg)
    common = [k for k in ca if k in cb]
    if len(common) < min_cells:
        return None
    return float(np.median([cb[k] - ca[k] for k in common]))


def _huber_irls_plane(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, delta: float = 0.04, iters: int = 3) -> Optional[Plane]:
    A = np.column_stack([dx, dy, np.ones(len(dx), dtype=np.float64)])
    w = np.ones(len(dx), dtype=np.float64)
    sol: Optional[np.ndarray] = None
    for _ in range(iters):
        sw = np.sqrt(w)
        try:
            sol, *_ = np.linalg.lstsq(A * sw[:, None], dz * sw, rcond=None)
        except np.linalg.LinAlgError:
            return None
        resid = np.abs(dz - (A @ sol))
        w = np.where(resid <= delta, 1.0, delta / np.maximum(1e-9, resid))
    if sol is None:
        return None
    return float(sol[0]), float(sol[1]), float(sol[2])


def vertical_plane_offset(
    a: FrameCloud,
    b: FrameCloud,
    cfg: GroundConfig,
    *,
    origin_xy: Optional[Tuple[float, float]] = None,
    min_cells: Optional[int] = None,
    max_tilt_deg: Optional[float] = None,
    cell: float = 1.0,
) -> Optional[DatumPlane]:
    """3-DOF relative global offset ``z_b(x, y) - z_a(x, y)`` over overlapping road cells."""
    ca, cb = road_cells(a, cfg, cell=cell), road_cells(b, cfg, cell=cell)
    common = [k for k in ca if k in cb]
    if len(common) < 15:
        return None
    ox, oy = (float(a.pose[0, 3]), float(a.pose[1, 3])) if origin_xy is None else (float(origin_xy[0]), float(origin_xy[1]))
    diffs = np.array([cb[k] - ca[k] for k in common], dtype=np.float64)
    med_dz = float(np.median(diffs))
    need_cells = cfg.datum_min_plane_cells if min_cells is None else int(min_cells)
    tilt_lim = cfg.datum_max_tilt_deg if max_tilt_deg is None else float(max_tilt_deg)
    if len(common) < need_cells:
        return DatumPlane(0.0, 0.0, med_dz, ox, oy)

    xy = (np.asarray(common, dtype=np.float64) + 0.5) * cell
    mx, my = float(np.mean(xy[:, 0])), float(np.mean(xy[:, 1]))
    dx, dy = xy[:, 0] - mx, xy[:, 1] - my
    cov = np.array([[float(np.mean(dx * dx)), float(np.mean(dx * dy))],
                    [float(np.mean(dx * dy)), float(np.mean(dy * dy))]], dtype=np.float64)
    if float(np.linalg.eigvalsh(cov)[0]) < 16.0:
        return DatumPlane(0.0, 0.0, med_dz, ox, oy)

    sol = _huber_irls_plane(dx, dy, diffs)
    if sol is None:
        return DatumPlane(0.0, 0.0, med_dz, ox, oy)
    da, db, dc_mean = sol
    tilt = math.degrees(math.atan(math.hypot(da, db)))
    if not (0.05 <= tilt <= tilt_lim):
        return DatumPlane(0.0, 0.0, med_dz, ox, oy)
    rms_const = float(np.sqrt(np.mean((diffs - med_dz) ** 2)))
    rms_plane = float(np.sqrt(np.mean((diffs - (da * dx + db * dy + dc_mean)) ** 2)))
    if rms_plane >= 0.92 * max(1e-6, rms_const):
        return DatumPlane(0.0, 0.0, med_dz, ox, oy)
    dc_origin = dc_mean + da * (ox - mx) + db * (oy - my)
    return DatumPlane(da, db, dc_origin, ox, oy)


def datum_corrections(clouds: Dict[int, FrameCloud], ref: int, cfg: Optional[GroundConfig] = None) -> Dict[int, float]:
    """Height to add to each frame's global z so it matches frame ``ref``'s; unreachable frames are left out.

    Offsets are measured between consecutive frames of ``clouds`` and chained outwards from ``ref``.
    """
    cfg = cfg or GroundConfig()
    frames = sorted(clouds)
    if ref not in clouds:
        return {}
    out = {ref: 0.0}
    i0 = frames.index(ref)
    for step in (1, -1):
        prev = ref
        i = i0 + step
        while 0 <= i < len(frames):
            f = frames[i]
            off = vertical_offset(clouds[prev], clouds[f], cfg)
            if off is None:
                break
            out[f] = out[prev] - off
            prev = f
            i += step
    return out


def datum_plane_corrections(
    clouds: Dict[int, FrameCloud],
    ref: int,
    cfg: Optional[GroundConfig] = None,
) -> Dict[int, DatumPlane]:
    """3-DOF global datum correction planes aligning each reachable frame to ``ref``."""
    cfg = cfg or GroundConfig()
    if ref not in clouds:
        return {}
    frames = sorted(clouds)
    ox, oy = float(clouds[ref].pose[0, 3]), float(clouds[ref].pose[1, 3])
    origin = (ox, oy)
    out: Dict[int, DatumPlane] = {ref: DatumPlane(0.0, 0.0, 0.0, ox, oy)}

    # Prefer direct comparison with ref (avoids chaining tilt error on short neighbour windows)
    for f in frames:
        if f == ref:
            continue
        off = vertical_plane_offset(clouds[ref], clouds[f], cfg, origin_xy=origin)
        if off is not None:
            out[f] = -off

    # Chain outwards for any frame that did not directly overlap ref
    i0 = frames.index(ref)
    for step in (1, -1):
        prev = ref
        i = i0 + step
        while 0 <= i < len(frames):
            f = frames[i]
            if f not in out and prev in out:
                off = vertical_plane_offset(clouds[prev], clouds[f], cfg, origin_xy=origin)
                if off is None:
                    break
                cand = out[prev] - off
                if cand.tilt_deg() > cfg.datum_max_chain_tilt_deg:
                    cand = DatumPlane(0.0, 0.0, float(out[prev].dc - off.at(ox, oy)), ox, oy)
                out[f] = cand
            if f in out:
                prev = f
            i += step
    return out


def move_points(src: FrameCloud, dst: FrameCloud, pts: np.ndarray, dz: DatumShift = 0.0) -> np.ndarray:
    """Points of frame ``src`` in the LiDAR frame of ``dst``, adjusted by ``dz`` in global height first."""
    g = src.to_global(pts)
    if isinstance(dz, DatumPlane):
        g[:, 2] += dz.at(g[:, 0], g[:, 1])
    else:
        g[:, 2] += float(dz)
    return dst.to_lidar(g)


# --------------------------------------------------------------------------------------
# Anchors
# --------------------------------------------------------------------------------------


@dataclass
class AnchorPlane:
    """The bottom face of an anchor box in the LiDAR frame of the frame being fitted."""

    client_id: int
    point: np.ndarray   # bottom centre
    normal: np.ndarray  # up axis of the box

    @classmethod
    def from_box9(cls, client_id: int, box9: Sequence[float]) -> "AnchorPlane":
        b = np.asarray(box9, dtype=np.float64)
        normal = box_rotation(b) @ np.array([0.0, 0.0, 1.0])
        return cls(client_id=int(client_id), point=bottom_centre(b), normal=normal)

    def plane(self) -> Plane:
        return plane_from_point_normal(self.point, self.normal)


def anchor_plane_for(xy: Sequence[float], anchors: Sequence[AnchorPlane], max_m: float) -> Optional[Tuple[Plane, str]]:
    """Ground at ``xy`` from anchors: along the line between the two anchors the box lies between, else
    the median of the anchors' planes. None when no anchor is within ``max_m``."""
    x, y = float(xy[0]), float(xy[1])
    near = [a for a in anchors if math.hypot(a.point[0] - x, a.point[1] - y) <= max_m]
    if not near:
        return None
    best: Optional[Tuple[float, AnchorPlane, AnchorPlane]] = None
    for i in range(len(near)):
        for j in range(i + 1, len(near)):
            p1, p2 = near[i].point, near[j].point
            seg = p2[:2] - p1[:2]
            length = float(np.linalg.norm(seg))
            if length < 2.0:
                continue
            t = float(np.dot([x - p1[0], y - p1[1]], seg) / (length * length))
            lateral = abs(float(seg[0] * (y - p1[1]) - seg[1] * (x - p1[0]))) / length
            if 0.0 <= t <= 1.0 and lateral <= max(3.0, 0.5 * length):
                if best is None or lateral < best[0]:
                    best = (lateral, near[i], near[j])
    if best is not None:
        _lat, a1, a2 = best
        along = a2.point - a1.point
        mean_n = a1.normal + a2.normal
        mean_n /= np.linalg.norm(mean_n)
        across = np.array([-along[1], along[0], 0.0])
        across[2] = -(mean_n[0] * across[0] + mean_n[1] * across[1]) / mean_n[2]
        normal = np.cross(along, across)
        return plane_from_point_normal(a1.point, normal), f"between anchors #{a1.client_id} and #{a2.client_id}"
    heights = [plane_z(a.plane(), x, y) for a in near]
    mid = near[int(np.argsort(heights)[len(heights) // 2])]
    mean_n = np.sum([a.normal for a in near], axis=0)
    point = np.array([x, y, float(np.median(heights))])
    detail = f"anchor #{mid.client_id}" if len(near) == 1 else f"median of {len(near)} anchors"
    return plane_from_point_normal(point, mean_n), detail


# --------------------------------------------------------------------------------------
# Candidates per source
# --------------------------------------------------------------------------------------


@dataclass
class GroundCandidate:
    source: str
    plane: Plane
    n_points: int = 0
    rms: float = 0.0
    sides: int = 0
    detail: str = ""


def _count_sides(inliers: np.ndarray, box9: Sequence[float], hl: float, hw: float) -> int:
    if len(inliers) == 0:
        return 0
    u, v = local_uv(inliers, box9)
    need = max(3, int(0.05 * len(inliers)))
    sides = [u > hl, u < -hl, v > hw, v < -hw]
    return sum(1 for side in sides if int(side.sum()) >= need)


def column_points(points: np.ndarray, box9: Sequence[float], window: float) -> np.ndarray:
    """Points over the box's footprint (shrunk by 5 cm) within ``window`` of its bottom: the road seen under
    the object, its wheels and feet, its body."""
    b = np.asarray(box9, dtype=np.float64)
    near = crop_xy(points, b, 0.5 * math.hypot(b[3], b[4]) + 0.1)
    if len(near) == 0:
        return near
    u, v = local_uv(near, b)
    bottom = float(bottom_centre(b)[2])
    return near[(np.abs(u) <= 0.5 * b[3] - 0.05) & (np.abs(v) <= 0.5 * b[4] - 0.05)
                & (np.abs(near[:, 2] - bottom) <= window)]


def lowest_above(column: np.ndarray, plane: Plane) -> Optional[float]:
    """Height above ``plane`` of the lowest column points (3rd lowest, so a stray point does not count)."""
    if len(column) < 3:
        return None
    rel = column[:, 2] - plane_z(plane, column[:, 0], column[:, 1])
    return float(np.partition(rel, 2)[2])


def road_levels(low: np.ndarray, cfg: GroundConfig, ref_normal: Optional[np.ndarray]) -> List[Tuple[Plane, np.ndarray]]:
    """Up to ``max_layers`` planes found one after the other in ``low`` (each with its inlier mask)."""
    levels: List[Tuple[Plane, np.ndarray]] = []
    remaining = np.ones(len(low), dtype=bool)
    for i in range(cfg.max_layers):
        idx = np.flatnonzero(remaining)
        if len(idx) < cfg.min_points:
            break
        fit = ransac_plane(low[idx], cfg.inlier_m, cfg.level_dev_deg, cfg.ransac_iterations, seed=i, ref_normal=ref_normal)
        if fit is None:
            break
        plane, sub = fit
        if int(sub.sum()) < cfg.min_points:
            break
        mask = np.zeros(len(low), dtype=bool)
        mask[idx[sub]] = True
        levels.append((plane, mask))
        remaining &= ~mask
    return levels


def pick_level(
    levels: List[Tuple[Plane, np.ndarray]], column: np.ndarray, cfg: GroundConfig,
) -> Tuple[Optional[Tuple[Plane, np.ndarray]], str]:
    """The level the object stands on.

    Without points over the footprint: the level with most points. Otherwise only levels the object's lowest
    points are not below count; of those, the ones the object touches (lowest points at most ``touch_m``
    above) come first, and the level with most points wins.
    """
    if len(column) < 3:
        return levels[0], ""
    above = [lowest_above(column, plane) for plane, _mask in levels]
    under = [i for i, h in enumerate(above) if h is not None and h >= -cfg.column_tol_m]
    if not under:
        return None, "the road around the box is above the object's lowest points"
    touching = [i for i in under if above[i] <= cfg.touch_m]
    pool = touching or under
    best = max(pool, key=lambda i: int(levels[i][1].sum()))
    return levels[best], ""


def kerb_plane(
    low: np.ndarray, near: np.ndarray, box9: Sequence[float], road: Plane, cfg: GroundConfig,
) -> Optional[Tuple[Plane, str]]:
    """3b: a vehicle with the wheels of one side on the road and the other on a kerb or pavement.

    For each long side: the ground just outside it (median of the ring's lowest layer there) and the wheel
    contact (2nd lowest point of the wheel strip inside the footprint). A side whose contact is not within
    ``kerb_fit_m`` of the ground beside it gives no answer (wheels hidden, body sill, or the kerb edge beside the
    car rather than under it). When both sides answer and stand ``kerb_min_m``..``kerb_max_m`` apart, the box
    gets the plane through both wheel lines: ``road``'s slope along the heading, a roll across the width.
    Heights are compared after removing the slope along the heading only, so a road level fitted slanted across
    a kerb does not bias them.
    """
    b = np.asarray(box9, dtype=np.float64)
    if b[4] < cfg.kerb_min_width_m or len(near) == 0 or len(low) == 0:
        return None
    foot = bottom_centre(b)[:2]
    ref = b.copy()
    ref[:2] = foot
    c, s = math.cos(b[6]), math.sin(b[6])
    e_u, e_v = np.array([c, s]), np.array([-s, c])
    grad_u = float(np.dot(road[:2], e_u))
    column = column_points(near, b, cfg.z_window_m)
    cu, cv = local_uv(column, ref)
    ccz = column[:, 2] - grad_u * cu
    lu, lv = local_uv(low, ref)
    lz = low[:, 2] - grad_u * lu
    hw = 0.5 * b[4]
    heights = []
    for side in (1.0, -1.0):
        strip = ccz[side * cv >= hw - cfg.kerb_strip_m]
        beside = lz[(np.abs(lu) <= 0.5 * b[3]) & (side * lv >= hw + cfg.ring_gap_m)
                    & (side * lv <= hw + cfg.ring_gap_m + cfg.kerb_beside_m)]
        if len(strip) < 3 or len(beside) < cfg.kerb_min_points:
            return None
        ground_z = float(np.median(beside))
        contact = float(np.partition(strip, 1)[1])
        if abs(contact - ground_z) > cfg.kerb_fit_m:
            return None
        heights.append(ground_z)
    step = heights[0] - heights[1]
    if not cfg.kerb_min_m <= abs(step) <= cfg.kerb_max_m:
        return None
    off = hw - 0.5 * cfg.kerb_strip_m - 0.05          # the wheel lines: the middle of each strip
    grad = grad_u * e_u + (step / (2.0 * off)) * e_v
    z_mid = 0.5 * (heights[0] + heights[1])
    plane = (float(grad[0]), float(grad[1]), float(z_mid - grad @ foot))
    side_name = "left" if step > 0 else "right"
    return plane, f"kerb: {side_name} wheels {abs(step) * 100:.0f} cm up"


def ring_candidate(
    points: np.ndarray,
    box9: Sequence[float],
    cfg: GroundConfig,
    source: str,
    ref_normal: Optional[np.ndarray] = None,
    gf: Optional[GroundField] = None,
) -> Tuple[Optional[GroundCandidate], str]:
    """L1 / L2: road plane in a ring around the footprint.

    The lowest points of each 0.5 m cell are kept (what stands on the road is dropped), then up to three
    levels are fitted (road, kerb, pavement), each within ``level_dev_deg`` of ``ref_normal`` (the road under
    the ego vehicle). :func:`pick_level` chooses the one under the object.
    """
    b = np.asarray(box9, dtype=np.float64)
    hl = 0.5 * b[3] + cfg.ring_gap_m
    hw = 0.5 * b[4] + cfg.ring_gap_m
    near = crop_xy(points, b, math.hypot(hl, hw) + cfg.ring_m * 1.5)
    if len(near) == 0:
        return None, "no points around the box"
    bottom = float(bottom_centre(b)[2])
    u, v = local_uv(near, b)
    outer = (np.abs(u) <= hl + cfg.ring_m) & (np.abs(v) <= hw + cfg.ring_m)
    inner = (np.abs(u) <= hl) & (np.abs(v) <= hw)
    ring = near[outer & ~inner & (np.abs(near[:, 2] - bottom) <= cfg.z_window_m)].astype(np.float64)
    if gf is not None and len(ring) > 0:
        gz = gf.ground_z_batch(ring[:, :2])
        # Drop deep sub-ground reflection noise when the field is confident; keep curbs/pavements above
        ring = ring[ring[:, 2] >= gz - 0.60]
    if len(ring) < cfg.min_points:
        return None, f"{len(ring)} points around the box"
    low = lowest_layer(ring, cfg.layer_cell_m, cfg.layer_band_m)
    levels = road_levels(low, cfg, ref_normal)
    if not levels:
        return None, "no flat road around the box"
    chosen, why = pick_level(levels, column_points(near, b, cfg.z_window_m), cfg)
    if chosen is None:
        return None, why
    plane, mask = chosen
    inliers = low[mask]
    resid = inliers[:, 2] - plane_z(plane, inliers[:, 0], inliers[:, 1])
    rms = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else 0.0
    sides = _count_sides(inliers, b, hl, hw)
    cand = GroundCandidate(source, plane, n_points=len(inliers), rms=rms, sides=sides)
    if sides < cfg.min_sides:
        return None, f"road seen on {sides} side(s) of the box"
    if plane_slope_deg(plane) > cfg.max_slope_deg:
        return None, f"road slope {plane_slope_deg(plane):.0f}°"
    if rms > cfg.max_rms_m:
        return None, f"road too uneven (RMS {rms * 100:.0f} cm)"
    kerb = kerb_plane(low, near, b, plane, cfg)
    if kerb is not None:
        cand.plane, cand.detail = kerb
    return cand, ""


def partial_ring_candidate(
    points: np.ndarray,
    box9: Sequence[float],
    cfg: GroundConfig,
    source: str,
    slope_plane: Plane,
    gf: Optional[GroundField] = None,
) -> Tuple[Optional[GroundCandidate], str]:
    """L1b / L2b: road seen on only 1-2 sides of the box, borrowing slope ``(a, b)`` from ``slope_plane``."""
    b = np.asarray(box9, dtype=np.float64)
    hl = 0.5 * b[3] + cfg.ring_gap_m
    hw = 0.5 * b[4] + cfg.ring_gap_m
    near = crop_xy(points, b, math.hypot(hl, hw) + cfg.ring_m * 1.5)
    if len(near) == 0:
        return None, "no points around the box"
    bottom = float(bottom_centre(b)[2])
    u, v = local_uv(near, b)
    outer = (np.abs(u) <= hl + cfg.ring_m) & (np.abs(v) <= hw + cfg.ring_m)
    inner = (np.abs(u) <= hl) & (np.abs(v) <= hw)
    ring = near[outer & ~inner & (np.abs(near[:, 2] - bottom) <= cfg.z_window_m)].astype(np.float64)
    if gf is not None and len(ring) > 0:
        gz = gf.ground_z_batch(ring[:, :2])
        ring = ring[ring[:, 2] >= gz - 0.50]
    if len(ring) < cfg.partial_min_points:
        return None, f"{len(ring)} points around the box"

    low = lowest_layer(ring, cfg.layer_cell_m, cfg.layer_band_m)
    if len(low) < cfg.partial_min_points:
        return None, f"{len(low)} low points around the box"

    a, b_slope, _ = slope_plane
    rz = low[:, 2] - (a * low[:, 0] + b_slope * low[:, 1])
    levels: List[Tuple[Plane, np.ndarray]] = []
    remaining = np.ones(len(low), dtype=bool)
    for _ in range(cfg.max_layers):
        idx = np.flatnonzero(remaining)
        if len(idx) < cfg.partial_min_points:
            break
        vals = rz[idx]
        s_vals = np.sort(vals)
        right = np.searchsorted(s_vals, s_vals + 2.0 * cfg.inlier_m, side="right")
        counts = right - np.arange(len(s_vals))
        best_i = int(np.argmax(counts))
        if int(counts[best_i]) < cfg.partial_min_points:
            break
        c0 = float(np.median(s_vals[best_i:right[best_i]]))
        sub = np.abs(vals - c0) <= cfg.inlier_m
        if int(np.count_nonzero(sub)) < cfg.partial_min_points:
            break
        c_med = float(np.median(vals[sub]))
        mask = np.zeros(len(low), dtype=bool)
        mask[idx[sub]] = True
        levels.append(((float(a), float(b_slope), c_med), mask))
        remaining &= ~mask

    if not levels:
        return None, "no flat partial road around the box"

    column = column_points(near, b, cfg.z_window_m)
    chosen, why = pick_level(levels, column, cfg)
    if chosen is None:
        return None, why

    plane, mask = chosen
    inliers = low[mask]
    resid = inliers[:, 2] - plane_z(plane, inliers[:, 0], inliers[:, 1])
    rms = float(np.sqrt(np.mean(resid ** 2))) if len(resid) else 0.0
    sides = _count_sides(inliers, b, hl, hw)
    if sides < 1:
        return None, "partial road has too few points on any side"
    if rms > cfg.partial_max_rms_m:
        return None, f"partial road too uneven (RMS {rms * 100:.0f} cm)"
    if len(column) < 3 and gf is not None and gf.confidence(float(b[0]), float(b[1])) >= 0.08:
        gap = abs(plane_z(plane, float(b[0]), float(b[1])) - gf.ground_z(float(b[0]), float(b[1])))
        if gap > cfg.partial_max_field_gap_m:
            return None, f"partial road {gap:.2f} m off ground field"

    detail = f"locked slope ({sides} side{'s' if sides != 1 else ''})"
    cand = GroundCandidate(source, plane, n_points=len(inliers), rms=rms, sides=sides, detail=detail)
    if sides == 2:
        kerb = kerb_plane(low, near, b, plane, cfg)
        if kerb is not None:
            cand.plane, cand.detail = kerb
    return cand, ""


def field_candidate(
    box9: Sequence[float],
    gf: GroundField,
    ego: Optional[Plane],
    cfg: GroundConfig,
) -> Tuple[Optional[GroundCandidate], str]:
    """L4: local plane fitted from the frame's GroundField around the box."""
    b = np.asarray(box9, dtype=np.float64)
    res = gf.local_plane(
        float(b[0]),
        float(b[1]),
        radius_m=cfg.field_plane_radius_m,
        expand_m=cfg.field_plane_expand_m,
        min_cells=cfg.field_plane_min_cells,
        ref_plane=ego,
        exclude_box=b,
    )
    if res is None:
        return None, "no ground field cells nearby"
    plane, rms, n_cells, conf = res
    if conf < cfg.field_min_conf:
        return None, f"ground field confidence {conf:.2f} too low"
    if plane_slope_deg(plane) > cfg.max_slope_deg:
        return None, f"road slope {plane_slope_deg(plane):.0f}°"
    return (
        GroundCandidate(
            "L4",
            plane,
            n_points=n_cells,
            rms=rms,
            detail=f"ground field ({n_cells} cells, conf {conf:.2f})",
        ),
        "",
    )


def grid_candidate(
    points: np.ndarray, box9: Sequence[float], cfg: GroundConfig, ego: Optional[Plane],
) -> Tuple[Optional[GroundCandidate], str]:
    """L5: plane through the lowest points of grid cells around the box (not under it).

    The plane tilts at most ``level_dev_deg`` from the road under the ego vehicle and, at the box, stays within
    ``grid_band_m`` of it: far from the sensor the lowest points of a cell are often a wall or a car.
    """
    b = np.asarray(box9, dtype=np.float64)
    near = crop_xy(points, b, cfg.grid_radius_m).astype(np.float64)
    if len(near):
        u, v = local_uv(near, b)
        near = near[(np.abs(u) > 0.5 * b[3] + 0.3) | (np.abs(v) > 0.5 * b[4] + 0.3)]
    if ego is not None and len(near):
        near = near[np.abs(near[:, 2] - plane_z(ego, near[:, 0], near[:, 1])) <= cfg.grid_band_m + 0.5]
    if len(near) == 0:
        return None, "no points around the box"
    keys = np.floor(near[:, :2] / cfg.grid_cell_m).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    keys, pts = keys[order], near[order]
    first = np.ones(len(pts), dtype=bool)
    first[1:] = np.any(keys[1:] != keys[:-1], axis=1)
    starts = np.flatnonzero(first)
    ends = np.append(starts[1:], len(pts))
    lows = []
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 3:
            continue
        cell = pts[s0:e0]
        z = float(np.percentile(cell[:, 2], 5))
        lows.append([float(cell[:, 0].mean()), float(cell[:, 1].mean()), z])
    if len(lows) < cfg.grid_min_cells:
        return None, f"{len(lows)} grid cell(s) with points"
    low_pts = np.asarray(lows)
    ref = plane_normal(ego) if ego is not None else None
    fit = ransac_plane(low_pts, 0.15, cfg.level_dev_deg, cfg.ransac_iterations, ref_normal=ref)
    if fit is None:
        return None, "no flat area around the box"
    plane, mask = fit
    if int(mask.sum()) < cfg.grid_min_cells:
        return None, f"{int(mask.sum())} grid cell(s) agree"
    if ego is not None:
        gap = abs(float(plane_z(plane, b[0], b[1]) - plane_z(ego, b[0], b[1])))
        if gap > cfg.grid_band_m:
            return None, f"the lowest points are {gap:.1f} m off the road plane"
    resid = low_pts[mask, 2] - plane_z(plane, low_pts[mask, 0], low_pts[mask, 1])
    return GroundCandidate("L5", plane, n_points=int(mask.sum()), rms=float(np.sqrt(np.mean(resid ** 2)))), ""


# --------------------------------------------------------------------------------------
# Fit ground
# --------------------------------------------------------------------------------------

Neighbours = Callable[[], Sequence[Tuple[FrameCloud, DatumShift]]]


@dataclass
class GroundResult:
    box9: Optional[np.ndarray]           # None when no source passed
    source: Optional[str] = None
    plane: Optional[Plane] = None
    detail: str = ""
    dz: float = 0.0                      # change of the bottom centre's height
    n_points: int = 0
    rms: float = 0.0
    sunk_share: float = 0.0
    tried: List[Tuple[str, str]] = field(default_factory=list)  # (source, why it was not used)

    @property
    def pitch(self) -> float:
        return float(self.box9[7]) if self.box9 is not None else 0.0

    @property
    def roll(self) -> float:
        return float(self.box9[8]) if self.box9 is not None else 0.0

    def why_not(self) -> str:
        return "; ".join(f"{src}: {why}" for src, why in self.tried)


def _neighbour_ring_points(
    cloud: FrameCloud, box9: Sequence[float], neighbours: Sequence[Tuple[FrameCloud, DatumShift]], radius: float,
) -> np.ndarray:
    """Points of the neighbouring frames near the box, in this frame's coordinates, heights corrected."""
    centre_g = cloud.to_global(np.asarray([box9[:3]], dtype=np.float64))
    parts = []
    for other, dz in neighbours:
        dz_c = float(dz.at(centre_g[0, 0], centre_g[0, 1])) if isinstance(dz, DatumPlane) else float(dz)
        c_other = other.to_lidar(centre_g - [0.0, 0.0, dz_c])[0]
        pts = crop_xy(other.points, c_other, radius)
        if len(pts):
            parts.append(move_points(other, cloud, pts, dz))
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def fit_ground(
    box9: Sequence[float],
    cloud: FrameCloud,
    *,
    neighbours: Optional[Neighbours] = None,
    anchors: Sequence[AnchorPlane] = (),
    cfg: Optional[GroundConfig] = None,
    force: Optional[str] = None,
    tilt: bool = True,
    exclude: Sequence[Sequence[float]] = (),
) -> GroundResult:
    """Fit the ground under one box. ``neighbours`` is called only when L2/L2b is reached (it loads frames).

    ``exclude`` are the boxes of the other objects on the frame: their points are neither road nor this
    object. With ``force`` only that source is tried, and a failed check is reported instead of falling back.
    """
    cfg = cfg or GroundConfig()
    b = np.asarray(box9, dtype=np.float64)
    reach = max(cfg.grid_radius_m, math.hypot(0.5 * b[3], 0.5 * b[4]) + cfg.ring_m * 2.0) + 1.0
    pts = crop_xy(cloud.points, b, reach).astype(np.float64)
    nearby = [o for o in exclude if math.hypot(float(o[0]) - b[0], float(o[1]) - b[1]) <= reach + 8.0]
    pts = without_boxes(pts, nearby, cfg.exclude_margin_m)
    gf = ground_field(cloud, cfg)
    ego = ego_plane(cloud, cfg)
    ref = plane_normal(ego) if ego is not None else None
    tried: List[Tuple[str, str]] = []
    order = (force,) if force else SOURCES
    old_bottom = float(bottom_centre(b)[2])

    merged_cache: Dict[str, Any] = {}

    def _get_merged() -> Tuple[Optional[np.ndarray], int, str]:
        if "val" not in merged_cache:
            extra = neighbours() if neighbours is not None else []
            if not extra:
                merged_cache["val"] = (None, 0, "no neighbouring frame")
            else:
                radius = math.hypot(0.5 * b[3], 0.5 * b[4]) + cfg.ring_gap_m + cfg.ring_m * 1.5
                others = without_boxes(_neighbour_ring_points(cloud, b, extra, radius), nearby, cfg.exclude_margin_m)
                merged_cache["val"] = (np.concatenate([crop_xy(pts, b, radius), others]), len(extra), "")
        return merged_cache["val"]

    slope_cache: Dict[str, Optional[Plane]] = {}

    def _get_slope_plane() -> Optional[Plane]:
        if "val" not in slope_cache:
            f_res = gf.local_plane(
                float(b[0]),
                float(b[1]),
                radius_m=cfg.field_plane_radius_m,
                expand_m=cfg.field_plane_expand_m,
                min_cells=cfg.field_plane_min_cells,
                ref_plane=ego,
                exclude_box=b,
            )
            slope_cache["val"] = f_res[0] if (f_res is not None and f_res[3] >= cfg.field_min_conf) else ego
        return slope_cache["val"]

    for source in order:
        cand: Optional[GroundCandidate] = None
        why = ""
        if source == "L1":
            cand, why = ring_candidate(pts, b, cfg, "L1", ref, gf=gf)
        elif source == "L2":
            merged, n_extra, m_why = _get_merged()
            if merged is None:
                why = m_why
            else:
                cand, why = ring_candidate(merged, b, cfg, "L2", ref, gf=gf)
                if cand is not None:
                    cand.detail = "; ".join(d for d in (f"{n_extra + 1} frames", cand.detail) if d)
        elif source == "L3":
            found = anchor_plane_for(bottom_centre(b), anchors, cfg.anchor_max_m) if anchors else None
            if found is None:
                why = "no ground anchor nearby" if anchors else "no ground anchor"
            else:
                cand = GroundCandidate("L3", found[0], detail=found[1])
        elif source == "L1b":
            sp = _get_slope_plane()
            if sp is None:
                why = "no reference slope plane"
            else:
                cand, why = partial_ring_candidate(pts, b, cfg, "L1b", sp, gf=gf)
        elif source == "L2b":
            sp = _get_slope_plane()
            if sp is None:
                why = "no reference slope plane"
            else:
                merged, n_extra, m_why = _get_merged()
                if merged is None:
                    why = m_why
                else:
                    cand, why = partial_ring_candidate(merged, b, cfg, "L2b", sp, gf=gf)
                    if cand is not None:
                        cand.detail = "; ".join(d for d in (f"{n_extra + 1} frames", cand.detail) if d)
        elif source == "L4":
            cand, why = field_candidate(b, gf, ego, cfg)
        elif source == "L5":
            dist = math.hypot(b[0], b[1])
            if ego is not None and dist <= cfg.ego_max_m:
                cand = GroundCandidate("L5", ego)
            else:
                cand, why = grid_candidate(pts, b, cfg, ego)
                if cand is not None:
                    cand.source = "L5"
        else:
            raise ValueError(f"Unknown ground source '{source}'.")
        if cand is None and source == "L5" and not force and ego is not None:
            # Last resort: the road plane under the ego vehicle, however far the box is.
            tried.append((source, why))
            source, why = "L5", ""
            cand = GroundCandidate("L5", ego, detail=f"extended {math.hypot(b[0], b[1]):.0f} m")
        if cand is None:
            tried.append((source, why))
            continue
        margin = max(0.06, 2.0 * cand.rms)
        share, sunk = sunk_share(pts, b, cand.plane, margin)
        if share > cfg.max_sunk_share and sunk >= 3 and not force:
            tried.append((source, f"{share:.0%} of the object's points would be under the bottom"))
            continue
        new = place_on_plane(b, cand.plane, tilt=tilt, min_tilt_deg=cfg.min_tilt_deg)
        detail = cand.detail
        if force and share > cfg.max_sunk_share and sunk >= 3:
            detail = (detail + "; " if detail else "") + f"{share:.0%} of the object's points under the bottom"
        return GroundResult(
            box9=new,
            source=source,
            plane=cand.plane,
            detail=detail,
            dz=float(bottom_centre(new)[2]) - old_bottom,
            n_points=cand.n_points,
            rms=cand.rms,
            sunk_share=share,
            tried=tried,
        )
    return GroundResult(box9=None, tried=tried)
