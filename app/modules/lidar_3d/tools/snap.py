"""Snap a box onto the points of its object (docs/BAO_CAO_HE_THONG.md, section 5.2).

1. Points near the box, minus the road (:mod:`ground`), points too high for the class, and points of the
   other objects on the frame.
2. Grow a region from the box over a bird's-eye grid (0.15 m cells, gaps of one cell are crossed). Growth
   goes outwards from the box centre and stops when no cell is left, at a wider gap (cars parked nose to
   tail), or when the region would be wider or longer than the class allows (the far part is cut).
3. Heading by L-Shape fitting (``pose_frustum``), taken modulo 90° nearest to the box's current heading, so
   the annotator's choice of front and of length vs width stands.
4. Size: kept (**Snap this frame**) or measured on the sides the sensor sees and clamped to the class
   (**Snap + measure size**). The box is placed against the faces the sensor sees, like the auto label
   refiner's ``_reanchor_xy``, then put on the ground with :func:`ground.fit_ground`.

No cluster: the box is left as it is (``guessed (no cluster)``).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.tools import limits
from app.modules.lidar_3d.tools.boxes import points_in_box
from app.modules.lidar_3d.tools.ground import (
    GroundConfig,
    GroundResult,
    Neighbours,
    crop_xy,
    ego_plane,
    fit_ground,
    local_uv,
    place_on_plane,
    plane_z,
    without_boxes,
)
from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud

# Classes whose heading the points cannot tell (round or tiny): their yaw is never changed.
NO_HEADING_CLASSES = frozenset({"pedestrian", "traffic_cone"})
# Points needed before L-Shape may change the heading, by class family.
HEADING_MIN_POINTS = {"vehicle": 15, "two_wheeler": 30, "other": 25}
# Points at which the point term of the quality saturates.
QUALITY_POINT_CAP = {"vehicle": 300, "two_wheeler": 80, "pedestrian": 60, "other": 40}
N_DIRECTIONS = 16
VEHICLES = frozenset({"car", "truck", "bus", "trailer", "construction_vehicle"})
TWO_WHEELERS = frozenset({"bicycle", "motorcycle", "two_wheels"})  # two_wheels: the guideline's class


def family(cls: Optional[str]) -> str:
    if cls in VEHICLES:
        return "vehicle"
    if cls in TWO_WHEELERS:
        return "two_wheeler"
    if cls == "pedestrian":
        return "pedestrian"
    return "other"


@dataclass
class SnapConfig:
    cell_m: float = 0.15            # bird's-eye grid of the region growing
    link_cells: int = 2             # cells reached from a cell: gaps of up to (link_cells - 1) cells are crossed
    search_m: float = 1.5           # look this far past the box (and the class's largest size) for points
    road_clear_m: float = 0.15      # points this close to the road are road
    size_slack: float = 0.10        # growth stops past the class's max size + this share
    unknown_class_scale: float = 1.4  # no class limits: grow up to this times the current size
    min_cluster_points: int = 5
    max_yaw_change_deg: float = 20.0
    seed_radius_m: float = 1.0      # no point in the box: start from points this close to its centre
    # The object is near the box: growth stays within the footprint grown by margin_m + margin_share * size.
    margin_m: float = 0.6
    margin_share: float = 0.15
    # Snap + measure: a side is measured only when the points span this share of the box's current size;
    # shorter, it is probably hidden in part and the current size stays.
    measure_min_share: float = 0.8
    # The box moves to centre its points along an axis only when they span this share of its size.
    centre_min_share: float = 0.9
    # Snap + measure: a face is the points within this distance of it; fewer points than this: not measured.
    face_band_m: float = 0.3
    measure_min_points: int = 10
    # Snap + measure: the roof is the top of the points with no vertical gap wider than this below it.
    height_gap_m: float = 0.4
    # A doubtful cluster (cut by the size limit, heading far from L-Shape's, or longer than the box) holds
    # points of something else: the box then moves at most this much along an axis.
    doubtful_move_m: float = 0.4
    # Paper B1 ("variance" | "min_occlusion") & Paper B2 WYSIWYG free-space ray penalty (0.0 = off)
    yaw_criterion: str = "min_occlusion"
    free_space_weight: float = 0.35


@dataclass
class Cluster:
    points: np.ndarray                      # (N, 3)
    cut: bool = False                       # growth stopped by the size limit
    extent_u: Tuple[float, float] = (0.0, 0.0)
    extent_v: Tuple[float, float] = (0.0, 0.0)
    top: float = 0.0


@dataclass
class SnapResult:
    box9: Optional[np.ndarray]              # None: no cluster, box unchanged
    cluster: Optional[Cluster] = None
    yaw_source: str = "kept"                # "l-shape" or "kept"
    length_seen: bool = False
    width_seen: bool = False
    clamped: List[str] = field(default_factory=list)  # dimensions clamped to the class
    measured: List[str] = field(default_factory=list)  # Snap + measure: dimensions read from the points
    ground: Optional[GroundResult] = None
    quality: float = 0.0
    notes: List[str] = field(default_factory=list)

    @property
    def note(self) -> str:
        return ", ".join(self.notes)


def _class_ranges(label: str, box9: Sequence[float], cfg: SnapConfig) -> Tuple[Optional[str], np.ndarray]:
    """Class and ``[[lmin, lmax], [wmin, wmax], [hmin, hmax]]``; without a class, around the current size."""
    cls = limits.class_for_label(label)
    rng = limits.class_limits(cls)
    if rng is not None:
        return cls, np.asarray(rng, dtype=np.float64)
    size = np.asarray(box9[3:6], dtype=np.float64)
    return cls, np.column_stack([size / cfg.unknown_class_scale, size * cfg.unknown_class_scale])


def _road_plane(box9: np.ndarray, cloud: FrameCloud, ground_res: Optional[GroundResult], gcfg: GroundConfig):
    if ground_res is not None and ground_res.plane is not None:
        return ground_res.plane
    ego = ego_plane(cloud, gcfg)
    if ego is not None:
        return ego
    bottom = float(box9[2] - box9[5] / 2.0)
    return (0.0, 0.0, bottom)


def grow_cluster(
    pts: np.ndarray, box9: np.ndarray, max_extent: float, max_width: float, cfg: SnapConfig,
) -> Optional[Cluster]:
    """Region growing over occupied bird's-eye cells, best-first from the box centre."""
    if len(pts) == 0:
        return None
    pu, pv = local_uv(pts, box9)
    allowed = (np.abs(pu) <= 0.5 * box9[3] * (1 + 2 * cfg.margin_share) + cfg.margin_m) & (
        np.abs(pv) <= 0.5 * box9[4] * (1 + 2 * cfg.margin_share) + cfg.margin_m)
    pts = pts[allowed]
    if len(pts) == 0:
        return None
    keys = np.floor(pts[:, :2] / cfg.cell_m).astype(np.int64)
    cells: Dict[Tuple[int, int], List[int]] = {}
    for i, (kx, ky) in enumerate(keys.tolist()):
        cells.setdefault((kx, ky), []).append(i)
    centre = np.asarray(box9[:2], dtype=np.float64)

    def cell_centre(k: Tuple[int, int]) -> np.ndarray:
        return (np.asarray(k, dtype=np.float64) + 0.5) * cfg.cell_m

    # Seeds: cells inside the footprint; else the occupied cells nearest the centre.
    cc = {k: cell_centre(k) for k in cells}
    u, v = local_uv(np.array(list(cc.values())), box9)
    keys_list = list(cc.keys())
    inside = [k for k, uu, vv in zip(keys_list, u, v) if abs(uu) <= 0.5 * box9[3] and abs(vv) <= 0.5 * box9[4]]
    if not inside:
        d = [float(np.linalg.norm(cc[k] - centre)) for k in keys_list]
        nearest = [k for k, dd in zip(keys_list, d) if dd <= cfg.seed_radius_m]
        if not nearest:
            return None
        inside = [min(nearest, key=lambda k: float(np.linalg.norm(cc[k] - centre)))]

    # Extents along 16 directions bound the region: the largest is the diagonal, the smallest the width.
    dirs = np.array([[math.cos(a), math.sin(a)] for a in np.arange(N_DIRECTIONS) * math.pi / N_DIRECTIONS])
    lo = np.full(N_DIRECTIONS, np.inf)
    hi = np.full(N_DIRECTIONS, -np.inf)
    chosen: List[Tuple[int, int]] = []
    seen = set()
    heap: List[Tuple[float, Tuple[int, int]]] = []
    for k in inside:
        heapq.heappush(heap, (float(np.linalg.norm(cc[k] - centre)), k))
        seen.add(k)
    cut = False
    reach = range(-cfg.link_cells, cfg.link_cells + 1)
    while heap:
        _d, k = heapq.heappop(heap)
        corners = cc[k] + np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]) * cfg.cell_m
        proj = corners @ dirs.T
        new_lo = np.minimum(lo, proj.min(axis=0))
        new_hi = np.maximum(hi, proj.max(axis=0))
        ext = new_hi - new_lo
        if chosen and (ext.max() > max_extent or ext.min() > max_width):
            cut = True
            continue
        lo, hi = new_lo, new_hi
        chosen.append(k)
        for dx in reach:
            for dy in reach:
                nb = (k[0] + dx, k[1] + dy)
                if nb in cells and nb not in seen:
                    seen.add(nb)
                    heapq.heappush(heap, (float(np.linalg.norm(cc[nb] - centre)), nb))
    idx = [i for k in chosen for i in cells[k]]
    return Cluster(points=pts[idx], cut=cut)


def _lshape_cost(xy: np.ndarray, theta: float) -> float:
    """The variance criterion of ``LShapeBoxFitter``: spread of each point's distance to the nearer of the
    two sides of the L closest to the sensor (at the origin)."""
    c, s = math.cos(theta), math.sin(theta)
    c1 = xy @ np.array([c, s])
    c2 = xy @ np.array([-s, c])
    e1 = c1.min() if abs(c1.min()) < abs(c1.max()) else c1.max()
    e2 = c2.min() if abs(c2.min()) < abs(c2.max()) else c2.max()
    d1 = np.abs(c1 - e1)
    d2 = np.abs(c2 - e2)
    near1 = d1 < d2
    v1 = float(np.var(d1[near1])) if near1.sum() > 1 else 0.0
    v2 = float(np.var(d2[~near1])) if (~near1).sum() > 1 else 0.0
    return v1 + v2


def _lshape_yaw(xy: np.ndarray, *, criterion: str = "variance") -> float:
    """L-Shape fitting (``pose_frustum``, 2° steps or min-occlusion convex hull), refined to 0.1°."""
    from pose_frustum.box_fitting.l_shape_fitter import LShapeBoxFitter

    fitter = LShapeBoxFitter(criterion=criterion)
    coarse = float(fitter.estimate_yaw_l_shape(xy))
    if criterion == "min_occlusion":
        return coarse
    thetas = coarse + np.radians(np.arange(-2.0, 2.0001, 0.1))
    return float(thetas[int(np.argmin([_lshape_cost(xy, t) for t in thetas]))])


def nearest_axis(candidate: float, current: float) -> float:
    """``candidate + k * 90°`` closest to ``current``."""
    best = candidate
    best_d = math.inf
    for k in range(4):
        a = candidate + k * math.pi / 2
        d = abs(math.atan2(math.sin(a - current), math.cos(a - current)))
        if d < best_d:
            best, best_d = a, d
    return math.atan2(math.sin(best), math.cos(best))


def _extent(values: np.ndarray) -> Tuple[float, float]:
    if len(values) >= 50:
        return float(np.percentile(values, 1)), float(np.percentile(values, 99))
    return float(values.min()), float(values.max())


def place_along(
    lo: float, hi: float, size: float, sensor: float, max_move: float, centre_min_share: float = 0.9,
    values: Optional[np.ndarray] = None, face_seen: bool = True,
) -> float:
    """Centre along one axis (the current centre is 0) for a box of ``size`` holding points spanning ``[lo, hi]``.

    The sensor sees the face at ``hi`` (or ``lo``): that face is where the points end, so the box goes
    against it. Otherwise the sensor is beside the object: when the points span (almost) the whole size the
    box is centred on them; when they span less, part of the object is hidden, and the box moves only as
    much as needed to hold the points. A move past ``max_move`` means the points are not the whole face
    (hidden in part, or a piece of something else): then the box only moves as much as needed to hold them,
    and never more than ``max_move``.

    Points spanning more than the size hold a piece of something else (a wall, a bush, an object nobody
    boxed): with ``values`` given, the box goes where it holds the most of them. ``face_seen`` false: the
    points do not show the face toward the sensor (a dark or shiny front, a sparse far object), so the box
    is not put against it.
    """
    if hi - lo >= size:
        minimal = (lo + hi) / 2.0
    else:
        minimal = float(min(max(0.0, hi - size / 2.0), lo + size / 2.0))
    if face_seen and sensor >= hi:
        anchored = hi - size / 2.0
    elif face_seen and sensor <= lo:
        anchored = lo + size / 2.0
    elif hi - lo >= centre_min_share * size:
        anchored = (lo + hi) / 2.0
    else:
        anchored = minimal
    chosen = anchored if abs(anchored) <= max_move else minimal
    if values is not None and len(values) and hi - lo > size * 1.05:
        chosen = _densest(np.asarray(values, dtype=np.float64), size, max_move, prefer=chosen)
    return float(np.clip(chosen, -max_move, max_move))


def face_shown(along: np.ndarray, across: np.ndarray, end: float, across_size: float,
               depth_m: float = 0.3, min_share: float = 0.4) -> bool:
    """Points within ``depth_m`` of ``end`` along one axis spread over ``min_share`` of the size across it."""
    near = across[np.abs(along - end) <= depth_m]
    return len(near) >= 3 and float(near.max() - near.min()) >= min_share * across_size


def _densest(values: np.ndarray, size: float, max_move: float, prefer: float, step: float = 0.05) -> float:
    """Centre within ``±max_move`` whose window of ``size`` holds the most values (ties: nearest ``prefer``)."""
    v = np.sort(values)
    centres = np.arange(-max_move, max_move + 1e-9, step)
    counts = np.searchsorted(v, centres + size / 2.0, side="right") - np.searchsorted(v, centres - size / 2.0)
    best = counts.max()
    # Windows within 3% of the best hold the same object: take the one nearest the face-anchored choice.
    good = centres[counts >= best - max(1, int(0.03 * best))]
    return float(good[np.argmin(np.abs(good - prefer))])


def measure_size(
    points: np.ndarray, u: np.ndarray, v: np.ndarray, sensor_uv: Tuple[float, float], b: np.ndarray, plane,
    res: "SnapResult", cfg: SnapConfig,
) -> Tuple[float, float, float]:
    """Length, width and height from the faces the sensor sees; a side seen badly keeps the current size.

    The length is read on the long side facing the sensor and the width on the front or back facing it
    (points within ``face_band_m`` of that face): the whole cluster would add the heading error times the
    other side's size. A size counts when it is at least ``measure_min_share`` of the current one (less: the
    face is hidden in part, or the points do not reach the roof). On nuScenes one frame measures a size to
    about 10% (median): the track tools, which read every frame, measure better.
    """
    l, w, h = float(b[3]), float(b[4]), float(b[5])
    s_u, s_v = sensor_uv

    def face_span(along: np.ndarray, across: np.ndarray, sensor: float) -> Optional[float]:
        lo, hi = _extent(along)
        band = across[np.abs(along - (hi if sensor >= hi else lo)) <= cfg.face_band_m]
        if len(band) < cfg.measure_min_points:
            return None
        a, z = _extent(band)
        return z - a

    def better(name: str, measured: Optional[float], current: float) -> float:
        if measured is None or measured < cfg.measure_min_share * current:
            return current
        res.measured.append(name)
        return measured

    if res.length_seen:
        l = better("length", face_span(v, u, s_v), l)
    if res.width_seen:
        w = better("width", face_span(u, v, s_u), w)
    if len(points) >= 2 * cfg.measure_min_points:
        top = connected_top(points[:, 2] - plane_z(plane, points[:, 0], points[:, 1]), cfg.height_gap_m)
        if top is not None:
            h = better("height", top, h)
    return l, w, h


def connected_top(heights: np.ndarray, gap_m: float) -> Optional[float]:
    """Top of the object from point heights above the road: the points connected to the lowest ones with no
    vertical gap wider than ``gap_m`` (branches or a sign over a vehicle are not its roof)."""
    z = np.sort(heights[heights > 0])
    if len(z) == 0:
        return None
    wide = np.nonzero(np.diff(z) > gap_m)[0]
    part = z[: wide[0] + 1] if len(wide) else z
    return float(np.percentile(part, 98)) + 0.03


def quality_of(n_points: int, fam: str, two_faces: bool, cut: bool) -> float:
    cap = QUALITY_POINT_CAP.get(fam, 40)
    q = min(1.0, math.log1p(n_points) / math.log1p(cap)) if n_points > 0 else 0.0
    q *= 1.0 if two_faces else 0.75
    if cut:
        q *= 0.8
    return round(q, 2)


def snap_box(
    box9: Sequence[float],
    label: str,
    cloud: FrameCloud,
    *,
    measure: bool = False,
    exclude: Sequence[Sequence[float]] = (),
    rivals: Sequence[Sequence[float]] = (),
    neighbours: Optional[Neighbours] = None,
    cfg: Optional[SnapConfig] = None,
    gcfg: Optional[GroundConfig] = None,
) -> SnapResult:
    """``exclude``: boxes whose points are theirs (placed boxes). ``rivals``: boxes not placed yet, which
    may cover this object's points as much as their own; a point goes to the box whose centre is nearer,
    measured in each box's size."""
    cfg = cfg or SnapConfig()
    gcfg = gcfg or GroundConfig()
    b = np.asarray(box9, dtype=np.float64).copy()
    cls, ranges = _class_ranges(label, b, cfg)
    fam = family(cls)
    max_l, max_w, max_h = (float(r) for r in ranges[:, 1])

    # 1. Points of the object: near the box, above the road, below the class's height, not another object's.
    pre_ground = fit_ground(b, cloud, neighbours=neighbours, exclude=exclude, cfg=gcfg)
    plane = _road_plane(b, cloud, pre_ground, gcfg)
    radius = 0.5 * max(max_l * (1 + cfg.size_slack), float(math.hypot(b[3], b[4]))) + cfg.search_m
    pts = crop_xy(cloud.points, b, radius).astype(np.float64)
    pts = without_boxes(pts, [o for o in exclude if math.hypot(o[0] - b[0], o[1] - b[1]) <= radius + 8.0],
                        gcfg.exclude_margin_m)
    near_rivals = [r for r in rivals if math.hypot(r[0] - b[0], r[1] - b[1]) <= radius + 8.0]
    if len(pts) and near_rivals:
        mine = box_distance(pts, b)
        keep = np.ones(len(pts), dtype=bool)
        for r in near_rivals:
            keep &= box_distance(pts, np.asarray(r, dtype=np.float64)) >= mine
        pts = pts[keep]
    if len(pts):
        rel = pts[:, 2] - plane_z(plane, pts[:, 0], pts[:, 1])
        pts = pts[(rel > cfg.road_clear_m) & (rel < max(max_h, b[5]) * (1 + cfg.size_slack) + 0.3)]

    # 2. Region growing.
    max_extent = math.hypot(max_l, max_w) * (1 + cfg.size_slack)
    # The narrowest of the 16 directions is up to 5.6° off the box's width axis.
    max_width = max_w * (1 + cfg.size_slack) + max_l * math.sin(math.pi / (2 * N_DIRECTIONS)) + cfg.cell_m
    cluster = grow_cluster(pts, b, max_extent, max_width, cfg) if len(pts) else None
    if cluster is None or len(cluster.points) < cfg.min_cluster_points:
        return SnapResult(box9=None, notes=["guessed (no cluster)"], ground=pre_ground)

    res = SnapResult(box9=None, cluster=cluster)
    if cluster.cut:
        res.notes.append("cut")

    # 3. Heading.
    yaw = float(b[6])
    if cls not in NO_HEADING_CLASSES and len(cluster.points) >= HEADING_MIN_POINTS.get(fam, 25):
        fitted = nearest_axis(_lshape_yaw(cluster.points[:, :2], criterion=cfg.yaw_criterion), yaw)
        if abs(math.atan2(math.sin(fitted - yaw), math.cos(fitted - yaw))) <= math.radians(cfg.max_yaw_change_deg):
            yaw = fitted
            res.yaw_source = "l-shape"
        else:
            res.notes.append("heading kept")
    b[6] = yaw

    # 4. Size and position in the box's frame (u along the heading, v across).
    u, v = local_uv(cluster.points, b)
    lo_u, hi_u = _extent(u)
    lo_v, hi_v = _extent(v)
    cluster.extent_u, cluster.extent_v = (lo_u, hi_u), (lo_v, hi_v)
    s_u, s_v = (float(x[0]) for x in local_uv(np.zeros((1, 3)), b))
    res.length_seen = s_v > hi_v or s_v < lo_v   # a long side faces the sensor
    res.width_seen = s_u > hi_u or s_u < lo_u    # the front or the back faces the sensor
    if measure:
        l, w, h = measure_size(cluster.points, u, v, (s_u, s_v), b, plane, res, cfg)
        dims = [l, w, h]
        for d, name in enumerate(("length", "width", "height")):
            low, high = float(ranges[d, 0]), float(ranges[d, 1])
            if dims[d] < low or dims[d] > high:
                dims[d] = float(np.clip(dims[d], low, high))
                res.clamped.append(name)
        b[3], b[4], b[5] = dims
        if res.clamped:
            res.notes.append("class")
    move_u = cfg.margin_m + cfg.margin_share * float(b[3])
    move_v = cfg.margin_m + cfg.margin_share * float(b[4])
    doubtful = cluster.cut or "heading kept" in res.notes
    if doubtful or hi_u - lo_u > 1.05 * float(b[3]):
        move_u = min(move_u, cfg.doubtful_move_m)
    if doubtful or hi_v - lo_v > 1.05 * float(b[4]):
        move_v = min(move_v, cfg.doubtful_move_m)
    end_u = hi_u if s_u >= hi_u else lo_u
    end_v = hi_v if s_v >= hi_v else lo_v
    cu = place_along(lo_u, hi_u, float(b[3]), s_u, move_u, cfg.centre_min_share, u,
                     face_seen=face_shown(u, v, end_u, float(b[4])))
    cv = place_along(lo_v, hi_v, float(b[4]), s_v, move_v, cfg.centre_min_share, v,
                     face_seen=face_shown(v, u, end_v, float(b[3])))
    if cfg.free_space_weight > 0.0 and fam in ("vehicle", "two_wheeler") and len(cloud.points):
        from app.modules.lidar_3d.frustum_geometry import (
            build_frame_ray_index,
            free_space_ray_penalty,
            slice_wedge_rays,
        )

        # Evaluate small local shifts (anchored vs mid vs pulled toward sensor) against 3D free-space rays
        mid_u = float(np.clip(0.5 * (lo_u + hi_u), -move_u, move_u))
        mid_v = float(np.clip(0.5 * (lo_v + hi_v), -move_v, move_v))
        ray_idx = cloud.memo.get("free_space_ray_index")
        if ray_idx is None:
            ray_idx = build_frame_ray_index(cloud.points)
            cloud.memo["free_space_ray_index"] = ray_idx
        wedge = slice_wedge_rays(ray_idx, b[:2], max(float(b[3]), float(b[4])) * 0.85 + 2.0)
        if len(wedge) > 0:
            c0, s0 = math.cos(yaw), math.sin(yaw)
            cand_pairs = [(cu, cv), (mid_u, cv), (cu, mid_v), (mid_u, mid_v), (0.5 * (cu + mid_u), 0.5 * (cv + mid_v))]
            best_uv = (cu, cv)
            best_cost = float("inf")
            hl, hw = 0.5 * float(b[3]), 0.5 * float(b[4])
            for du, dv in cand_pairs:
                bx = b[0] + du * c0 - dv * s0
                by = b[1] + du * s0 + dv * c0
                # Enclosure violation of cluster points + WYSIWYG free-space ray penalty
                out_u = np.maximum(0.0, np.abs(u - du) - hl)
                out_v = np.maximum(0.0, np.abs(v - dv) - hw)
                enc = float(np.mean(out_u + out_v))
                fpen = free_space_ray_penalty([bx, by, b[2], b[3], b[4], b[5], yaw], wedge)
                shift_pen = 0.05 * math.hypot(du - cu, dv - cv)
                cost = enc + float(cfg.free_space_weight) * fpen + shift_pen
                if cost < best_cost:
                    best_cost = cost
                    best_uv = (du, dv)
            cu, cv = best_uv
    if abs(cu) >= move_u - 1e-6 or abs(cv) >= move_v - 1e-6:
        res.notes.append("moved as far as allowed")
    c, s = math.cos(yaw), math.sin(yaw)
    b[0] = b[0] + cu * c - cv * s
    b[1] = b[1] + cu * s + cv * c

    # 5. Ground.
    final_ground = fit_ground(b, cloud, neighbours=neighbours, exclude=exclude, cfg=gcfg)
    if final_ground.box9 is not None:
        b = final_ground.box9
    else:
        b = place_on_plane(b, plane, tilt=False)
    res.ground = final_ground
    res.box9 = b
    two_faces = res.length_seen and res.width_seen
    res.quality = quality_of(len(cluster.points), fam, two_faces, cluster.cut)
    return res


def box_distance(points: np.ndarray, box9: Sequence[float]) -> np.ndarray:
    """Bird's-eye distance from the box centre in units of the half size: 1 on the box's sides."""
    u, v = local_uv(points, box9)
    return np.maximum(np.abs(u) / max(0.5 * float(box9[3]), 1e-3), np.abs(v) / max(0.5 * float(box9[4]), 1e-3))


def owned_mask(points: np.ndarray, boxes: Sequence[Sequence[float]], margin: float = 0.0) -> np.ndarray:
    mask = np.zeros(len(points), dtype=bool)
    for box in boxes:
        mask |= points_in_box(points, box, margin)
    return mask
