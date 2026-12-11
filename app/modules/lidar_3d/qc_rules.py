"""Auto QC for 3D cuboids: cheap rule checks that run on a job's current annotations, against the team's
annotation guideline (``guideline.py``).

Geometry the annotator can see:

* ``size_abnormal``  – length / width / height far outside the plausible range for the class.
* ``size_table``     – size fits no row of the guideline's reference table (4.3), with its tolerance.
* ``floating_or_sunk`` – box bottom off the road around it, or off its track's neighbouring frames (needs
  points).
* ``duplicate``      – two boxes in the same frame overlapping heavily in bird's-eye view.
* ``track_flip``     – heading of a track jumps by more than 150 degrees between frames.
* ``track_size``     – a box of a track off the track's usual size by more than the guideline's 5 % lock (a
  pedestrian's length and width: 10 % and 8 cm, as they change with the stride).

The guideline's own rules:

* ``taxonomy``       – a label that is not one of the 8 classes, or not spelled as the guideline spells it.
* ``out_of_range`` / ``near_range`` – an object beyond its class's range (it should be outside), or close to it.
* ``track_gap``      – a track hidden (outside) for a while that comes back with the same id: at most 6 frames
  it should have kept interpolated occluded boxes, longer it should have ended (id reused).
* ``open_track``     – a track whose last keyframe is visible: CVAT keeps showing that box, unchanged, until the
  end of the job.
* ``occluded_check`` – ``occluded`` against the LiDAR: on where the object is plainly seen, off where its points are
  gone in the middle of its track (needs points).
* ``sparse``         – an object with almost no LiDAR points on any frame (needs points).
* ``prelabel_hint``  – what auto label itself was unsure about (``prelabel_hints.py``), on boxes nobody has edited.

Each issue carries a severity (``REVIEW`` or ``POOR``), the reviewer criterion it falls under (guideline section 7)
and, for a case to raise with the mentor, its issue type (section 5). A box's flag is its worst issue, ``OK`` when it
has none. Also exposes :func:`size_clamp_status`, which tells whether a size sits on a class bound the pipeline
clamps to (so the size came from the prior, not from the points).

Tracks are read as CVAT shows them (``app/cvat/track_interpolation.py``): the keyframes, and the boxes CVAT
interpolates between them, which are what an annotator sees and what the export holds. The ground, visibility and
duplicate rules check the interpolated boxes too, reporting one issue per stretch between two keyframes; a track's
usual size counts them. The other rules look at keyframes only, since an interpolated box would repeat the issue of a
keyframe. What CVAT shows after a track's last keyframe is ``open_track``'s.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from app.cvat.track_interpolation import CUBOID, track_frame_shapes
from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.nuscenes_tracker import bev_oriented_overlap

Box7 = Tuple[float, float, float, float, float, float, float]  # cx, cy, cz, l, w, h, yaw

# --------------------------------------------------------------------------------------
# Class names and size ranges
# --------------------------------------------------------------------------------------

_CLASS_ALIASES: Dict[str, str] = {
    "car": "car", "van": "car", "suv": "car", "sedan": "car", "vehicle": "car",
    "truck": "truck", "pickup": "truck",
    "bus": "bus", "bendy": "bus", "rigid": "bus",
    "trailer": "trailer",
    "construction": "construction_vehicle", "construction_vehicle": "construction_vehicle",
    "pedestrian": "pedestrian", "person": "pedestrian", "ped": "pedestrian",
    "adult": "pedestrian", "child": "pedestrian", "human": "pedestrian",
    "bicycle": "bicycle", "bike": "bicycle", "cyclist": "bicycle",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motorcyclist": "motorcycle", "scooter": "motorcycle",
    "traffic_cone": "traffic_cone", "trafficcone": "traffic_cone", "cone": "traffic_cone",
    "barrier": "barrier",
}

# nuScenes-style class priors (l, w, h) and the (low, high) multipliers the pipeline clamps to.
_PRIORS: Dict[str, Tuple[float, float, float]] = {
    "car": (4.62, 1.98, 1.64),
    "truck": (6.42, 2.34, 2.56),
    "bus": (10.91, 2.91, 3.37),
    "trailer": (14.01, 2.33, 3.89),
    "construction_vehicle": (4.55, 2.52, 2.35),
    "pedestrian": (0.76, 0.68, 1.75),
    "motorcycle": (2.07, 0.71, 1.63),
    "bicycle": (1.81, 0.65, 1.22),
    "traffic_cone": (0.46, 0.47, 0.73),
    "barrier": (0.62, 2.07, 1.05),
}
_PRIOR_BOUNDS: Dict[str, Tuple[float, float]] = {
    "car": (0.82, 1.18),
    "truck": (0.72, 1.55),
    "bus": (0.68, 1.32),
    "trailer": (0.50, 1.15),
    "construction_vehicle": (0.78, 1.65),
    "pedestrian": (0.72, 1.28),
    "motorcycle": (0.65, 1.20),
    "bicycle": (0.80, 1.25),
    "traffic_cone": (0.70, 1.40),
    "barrier": (0.60, 1.60),
}

# Explicit (l, w, h) clamp ranges used by the camera/LiDAR pose-frustum runner.
_RUNNER_CLAMPS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]] = {
    "bus": ((8.5, 14.5), (2.2, 3.2), (2.5, 4.0)),
    "truck": ((5.2, 12.0), (1.9, 3.1), (2.1, 3.8)),
    "car": ((3.6, 5.5), (1.65, 2.3), (1.35, 2.2)),
    "bicycle": ((1.15, 2.3), (0.50, 1.1), (1.1, 2.1)),
    "pedestrian": ((0.45, 1.0), (0.45, 0.95), (1.25, 2.1)),
}
_RUNNER_VAN = ((3.8, 5.8), (1.75, 2.35), (1.8, 2.5))

# Plausible ranges for QC: the union of both tables, widened a little so that a box
# sitting exactly on a pipeline bound is not reported as abnormal.
SIZE_SLACK = 0.10
SIZE_POOR_RATIO = 0.25


def canonical_class(label: str) -> Optional[str]:
    """Map a CVAT label name (``car``, ``vehicle.car``, ``Pedestrian``...) to a canonical class."""
    raw = str(label or "").strip().lower()
    if not raw:
        return None
    candidates = [raw, raw.split(".")[-1]] + raw.replace("-", ".").replace(" ", ".").split(".")
    for cand in candidates:
        key = cand.strip().replace(" ", "_").replace("-", "_")
        if key in _CLASS_ALIASES:
            return _CLASS_ALIASES[key]
        if key.endswith("s") and key[:-1] in _CLASS_ALIASES:
            return _CLASS_ALIASES[key[:-1]]
    return None


def _bound_values(cls: str) -> List[Tuple[float, ...]]:
    """All (l, w, h) bound triples the pipelines may clamp a class to: [lows, highs, ...]."""
    out: List[Tuple[float, ...]] = []
    if cls in _PRIORS:
        prior = _PRIORS[cls]
        lo, hi = _PRIOR_BOUNDS[cls]
        out.append(tuple(p * lo for p in prior))
        out.append(tuple(p * hi for p in prior))
    ranges = [_RUNNER_CLAMPS[cls]] if cls in _RUNNER_CLAMPS else []
    if cls == "car":
        ranges.append(_RUNNER_VAN)
    for rng in ranges:
        out.append(tuple(r[0] for r in rng))
        out.append(tuple(r[1] for r in rng))
    return out


def size_range(cls: str) -> Optional[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]]:
    """Plausible (l, w, h) ranges for a size class, widened by the warning margin; None when unknown.

    The table lives in ``tools/limits.py`` (built from ``_bound_values``, or the size limits file), so QC,
    the timeline and the tools agree.
    """
    from app.modules.lidar_3d.tools import limits  # imported here: limits builds on this module

    ranges = limits.class_limits(cls)
    if ranges is None:
        return None
    margin = limits.slack()
    dims = [(lo * (1.0 - margin), hi * (1.0 + margin)) for lo, hi in ranges]
    return dims[0], dims[1], dims[2]


def size_clamp_status(label: str, box: Sequence[float], tol_m: float = 0.005) -> str:
    """``"min"`` / ``"max"`` when a dimension sits on a pipeline clamp bound, else ``"none"``.

    The pipelines clamp l/w/h into class ranges; a value landing exactly on a bound means
    the points did not support that size and the class prior decided it.
    """
    cls = canonical_class(label)
    if cls is None:
        return "none"
    dims = [float(box[3]), float(box[4]), float(box[5])]
    bounds = _bound_values(cls)
    hit_lo = hit_hi = False
    for i, triple in enumerate(bounds):
        is_low = i % 2 == 0
        for d in range(3):
            if abs(dims[d] - triple[d]) <= tol_m:
                if is_low:
                    hit_lo = True
                else:
                    hit_hi = True
    if hit_hi:
        return "max"
    if hit_lo:
        return "min"
    return "none"


# --------------------------------------------------------------------------------------
# Cuboids and issues
# --------------------------------------------------------------------------------------


@dataclass
class QCCuboid:
    frame: int
    label: str
    box: Box7
    shape_id: Optional[int] = None   # CVAT server id of the shape (or of the track)
    track_id: Optional[int] = None   # CVAT track id when the box belongs to a track
    source: Optional[str] = None     # CVAT source: "auto" until a person edits it
    attributes: Dict[str, str] = field(default_factory=dict)
    occluded: bool = False
    # The two keyframes CVAT interpolates this box between; None on a keyframe (and on a plain shape).
    between: Optional[Tuple[int, int]] = None

    @property
    def keyframe(self) -> bool:
        return self.between is None


@dataclass
class QCIssue:
    rule: str
    severity: str          # "REVIEW" or "POOR"
    frame: int
    label: str
    message: str
    shape_id: Optional[int] = None
    track_id: Optional[int] = None
    other_shape_id: Optional[int] = None
    value: Optional[float] = None
    criterion: str = ""                 # guideline section 7 (filled in by run_qc from the rule)
    issue_type: Optional[str] = None    # guideline section 5, for a case to raise with the mentor
    dimension: Optional[str] = None     # size rules: the size that is off, "length", "width" or "height"

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class QCConfig:
    # floating_or_sunk (docs/EVALUATION.md, Auto QC): a box bottom this far off is REVIEW / POOR.
    float_gap_review_m: float = 0.40
    float_gap_poor_m: float = 0.60
    ground_road_max_m: float = 25.0    # the road around a box (Fit ground L1) is judged only this close to the sensor
    ground_track_min_boxes: int = 2    # a track's offset from the road needs the road seen on this many of its boxes
    ground_jump_frames: int = 2        # a box's height is compared with its track's boxes this many frames away
    ground_under_road_max_pts: int = 3 # this many points under a road found above a box: not the road
    duplicate_iou_review: float = 0.30
    duplicate_iou_poor: float = 0.60
    duplicate_ios_review: float = 0.70
    flip_threshold_deg: float = 150.0
    track_size_review: float = gl.TRACK_SIZE_LOCK   # relative deviation from the track's median l / w / h
    track_size_poor: float = 0.20
    track_size_min_frames: int = 3
    # A pedestrian's length and width change with the stride and the arms: track_size reports them only past the
    # larger of these (relative, and in m). Height keeps track_size_review.
    ped_track_lw_review: float = 0.10
    ped_track_lw_floor_m: float = 0.08
    prelabel_hints: bool = True
    hint_match_m: float = 0.5          # a stored hint belongs to the untouched box within this of its centre
    near_range_m: float = 1.5          # this close to the class's range: UNCERTAIN_SCOPE
    gap_max_frames: int = gl.MAX_OCCLUDED_FRAMES
    # occluded_check / sparse: points inside a box, against the median of the track's not-occluded boxes.
    occluded_seen_share: float = 0.6
    occluded_seen_min_pts: int = 10
    unseen_share: float = 0.1
    unseen_ref_min_pts: int = 20
    sparse_max_pts: int = 4


# Rule -> (reviewer criterion, issue type); prelabel_hint takes the type its hint carries.
RULE_GUIDELINE: Dict[str, Tuple[str, Optional[str]]] = {
    "size_abnormal": (gl.SIZE, gl.UNCERTAIN_CLASS),
    "size_table": (gl.SIZE, gl.UNCERTAIN_CLASS),
    "track_size": (gl.SIZE, None),
    "floating_or_sunk": (gl.CUBOID, None),
    "duplicate": (gl.TAXONOMY, None),
    "track_flip": (gl.HEADING, None),
    "taxonomy": (gl.TAXONOMY, None),
    "out_of_range": (gl.TAXONOMY, None),
    "near_range": (gl.TAXONOMY, gl.UNCERTAIN_SCOPE),
    "track_gap": (gl.TRACK, None),
    "open_track": (gl.TRACK, None),
    "occluded_check": (gl.TRACK, gl.ATTRIBUTE_CHECK),
    "sparse": (gl.TAXONOMY, gl.UNCERTAIN_SCOPE),
    "prelabel_hint": (gl.TRACK, None),
}
# Rules that choose their issue type per issue (or none): run_qc does not fill one in from RULE_GUIDELINE.
_RULES_WITH_OWN_TYPE = ("track_gap", "open_track")
ISSUE_TYPE_CRITERION: Dict[str, str] = {
    gl.UNCERTAIN_CLASS: gl.TAXONOMY,
    gl.UNCERTAIN_SCOPE: gl.TAXONOMY,
    gl.ATTRIBUTE_CHECK: gl.TRACK,
    gl.UNCERTAIN_TRACK: gl.TRACK,
    gl.LOW_VISIBILITY: gl.CUBOID,
}


_SEVERITY_ORDER = {"OK": 0, "REVIEW": 1, "POOR": 2}
# (name in the Vietnamese messages, name in the report) of l, w, h.
_DIMS = (("dài", "length"), ("rộng", "width"), ("cao", "height"))


def cvat_cuboid_to_box7(points: Sequence[float]) -> Box7:
    """CVAT 3D cuboid ``points`` (``[cx, cy, cz, rx, ry, rz, l, w, h, ...]``) to box7."""
    p = [float(v) for v in points]
    return (p[0], p[1], p[2], abs(p[6]), abs(p[7]), abs(p[8]), p[5])


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


# --------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------


def check_size(boxes: Iterable[QCCuboid]) -> List[QCIssue]:
    """Sizes outside the plausible range of the class (``tools/limits.py``, widened by its slack).

    A size the guideline's table accepts (4.3, with its tolerance) is not abnormal: the table allows people up to
    1.95 m and bigger trucks than the pipeline's bounds. A track keeps one size (4.1), so its boxes are reported
    once per distinct size (5 % apart), on the first box with it, instead of once per frame.
    """
    from app.modules.lidar_3d.tools.limits import class_for_label

    issues: List[QCIssue] = []
    for obj in _objects(boxes).values():
        reported: List[Tuple[float, ...]] = []
        for b in obj:
            cls = class_for_label(b.label)
            rng = size_range(cls) if cls else None
            if rng is None:
                continue
            g_cls = gl.guideline_class(b.label)
            if g_cls is not None and gl.size_in_table(g_cls, b.box[3:6]):
                continue
            worst = 0.0
            worst_txt = ""
            for name, val, (lo, hi) in zip(("dài", "rộng", "cao"), b.box[3:6], rng):
                if val < lo:
                    ratio = (lo - val) / lo
                    if ratio > worst:
                        worst, worst_txt = ratio, f"{name} {val:.2f} m < {lo:.2f} m"
                elif val > hi:
                    ratio = (val - hi) / hi
                    if ratio > worst:
                        worst, worst_txt = ratio, f"{name} {val:.2f} m > {hi:.2f} m"
            if worst <= 0.0:
                continue
            size = tuple(float(v) for v in b.box[3:6])
            if any(all(abs(v - r) <= gl.TRACK_SIZE_LOCK * max(r, 1e-3) for v, r in zip(size, seen)) for seen in reported):
                continue
            reported.append(size)
            same = sum(1 for o in obj if all(abs(float(v) - r) <= gl.TRACK_SIZE_LOCK * max(r, 1e-3)
                                             for v, r in zip(o.box[3:6], size)))
            where = f" ({same} frame cùng kích thước)" if same > 1 else ""
            issues.append(QCIssue(
                rule="size_abnormal",
                severity="POOR" if worst > SIZE_POOR_RATIO else "REVIEW",
                frame=b.frame, label=b.label, shape_id=b.shape_id, track_id=b.track_id,
                message=f"Kích thước bất thường cho {cls}: {worst_txt}{where}",
                value=round(worst, 3),
            ))
    return issues


def fit_ground_plane(
    points: np.ndarray,
    iterations: int = 120,
    inlier_m: float = 0.15,
    seed: int = 0,
) -> Optional[Tuple[float, float, float]]:
    """Dominant near-horizontal plane ``z = a*x + b*y + c`` of a frame (RANSAC on low points)."""
    if points is None or len(points) < 50:
        return None
    low = points[points[:, 2] <= np.percentile(points[:, 2], 40)]
    if len(low) > 20000:
        low = low[np.random.default_rng(seed).choice(len(low), 20000, replace=False)]
    if len(low) < 30:
        return None
    rng = np.random.default_rng(seed)
    best: Optional[Tuple[float, float, float]] = None
    best_inliers = 0
    for _ in range(iterations):
        p = low[rng.choice(len(low), 3, replace=False)]
        normal = np.cross(p[1] - p[0], p[2] - p[0])
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        if abs(normal[2]) < 0.95:  # steeper than ~18 degrees: not a road
            continue
        d = -float(normal @ p[0])
        dist = np.abs(low @ normal + d)
        inliers = int(np.count_nonzero(dist < inlier_m))
        if inliers > best_inliers:
            best_inliers = inliers
            best = (-normal[0] / normal[2], -normal[1] / normal[2], -d / normal[2])
    if best is None or best_inliers < 30:
        return None
    return float(best[0]), float(best[1]), float(best[2])


def check_ground(
    boxes: Iterable[QCCuboid],
    points_for_frame: Callable[[int], Optional[np.ndarray]],
    cfg: QCConfig,
) -> List[QCIssue]:
    """Box bottoms off the road, judged only where the points can tell.

    A frame's own road plane is not enough: the LiDAR pitches with the ego vehicle by up to a degree from one frame
    to the next, which moves the road 40 m away by 0.5-1 m, and the road far away is a few scan lines. So:

    * **jump** – a box of a track against the track's boxes up to ``ground_jump_frames`` away. Heights are taken
      above the road under the ego vehicle of each frame (Fit ground's L5 plane), which takes the pitch out.
    * **offset** – a whole track (or a single box) against the road around it, where Fit ground's L1 sees that road
      on three sides within ``ground_road_max_m``: the median over the track's boxes.

    Elsewhere the height is not judged. On the nuScenes GT this flags 0.1 % of boxes instead of 25 %.
    """
    from app.modules.lidar_3d.tools.ground import GroundConfig, crop_xy, ego_plane, fit_ground, plane_z
    from app.modules.lidar_3d.tools.pointcloud_cache import FrameCloud

    gcfg = GroundConfig()
    items = list(boxes)
    by_frame: Dict[int, List[QCCuboid]] = {}
    for b in items:
        by_frame.setdefault(b.frame, []).append(b)
    clouds: Dict[int, Optional[FrameCloud]] = {}
    for frame in by_frame:
        pts = points_for_frame(frame)
        clouds[frame] = None if pts is None or len(pts) == 0 else FrameCloud(
            job_id=0, frame=frame, points=np.asarray(pts, dtype=np.float32)[:, :3], pose=np.eye(4))

    def box9(b: QCCuboid) -> List[float]:
        return [*b.box, 0.0, 0.0]

    above_ego: Dict[Tuple[int, Optional[int], Optional[int]], float] = {}
    road_gap: Dict[Tuple[int, Optional[int], Optional[int]], float] = {}
    for frame, frame_boxes in by_frame.items():
        cloud = clouds[frame]
        if cloud is None:
            continue
        plane = ego_plane(cloud, gcfg)
        for b in frame_boxes:
            bottom = b.box[2] - 0.5 * b.box[5]
            if plane is not None:
                above_ego[_box_key(b)] = bottom - float(plane_z(plane, b.box[0], b.box[1]))
            if math.hypot(b.box[0], b.box[1]) > cfg.ground_road_max_m:
                continue
            others = [box9(o) for o in frame_boxes if o is not b]
            res = fit_ground(box9(b), cloud, cfg=gcfg, force="L1", exclude=others)
            if res.box9 is None or res.sunk_share > gcfg.max_sunk_share:
                continue
            if res.dz > 0.0 and res.plane is not None:
                # "Sunk": the level found must be solid. LiDAR points under it, in the ring L1 looked at, mean it is
                # an awning or a platform above the object, not the road it stands on.
                reach = math.hypot(0.5 * b.box[3], 0.5 * b.box[4]) + gcfg.ring_gap_m + gcfg.ring_m
                near = crop_xy(cloud.points, box9(b), reach)
                under = near[:, 2] < plane_z(res.plane, near[:, 0], near[:, 1]) - cfg.float_gap_review_m
                if int(np.count_nonzero(under)) >= cfg.ground_under_road_max_pts:
                    continue
            road_gap[_box_key(b)] = -res.dz

    def severity(gap: float) -> str:
        return "POOR" if abs(gap) >= cfg.float_gap_poor_m else "REVIEW"

    def kind(gap: float) -> str:
        return "lơ lửng" if gap > 0 else "chìm"

    issues: List[QCIssue] = []
    for obj in _objects(items).values():
        seen = [(b, road_gap[_box_key(b)]) for b in obj if _box_key(b) in road_gap]
        need = cfg.ground_track_min_boxes if obj[0].track_id is not None else 1
        if len(seen) >= need:
            med = float(np.median([g for _b, g in seen]))
            if abs(med) >= cfg.float_gap_review_m:
                # On a keyframe when one saw the road: an interpolated stretch's own issues are merged into one.
                worst_b, worst_g = max([bg for bg in seen if bg[0].keyframe] or seen, key=lambda bg: abs(bg[1]))
                what = f"Cả track {kind(med)}" if len(obj) > 1 else f"Hộp {kind(med)}"
                issues.append(_issue(
                    "floating_or_sunk", severity(med), worst_b,
                    f"{what} {abs(med):.2f} m so với mặt đường quanh hộp ({len(seen)} frame thấy rõ đường; "
                    f"frame này {worst_g:+.2f} m)", round(med, 3)))
        if len(obj) < 3:
            continue
        frames = np.array([b.frame for b in obj])
        for i, b in enumerate(obj):
            h = above_ego.get(_box_key(b))
            if h is None:
                continue
            near = [above_ego[_box_key(o)] for j, o in enumerate(obj)
                    if j != i and abs(int(frames[j]) - b.frame) <= cfg.ground_jump_frames and _box_key(o) in above_ego]
            if len(near) < 2:
                continue
            jump = h - float(np.median(near))
            if abs(jump) < cfg.float_gap_review_m:
                continue
            issues.append(_issue(
                "floating_or_sunk", severity(jump), b,
                f"Đáy hộp {'cao' if jump > 0 else 'thấp'} hơn {abs(jump):.2f} m so với các frame kề của track",
                round(jump, 3)))
    return issues


def check_duplicates(boxes: Sequence[QCCuboid], cfg: QCConfig) -> List[QCIssue]:
    issues: List[QCIssue] = []
    by_frame: Dict[int, List[QCCuboid]] = {}
    for b in boxes:
        by_frame.setdefault(b.frame, []).append(b)
    for frame, items in sorted(by_frame.items()):
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, c = items[i], items[j]
                iou, ios = bev_oriented_overlap(a.box, c.box)
                if iou < cfg.duplicate_iou_review and ios < cfg.duplicate_ios_review:
                    continue
                if a.keyframe and not c.keyframe:
                    # Report on the interpolated box: its stretch gets one issue, and adding keyframes there is the fix.
                    a, c = c, a
                issues.append(QCIssue(
                    rule="duplicate",
                    severity="POOR" if iou >= cfg.duplicate_iou_poor else "REVIEW",
                    frame=frame, label=a.label, shape_id=a.shape_id, track_id=a.track_id,
                    other_shape_id=c.shape_id,
                    message=f"Trùng với hộp {c.label} khác (IoU {iou:.2f}, phần chồng {ios:.2f})",
                    value=round(iou, 3),
                ))
    return issues


def check_track_flips(boxes: Iterable[QCCuboid], cfg: QCConfig) -> List[QCIssue]:
    issues: List[QCIssue] = []
    tracks: Dict[int, List[QCCuboid]] = {}
    for b in boxes:
        if b.track_id is not None:
            tracks.setdefault(b.track_id, []).append(b)
    thr = math.radians(cfg.flip_threshold_deg)
    for tid, items in sorted(tracks.items()):
        items.sort(key=lambda x: x.frame)
        for prev, cur in zip(items, items[1:]):
            jump = abs(_wrap(cur.box[6] - prev.box[6]))
            if jump <= thr:
                continue
            issues.append(QCIssue(
                rule="track_flip",
                severity="POOR",
                frame=cur.frame, label=cur.label, shape_id=cur.shape_id, track_id=tid,
                message=f"Hướng quay {math.degrees(jump):.0f}° so với frame {prev.frame} trong cùng track",
                value=round(math.degrees(jump), 1),
            ))
    return issues


def check_track_sizes(boxes: Iterable[QCCuboid], cfg: QCConfig) -> List[QCIssue]:
    """Keyframes much bigger or smaller than their track's usual size.

    The usual size is the median over every box CVAT shows, interpolated ones included, so a track counts its frames,
    not its keyframes; issues are reported on keyframes only, where the size is set.

    A size is off past the guideline's lock (``track_size_review``, 5 %), except a pedestrian's length and width, which
    change with the stride and the arms: those are off only past ``ped_track_lw_review`` of the usual size and
    ``ped_track_lw_floor_m``, whichever is larger. POOR is ``track_size_poor`` off (and past the REVIEW limit).
    """
    issues: List[QCIssue] = []
    tracks: Dict[int, List[QCCuboid]] = {}
    for b in boxes:
        if b.track_id is not None:
            tracks.setdefault(b.track_id, []).append(b)
    for tid, items in sorted(tracks.items()):
        if len(items) < cfg.track_size_min_frames:
            continue
        med = [float(np.median([b.box[3 + d] for b in items])) for d in range(3)]
        limits = _track_size_limits(items[0].label, med, cfg)
        for b in sorted((b for b in items if b.keyframe), key=lambda x: x.frame):
            off: List[Tuple[float, int]] = []
            for d in range(3):
                if med[d] <= 1e-3:
                    continue
                dev = abs(b.box[3 + d] - med[d]) / med[d]
                if dev >= limits[d][0]:
                    off.append((dev, d))
            if not off:
                continue
            worst, d = max(off)
            issues.append(QCIssue(
                rule="track_size",
                severity="POOR" if any(dev >= limits[i][1] for dev, i in off) else "REVIEW",
                frame=b.frame, label=b.label, shape_id=b.shape_id, track_id=tid,
                message=(f"Kích thước lệch {100 * worst:.0f}% so với các frame khác của track "
                         f"({_DIMS[d][0]} {b.box[3 + d]:.2f} m, thường {med[d]:.2f} m)"),
                value=round(worst, 3),
                dimension=_DIMS[d][1],
            ))
    return issues


def _track_size_limits(label: str, med: Sequence[float], cfg: QCConfig) -> List[Tuple[float, float]]:
    """(REVIEW, POOR) relative deviation of l, w, h from the track's usual size ``med``, for ``check_track_sizes``."""
    out = [(cfg.track_size_review, cfg.track_size_poor)] * 3
    if gl.guideline_class(label) == "Pedestrian":
        for d in (0, 1):
            review = max(cfg.ped_track_lw_review, cfg.ped_track_lw_floor_m / med[d]) if med[d] > 1e-3 else 0.0
            out[d] = (review, max(cfg.track_size_poor, review))
    return out


def _objects(boxes: Iterable[QCCuboid]) -> Dict[Tuple[Any, ...], List[QCCuboid]]:
    """Boxes per object (a track, or a single shape), each list in frame order."""
    out: Dict[Tuple[Any, ...], List[QCCuboid]] = {}
    for b in boxes:
        key = ("t", b.track_id) if b.track_id is not None else ("s", b.frame, b.shape_id)
        out.setdefault(key, []).append(b)
    for items in out.values():
        items.sort(key=lambda x: x.frame)
    return out


def _issue(rule: str, severity: str, b: QCCuboid, message: str, value: Optional[float] = None,
           issue_type: Optional[str] = None) -> QCIssue:
    return QCIssue(rule=rule, severity=severity, frame=b.frame, label=b.label, shape_id=b.shape_id,
                   track_id=b.track_id, message=message, value=value, issue_type=issue_type)


def check_size_table(boxes: Iterable[QCCuboid], skip: Set[Tuple[int, Optional[int], Optional[int]]]) -> List[QCIssue]:
    """Guideline 4.3: a size that fits no row of the reference table, one issue per object. ``skip`` holds boxes
    ``size_abnormal`` already reported: their objects are not reported again."""
    issues: List[QCIssue] = []
    for items in _objects(boxes).values():
        cls = gl.guideline_class(items[0].label)
        if cls is None or any(_box_key(b) in skip for b in items):
            continue
        bad = next((b for b in items if not gl.size_in_table(cls, b.box[3:6])), None)
        if bad is None:
            continue
        l, w, h = bad.box[3:6]
        issues.append(_issue(
            "size_table", "REVIEW", bad,
            f"{l:.2f} × {w:.2f} × {h:.2f} m không khớp bảng kích thước tham chiếu của {cls} "
            f"(sai số cho phép {100 * gl.size_tolerance(cls):.0f}%): kiểm tra kích thước hoặc class",
        ))
    return issues


def check_taxonomy(boxes: Iterable[QCCuboid]) -> List[QCIssue]:
    """Guideline: exactly the 8 classes, spelled as the guideline spells them. One issue per object."""
    issues: List[QCIssue] = []
    for items in _objects(boxes).values():
        b = items[0]
        cls = gl.guideline_class(b.label)
        if cls is None:
            issues.append(_issue("taxonomy", "POOR", b,
                                 f"'{b.label}' không thuộc 8 class của guideline ({', '.join(gl.CLASSES)})"))
        elif b.label != cls:
            issues.append(_issue("taxonomy", "REVIEW", b, f"Tên class theo guideline là '{cls}', không phải '{b.label}'"))
    return issues


def check_range(boxes: Iterable[QCCuboid], cfg: QCConfig) -> List[QCIssue]:
    """Guideline ranges (vehicle 50 m, vulnerable road user 40 m, barrier 30 m) from the LiDAR, one issue per object:
    beyond it the object should be outside; close to it the case is UNCERTAIN_SCOPE."""
    issues: List[QCIssue] = []
    for items in _objects(boxes).values():
        cls = gl.guideline_class(items[0].label)
        if cls is None:
            continue
        limit = gl.RANGE_M[cls]
        dist = [(math.hypot(b.box[0], b.box[1]), b) for b in items]
        beyond = next(((d, b) for d, b in dist if d > limit + cfg.near_range_m), None)
        if beyond is not None:
            d, b = beyond
            issues.append(_issue("out_of_range", "REVIEW", b,
                                 f"Cách LiDAR {d:.1f} m, ngoài phạm vi {limit:.0f} m của {cls}: nên switch outside",
                                 round(d, 1)))
            continue
        near = next(((d, b) for d, b in dist if abs(d - limit) <= cfg.near_range_m), None)
        if near is not None:
            d, b = near
            issues.append(_issue("near_range", "REVIEW", b,
                                 f"Cách LiDAR {d:.1f} m, sát ngưỡng {limit:.0f} m của {cls}: kiểm tra có trong phạm vi",
                                 round(d, 1), gl.UNCERTAIN_SCOPE))
    return issues


def check_track_gaps(
    annotations: Dict[str, Any], label_names: Dict[int, str], cfg: Optional[QCConfig] = None
) -> List[QCIssue]:
    """Guideline 4.2 on a CVAT track that goes outside and comes back with the same id.

    Hidden at most ``gap_max_frames`` frames: the track should have kept interpolated boxes with occluded on
    (ATTRIBUTE_CHECK). Longer: the id was reused; the track should have ended and a new one started.
    """
    cfg = cfg or QCConfig()
    issues: List[QCIssue] = []
    for track in annotations.get("tracks") or []:
        shapes = sorted((s for s in track.get("shapes") or [] if s.get("type", "cuboid") == "cuboid"),
                        key=lambda s: int(s["frame"]))
        label = label_names.get(int(track.get("label_id", -1)), str(track.get("label_id")))
        hidden_from: Optional[int] = None
        seen = False
        for shp in shapes:
            f = int(shp["frame"])
            if shp.get("outside"):
                if seen and hidden_from is None:
                    hidden_from = f
                continue
            if hidden_from is not None:
                gap = f - hidden_from
                long_gap = gap > cfg.gap_max_frames
                issues.append(QCIssue(
                    rule="track_gap",
                    severity="POOR" if long_gap else "REVIEW",
                    frame=f, label=label, shape_id=track.get("id"), track_id=track.get("id"),
                    message=(
                        f"Track ẩn {gap} frame (từ frame {hidden_from}) rồi hiện lại với cùng track_id: "
                        f"quá {cfg.gap_max_frames} frame thì phải kết thúc track và tạo track mới"
                        if long_gap else
                        f"Track ẩn {gap} frame (từ frame {hidden_from}) rồi hiện lại: guideline giữ box nội suy "
                        f"và bật occluded thay vì outside"
                    ),
                    value=float(gap),
                    issue_type=None if long_gap else gl.ATTRIBUTE_CHECK,
                ))
                hidden_from = None
            seen = True
    return issues


def open_track_tails(annotations: Dict[str, Any], stop_frame: int) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Tracks CVAT keeps showing after their last keyframe: ``(track, last keyframe)`` for every cuboid track whose
    last keyframe is visible and comes before ``stop_frame``, the job's last frame. CVAT shows that keyframe's box,
    unchanged, on each frame after it up to ``stop_frame``."""
    out: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    for track in annotations.get("tracks") or []:
        shapes = [s for s in track.get("shapes") or [] if int(s.get("frame", -1)) >= 0]
        if not shapes:
            continue
        last = max(shapes, key=lambda s: int(s["frame"]))
        if (last.get("outside") or int(last["frame"]) >= int(stop_frame)
                or last.get("type", CUBOID) != CUBOID or len(last.get("points") or []) < 9):
            continue
        out.append((track, last))
    return out


def check_open_tracks(
    annotations: Dict[str, Any],
    label_names: Dict[int, str],
    stop_frame: int,
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    cfg: Optional[QCConfig] = None,
) -> List[QCIssue]:
    """A track that never ends: its last keyframe is visible, so CVAT shows that box, unchanged, until the job's last
    frame. Reported once per track, on the first frame after the keyframe, where the annotator turns ``outside`` on.

    With points, the held box is compared with its last keyframe: when it has lost the object on at least half of
    the frames checked, the object has gone and the issue is POOR. Otherwise it is REVIEW (ATTRIBUTE_CHECK): the
    object may still stand there, which holding the box gets right only while the ego vehicle stands still too.
    """
    cfg = cfg or QCConfig()
    issues: List[QCIssue] = []
    for track, last in open_track_tails(annotations, stop_frame):
        k = int(last["frame"])
        start, held = k + 1, int(stop_frame) - k
        box = cvat_cuboid_to_box7(last["points"])
        label = label_names.get(int(track.get("label_id", -1)), str(track.get("label_id")))
        span = f"frame {start}" if held == 1 else f"frame {start}–{stop_frame}"
        message = f"Track hết keyframe ở frame {k} mà không có outside: CVAT giữ nguyên box đó ở {span} ({held} frame)"
        severity, issue_type = "REVIEW", gl.ATTRIBUTE_CHECK
        if points_for_frame is not None:
            ref_pts = points_for_frame(k)
            ref = _points_in_box(ref_pts, box) if ref_pts is not None else 0
            counts = []
            for f in range(start, int(stop_frame) + 1):
                pts = points_for_frame(f)
                if pts is not None:
                    counts.append(_points_in_box(pts, box))
            if counts and ref >= cfg.unseen_ref_min_pts:
                lost = sum(1 for n in counts if n <= cfg.unseen_share * ref)
                if 2 * lost >= len(counts):
                    severity, issue_type = "POOR", None
                    message += f"; LiDAR không còn thấy vật trong box ở {lost}/{len(counts)} frame đã kiểm tra"
                else:
                    message += f"; LiDAR vẫn thấy vật trong box ở {len(counts) - lost}/{len(counts)} frame đã kiểm tra"
        message += f". Bật outside ở frame {start} nếu vật đã đi khỏi, hoặc thêm keyframe theo vật"
        issues.append(QCIssue(
            rule="open_track", severity=severity, frame=start, label=label,
            shape_id=track.get("id"), track_id=track.get("id"),
            message=message, value=float(held), issue_type=issue_type,
        ))
    return issues


def _points_in_box(points: np.ndarray, box: Box7) -> int:
    cx, cy, cz, l, w, h, yaw = box
    pts = points[(points[:, 2] > cz - 0.5 * h + 0.2) & (points[:, 2] < cz + 0.5 * h)]
    if len(pts) == 0:
        return 0
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    c, s = math.cos(yaw), math.sin(yaw)
    return int(np.count_nonzero((np.abs(dx * c + dy * s) <= 0.5 * l) & (np.abs(-dx * s + dy * c) <= 0.5 * w)))


def check_visibility(
    boxes: Iterable[QCCuboid],
    points_for_frame: Callable[[int], Optional[np.ndarray]],
    cfg: QCConfig,
) -> List[QCIssue]:
    """``occluded_check`` and ``sparse``: the LiDAR points inside each box against the track's usual count."""
    issues: List[QCIssue] = []
    for items in _objects(boxes).values():
        counted: List[Tuple[QCCuboid, int]] = []
        for b in items:
            pts = points_for_frame(b.frame)
            if pts is not None:
                counted.append((b, _points_in_box(pts, b.box)))
        if not counted:
            continue
        open_counts = [n for b, n in counted if not b.occluded]
        if max(n for _b, n in counted) <= cfg.sparse_max_pts:
            b = counted[0][0]
            issues.append(_issue("sparse", "REVIEW", b,
                                 f"Rất thưa điểm: tối đa {max(n for _b, n in counted)} điểm LiDAR trong hộp trên cả "
                                 f"{len(counted)} frame đã kiểm tra",
                                 issue_type=gl.UNCERTAIN_SCOPE))
            continue
        if not open_counts:
            continue
        ref = float(np.median(open_counts))
        first, last = items[0].frame, items[-1].frame
        for b, n in counted:
            if b.occluded and n >= max(cfg.occluded_seen_min_pts, cfg.occluded_seen_share * ref):
                issues.append(_issue("occluded_check", "REVIEW", b,
                                     f"Đang bật occluded nhưng LiDAR thấy rõ ({n} điểm, thường {ref:.0f})",
                                     float(n), gl.ATTRIBUTE_CHECK))
            elif (not b.occluded and first < b.frame < last and ref >= cfg.unseen_ref_min_pts
                  and n <= cfg.unseen_share * ref):
                # An interpolated box can also have drifted off its object (the object turned between keyframes).
                why = ("box nội suy có thể đã lệch khỏi vật (thêm keyframe) hoặc vật bị che (bật occluded)"
                       if not b.keyframe else "có thể bị che, nên bật occluded")
                issues.append(_issue("occluded_check", "REVIEW", b,
                                     f"Gần như mất điểm LiDAR ({n} điểm, thường {ref:.0f}): {why}",
                                     float(n), gl.ATTRIBUTE_CHECK))
    return issues


def check_prelabel_hints(
    boxes: Iterable[QCCuboid], hints: Sequence[Dict[str, Any]], cfg: QCConfig
) -> List[QCIssue]:
    """What auto label was unsure about (``prelabel_hints.py``), on the boxes nobody has edited since.

    A hint belongs to the untouched (source ``auto``) box of the same frame and class whose centre is within
    ``hint_match_m`` of the hint's; a box a person has edited, moved or deleted gets none.
    """
    untouched: Dict[int, List[QCCuboid]] = {}
    for b in boxes:
        if (b.source or "").lower() == "auto":
            untouched.setdefault(b.frame, []).append(b)
    issues: List[QCIssue] = []
    for h in hints:
        try:
            frame, centre = int(h["frame"]), [float(v) for v in h["center"][:2]]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        cls = gl.guideline_class(str(h.get("label", "")))
        best, best_d = None, cfg.hint_match_m
        for b in untouched.get(frame, []):
            if cls is not None and gl.guideline_class(b.label) != cls:
                continue
            d = math.hypot(b.box[0] - centre[0], b.box[1] - centre[1])
            if d <= best_d:
                best, best_d = b, d
        if best is None:
            continue
        issue_type = h.get("issue_type") if h.get("issue_type") in gl.ISSUE_TYPES else None
        issue = _issue("prelabel_hint", "REVIEW", best, "Auto label: " + str(h.get("message", "")),
                       issue_type=issue_type)
        issue.criterion = ISSUE_TYPE_CRITERION.get(issue_type or "", gl.TRACK)
        issues.append(issue)
    return issues


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------


@dataclass
class QCReport:
    issues: List[QCIssue] = field(default_factory=list)
    box_count: int = 0
    flags: Dict[str, int] = field(default_factory=lambda: {"OK": 0, "REVIEW": 0, "POOR": 0})
    ground_checked: bool = False
    interpolated_count: int = 0   # boxes of box_count that CVAT interpolates between track keyframes

    def to_dict(self) -> Dict[str, Any]:
        by_rule: Dict[str, int] = {}
        by_criterion: Dict[str, int] = {c: 0 for c in gl.CRITERIA}
        by_issue_type: Dict[str, int] = {t: 0 for t in gl.ISSUE_TYPES}
        for issue in self.issues:
            by_rule[issue.rule] = by_rule.get(issue.rule, 0) + 1
            if issue.criterion:
                by_criterion[issue.criterion] = by_criterion.get(issue.criterion, 0) + 1
            if issue.issue_type:
                by_issue_type[issue.issue_type] = by_issue_type.get(issue.issue_type, 0) + 1
        return {
            "box_count": self.box_count,
            "interpolated_count": self.interpolated_count,
            "flags": dict(self.flags),
            "by_rule": by_rule,
            "by_criterion": by_criterion,
            "by_issue_type": by_issue_type,
            "ground_checked": self.ground_checked,
            "issues": [i.to_dict() for i in self.issues],
            # What a reviewer has to look at: one entry per object with issues (see group_by_object).
            "objects": group_by_object(self.issues),
        }


def _object_key(issue: QCIssue, index: int) -> Tuple[Any, ...]:
    if issue.track_id is not None:
        return ("track", issue.track_id)
    if issue.shape_id is not None:
        return ("shape", issue.shape_id)
    return ("issue", index)   # a box CVAT has no id for: its own object


def group_by_object(issues: Sequence[QCIssue]) -> List[Dict[str, Any]]:
    """The issues per object (a track, or a single shape), and within an object per rule: one line for a reviewer
    where the issue list has one per frame (``track_size`` on every keyframe of a pedestrian, say).

    Each object carries its worst severity, the frame to open (the earliest of its worst issues), every frame with an
    issue, and per rule: worst severity, frames, the dimensions that are off (size rules), and the worst issue's
    frame and message. Objects come worst first, then by frame; so do the rules of an object.
    """
    objects: Dict[Tuple[Any, ...], List[QCIssue]] = {}
    for index, issue in enumerate(issues):
        objects.setdefault(_object_key(issue, index), []).append(issue)

    def worst_first(items: Sequence[QCIssue]) -> QCIssue:
        return min(items, key=lambda i: (-_SEVERITY_ORDER[i.severity], i.frame))

    out: List[Dict[str, Any]] = []
    for items in objects.values():
        by_rule: Dict[str, List[QCIssue]] = {}
        for issue in items:
            by_rule.setdefault(issue.rule, []).append(issue)
        rules = []
        for rule, of_rule in by_rule.items():
            top = worst_first(of_rule)
            entry: Dict[str, Any] = {
                "rule": rule,
                "severity": top.severity,
                "criterion": top.criterion,
                "frames": sorted({i.frame for i in of_rule}),
                "count": len(of_rule),
                "frame": top.frame,
                "message": top.message,
            }
            dims = [name for _vi, name in _DIMS if any(i.dimension == name for i in of_rule)]
            if dims:
                entry["dimensions"] = dims
            types = sorted({i.issue_type for i in of_rule if i.issue_type})
            if types:
                entry["issue_types"] = types
            rules.append(entry)
        rules.sort(key=lambda r: (-_SEVERITY_ORDER[r["severity"]], r["frames"][0], r["rule"]))
        top = worst_first(items)
        obj: Dict[str, Any] = {
            "label": top.label,
            "severity": top.severity,
            "frame": top.frame,
            "frames": sorted({i.frame for i in items}),
            "issue_count": len(items),
            "criteria": sorted({i.criterion for i in items if i.criterion}),
            "issue_types": sorted({i.issue_type for i in items if i.issue_type}),
            "rules": rules,
        }
        if top.track_id is not None:
            obj["track_id"] = top.track_id
        if top.shape_id is not None:
            obj["shape_id"] = top.shape_id
        out.append(obj)
    out.sort(key=lambda o: (-_SEVERITY_ORDER[o["severity"]], o["frame"], o.get("track_id") or 0))
    return out


def _box_key(b: QCCuboid) -> Tuple[int, Optional[int], Optional[int]]:
    return (b.frame, b.shape_id, b.track_id)


def _one_per_stretch(issues: Sequence[QCIssue], boxes: Sequence[QCCuboid]) -> List[QCIssue]:
    """One issue of a rule per stretch CVAT interpolates between two keyframes, instead of one per frame: the worst,
    earliest one, saying how many frames of the stretch had it. Issues on keyframes are kept as they are."""
    stretch = {_box_key(b): b.between for b in boxes if b.between is not None}
    out: List[QCIssue] = []
    groups: Dict[Tuple[Any, ...], List[QCIssue]] = {}
    for issue in issues:
        between = stretch.get((issue.frame, issue.shape_id, issue.track_id))
        if between is None:
            out.append(issue)
        else:
            groups.setdefault((issue.rule, issue.shape_id, issue.track_id, issue.other_shape_id, between), []).append(issue)
    for key, items in groups.items():
        left, right = key[-1]
        frames = sorted(i.frame for i in items)
        worst = min(items, key=lambda i: (-_SEVERITY_ORDER[i.severity], i.frame))
        where = f"; {len(frames)} frame từ {frames[0]} tới {frames[-1]}" if len(frames) > 1 else ""
        worst.message += f" (box CVAT nội suy giữa keyframe {left} và {right}{where})"
        out.append(worst)
    return out


def run_qc(
    boxes: Sequence[QCCuboid],
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    cfg: Optional[QCConfig] = None,
    *,
    hints: Sequence[Dict[str, Any]] = (),
    extra_issues: Sequence[QCIssue] = (),
) -> QCReport:
    """Run all rules; issues come back sorted by severity (POOR first), then frame.

    ``hints`` are auto label's stored hints (``app/pipeline/qc_hints.py``); ``extra_issues`` come from rules that
    need more than the boxes (``check_track_gaps`` and ``check_open_tracks`` read the tracks' keyframes).

    Boxes CVAT interpolates between track keyframes (``between`` set) are checked by the ground, visibility and
    duplicate rules, one issue per stretch, and count towards a track's usual size; the other rules look at keyframes
    only, since an interpolated box would repeat the issue of a keyframe.
    """
    cfg = cfg or QCConfig()
    keyframes = [b for b in boxes if b.keyframe]
    issues: List[QCIssue] = list(extra_issues)
    sized = check_size(keyframes)
    issues += sized
    issues += check_size_table(keyframes, {(i.frame, i.shape_id, i.track_id) for i in sized})
    issues += check_taxonomy(keyframes)
    issues += check_range(keyframes, cfg)
    if points_for_frame is not None:
        issues += _one_per_stretch(check_ground(boxes, points_for_frame, cfg), boxes)
        issues += _one_per_stretch(check_visibility(boxes, points_for_frame, cfg), boxes)
    issues += _one_per_stretch(check_duplicates(boxes, cfg), boxes)
    issues += check_track_flips(keyframes, cfg)
    issues += check_track_sizes(boxes, cfg)
    if cfg.prelabel_hints and hints:
        issues += check_prelabel_hints(keyframes, hints, cfg)
    for issue in issues:
        criterion, issue_type = RULE_GUIDELINE.get(issue.rule, ("", None))
        issue.criterion = issue.criterion or criterion
        if issue.issue_type is None and issue.rule not in _RULES_WITH_OWN_TYPE:
            issue.issue_type = issue_type
    issues.sort(key=lambda i: (-_SEVERITY_ORDER[i.severity], i.frame, i.rule))

    worst: Dict[Tuple[int, Optional[int], Optional[int]], str] = {}
    for issue in issues:
        key = (issue.frame, issue.shape_id, issue.track_id)
        if _SEVERITY_ORDER[issue.severity] > _SEVERITY_ORDER[worst.get(key, "OK")]:
            worst[key] = issue.severity
    flags = {"OK": 0, "REVIEW": 0, "POOR": 0}
    for b in boxes:
        flags[worst.get(_box_key(b), "OK")] += 1
    return QCReport(
        issues=issues,
        box_count=len(boxes),
        flags=flags,
        ground_checked=points_for_frame is not None,
        interpolated_count=len(boxes) - len(keyframes),
    )


def _attrs(items: Optional[List[Dict[str, Any]]], names: Dict[int, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in items or []:
        name = names.get(int(item.get("spec_id", -1)))
        if name:
            out[name] = str(item.get("value", ""))
    return out


def boxes_from_cvat_annotations(
    annotations: Dict[str, Any],
    label_names: Dict[int, str],
    attribute_names: Optional[Dict[int, str]] = None,
) -> List[QCCuboid]:
    """Cuboids from a CVAT ``/annotations`` payload: plain shapes, plus every box CVAT shows for a track up to its last
    keyframe (the visible keyframes and, with ``between`` set, the boxes it interpolates between them).

    After a track's last keyframe CVAT keeps showing a visible box until the end of the job: that tail is left out
    here and reported by :func:`check_open_tracks`. ``attribute_names`` maps attribute spec ids to names (from the
    job's labels); without it attributes are left empty.
    """
    attr_names = attribute_names or {}
    out: List[QCCuboid] = []
    shapes = [
        s for s in annotations.get("shapes") or []
        if s.get("type") == "cuboid" and len(s.get("points") or []) >= 9
    ]
    # Heading pointers are small cuboids grouped with their box: keep the biggest per group.
    biggest: Dict[Tuple[int, int], Tuple[float, int]] = {}
    for idx, shape in enumerate(shapes):
        group = int(shape.get("group") or 0)
        if group <= 0:
            continue
        b = cvat_cuboid_to_box7(shape["points"])
        vol = b[3] * b[4] * b[5]
        key = (int(shape["frame"]), group)
        if key not in biggest or vol > biggest[key][0]:
            biggest[key] = (vol, idx)
    keep = {idx for _vol, idx in biggest.values()}
    for idx, shape in enumerate(shapes):
        if int(shape.get("group") or 0) > 0 and idx not in keep:
            continue
        out.append(QCCuboid(
            frame=int(shape["frame"]),
            label=label_names.get(int(shape.get("label_id", -1)), str(shape.get("label_id"))),
            box=cvat_cuboid_to_box7(shape["points"]),
            shape_id=shape.get("id"),
            source=shape.get("source"),
            attributes=_attrs(shape.get("attributes"), attr_names),
            occluded=bool(shape.get("occluded")),
        ))
    for track in annotations.get("tracks") or []:
        label = label_names.get(int(track.get("label_id", -1)), str(track.get("label_id")))
        out.extend(_track_boxes(track, label, attr_names))
    return out


def _track_boxes(track: Dict[str, Any], label: str, attr_names: Dict[int, str]) -> List[QCCuboid]:
    """Every cuboid CVAT shows for a track up to its last keyframe. An interpolated box takes ``occluded`` and the
    attributes of the keyframe on its left, as CVAT does (cvat-core ``CuboidTrack.interpolatePosition``)."""
    shapes = sorted((s for s in track.get("shapes") or [] if int(s.get("frame", -1)) >= 0),
                    key=lambda s: int(s["frame"]))
    if not shapes:
        return []
    track_attrs = _attrs(track.get("attributes"), attr_names)
    # Mutable attributes are stored on keyframes and carry over to later ones.
    carried: Dict[int, Dict[str, str]] = {}
    last_attrs: Dict[str, str] = {}
    for shape in shapes:
        last_attrs = {**last_attrs, **_attrs(shape.get("attributes"), attr_names)}
        carried[int(shape["frame"])] = {**track_attrs, **last_attrs}
    next_keyframe = {int(a["frame"]): int(b["frame"]) for a, b in zip(shapes, shapes[1:])}

    out: List[QCCuboid] = []
    for shown in track_frame_shapes(shapes, int(shapes[-1]["frame"])):
        if shown.kind != CUBOID or shown.points is None or len(shown.points) < 9:
            continue
        left = int(shown.keyframe["frame"])
        out.append(QCCuboid(
            frame=shown.frame,
            label=label,
            box=cvat_cuboid_to_box7(shown.points),
            shape_id=track.get("id"),
            track_id=track.get("id"),
            source=track.get("source"),
            attributes=dict(carried[left]),
            occluded=bool(shown.keyframe.get("occluded")),
            between=None if shown.is_keyframe else (left, next_keyframe[left]),
        ))
    return out
