"""Auto QC for 3D cuboids: cheap rule checks that run on a job's current annotations.

Five rules, all on geometry the annotator can see:

1. ``size_abnormal``   – length / width / height outside the plausible range for the class.
2. ``floating_or_sunk`` – box bottom too far above or below the local ground (needs points).
3. ``duplicate``       – two boxes in the same frame overlapping heavily in bird's-eye view.
4. ``track_flip``      – heading of a track jumps by more than 150 degrees between frames.
5. ``track_size``      – a box of a track is much bigger or smaller than the track's usual size
   (an object does not change size between frames; catches size errors that still look
   plausible for the class).

Plus ``prelabel_hint`` (REVIEW): prelabels nobody has edited yet (CVAT source ``auto``) whose
pipeline confidence is low, whose quality flag is not OK, or whose size was clamped to a
class bound. These are the boxes most likely to be wrong, so they go to the reviewer first.

Each issue carries a severity (``REVIEW`` or ``POOR``); a box's flag is its worst issue,
``OK`` when it has none. Also exposes :func:`size_clamp_status`, which tells whether a
prelabel's size was forced onto a class bound by the pipeline (so a reviewer knows the
size came from the prior, not from the points).

Tracks are read as CVAT shows them: the boxes it interpolates between keyframes and, given the
job's last frame, the tail of a track left open. The ground and duplicate rules check those
boxes too, since a box can float or overlap another object between two good keyframes, and a
track's usual size counts them. Issues of the other rules are reported on keyframes only,
where a fix is made.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from app.cvat.track_interpolation import CUBOID, track_frame_shapes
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
    keyframe: bool = True            # False for a box CVAT interpolates between track keyframes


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

    def to_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class QCConfig:
    float_gap_review_m: float = 0.30
    float_gap_poor_m: float = 0.60
    ground_ring_m: float = 3.0
    ground_min_points: int = 15
    # The local ground is trusted only when it agrees with the frame's ground plane.
    ground_plane_agree_m: float = 0.40
    duplicate_iou_review: float = 0.30
    duplicate_iou_poor: float = 0.60
    duplicate_ios_review: float = 0.70
    flip_threshold_deg: float = 150.0
    track_size_review: float = 0.20   # relative deviation from the track's median l / w / h
    track_size_poor: float = 0.40
    track_size_min_frames: int = 3
    prelabel_hints: bool = True
    # Pipeline scores are relative, so "low" is the bottom share of the job's untouched
    # prelabels, with the cut kept between the floor and the cap.
    low_confidence_share: float = 0.15
    low_confidence_floor: float = 0.10
    low_confidence_cap: float = 0.40


_SEVERITY_ORDER = {"OK": 0, "REVIEW": 1, "POOR": 2}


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
    from app.modules.lidar_3d.tools.limits import class_for_label

    issues: List[QCIssue] = []
    for b in boxes:
        cls = class_for_label(b.label)
        rng = size_range(cls) if cls else None
        if rng is None:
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
        if worst > 0.0:
            issues.append(QCIssue(
                rule="size_abnormal",
                severity="POOR" if worst > SIZE_POOR_RATIO else "REVIEW",
                frame=b.frame, label=b.label, shape_id=b.shape_id, track_id=b.track_id,
                message=f"Kích thước bất thường cho {cls}: {worst_txt}",
                value=round(worst, 3),
            ))
    return issues


def local_ground_z(points: np.ndarray, box: Box7, cfg: QCConfig) -> Optional[float]:
    """Ground height around a box: low percentile of points in a ring just outside it."""
    if points is None or len(points) == 0:
        return None
    cx, cy, _cz, l, w, _h, yaw = box
    dx = points[:, 0] - cx
    dy = points[:, 1] - cy
    c, s = math.cos(-yaw), math.sin(-yaw)
    lx = np.abs(dx * c - dy * s)
    ly = np.abs(dx * s + dy * c)
    outside = (lx > 0.5 * l + 0.2) | (ly > 0.5 * w + 0.2)
    near = (lx < 0.5 * l + cfg.ground_ring_m) & (ly < 0.5 * w + cfg.ground_ring_m)
    ring = points[outside & near]
    if len(ring) < cfg.ground_min_points:
        return None
    return float(np.percentile(ring[:, 2], 10))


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
    """Compare each box bottom with the ground around it.

    The ground is the low points in a ring around the box, cross-checked against the frame's
    ground plane: where the ring shows no ground (occluded, next to walls or trees) the plane
    is used instead, and such cases are reported as REVIEW at most.
    """
    issues: List[QCIssue] = []
    planes: Dict[int, Optional[Tuple[float, float, float]]] = {}
    for b in boxes:
        pts = points_for_frame(b.frame)
        if pts is None:
            continue
        if b.frame not in planes:
            planes[b.frame] = fit_ground_plane(pts)
        plane = planes[b.frame]
        plane_z = None if plane is None else plane[0] * b.box[0] + plane[1] * b.box[1] + plane[2]

        local = local_ground_z(pts, b.box, cfg)
        trusted = local is not None and (plane_z is None or abs(local - plane_z) <= cfg.ground_plane_agree_m)
        gz = local if trusted else plane_z
        if gz is None:
            continue
        bottom = b.box[2] - 0.5 * b.box[5]
        gap = bottom - gz
        if abs(gap) < cfg.float_gap_review_m:
            continue
        kind = "lơ lửng" if gap > 0 else "chìm"
        where = "quanh hộp" if trusted else "của frame (quanh hộp không thấy mặt đất)"
        poor = trusted and abs(gap) >= cfg.float_gap_poor_m
        issues.append(QCIssue(
            rule="floating_or_sunk",
            severity="POOR" if poor else "REVIEW",
            frame=b.frame, label=b.label, shape_id=b.shape_id, track_id=b.track_id,
            message=f"Hộp {kind} {abs(gap):.2f} m so với mặt đất {where}",
            value=round(gap, 3),
        ))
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

    The usual size is the median over every box CVAT shows, interpolated ones included, so a
    track counts its frames, not its keyframes; issues are reported on keyframes only.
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
        for b in sorted((b for b in items if b.keyframe), key=lambda x: x.frame):
            worst, worst_txt = 0.0, ""
            for d, name in enumerate(("dài", "rộng", "cao")):
                if med[d] <= 1e-3:
                    continue
                dev = abs(b.box[3 + d] - med[d]) / med[d]
                if dev > worst:
                    worst, worst_txt = dev, f"{name} {b.box[3 + d]:.2f} m, thường {med[d]:.2f} m"
            if worst < cfg.track_size_review:
                continue
            issues.append(QCIssue(
                rule="track_size",
                severity="POOR" if worst >= cfg.track_size_poor else "REVIEW",
                frame=b.frame, label=b.label, shape_id=b.shape_id, track_id=tid,
                message=f"Kích thước lệch {100 * worst:.0f}% so với các frame khác của track ({worst_txt})",
                value=round(worst, 3),
            ))
    return issues


_UNSURE_FLAGS = {"REVIEW", "POOR", "YELLOW", "RED"}


def parse_lqs_score(raw: Any) -> Optional[float]:
    """The pipeline confidence stored in an ``lqs_score`` attribute, None when missing or not a number."""
    try:
        score = float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None
    return score if score is not None and math.isfinite(score) else None


def _score_of(b: QCCuboid) -> Optional[float]:
    return parse_lqs_score({k.lower(): v for k, v in (b.attributes or {}).items()}.get("lqs_score"))


def low_confidence_cut(scores: Sequence[float], cfg: QCConfig) -> float:
    """Score below which a prelabel counts as low confidence.

    Pipeline scores are relative, so the cut is the bottom ``low_confidence_share`` of
    ``scores``, kept between ``low_confidence_floor`` and ``low_confidence_cap``.
    """
    if not scores:
        return cfg.low_confidence_floor
    q = float(np.quantile(scores, cfg.low_confidence_share))
    return min(cfg.low_confidence_cap, max(cfg.low_confidence_floor, q))


def check_prelabel_hints(boxes: Iterable[QCCuboid], cfg: QCConfig) -> List[QCIssue]:
    """Untouched prelabels the pipeline itself was unsure about.

    One hint per object (a track is reported once, at its least confident frame). "Low
    confidence" is relative: the bottom ``low_confidence_share`` of the job's untouched
    prelabels, with the cut kept between ``low_confidence_floor`` and ``low_confidence_cap``.
    """
    # Group untouched prelabels per object: a track, or a single shape.
    objects: Dict[Tuple[Any, ...], List[QCCuboid]] = {}
    for b in boxes:
        if (b.source or "").lower() != "auto":
            continue
        key = ("t", b.track_id) if b.track_id is not None else ("s", b.frame, b.shape_id)
        objects.setdefault(key, []).append(b)

    min_scores: Dict[Tuple[Any, ...], Tuple[Optional[float], QCCuboid]] = {}
    for key, items in objects.items():
        scored = [(s, b) for b in items if (s := _score_of(b)) is not None]
        if scored:
            min_scores[key] = min(scored, key=lambda sb: (sb[0], sb[1].frame))
        else:
            min_scores[key] = (None, min(items, key=lambda b: b.frame))

    cut = low_confidence_cut([s for s, _b in min_scores.values() if s is not None], cfg)

    issues: List[QCIssue] = []
    for key, items in objects.items():
        score, at = min_scores[key]
        reasons: List[str] = []
        if score is not None and score < cut:
            reasons.append(f"độ tin cậy thấp ({score:.2f})")
        flagged = next((b for b in items if {k.lower(): str(v).upper() for k, v in b.attributes.items()}
                        .get("lqs_flag", "") in _UNSURE_FLAGS), None)
        if flagged is not None:
            reasons.append(f"pipeline gắn cờ {flagged.attributes.get('lqs_flag', '').upper()}")
            at = at if score is not None and score < cut else flagged
        clamped = next((b for b in items if b.attributes.get("size_clamped") in ("min", "max")), None)
        if clamped is not None:
            reasons.append("kích thước bị kẹp theo class, không theo điểm LiDAR")
            if not (score is not None and score < cut) and flagged is None:
                at = clamped
        if not reasons:
            continue
        issues.append(QCIssue(
            rule="prelabel_hint",
            severity="REVIEW",
            frame=at.frame, label=at.label, shape_id=at.shape_id, track_id=at.track_id,
            message="Prelabel chưa ai sửa, nên xem trước: " + "; ".join(reasons),
            value=score,
        ))
    issues.sort(key=lambda i: (i.value if i.value is not None else 1.0, i.frame))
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
    interpolated_count: int = 0   # boxes of box_count that CVAT interpolates between keyframes

    def to_dict(self) -> Dict[str, Any]:
        by_rule: Dict[str, int] = {}
        for issue in self.issues:
            by_rule[issue.rule] = by_rule.get(issue.rule, 0) + 1
        return {
            "box_count": self.box_count,
            "interpolated_count": self.interpolated_count,
            "flags": dict(self.flags),
            "by_rule": by_rule,
            "ground_checked": self.ground_checked,
            "issues": [i.to_dict() for i in self.issues],
        }


def _box_key(b: QCCuboid) -> Tuple[int, Optional[int], Optional[int]]:
    return (b.frame, b.shape_id, b.track_id)


def run_qc(
    boxes: Sequence[QCCuboid],
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    cfg: Optional[QCConfig] = None,
) -> QCReport:
    """Run all rules; issues come back sorted by severity (POOR first), then frame.

    Boxes interpolated between track keyframes are checked by the ground and duplicate rules
    and count towards a track's usual size; the other rules look at keyframes only, since an
    interpolated box would repeat the issue of a keyframe.
    """
    cfg = cfg or QCConfig()
    keyframes = [b for b in boxes if b.keyframe]
    issues: List[QCIssue] = []
    issues += check_size(keyframes)
    if points_for_frame is not None:
        issues += check_ground(boxes, points_for_frame, cfg)
    issues += check_duplicates(boxes, cfg)
    issues += check_track_flips(keyframes, cfg)
    issues += check_track_sizes(boxes, cfg)
    if cfg.prelabel_hints:
        issues += check_prelabel_hints(keyframes, cfg)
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
    last_frame: Optional[int] = None,
) -> List[QCCuboid]:
    """Cuboids from a CVAT ``/annotations`` payload: plain shapes, and every box CVAT shows for a
    track (visible keyframes, then ``keyframe=False`` for the boxes it fills in).

    ``attribute_names`` maps attribute spec ids to names (from the job's labels); without it
    attributes are left empty. ``last_frame`` is the job's last frame: a track left open is
    read up to it, as CVAT shows it; without it, a track ends at its last keyframe.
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
        ))
    for track in annotations.get("tracks") or []:
        label = label_names.get(int(track.get("label_id", -1)), str(track.get("label_id")))
        out.extend(_track_boxes(track, label, attr_names, last_frame))
    return out


def _track_boxes(
    track: Dict[str, Any], label: str, attr_names: Dict[int, str], last_frame: Optional[int],
) -> List[QCCuboid]:
    """Every cuboid CVAT shows for a track, with the attributes CVAT shows on that frame."""
    shapes = [s for s in track.get("shapes") or [] if int(s.get("frame", -1)) >= 0]
    if not shapes:
        return []
    track_attrs = _attrs(track.get("attributes"), attr_names)
    # Mutable attributes are stored on keyframes and carry over to later frames.
    carried: Dict[int, Dict[str, str]] = {}
    last_attrs: Dict[str, str] = {}
    for shape in sorted(shapes, key=lambda s: int(s["frame"])):
        last_attrs = {**last_attrs, **_attrs(shape.get("attributes"), attr_names)}
        carried[int(shape["frame"])] = {**track_attrs, **last_attrs}

    end = last_frame if last_frame is not None else max(int(s["frame"]) for s in shapes)
    return [
        QCCuboid(
            frame=shown.frame,
            label=label,
            box=cvat_cuboid_to_box7(shown.points),
            shape_id=track.get("id"),
            track_id=track.get("id"),
            source=track.get("source"),
            attributes=dict(carried[int(shown.keyframe["frame"])]),
            keyframe=shown.is_keyframe,
        )
        for shown in track_frame_shapes(shapes, end)
        if shown.kind == CUBOID and shown.points is not None and len(shown.points) >= 9
    ]
