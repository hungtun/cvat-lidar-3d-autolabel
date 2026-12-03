"""Sparse keyframes for 3D cuboid tracks, matched to how CVAT interpolates them.

CVAT fills every frame between two keyframes of a 3D cuboid track by moving each value
linearly, the three angles along the shortest arc. When every observed frame is written
as a keyframe, a reviewer who fixes a wrong size or heading has to fix it again in every
frame. :func:`select_keyframes` keeps only the frames CVAT cannot rebuild from the frames
around them within a tolerance (Ramer-Douglas-Peucker on the box sequence), so the
reviewer checks a few keyframes and an edit on one carries over to the frames around it.

The rebuilt boxes come from :func:`app.cvat.track_interpolation.interpolate_cuboid`, which
mirrors CVAT's own cuboid interpolation, so the drift measured here is the drift a reviewer
sees in CVAT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

from app.cvat.track_interpolation import Points, interpolate_cuboid

DEFAULT_CENTER_M = 0.20
_YAW_DEG_PER_CENTER_M = 25.0   # 5 degrees at the default 0.20 m
_SIZE_PER_CENTER = 0.5         # 0.10 m at the default 0.20 m


@dataclass(frozen=True)
class KeyframeTolerance:
    """How far CVAT's rebuilt box may drift from the pipeline's box before a keyframe is kept."""

    center_m: float = DEFAULT_CENTER_M
    yaw_deg: float = DEFAULT_CENTER_M * _YAW_DEG_PER_CENTER_M
    size_m: float = DEFAULT_CENTER_M * _SIZE_PER_CENTER

    def __post_init__(self) -> None:
        if min(self.center_m, self.yaw_deg, self.size_m) <= 0.0:
            raise ValueError("Keyframe tolerances must be positive.")

    @classmethod
    def scaled(cls, center_m: float) -> "KeyframeTolerance":
        """One knob: the center tolerance, with heading and size tolerances in the default ratio."""
        return cls(
            center_m=center_m,
            yaw_deg=center_m * _YAW_DEG_PER_CENTER_M,
            size_m=center_m * _SIZE_PER_CENTER,
        )


def _angle_gap_deg(a: float, b: float) -> float:
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


def _drift(rebuilt: Points, actual: Points, tol: KeyframeTolerance) -> float:
    """Drift of a rebuilt box from the actual one, in tolerances (1.0 = exactly at the limit)."""
    center = math.dist([float(v) for v in rebuilt[0:3]], [float(v) for v in actual[0:3]])
    angle = max(_angle_gap_deg(float(rebuilt[i]), float(actual[i])) for i in range(3, 6))
    size = max(abs(float(rebuilt[i]) - float(actual[i])) for i in range(6, 9))
    return max(center / tol.center_m, angle / tol.yaw_deg, size / tol.size_m)


def _check_run(frames: Sequence[int], points: Sequence[Points]) -> None:
    if len(frames) != len(points):
        raise ValueError("Need one box per frame.")
    if any(b <= a for a, b in zip(frames, frames[1:])):
        raise ValueError("Frames must be strictly increasing.")


def _worst_between(
    frames: Sequence[int], points: Sequence[Points], lo: int, hi: int, tol: KeyframeTolerance,
) -> Tuple[int, float]:
    """The box between keyframes ``lo`` and ``hi`` that CVAT rebuilds worst, and its drift."""
    worst_idx, worst = -1, 0.0
    span = frames[hi] - frames[lo]
    for k in range(lo + 1, hi):
        rebuilt = interpolate_cuboid(points[lo], points[hi], (frames[k] - frames[lo]) / span)
        drift = _drift(rebuilt, points[k], tol)
        if drift > worst:
            worst_idx, worst = k, drift
    return worst_idx, worst


def select_keyframes(
    frames: Sequence[int],
    points: Sequence[Points],
    tol: KeyframeTolerance = KeyframeTolerance(),
    must_keep: Iterable[int] = (),
) -> List[int]:
    """Indices of the boxes to write as keyframes for one visible run of a track.

    ``frames`` are the run's frame numbers (strictly increasing, no outside gap inside) and
    ``points`` the CVAT cuboid points of each frame. The first and last box and the
    ``must_keep`` indices are always kept. Between two kept boxes, the box CVAT would
    rebuild worst is kept while it drifts past ``tol``.
    """
    _check_run(frames, points)
    n = len(frames)
    if n == 0:
        return []
    keep = {0, n - 1} | {i for i in must_keep if 0 <= i < n}
    anchors = sorted(keep)
    pending = list(zip(anchors, anchors[1:]))
    while pending:
        lo, hi = pending.pop()
        if hi - lo < 2:
            continue
        idx, drift = _worst_between(frames, points, lo, hi, tol)
        if drift > 1.0:
            keep.add(idx)
            pending += [(lo, idx), (idx, hi)]
    return sorted(keep)


def max_tolerance_excess(
    frames: Sequence[int],
    points: Sequence[Points],
    kept: Sequence[int],
    tol: KeyframeTolerance = KeyframeTolerance(),
) -> float:
    """Worst drift (in tolerances) of the boxes CVAT rebuilds when only ``kept`` are keyframes."""
    _check_run(frames, points)
    anchors = sorted(set(kept))
    worst = 0.0
    for lo, hi in zip(anchors, anchors[1:]):
        worst = max(worst, _worst_between(frames, points, lo, hi, tol)[1])
    return worst
