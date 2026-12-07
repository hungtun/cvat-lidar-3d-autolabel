"""Which box a CVAT 3D cuboid track shows on each frame.

CVAT stores a track as keyframes and fills in the frames between them itself: every cuboid
value (``[x, y, z, rx, ry, rz, l, w, h, 0 x 7]``) moves linearly and the three angles take the
shorter way round. A visible keyframe stays on screen until the next keyframe, the last one
until the end of the task, and nothing is shown from an outside keyframe until the next
visible one.

:func:`interpolate_cuboid` mirrors ``CuboidTrack.interpolatePosition`` in cvat-core 2.81 (the
server's ``simple_3d_interpolation`` gives the same boxes), so the boxes computed here are the
boxes an annotator sees.
"""

from __future__ import annotations

import math
from typing import Any, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

CUBOID = "cuboid"

Points = Sequence[float]


class ShownShape(NamedTuple):
    """The shape CVAT shows on one frame of a track."""

    frame: int
    kind: str                        # CVAT shape type, e.g. "cuboid"
    points: Optional[List[float]]    # None between keyframes of a 2D type: not rebuilt here
    keyframe: Mapping[str, Any]      # the keyframe CVAT takes this frame's attributes and occluded flag from

    @property
    def is_keyframe(self) -> bool:
        return self.frame == int(self.keyframe["frame"])


def _cvat_angle_diff_deg(right: float, left: float) -> float:
    """cvat-core ``findAngleDiff``: signed shortest arc from ``left`` to ``right``, in (-180, 180]."""
    diff = math.fmod((right - left) + 180.0, 360.0) - 180.0   # fmod keeps the sign, like JS %
    if diff <= -180.0:
        diff += 360.0
    return diff


def _cvat_angle_deg(angle_rad: float) -> float:
    """CVAT maps a negative angle into [0, 2pi) before interpolating, then works in degrees."""
    return math.degrees(angle_rad + 2.0 * math.pi if angle_rad < 0.0 else angle_rad)


def interpolate_cuboid(left: Points, right: Points, offset: float) -> List[float]:
    """The box CVAT shows ``offset`` (0..1) of the way from one track keyframe to the next."""
    if len(left) != len(right):
        raise ValueError("Both keyframes need the same number of cuboid values.")
    out = [float(a) + (float(b) - float(a)) * offset for a, b in zip(left, right)]
    for i in range(3, 6):
        a0, a1 = _cvat_angle_deg(float(left[i])), _cvat_angle_deg(float(right[i]))
        angle = math.radians(a0 + _cvat_angle_diff_deg(a1, a0) * offset)
        out[i] = angle - 2.0 * math.pi if angle > math.pi else angle
    return out


def frames_between_keyframes(
    keyframes: Sequence[Tuple[int, Points, bool]],
) -> Iterator[Tuple[int, List[float], int]]:
    """The boxes CVAT shows between the keyframes of a 3D cuboid track.

    ``keyframes`` are ``(frame, points, outside)`` sorted by frame. Yields ``(frame, points,
    left)`` for every frame strictly between a visible keyframe and the next keyframe,
    ``left`` being the index of the keyframe the box comes from (CVAT carries its
    attributes over). Nothing is shown after an outside keyframe, and frames after the
    last keyframe are left out.
    """
    for i, ((f0, p0, outside0), (f1, p1, _outside1)) in enumerate(zip(keyframes, keyframes[1:])):
        if outside0 or f1 - f0 < 2:
            continue
        for frame in range(f0 + 1, f1):
            yield frame, interpolate_cuboid(p0, p1, (frame - f0) / (f1 - f0)), i


def _shape_points(shape: Mapping[str, Any]) -> List[float]:
    return [float(v) for v in shape.get("points") or []]


def track_frame_shapes(shapes: Sequence[Mapping[str, Any]], last_frame: int) -> Iterator[ShownShape]:
    """Every frame up to ``last_frame`` on which a CVAT track shows a shape, in frame order.

    ``shapes`` are the track's keyframes as CVAT returns them (``frame``, ``type``, ``points``,
    ``outside``, ``attributes``). Each visible keyframe comes as stored, the frames up to the
    next keyframe are filled in the way CVAT does for cuboids, and a visible last keyframe is
    repeated until ``last_frame``. Between two keyframes of another shape type the frame is
    still yielded but ``points`` is None, because 2D interpolation is not rebuilt here.
    """
    keyframes = sorted(
        (s for s in shapes if int(s.get("frame", -1)) >= 0), key=lambda s: int(s["frame"]),
    )
    for i, keyframe in enumerate(keyframes):
        if keyframe.get("outside", False):
            continue
        frame, kind, points = int(keyframe["frame"]), str(keyframe.get("type") or ""), _shape_points(keyframe)
        if i + 1 == len(keyframes):
            for f in range(frame, last_frame + 1):
                yield ShownShape(f, kind, points, keyframe)
            continue
        following = keyframes[i + 1]
        end, target = int(following["frame"]), _shape_points(following)
        rebuild = kind == CUBOID and str(following.get("type") or "") == CUBOID and len(target) == len(points)
        for f in range(frame, min(end, last_frame + 1)):
            if f == frame:
                yield ShownShape(f, kind, points, keyframe)
            elif rebuild:
                yield ShownShape(f, kind, interpolate_cuboid(points, target, (f - frame) / (end - frame)), keyframe)
            else:
                yield ShownShape(f, kind, None, keyframe)
