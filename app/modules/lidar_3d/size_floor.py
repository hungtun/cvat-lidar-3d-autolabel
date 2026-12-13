"""Grow boxes that are smaller than their class prior, after tracking (docs/TRACKING.md, section 25).

The per-frame fitter floors a vehicle's length and width at 0.9 x prior and its height at 0.85 x prior, so a car
seen from one side keeps those floors: on mini_train three cars in four end at 4.16 x 1.78 x 1.39 m against a GT
median of 4.62 x 1.96 x 1.64 m, and the tracker's size lock (the median of the frames) keeps them. Raising the
floor inside the fitter also changes NMS, tracking and the heading vote, so it is raised here, on the final boxes:
the centre in bird's-eye view stays where it is (mAP and track ids do not move).

The height grows upward, keeping the bottom, except for ``centre_classes`` (grown about the centre) when the boxes'
bottoms have not been fitted to the road.

With the learned box model (FrustumPointNetLite) the car's size no longer stops at those floors, and a floor at the
prior width and height undoes a correct smaller prediction: only the length floor is left for cars.
``fixed_classes`` goes the other way, for classes made to a standard size that the model reads badly (barriers).
"""

from __future__ import annotations

import dataclasses
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d.pose_frustum_runner import (
    CuboidPrediction3D,
    box7_to_cvat_cuboid16,
    box7_to_heading_cuboid16,
)
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7


def floor_box_sizes(
    preds_by_frame: Mapping[int, List[CuboidPrediction3D]],
    priors: Mapping[str, Sequence[float]],
    factors: Mapping[str, Sequence[float]],
    centre_classes: Iterable[str] = (),
    fixed_classes: Iterable[str] = (),
) -> Tuple[Dict[int, List[CuboidPrediction3D]], int]:
    """Return the boxes with L / W / H raised to at least ``factor x prior`` per class, and how many changed.

    ``factors[cls]`` is ``(l, w, h)``; 0 leaves that dimension alone. Classes without factors or prior are kept.
    Boxes of ``fixed_classes`` get the prior itself, larger or smaller.
    """
    centre = set(centre_classes)
    fixed = set(fixed_classes)
    out: Dict[int, List[CuboidPrediction3D]] = {}
    changed = 0
    for f, preds in preds_by_frame.items():
        row: List[CuboidPrediction3D] = []
        for p in preds:
            fac = factors.get(p.cls_type)
            prior = priors.get(p.cls_type)
            if prior is None or not (fac or p.cls_type in fixed):
                row.append(p)
                continue
            box = np.asarray(cvat_cuboid_to_box7(p.cuboid_points), dtype=np.float64)
            if p.cls_type in fixed:
                new = [float(prior[k]) for k in range(3)]
            else:
                new = [max(float(box[3 + k]), float(fac[k]) * float(prior[k])) for k in range(3)]
            if all(abs(new[k] - box[3 + k]) < 1e-6 for k in range(3)):
                row.append(p)
                continue
            if p.cls_type not in centre:
                box[2] += 0.5 * (new[2] - box[5])
            box[3:6] = new
            points = list(box7_to_cvat_cuboid16(box))
            points[3:5] = list(p.cuboid_points[3:5])  # keep the road's roll and pitch (ground fit)
            row.append(
                dataclasses.replace(
                    p,
                    cuboid_points=points,
                    heading_points=box7_to_heading_cuboid16(box) if p.heading_points is not None else None,
                )
            )
            changed += 1
        out[f] = row
    return out, changed
