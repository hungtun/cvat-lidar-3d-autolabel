"""What the auto label pipeline was unsure about, as Auto QC hints typed with the guideline's issue types.

The guideline (section 3.1) gives a cuboid two attributes only, ``occluded`` and ``outside``, so the prelabels carry
nothing else. What the pipeline knows about a box that a reviewer should look at goes instead into hints stored with
the run (``CanonicalTrack.qc_hints``, kept in the run's ``predictions.jsonl``, never sent to CVAT); Auto QC finds
them again for the boxes nobody has edited yet (``app/pipeline/qc_hints.py``). Each hint has one of the guideline's
issue types (section 5):

* UNCERTAIN_CLASS: the pipeline's confidence in the track is among the lowest of the run;
* LOW_VISIBILITY: very few LiDAR points on the whole track, or a size that had to come from the class bounds;
* ATTRIBUTE_CHECK: boxes interpolated across a gap (hidden, or missed by the detector): position and ``occluded``;
* UNCERTAIN_TRACK: two pieces joined into one track, or a track started because the gap before it was doubtful.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.pose_frustum_runner import CuboidPrediction3D
from app.modules.lidar_3d.qc_rules import cvat_cuboid_to_box7, size_clamp_status
from app.modules.lidar_3d.track_occlusion import MARK_INTERP, MARK_JOINED, MARK_UNSURE_SPLIT

LOW_CONFIDENCE_SHARE = 0.15
LOW_CONFIDENCE_FLOOR = 0.10
LOW_CONFIDENCE_CAP = 0.40
SPARSE_MAX_PTS = 10

Items = Sequence[Tuple[int, CuboidPrediction3D]]   # (frame, prediction) of one track, in frame order


def low_confidence_cut(tracks: Sequence[Items]) -> float:
    """The confidence below which a track counts as unsure: the bottom share of the run's track means."""
    means = [float(np.mean([p.confidence for _f, p in items])) for items in tracks if items]
    if not means:
        return LOW_CONFIDENCE_FLOOR
    q = float(np.quantile(means, LOW_CONFIDENCE_SHARE))
    return min(LOW_CONFIDENCE_CAP, max(LOW_CONFIDENCE_FLOOR, q))


def _hint(frame: int, pred: CuboidPrediction3D, issue_type: str, message: str) -> Dict[str, Any]:
    p = pred.cuboid_points
    return {
        "frame": int(frame),
        "issue_type": issue_type,
        "message": message,
        "center": [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)],
    }


def track_hints(items: Items, low_conf_cut: float) -> List[Dict[str, Any]]:
    """Hints for one track (see the module docstring), at most one per kind except one per interpolated stretch."""
    if not items:
        return []
    cls = gl.guideline_class(items[0][1].cls_type) or items[0][1].cls_type
    hints: List[Dict[str, Any]] = []
    attrs = [(f, p, p.attributes or {}) for f, p in items]

    mean_conf = float(np.mean([p.confidence for _f, p in items]))
    if mean_conf < low_conf_cut:
        f, p = min(items, key=lambda fp: (fp[1].confidence, fp[0]))
        hints.append(_hint(f, p, gl.UNCERTAIN_CLASS,
                           f"Auto label không chắc đây là {cls} (độ tin cậy {mean_conf:.2f})"))

    seen = [(f, p) for f, p, a in attrs if a.get(MARK_INTERP) != "1"]
    if seen:
        f, p = max(seen, key=lambda fp: (fp[1].num_pts, -fp[0]))
        if p.num_pts < SPARSE_MAX_PTS:
            hints.append(_hint(f, p, gl.LOW_VISIBILITY,
                               f"Rất ít điểm LiDAR trên cả track (nhiều nhất {p.num_pts} điểm)"))
        else:
            for f2, p2 in seen:
                try:
                    clamped = size_clamp_status(p2.cls_type, cvat_cuboid_to_box7(p2.cuboid_points))
                except (IndexError, TypeError, ValueError):
                    continue
                if clamped in ("min", "max"):
                    hints.append(_hint(f2, p2, gl.LOW_VISIBILITY,
                                       "Kích thước lấy theo giới hạn của class, không theo điểm LiDAR"))
                    break

    run: List[Tuple[int, CuboidPrediction3D]] = []
    for f, p, a in attrs + [(None, None, {})]:
        if a.get(MARK_INTERP) == "1":
            run.append((f, p))
            continue
        if run:
            first, last = run[0][0], run[-1][0]
            span = f"frame {first}" if first == last else f"frame {first}–{last}"
            hints.append(_hint(first, run[0][1], gl.ATTRIBUTE_CHECK,
                               f"Box nội suy ở {span} (bị che hoặc detector bỏ sót): kiểm tra vị trí và occluded"))
            run = []

    for f, p, a in attrs:
        if a.get(MARK_JOINED) == "1":
            hints.append(_hint(f, p, gl.UNCERTAIN_TRACK,
                               f"Auto label nối hai mảnh track ở frame {f}: kiểm tra có cùng một vật không"))
        if a.get(MARK_UNSURE_SPLIT) == "1":
            hints.append(_hint(f, p, gl.UNCERTAIN_TRACK,
                               f"Track mới từ frame {f} vì không chắc là vật của track trước đó"))
    return hints
