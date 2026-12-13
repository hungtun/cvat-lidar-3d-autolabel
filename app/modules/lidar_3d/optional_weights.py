"""Weights auto label runs without, but is worse without.

None of them is in git nor in the backend image: they go in ``weights/`` next to the four required ones. The two
``clean_1212`` files are the ones ``nuscenes_tuned_config.json`` names; the Azure deploy workflow does not fetch them
yet, only the nuImages detector, from the URL in the ``NUIMAGES_DET_WEIGHTS_URL`` secret (README, Fast Server Deploy),
and Orient Anything, which this config no longer uses. ``/api/health`` lists which are present and the
run preflight warns about the missing ones, so a server without them does not just label worse in silence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class OptionalWeight:
    file: str          # under weights/
    role: str
    without: str       # what auto label does without it, with the measured cost


OPTIONAL_WEIGHTS = (
    OptionalWeight(
        "nuimages_det_yolov8s.pt",
        "barrier / construction vehicle detector trained on nuImages",
        "barrier and construction vehicle fall back to YOLO-World (mini_train barrier AP 0.61 -> 0.22, "
        "construction vehicle 0.15 -> 0)",
    ),
    OptionalWeight(
        "clean_1212/frustum_pointnet_lite.onnx",
        "Frustum-PointNet Lite, 3D box of seven classes",
        "boxes come from the geometric fitter only (mini_val mAP 0.754 -> 0.700)",
    ),
    OptionalWeight(
        "clean_1212/heading_2d_letterbox.onnx",
        "letterbox heading model, heading of standing objects from the camera",
        "heading of standing objects comes from the LiDAR only, with more 180-degree flips",
    ),
)


def optional_weights_status(project_root: Path | str) -> Dict[str, bool]:
    """``{file: present}`` for every optional weight; an empty file counts as missing."""
    weights = Path(project_root).expanduser().resolve() / "weights"
    return {w.file: (weights / w.file).is_file() and (weights / w.file).stat().st_size > 0 for w in OPTIONAL_WEIGHTS}


def missing_optional_weights(project_root: Path | str) -> List[OptionalWeight]:
    status = optional_weights_status(project_root)
    return [w for w in OPTIONAL_WEIGHTS if not status[w.file]]
