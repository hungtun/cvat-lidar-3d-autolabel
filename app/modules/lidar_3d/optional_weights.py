"""Weights auto label runs without, but is worse without.

Neither file is in git nor in the backend image: they go in ``weights/`` next to the four required ones. The Azure
deploy workflow downloads Orient Anything from Hugging Face and the nuImages detector from the URL in the
``NUIMAGES_DET_WEIGHTS_URL`` secret (README, Fast Server Deploy). ``/api/health`` lists which are present and the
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
        "orient_anything_small_crop.pt",
        "Orient Anything, heading of standing vehicles from the camera",
        "heading of standing vehicles comes from the LiDAR only (mini_val 180-degree flips 9.6% -> 13.7%)",
    ),
)


def optional_weights_status(project_root: Path | str) -> Dict[str, bool]:
    """``{file: present}`` for every optional weight; an empty file counts as missing."""
    weights = Path(project_root).expanduser().resolve() / "weights"
    return {w.file: (weights / w.file).is_file() and (weights / w.file).stat().st_size > 0 for w in OPTIONAL_WEIGHTS}


def missing_optional_weights(project_root: Path | str) -> List[OptionalWeight]:
    status = optional_weights_status(project_root)
    return [w for w in OPTIONAL_WEIGHTS if not status[w.file]]
