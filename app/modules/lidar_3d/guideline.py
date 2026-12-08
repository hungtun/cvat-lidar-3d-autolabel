"""The team's 3D cuboid annotation guideline (3D_Cuboid_Annotation_Guideline_V1), as data.

One place for what the auto label output, Auto QC, the guideline ground truth and its scoring all follow:

* section 2: exactly 8 classes with these names; bicycles and motorcycles, parked or ridden (rider inside the box),
  are one class, Two_wheels; traffic cones are not labelled;
* reviewer criteria (section 7): range per class group (vehicle 50 m, vulnerable road user 40 m, barrier 30 m);
* section 3: size error allowed: vehicle 5 %, vulnerable road user and static object 10 %;
* section 4.1 / 4.2: a track keeps its size within 5 %; hidden for at most 6 keyframes keeps the id (interpolated,
  occluded), longer ends the track;
* section 4.3: the size reference table;
* section 5: the issue types an unsure case is raised with;
* section 7: the reviewer's criteria.

nuScenes class names (what the pipeline works with) map onto the guideline classes with :func:`guideline_class`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

CLASSES: Tuple[str, ...] = (
    "Car", "Truck", "Trailer", "Bus", "Construction_vehicle", "Pedestrian", "Two_wheels", "Barrier",
)

# Pipeline (nuScenes) class -> guideline class; a class not here (traffic_cone) is not labelled.
FROM_NUSCENES: Dict[str, str] = {
    "car": "Car",
    "truck": "Truck",
    "trailer": "Trailer",
    "bus": "Bus",
    "construction_vehicle": "Construction_vehicle",
    "pedestrian": "Pedestrian",
    "motorcycle": "Two_wheels",
    "bicycle": "Two_wheels",
    "barrier": "Barrier",
}

VEHICLES = ("Car", "Truck", "Trailer", "Bus", "Construction_vehicle")
VULNERABLE = ("Pedestrian", "Two_wheels")
STATIC = ("Barrier",)

RANGE_M: Dict[str, float] = {
    **{c: 50.0 for c in VEHICLES},
    **{c: 40.0 for c in VULNERABLE},
    "Barrier": 30.0,
}

MAX_OCCLUDED_FRAMES = 6       # 4.2: hidden longer than this ends the track
TRACK_SIZE_LOCK = 0.05        # 4.1: L / W / H within 5 % along a track
FRAME_DT_S = 0.5


def size_tolerance(cls: str) -> float:
    """Section 3: allowed size error, vehicle 5 %, vulnerable road user and static object 10 %."""
    return 0.05 if guideline_class(cls) in VEHICLES else 0.10


# 4.3: (length, width, height) ranges in m, one row per kind of object. A barrier's length runs along the barrier.
SIZE_TABLE: Dict[str, Tuple[Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]], ...]] = {
    "Car": (((3.8, 5.0), (1.70, 1.90), (1.40, 1.60)), ((4.4, 5.3), (1.80, 2.10), (1.65, 2.10))),
    "Truck": (
        ((5.2, 6.2), (1.85, 2.10), (1.80, 2.00)),
        ((5.5, 9.0), (2.00, 2.55), (2.40, 3.50)),
        ((6.0, 12.0), (2.40, 2.60), (3.00, 4.00)),
    ),
    "Trailer": (((8.0, 16.0), (2.50, 2.60), (3.50, 4.10)), ((2.0, 5.0), (1.50, 2.20), (0.80, 2.50))),
    "Bus": (((10.0, 12.5), (2.50, 2.60), (3.00, 3.50)), ((17.0, 18.5), (2.50, 2.60), (3.00, 3.40))),
    "Construction_vehicle": (((4.0, 12.0), (2.00, 3.20), (2.50, 4.00)),),
    "Pedestrian": (((0.4, 0.9), (0.5, 0.9), (1.50, 1.95)), ((0.3, 0.6), (0.3, 0.6), (0.90, 1.40))),
    "Two_wheels": (
        ((1.6, 1.9), (0.50, 0.70), (1.60, 1.90)),
        ((1.8, 2.3), (0.70, 0.95), (1.40, 1.80)),
        ((1.6, 2.2), (0.50, 0.90), (1.00, 1.30)),
    ),
    "Barrier": (((1.0, 3.0), (0.40, 0.70), (0.80, 1.10)),),
}

# Section 5: the issue types an unsure case is raised with.
UNCERTAIN_CLASS = "UNCERTAIN_CLASS"      # car or truck; truck or construction vehicle; temporary barrier or not
UNCERTAIN_SCOPE = "UNCERTAIN_SCOPE"      # near the range limit; too few points
ATTRIBUTE_CHECK = "ATTRIBUTE_CHECK"      # occluded / outside unsure
UNCERTAIN_TRACK = "UNCERTAIN_TRACK"      # same object after an occlusion or not
LOW_VISIBILITY = "LOW_VISIBILITY"        # night, rain, glare, far, very few LiDAR points
ISSUE_TYPES = (UNCERTAIN_CLASS, UNCERTAIN_SCOPE, ATTRIBUTE_CHECK, UNCERTAIN_TRACK, LOW_VISIBILITY)

# Section 7: what the reviewer checks.
TAXONOMY = "Taxonomy & Completeness"
CUBOID = "Cuboid Accuracy"
HEADING = "Heading & Yaw"
SIZE = "Size Consistency"
TRACK = "Track ID & Interpolation"
CRITERIA = (TAXONOMY, CUBOID, HEADING, SIZE, TRACK)


def guideline_class(name: str) -> Optional[str]:
    """The guideline class of a pipeline (nuScenes) or CVAT label name; None when it is not one of the 8."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    for c in CLASSES:
        if key == c.lower():
            return c
    if key in FROM_NUSCENES:
        return FROM_NUSCENES[key]
    aliases = {
        "two_wheel": "Two_wheels", "two_wheeler": "Two_wheels", "cyclist": "Two_wheels", "motorbike": "Two_wheels",
        "bike": "Two_wheels", "construction": "Construction_vehicle", "person": "Pedestrian",
    }
    return aliases.get(key)


def size_in_table(cls: str, lwh: Tuple[float, float, float], tol: Optional[float] = None) -> bool:
    """True when (l, w, h) fits one row of the 4.3 table, each range widened by the class's tolerance."""
    c = guideline_class(cls)
    rows = SIZE_TABLE.get(c or "")
    if not rows:
        return True
    t = size_tolerance(c) if tol is None else tol
    if c == "Barrier":
        # The box's heading runs across the barrier (3.0, the team's choice), so its length is the thickness:
        # compare the long side with the table's length and the short side with its width.
        lwh = (max(lwh[0], lwh[1]), min(lwh[0], lwh[1]), lwh[2])
    return any(
        all(lo * (1.0 - t) <= float(v) <= hi * (1.0 + t) for v, (lo, hi) in zip(lwh, row)) for row in rows
    )
