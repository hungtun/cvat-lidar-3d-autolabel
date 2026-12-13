"""QC overview of one CVAT job for the Auto Label dashboard (docs/BAO_CAO_HE_THONG.md, section 5.3).

One read-only report that puts together what is otherwise spread over three places:

* **Errors by the guideline's reviewer criteria** (taxonomy, cuboid, heading, size, track): the Auto QC issues on
  the job's current annotations, plus the track pairs CheckID suspects of being one object under two IDs; and how
  many cases there are of each issue type to raise with the mentor (guideline section 5).
* **How much auto label needed fixing**: CVAT turns an object's source from ``auto`` into ``semi-auto`` as soon
  as anyone edits it (cvat-core ``computeNewSource``), our tools included, so the share of ``semi-auto`` among
  the objects auto label made is the share that needed a fix.
* **Review time**: the per-box timing the CVAT UI logs (``review_log.summarize``).
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.cvat.client import CVATClient
from app.modules.lidar_3d import guideline as gl
from app.modules.lidar_3d.tools.base import ToolBox, by_frame, by_object
from app.modules.lidar_3d.tools.check_id import CheckIdStore, check_id
from app.modules.lidar_3d.tools.pointcloud_cache import FrameDataError, PointCloudCache
from app.pipeline.qc_service import run_job_qc
from app.pipeline.review_log import ReviewLogStore, summarize

logger = logging.getLogger(__name__)

# Rows of the dashboard: the guideline's reviewer criteria (section 7), each counting the Auto QC issues under it.
CRITERION_ROWS = (
    ("taxonomy", gl.TAXONOMY),
    ("cuboid", gl.CUBOID),
    ("heading", gl.HEADING),
    ("size", gl.SIZE),
    ("track", gl.TRACK),
)
TOP_PAIRS = 5


def _angle_lerp(a: float, b: float, t: float) -> float:
    d = (b - a + math.pi) % (2.0 * math.pi) - math.pi
    return a + d * t


def _interpolate(left: List[float], right: List[float], t: float) -> List[float]:
    """CVAT's 3D cuboid interpolation: linear for every value, the shortest turn for the three angles."""
    out = [lv + (rv - lv) * t for lv, rv in zip(left, right)]
    for i in (3, 4, 5):
        out[i] = _angle_lerp(left[i], right[i], t)
    return out


def track_boxes(annotations: Dict[str, Any], label_names: Dict[int, str], stop_frame: int) -> List[ToolBox]:
    """One box per frame for every cuboid track, as the CVAT UI shows it.

    A track is visible from a keyframe until an ``outside`` keyframe (or the end of the job); between two
    visible keyframes it is interpolated, otherwise it holds its last keyframe.
    """
    out: List[ToolBox] = []
    for track in annotations.get("tracks") or []:
        shapes = sorted(
            (s for s in track.get("shapes") or [] if s.get("type") == "cuboid" and len(s.get("points") or []) >= 9),
            key=lambda s: int(s["frame"]),
        )
        if not shapes:
            continue
        tid = int(track["id"])
        label = label_names.get(int(track.get("label_id", -1)), str(track.get("label_id")))
        for i, shape in enumerate(shapes):
            if shape.get("outside"):
                continue
            start = int(shape["frame"])
            nxt = shapes[i + 1] if i + 1 < len(shapes) else None
            end = int(nxt["frame"]) - 1 if nxt is not None else int(stop_frame)
            left = [float(v) for v in shape["points"]]
            for f in range(start, end + 1):
                if f == start or nxt is None or nxt.get("outside"):
                    pts = left
                else:
                    t = (f - start) / float(int(nxt["frame"]) - start)
                    pts = _interpolate(left, [float(v) for v in nxt["points"]], t)
                out.append(ToolBox(tid, label, f, pts[:16], server_id=tid))
    return out


def object_sources(annotations: Dict[str, Any]) -> Dict[str, int]:
    """Objects (tracks and shapes) by CVAT source. Grouped shapes (a box and its heading pointer) count once."""
    counts: Dict[str, int] = {}
    seen_groups = set()
    for shape in annotations.get("shapes") or []:
        group = int(shape.get("group") or 0)
        if group > 0:
            key = (int(shape.get("frame", -1)), group)
            if key in seen_groups:
                continue
            seen_groups.add(key)
        src = str(shape.get("source") or "unknown").lower()
        counts[src] = counts.get(src, 0) + 1
    for track in annotations.get("tracks") or []:
        src = str(track.get("source") or "unknown").lower()
        counts[src] = counts.get(src, 0) + 1
    return counts


def _frames_of(issues: List[Dict[str, Any]], criterion: str) -> List[int]:
    return sorted({int(i["frame"]) for i in issues if i.get("criterion") == criterion})


def job_dashboard(
    client: CVATClient,
    job_id: int,
    *,
    clouds: PointCloudCache,
    workspaces_dir: Path,
    check_ground: bool = True,
    max_ground_frames: int = 60,
    frame_dt: float = 0.5,
) -> Dict[str, Any]:
    """The QC overview of a job (see the module docstring). Nothing is written to CVAT."""
    started = time.perf_counter()
    job = client.get_job(job_id)
    stop_frame = int(job.get("stop_frame", 0))
    annotations = client.get_job_annotations(job_id)
    labels = client.get_job_labels(job_id)
    label_names = {int(lbl["id"]): str(lbl["name"]) for lbl in labels}
    notes: List[str] = []

    boxes = track_boxes(annotations, label_names, stop_frame)
    loaded: Dict[int, Any] = {}
    if boxes or annotations.get("shapes"):
        try:
            # The whole job at once: CheckID needs every pose, and chunks make this one or two requests.
            loaded = clouds.get_many(job_id, range(int(job.get("start_frame", 0)), stop_frame + 1))
        except FrameDataError as exc:
            notes.append(f"Point clouds not loaded ({exc}): ground and CheckID are left out.")

    def points_for_frame(frame: int) -> Optional[np.ndarray]:
        cloud = loaded.get(int(frame))
        return None if cloud is None else np.asarray(cloud.points, dtype=np.float64)

    qc = run_job_qc(
        client, job_id, check_ground=check_ground and bool(loaded), max_ground_frames=max_ground_frames,
        annotations=annotations, labels=labels, points_for_frame=points_for_frame if loaded else None,
        workspaces_dir=workspaces_dir, task_id=job.get("task_id"),
    )
    issues = qc.get("issues", [])
    by_rule = qc.get("by_rule", {})
    by_criterion = qc.get("by_criterion", {})
    rows = [
        {"key": key, "title": title, "count": by_criterion.get(title, 0), "frames": _frames_of(issues, title)}
        for key, title in CRITERION_ROWS
    ]

    pairs: List[Dict[str, Any]] = []
    chains: List[Dict[str, Any]] = []
    if loaded:
        result = check_id(by_object(boxes), loaded, others=by_frame(boxes),
                          reviewed=CheckIdStore(workspaces_dir).read(job_id), dt=frame_dt)
        pairs, chains = result["pairs"], result["chains"]
    rows.append({
        "key": "id_switch", "title": f"Possible ID switch (CheckID, {gl.UNCERTAIN_TRACK})", "count": len(pairs),
        "frames": sorted({int(p["to_frame"]) for p in pairs}),
    })
    by_issue_type = dict(qc.get("by_issue_type", {}))
    by_issue_type[gl.UNCERTAIN_TRACK] = by_issue_type.get(gl.UNCERTAIN_TRACK, 0) + len(pairs)

    sources = object_sources(annotations)
    auto = sources.get("auto", 0)
    edited = sources.get("semi-auto", 0)
    review = summarize(ReviewLogStore(workspaces_dir).read(job_id))

    return {
        "job_id": job_id,
        "frames": [int(job.get("start_frame", 0)), stop_frame],
        "issues": rows,
        "qc": {
            "box_count": qc.get("box_count", 0),
            "flags": qc.get("flags", {}),
            "by_rule": by_rule,
            "by_criterion": by_criterion,
            "by_issue_type": by_issue_type,
            "ground_checked": qc.get("ground_checked", False),
            "ground_frames_checked": qc.get("ground_frames_checked", 0),
        },
        "check_id": {"pairs": len(pairs), "chains": len(chains), "top": pairs[:TOP_PAIRS]},
        "objects": {
            "total": sum(sources.values()),
            "by_source": sources,
            "from_auto_label": auto + edited,
            "edited_after_auto_label": edited,
            "edited_share": round(edited / (auto + edited), 4) if auto + edited else None,
        },
        "review": {
            "boxes": review.get("boxes"),
            "median_s": review.get("median_s"),
            "mean_s": review.get("mean_s"),
            "total_s": review.get("total_s"),
            "accepted_without_edit": review.get("accepted_without_edit"),
            "by_source": review.get("by_source", {}),
        },
        "notes": notes,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
    }
