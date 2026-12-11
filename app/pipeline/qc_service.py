"""Run Auto QC on the current annotations of a CVAT job (read-only)."""

from __future__ import annotations

import io
import logging
import zipfile
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from app.cvat.client import CVATClient
from app.modules.lidar_3d.pose_frustum_runner import _parse_pcd_bytes
from pathlib import Path

from app.modules.lidar_3d.qc_rules import (
    QCConfig,
    boxes_from_cvat_annotations,
    check_open_tracks,
    check_track_gaps,
    open_track_tails,
    run_qc,
)
from app.pipeline.qc_hints import load_task_hints

logger = logging.getLogger(__name__)

DEFAULT_MAX_GROUND_FRAMES = 60


def _points_from_frame_bytes(raw: bytes) -> Optional[np.ndarray]:
    """Point cloud ``(N, 3)`` from a CVAT frame payload (a .pcd, or a zip holding one)."""
    if raw[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
                member = next((n for n in zf.namelist() if n.lower().endswith(".pcd")), None)
                if member is None:
                    return None
                raw = zf.read(member)
        except zipfile.BadZipFile:
            return None
    # Headers can be long: nuScenes frames carry the calibration of six cameras.
    if b"\nDATA " not in raw[:262144]:
        return None
    pts, _calib = _parse_pcd_bytes(raw)
    if pts is None or len(pts) == 0:
        return None
    return np.asarray(pts[:, :3], dtype=np.float64)


def run_job_qc(
    client: CVATClient,
    job_id: int,
    *,
    check_ground: bool = True,
    max_ground_frames: int = DEFAULT_MAX_GROUND_FRAMES,
    cfg: Optional[QCConfig] = None,
    annotations: Optional[Dict[str, Any]] = None,
    labels: Optional[List[Dict[str, Any]]] = None,
    points_for_frame: Optional[Callable[[int], Optional[np.ndarray]]] = None,
    workspaces_dir: Optional[Path] = None,
    task_id: Optional[int] = None,
    stop_frame: Optional[int] = None,
) -> Dict[str, Any]:
    """Fetch the job's annotations, run every QC rule and return the report.

    Nothing is written back to CVAT. The rules that need points download the point cloud of each
    frame CVAT shows a box on, capped at ``max_ground_frames`` frames (the first ones in order).

    ``annotations``, ``labels`` and ``points_for_frame`` let a caller that already has them (the QC dashboard,
    which reads frames through the tools' point cloud cache) skip downloading them again.

    With ``workspaces_dir`` the hints of the task's current auto label upload are checked too (``qc_hints.py``).
    ``stop_frame`` (the job's last frame, for tracks that never end) and ``task_id`` save looking the job up.
    """
    if annotations is None:
        annotations = client.get_job_annotations(job_id)
    if labels is None:
        labels = client.get_job_labels(job_id)
    job: Optional[Dict[str, Any]] = None
    if stop_frame is None or (workspaces_dir is not None and task_id is None):
        try:
            job = client.get_job(job_id)
        except Exception as exc:  # noqa: BLE001 - QC runs without the track ends and the hints
            logger.warning("QC: job %s not read: %s", job_id, exc)
    if stop_frame is None and job is not None and job.get("stop_frame") is not None:
        stop_frame = int(job["stop_frame"])
    label_names = {int(lbl["id"]): str(lbl["name"]) for lbl in labels}
    attribute_names = {
        int(attr["id"]): str(attr["name"]) for lbl in labels for attr in lbl.get("attributes") or []
    }
    boxes = boxes_from_cvat_annotations(annotations, label_names, attribute_names)
    tails = open_track_tails(annotations, stop_frame) if stop_frame is not None else []
    shown_frames = {b.frame for b in boxes} | {
        f for _track, last in tails for f in range(int(last["frame"]) + 1, int(stop_frame) + 1)
    }

    given = points_for_frame
    points_for_frame = None
    ground_frames: list[int] = []
    if check_ground and boxes:
        ground_frames = sorted(shown_frames)[: max(0, int(max_ground_frames))]
        allowed = set(ground_frames)
        cache: Dict[int, Optional[np.ndarray]] = {}

        def points_for_frame(frame: int) -> Optional[np.ndarray]:
            if given is not None:
                return given(frame) if frame in allowed else None
            if frame not in allowed:
                return None
            if frame not in cache:
                try:
                    cache[frame] = _points_from_frame_bytes(client.download_job_frame(job_id, frame))
                except Exception as exc:  # noqa: BLE001 - one bad frame must not stop QC
                    logger.warning("QC: could not load points for job %s frame %s: %s", job_id, frame, exc)
                    cache[frame] = None
            return cache[frame]

    hints: List[Dict[str, Any]] = []
    if workspaces_dir is not None:
        try:
            tid = task_id if task_id is not None else int(job["task_id"])  # type: ignore[index]
            hints = load_task_hints(Path(workspaces_dir), tid)
        except Exception as exc:  # noqa: BLE001 - QC runs without the hints
            logger.warning("QC: auto label hints of job %s not loaded: %s", job_id, exc)
    extra = check_track_gaps(annotations, label_names, cfg)
    if stop_frame is not None:
        extra += check_open_tracks(annotations, label_names, stop_frame, points_for_frame, cfg)
    report = run_qc(boxes, points_for_frame, cfg, hints=hints, extra_issues=extra).to_dict()
    report["job_id"] = job_id
    report["ground_frames_checked"] = len(ground_frames)
    report["ground_frames_total"] = len(shown_frames)
    # False when the job's last frame was not known: tracks that never end were not looked for.
    report["track_ends_checked"] = stop_frame is not None
    return report
