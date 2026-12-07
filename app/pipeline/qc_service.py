"""Run Auto QC on the current annotations of a CVAT job (read-only)."""

from __future__ import annotations

import io
import logging
import zipfile
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from app.cvat.client import CVATClient
from app.modules.lidar_3d.pose_frustum_runner import _parse_pcd_bytes
from app.modules.lidar_3d.qc_rules import QCConfig, boxes_from_cvat_annotations, run_qc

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


def _job_last_frame(client: CVATClient, job_id: int) -> Optional[int]:
    """The job's last frame, so a track left open is checked up to it; None when CVAT does not say."""
    try:
        stop = client.get_job(job_id).get("stop_frame")
        return int(stop) if stop is not None else None
    except Exception as exc:  # noqa: BLE001 - QC still runs, only without the open tails
        logger.warning("QC: could not read the frame range of job %s: %s", job_id, exc)
        return None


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
) -> Dict[str, Any]:
    """Fetch the job's annotations, run every QC rule and return the report.

    Nothing is written back to CVAT. The ground rule downloads the point cloud of each
    annotated frame, capped at ``max_ground_frames`` frames (the first ones in order).

    ``annotations``, ``labels`` and ``points_for_frame`` let a caller that already has them (the QC dashboard,
    which reads frames through the tools' point cloud cache) skip downloading them again.
    """
    if annotations is None:
        annotations = client.get_job_annotations(job_id)
    if labels is None:
        labels = client.get_job_labels(job_id)
    label_names = {int(lbl["id"]): str(lbl["name"]) for lbl in labels}
    attribute_names = {
        int(attr["id"]): str(attr["name"]) for lbl in labels for attr in lbl.get("attributes") or []
    }
    boxes = boxes_from_cvat_annotations(
        annotations, label_names, attribute_names, last_frame=_job_last_frame(client, job_id),
    )

    given = points_for_frame
    points_for_frame = None
    ground_frames: list[int] = []
    if check_ground and boxes:
        ground_frames = sorted({b.frame for b in boxes})[: max(0, int(max_ground_frames))]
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

    report = run_qc(boxes, points_for_frame, cfg).to_dict()
    report["job_id"] = job_id
    report["ground_frames_checked"] = len(ground_frames)
    report["ground_frames_total"] = len({b.frame for b in boxes})
    return report
