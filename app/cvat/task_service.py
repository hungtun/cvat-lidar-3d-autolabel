"""CVAT task & job metadata normalization service."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.enums import DataType
from app.cvat.client import CVATClient

logger = logging.getLogger(__name__)


class CVATAttributeSpec(BaseModel):
    """CVAT label attribute definition."""

    id: int
    name: str
    input_type: str = "text"
    mutable: bool = False
    values: List[str] = Field(default_factory=list)
    default_value: str = ""


class CVATSublabelInfo(BaseModel):
    """Skeleton child sublabel definition."""

    id: int
    name: str
    color: str = ""
    type: str = "points"
    attributes: List[CVATAttributeSpec] = Field(default_factory=list)


class CVATLabelInfo(BaseModel):
    """Task label schema normalized from CVAT API."""

    id: int
    name: str
    color: str = ""
    type: str = "any"
    attributes: List[CVATAttributeSpec] = Field(default_factory=list)
    sublabels: List[CVATSublabelInfo] = Field(default_factory=list)


class ExistingAnnotationSummary(BaseModel):
    """Counts and frame coverage of existing annotations on the target CVAT task."""

    shapes_count: int = 0
    tracks_count: int = 0
    tags_count: int = 0
    total_count: int = 0
    auto_count: int = 0
    manual_count: int = 0
    annotated_frames: List[int] = Field(default_factory=list)
    from_job_fallback: bool = False


class TaskMetadata(BaseModel):
    """Unified CVAT task summary passed to CapabilityRegistry and the UI."""

    task_id: int
    task_name: str
    project_id: Optional[int] = None
    data_id: Optional[int] = None
    job_id: Optional[int] = None
    job_start_frame: Optional[int] = None
    job_stop_frame: Optional[int] = None
    job_only_access: bool = False
    dimension: str = "2d"
    mode: str = "annotation"
    data_type: DataType
    total_frames: int
    active_frames: List[int]
    deleted_frames: List[int] = Field(default_factory=list)
    frame_sizes: Dict[int, Tuple[int, int]] = Field(default_factory=dict)
    frame_names: Dict[int, str] = Field(default_factory=dict)
    labels: List[CVATLabelInfo] = Field(default_factory=list)
    existing_annotations: ExistingAnnotationSummary = Field(
        default_factory=ExistingAnnotationSummary
    )
    available_data_types: List[DataType] = Field(default_factory=list)
    server_version: str = "unknown"
    warnings: List[str] = Field(default_factory=list)


def _parse_attributes(raw_attrs: List[Dict[str, Any]]) -> List[CVATAttributeSpec]:
    specs: List[CVATAttributeSpec] = []
    for attr in raw_attrs or []:
        if "id" not in attr or "name" not in attr:
            continue
        specs.append(
            CVATAttributeSpec(
                id=int(attr["id"]),
                name=str(attr["name"]),
                input_type=str(attr.get("input_type") or "text"),
                mutable=bool(attr.get("mutable", False)),
                values=[str(v) for v in (attr.get("values") or [])],
                default_value=str(attr.get("default_value") or ""),
            )
        )
    return specs


def _parse_labels(raw_labels: List[Dict[str, Any]]) -> List[CVATLabelInfo]:
    labels: List[CVATLabelInfo] = []
    for item in raw_labels or []:
        if "id" not in item or "name" not in item:
            continue
        sublabels = [
            CVATSublabelInfo(
                id=int(sub["id"]),
                name=str(sub["name"]),
                color=str(sub.get("color") or ""),
                type=str(sub.get("type") or "points"),
                attributes=_parse_attributes(sub.get("attributes") or []),
            )
            for sub in (item.get("sublabels") or [])
            if "id" in sub and "name" in sub
        ]
        labels.append(
            CVATLabelInfo(
                id=int(item["id"]),
                name=str(item["name"]),
                color=str(item.get("color") or ""),
                type=str(item.get("type") or "any"),
                attributes=_parse_attributes(item.get("attributes") or []),
                sublabels=sublabels,
            )
        )
    return labels


def _detect_data_type(task: Dict[str, Any], meta: Dict[str, Any]) -> DataType:
    dimension = str(task.get("dimension") or "2d").lower()
    if dimension == "3d":
        return DataType.POINTCLOUD_3D

    frames_meta = meta.get("frames") or []
    if frames_meta:
        first_name = str(frames_meta[0].get("name") or "").lower()
        if first_name.endswith((".pcd", ".bin", ".ply", ".las", ".laz")):
            return DataType.POINTCLOUD_3D

    mode = str(task.get("mode") or "annotation").lower()
    if mode == "interpolation":
        return DataType.VIDEO_2D
    return DataType.IMAGE_2D


def _compute_active_frames(meta: Dict[str, Any], total_frames: int) -> tuple[List[int], List[int]]:
    deleted = sorted({int(f) for f in (meta.get("deleted_frames") or [])})
    deleted_set = set(deleted)

    included_raw = meta.get("included_frames") or []
    if included_raw:
        candidates = sorted({int(f) for f in included_raw if 0 <= int(f) < total_frames})
    else:
        start_f = int(meta.get("start_frame") or 0)
        stop_f = meta.get("stop_frame")
        if stop_f is None or int(stop_f) >= total_frames:
            end_f = total_frames - 1
        else:
            end_f = int(stop_f)
        candidates = list(range(max(0, start_f), max(-1, end_f) + 1))

    active = [f for f in candidates if f not in deleted_set]
    return active, deleted


def summarize_existing_annotations(
    annotations: Dict[str, Any],
    *,
    from_job_fallback: bool = False,
) -> ExistingAnnotationSummary:
    """Count shapes, tracks, tags, manual vs auto split, and annotated frame IDs."""
    shapes = annotations.get("shapes") or []
    tracks = annotations.get("tracks") or []
    tags = annotations.get("tags") or []

    annotated: set[int] = set()
    auto_count = 0
    manual_count = 0

    for sh in shapes:
        if "frame" in sh:
            annotated.add(int(sh["frame"]))
        if str(sh.get("source") or "").lower() == "auto":
            auto_count += 1
        else:
            manual_count += 1

    for tr in tracks:
        if str(tr.get("source") or "").lower() == "auto":
            auto_count += 1
        else:
            manual_count += 1
        for ksh in tr.get("shapes") or []:
            if not ksh.get("outside", False) and "frame" in ksh:
                annotated.add(int(ksh["frame"]))

    for tg in tags:
        if "frame" in tg:
            annotated.add(int(tg["frame"]))
        if str(tg.get("source") or "").lower() == "auto":
            auto_count += 1
        else:
            manual_count += 1

    total = len(shapes) + len(tracks) + len(tags)
    return ExistingAnnotationSummary(
        shapes_count=len(shapes),
        tracks_count=len(tracks),
        tags_count=len(tags),
        total_count=total,
        auto_count=auto_count,
        manual_count=manual_count,
        annotated_frames=sorted(annotated),
        from_job_fallback=from_job_fallback,
    )


class TaskService:
    """Inspects CVAT tasks/jobs and produces normalized ``TaskMetadata`` and raw annotations."""

    def __init__(self, client: CVATClient) -> None:
        self.client = client

    def fetch_annotations_with_fallback(
        self,
        task_id: int,
        job_id: Optional[int] = None,
        task_payload: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, Any], bool, List[str]]:
        """Fetch existing annotations for ``task_id``, falling back to job endpoint on HTTP 403."""
        warnings: List[str] = []
        try:
            return self.client.get_task_annotations(task_id), False, warnings
        except PermissionError:
            fallback_job = job_id
            if fallback_job is None and task_payload:
                jobs = task_payload.get("jobs") or {}
                if isinstance(jobs, list) and jobs:
                    first = jobs[0]
                    fallback_job = int(first["id"] if isinstance(first, dict) else first)
            if fallback_job is None:
                raise
            warnings.append(
                f"Task annotations returned HTTP 403; fell back to Job #{fallback_job} annotations."
            )
            return self.client.get_job_annotations(fallback_job), True, warnings

    def inspect_task(
        self,
        task_id: Optional[int] = None,
        *,
        job_id: Optional[int] = None,
    ) -> tuple[TaskMetadata, Dict[str, Any]]:
        """Resolve job->task if needed and return ``(TaskMetadata, raw_existing_annotations)``."""
        if task_id is None and job_id is None:
            raise ValueError("Either task_id or job_id must be provided.")

        warnings: List[str] = []
        job_start: Optional[int] = None
        job_stop: Optional[int] = None
        job_data: Optional[Dict[str, Any]] = None
        job_only_access = False

        if job_id is not None:
            job_data = self.client.get_job(job_id)
            resolved_task = int(job_data["task_id"])
            if task_id is not None and task_id != resolved_task:
                warnings.append(
                    f"Job #{job_id} belongs to Task #{resolved_task}; switched target to Task #{resolved_task}."
                )
            task_id = resolved_task
            job_start = job_data.get("start_frame")
            job_stop = job_data.get("stop_frame")

        assert task_id is not None
        compat = self.client.check_compatibility()
        warnings.extend(compat.get("warnings", []))

        try:
            task_data = self.client.get_task(task_id)
            data_meta = self.client.get_task_data_meta(task_id)
            raw_labels = self.client.get_task_labels(task_id)
            if not raw_labels and isinstance(task_data.get("labels"), list):
                raw_labels = task_data["labels"]
            raw_annotations, from_fallback, fallback_warnings = self.fetch_annotations_with_fallback(
                task_id, job_id=job_id, task_payload=task_data
            )
            warnings.extend(fallback_warnings)
        except PermissionError:
            if job_data is None:
                if job_id is not None:
                    job_data = self.client.get_job(job_id)
                else:
                    jobs = self.client.list_jobs(task_id=task_id)
                    if not jobs:
                        raise
                    job_data = jobs[0]
                    job_id = int(job_data["id"])
                    if len(jobs) > 1:
                        warnings.append(
                            f"Multiple accessible jobs found for Task #{task_id}; selected Job #{job_id}. "
                            "Specify job_id explicitly to target another job."
                        )
            assert job_id is not None and job_data is not None
            job_only_access = True
            job_start = job_data.get("start_frame")
            job_stop = job_data.get("stop_frame")
            warnings.append(
                f"Task #{task_id} endpoint returned HTTP 403; operating in Job-only mode via Job #{job_id}."
            )

            frame_count = job_data.get("frame_count")
            if frame_count is None and job_start is not None and job_stop is not None:
                frame_count = int(job_stop) - int(job_start) + 1
            task_data = {
                "id": task_id,
                "name": job_data.get("task_name") or f"Task #{task_id} (Job #{job_id})",
                "project_id": job_data.get("project_id"),
                "dimension": job_data.get("dimension") or "2d",
                "mode": job_data.get("mode") or "annotation",
                "size": frame_count or 0,
            }
            data_meta = self.client.get_job_data_meta(job_id)
            raw_labels = self.client.get_job_labels(job_id)
            raw_annotations = self.client.get_job_annotations(job_id)
            from_fallback = True

        total_frames = int(data_meta.get("size") or task_data.get("size") or 0)
        if job_stop is not None and int(job_stop) + 1 > total_frames:
            total_frames = int(job_stop) + 1
        active_frames, deleted_frames = _compute_active_frames(data_meta, total_frames)
        if job_only_access and job_start is not None and job_stop is not None:
            active_frames = [f for f in active_frames if int(job_start) <= f <= int(job_stop)]

        frame_sizes: Dict[int, Tuple[int, int]] = {}
        frame_names: Dict[int, str] = {}
        frames_list = data_meta.get("frames") or []
        if frames_list:
            # CVAT video tasks sometimes store a single representative frame entry in data/meta.frames
            for idx, finfo in enumerate(frames_list):
                w = int(finfo.get("width") or 0)
                h = int(finfo.get("height") or 0)
                name = str(finfo.get("name") or f"frame_{idx:06d}")
                if len(frames_list) == 1 and total_frames > 1:
                    for frame_idx in active_frames:
                        if w > 0 and h > 0:
                            frame_sizes[frame_idx] = (w, h)
                        frame_names[frame_idx] = f"frame_{frame_idx:06d}"
                else:
                    frame_idx = active_frames[idx] if idx < len(active_frames) else idx
                    if len(frames_list) == total_frames:
                        frame_idx = idx
                    if w > 0 and h > 0:
                        frame_sizes[frame_idx] = (w, h)
                    frame_names[frame_idx] = name

        data_type = _detect_data_type(task_data, data_meta)
        available_types = [data_type]
        if data_type == DataType.VIDEO_2D:
            available_types.append(DataType.IMAGE_2D)
        elif data_type == DataType.IMAGE_2D and len(active_frames) >= 2:
            available_types.append(DataType.VIDEO_2D)

        labels = _parse_labels(raw_labels)
        if not labels:
            warnings.append("Task has no labels configured in CVAT. Add labels in CVAT before running inference.")

        existing_summary = summarize_existing_annotations(
            raw_annotations, from_job_fallback=from_fallback
        )

        raw_data_id = task_data.get("data")
        if raw_data_id is None and job_data is not None:
            raw_data_id = job_data.get("data")
        data_id: Optional[int] = None
        if isinstance(raw_data_id, dict) and raw_data_id.get("id") is not None:
            data_id = int(raw_data_id["id"])
        elif raw_data_id is not None:
            try:
                data_id = int(raw_data_id)
            except (TypeError, ValueError):
                data_id = None

        meta = TaskMetadata(
            task_id=task_id,
            task_name=str(task_data.get("name") or f"Task #{task_id}"),
            project_id=task_data.get("project_id"),
            data_id=data_id,
            job_id=job_id,
            job_start_frame=job_start,
            job_stop_frame=job_stop,
            job_only_access=job_only_access,
            dimension=str(task_data.get("dimension") or "2d"),
            mode=str(task_data.get("mode") or "annotation"),
            data_type=data_type,
            total_frames=total_frames,
            active_frames=active_frames,
            deleted_frames=deleted_frames,
            frame_sizes=frame_sizes,
            frame_names=frame_names,
            labels=labels,
            existing_annotations=existing_summary,
            available_data_types=available_types,
            server_version=str(compat.get("server_version") or "unknown"),
            warnings=warnings,
        )
        return meta, raw_annotations
