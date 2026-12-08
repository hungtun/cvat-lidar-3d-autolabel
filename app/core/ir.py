"""Canonical Intermediate Representation (IR) shared across all modules and CVAT merger."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, Field

from app.core.enums import ShapeType


class CanonicalShape(BaseModel):
    """Single-frame shape or skeleton annotation prediction."""

    frame: int = Field(ge=0)
    label: str
    shape_type: ShapeType
    # Flat points for rectangle/polygon/polyline/points; RLE+bbox for mask; empty for skeleton.
    points: List[float] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_module: str = ""
    rotation: float = 0.0
    occluded: bool = False
    outside: bool = False
    z_order: int = 0
    group: int = 0
    # Optional skeleton child nodes keyed by sublabel name
    elements: List["CanonicalShape"] = Field(default_factory=list)
    # Transient mask data kept only until RLE/polygon encoding (never serialized to predictions.jsonl)
    mask_bbox: Optional[Tuple[int, int, int, int]] = None


class TrackedKeyframe(BaseModel):
    """One observation inside a multi-frame tracked object."""

    frame: int = Field(ge=0)
    shape_type: ShapeType = ShapeType.RECTANGLE
    points: List[float]
    attributes: Dict[str, Any] = Field(default_factory=dict)
    occluded: bool = False
    outside: bool = False
    rotation: float = 0.0
    z_order: int = 0
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class CanonicalTrack(BaseModel):
    """Multi-frame tracked object sequence mapped to CVAT ``LabeledTrackRequest``."""

    track_key: str
    label: str
    keyframes: List[TrackedKeyframe] = Field(default_factory=list)
    attributes: Dict[str, Any] = Field(default_factory=dict)
    source_module: str = ""
    group: int = 0
    # What auto label was unsure about (lidar_3d/prelabel_hints.py): kept with the run for Auto QC, not uploaded.
    qc_hints: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def start_frame(self) -> int:
        if not self.keyframes:
            return 0
        return min(kf.frame for kf in self.keyframes)

    @property
    def end_frame(self) -> int:
        if not self.keyframes:
            return 0
        return max(kf.frame for kf in self.keyframes)


class CanonicalTag(BaseModel):
    """Frame-level classification tag mapped to CVAT ``LabeledImageRequest``."""

    frame: int = Field(ge=0)
    label: str
    attributes: Dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_module: str = ""


IRRecord = Union[CanonicalShape, CanonicalTrack, CanonicalTag]


class ValidationIssue(BaseModel):
    """Individual error or warning produced during annotation validation."""

    severity: Literal["error", "warning"]
    code: str
    message: str
    frame: Optional[int] = None
    label: Optional[str] = None


class ValidationReport(BaseModel):
    """Result of validating predictions against a target CVAT task."""

    valid: bool
    total_shapes: int = 0
    total_tracks: int = 0
    total_tags: int = 0
    dropped_invalid: int = 0
    duplicate_skipped: int = 0
    manual_protected_skipped: int = 0
    auto_replaced_ids: Dict[str, List[int]] = Field(
        default_factory=lambda: {"shapes": [], "tracks": [], "tags": []}
    )
    errors: List[ValidationIssue] = Field(default_factory=list)
    warnings: List[ValidationIssue] = Field(default_factory=list)
    label_breakdown: Dict[str, int] = Field(default_factory=dict)


class UploadReceipt(BaseModel):
    """Persisted surgical receipt of exact CVAT IDs created during one upload."""

    receipt_id: str = Field(default_factory=lambda: f"rcpt_{uuid.uuid4().hex[:12]}")
    job_id: str
    task_id: int
    cvat_job_id: Optional[int] = None
    use_job_endpoint: bool = False
    merge_mode: str
    created_at: str
    backup_path: str
    created_shape_ids: List[int] = Field(default_factory=list)
    created_track_ids: List[int] = Field(default_factory=list)
    created_tag_ids: List[int] = Field(default_factory=list)
    deleted_auto_shape_ids: List[int] = Field(default_factory=list)
    deleted_auto_track_ids: List[int] = Field(default_factory=list)
    deleted_auto_tag_ids: List[int] = Field(default_factory=list)
    chunks_completed: int = 0
    chunks_total: int = 0
    partial_failure: bool = False
    error: Optional[str] = None
    rolled_back: bool = False
    rolled_back_at: Optional[str] = None
