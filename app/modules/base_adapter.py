"""Abstract interface and metadata schemas for all annotation module adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.backends.local_models import LocalModelManager
from app.core.enums import AnnotationMethod, BackendType, DataType, ShapeType
from app.core.ir import IRRecord
from app.cvat.task_service import TaskMetadata


class ParameterSpec(BaseModel):
    """User-facing parameter definition with explicit tooltip/guidance for the Dashboard."""

    name: str
    label: str
    type: Literal["float", "int", "bool", "select", "string"]
    default: Any
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    options: List[str] = Field(default_factory=list)
    description: str
    when_to_use: str


class PreflightReport(BaseModel):
    """Label-compatibility check executed before downloading weights or running inference."""

    compatible: bool
    matched_labels: List[str] = Field(default_factory=list)
    unmatched_model_classes: List[str] = Field(default_factory=list)
    missing_task_labels: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    summary: str = ""
    calibration_summary: str = ""


class AdapterCapability(BaseModel):
    """Capability advertisement returned by ``CapabilityRegistry``."""

    module_id: str
    display_name: str
    description: str
    when_to_use: str
    method: AnnotationMethod
    supported_data_types: List[DataType]
    supported_backends: List[BackendType]
    output_shape_types: List[ShapeType]
    required_models: List[str] = Field(default_factory=list)
    optional_models: List[str] = Field(default_factory=list)
    parameters: List[ParameterSpec] = Field(default_factory=list)
    uses_sequential_pipeline: bool = False
    enabled: bool = True
    disabled_reason: str = ""


class ModuleAdapter(ABC):
    """Base contract for every modular annotation adapter integrated into the platform."""

    module_id: str
    display_name: str
    method: AnnotationMethod
    supported_data_types: List[DataType]
    supported_backends: List[BackendType]
    output_shape_types: List[ShapeType]
    uses_sequential_pipeline: bool = False

    @abstractmethod
    def describe_capability(
        self,
        task_meta: Optional[TaskMetadata],
        local_models: LocalModelManager,
    ) -> AdapterCapability:
        """Evaluate whether this module can operate on ``task_meta`` and describe parameters."""

    def preflight_check(
        self,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
    ) -> PreflightReport:
        """Verify label/schema compatibility before executing a job."""
        return PreflightReport(
            compatible=bool(task_meta.labels),
            matched_labels=[l.name for l in task_meta.labels],
            summary="Task has configured labels.",
        )

    def resolve_required_model_ids(self, params: Dict[str, Any], backend_type: BackendType) -> List[str]:
        """Return catalog model IDs required for the chosen parameters and backend."""
        return []

    @abstractmethod
    def predict_frame(
        self,
        frame_idx: int,
        image_path: Path,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
    ) -> List[IRRecord]:
        """Run inference for a single frame and return Canonical IR predictions."""

    def predict_sequence(
        self,
        frames: List[Tuple[int, Path]],
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        backend_type: BackendType,
        local_models: LocalModelManager,
        *,
        on_frame_complete: Optional[Callable[[int, List[IRRecord]], None]] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> List[IRRecord]:
        """Optional sequential execution hook for multi-frame tracking adapters."""
        raise NotImplementedError("Adapter does not implement sequential tracking.")
