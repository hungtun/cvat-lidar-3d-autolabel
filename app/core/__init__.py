"""Core domain models, enums, exceptions, and runtime shims."""

from app.core.enums import (
    AnnotationMethod,
    BackendType,
    DataType,
    JobState,
    MergeMode,
    ShapeType,
)
from app.core.exceptions import (
    AutoLabelError,
    CancelledError,
    ConfigurationError,
    CVATConnectionError,
    CVATCompatibilityError,
    InferenceError,
    ModelNotInstalledError,
    ValidationError,
)
from app.core.ir import (
    CanonicalShape,
    CanonicalTag,
    CanonicalTrack,
    TrackedKeyframe,
    UploadReceipt,
    ValidationReport,
)

__all__ = [
    "AnnotationMethod",
    "AutoLabelError",
    "BackendType",
    "CVATCompatibilityError",
    "CVATConnectionError",
    "CancelledError",
    "CanonicalShape",
    "CanonicalTag",
    "CanonicalTrack",
    "ConfigurationError",
    "DataType",
    "InferenceError",
    "JobState",
    "MergeMode",
    "ModelNotInstalledError",
    "ShapeType",
    "TrackedKeyframe",
    "UploadReceipt",
    "ValidationError",
    "ValidationReport",
]
