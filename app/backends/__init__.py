"""Inference backend manager (local model weights)."""

from app.backends.local_models import DownloadProgress, LocalModelManager

__all__ = [
    "DownloadProgress",
    "LocalModelManager",
]
