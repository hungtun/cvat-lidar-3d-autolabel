"""Hand memory back after an auto-label run.

The service shares a small Docker VM with all of CVAT. A run loads CLIP (barrier kind) and Orient Anything (camera
heading) and keeps them cached, and glibc keeps freed heap pages, so the process stays about 0.7 GB larger after its
first run; the next run then has that much less room and can be killed for memory. After each run the cached models
are dropped (they load again in seconds when needed) and the freed heap is returned to the system.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import sys

logger = logging.getLogger(__name__)


def drop_cached_models() -> None:
    """Forget the models the lidar_3d post-processing keeps between runs."""
    for module_name, fn_name in (
        ("app.modules.lidar_3d.barrier_kind", "get_classifier"),
        ("app.modules.lidar_3d.heading_camera", "get_voter"),
    ):
        module = sys.modules.get(module_name)
        fn = getattr(module, fn_name, None) if module is not None else None
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


def trim_heap() -> None:
    """Collect garbage and return freed heap pages to the system (glibc only)."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError) as exc:  # musl or no glibc: nothing to trim
            logger.debug("malloc_trim unavailable: %s", exc)


def release_process_memory() -> None:
    """Drop cached models, then trim the heap."""
    drop_cached_models()
    trim_heap()
