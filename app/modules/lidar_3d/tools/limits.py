"""Size limits per class: the one table behind Auto QC, the timeline colours and the tools.

The built-in limits are the clamp bounds of the auto label pipelines (``qc_rules._bound_values``). A JSON
file can replace them per class once the real annotation guideline is known, without a rebuild; it is
re-read when it changes::

    {"slack": 0.10, "classes": {"car": {"l": [3.3, 6.0], "w": [1.5, 2.5], "h": [1.2, 2.4]}}}

``slack`` is the warning margin: a size outside ``[min, max]`` but within ``slack`` of it is a warning,
one beyond the margin is an error (``qc_rules.check_size`` reports those).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

from app.modules.lidar_3d.qc_rules import SIZE_SLACK, _PRIORS, _bound_values, canonical_class

logger = logging.getLogger(__name__)

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "config" / "size_limits.json"
DIMENSIONS = ("l", "w", "h")

Range = Tuple[float, float]
ClassLimits = Tuple[Range, Range, Range]

_lock = threading.Lock()
_cache: Dict[str, Any] = {"key": None, "table": None}


def limits_path() -> Path:
    return Path(os.environ.get("AUTOLABEL_SIZE_LIMITS") or DEFAULT_PATH)


def _builtin() -> Dict[str, ClassLimits]:
    table: Dict[str, ClassLimits] = {}
    for cls in _PRIORS:
        bounds = _bound_values(cls)
        table[cls] = tuple(  # type: ignore[assignment]
            (min(b[d] for b in bounds), max(b[d] for b in bounds)) for d in range(3)
        )
    # The guideline's Two_wheels (bicycle or motorcycle, rider included): either class's range.
    table["two_wheels"] = tuple(  # type: ignore[assignment]
        (min(table["bicycle"][d][0], table["motorcycle"][d][0]), max(table["bicycle"][d][1], table["motorcycle"][d][1]))
        for d in range(3)
    )
    return table


def _parse_override(raw: Dict[str, Any], path: Path) -> Tuple[float, Dict[str, ClassLimits]]:
    slack = float(raw.get("slack", SIZE_SLACK))
    if not 0.0 <= slack < 1.0:
        raise ValueError(f"{path}: slack must be in [0, 1), got {slack}")
    classes: Dict[str, ClassLimits] = {}
    for name, dims in (raw.get("classes") or {}).items():
        ranges = []
        for d in DIMENSIONS:
            lo, hi = (float(v) for v in dims[d])
            if not 0.0 < lo <= hi:
                raise ValueError(f"{path}: {name}.{d} must be 0 < min <= max, got [{lo}, {hi}]")
            ranges.append((lo, hi))
        classes[str(name).strip().lower()] = tuple(ranges)  # type: ignore[assignment]
    return slack, classes


def _table() -> Dict[str, Any]:
    """``{"slack", "classes", "source"}``, re-read when the override file changes."""
    path = limits_path()
    try:
        stat = path.stat()
        key: Any = (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        key = None
    with _lock:
        if _cache["table"] is not None and _cache["key"] == key:
            return _cache["table"]
        table: Dict[str, Any] = {"slack": SIZE_SLACK, "classes": _builtin(), "source": "builtin"}
        if key is not None:
            try:
                slack, classes = _parse_override(json.loads(path.read_text(encoding="utf-8")), path)
                table = {"slack": slack, "classes": {**table["classes"], **classes}, "source": str(path)}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # A broken file must not silently change QC: keep the built-in table and say why.
                logger.error("Size limits file ignored: %s", exc)
                table["source"] = f"builtin (ignored {path}: {exc})"
        _cache.update(key=key, table=table)
        return table


def class_for_label(label: str) -> Optional[str]:
    """The size class of a CVAT label name: a class named in the table, else the canonical class."""
    name = str(label or "").strip().lower()
    if name in _table()["classes"]:
        return name
    return canonical_class(label)


def class_limits(cls: Optional[str]) -> Optional[ClassLimits]:
    """``[min, max]`` of l, w and h for a class, without the warning margin."""
    if not cls:
        return None
    return _table()["classes"].get(cls)


def slack() -> float:
    return float(_table()["slack"])


def size_limits(labels: Iterable[str] = ()) -> Dict[str, Any]:
    """The table as JSON for ``GET /api/tools/size-limits``; ``labels`` maps label names to classes."""
    table = _table()
    return {
        "slack": table["slack"],
        "source": table["source"],
        "classes": {
            cls: {d: [round(lo, 4), round(hi, 4)] for d, (lo, hi) in zip(DIMENSIONS, ranges)}
            for cls, ranges in sorted(table["classes"].items())
        },
        "labels": {str(label): class_for_label(label) for label in labels},
    }
