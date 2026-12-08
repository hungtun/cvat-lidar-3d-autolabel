"""Find auto label's hints (``lidar_3d/prelabel_hints.py``) for a CVAT task, for Auto QC.

Each auto label run keeps its predictions in its workspace (``task_<id>_<run>/predictions.jsonl``); a track's
``qc_hints`` say what the pipeline was unsure about. The hints that matter are those of the run whose upload is
in CVAT now: the latest upload of the task that was not rolled back.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def latest_uploaded_run(workspaces_dir: Path, task_id: int) -> Optional[Path]:
    """The workspace of the task's latest upload that was not rolled back, or None."""
    best: Optional[tuple] = None
    for wdir in Path(workspaces_dir).glob(f"task_{int(task_id)}_*"):
        receipt = wdir / "latest_upload_receipt.json"
        if not receipt.is_file():
            continue
        try:
            data = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if data.get("rolled_back") or data.get("error"):
            continue
        key = (str(data.get("created_at", "")), receipt.stat().st_mtime)
        if best is None or key > best[0]:
            best = (key, wdir)
    return best[1] if best else None


def load_task_hints(workspaces_dir: Path, task_id: int) -> List[Dict[str, Any]]:
    """Hints of the task's current auto label upload, each with the CVAT label of its track."""
    wdir = latest_uploaded_run(workspaces_dir, task_id)
    if wdir is None:
        return []
    path = wdir / "predictions.jsonl"
    hints: List[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if '"qc_hints"' not in line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                for h in rec.get("qc_hints") or []:
                    hints.append({**h, "label": rec.get("label", "")})
    except OSError as exc:
        logger.warning("Auto label hints of task %s not read: %s", task_id, exc)
    return hints
