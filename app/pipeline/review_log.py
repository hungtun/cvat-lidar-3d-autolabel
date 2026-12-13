"""Review timing log: store per-cuboid review visits and summarise them.

The CVAT UI (``cvat-ui-integration/src/review-log``) posts one entry per cuboid visit:
how long the box stayed selected and how many times its geometry changed. Entries are
appended to ``<workspaces>/review_logs/job_<id>.jsonl``.

The summary answers the two numbers the project is judged on:
seconds per cuboid, and the share of boxes accepted without an edit. Visits of the same
box in the same frame are merged first, so a box selected twice counts once.

Entries of kind ``draw`` (the cuboid draw mode was on) and ``work`` (the person was active in the job at all) carry
no box. They are summed into ``draw_s`` and ``work_s``: hand drawing is only comparable with reviewing a prelabel on
``work_s``, since most of its time passes before the box exists (``scripts/timing_study.py``).
"""

from __future__ import annotations

import csv
import io
import json
import statistics
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

_LOCK = threading.Lock()

ENTRY_FIELDS = (
    "job_id", "task_id", "frame", "client_id", "server_id", "label", "source",
    "user", "started_at", "duration_ms", "edits", "kind",
)
KINDS = ("box", "draw", "work")       # entries written before 2026-12-12 have no kind: they are box visits
MAX_DURATION_MS = 10 * 60 * 1000  # a box left selected for longer is an idle screen, not work
# CVAT activates objects on hover: boxes with less total time than this were only glanced at
# and are reported separately instead of counting as reviewed (and "accepted without edit").
MIN_REVIEWED_S = 2.0


def _clean(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        job_id = int(entry["job_id"])
        duration = int(entry["duration_ms"])
        frame = int(entry["frame"])
    except (KeyError, TypeError, ValueError):
        return None
    if job_id <= 0 or duration <= 0:
        return None
    out = {k: entry.get(k) for k in ENTRY_FIELDS}
    out["job_id"] = job_id
    out["frame"] = frame
    out["duration_ms"] = min(duration, MAX_DURATION_MS)
    out["edits"] = max(0, int(entry.get("edits") or 0))
    out["kind"] = entry.get("kind") if entry.get("kind") in KINDS else "box"
    return out


class ReviewLogStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root) / "review_logs"

    def _path(self, job_id: int) -> Path:
        return self.root / f"job_{int(job_id)}.jsonl"

    def append(self, entries: Iterable[Dict[str, Any]]) -> int:
        by_job: Dict[int, List[Dict[str, Any]]] = {}
        for raw in entries:
            clean = _clean(raw) if isinstance(raw, dict) else None
            if clean is not None:
                by_job.setdefault(clean["job_id"], []).append(clean)
        if not by_job:
            return 0
        with _LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            for job_id, rows in by_job.items():
                with self._path(job_id).open("a", encoding="utf-8") as fh:
                    for row in rows:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        return sum(len(v) for v in by_job.values())

    def read(self, job_id: int) -> List[Dict[str, Any]]:
        path = self._path(job_id)
        if not path.is_file():
            return []
        rows: List[Dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def to_csv(self, job_id: int) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(ENTRY_FIELDS), extrasaction="ignore")
        writer.writeheader()
        for row in self.read(job_id):
            writer.writerow(row)
        return buf.getvalue()


def _box_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    ident = row.get("server_id") if row.get("server_id") is not None else f"c{row.get('client_id')}"
    return (row.get("frame"), ident)


def _stats(seconds: List[float]) -> Dict[str, Optional[float]]:
    if not seconds:
        return {"median_s": None, "mean_s": None, "p90_s": None}
    ordered = sorted(seconds)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    return {
        "median_s": round(statistics.median(ordered), 2),
        "mean_s": round(statistics.fmean(ordered), 2),
        "p90_s": round(p90, 2),
    }


def summarize(rows: List[Dict[str, Any]], min_reviewed_s: float = MIN_REVIEWED_S) -> Dict[str, Any]:
    """Per-box totals, then seconds per box and accepted-without-edit, overall and per source/label/user.

    Boxes with less than ``min_reviewed_s`` in total and no edit count as glanced, not reviewed.
    """
    other = {k: [r for r in rows if r.get("kind") == k] for k in ("draw", "work")}
    rows = [r for r in rows if r.get("kind", "box") == "box"]
    boxes: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in rows:
        box = boxes.setdefault(_box_key(row), {
            "ms": 0, "edits": 0, "visits": 0,
            "source": row.get("source") or "unknown",
            "label": row.get("label") or "",
            "user": row.get("user") or "unknown",
        })
        box["ms"] += int(row.get("duration_ms") or 0)
        box["edits"] += int(row.get("edits") or 0)
        box["visits"] += 1

    def group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        seconds = [b["ms"] / 1000.0 for b in items]
        untouched = sum(1 for b in items if b["edits"] == 0)
        return {
            "boxes": len(items),
            **_stats(seconds),
            "total_s": round(sum(seconds), 1),
            "edits_per_box": round(sum(b["edits"] for b in items) / len(items), 2) if items else None,
            "accepted_without_edit": round(untouched / len(items), 4) if items else None,
        }

    reviewed = [b for b in boxes.values() if b["edits"] > 0 or b["ms"] >= 1000.0 * min_reviewed_s]

    def by(field: str) -> Dict[str, Any]:
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for b in reviewed:
            groups.setdefault(str(b[field]), []).append(b)
        return {k: group(v) for k, v in sorted(groups.items())}

    return {
        "visits": len(rows),
        "glanced_boxes": len(boxes) - len(reviewed),
        "min_reviewed_s": min_reviewed_s,
        "draws": len(other["draw"]),
        "draw_s": round(sum(int(r["duration_ms"]) for r in other["draw"]) / 1000.0, 1),
        "work_s": round(sum(int(r["duration_ms"]) for r in other["work"]) / 1000.0, 1),
        **group(reviewed),
        "by_source": by("source"),
        "by_label": by("label"),
        "by_user": by("user"),
    }
