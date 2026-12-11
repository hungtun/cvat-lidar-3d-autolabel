"""Auto-label many CVAT tasks one after another, each run uploaded to CVAT as soon as it finishes.

A lead selects tasks in CVAT's task list and queues them; annotators then review the uploaded boxes. Each task gets
the same run the Auto Label dashboard starts with its defaults: the enabled 3D detection option, its default
parameters and an installed model. The upload uses ``merge_mode`` (by default ``replace_auto_only``: earlier
auto-labels in the processed frames are replaced, boxes drawn or edited by hand are kept).

One worker thread takes the queue in order, so only one task runs at a time; the dashboard's own runs share the
job runner's single inference lane with it. With ``state_path`` the queue is saved on every change and read back at
start: a task that was running when the service stopped (a restart, or the process killed for memory) is marked
failed, and the tasks still waiting run on.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel

from app.core.enums import BackendType, JobState, MergeMode

logger = logging.getLogger(__name__)

# Item states. "queued" waits, "running" infers, "uploading" writes to CVAT; the rest are final.
QUEUED, RUNNING, UPLOADING, DONE, FAILED, CANCELLED = "queued", "running", "uploading", "done", "failed", "cancelled"
FINAL_STATES = {DONE, FAILED, CANCELLED}
_RUN_END = {JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED, JobState.UPLOADED, JobState.ROLLED_BACK}

# prepare_task(task_id) -> (task metadata, module_id, backend, params); raises with a readable message.
PrepareTask = Callable[[int], Tuple[Any, str, BackendType, Dict[str, Any]]]


class BatchItem(BaseModel):
    item_id: str
    task_id: int
    task_name: str = ""
    state: str = QUEUED
    merge_mode: MergeMode = MergeMode.REPLACE_AUTO_ONLY
    # Where the 2D detection runs (run_modes.py: cpu / gpu / cloud); None keeps the .env default.
    run_on: Optional[str] = None
    run_id: Optional[str] = None
    added_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    total_frames: int = 0
    processed_frames: int = 0
    generated_count: int = 0
    created_objects: int = 0
    replaced_objects: int = 0
    error: Optional[str] = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def pick_option(matrix: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The option the dashboard picks: enabled first, then 3D detection, then the local backend."""
    opts = list((matrix or {}).get("options") or [])
    if not opts:
        return None

    def score(o: Dict[str, Any]) -> int:
        return (4 if o.get("enabled") else 0) + (2 if o.get("method") == "detection_3d" else 0) + (
            1 if o.get("backend") == "local" else 0
        )

    return sorted(opts, key=score, reverse=True)[0]


def default_params(option: Dict[str, Any]) -> Dict[str, Any]:
    """The dashboard's run parameters: every parameter's default and the first installed model."""
    params = {p["name"]: p.get("default") for p in option.get("parameters") or []}
    models = option.get("models") or []
    model = next((m for m in models if m.get("installed")), models[0] if models else None)
    if model:
        params["model_id"] = model["id"]
    return params


class BatchQueue:
    def __init__(
        self,
        job_runner,
        prepare_task: PrepareTask,
        *,
        poll_s: float = 1.0,
        state_path: Optional[Path] = None,
    ) -> None:
        self.job_runner = job_runner
        self.prepare_task = prepare_task
        self.poll_s = poll_s
        self.state_path = Path(state_path) if state_path else None
        self._items: List[BatchItem] = []
        self._cancel: set[str] = set()
        self._cond = threading.Condition()
        self._stop = False
        self._worker: Optional[threading.Thread] = None
        self._load()
        if any(it.state == QUEUED for it in self._items):
            with self._cond:
                self._ensure_worker()

    # ------------------------------------------------------------------ saved state

    def _load(self) -> None:
        if self.state_path is None or not self.state_path.is_file():
            return
        try:
            raw = json.loads(self.state_path.read_text())
            items = [BatchItem.model_validate(x) for x in raw.get("items", [])]
        except Exception as exc:
            logger.warning("Could not read the batch queue from %s: %s", self.state_path, exc)
            return
        for it in items:
            if it.state in (RUNNING, UPLOADING):
                hint = (
                    "The upload may be partial: check the task before queueing it again."
                    if it.state == UPLOADING else "Nothing was uploaded; queue it again to retry."
                )
                it.state = FAILED
                it.finished_at = it.finished_at or _now()
                it.error = f"The auto-label service stopped during this task (restarted, or out of memory). {hint}"

        self._items = items
        self._save()

    def _save(self) -> None:
        """Write the queue (call with the lock held, or before the worker starts)."""
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"items": [it.model_dump(mode="json") for it in self._items]}, indent=1))
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.warning("Could not save the batch queue to %s: %s", self.state_path, exc)

    # ------------------------------------------------------------------ public API

    def add(
        self,
        task_ids: Sequence[int],
        merge_mode: MergeMode = MergeMode.REPLACE_AUTO_ONLY,
        run_on: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Queue tasks in the given order. A task already waiting or running is not queued twice."""
        added: List[BatchItem] = []
        skipped: List[int] = []
        with self._cond:
            busy = {it.task_id for it in self._items if it.state not in FINAL_STATES}
            for tid in dict.fromkeys(int(t) for t in task_ids):
                if tid in busy:
                    skipped.append(tid)
                    continue
                item = BatchItem(
                    item_id=f"q_{uuid.uuid4().hex[:10]}", task_id=tid, merge_mode=merge_mode, run_on=run_on,
                    added_at=_now(),
                )
                self._items.append(item)
                added.append(item)
                busy.add(tid)
            self._save()
            self._ensure_worker()
            self._cond.notify_all()
        return {"added": [a.model_copy() for a in added], "skipped_task_ids": skipped}

    def list(self) -> List[BatchItem]:
        with self._cond:
            items = [it.model_copy() for it in self._items]
        for it in items:
            if it.state == RUNNING and it.run_id:
                st = self.job_runner.get_job(it.run_id)
                if st is not None:
                    it.total_frames = st.total_frames
                    it.processed_frames = st.processed_frames
                    it.generated_count = st.generated_count
        return items

    def cancel(self, item_id: str) -> Optional[BatchItem]:
        """Take a waiting task off the queue, or stop a running one (nothing of it is uploaded)."""
        with self._cond:
            item = self._find(item_id)
            if item is None:
                return None
            if item.state == QUEUED:
                item.state = CANCELLED
                item.finished_at = _now()
            elif item.state == RUNNING:
                self._cancel.add(item_id)
                if item.run_id:
                    self.job_runner.stop_job(item.run_id)
            # An upload in progress is left to finish: stopping it half way would leave half the boxes.
            self._save()
            self._cond.notify_all()
            return item.model_copy()

    def clear_finished(self) -> int:
        with self._cond:
            before = len(self._items)
            self._items = [it for it in self._items if it.state not in FINAL_STATES]
            self._save()
            return before - len(self._items)

    def shutdown(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """For tests: wait until nothing is waiting or running."""
        end = time.monotonic() + timeout
        with self._cond:
            while any(it.state not in FINAL_STATES for it in self._items):
                left = end - time.monotonic()
                if left <= 0:
                    return False
                self._cond.wait(left)
        return True

    # ------------------------------------------------------------------ worker

    def _find(self, item_id: str) -> Optional[BatchItem]:
        return next((it for it in self._items if it.item_id == item_id), None)

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._loop, name="autolabel-batch", daemon=True)
            self._worker.start()

    def _update(self, item: BatchItem, **fields: Any) -> None:
        with self._cond:
            for k, v in fields.items():
                setattr(item, k, v)
            self._save()
            self._cond.notify_all()

    def _loop(self) -> None:
        while True:
            with self._cond:
                while not self._stop and not any(it.state == QUEUED for it in self._items):
                    self._cond.wait()
                if self._stop:
                    return
                item = next(it for it in self._items if it.state == QUEUED)
                item.state = RUNNING
                item.started_at = _now()
                self._save()
            try:
                self._run(item)
            except Exception as exc:  # one bad task must not stop the queue
                logger.exception("Batch auto-label of task %s failed", item.task_id)
                self._update(item, state=FAILED, error=str(exc) or type(exc).__name__, finished_at=_now())

    def _cancelled(self, item: BatchItem) -> bool:
        with self._cond:
            return item.item_id in self._cancel

    def _run(self, item: BatchItem) -> None:
        meta, module_id, backend, params = self.prepare_task(item.task_id)
        if item.run_on:
            params = {**params, "run_on": item.run_on}
        self._update(item, task_name=getattr(meta, "task_name", "") or "")
        if self._cancelled(item):
            self._update(item, state=CANCELLED, finished_at=_now())
            return
        status = self.job_runner.start_job(
            task_meta=meta, module_id=module_id, backend_type=backend, params=params,
        )
        self._update(item, run_id=status.job_id, total_frames=status.total_frames)
        if self._cancelled(item):
            self.job_runner.stop_job(status.job_id)

        while True:
            st = self.job_runner.get_job(status.job_id)
            if st is None or st.state in _RUN_END:
                break
            time.sleep(self.poll_s)
        if st is not None:
            self._update(
                item, total_frames=st.total_frames, processed_frames=st.processed_frames,
                generated_count=st.generated_count,
            )
        if st is None or st.state == JobState.CANCELLED or self._cancelled(item):
            self._update(item, state=CANCELLED, finished_at=_now())
            return
        if st.state != JobState.COMPLETED:
            self._update(item, state=FAILED, error=st.error or f"Run ended as {st.state.value}.", finished_at=_now())
            return

        self._update(item, state=UPLOADING)
        report, receipt = self.job_runner.upload_job(status.job_id, merge_mode=item.merge_mode)
        replaced = getattr(report, "auto_replaced_ids", None) or {}
        n_replaced = len(replaced.get("tracks") or []) + len(replaced.get("shapes") or [])
        created = len(receipt.created_track_ids) + len(receipt.created_shape_ids)
        if receipt.partial_failure or receipt.error:
            self._update(
                item, state=FAILED, created_objects=created, replaced_objects=n_replaced,
                error=f"Upload stopped part way: {receipt.error or 'some chunks failed'}", finished_at=_now(),
            )
            return
        self._update(item, state=DONE, created_objects=created, replaced_objects=n_replaced, finished_at=_now())
