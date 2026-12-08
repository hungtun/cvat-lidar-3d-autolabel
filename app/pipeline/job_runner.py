"""Background auto-labeling orchestration with streaming IR persistence and isolated executors."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.backends.local_models import LocalModelManager
from app.core.enums import BackendType, DataType, JobState, MergeMode
from app.core.exceptions import (
    CancelledError,
    ConfigurationError,
    ModelNotInstalledError,
)
from app.core.ir import IRRecord, UploadReceipt, ValidationReport
from app.cvat.client import CVATClient
from app.cvat.media_downloader import MediaDownloader
from app.cvat.merger import AnnotationMerger
from app.cvat.task_service import TaskMetadata, TaskService
from app.guideline.store import GuidelineRecord
from app.modules.registry import CapabilityRegistry
from app.pipeline.preview_renderer import (
    MAX_PRE_RENDERED_PREVIEWS,
    render_frame_preview_bytes,
    select_preview_frames,
)
from app.pipeline.run_store import RunStore

logger = logging.getLogger(__name__)


class JobStatus(BaseModel):
    """Live progress, validation, preview, and receipt status for an auto-labeling run."""

    job_id: str
    task_id: int
    cvat_job_id: Optional[int] = None
    module_id: str
    backend_type: BackendType
    state: JobState = JobState.PENDING
    created_at: str
    finished_at: Optional[str] = None
    workspace_dir: str
    guideline_name: Optional[str] = None
    total_frames: int = 0
    processed_frames: int = 0
    succeeded_frames: int = 0
    failed_frames: int = 0
    current_frame: Optional[int] = None
    generated_count: int = 0
    frame_errors: List[Dict[str, Any]] = Field(default_factory=list)
    preview_frames: List[int] = Field(default_factory=list)
    validation_report: Optional[ValidationReport] = None
    upload_receipt: Optional[UploadReceipt] = None
    error: Optional[str] = None


class _ActiveJobContext:
    def __init__(
        self,
        status: JobStatus,
        task_meta: TaskMetadata,
        params: Dict[str, Any],
        frame_paths: Dict[int, Path],
    ) -> None:
        self.status = status
        self.task_meta = task_meta
        self.params = params
        self.frame_paths = frame_paths
        self.observed_frame_sizes: Dict[int, Tuple[int, int]] = {}
        self.cancel_event = threading.Event()
        self.lock = threading.RLock()


class JobRunner:
    """Runs download + inference in isolated worker pools without blocking FastAPI event loops."""

    def __init__(
        self,
        *,
        run_store: RunStore,
        registry: CapabilityRegistry,
        local_models: LocalModelManager,
        cvat_client_factory,
    ) -> None:
        self.run_store = run_store
        self.registry = registry
        self.local_models = local_models
        self.cvat_client_factory = cvat_client_factory

        # Dedicated bounded executors: single-lane inference, 4-worker media fetch.
        self._inference_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="infer")
        self._jobs: Dict[str, _ActiveJobContext] = {}
        self._lock = threading.RLock()

    def shutdown(self) -> None:
        for ctx in self._jobs.values():
            ctx.cancel_event.set()
        self._inference_executor.shutdown(wait=False, cancel_futures=True)

    def get_job(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            ctx = self._jobs.get(job_id)
            if ctx is None:
                return None
            with ctx.lock:
                return ctx.status.model_copy(deep=True)

    def get_context(self, job_id: str) -> Optional[_ActiveJobContext]:
        with self._lock:
            return self._jobs.get(job_id)

    def stop_job(self, job_id: str) -> Optional[JobStatus]:
        ctx = self.get_context(job_id)
        if ctx is None:
            return None
        ctx.cancel_event.set()
        with ctx.lock:
            if ctx.status.state in {JobState.PENDING, JobState.RUNNING}:
                ctx.status.state = JobState.CANCELLED
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()
            return ctx.status.model_copy(deep=True)

    def start_job(
        self,
        *,
        task_meta: TaskMetadata,
        module_id: str,
        backend_type: BackendType,
        params: Dict[str, Any],
        guideline: Optional[GuidelineRecord] = None,
        frame_subset: Optional[List[int]] = None,
        cleanup_frames_after_run: bool = False,
    ) -> JobStatus:
        """Validate requirements upfront and schedule background execution."""
        adapter = self.registry.get_adapter(module_id)
        if adapter is None:
            raise ConfigurationError(f"Unknown module adapter: {module_id!r}")

        cap = adapter.describe_capability(task_meta, self.local_models)
        if not cap.enabled:
            raise ConfigurationError(cap.disabled_reason or f"Module {module_id} is disabled.")
        if backend_type not in cap.supported_backends:
            raise ConfigurationError(
                f"Module {module_id} does not support backend {backend_type.value}."
            )

        for mid in adapter.resolve_required_model_ids(params, backend_type):
            self.local_models.resolve_model_path(mid)

        target_frames = (
            [f for f in frame_subset if f in set(task_meta.active_frames)]
            if frame_subset
            else list(task_meta.active_frames)
        )
        if not target_frames:
            raise ConfigurationError("No active frames available to process in this CVAT task.")

        job_id, wdir = self.run_store.create_job_dir(task_meta.task_id)
        if guideline is not None:
            # So it can be told later which rules these labels follow.
            self.run_store.save_json(wdir, "guideline.json", guideline.model_dump())
        status = JobStatus(
            job_id=job_id,
            task_id=task_meta.task_id,
            cvat_job_id=task_meta.job_id,
            module_id=module_id,
            backend_type=backend_type,
            state=JobState.PENDING,
            created_at=datetime.now(timezone.utc).isoformat(),
            workspace_dir=str(wdir),
            guideline_name=guideline.name if guideline is not None else None,
            total_frames=len(target_frames),
        )
        ctx = _ActiveJobContext(status=status, task_meta=task_meta, params=params, frame_paths={})
        with self._lock:
            self._jobs[job_id] = ctx

        self._inference_executor.submit(
            self._execute_job,
            ctx,
            adapter,
            target_frames,
            wdir,
            cleanup_frames_after_run,
        )
        return status.model_copy(deep=True)

    def _execute_job(
        self,
        ctx: _ActiveJobContext,
        adapter,
        target_frames: List[int],
        wdir: Path,
        cleanup_frames_after_run: bool,
    ) -> None:
        with ctx.lock:
            if ctx.cancel_event.is_set():
                ctx.status.state = JobState.CANCELLED
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()
                return
            ctx.status.state = JobState.RUNNING

        client: Optional[CVATClient] = None
        frame_sizes_obs: Dict[int, Tuple[int, int]] = {}
        succeeded_frames: List[int] = []
        finalized = False

        def _finalize_resources() -> None:
            nonlocal client, finalized
            if finalized:
                return
            finalized = True
            if client is not None:
                try:
                    client.close()
                finally:
                    client = None
            self.local_models.unload_active_model()
            if cleanup_frames_after_run:
                MediaDownloader.cleanup_task_images(wdir)

        try:
            client = self.cvat_client_factory()
            downloader = MediaDownloader(client, max_workers=4)
            is_pointcloud = ctx.task_meta.data_type == DataType.POINTCLOUD_3D

            dl_results = downloader.download_frames(
                ctx.task_meta.task_id,
                target_frames,
                wdir,
                cancel_event=ctx.cancel_event,
                job_id=ctx.task_meta.job_id,
                use_job_endpoint=ctx.task_meta.job_only_access,
                is_pointcloud=is_pointcloud,
                frame_names=ctx.task_meta.frame_names,
            )

            valid_frames: List[Tuple[int, Path]] = []
            for fidx in target_frames:
                dres = dl_results.get(fidx)
                if dres is None or dres.path is None:
                    with ctx.lock:
                        ctx.status.failed_frames += 1
                        ctx.status.processed_frames += 1
                        ctx.status.frame_errors.append(
                            {
                                "frame": fidx,
                                "error": dres.error if dres else "Frame missing from download result.",
                            }
                        )
                    continue
                ctx.frame_paths[fidx] = dres.path
                frame_sizes_obs[fidx] = (dres.width, dres.height)
                ctx.observed_frame_sizes[fidx] = (dres.width, dres.height)
                valid_frames.append((fidx, dres.path))

            if ctx.cancel_event.is_set():
                raise CancelledError("Job stopped after frame download.")

            if valid_frames:
                if adapter.uses_sequential_pipeline:
                    def on_seq_frame(fidx: int, recs: List[IRRecord]) -> None:
                        succeeded_frames.append(fidx)
                        with ctx.lock:
                            ctx.status.current_frame = fidx
                            ctx.status.succeeded_frames += 1
                            ctx.status.processed_frames += 1

                    seq_records = adapter.predict_sequence(
                        valid_frames,
                        ctx.task_meta,
                        ctx.params,
                        ctx.status.backend_type,
                        self.local_models,
                        on_frame_complete=on_seq_frame,
                        should_cancel=ctx.cancel_event.is_set,
                    )
                    self.run_store.append_records(wdir, seq_records)
                    with ctx.lock:
                        ctx.status.generated_count += len(seq_records)
                else:
                    for fidx, img_path in valid_frames:
                        if ctx.cancel_event.is_set():
                            raise CancelledError("Job stopped by user.")
                        with ctx.lock:
                            ctx.status.current_frame = fidx
                        try:
                            recs = adapter.predict_frame(
                                fidx,
                                img_path,
                                ctx.task_meta,
                                ctx.params,
                                ctx.status.backend_type,
                                self.local_models,
                            )
                            self.run_store.append_records(wdir, recs)
                            succeeded_frames.append(fidx)
                            with ctx.lock:
                                ctx.status.succeeded_frames += 1
                                ctx.status.processed_frames += 1
                                ctx.status.generated_count += len(recs)
                        except CancelledError:
                            raise
                        except Exception as frame_exc:
                            logger.warning("Frame %s inference error: %s", fidx, frame_exc)
                            with ctx.lock:
                                ctx.status.failed_frames += 1
                                ctx.status.processed_frames += 1
                                ctx.status.frame_errors.append(
                                    {"frame": fidx, "error": str(frame_exc)}
                                )

            # Validate predictions against task schema (streaming read from predictions.jsonl)
            merger = AnnotationMerger()
            _, _, _, val_report = merger.validate_and_build_candidates(
                self.run_store.iter_records(wdir),
                ctx.task_meta,
                frame_sizes_override=frame_sizes_obs,
            )

            # Pre-render up to MAX_PRE_RENDERED_PREVIEWS representative 2D frames
            preview_frames = (
                []
                if is_pointcloud
                else select_preview_frames(succeeded_frames, limit=MAX_PRE_RENDERED_PREVIEWS)
            )
            rendered_frames: List[int] = []
            for p_idx in preview_frames:
                p_path = ctx.frame_paths.get(p_idx)
                if not p_path or not p_path.is_file():
                    continue
                frame_recs = self.run_store.read_frame_records(wdir, p_idx)
                jpg_bytes = render_frame_preview_bytes(p_path, frame_recs, p_idx)
                if jpg_bytes:
                    (wdir / "previews" / f"preview_{p_idx:06d}.jpg").write_bytes(jpg_bytes)
                    rendered_frames.append(p_idx)

            _finalize_resources()
            with ctx.lock:
                ctx.status.validation_report = val_report
                ctx.status.preview_frames = rendered_frames
                ctx.status.current_frame = None
                if ctx.cancel_event.is_set():
                    ctx.status.state = JobState.CANCELLED
                elif len(target_frames) > 0 and ctx.status.succeeded_frames == 0 and ctx.status.failed_frames > 0:
                    ctx.status.state = JobState.FAILED
                    ctx.status.error = (
                        ctx.status.frame_errors[0]["error"]
                        if ctx.status.frame_errors
                        else "All frames failed during processing."
                    )
                else:
                    ctx.status.state = JobState.COMPLETED
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()

        except CancelledError:
            _finalize_resources()
            with ctx.lock:
                ctx.status.state = JobState.CANCELLED
                ctx.status.current_frame = None
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()
        except ModelNotInstalledError as exc:
            _finalize_resources()
            with ctx.lock:
                ctx.status.state = JobState.FAILED
                ctx.status.error = str(exc)
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()
        except Exception as exc:
            logger.exception("Auto-labeling job %s failed", ctx.status.job_id)
            _finalize_resources()
            with ctx.lock:
                ctx.status.state = JobState.FAILED
                ctx.status.error = str(exc)
                ctx.status.finished_at = datetime.now(timezone.utc).isoformat()
        finally:
            _finalize_resources()

    def get_preview_bytes(self, job_id: str, frame_idx: int) -> Optional[bytes]:
        ctx = self.get_context(job_id)
        if ctx is None:
            return None
        wdir = Path(ctx.status.workspace_dir)
        cached = wdir / "previews" / f"preview_{frame_idx:06d}.jpg"
        if cached.is_file():
            return cached.read_bytes()
        frame_path = ctx.frame_paths.get(frame_idx)
        if frame_path and frame_path.is_file():
            recs = self.run_store.read_frame_records(wdir, frame_idx)
            return render_frame_preview_bytes(frame_path, recs, frame_idx)
        return None

    def upload_job(
        self,
        job_id: str,
        *,
        merge_mode: MergeMode = MergeMode.SAFE_APPEND,
        chunk_size: int = 100,
    ) -> tuple[ValidationReport, UploadReceipt]:
        """Re-fetch fresh CVAT annotations snapshot, merge non-destructively, and upload via PATCH."""
        ctx = self.get_context(job_id)
        if ctx is None:
            raise ConfigurationError(f"Unknown job ID: {job_id!r}")
        wdir = Path(ctx.status.workspace_dir)
        client = self.cvat_client_factory()
        try:
            svc = TaskService(client)
            fresh_meta, fresh_existing = svc.inspect_task(
                task_id=ctx.task_meta.task_id,
                job_id=ctx.task_meta.job_id,
            )
            frame_sizes = {
                fidx: (
                    ctx.observed_frame_sizes.get(fidx)
                    or ctx.task_meta.frame_sizes.get(fidx)
                    or fresh_meta.frame_sizes.get(fidx, (10000, 10000))
                )
                for fidx in fresh_meta.active_frames
            }
            # Include any observed frame dimensions from downloaded 2D images
            if fresh_meta.data_type != DataType.POINTCLOUD_3D:
                for fidx, p in ctx.frame_paths.items():
                    if fidx not in ctx.observed_frame_sizes and fidx not in fresh_meta.frame_sizes and p.is_file():
                        import cv2

                        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                        if img is not None:
                            frame_sizes[fidx] = (img.shape[1], img.shape[0])

            merger = AnnotationMerger(chunk_size=chunk_size)
            c_shapes, c_tracks, c_tags, val_report = merger.validate_and_build_candidates(
                self.run_store.iter_records(wdir),
                fresh_meta,
                frame_sizes_override=frame_sizes,
            )
            processed_frames = set(ctx.frame_paths.keys()) or None
            final_shapes, final_tracks, final_tags, to_delete, val_report = merger.apply_merge_strategy(
                c_shapes,
                c_tracks,
                c_tags,
                fresh_existing,
                merge_mode,
                report=val_report,
                processed_frames=processed_frames,
            )

            receipt = merger.upload_to_cvat(
                client,
                fresh_meta.task_id,
                job_id,
                wdir,
                shapes=final_shapes,
                tracks=final_tracks,
                tags=final_tags,
                to_delete=to_delete,
                merge_mode=merge_mode,
                existing_snapshot=fresh_existing,
                cvat_job_id=fresh_meta.job_id,
                use_job_endpoint=fresh_meta.job_only_access,
            )
            with ctx.lock:
                ctx.status.validation_report = val_report
                ctx.status.upload_receipt = receipt
                ctx.status.state = JobState.UPLOADED
            return val_report, receipt
        finally:
            client.close()

    def rollback_job(self, job_id: str) -> UploadReceipt:
        """Surgical Undo: remove ONLY exact CVAT annotation IDs created by this job's upload."""
        ctx = self.get_context(job_id)
        if ctx is None:
            raise ConfigurationError(f"Unknown job ID: {job_id!r}")
        wdir = Path(ctx.status.workspace_dir)
        with ctx.lock:
            receipt = ctx.status.upload_receipt or self.run_store.load_latest_receipt(wdir)
        if receipt is None:
            raise ConfigurationError(f"No upload receipt found for job {job_id!r}.")
        client = self.cvat_client_factory()
        try:
            merger = AnnotationMerger()
            updated = merger.rollback_upload(client, receipt, wdir)
            with ctx.lock:
                ctx.status.upload_receipt = updated
                ctx.status.state = JobState.ROLLED_BACK
            return updated
        finally:
            client.close()
