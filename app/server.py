"""FastAPI Dashboard server & REST API for Super Ultra Auto Labeling Tool."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__
from app.backends.local_models import LocalModelManager
from app.config.settings import AppSettings, load_settings, save_settings
from app.core.enums import BackendType, DataType, MergeMode
from app.core.exceptions import (
    AutoLabelError,
    CVATConnectionError,
    ConfigurationError,
    ModelNotInstalledError,
)
from app.cvat.client import CVATClient
from app.cvat.task_service import TaskMetadata, TaskService
from app.modules.base_adapter import ModuleAdapter
from app.modules.lidar_3d.calibration_resolver import CalibrationResolver, serialize_cameras_for_api
from app.modules.lidar_3d.optional_weights import optional_weights_status
from app.modules.lidar_3d.run_modes import CloudStartError, describe_run_modes, start_cloud_gpu
from app.modules.lidar_3d.tools.pointcloud_cache import PointCloudCache
from app.modules.registry import CapabilityRegistry
from app.pipeline.batch_queue import BatchQueue, default_params, pick_option
from app.pipeline.job_runner import JobRunner
from app.pipeline.qc_service import run_job_qc
from app.pipeline.review_log import ReviewLogStore, summarize
from app.pipeline.run_store import RunStore
from app.tools_api import create_tools_router

logger = logging.getLogger(__name__)

UI_DIR = Path(__file__).resolve().parent / "ui"


class SettingsUpdateRequest(BaseModel):
    cvat_host: Optional[str] = None
    cvat_username: Optional[str] = None
    cvat_password: Optional[str] = None
    cvat_token: Optional[str] = None
    cvat_org: Optional[str] = None
    cvat_verify_ssl: Optional[bool] = None
    device: Optional[str] = None


class InspectTaskRequest(BaseModel):
    task_id: Optional[int] = None
    job_id: Optional[int] = None


class ModelDownloadRequest(BaseModel):
    confirmed: bool = False
    hf_token: str = ""
    async_download: bool = True


class PreflightRequest(BaseModel):
    task_id: int
    module_id: str
    backend_type: BackendType = BackendType.LOCAL
    params: Dict[str, Any] = Field(default_factory=dict)


class StartJobRequest(BaseModel):
    task_id: int
    module_id: str
    backend_type: BackendType = BackendType.LOCAL
    params: Dict[str, Any] = Field(default_factory=dict)
    frame_subset: Optional[List[int]] = None
    # Downloaded frames are a per-run cache (80-150 MB): upload uses predictions.jsonl + fresh CVAT data, rollback the
    # receipt + backup, and 3D runs have no frame previews. Keep them only when asked (debugging).
    cleanup_frames_after_run: bool = True


class QCRunRequest(BaseModel):
    job_id: int
    check_ground: bool = True
    max_ground_frames: int = Field(default=60, ge=0, le=1000)


class ReviewLogRequest(BaseModel):
    entries: List[Dict[str, Any]] = Field(default_factory=list, max_length=500)


class BatchAddRequest(BaseModel):
    task_ids: List[int] = Field(min_length=1, max_length=500)
    merge_mode: MergeMode = MergeMode.REPLACE_AUTO_ONLY
    run_on: Optional[Literal["cpu", "gpu", "cloud"]] = None


class UploadJobRequest(BaseModel):
    merge_mode: MergeMode = MergeMode.SAFE_APPEND
    chunk_size: int = 100


def default_adapters() -> List[ModuleAdapter]:
    """Build registered 3D module adapters."""
    adapters: List[ModuleAdapter] = []
    for mod_path, cls_name in (
        ("app.modules.lidar_3d.adapter", "Lidar3DDetectionAdapter"),
    ):
        try:
            module = __import__(mod_path, fromlist=[cls_name])
            adapters.append(getattr(module, cls_name)())
        except ImportError:
            continue
    return adapters


class PlatformContainer:
    """Shared application state container cleanly injectable for tests."""

    def __init__(
        self,
        settings: Optional[AppSettings] = None,
        adapters: Optional[List[ModuleAdapter]] = None,
        cvat_transport_adapter: Optional[Any] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self.local_models = LocalModelManager(self.settings)
        self.registry = CapabilityRegistry(
            adapters if adapters is not None else default_adapters()
        )
        self.run_store = RunStore(self.settings.workspaces_dir)
        self.task_cache: Dict[int, TaskMetadata] = {}
        self._cvat_transport_adapter = cvat_transport_adapter

        def make_cvat_client() -> CVATClient:
            return CVATClient(
                self.settings.cvat_host,
                username=self.settings.cvat_username,
                password=self.settings.cvat_password,
                token=self.settings.cvat_token,
                org=self.settings.cvat_org,
                verify_ssl=self.settings.cvat_verify_ssl,
                adapter=self._cvat_transport_adapter,
            )

        self.make_cvat_client = make_cvat_client
        self.calibration_resolver = CalibrationResolver(self.settings.project_root)
        self._job_meta_cache: Dict[int, Dict[str, Any]] = {}
        # Frames read by the annotation tools (/api/tools), shared by every request.
        self.point_clouds = PointCloudCache(make_cvat_client, pose_provider=self._resolve_job_poses)
        self.job_runner = JobRunner(
            run_store=self.run_store,
            registry=self.registry,
            local_models=self.local_models,
            cvat_client_factory=make_cvat_client,
        )
        self.batch_queue = BatchQueue(
            self.job_runner,
            self.prepare_batch_task,
            state_path=Path(self.settings.workspaces_dir) / "batch_queue.json",
        )

    def prepare_batch_task(self, task_id: int):
        """What the dashboard does before a run with its defaults: inspect the task, pick the option and params."""
        client = self.make_cvat_client()
        try:
            meta, _ = TaskService(client).inspect_task(task_id=task_id)
        finally:
            client.close()
        self.task_cache[meta.task_id] = meta
        option = pick_option(self.registry.build_matrix(meta, self.local_models))
        if option is None:
            raise ConfigurationError("This task has no 3D point cloud data that auto-labeling can run on.")
        if not option.get("enabled") or option.get("disabled_reason"):
            raise ConfigurationError(option.get("disabled_reason") or "Auto-labeling is not available for this task.")
        return meta, option["module_id"], BackendType(option["backend"]), default_params(option)

    def _get_job_task_info(self, job_id: int) -> Dict[str, Any]:
        jid = int(job_id)
        cached = self._job_meta_cache.get(jid)
        if cached is not None:
            return cached
        client = self.make_cvat_client()
        try:
            job_data = client.get_job(jid)
            task_id = int(job_data.get("task_id") or 0)
            data_id: Optional[int] = None
            raw_data_id = job_data.get("data")
            if task_id > 0:
                try:
                    task_data = client.get_task(task_id)
                    if task_data.get("data") is not None:
                        raw_data_id = task_data.get("data")
                except Exception:
                    pass
            if isinstance(raw_data_id, dict) and raw_data_id.get("id") is not None:
                data_id = int(raw_data_id["id"])
            elif raw_data_id is not None:
                try:
                    data_id = int(raw_data_id)
                except (TypeError, ValueError):
                    data_id = None

            frame_names: Dict[int, str] = {}
            total_frames = 0
            try:
                data_meta = client.get_job_data_meta(jid)
                total_frames = int(data_meta.get("size") or 0)
                start_f = int(data_meta.get("start_frame") or job_data.get("start_frame") or 0)
                frames_list = data_meta.get("frames") or []
                for idx, finfo in enumerate(frames_list):
                    fnum = idx if len(frames_list) == total_frames else (start_f + idx)
                    name = str(finfo.get("name") or f"frame_{fnum:06d}")
                    frame_names[fnum] = name
            except Exception:
                pass
            info = {
                "job_id": jid,
                "task_id": task_id,
                "data_id": data_id,
                "frame_names": frame_names,
                "total_frames": total_frames or len(frame_names),
            }
            self._job_meta_cache[jid] = info
            return info
        finally:
            client.close()

    def _resolve_job_poses(self, job_id: int, frames: List[int]) -> Dict[int, Any]:
        info = self._get_job_task_info(job_id)
        resolved, _src = self.calibration_resolver.resolve_task_frames(
            frames=frames,
            frame_names=info["frame_names"],
            data_id=info["data_id"],
            total_frames=info["total_frames"],
        )
        return {
            f: r.calib.T_lidar_to_global
            for f, r in resolved.items()
            if r.calib.T_lidar_to_global is not None
        }

    def resolve_job_cameras(
        self,
        job_id: int,
        task_id: int,
        frames: List[int],
    ) -> tuple[Dict[str, Dict[str, Any]], str]:
        info = self._get_job_task_info(job_id)
        resolved, dominant = self.calibration_resolver.resolve_task_frames(
            frames=frames,
            frame_names=info["frame_names"],
            data_id=info["data_id"],
            total_frames=info["total_frames"],
        )
        cameras_out: Dict[str, Dict[str, Any]] = {}
        for f, hit in sorted(resolved.items()):
            if hit.calib.cameras:
                cameras_out[str(f)] = serialize_cameras_for_api(hit.calib)
        return cameras_out, dominant

    def refresh_settings(self, new_settings: AppSettings) -> None:
        self.settings = new_settings
        self.local_models.settings = new_settings
        # The CVAT host or account may have changed: cached frames may belong to another server.
        self.point_clouds.clear()
        self._job_meta_cache.clear()


def create_app(container: Optional[PlatformContainer] = None) -> FastAPI:
    """Create the FastAPI application wrapping ``PlatformContainer``."""
    ctx = container or PlatformContainer()
    app = FastAPI(title="CVAT 3D LiDAR Auto-Labeling Tool", version=__version__)
    app.state.container = ctx

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_embed_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Cross-Origin-Embedder-Policy", "credentialless")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        return response

    if UI_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")

    app.include_router(create_tools_router(ctx))

    @app.exception_handler(AutoLabelError)
    async def handle_autolabel_error(_, exc: AutoLabelError) -> JSONResponse:
        code = 400
        if isinstance(exc, ModelNotInstalledError):
            code = 409
        elif isinstance(exc, CVATConnectionError):
            code = 502
        return JSONResponse(status_code=code, content={"detail": str(exc), "error_type": type(exc).__name__})

    @app.exception_handler(PermissionError)
    async def handle_permission_error(_, exc: PermissionError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc), "error_type": "PermissionError"})

    @app.get("/")
    async def serve_dashboard():
        index = UI_DIR / "index.html"
        if not index.is_file():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return FileResponse(str(index), headers={"Cache-Control": "no-cache"})

    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "device": ctx.local_models.select_device(),
            "adapters_registered": [a.module_id for a in ctx.registry.list_adapters()],
            "backend_mode": "local",
            "optional_weights": optional_weights_status(ctx.local_models.settings.project_root),
        }

    @app.get("/api/settings")
    async def get_settings() -> Dict[str, Any]:
        return ctx.settings.to_public_dict()

    @app.post("/api/settings")
    async def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
        updates = req.model_dump(exclude_none=True)
        fresh = save_settings(updates, ctx.settings)
        ctx.refresh_settings(fresh)
        return fresh.to_public_dict()

    @app.post("/api/cvat/inspect")
    async def inspect_cvat_task(req: InspectTaskRequest) -> Dict[str, Any]:
        if req.task_id is None and req.job_id is None:
            raise HTTPException(status_code=400, detail="Provide either task_id or job_id.")
        client = ctx.make_cvat_client()
        try:
            svc = TaskService(client)
            meta, _ = svc.inspect_task(task_id=req.task_id, job_id=req.job_id)
            ctx.task_cache[meta.task_id] = meta
            matrix = ctx.registry.build_matrix(meta, ctx.local_models)
            return {
                "task": meta.model_dump(),
                "capabilities": matrix,
            }
        finally:
            client.close()

    @app.post("/api/qc/run")
    async def run_auto_qc(req: QCRunRequest) -> Dict[str, Any]:
        """Run Auto QC on the job's current annotations (read-only; nothing is written to CVAT)."""
        from starlette.concurrency import run_in_threadpool

        def _run() -> Dict[str, Any]:
            client = ctx.make_cvat_client()
            try:
                return run_job_qc(
                    client,
                    req.job_id,
                    check_ground=req.check_ground,
                    max_ground_frames=req.max_ground_frames,
                    workspaces_dir=Path(ctx.settings.workspaces_dir),
                )
            finally:
                client.close()

        return await run_in_threadpool(_run)

    @app.post("/api/qc/dashboard")
    async def qc_dashboard(req: QCRunRequest) -> Dict[str, Any]:
        """QC overview of a job: errors by type (CheckID included), auto label boxes fixed, review time."""
        from starlette.concurrency import run_in_threadpool

        from app.pipeline.qc_dashboard import job_dashboard

        def _run() -> Dict[str, Any]:
            client = ctx.make_cvat_client()
            try:
                return job_dashboard(
                    client,
                    req.job_id,
                    clouds=ctx.point_clouds,
                    workspaces_dir=Path(ctx.settings.workspaces_dir),
                    check_ground=req.check_ground,
                    max_ground_frames=req.max_ground_frames,
                )
            finally:
                client.close()

        return await run_in_threadpool(_run)

    @app.post("/api/review-log")
    async def append_review_log(req: ReviewLogRequest) -> Dict[str, Any]:
        """Store cuboid review visits sent by the CVAT UI (seconds per box, edits)."""
        stored = ReviewLogStore(ctx.settings.workspaces_dir).append(req.entries)
        return {"stored": stored}

    @app.get("/api/review-log/{job_id}/summary")
    async def review_log_summary(job_id: int) -> Dict[str, Any]:
        rows = ReviewLogStore(ctx.settings.workspaces_dir).read(job_id)
        return {"job_id": job_id, **summarize(rows)}

    @app.get("/api/review-log/{job_id}.csv")
    async def review_log_csv(job_id: int) -> Response:
        csv_text = ReviewLogStore(ctx.settings.workspaces_dir).to_csv(job_id)
        return Response(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="review_log_job_{job_id}.csv"'},
        )

    @app.get("/api/capabilities")
    async def get_capabilities(
        task_id: Optional[int] = Query(default=None),
        data_type: Optional[DataType] = Query(default=None),
    ) -> Dict[str, Any]:
        meta = ctx.task_cache.get(task_id) if task_id is not None else None
        return ctx.registry.build_matrix(
            meta,
            ctx.local_models,
            selected_data_type=data_type,
        )

    @app.get("/api/models")
    async def list_models() -> Dict[str, Any]:
        return {
            "models": ctx.local_models.list_models(),
            "storage": ctx.local_models.storage_summary(),
        }

    @app.post("/api/models/{model_id}/download")
    async def download_model(model_id: str, req: ModelDownloadRequest) -> Dict[str, Any]:
        if not req.confirmed:
            raise HTTPException(
                status_code=400,
                detail="Explicit confirmation required: set confirmed=true before downloading model weights.",
            )
        if req.async_download:
            prog = ctx.local_models.start_download_async(
                model_id, confirmed=True, hf_token=req.hf_token
            )
        else:
            prog = ctx.local_models.download_model(
                model_id, confirmed=True, hf_token=req.hf_token
            )
        return prog.model_dump()

    @app.get("/api/models/{model_id}/download")
    async def download_model_status(model_id: str) -> Dict[str, Any]:
        ctx.local_models.get_catalog_entry(model_id)
        return ctx.local_models.get_download_progress(model_id).model_dump()

    @app.delete("/api/models/{model_id}")
    async def delete_model(model_id: str) -> Dict[str, Any]:
        deleted = ctx.local_models.delete_downloaded_model(model_id)
        return {"model_id": model_id, "deleted": deleted}

    @app.post("/api/jobs/preflight")
    async def preflight_job(req: PreflightRequest) -> Dict[str, Any]:
        meta = ctx.task_cache.get(req.task_id)
        if meta is None:
            raise HTTPException(status_code=404, detail=f"Inspect task {req.task_id} before preflight.")
        adapter = ctx.registry.get_adapter(req.module_id)
        if adapter is None:
            raise HTTPException(status_code=404, detail=f"Unknown module {req.module_id!r}.")
        rep = adapter.preflight_check(meta, req.params, req.backend_type, ctx.local_models)
        return rep.model_dump()

    @app.post("/api/jobs")
    async def start_job(req: StartJobRequest) -> Dict[str, Any]:
        meta = ctx.task_cache.get(req.task_id)
        if meta is None:
            client = ctx.make_cvat_client()
            try:
                meta, _ = TaskService(client).inspect_task(task_id=req.task_id)
                ctx.task_cache[meta.task_id] = meta
            finally:
                client.close()
        status = ctx.job_runner.start_job(
            task_meta=meta,
            module_id=req.module_id,
            backend_type=req.backend_type,
            params=req.params,
            frame_subset=req.frame_subset,
            cleanup_frames_after_run=req.cleanup_frames_after_run,
        )
        return status.model_dump()

    @app.get("/api/run-modes")
    def run_modes() -> Dict[str, Any]:
        """Where a run's 2D detection can happen now (cpu / gpu / cloud) and the default choice."""
        return describe_run_modes()

    @app.post("/api/run-modes/cloud/start")
    def start_cloud() -> Dict[str, Any]:
        """The dashboard's "Find a T4": the bridge looks for a Colab GPU in the background."""
        try:
            return start_cloud_gpu()
        except CloudStartError as exc:
            raise HTTPException(status_code=409, detail=exc.reason) from exc

    @app.post("/api/batch")
    async def add_to_batch(req: BatchAddRequest) -> Dict[str, Any]:
        """Queue tasks to auto-label one after another; each is uploaded to CVAT when its run ends."""
        out = ctx.batch_queue.add(req.task_ids, req.merge_mode, run_on=req.run_on)
        return {
            "added": [it.model_dump() for it in out["added"]],
            "skipped_task_ids": out["skipped_task_ids"],
        }

    @app.get("/api/batch")
    async def list_batch() -> Dict[str, Any]:
        return {"items": [it.model_dump() for it in ctx.batch_queue.list()]}

    @app.post("/api/batch/{item_id}/cancel")
    async def cancel_batch_item(item_id: str) -> Dict[str, Any]:
        item = ctx.batch_queue.cancel(item_id)
        if item is None:
            raise HTTPException(status_code=404, detail=f"Queue item {item_id!r} not found.")
        return item.model_dump()

    @app.post("/api/batch/clear")
    async def clear_batch() -> Dict[str, Any]:
        return {"removed": ctx.batch_queue.clear_finished()}

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> Dict[str, Any]:
        status = ctx.job_runner.get_job(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        return status.model_dump()

    @app.post("/api/jobs/{job_id}/stop")
    async def stop_job(job_id: str) -> Dict[str, Any]:
        status = ctx.job_runner.stop_job(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
        return status.model_dump()

    @app.get("/api/jobs/{job_id}/preview/{frame_idx}")
    async def get_job_preview(job_id: str, frame_idx: int):
        data = ctx.job_runner.get_preview_bytes(job_id, frame_idx)
        if data is None:
            raise HTTPException(status_code=404, detail=f"Preview unavailable for frame {frame_idx}.")
        return Response(content=data, media_type="image/jpeg")

    @app.post("/api/jobs/{job_id}/upload")
    async def upload_job(job_id: str, req: UploadJobRequest) -> Dict[str, Any]:
        report, receipt = ctx.job_runner.upload_job(
            job_id,
            merge_mode=req.merge_mode,
            chunk_size=req.chunk_size,
        )
        return {
            "validation_report": report.model_dump(),
            "receipt": receipt.model_dump(),
        }

    @app.post("/api/jobs/{job_id}/rollback")
    async def rollback_job(job_id: str) -> Dict[str, Any]:
        receipt = ctx.job_runner.rollback_job(job_id)
        return {"receipt": receipt.model_dump()}

    return app
