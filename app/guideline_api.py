"""``/api/guidelines``: upload a labeling guideline and see what the VLM understood (docs/GUIDELINE_PRELABEL_PLAN.md).

A run takes a guideline by id (``guideline_id`` in ``POST /api/jobs``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.concurrency import run_in_threadpool

from app.modules.lidar_3d.nuscenes_pipeline import load_tuned_config

if TYPE_CHECKING:
    from app.server import PlatformContainer

MAX_UPLOAD_BYTES = 50_000_000


def create_guideline_router(ctx: "PlatformContainer") -> APIRouter:
    router = APIRouter(prefix="/api/guidelines", tags=["guidelines"])

    @router.get("")
    async def list_guidelines() -> Dict[str, Any]:
        """Guidelines, the last uploaded first, and what pre-label does without one."""
        config = load_tuned_config()
        return {
            "guidelines": await run_in_threadpool(ctx.guidelines.list),
            "defaults": {"max_distance_m": config.class_max_range_m, "max_gap_frames": config.gap_fill_max_frames},
        }

    @router.post("")
    async def upload_guideline(request: Request, name: str = Query(default="", max_length=500)) -> Dict[str, Any]:
        """The file is the request body; the extension of ``name`` says how to read it. It is sent to Gemini in the
        background: poll the list for the result."""
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail=f"The file is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
        return await run_in_threadpool(ctx.guidelines.add, name, bytes(body))

    @router.post("/{guideline_id}/read")
    async def read_again(guideline_id: str) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.read_again, guideline_id)

    return router
