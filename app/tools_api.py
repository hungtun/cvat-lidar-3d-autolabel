"""``/api/tools``: annotation tools called by the CVAT UI (docs/VINFAST_TOOLS_PLAN.md).

The UI sends the boxes it shows (unsaved edits included); a tool reads the job's point clouds and returns
proposed boxes with a report. Nothing is written to CVAT here: the UI previews, applies and saves.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.modules.lidar_3d.tools import limits
from app.modules.lidar_3d.tools.base import ToolBox, ToolContext, ToolInput, registered_tools

if TYPE_CHECKING:
    from app.server import PlatformContainer

MAX_BOXES = 5000
MAX_CONTEXT_BOXES = 50000


class ToolBoxModel(BaseModel):
    client_id: int
    label: str = ""
    frame: int = Field(ge=0)
    points: List[float] = Field(min_length=9, max_length=16)
    server_id: Optional[int] = None

    @field_validator("points")
    @classmethod
    def _finite(cls, points: List[float]) -> List[float]:
        if not all(math.isfinite(v) for v in points):
            raise ValueError("cuboid points must be finite numbers")
        return points


class ToolRequest(BaseModel):
    job_id: int = Field(gt=0)
    frame: Optional[int] = Field(default=None, ge=0)
    frames: Optional[List[int]] = None
    # The boxes the tool works on.
    boxes: List[ToolBoxModel] = Field(default_factory=list, max_length=MAX_BOXES)
    # Boxes the tool reads but does not change: other objects on the same frames, the object on other frames.
    context: List[ToolBoxModel] = Field(default_factory=list, max_length=MAX_CONTEXT_BOXES)
    # Ground anchors on the frames where they exist.
    anchors: List[ToolBoxModel] = Field(default_factory=list, max_length=MAX_BOXES)
    # First and last frame of the job.
    frame_range: Optional[Tuple[int, int]] = None
    options: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("frame_range")
    @classmethod
    def _ordered(cls, value: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if value is not None and not 0 <= value[0] <= value[1]:
            raise ValueError("frame_range must be [first, last] with 0 <= first <= last")
        return value


class ProposalModel(BaseModel):
    client_id: int
    frame: int
    points: List[float]


class ToolResponse(BaseModel):
    tool: str
    job_id: int
    proposals: List[ProposalModel]
    report: List[Dict[str, Any]]
    summary: str
    elapsed_ms: int


def _tool_boxes(models: List[ToolBoxModel]) -> List[ToolBox]:
    return [
        ToolBox(client_id=b.client_id, label=b.label, frame=b.frame, points=list(b.points), server_id=b.server_id)
        for b in models
    ]


def create_tools_router(ctx: "PlatformContainer") -> APIRouter:
    router = APIRouter(prefix="/api/tools", tags=["tools"])

    @router.get("")
    async def list_tools() -> Dict[str, Any]:
        """Tools this sidecar offers; the UI greys out menu entries that are not listed."""
        return {
            "tools": [
                {"id": spec.id, "title": spec.title, "dev_only": spec.dev_only}
                for spec in registered_tools().values()
            ],
            "point_cloud_cache": ctx.point_clouds.stats(),
        }

    @router.get("/size-limits")
    async def get_size_limits(labels: List[str] = Query(default=[])) -> Dict[str, Any]:
        """Size table per class (``[min, max]`` of l, w, h and the warning margin); ``labels`` maps names."""
        return limits.size_limits(labels)

    @router.post("/{tool_id}", response_model=ToolResponse)
    async def run_tool(tool_id: str, req: ToolRequest) -> ToolResponse:
        spec = registered_tools().get(tool_id)
        if spec is None:
            raise HTTPException(status_code=404, detail=f"Unknown tool '{tool_id}'.")
        tool_input = ToolInput(
            job_id=req.job_id,
            frame=req.frame,
            frames=req.frames,
            boxes=_tool_boxes(req.boxes),
            context=_tool_boxes(req.context),
            anchors=_tool_boxes(req.anchors),
            frame_range=tuple(req.frame_range) if req.frame_range is not None else None,
            options=dict(req.options),
        )
        started = time.perf_counter()
        result = await run_in_threadpool(
            spec.run, ToolContext(job_id=req.job_id, clouds=ctx.point_clouds), tool_input,
        )
        return ToolResponse(
            tool=tool_id,
            job_id=req.job_id,
            proposals=[ProposalModel(client_id=p.client_id, frame=p.frame, points=p.points) for p in result.proposals],
            report=result.report,
            summary=result.summary,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    return router
