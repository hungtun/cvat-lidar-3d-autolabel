"""``/api/tools``: annotation tools called by the CVAT UI (docs/BAO_CAO_HE_THONG.md, section 5.2).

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
from app.modules.lidar_3d.tools.base import ToolBox, ToolContext, ToolInput, by_frame, by_object, registered_tools
from app.modules.lidar_3d.tools.check_id import DECISIONS, CheckIdStore, check_id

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


class CheckIdRequest(BaseModel):
    job_id: int = Field(gt=0)
    # Every box of every track of the job (unsaved edits included).
    boxes: List[ToolBoxModel] = Field(default_factory=list, max_length=MAX_CONTEXT_BOXES)
    frame_dt: float = Field(default=0.5, gt=0.0, le=10.0)


class CheckIdReview(BaseModel):
    job_id: int = Field(gt=0)
    a_server_id: int
    b_server_id: int
    decision: str = Field(description="merged, rejected, dismissed, or reopen to forget the pair")
    note: Optional[str] = Field(default=None, max_length=500)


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

    @router.get("/job-metadata/{job_id}")
    async def get_job_metadata(
        job_id: int,
        include_cameras: bool = Query(default=False),
        frames: Optional[str] = Query(default=None),
    ) -> Dict[str, Any]:
        """Per-frame LiDAR-to-World poses (and optional camera calibration) for a CVAT 3D job.

        Used by frontend tools (Global Map, Apply full 3D box, 3D->2D projection, Best-View Camera)
        when a manually uploaded CVAT ZIP has plain ``.pcd`` headers without ``# NUSCENES_*`` lines.
        """
        parsed_frames: Optional[List[int]] = None
        if frames:
            try:
                parsed_frames = sorted({int(tok.strip()) for tok in frames.split(",") if tok.strip()})
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid frames parameter: {exc}") from exc

        def work() -> Dict[str, Any]:
            client = ctx.make_cvat_client()
            try:
                job_data = client.get_job(job_id)
                task_id = int(job_data.get("task_id") or 0)
                start_f = int(job_data.get("start_frame") or 0)
                stop_f = int(job_data.get("stop_frame") if job_data.get("stop_frame") is not None else start_f)
            finally:
                client.close()

            target_frames = parsed_frames if parsed_frames is not None else list(range(start_f, stop_f + 1))
            clouds = ctx.point_clouds.get_many(job_id, target_frames) if target_frames else {}
            poses_out: Dict[str, List[float]] = {
                str(f): [float(v) for v in clouds[f].pose.reshape(-1)]
                for f in sorted(clouds)
            }
            pose_source = ctx.point_clouds.job_pose_source(job_id, sorted(clouds))
            cameras_out: Dict[str, Dict[str, Any]] = {}
            calib_source = "none"
            camera_fn = getattr(ctx, "resolve_job_cameras", None)
            if include_cameras and callable(camera_fn):
                cameras_out, calib_source = camera_fn(job_id, task_id, sorted(clouds))
            elif pose_source in ("pcd_header", "task_calib"):
                calib_source = pose_source
            return {
                "job_id": int(job_id),
                "task_id": task_id,
                "pose_source": pose_source,
                "calib_source": calib_source,
                "poses": poses_out,
                "cameras": cameras_out,
            }

        return await run_in_threadpool(work)

    def store() -> CheckIdStore:
        return CheckIdStore(ctx.settings.workspaces_dir)  # settings may change at run time

    @router.post("/check-id")
    async def run_check_id(req: CheckIdRequest) -> Dict[str, Any]:
        """Pairs of tracks that are probably one object (phase 7); reviewed pairs are left out."""
        boxes = _tool_boxes(req.boxes)
        started = time.perf_counter()

        def work() -> Dict[str, Any]:
            frames = sorted({b.frame for b in boxes})
            if frames:
                frames = list(range(frames[0], frames[-1] + 1))
            clouds = ctx.point_clouds.get_many(req.job_id, frames) if frames else {}
            return check_id(by_object(boxes), clouds, others=by_frame(boxes), reviewed=store().read(req.job_id),
                            dt=req.frame_dt)

        result = await run_in_threadpool(work)
        result.update(job_id=req.job_id, elapsed_ms=int((time.perf_counter() - started) * 1000))
        return result

    @router.post("/check-id/review")
    async def review_check_id(req: CheckIdReview) -> Dict[str, Any]:
        """Keep a decision on a pair (``merged`` / ``rejected`` / ``dismissed``), or ``reopen`` it."""
        if req.decision not in DECISIONS + ("reopen",):
            raise HTTPException(status_code=422, detail=f"decision must be one of {', '.join(DECISIONS)} or reopen")
        extra = {"note": req.note} if req.note else None
        entry = store().record(req.job_id, req.a_server_id, req.b_server_id, req.decision, extra)
        return {"job_id": req.job_id, "entry": entry}

    @router.get("/check-id/{job_id}/reviewed")
    async def reviewed_check_id(job_id: int) -> Dict[str, Any]:
        return {"job_id": job_id, "reviewed": list(store().read(job_id).values())}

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
        summary = result.summary
        touched_frames = {b.frame for b in tool_input.boxes}
        if tool_input.frame is not None:
            touched_frames.add(int(tool_input.frame))
        if tool_input.frames:
            touched_frames.update(int(f) for f in tool_input.frames)
        if (
            ctx.point_clouds.job_pose_source(req.job_id, touched_frames or None) == "ego_motion_icp"
            and "ego-motion" not in summary.lower()
        ):
            summary = f"{summary} (estimated LiDAR ego-motion)"
        return ToolResponse(
            tool=tool_id,
            job_id=req.job_id,
            proposals=[ProposalModel(client_id=p.client_id, frame=p.frame, points=p.points) for p in result.proposals],
            report=result.report,
            summary=summary,
            elapsed_ms=int((time.perf_counter() - started) * 1000),
        )

    return router
