"""``/api/guidelines``: upload a labeling guideline and see what the VLM understood (docs/GUIDELINE_PRELABEL_PLAN.md).

A run takes a guideline by id (``guideline_id`` in ``POST /api/jobs``). A person may correct the notes of the reading
first (QC); ``POST /read`` then takes the settings again from them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Any, Dict, List, Union

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, StringConstraints
from starlette.concurrency import run_in_threadpool

from app.modules.lidar_3d.nuscenes_pipeline import load_tuned_config

if TYPE_CHECKING:
    from app.server import PlatformContainer

MAX_UPLOAD_BYTES = 50_000_000

_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
_Word = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
_Unit = Annotated[str, StringConstraints(max_length=12)]


class NoteBody(BaseModel):
    """A note as a person writes it on the QC screen."""

    model_config = ConfigDict(extra="forbid")
    meaning: _Text
    labels: List[_Word] = Field(default=[], max_length=50)
    values: List[_Word] = Field(default=[], max_length=50)


class NewNoteBody(NoteBody):
    unit: _Unit  # the line it is for


class ProblemBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    unit: _Unit
    what: Annotated[str, StringConstraints(max_length=2000)]


class HandValueBody(BaseModel):
    """A value a person sets for one class; whether pre-label can take it is checked by the store."""

    model_config = ConfigDict(extra="forbid")
    value: Union[StrictBool, StrictInt, StrictFloat, Annotated[StrictStr, StringConstraints(max_length=200)]]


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

    @router.put("/{guideline_id}/notes/{number}")
    async def change_note(guideline_id: str, number: int, note: NoteBody) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.change_note, guideline_id, number, note.meaning, note.labels,
                                       note.values)

    @router.post("/{guideline_id}/notes")
    async def add_note(guideline_id: str, note: NewNoteBody) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.add_note, guideline_id, note.unit, note.meaning, note.labels,
                                       note.values)

    @router.put("/{guideline_id}/by-hand/{setting}/{cls}")
    async def set_by_hand(guideline_id: str, setting: str, cls: str, body: HandValueBody) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.set_by_hand, guideline_id, setting, cls, body.value)

    @router.delete("/{guideline_id}/by-hand/{setting}/{cls}")
    async def reset_by_hand(guideline_id: str, setting: str, cls: str) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.reset_by_hand, guideline_id, setting, cls)

    @router.post("/{guideline_id}/problems/checked")
    async def check_line(guideline_id: str, problem: ProblemBody) -> Dict[str, Any]:
        return await run_in_threadpool(ctx.guidelines.check_line, guideline_id, problem.unit, problem.what)

    return router
