import asyncio
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.concurrency import run_in_threadpool

from ..retrieval.search import CANDIDATE_LIMIT, SearchMode
from .auth import CurrentSession
from .errors import ApiError

router = APIRouter(tags=["retrieval"])
WAIT_SECONDS = 45
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    collection_id: Identifier
    document_ids: list[Identifier] | None = Field(
        default=None, max_length=1000, description="Omit to search all ready documents in the collection.",
    )
    mode: SearchMode
    top_k: int | None = Field(default=None, ge=1, le=CANDIDATE_LIMIT, description="Defaults to TOP_K (5).")


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    filename: str
    page_start: int | None
    page_end: int | None
    line_start: int | None
    line_end: int | None
    heading: str | None
    paragraph_no: int | None
    paragraph_end: int | None
    char_start: int
    char_end: int
    score: float
    rank: int


class SearchResponse(BaseModel):
    mode: SearchMode
    top_k: int
    time_ms: float = Field(description="Retrieval time in milliseconds, excluding time in the job queue.")
    results: list[SearchHit]


@router.post("/search")
async def search(payload: SearchRequest, request: Request, session: CurrentSession) -> SearchResponse:
    worker = request.app.state.extraction
    jobs = worker.search
    top_k = payload.top_k if payload.top_k is not None else request.app.state.settings.top_k
    started = perf_counter()
    job_id = await run_in_threadpool(
        jobs.submit, session.id, payload.collection_id, payload.document_ids, payload.query, payload.mode, top_k,
    )
    if job_id is None:
        return SearchResponse(
            mode=payload.mode, top_k=top_k, time_ms=round((perf_counter() - started) * 1000, 3), results=[],
        )
    worker.wake.set()
    while True:
        result = await run_in_threadpool(jobs.result, session.id, job_id)
        if result is not None:
            return SearchResponse(mode=payload.mode, top_k=top_k, **result)
        if perf_counter() - started >= WAIT_SECONDS:
            await run_in_threadpool(jobs.cancel, session.id, job_id)
            raise ApiError(503, "search_timeout", "Search exceeded the response deadline. Retry shortly.",
                           {"Retry-After": "1"})
        await asyncio.sleep(0.05)
