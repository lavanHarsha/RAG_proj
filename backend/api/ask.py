import asyncio
from time import perf_counter
from typing import Annotated, Literal

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from starlette.concurrency import run_in_threadpool

from ..retrieval.search import SearchMode
from ..verification.conflicts import ConflictStatus
from ..verification.verify import ClaimLabel
from .auth import CurrentSession
from .errors import ApiError
from .schemas import Identifier, SourceChunk

router = APIRouter(tags=["answers"])


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Literal['question'] = 'question'

    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    collection_id: Identifier
    document_ids: list[Identifier] | None = Field(
        default=None, max_length=1000, description="Omit to use all ready documents in the collection.",
    )
    mode: SearchMode = "hybrid_rerank"


class SummaryRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task: Literal['summary']
    collection_id: Identifier
    document_ids: list[Identifier] = Field(min_length=1, max_length=1)


class ComparisonRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    task: Literal['comparison']
    collection_id: Identifier
    document_ids: list[Identifier] = Field(min_length=2, max_length=2)
    aspects: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=140)]] = Field(
        min_length=1, max_length=5,
    )

    @model_validator(mode='after')
    def unique_choices(self):
        if self.document_ids[0] == self.document_ids[1] or len({aspect.casefold() for aspect in self.aspects}) != len(self.aspects):
            raise ValueError('Select distinct documents and aspects.')
        return self


class AnswerSentence(BaseModel):
    text: str
    chunk_ids: list[str]
    missing_citation: bool


class AnswerTimings(BaseModel):
    retrieval_ms: float
    evidence_ms: float
    generation_ms: float
    verification_ms: float
    total_ms: float


class CheckedEvidence(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    char_start: int
    char_end: int
    label: ClaimLabel
    scores: dict[str, float]
    relevance: float


class VerifiedClaim(BaseModel):
    id: str
    text: str
    sentence_index: int
    cited_chunk_ids: list[str]
    label: ClaimLabel
    evidence_sentence: str | None
    evidence: list[CheckedEvidence]
    mixed_evidence: bool
    sources_disagree: bool


class AskResponse(BaseModel):
    answer_id: str
    answer: str
    sentences: list[AnswerSentence]
    claims: list[VerifiedClaim]
    sources: list[SourceChunk]
    provider: str
    model: str | None
    verification_model: str | None
    mode: SearchMode
    abstained: bool
    timings: AnswerTimings


class TaskPending(BaseModel):
    job_id: str


class TaskDocument(BaseModel):
    id: str
    filename: str


class SummarySentence(BaseModel):
    text: str
    chunk_ids: list[str] = Field(min_length=1)


class TaskResponse(BaseModel):
    answer_id: str
    answer: str
    sources: list[SourceChunk]
    verification_model: str


class SummaryResponse(TaskResponse):
    task: Literal['summary']
    document: TaskDocument
    sentences: list[SummarySentence]
    model: str | None
    covered_chunks: int
    total_chunks: int


class QuoteWindow(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    char_start: int
    char_end: int


class ComparisonCell(SummarySentence):
    evidence: QuoteWindow
    scope: dict[str, list[str]]


class ConflictResponse(BaseModel):
    status: ConflictStatus
    reason: str | None
    forward: float | None
    reverse: float | None


class ComparisonRow(BaseModel):
    aspect: str
    cells: tuple[ComparisonCell | None, ComparisonCell | None]
    conflict: ConflictResponse


class ComparisonResponse(TaskResponse):
    task: Literal['comparison']
    documents: tuple[TaskDocument, TaskDocument]
    rows: list[ComparisonRow]


@router.post('/ask', responses={202: {'model': TaskPending}})
async def ask(payload: AskRequest | SummaryRequest | ComparisonRequest, request: Request,
              response: Response, session: CurrentSession) -> AskResponse | TaskPending:
    worker = request.app.state.extraction
    jobs = worker.ask
    if not isinstance(payload, AskRequest):
        job_id = await run_in_threadpool(jobs.submit_task, session.id, payload.collection_id, payload.document_ids,
                                         payload.task, payload.aspects if isinstance(payload, ComparisonRequest) else [])
        worker.wake.set()
        response.status_code = 202
        return TaskPending(job_id=job_id)
    deadline = perf_counter() + request.app.state.settings.ollama_timeout_seconds + 45
    job_id = await run_in_threadpool(
        jobs.submit, session.id, payload.collection_id, payload.document_ids, payload.question, payload.mode,
    )
    worker.wake.set()
    while True:
        result = await run_in_threadpool(jobs.result, session.id, job_id)
        if result is not None:
            return AskResponse.model_validate(result)
        if perf_counter() >= deadline:
            await run_in_threadpool(jobs.cancel, session.id, job_id)
            raise ApiError(504, "ask_timeout", "Answer generation exceeded the response deadline. Retry shortly.")
        await asyncio.sleep(0.15)


@router.get('/ask/jobs/{job_id}', responses={202: {'model': TaskPending}})
async def document_task(job_id: Identifier, request: Request, response: Response,
                        session: CurrentSession) -> SummaryResponse | ComparisonResponse | TaskPending:
    result = await run_in_threadpool(request.app.state.extraction.ask.task_result, session.id, job_id)
    if result is None:
        response.status_code = 202
        return TaskPending(job_id=job_id)
    if result['task'] == 'summary':
        return SummaryResponse.model_validate(result)
    return ComparisonResponse.model_validate(result)
