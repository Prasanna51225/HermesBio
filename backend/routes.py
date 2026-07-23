"""
backend/routes.py
-----------------
All HermesBio API routes, mounted under the /api prefix.

Endpoints
---------
  POST  /api/research/start
      Accept a research question, create a ResearchQuestion model, fire the
      HermesBio pipeline as a FastAPI BackgroundTask, and immediately return
      the job_id to the caller.

  GET   /api/research/status/{job_id}
      Poll the Redis state for the current pipeline stage.  Returns:
        - job_id, status (e.g. "literature"), current_agent (human label),
          progress (0-100%), error_message, critic_iterations, updated_at.

  GET   /api/research/report/{job_id}
      Return the final Markdown research report once the job is COMPLETED.
      Falls back to Postgres if Redis TTL has expired.

  GET   /api/research/jobs
      List all active jobs visible in Redis (for admin/debug UI).

  DELETE /api/research/{job_id}
      Cancel / delete a job from Redis (does not abort an in-flight pipeline).

Request / Response models are defined in this file as lightweight Pydantic
schemas — they intentionally do NOT import the heavy agents/ modules so that
the API stays fast to import even without a GPU.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["research"])

# ---------------------------------------------------------------------------
# Agent-label + progress maps
# ---------------------------------------------------------------------------

# Maps TaskStatus enum values → human-readable agent names shown in the UI
_AGENT_LABELS: Dict[str, str] = {
    "pending":    "Initialising",
    "planning":   "🗂️  Planner Agent",
    "literature": "📚 Literature Agent",
    "datasets":   "🗄️  Dataset Agent",
    "code":       "💻 Code Agent",
    "synthesis":  "🔬 Synthesis Agent",
    "experiment": "🧪 Experiment Agent",
    "critique":   "🔍 Critic Agent",
    "memory":     "🧠 Memory Agent",
    "report":     "📝 Report Agent",
    "completed":  "✅ Complete",
    "failed":     "❌ Failed",
}

# Maps TaskStatus → approximate progress percentage for the progress bar
_PROGRESS_MAP: Dict[str, int] = {
    "pending":    0,
    "planning":   8,
    "literature": 20,
    "datasets":   30,
    "code":       38,
    "synthesis":  50,
    "experiment": 62,
    "critique":   72,
    "memory":     85,
    "report":     93,
    "completed":  100,
    "failed":     0,
}


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class StartResearchRequest(BaseModel):
    """Payload for POST /api/research/start."""
    question:   str            = Field(
        ...,
        min_length  = 10,
        max_length  = 2000,
        description = "The biomedical research question.",
        examples    = ["What deep-learning methods best detect AF from ECG?"],
    )
    domain:     Optional[str]  = Field(None, description="Optional domain hint, e.g. 'cardiology'.")
    keywords:   List[str]      = Field(default_factory=list, description="Optional MeSH terms / keywords.")
    max_papers: int            = Field(default=20, ge=1, le=200, description="Max papers to retrieve.")

    model_config = {"json_schema_extra": {"example": {
        "question":   "What deep-learning approaches detect atrial fibrillation from ECG signals?",
        "domain":     "cardiology",
        "keywords":   ["atrial fibrillation", "deep learning", "ECG"],
        "max_papers": 20,
    }}}


class StartResearchResponse(BaseModel):
    """Response for POST /api/research/start."""
    job_id:  str = Field(..., description="UUID of the created research job.")
    status:  str = Field(default="pending")
    message: str = Field(default="Research job queued. Poll /status/{job_id} for updates.")


class JobStatusResponse(BaseModel):
    """Response for GET /api/research/status/{job_id}."""
    job_id:           str
    status:           str
    current_agent:    str
    progress:         int          = Field(..., ge=0, le=100, description="Pipeline progress 0-100%.")
    updated_at:       Optional[str]
    error_message:    Optional[str]
    critic_iterations: int         = 0

    # Summary counts shown in the UI while the pipeline is running
    papers_found:    int           = 0
    datasets_found:  int           = 0
    repos_found:     int           = 0


class ReportResponse(BaseModel):
    """Response for GET /api/research/report/{job_id}."""
    job_id:          str
    title:           Optional[str]
    full_markdown:   Optional[str]
    word_count:      Optional[int]
    critique_score:  Optional[float]
    section_count:   int            = 0
    reference_count: int            = 0
    created_at:      Optional[str]


class JobListItem(BaseModel):
    """Single entry in GET /api/research/jobs list."""
    job_id:     str
    status:     str
    question:   str
    updated_at: str
    progress:   int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_supervisor():
    """
    Lazy singleton for the HermesSupervisor.
    We only need it for get_job_state() and list_active_jobs() — not for running the pipeline.
    Importing is deferred so FastAPI starts instantly even without all deps installed.
    """
    try:
        from supervisor import HermesSupervisor
        return HermesSupervisor.__new__(HermesSupervisor)  # no __init__ — only use state methods
    except Exception as exc:
        logger.warning("Could not create HermesSupervisor for state queries: %s", exc)
        return None


def _build_status_response(job_id: str, state) -> JobStatusResponse:
    """Convert a PipelineState object into a JobStatusResponse."""
    status   = state.status.value if hasattr(state.status, "value") else str(state.status)
    updated  = state.updated_at.isoformat() if state.updated_at else None

    return JobStatusResponse(
        job_id            = job_id,
        status            = status,
        current_agent     = _AGENT_LABELS.get(status, status),
        progress          = _PROGRESS_MAP.get(status, 0),
        updated_at        = updated,
        error_message     = getattr(state, "error_message", None),
        critic_iterations = getattr(state, "critic_iterations", 0) or 0,
        papers_found      = len(getattr(state, "papers",   None) or []),
        datasets_found    = len(getattr(state, "datasets", None) or []),
        repos_found       = len(getattr(state, "repos",    None) or []),
    )


# ---------------------------------------------------------------------------
# POST /api/research/start
# ---------------------------------------------------------------------------

@router.post(
    "/research/start",
    response_model = StartResearchResponse,
    status_code    = 202,
    summary        = "Start a research job",
    description    = (
        "Accepts a biomedical research question and immediately enqueues the full "
        "9-agent HermesBio pipeline as a background task.  Returns the `job_id` "
        "which you can use to poll `/status/{job_id}` every few seconds."
    ),
)
async def start_research(
    body:             StartResearchRequest,
    background_tasks: BackgroundTasks,
) -> StartResearchResponse:
    """
    1. Validate and construct a ResearchQuestion.
    2. Persist the job as 'pending' in Postgres.
    3. Register the pipeline runner as a FastAPI BackgroundTask.
    4. Return 202 Accepted with the job_id.
    """
    try:
        from models.schemas import ResearchQuestion
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=f"Pipeline import error: {exc}")

    rq = ResearchQuestion(
        question   = body.question,
        domain     = body.domain,
        keywords   = body.keywords,
        max_papers = body.max_papers,
    )
    job_id = str(rq.id)

    # ── Persist immediately so /status returns a record even before the pipeline starts ──
    try:
        import json
        from backend.database import db_save_job
        await db_save_job(
            job_id     = job_id,
            question   = body.question,
            domain     = body.domain,
            keywords   = json.dumps(body.keywords) if body.keywords else None,
            max_papers = body.max_papers,
            status     = "pending",
        )
    except Exception as exc:
        logger.warning("start_research: db_save_job failed (non-fatal): %s", exc)

    # ── Register background pipeline ──
    try:
        from backend.worker import run_pipeline_background
        background_tasks.add_task(run_pipeline_background, rq)
    except ImportError as exc:
        raise HTTPException(status_code=500, detail=f"Worker import error: {exc}")

    logger.info("Job %s accepted: %s", job_id[:8], body.question[:60])
    return StartResearchResponse(job_id=job_id)


# ---------------------------------------------------------------------------
# GET /api/research/status/{job_id}
# ---------------------------------------------------------------------------

@router.get(
    "/research/status/{job_id}",
    response_model = JobStatusResponse,
    summary        = "Get pipeline status",
    description    = (
        "Returns the current stage of the research pipeline for the given job_id. "
        "Poll every 3 seconds. The `current_agent` field names the active agent and "
        "`progress` gives a 0–100 completion percentage."
    ),
)
async def get_status(job_id: str) -> JobStatusResponse:
    """
    Priority order for state lookup:
      1. Redis (live, updated after every pipeline stage)
      2. Postgres (fallback if Redis TTL expired or Redis offline)
      3. 404 if not found anywhere
    """
    # ── 1. Try Redis ──
    try:
        from supervisor import HermesSupervisor, _get_redis, _redis_key
        from uuid import UUID as _UUID

        client = _get_redis()
        if client:
            raw = client.get(_redis_key(_UUID(job_id)))
            if raw:
                from models.schemas import PipelineState
                state = PipelineState.model_validate_json(raw)
                return _build_status_response(job_id, state)
    except Exception as exc:
        logger.warning("get_status: Redis lookup failed (%s), falling back to DB.", exc)

    # ── 2. Fallback to Postgres ──
    try:
        from backend.database import db_get_job
        record = await db_get_job(job_id)
        if record:
            status = record.status
            return JobStatusResponse(
                job_id         = job_id,
                status         = status,
                current_agent  = _AGENT_LABELS.get(status, status),
                progress       = _PROGRESS_MAP.get(status, 0),
                updated_at     = record.updated_at.isoformat() if record.updated_at else None,
                error_message  = record.error_message,
            )
    except Exception as exc:
        logger.warning("get_status: DB lookup failed: %s", exc)

    raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")


# ---------------------------------------------------------------------------
# GET /api/research/report/{job_id}
# ---------------------------------------------------------------------------

@router.get(
    "/research/report/{job_id}",
    response_model = ReportResponse,
    summary        = "Get the final research report",
    description    = (
        "Returns the complete Markdown research report once the job status is "
        "`completed`.  If the job is still running, returns 202 Accepted.  "
        "If the job failed, returns 500."
    ),
)
async def get_report(job_id: str) -> ReportResponse:
    """
    Priority order:
      1. Redis PipelineState → final_report (freshest)
      2. Postgres reports table (durable, survives Redis TTL)
      3. 404 / 202 / 500 depending on job status
    """
    # ── 1. Check Redis for live state ──
    redis_status: Optional[str] = None
    try:
        from supervisor import _get_redis, _redis_key
        from uuid import UUID as _UUID

        client = _get_redis()
        if client:
            raw = client.get(_redis_key(_UUID(job_id)))
            if raw:
                from models.schemas import PipelineState
                state = PipelineState.model_validate_json(raw)
                redis_status = state.status.value if hasattr(state.status, "value") else str(state.status)

                if redis_status == "failed":
                    raise HTTPException(
                        status_code = 500,
                        detail      = f"Job failed: {state.error_message or 'unknown error'}",
                    )

                if redis_status != "completed":
                    raise HTTPException(
                        status_code = 202,
                        detail      = f"Job is still running (status: {redis_status}). Try again later.",
                    )

                # Report is embedded in the completed PipelineState
                report = state.final_report
                if report:
                    return ReportResponse(
                        job_id          = job_id,
                        title           = getattr(report, "title", None),
                        full_markdown   = getattr(report, "full_markdown", None),
                        word_count      = getattr(report, "word_count", None),
                        critique_score  = getattr(report, "critique_score", None),
                        section_count   = len(getattr(report, "sections", []) or []),
                        reference_count = len(getattr(report, "references", []) or []),
                        created_at      = datetime.now(timezone.utc).isoformat(),
                    )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("get_report: Redis lookup failed (%s), trying DB.", exc)

    # ── 2. Fallback: Postgres reports table ──
    try:
        from backend.database import db_get_report, db_get_job
        record = await db_get_report(job_id)
        if record:
            return ReportResponse(
                job_id          = job_id,
                title           = record.title,
                full_markdown   = record.full_markdown,
                word_count      = record.word_count,
                critique_score  = record.critique_score,
                section_count   = record.section_count or 0,
                reference_count = record.reference_count or 0,
                created_at      = record.created_at.isoformat() if record.created_at else None,
            )

        # Report not in DB — check job status
        job = await db_get_job(job_id)
        if job:
            if job.status == "failed":
                raise HTTPException(status_code=500, detail=f"Job failed: {job.error_message}")
            if job.status in ("pending", "running"):
                raise HTTPException(
                    status_code = 202,
                    detail      = f"Job is still running (status: {job.status}).",
                )
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("get_report: DB lookup failed: %s", exc)

    raise HTTPException(status_code=404, detail=f"Report for job '{job_id}' not found.")


# ---------------------------------------------------------------------------
# GET /api/research/jobs  (admin / debug)
# ---------------------------------------------------------------------------

@router.get(
    "/research/jobs",
    response_model = List[JobListItem],
    summary        = "List all active jobs",
    description    = "Returns all research jobs currently visible in Redis. Useful for admin dashboards.",
)
async def list_jobs() -> List[JobListItem]:
    """List all active research jobs from Redis."""
    try:
        from supervisor import HermesSupervisor
        sv  = HermesSupervisor.__new__(HermesSupervisor)
        jobs = sv.list_active_jobs()
        return [
            JobListItem(
                job_id     = j["job_id"],
                status     = j["status"],
                question   = j["question"],
                updated_at = j["updated_at"],
                progress   = _PROGRESS_MAP.get(j["status"], 0),
            )
            for j in jobs
        ]
    except Exception as exc:
        logger.warning("list_jobs failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# DELETE /api/research/{job_id}
# ---------------------------------------------------------------------------

@router.delete(
    "/research/{job_id}",
    summary     = "Delete a job",
    description = "Removes a job's state from Redis. Does not terminate an in-flight pipeline.",
)
async def delete_job(job_id: str) -> Dict[str, Any]:
    """Delete a job from Redis by job_id."""
    try:
        from supervisor import HermesSupervisor
        from uuid import UUID as _UUID
        sv      = HermesSupervisor.__new__(HermesSupervisor)
        deleted = sv.delete_job(_UUID(job_id))
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found in Redis.")
        return {"deleted": True, "job_id": job_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
