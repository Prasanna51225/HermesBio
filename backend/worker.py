"""
backend/worker.py
-----------------
Background task worker for HermesBio.

Architecture
------------
This module integrates the HermesSupervisor pipeline with two layers:

  1. Redis Queue (RQ) — For production use with multiple workers:
       The FastAPI /start endpoint enqueues a job via rq.Queue.
       One or more `rq worker hermesbio` processes pick it up and call
       run_pipeline_job() in a separate process.

  2. FastAPI BackgroundTasks — For single-server / lightweight deployments:
       The FastAPI /start endpoint calls run_pipeline_background() directly
       in the same process using asyncio.
       This is the default used in backend/routes.py because it requires no
       extra worker processes.

Redis state
-----------
Both paths produce identical Redis state updates because they both call
HermesSupervisor.run(), which calls _save_state() after every stage.

Postgres persistence
--------------------
At the start and end of every job, db_save_job() and db_save_report() are
called to persist job metadata and the final report.

Public API
----------
  enqueue_job(rq: ResearchQuestion) -> str
      Enqueue via RQ (requires rq workers running).  Returns job_id.

  run_pipeline_background(rq: ResearchQuestion) -> None
      Coroutine designed for FastAPI BackgroundTasks.  Runs the pipeline
      and saves the report to Postgres.

  run_pipeline_job(rq_dict: dict) -> dict
      Synchronous function called by the RQ worker process.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
RQ_QUEUE_NAME = os.getenv("RQ_QUEUE_NAME", "hermesbio")

# ---------------------------------------------------------------------------
# Lazy RQ client (only needed for enqueue_job path)
# ---------------------------------------------------------------------------

_rq_queue = None
_rq_ok    = None


def _get_rq_queue():
    """
    Return an rq.Queue instance, or None if RQ / Redis is unavailable.
    """
    global _rq_queue, _rq_ok
    if _rq_ok is False:
        return None
    if _rq_queue is not None:
        return _rq_queue
    try:
        from rq import Queue
        from redis import from_url as redis_from_url
        r = redis_from_url(REDIS_URL, socket_timeout=3)
        r.ping()
        _rq_queue = Queue(RQ_QUEUE_NAME, connection=r, default_timeout=7200)  # 2-hour timeout
        _rq_ok = True
        logger.info("RQ queue '%s' connected.", RQ_QUEUE_NAME)
    except Exception as exc:
        _rq_ok = False
        logger.warning("RQ unavailable (%s) — use BackgroundTasks path instead.", exc)
        return None
    return _rq_queue


# ---------------------------------------------------------------------------
# RQ worker entry point (runs in a separate worker process)
# ---------------------------------------------------------------------------

def run_pipeline_job(rq_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Synchronous entry point called by the RQ worker process.

    Args:
        rq_dict: Serialised ResearchQuestion dict (from .model_dump()).

    Returns:
        Dict with keys: job_id, status, title, word_count, critique_score.
    """
    from models.schemas import ResearchQuestion, FinalReport
    from supervisor import HermesSupervisor

    rq = ResearchQuestion.model_validate(rq_dict)
    job_id = str(rq.id)
    logger.info("[RQ Worker] Starting job %s: %s", job_id[:8], rq.question[:60])

    # Persist job as "running" in Postgres (fire-and-forget inside asyncio.run)
    asyncio.run(_persist_job_start(job_id, rq))

    supervisor = HermesSupervisor(save_report_to_disk=True)
    try:
        report: FinalReport = asyncio.run(supervisor.run(rq))
        asyncio.run(_persist_job_end(job_id, report, status="completed"))
        logger.info("[RQ Worker] Job %s COMPLETED.", job_id[:8])
        return {
            "job_id":        job_id,
            "status":        "completed",
            "title":         report.title,
            "word_count":    report.word_count,
            "critique_score": report.critique_score,
        }
    except Exception as exc:
        asyncio.run(_persist_job_end(job_id, report=None, status="failed", error=str(exc)))
        logger.error("[RQ Worker] Job %s FAILED: %s", job_id[:8], exc, exc_info=True)
        raise


# ---------------------------------------------------------------------------
# FastAPI BackgroundTask entry point (runs in the same process, async)
# ---------------------------------------------------------------------------

async def run_pipeline_background(rq_model) -> None:
    """
    Async coroutine for FastAPI BackgroundTasks.

    Runs the full HermesSupervisor pipeline and persists the result to Postgres.
    Redis state is updated continuously by the Supervisor itself.

    Args:
        rq_model: A ResearchQuestion Pydantic model instance.
    """
    from supervisor import HermesSupervisor
    from models.schemas import FinalReport

    job_id = str(rq_model.id)
    logger.info("[BackgroundTask] Starting job %s", job_id[:8])

    await _persist_job_start(job_id, rq_model)

    supervisor = HermesSupervisor(save_report_to_disk=True)
    report: Optional[FinalReport] = None
    try:
        report = await supervisor.run(rq_model)
        await _persist_job_end(job_id, report, status="completed")
        logger.info("[BackgroundTask] Job %s COMPLETED.", job_id[:8])
    except Exception as exc:
        await _persist_job_end(job_id, report=None, status="failed", error=str(exc))
        logger.error("[BackgroundTask] Job %s FAILED: %s", job_id[:8], exc, exc_info=True)


# ---------------------------------------------------------------------------
# RQ enqueue helper (for production multi-worker deployment)
# ---------------------------------------------------------------------------

def enqueue_job(rq_model) -> Optional[str]:
    """
    Enqueue a research job via RQ for processing by a separate rq worker.

    Args:
        rq_model: A ResearchQuestion Pydantic model instance.

    Returns:
        The RQ job ID string, or None if RQ is unavailable.
    """
    queue = _get_rq_queue()
    if queue is None:
        return None
    job = queue.enqueue(
        run_pipeline_job,
        rq_model.model_dump(mode="json"),
        job_id        = str(rq_model.id),
        job_timeout   = 7200,
        result_ttl    = 86400,   # keep result for 24 hours
        failure_ttl   = 86400,
    )
    logger.info("Enqueued RQ job %s for question: %s", job.id[:8], rq_model.question[:60])
    return job.id


# ---------------------------------------------------------------------------
# Private Postgres persistence helpers
# ---------------------------------------------------------------------------

async def _persist_job_start(job_id: str, rq_model) -> None:
    """Save initial job record to Postgres when the job begins."""
    try:
        from backend.database import db_save_job
        keywords_json = json.dumps(rq_model.keywords) if rq_model.keywords else None
        await db_save_job(
            job_id     = job_id,
            question   = rq_model.question,
            domain     = rq_model.domain,
            keywords   = keywords_json,
            max_papers = rq_model.max_papers,
            status     = "running",
        )
    except Exception as exc:
        logger.warning("_persist_job_start failed: %s", exc)


async def _persist_job_end(
    job_id:  str,
    report,
    status:  str = "completed",
    error:   Optional[str] = None,
) -> None:
    """Update job record and save final report to Postgres when the job ends."""
    try:
        from backend.database import db_save_job, db_save_report
        await db_save_job(
            job_id        = job_id,
            question      = "",          # Already stored on start
            status        = status,
            error_message = error,
        )
        if report is not None and status == "completed":
            await db_save_report(
                job_id          = job_id,
                title           = getattr(report, "title", None),
                full_markdown   = getattr(report, "full_markdown", None),
                word_count      = getattr(report, "word_count", None),
                critique_score  = getattr(report, "critique_score", None),
                section_count   = len(getattr(report, "sections", [])),
                reference_count = len(getattr(report, "references", [])),
            )
    except Exception as exc:
        logger.warning("_persist_job_end failed: %s", exc)


# ---------------------------------------------------------------------------
# RQ worker CLI entry (run as: python -m backend.worker)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Start an RQ worker process.

    Usage:
        python -m backend.worker

    Or via rq CLI:
        rq worker hermesbio --url redis://localhost:6379/0
    """
    import sys
    try:
        from rq import Worker, Queue, Connection
        from redis import from_url as redis_from_url

        conn = redis_from_url(REDIS_URL)
        with Connection(conn):
            worker = Worker(queues=[RQ_QUEUE_NAME])
            logger.info("Starting RQ worker for queue '%s'...", RQ_QUEUE_NAME)
            worker.work()
    except ImportError:
        print("rq package not found. Install with: pip install rq", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("RQ worker stopped.")
