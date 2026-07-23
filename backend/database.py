"""
backend/database.py
-------------------
PostgreSQL + SQLAlchemy 2.x async setup for HermesBio.

Tables
------
  research_jobs  — one row per submitted research job; tracks lifecycle status.
  reports        — one row per completed job; stores the final Markdown report.

The module exposes:
  - get_db()       : AsyncSession dependency for FastAPI routes.
  - init_db()      : Creates all tables on startup (called from main.py lifespan).
  - JobRecord      : ORM model for research_jobs.
  - ReportRecord   : ORM model for reports.
  - db_save_job()  : Upsert a job record.
  - db_get_job()   : Fetch a job record by job_id.
  - db_save_report(): Insert / replace the final report for a job.
  - db_get_report(): Fetch the report for a job.

Graceful degradation
--------------------
  All public functions catch database exceptions and log a warning instead of
  crashing.  The Redis-based state management in supervisor.py is the primary
  real-time store; Postgres is the durable archival layer.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import AsyncGenerator, Optional
from uuid import UUID

from dotenv import load_dotenv
from sqlalchemy import String, Text, DateTime, Float, Integer
from sqlalchemy import text as sa_text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Connection URL
# ---------------------------------------------------------------------------

_SYNC_URL  = os.getenv("DATABASE_URL", "postgresql://hermes:hermes_pass@localhost:5432/hermesbio_db")
# SQLAlchemy asyncpg driver requires the +asyncpg scheme
_ASYNC_URL = _SYNC_URL.replace("postgresql://", "postgresql+asyncpg://", 1)

# ---------------------------------------------------------------------------
# Engine & session factory (lazy — only created when first needed)
# ---------------------------------------------------------------------------

_engine  = None
_session_factory: Optional[async_sessionmaker] = None
_db_ok   = None   # None = not yet checked


def _get_engine():
    global _engine, _db_ok
    if _db_ok is False:
        return None
    if _engine is not None:
        return _engine
    try:
        _engine = create_async_engine(
            _ASYNC_URL,
            pool_pre_ping  = True,
            pool_size      = 5,
            max_overflow   = 10,
            echo           = False,
        )
        _db_ok = True
        logger.info("PostgreSQL async engine created: %s", _ASYNC_URL.split("@")[-1])
    except Exception as exc:
        _db_ok = False
        logger.warning("PostgreSQL unavailable (%s) — DB persistence disabled.", exc)
        return None
    return _engine


def _get_session_factory() -> Optional[async_sessionmaker]:
    global _session_factory
    if _session_factory is not None:
        return _session_factory
    engine = _get_engine()
    if engine is None:
        return None
    _session_factory = async_sessionmaker(engine, expire_on_commit=False)
    return _session_factory


# ---------------------------------------------------------------------------
# ORM base & models
# ---------------------------------------------------------------------------

class _Base(DeclarativeBase):
    pass


class JobRecord(_Base):
    """
    Persists every submitted research job.

    Lifecycle columns (status) mirror the TaskStatus enum in models/schemas.py,
    but stored as plain strings so this module stays independent of that module.
    """
    __tablename__ = "research_jobs"

    job_id       : Mapped[str]            = mapped_column(String(36), primary_key=True, index=True)
    question     : Mapped[str]            = mapped_column(Text, nullable=False)
    domain       : Mapped[Optional[str]]  = mapped_column(String(100), nullable=True)
    keywords     : Mapped[Optional[str]]  = mapped_column(Text, nullable=True)        # JSON list stored as text
    max_papers   : Mapped[int]            = mapped_column(Integer, default=20)
    status       : Mapped[str]            = mapped_column(String(20), default="pending", index=True)
    error_message: Mapped[Optional[str]]  = mapped_column(Text, nullable=True)
    created_at   : Mapped[datetime]       = mapped_column(DateTime, default=datetime.utcnow)
    updated_at   : Mapped[datetime]       = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<JobRecord id={self.job_id[:8]} status={self.status}>"


class ReportRecord(_Base):
    """
    Stores the final Markdown research report after a job completes.
    """
    __tablename__ = "reports"

    job_id         : Mapped[str]           = mapped_column(String(36), primary_key=True, index=True)
    title          : Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    full_markdown  : Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    word_count     : Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    critique_score : Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    section_count  : Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    reference_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at     : Mapped[datetime]      = mapped_column(DateTime, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<ReportRecord job={self.job_id[:8]} words={self.word_count}>"


# ---------------------------------------------------------------------------
# FastAPI dependency
# ---------------------------------------------------------------------------

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Async generator dependency for FastAPI routes.

    Usage in a route:
        async def my_route(db: AsyncSession = Depends(get_db)):
            ...

    Yields None if the database is unavailable (graceful degradation).
    """
    factory = _get_session_factory()
    if factory is None:
        yield None
        return
    async with factory() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


# ---------------------------------------------------------------------------
# Database initialisation
# ---------------------------------------------------------------------------

async def init_db() -> bool:
    """
    Create all tables if they do not already exist.
    Called from FastAPI lifespan on startup.

    Returns:
        True if tables were created / already exist, False if DB unavailable.
    """
    engine = _get_engine()
    if engine is None:
        logger.warning("init_db: PostgreSQL unavailable — skipping table creation.")
        return False
    try:
        async with engine.begin() as conn:
            await conn.run_sync(_Base.metadata.create_all)
        logger.info("init_db: Tables created / verified OK.")
        return True
    except Exception as exc:
        logger.warning("init_db failed: %s", exc)
        return False


# ---------------------------------------------------------------------------
# CRUD helpers (used by backend/worker.py and routes.py)
# ---------------------------------------------------------------------------

async def db_save_job(
    job_id:   str,
    question: str,
    domain:   Optional[str]  = None,
    keywords: Optional[str]  = None,   # JSON-encoded list
    max_papers: int           = 20,
    status:   str             = "pending",
    error_message: Optional[str] = None,
) -> bool:
    """
    Insert or update a JobRecord row.

    Returns True on success, False on failure (graceful degradation).
    """
    factory = _get_session_factory()
    if factory is None:
        return False
    try:
        async with factory() as session:
            existing = await session.get(JobRecord, job_id)
            if existing is None:
                record = JobRecord(
                    job_id        = job_id,
                    question      = question,
                    domain        = domain,
                    keywords      = keywords,
                    max_papers    = max_papers,
                    status        = status,
                    error_message = error_message,
                    created_at    = datetime.now(timezone.utc),
                    updated_at    = datetime.now(timezone.utc),
                )
                session.add(record)
            else:
                existing.status        = status
                existing.error_message = error_message
                existing.updated_at    = datetime.now(timezone.utc)
            await session.commit()
        return True
    except Exception as exc:
        logger.warning("db_save_job failed for %s: %s", job_id[:8], exc)
        return False


async def db_get_job(job_id: str) -> Optional[JobRecord]:
    """
    Fetch a JobRecord by job_id.

    Returns None if not found or DB unavailable.
    """
    factory = _get_session_factory()
    if factory is None:
        return None
    try:
        async with factory() as session:
            return await session.get(JobRecord, job_id)
    except Exception as exc:
        logger.warning("db_get_job failed for %s: %s", job_id[:8], exc)
        return None


async def db_save_report(
    job_id:          str,
    title:           Optional[str]   = None,
    full_markdown:   Optional[str]   = None,
    word_count:      Optional[int]   = None,
    critique_score:  Optional[float] = None,
    section_count:   Optional[int]   = None,
    reference_count: Optional[int]   = None,
) -> bool:
    """
    Insert or replace a ReportRecord for a completed job.

    Returns True on success, False on failure.
    """
    factory = _get_session_factory()
    if factory is None:
        return False
    try:
        async with factory() as session:
            existing = await session.get(ReportRecord, job_id)
            if existing is None:
                record = ReportRecord(
                    job_id          = job_id,
                    title           = title,
                    full_markdown   = full_markdown,
                    word_count      = word_count,
                    critique_score  = critique_score,
                    section_count   = section_count,
                    reference_count = reference_count,
                    created_at      = datetime.now(timezone.utc),
                )
                session.add(record)
            else:
                existing.title           = title
                existing.full_markdown   = full_markdown
                existing.word_count      = word_count
                existing.critique_score  = critique_score
                existing.section_count   = section_count
                existing.reference_count = reference_count
            await session.commit()
        return True
    except Exception as exc:
        logger.warning("db_save_report failed for %s: %s", job_id[:8], exc)
        return False


async def db_get_report(job_id: str) -> Optional[ReportRecord]:
    """
    Fetch a ReportRecord by job_id.

    Returns None if not found or DB unavailable.
    """
    factory = _get_session_factory()
    if factory is None:
        return None
    try:
        async with factory() as session:
            return await session.get(ReportRecord, job_id)
    except Exception as exc:
        logger.warning("db_get_report failed for %s: %s", job_id[:8], exc)
        return None


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

async def db_ping() -> bool:
    """
    Verify the database connection is alive.
    Used by the /health endpoint in main.py.
    """
    engine = _get_engine()
    if engine is None:
        return False
    try:
        async with engine.connect() as conn:
            await conn.execute(sa_text("SELECT 1"))
        return True
    except Exception:
        return False
