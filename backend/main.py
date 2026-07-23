"""
backend/main.py
---------------
FastAPI application entry-point for HermesBio.

Initialises the app with:
  - CORS middleware (allows the Next.js dev server on localhost:3000)
  - Lifespan context manager:
      startup  → initialises PostgreSQL tables via init_db()
      shutdown → nothing special needed (connections managed by pool)
  - All API routes from backend/routes.py
  - A /health endpoint that checks Redis + Postgres availability

Run locally with:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt = "%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Origins allowed to hit the API (Next.js dev + production)
CORS_ORIGINS: list[str] = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
).split(",")


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    On startup: create PostgreSQL tables (if not already present).
    On shutdown: nothing — connection pools clean up automatically.
    """
    logger.info("=== HermesBio API starting up ===")
    try:
        from backend.database import init_db
        ok = await init_db()
        if ok:
            logger.info("PostgreSQL tables verified.")
        else:
            logger.warning("PostgreSQL unavailable — running without DB persistence.")
    except Exception as exc:
        logger.warning("init_db error (non-fatal): %s", exc)

    yield

    logger.info("=== HermesBio API shutting down ===")


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title       = "HermesBio API",
    description = (
        "REST API for the HermesBio Autonomous Biomedical Research Agent.\n\n"
        "Submit a research question and monitor the 9-agent pipeline in real time."
    ),
    version     = "2.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    lifespan    = lifespan,
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins     = CORS_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

from backend.routes import router  # noqa: E402  (import after app is created)
app.include_router(router)

# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    summary     = "Health check",
    description = "Returns the live status of Redis and PostgreSQL connections.",
    tags        = ["system"],
)
async def health():
    """
    Quick liveness probe used by Docker, load-balancers, and the frontend.

    Returns:
        200 OK  — with {status, redis, postgres} dict.
        503     — if either dependency is down (status = "degraded").
    """
    redis_ok   = _check_redis()
    postgres_ok = await _check_postgres()

    status  = "ok" if (redis_ok and postgres_ok) else "degraded"
    code    = 200 if status == "ok" else 503

    return JSONResponse(
        status_code = code,
        content     = {
            "status":   status,
            "redis":    "ok" if redis_ok   else "unavailable",
            "postgres": "ok" if postgres_ok else "unavailable",
            "version":  app.version,
        },
    )


def _check_redis() -> bool:
    """Synchronous Redis ping (the supervisor's lazy client handles caching)."""
    try:
        import redis as redis_lib
        client = redis_lib.from_url(REDIS_URL, socket_timeout=2)
        return client.ping()
    except Exception:
        return False


async def _check_postgres() -> bool:
    """Async Postgres ping via database helper."""
    try:
        from backend.database import db_ping
        return await db_ping()
    except Exception:
        return False
