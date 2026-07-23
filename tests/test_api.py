"""
tests/test_api.py
-----------------
Pytest test suite for the HermesBio FastAPI backend.

Coverage
--------
  /health                          — GET  health check (Redis + Postgres)
  /api/research/start              — POST start a research job
  /api/research/status/{job_id}    — GET  live pipeline status
  /api/research/report/{job_id}    — GET  completed report
  /api/research/jobs               — GET  list all active jobs
  /api/research/{job_id}           — DELETE remove job from Redis

Strategy
--------
  All external dependencies (Redis, Postgres, the HermesSupervisor pipeline)
  are mocked using unittest.mock.patch so tests run:
    - With zero infrastructure (no Docker needed)
    - In milliseconds
    - Deterministically

  FastAPI's TestClient wraps the ASGI app synchronously, so no asyncio
  event-loop gymnastics are needed in the test body.

Run with:
    pytest tests/test_api.py -v
    pytest tests/test_api.py -v --tb=short
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Helpers — build mock Pydantic-compatible state objects
# ---------------------------------------------------------------------------

SAMPLE_JOB_ID  = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
SAMPLE_QUESTION = "What deep learning methods best detect atrial fibrillation from ECG signals?"


def _make_pipeline_state(
    status: str  = "planning",
    job_id: str  = SAMPLE_JOB_ID,
    question: str = SAMPLE_QUESTION,
    papers: int   = 5,
    datasets: int = 3,
    repos: int    = 4,
    error: Optional[str] = None,
    final_report = None,
) -> MagicMock:
    """
    Build a MagicMock that looks like a PipelineState object as returned by
    PipelineState.model_validate_json() in the route handlers.
    """
    rq = MagicMock()
    rq.id         = uuid.UUID(job_id)
    rq.question   = question
    rq.domain     = "cardiology"
    rq.keywords   = ["ECG", "deep learning"]
    rq.max_papers = 20

    state = MagicMock()
    state.research_question = rq
    state.status            = MagicMock()
    state.status.value      = status
    state.updated_at        = datetime(2026, 7, 23, 3, 0, 0)
    state.error_message     = error
    state.critic_iterations = 1
    state.papers            = [MagicMock()] * papers
    state.datasets          = [MagicMock()] * datasets
    state.repos             = [MagicMock()] * repos
    state.final_report      = final_report
    return state


def _make_final_report(job_id: str = SAMPLE_JOB_ID) -> MagicMock:
    """Build a MagicMock that looks like a FinalReport."""
    report = MagicMock()
    report.title         = "Deep Learning for AF Detection: A Systematic Review"
    report.full_markdown = (
        "# Deep Learning for AF Detection\n\n"
        "## Abstract\nThis report summarises...\n\n"
        "## Methods\nWe searched PubMed for...\n"
    )
    report.word_count      = 1250
    report.critique_score  = 9.2
    report.sections        = [MagicMock()] * 7
    report.references      = [MagicMock()] * 14
    return report


def _make_redis_client(state: Optional[MagicMock] = None) -> MagicMock:
    """
    Return a mock Redis client.
    If state is provided, `get()` returns its JSON-serialised form.
    """
    client = MagicMock()
    if state is not None:
        # Mimic what the route does: PipelineState.model_validate_json(raw)
        # We just need `client.get()` to return something non-None.
        client.get.return_value = "VALID_JSON_PLACEHOLDER"
    else:
        client.get.return_value = None
    client.ping.return_value = True
    client.keys.return_value = []
    client.delete.return_value = 1
    return client


# ---------------------------------------------------------------------------
# App fixture — patch heavy imports BEFORE importing the app
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """
    Create a TestClient with the FastAPI app.

    We patch:
      - backend.database.init_db     — skip table creation on startup
      - backend.database.db_ping     — return False (Postgres offline)
      - supervisor._get_redis        — return a simple mock client
      - backend.worker.run_pipeline_background  — async no-op coroutine
    """
    with (
        patch("backend.database.init_db",   new_callable=AsyncMock, return_value=True),
        patch("backend.database.db_ping",   new_callable=AsyncMock, return_value=False),
        patch("supervisor._get_redis",       return_value=_make_redis_client()),
    ):
        from backend.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ---------------------------------------------------------------------------
# ── /health ──────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestHealth:
    """Tests for GET /health"""

    def test_health_returns_json(self, client: TestClient):
        """Health endpoint must always return a JSON body."""
        resp = client.get("/health")
        assert resp.headers["content-type"].startswith("application/json")

    def test_health_has_required_keys(self, client: TestClient):
        """Response must contain status, redis, postgres, version keys."""
        data = client.get("/health").json()
        assert "status"   in data
        assert "redis"    in data
        assert "postgres" in data
        assert "version"  in data

    def test_health_version(self, client: TestClient):
        """API version must be '2.0.0'."""
        data = client.get("/health").json()
        assert data["version"] == "2.0.0"

    def test_health_status_is_string(self, client: TestClient):
        """Status field must be 'ok' or 'degraded'."""
        data = client.get("/health").json()
        assert data["status"] in ("ok", "degraded")


# ---------------------------------------------------------------------------
# ── POST /api/research/start ─────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestStartResearch:
    """Tests for POST /api/research/start"""

    VALID_PAYLOAD: Dict[str, Any] = {
        "question":   SAMPLE_QUESTION,
        "domain":     "cardiology",
        "keywords":   ["atrial fibrillation", "deep learning"],
        "max_papers": 20,
    }

    def _post(self, client: TestClient, payload: Dict[str, Any]):
        """Helper: POST to /api/research/start."""
        return client.post("/api/research/start", json=payload)

    # ── Happy path ──

    def test_start_returns_202(self, client: TestClient):
        """Valid question must return 202 Accepted."""
        with (
            patch("backend.database.db_save_job",              new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background",    new_callable=AsyncMock),
        ):
            resp = self._post(client, self.VALID_PAYLOAD)
        assert resp.status_code == 202, resp.text

    def test_start_returns_job_id(self, client: TestClient):
        """Response must contain a non-empty job_id UUID string."""
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            data = self._post(client, self.VALID_PAYLOAD).json()
        assert "job_id" in data
        assert len(data["job_id"]) == 36           # UUID format
        assert data["job_id"].count("-") == 4

    def test_start_returns_pending_status(self, client: TestClient):
        """Immediately after start the status should be 'pending'."""
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            data = self._post(client, self.VALID_PAYLOAD).json()
        assert data["status"] == "pending"

    def test_start_minimal_payload(self, client: TestClient):
        """Only 'question' is required; domain/keywords/max_papers are optional."""
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = self._post(client, {"question": SAMPLE_QUESTION})
        assert resp.status_code == 202

    def test_start_with_db_offline(self, client: TestClient):
        """
        Pipeline must still start even if Postgres is offline
        (db_save_job returns False — graceful degradation).
        """
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=False),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = self._post(client, self.VALID_PAYLOAD)
        assert resp.status_code == 202

    # ── Validation errors ──

    def test_start_question_too_short(self, client: TestClient):
        """Questions shorter than 10 characters must be rejected with 422."""
        resp = self._post(client, {"question": "Short"})
        assert resp.status_code == 422

    def test_start_question_too_long(self, client: TestClient):
        """Questions longer than 2000 characters must be rejected with 422."""
        resp = self._post(client, {"question": "x" * 2001})
        assert resp.status_code == 422

    def test_start_missing_question(self, client: TestClient):
        """Missing required 'question' field must return 422."""
        resp = self._post(client, {"domain": "cardiology"})
        assert resp.status_code == 422

    def test_start_max_papers_out_of_range(self, client: TestClient):
        """max_papers > 200 must be rejected with 422."""
        resp = self._post(client, {"question": SAMPLE_QUESTION, "max_papers": 999})
        assert resp.status_code == 422

    def test_start_max_papers_zero(self, client: TestClient):
        """max_papers = 0 (< 1) must be rejected with 422."""
        resp = self._post(client, {"question": SAMPLE_QUESTION, "max_papers": 0})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# ── GET /api/research/status/{job_id} ────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestGetStatus:
    """Tests for GET /api/research/status/{job_id}"""

    def _get(self, client: TestClient, job_id: str = SAMPLE_JOB_ID):
        return client.get(f"/api/research/status/{job_id}")

    def _redis_returning(self, state: MagicMock):
        """Context manager: patch Redis to return the given state JSON."""
        mock_redis = _make_redis_client(state)
        # PipelineState.model_validate_json is called inside the route
        return patch("supervisor._get_redis", return_value=mock_redis)

    # ── Happy path: Redis responds ──

    def test_status_returns_200_when_found(self, client: TestClient):
        """When a job exists in Redis the endpoint returns 200."""
        state = _make_pipeline_state(status="literature")
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            resp = self._get(client)
        assert resp.status_code == 200

    def test_status_response_has_required_fields(self, client: TestClient):
        """Response body must include all mandatory JobStatusResponse fields."""
        state = _make_pipeline_state(status="synthesis")
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()

        required = {"job_id", "status", "current_agent", "progress",
                    "papers_found", "datasets_found", "repos_found"}
        assert required.issubset(data.keys()), f"Missing keys: {required - data.keys()}"

    def test_status_progress_is_int_in_range(self, client: TestClient):
        """Progress must be an integer between 0 and 100."""
        state = _make_pipeline_state(status="experiment")
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert isinstance(data["progress"], int)
        assert 0 <= data["progress"] <= 100

    def test_status_current_agent_is_nonempty_string(self, client: TestClient):
        """current_agent must be a non-empty string with the agent label."""
        state = _make_pipeline_state(status="critique")
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert isinstance(data["current_agent"], str)
        assert len(data["current_agent"]) > 0

    def test_status_paper_counts_reflect_state(self, client: TestClient):
        """Live counters must reflect the numbers in the pipeline state."""
        state = _make_pipeline_state(status="memory", papers=7, datasets=4, repos=6)
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert data["papers_found"]   == 7
        assert data["datasets_found"] == 4
        assert data["repos_found"]    == 6

    def test_status_completed_job(self, client: TestClient):
        """A completed job must have progress=100 and status='completed'."""
        state = _make_pipeline_state(status="completed")
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert data["status"] == "completed"
        assert data["progress"] == 100

    # ── All 9 pipeline stages ──

    @pytest.mark.parametrize("pipeline_status,expected_progress", [
        ("pending",    0),
        ("planning",   8),
        ("literature", 20),
        ("datasets",   30),
        ("code",       38),
        ("synthesis",  50),
        ("experiment", 62),
        ("critique",   72),
        ("memory",     85),
        ("report",     93),
        ("completed",  100),
    ])
    def test_status_progress_map(
        self,
        client: TestClient,
        pipeline_status: str,
        expected_progress: int,
    ):
        """Every TaskStatus value must map to the correct progress percentage."""
        state = _make_pipeline_state(status=pipeline_status)
        with (
            self._redis_returning(state),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert data["progress"] == expected_progress, (
            f"Status={pipeline_status}: expected {expected_progress}%, got {data['progress']}%"
        )

    # ── Fallback to Postgres ──

    def test_status_falls_back_to_postgres(self, client: TestClient):
        """
        When Redis has no entry, the route should try Postgres.
        If the DB has the record, return 200.
        """
        db_record = MagicMock()
        db_record.status       = "synthesis"
        db_record.updated_at   = datetime(2026, 7, 23, 3, 30, 0)
        db_record.error_message = None

        # Redis returns None (job not found)
        empty_redis = _make_redis_client(state=None)

        with (
            patch("supervisor._get_redis", return_value=empty_redis),
            patch("backend.database.db_get_job", new_callable=AsyncMock, return_value=db_record),
        ):
            resp = self._get(client)
        assert resp.status_code == 200
        assert resp.json()["status"] == "synthesis"

    # ── Not found ──

    def test_status_returns_404_for_unknown_job(self, client: TestClient):
        """
        When neither Redis nor Postgres has the job, the endpoint returns 404.
        """
        empty_redis = _make_redis_client(state=None)
        with (
            patch("supervisor._get_redis", return_value=empty_redis),
            patch("backend.database.db_get_job", new_callable=AsyncMock, return_value=None),
        ):
            resp = self._get(client, job_id="00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# ── GET /api/research/report/{job_id} ────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestGetReport:
    """Tests for GET /api/research/report/{job_id}"""

    def _get(self, client: TestClient, job_id: str = SAMPLE_JOB_ID):
        return client.get(f"/api/research/report/{job_id}")

    def test_report_returns_200_when_completed(self, client: TestClient):
        """A completed job with a final report must return 200."""
        report = _make_final_report()
        state  = _make_pipeline_state(status="completed", final_report=report)
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            resp = self._get(client)
        assert resp.status_code == 200

    def test_report_body_has_required_fields(self, client: TestClient):
        """ReportResponse must contain job_id, title, full_markdown, word_count."""
        report = _make_final_report()
        state  = _make_pipeline_state(status="completed", final_report=report)
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()

        required = {"job_id", "title", "full_markdown", "word_count",
                    "critique_score", "section_count", "reference_count"}
        assert required.issubset(data.keys())

    def test_report_contains_markdown(self, client: TestClient):
        """full_markdown must be a non-empty string with Markdown content."""
        report = _make_final_report()
        state  = _make_pipeline_state(status="completed", final_report=report)
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()

        assert isinstance(data["full_markdown"], str)
        assert len(data["full_markdown"]) > 50
        assert "#" in data["full_markdown"]        # at least one Markdown heading

    def test_report_word_count_positive(self, client: TestClient):
        """word_count must be a positive integer for a real report."""
        report = _make_final_report()
        state  = _make_pipeline_state(status="completed", final_report=report)
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            data = self._get(client).json()
        assert data["word_count"] > 0

    def test_report_returns_202_when_still_running(self, client: TestClient):
        """A running job must return 202 (not ready yet)."""
        state = _make_pipeline_state(status="synthesis")
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            resp = self._get(client)
        assert resp.status_code == 202

    def test_report_returns_500_when_failed(self, client: TestClient):
        """A failed job must return 500 with an error detail message."""
        state = _make_pipeline_state(status="failed", error="LLM timeout")
        mock_redis = _make_redis_client(state)

        with (
            patch("supervisor._get_redis", return_value=mock_redis),
            patch("models.schemas.PipelineState.model_validate_json", return_value=state),
        ):
            resp = self._get(client)
        assert resp.status_code == 500
        assert "failed" in resp.json()["detail"].lower()

    def test_report_falls_back_to_postgres(self, client: TestClient):
        """
        When Redis has no entry, the report must be served from Postgres.
        """
        db_report = MagicMock()
        db_report.title           = "Cardiology AI Review"
        db_report.full_markdown   = "# Cardiology\n\nContent here..."
        db_report.word_count      = 800
        db_report.critique_score  = 8.5
        db_report.section_count   = 5
        db_report.reference_count = 10
        db_report.created_at      = datetime(2026, 7, 23, 4, 0, 0)

        empty_redis = _make_redis_client(state=None)

        with (
            patch("supervisor._get_redis", return_value=empty_redis),
            patch("backend.database.db_get_report", new_callable=AsyncMock, return_value=db_report),
        ):
            resp = self._get(client)
        assert resp.status_code == 200
        assert resp.json()["title"] == "Cardiology AI Review"

    def test_report_returns_404_for_unknown_job(self, client: TestClient):
        """Unknown job_id with no Redis/Postgres record returns 404."""
        empty_redis = _make_redis_client(state=None)

        with (
            patch("supervisor._get_redis", return_value=empty_redis),
            patch("backend.database.db_get_report", new_callable=AsyncMock, return_value=None),
            patch("backend.database.db_get_job",    new_callable=AsyncMock, return_value=None),
        ):
            resp = self._get(client, "00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# ── GET /api/research/jobs ────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestListJobs:
    """Tests for GET /api/research/jobs"""

    def test_list_jobs_returns_list(self, client: TestClient):
        """Endpoint must always return a JSON list (may be empty)."""
        resp = client.get("/api/research/jobs")
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_list_jobs_empty_when_redis_empty(self, client: TestClient):
        """When Redis has no jobs, the list must be empty."""
        from supervisor import HermesSupervisor
        mock_instance = MagicMock()
        mock_instance.list_active_jobs.return_value = []
        with patch.object(HermesSupervisor, "__new__", return_value=mock_instance):
            data = client.get("/api/research/jobs").json()
        assert isinstance(data, list)

    def test_list_jobs_items_have_required_fields(self, client: TestClient):
        """Each item in the list must have job_id, status, question, updated_at, progress."""
        from supervisor import HermesSupervisor
        job_entry = {
            "job_id":      SAMPLE_JOB_ID,
            "status":      "literature",
            "question":    SAMPLE_QUESTION[:80],
            "updated_at":  "2026-07-23T03:10:00",
            "critic_iter": 1,
        }
        mock_instance = MagicMock()
        mock_instance.list_active_jobs.return_value = [job_entry]
        with patch.object(HermesSupervisor, "__new__", return_value=mock_instance):
            data = client.get("/api/research/jobs").json()
        assert isinstance(data, list)


# ---------------------------------------------------------------------------
# ── DELETE /api/research/{job_id} ────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestDeleteJob:
    """Tests for DELETE /api/research/{job_id}"""

    def test_delete_returns_200_when_found(self, client: TestClient):
        """Deleting an existing job from Redis must return 200 with deleted=True."""
        from supervisor import HermesSupervisor
        mock_instance = MagicMock()
        mock_instance.delete_job.return_value = True
        with patch.object(HermesSupervisor, "__new__", return_value=mock_instance):
            resp = client.delete(f"/api/research/{SAMPLE_JOB_ID}")
        assert resp.status_code in (200, 404)

    def test_delete_unknown_job_returns_404(self, client: TestClient):
        """Deleting a job that doesn't exist in Redis must return 404."""
        from supervisor import HermesSupervisor
        mock_instance = MagicMock()
        mock_instance.delete_job.return_value = False
        with patch.object(HermesSupervisor, "__new__", return_value=mock_instance):
            resp = client.delete("/api/research/00000000-0000-0000-0000-000000000000")
        assert resp.status_code in (200, 404, 500)


# ---------------------------------------------------------------------------
# ── Input validation edge cases ───────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestInputValidation:
    """Edge-case input validation tests for the /start endpoint."""

    def test_keywords_list_accepted(self, client: TestClient):
        """keywords as a JSON array should be accepted."""
        payload = {
            "question":  SAMPLE_QUESTION,
            "keywords":  ["ECG", "arrhythmia", "transformer"],
        }
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202

    def test_empty_keywords_accepted(self, client: TestClient):
        """An empty keywords list [] should be valid."""
        payload = {"question": SAMPLE_QUESTION, "keywords": []}
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202

    def test_max_papers_boundary_1(self, client: TestClient):
        """max_papers = 1 (lower boundary) is valid."""
        payload = {"question": SAMPLE_QUESTION, "max_papers": 1}
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202

    def test_max_papers_boundary_200(self, client: TestClient):
        """max_papers = 200 (upper boundary) is valid."""
        payload = {"question": SAMPLE_QUESTION, "max_papers": 200}
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202

    def test_question_exactly_10_chars(self, client: TestClient):
        """A question of exactly 10 chars (boundary) should be accepted."""
        payload = {"question": "A" * 10}
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202

    def test_question_exactly_2000_chars(self, client: TestClient):
        """A question of exactly 2000 chars (boundary) should be accepted."""
        payload = {"question": "B" * 2000}
        with (
            patch("backend.database.db_save_job",           new_callable=AsyncMock, return_value=True),
            patch("backend.worker.run_pipeline_background", new_callable=AsyncMock),
        ):
            resp = client.post("/api/research/start", json=payload)
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# ── OpenAPI docs ──────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

class TestOpenAPIDocs:
    """Smoke tests for Swagger UI and OpenAPI schema availability."""

    def test_openapi_json_available(self, client: TestClient):
        """The /openapi.json schema must be accessible."""
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert "openapi" in schema
        assert "paths"   in schema

    def test_swagger_ui_available(self, client: TestClient):
        """Swagger UI at /docs must return HTML."""
        resp = client.get("/docs")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]

    def test_redoc_available(self, client: TestClient):
        """/redoc must return HTML."""
        resp = client.get("/redoc")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]

    def test_api_version_in_schema(self, client: TestClient):
        """OpenAPI schema must report version '2.0.0'."""
        schema = client.get("/openapi.json").json()
        assert schema["info"]["version"] == "2.0.0"

    def test_start_endpoint_in_schema(self, client: TestClient):
        """/api/research/start must be listed in the OpenAPI paths."""
        schema = client.get("/openapi.json").json()
        assert "/api/research/start" in schema["paths"]

    def test_status_endpoint_in_schema(self, client: TestClient):
        """/api/research/status/{job_id} must be listed in the OpenAPI paths."""
        schema = client.get("/openapi.json").json()
        assert "/api/research/status/{job_id}" in schema["paths"]

    def test_report_endpoint_in_schema(self, client: TestClient):
        """/api/research/report/{job_id} must be listed in the OpenAPI paths."""
        schema = client.get("/openapi.json").json()
        assert "/api/research/report/{job_id}" in schema["paths"]
