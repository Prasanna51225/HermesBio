"""
supervisor.py
-------------
Hermes Supervisor — the central orchestrator for the HermesBio pipeline.

Wires all 8 specialised agents together into the full research pipeline:

  ResearchQuestion
       │
       ▼
  [Planner Agent]          → ResearchPlan (5 tasks)
       │
       ├──────────────────────────────────────────┐
       ▼                                          ▼
  [Literature Agent]                       [Dataset Agent]
       │                                          │
       └──────────┬───────────────────────────────┘
                  │                   ▼
                  │             [Code Agent]
                  │                   │
                  └──────────────┬────┘
                                 ▼
                        [Synthesis Agent]
                                 │
                                 ▼
                       [Experiment Agent]
                                 │
                                 ▼
                         [Critic Agent]
                          /           \\
                      FAIL             PASS
                    (loop, max 3)       │
                        │              ▼
                   [back to        [Memory Agent]
                  Literature]          │
                                       ▼
                               [Report Agent]
                                       │
                                       ▼
                                 FinalReport

State management:
  Every pipeline stage updates a PipelineState object that is serialised
  to Redis. This allows:
    - The FastAPI backend to poll job status in real time
    - Recovery / inspection of partially completed jobs
    - Horizontal scaling (multiple supervisor instances share Redis state)

Redis key format:  hermesbio:job:<research_question_id>
Redis TTL:         24 hours (configurable via REDIS_JOB_TTL_HOURS)

Public API:
    supervisor = HermesSupervisor()

    # Run a complete research job (async)
    report = await supervisor.run(research_question)

    # Check job status from another process
    state = supervisor.get_job_state(job_id)

    # List all active jobs
    jobs = supervisor.list_active_jobs()
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt = "%H:%M:%S",
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

REDIS_URL            = os.getenv("REDIS_URL",          "redis://localhost:6379/0")
REDIS_JOB_TTL_HOURS  = int(os.getenv("REDIS_JOB_TTL_HOURS", "24"))
MAX_CRITIC_ITERATIONS = int(os.getenv("MAX_CRITIC_ITERATIONS", "3"))

# ---------------------------------------------------------------------------
# Redis client (lazy, graceful offline)
# ---------------------------------------------------------------------------

_redis_client = None
_redis_ok     = None   # None = not yet checked


def _get_redis():
    """Lazily create a Redis client. Returns None if unreachable."""
    global _redis_client, _redis_ok

    if _redis_ok is False:
        return None
    if _redis_client is not None:
        return _redis_client

    try:
        import redis
        client = redis.from_url(REDIS_URL, decode_responses=True, socket_timeout=3)
        client.ping()
        _redis_client = client
        _redis_ok     = True
        logger.info("Redis connected: %s", REDIS_URL)
    except Exception as exc:
        _redis_ok = False
        logger.warning("Redis unavailable (%s) — state persistence disabled.", exc)
        return None

    return _redis_client


def _redis_key(job_id: UUID) -> str:
    return f"hermesbio:job:{job_id}"


# ---------------------------------------------------------------------------
# Imports (placed here to avoid circular import issues at module level)
# ---------------------------------------------------------------------------

from models.schemas import (
    CritiqueDecision,
    FinalReport,
    PipelineState,
    ResearchQuestion,
    TaskStatus,
)

from agents.planner    import PlannerAgent,    ResearchPlan, TaskType
from agents.literature import LiteratureAgent
from agents.datasets   import DatasetAgent
from agents.code       import CodeAgent
from agents.synthesis  import SynthesisAgent
from agents.experiment import ExperimentAgent
from agents.critic     import CriticAgent
from agents.memory     import MemoryAgent
from agents.report     import ReportAgent


# ---------------------------------------------------------------------------
# Hermes Supervisor
# ---------------------------------------------------------------------------

class HermesSupervisor:
    """
    Orchestrates the full HermesBio research pipeline.

    Usage:
        supervisor = HermesSupervisor()
        report     = await supervisor.run(research_question)

    The supervisor manages:
        - Agent instantiation and lifecycle
        - Redis state serialisation after each stage
        - The Critic feedback loop (max MAX_CRITIC_ITERATIONS)
        - Error handling and graceful degradation
    """

    def __init__(
        self,
        max_critic_iterations: int = MAX_CRITIC_ITERATIONS,
        save_report_to_disk:   bool = True,
    ) -> None:
        self.max_critic_iterations = max_critic_iterations
        self.save_report_to_disk   = save_report_to_disk

        # Instantiate all agents once (shared across iterations)
        self.planner   = PlannerAgent()
        self.literature= LiteratureAgent()
        self.datasets  = DatasetAgent()
        self.code      = CodeAgent()
        self.synthesis = SynthesisAgent()
        self.experiment= ExperimentAgent()
        self.critic    = CriticAgent()
        self.memory    = MemoryAgent()
        self.report    = ReportAgent()

        logger.info(
            "HermesSupervisor initialised — max_critic_iter=%d, save_report=%s",
            max_critic_iterations, save_report_to_disk,
        )

    # =========================================================================
    # Main entry point
    # =========================================================================

    async def run(self, research_question: ResearchQuestion) -> FinalReport:
        """
        Execute the complete research pipeline for a ResearchQuestion.

        Args:
            research_question: Validated ResearchQuestion model.

        Returns:
            FinalReport — the complete Markdown research report.

        Raises:
            RuntimeError: If the pipeline fails after all retries.
        """
        job_id = research_question.id
        logger.info(
            "=== JOB STARTED  id=%s ===\nQuestion: %s",
            str(job_id)[:8], research_question.question[:80],
        )

        # Initialise pipeline state
        state = PipelineState(
            research_question    = research_question,
            status               = TaskStatus.PENDING,
            max_critic_iterations= self.max_critic_iterations,
        )
        self._save_state(state)

        try:
            report = await self._run_pipeline(state)
        except Exception as exc:
            state.status        = TaskStatus.FAILED
            state.error_message = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-500:]}"
            state.updated_at    = datetime.utcnow()
            self._save_state(state)
            logger.error("Pipeline FAILED for job %s: %s", str(job_id)[:8], exc, exc_info=True)
            raise RuntimeError(f"Pipeline failed: {exc}") from exc

        state.status     = TaskStatus.COMPLETED
        state.updated_at = datetime.utcnow()
        self._save_state(state)

        logger.info("=== JOB COMPLETED  id=%s ===", str(job_id)[:8])
        return report

    # =========================================================================
    # Pipeline stages
    # =========================================================================

    async def _run_pipeline(self, state: PipelineState) -> FinalReport:
        """Execute all pipeline stages in order, handling the Critic loop."""
        rq = state.research_question

        # ── Stage 1: Planning ───────────────────────────────────────────────
        plan_result = await self._stage_plan(state)

        # Extract per-type tasks (with fallback if task missing)
        def get_task(task_type: TaskType):
            for t in plan_result.tasks:
                if t.task_type == task_type:
                    return t
            return None

        lit_task  = get_task(TaskType.SEARCH_LITERATURE)
        data_task = get_task(TaskType.FIND_DATASETS)
        code_task = get_task(TaskType.FIND_CODE)
        syn_task  = get_task(TaskType.SYNTHESISE)
        exp_task  = get_task(TaskType.DESIGN_EXPERIMENT)

        # ── Critic feedback loop ─────────────────────────────────────────────
        gap_index = 0   # which research gap the experiment addresses

        for iteration in range(1, self.max_critic_iterations + 1):
            logger.info("--- Critic iteration %d/%d ---", iteration, self.max_critic_iterations)

            # ── Stage 2: Parallel Retrieval ─────────────────────────────────
            await self._stage_retrieval(state, lit_task, data_task, code_task, rq)

            # ── Stage 3: Synthesis ──────────────────────────────────────────
            await self._stage_synthesis(state, syn_task, rq)

            # ── Stage 4: Experiment Design ──────────────────────────────────
            await self._stage_experiment(state, exp_task, rq, gap_index)

            # ── Stage 5: Critique ───────────────────────────────────────────
            critique = await self._stage_critique(state, rq, iteration)

            if critique.decision == CritiqueDecision.PASS:
                logger.info("Critic PASSED at iteration %d (score=%.1f)", iteration, critique.overall_score)
                break
            else:
                logger.warning(
                    "Critic FAILED at iteration %d (score=%.1f) — %d issues",
                    iteration, critique.overall_score, len(critique.issues),
                )
                if iteration < self.max_critic_iterations:
                    # Incorporate retry instructions into next retrieval
                    self._apply_retry_instructions(state, critique, plan_result)
                    # Try a different research gap on next iteration
                    gap_index = min(gap_index + 1, len(state.synthesis.research_gaps) - 1) if state.synthesis else 0
                else:
                    logger.warning(
                        "Max critic iterations (%d) reached — proceeding with best result (score=%.1f)",
                        self.max_critic_iterations, critique.overall_score,
                    )

        # ── Stage 6: Memory ─────────────────────────────────────────────────
        await self._stage_memory(state, rq)

        # ── Stage 7: Report ─────────────────────────────────────────────────
        report = await self._stage_report(state, rq)

        return report

    # =========================================================================
    # Individual stage implementations
    # =========================================================================

    async def _stage_plan(self, state: PipelineState) -> ResearchPlan:
        """Run the Planner Agent with fallback to heuristic plan if LLM is unavailable."""
        self._update_status(state, TaskStatus.PLANNING)
        try:
            plan = await self.planner.run(research_question=state.research_question)
        except Exception as exc:
            logger.warning("PlannerAgent LLM failed (%s) — using heuristic fallback plan.", exc)
            plan = self.planner._fallback_plan(state.research_question)
        state.updated_at = datetime.utcnow()
        self._save_state(state)
        logger.info("Plan: %d tasks, %d concepts", len(plan.tasks), len(plan.key_concepts))
        return plan

    async def _stage_retrieval(
        self,
        state:     PipelineState,
        lit_task:  Any,
        data_task: Any,
        code_task: Any,
        rq:        ResearchQuestion,
    ) -> None:
        """Run Literature, Dataset, and Code agents in parallel."""
        self._update_status(state, TaskStatus.LITERATURE)

        async def _empty():
            return []

        lit_coro  = self.literature.run(task=lit_task,  research_question=rq) if lit_task  else _empty()
        data_coro = self.datasets.run(task=data_task,   research_question=rq) if data_task else _empty()
        code_coro = self.code.run(task=code_task,       research_question=rq) if code_task else _empty()
        papers, datasets, repos = await asyncio.gather(lit_coro, data_coro, code_coro)

        state.papers   = papers
        state.datasets = datasets
        state.repos    = repos
        state.status   = TaskStatus.DATASETS
        state.updated_at = datetime.utcnow()
        self._save_state(state)

        logger.info(
            "Retrieval: %d papers, %d datasets, %d repos",
            len(papers), len(datasets), len(repos),
        )

    async def _stage_synthesis(
        self,
        state:   PipelineState,
        syn_task: Any,
        rq:      ResearchQuestion,
    ) -> None:
        """Run the Synthesis Agent."""
        self._update_status(state, TaskStatus.SYNTHESIS)

        synthesis = await self.synthesis.run(
            papers            = state.papers,
            datasets          = state.datasets,
            repos             = state.repos,
            research_question = rq,
            task              = syn_task,
        )

        state.synthesis  = synthesis
        state.updated_at = datetime.utcnow()
        self._save_state(state)

        logger.info(
            "Synthesis: %d advantages, %d gaps, %d contradictions",
            len(synthesis.advantages),
            len(synthesis.research_gaps),
            len(synthesis.contradictions),
        )

    async def _stage_experiment(
        self,
        state:     PipelineState,
        exp_task:  Any,
        rq:        ResearchQuestion,
        gap_index: int,
    ) -> None:
        """Run the Experiment Design Agent."""
        self._update_status(state, TaskStatus.EXPERIMENT)

        plan = await self.experiment.run(
            synthesis         = state.synthesis,
            research_question = rq,
            task              = exp_task,
            gap_index         = gap_index,
        )

        state.experiment_plan = plan
        state.updated_at      = datetime.utcnow()
        self._save_state(state)

        logger.info(
            "Experiment: model=%s, dataset=%s, timeline=%d weeks",
            plan.model_architecture, plan.proposed_dataset, len(plan.timeline),
        )

    async def _stage_critique(
        self,
        state:     PipelineState,
        rq:        ResearchQuestion,
        iteration: int,
    ) -> Any:
        """Run the Critic Agent."""
        self._update_status(state, TaskStatus.CRITIQUE)

        critique = await self.critic.run(
            synthesis         = state.synthesis,
            plan              = state.experiment_plan,
            papers            = state.papers,
            research_question = rq,
            iteration         = iteration,
        )

        state.critique       = critique
        state.critic_iterations = iteration
        state.updated_at     = datetime.utcnow()
        self._save_state(state)

        logger.info(
            "Critique: decision=%s, score=%.1f, issues=%d",
            critique.decision.value, critique.overall_score, len(critique.issues),
        )
        return critique

    async def _stage_memory(
        self,
        state: PipelineState,
        rq:    ResearchQuestion,
    ) -> None:
        """Store pipeline outputs in Qdrant memory."""
        self._update_status(state, TaskStatus.MEMORY)

        memory_ctx = await self.memory.run(
            query                = rq.question,
            research_question_id = rq.id,
        )
        state.memory_context = memory_ctx

        # Store all outputs for future retrieval
        await self.memory.store_pipeline_outputs(
            research_question = rq,
            papers            = state.papers,
            synthesis         = state.synthesis,
            plan              = state.experiment_plan,
        )

        state.updated_at = datetime.utcnow()
        self._save_state(state)

        logger.info(
            "Memory: retrieved %d context entries, stored pipeline outputs",
            memory_ctx.total_hits,
        )

    async def _stage_report(
        self,
        state: PipelineState,
        rq:    ResearchQuestion,
    ) -> FinalReport:
        """Generate the final report."""
        self._update_status(state, TaskStatus.REPORT)

        report = await self.report.run(
            papers            = state.papers,
            datasets          = state.datasets,
            repos             = state.repos,
            synthesis         = state.synthesis,
            plan              = state.experiment_plan,
            research_question = rq,
            critique          = state.critique,
            memory            = state.memory_context,
        )

        state.final_report = report
        state.updated_at   = datetime.utcnow()
        self._save_state(state)

        # Optionally save Markdown to disk
        if self.save_report_to_disk and report.full_markdown:
            try:
                filepath = self.report.save_report(report, directory="reports")
                logger.info("Report saved to: %s", filepath)
            except Exception as exc:
                logger.warning("Failed to save report to disk: %s", exc)

        logger.info(
            "Report: %d sections, ~%d words, %d refs",
            len(report.sections), report.word_count or 0, len(report.references),
        )
        return report

    # =========================================================================
    # Critic loop: apply retry instructions to the next iteration
    # =========================================================================

    def _apply_retry_instructions(
        self,
        state:   PipelineState,
        critique: Any,
        plan:    ResearchPlan,
    ) -> None:
        """
        Modify the literature task's search_terms based on Critic feedback,
        so the next retrieval pass is more targeted.
        """
        if not critique.retry_instructions:
            return

        instructions = critique.retry_instructions.lower()

        # Extract any dataset names mentioned in issues as additional search hints
        extra_terms: List[str] = []
        for issue in critique.issues:
            if "dataset" in issue.category:
                # Try to extract dataset name from suggested fix
                if issue.suggested_fix:
                    words = [w for w in issue.suggested_fix.split() if len(w) > 5]
                    extra_terms.extend(words[:2])

        if extra_terms:
            for task in plan.tasks:
                if task.task_type == TaskType.SEARCH_LITERATURE:
                    task.search_terms = list(set(task.search_terms + extra_terms))[:8]
                    logger.info(
                        "Retry: updated literature search terms: %s",
                        task.search_terms,
                    )

    # =========================================================================
    # Redis state management
    # =========================================================================

    def _update_status(self, state: PipelineState, status: TaskStatus) -> None:
        """Update state status and persist to Redis."""
        state.status     = status
        state.updated_at = datetime.utcnow()
        self._save_state(state)
        logger.info("Status → %s", status.value)

    def _save_state(self, state: PipelineState) -> None:
        """Serialise PipelineState to Redis with TTL."""
        client = _get_redis()
        if client is None:
            return
        try:
            key     = _redis_key(state.research_question.id)
            payload = state.model_dump_json()
            client.setex(key, REDIS_JOB_TTL_HOURS * 3600, payload)
        except Exception as exc:
            logger.warning("Failed to save state to Redis: %s", exc)

    def get_job_state(self, job_id: UUID) -> Optional[PipelineState]:
        """
        Retrieve the current state of a research job from Redis.

        Args:
            job_id: The UUID of the research job.

        Returns:
            PipelineState if found, None otherwise.
        """
        client = _get_redis()
        if client is None:
            return None
        try:
            key     = _redis_key(job_id)
            payload = client.get(key)
            if payload:
                return PipelineState.model_validate_json(payload)
        except Exception as exc:
            logger.warning("Failed to load state from Redis: %s", exc)
        return None

    def list_active_jobs(self) -> List[Dict[str, Any]]:
        """
        List all active research jobs in Redis.

        Returns:
            List of dicts with: job_id, status, question, updated_at
        """
        client = _get_redis()
        if client is None:
            return []
        try:
            keys = client.keys("hermesbio:job:*")
            jobs = []
            for key in keys:
                try:
                    raw   = client.get(key)
                    state = PipelineState.model_validate_json(raw)
                    jobs.append({
                        "job_id":     str(state.research_question.id),
                        "status":     state.status.value,
                        "question":   state.research_question.question[:80],
                        "updated_at": state.updated_at.isoformat(),
                        "critic_iter": state.critic_iterations,
                    })
                except Exception:
                    pass
            jobs.sort(key=lambda j: j["updated_at"], reverse=True)
            return jobs
        except Exception as exc:
            logger.warning("Failed to list jobs from Redis: %s", exc)
            return []

    def delete_job(self, job_id: UUID) -> bool:
        """
        Delete a job's state from Redis.

        Args:
            job_id: UUID of the job to delete.

        Returns:
            True if deleted, False if not found or Redis unavailable.
        """
        client = _get_redis()
        if client is None:
            return False
        try:
            deleted = client.delete(_redis_key(job_id))
            return bool(deleted)
        except Exception as exc:
            logger.warning("Failed to delete job from Redis: %s", exc)
            return False


# ---------------------------------------------------------------------------
# Convenience sync wrapper for CLI/testing use
# ---------------------------------------------------------------------------

def run_research_sync(
    question:    str,
    domain:      Optional[str]       = None,
    keywords:    Optional[List[str]] = None,
    max_papers:  int                  = 20,
    save_report: bool                 = True,
) -> FinalReport:
    """
    Run a complete research pipeline synchronously.
    Useful for CLI usage and testing without an external event loop.

    Example:
        from supervisor import run_research_sync
        report = run_research_sync(
            question   = "What deep learning methods detect AF from ECG?",
            domain     = "cardiology",
            keywords   = ["atrial fibrillation", "deep learning", "ECG"],
            max_papers = 20,
        )
        print(report.full_markdown)
    """
    from models.schemas import ResearchQuestion

    rq = ResearchQuestion(
        question   = question,
        domain     = domain,
        keywords   = keywords or [],
        max_papers = max_papers,
    )
    supervisor = HermesSupervisor(save_report_to_disk=save_report)
    return asyncio.run(supervisor.run(rq))


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    question = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "What deep learning methods best detect atrial fibrillation from ECG signals?"
    )
    print(f"Running HermesBio research pipeline...\nQuestion: {question}\n{'='*60}")

    report = run_research_sync(
        question   = question,
        domain     = "cardiology",
        keywords   = ["atrial fibrillation", "deep learning", "ECG"],
        max_papers = 20,
    )

    print(f"\n{'='*60}")
    print(f"REPORT GENERATED: {report.title}")
    print(f"Sections: {len(report.sections)} | Words: {report.word_count} | Refs: {len(report.references)}")
    print(f"Critique score: {report.critique_score}")
    print(f"{'='*60}\n")
    print(report.full_markdown[:2000] if report.full_markdown else "No markdown generated.")
    print("\n... (truncated) ...")
