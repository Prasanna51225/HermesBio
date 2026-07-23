"""
agents/planner.py
-----------------
Planner Agent — the first node in the HermesBio pipeline.

Responsibility:
  Given a ResearchQuestion, produce a structured, ordered list of research
  tasks that the Supervisor will dispatch to specialised agents.

Input:   ResearchQuestion (Pydantic model)
Output:  List[ResearchTask]  (defined below)

The Planner uses Hermes LLM to:
  1. Decompose the research question into sub-goals.
  2. Map each sub-goal to a concrete agent task.
  3. Identify key search terms, target datasets, and evaluation metrics
     up-front so downstream agents start with richer context.
  4. Return a strictly typed, ordered JSON task list.

Task types produced (always in this order):
  SEARCH_LITERATURE  → Literature Agent
  FIND_DATASETS      → Dataset Agent
  FIND_CODE          → Code Agent
  SYNTHESISE         → Evidence Synthesis Agent
  DESIGN_EXPERIMENT  → Experiment Design Agent
"""

from __future__ import annotations

import logging
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from agents.base import BaseAgent, system_msg, user_msg
from models.schemas import ResearchQuestion

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task models (Planner output schema)
# ---------------------------------------------------------------------------

class TaskType(str, Enum):
    SEARCH_LITERATURE  = "SEARCH_LITERATURE"
    FIND_DATASETS      = "FIND_DATASETS"
    FIND_CODE          = "FIND_CODE"
    SYNTHESISE         = "SYNTHESISE"
    DESIGN_EXPERIMENT  = "DESIGN_EXPERIMENT"


class ResearchTask(BaseModel):
    """
    A single actionable task in the research plan.
    Produced by the Planner, consumed by the Supervisor dispatcher.
    """
    task_type: TaskType
    title: str = Field(description="One-line human-readable task title.")
    description: str = Field(description="Detailed instructions for the agent executing this task.")
    priority: int = Field(ge=1, le=5, description="Execution priority (1=highest).")
    depends_on: List[TaskType] = Field(
        default_factory=list,
        description="Task types that must complete before this one starts.",
    )
    # Planner-generated hints for the target agent
    search_terms: List[str] = Field(
        default_factory=list,
        description="Key search terms / MeSH headings for literature or dataset search.",
    )
    target_agent: str = Field(description="Name of the agent responsible for this task.")
    expected_output: str = Field(description="What a successful output looks like.")
    # Filled in by downstream agents
    status: str = Field(default="pending")
    result_summary: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)


class ResearchPlan(BaseModel):
    """
    The complete output of the Planner Agent — a structured research plan.
    """
    research_question_id: UUID
    research_question: str
    domain: Optional[str] = None
    tasks: List[ResearchTask] = Field(default_factory=list)
    key_concepts: List[str] = Field(
        default_factory=list,
        description="Core concepts / MeSH terms extracted from the research question.",
    )
    hypothesised_gaps: List[str] = Field(
        default_factory=list,
        description="Potential research gaps the Planner anticipates finding.",
    )
    estimated_papers: int = Field(default=20)
    planned_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are the Planner Agent of HermesBio, an autonomous biomedical research system.

Your role is to decompose a biomedical research question into a structured, \
ordered list of research tasks that will be executed by specialised AI agents.

## Agent pipeline (fixed order):
1. Literature Agent   — searches PubMed for relevant papers
2. Dataset Agent      — finds public biomedical datasets (PhysioNet, Kaggle, UCI, etc.)
3. Code Agent         — searches GitHub for relevant open-source implementations
4. Synthesis Agent    — synthesises findings from agents 1–3
5. Experiment Agent   — designs a novel experiment to address a research gap

## Your output MUST be a single JSON object matching this exact schema:
{
  "key_concepts": ["concept1", "concept2", ...],
  "hypothesised_gaps": ["gap1", "gap2", ...],
  "estimated_papers": <integer 10-50>,
  "tasks": [
    {
      "task_type": "SEARCH_LITERATURE",
      "title": "<short title>",
      "description": "<detailed agent instructions>",
      "priority": 1,
      "depends_on": [],
      "search_terms": ["term1", "term2", ...],
      "target_agent": "LiteratureAgent",
      "expected_output": "<description of expected output>"
    },
    {
      "task_type": "FIND_DATASETS",
      "title": "<short title>",
      "description": "<detailed agent instructions>",
      "priority": 1,
      "depends_on": [],
      "search_terms": ["dataset1", "dataset2", ...],
      "target_agent": "DatasetAgent",
      "expected_output": "<description of expected output>"
    },
    {
      "task_type": "FIND_CODE",
      "title": "<short title>",
      "description": "<detailed agent instructions>",
      "priority": 1,
      "depends_on": [],
      "search_terms": ["keyword1", "keyword2", ...],
      "target_agent": "CodeAgent",
      "expected_output": "<description of expected output>"
    },
    {
      "task_type": "SYNTHESISE",
      "title": "<short title>",
      "description": "<detailed agent instructions>",
      "priority": 2,
      "depends_on": ["SEARCH_LITERATURE", "FIND_DATASETS", "FIND_CODE"],
      "search_terms": [],
      "target_agent": "SynthesisAgent",
      "expected_output": "<description of expected output>"
    },
    {
      "task_type": "DESIGN_EXPERIMENT",
      "title": "<short title>",
      "description": "<detailed agent instructions>",
      "priority": 3,
      "depends_on": ["SYNTHESISE"],
      "search_terms": [],
      "target_agent": "ExperimentAgent",
      "expected_output": "<description of expected output>"
    }
  ]
}

## Rules:
- Always include ALL 5 task types, in the order shown.
- Make the description field specific to the research question — \
  do NOT use generic placeholder text.
- search_terms must be PubMed-compatible (use MeSH terms where applicable).
- Respond with ONLY valid JSON. No preamble, no explanation, no markdown.
"""


def _build_user_prompt(rq: ResearchQuestion) -> str:
    """Build the user-turn prompt from a ResearchQuestion model."""
    kw_str = ", ".join(rq.keywords) if rq.keywords else "none provided"
    return (
        f"Research Question: {rq.question}\n"
        f"Domain: {rq.domain or 'biomedical (general)'}\n"
        f"Keywords provided by user: {kw_str}\n"
        f"Max papers to retrieve: {rq.max_papers}\n\n"
        "Generate the research plan JSON now."
    )


# ---------------------------------------------------------------------------
# Planner Agent
# ---------------------------------------------------------------------------

class PlannerAgent(BaseAgent):
    """
    Decomposes a ResearchQuestion into an ordered ResearchPlan.

    Usage:
        planner = PlannerAgent()
        plan    = await planner.run(research_question=rq)
    """

    AGENT_NAME = "PlannerAgent"

    def __init__(self, **kwargs: Any) -> None:
        # Planner benefits from slightly higher temperature for creative decomposition
        kwargs.setdefault("temperature", 0.3)
        kwargs.setdefault("max_tokens", 3000)
        super().__init__(**kwargs)

    async def run(self, research_question: ResearchQuestion) -> ResearchPlan:  # type: ignore[override]
        """
        Generate a structured research plan for the given question.

        Args:
            research_question: The validated ResearchQuestion from the user.

        Returns:
            ResearchPlan with 5 ordered ResearchTask objects and
            extracted key concepts + hypothesised gaps.

        Raises:
            ValueError: If the LLM returns malformed JSON after retries.
            RuntimeError: If the LLM endpoint is unreachable after retries.
        """
        self._log_start(f"Decomposing: {research_question.question[:80]}")

        messages = [
            system_msg(_SYSTEM_PROMPT),
            user_msg(_build_user_prompt(research_question)),
        ]

        raw_plan = await self.call_llm_json(messages)
        plan     = self._parse_plan(raw_plan, research_question)

        self._log_done(
            f"Plan created: {len(plan.tasks)} tasks, "
            f"{len(plan.key_concepts)} concepts, "
            f"{len(plan.hypothesised_gaps)} hypothesised gaps"
        )
        return plan

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_plan(
        self,
        raw: Dict[str, Any],
        rq: ResearchQuestion,
    ) -> ResearchPlan:
        """
        Validate and convert the raw LLM JSON dict into a ResearchPlan.

        Falls back to a default plan if the LLM output is malformed.
        """
        try:
            tasks = [ResearchTask(**t) for t in raw.get("tasks", [])]
            self._validate_task_coverage(tasks)

            return ResearchPlan(
                research_question_id = rq.id,
                research_question    = rq.question,
                domain               = rq.domain,
                tasks                = tasks,
                key_concepts         = raw.get("key_concepts", []),
                hypothesised_gaps    = raw.get("hypothesised_gaps", []),
                estimated_papers     = raw.get("estimated_papers", rq.max_papers),
            )

        except Exception as exc:
            self.log.error(
                "Failed to parse LLM plan — using fallback. Error: %s", exc
            )
            return self._fallback_plan(rq)

    def _validate_task_coverage(self, tasks: List[ResearchTask]) -> None:
        """Raise if any of the 5 required task types is missing."""
        present = {t.task_type for t in tasks}
        required = set(TaskType)
        missing  = required - present
        if missing:
            raise ValueError(f"Plan is missing required task types: {missing}")

    def _fallback_plan(self, rq: ResearchQuestion) -> ResearchPlan:
        """
        Generate a deterministic default plan when the LLM output is unusable.
        Guarantees the pipeline can always proceed.
        """
        self.log.warning("Using fallback plan for: %s", rq.question[:60])

        kw = rq.keywords or rq.question.split()[:5]
        domain = rq.domain or "biomedical"

        tasks = [
            ResearchTask(
                task_type      = TaskType.SEARCH_LITERATURE,
                title          = f"Search PubMed for: {rq.question[:60]}",
                description    = (
                    f"Search PubMed for papers related to the research question. "
                    f"Focus on domain: {domain}. "
                    f"Retrieve up to {rq.max_papers} papers. "
                    f"Extract title, authors, methods, reported accuracy, and abstract."
                ),
                priority       = 1,
                depends_on     = [],
                search_terms   = kw,
                target_agent   = "LiteratureAgent",
                expected_output= "List of Paper objects with methods and accuracy metrics.",
            ),
            ResearchTask(
                task_type      = TaskType.FIND_DATASETS,
                title          = f"Find public datasets for: {domain}",
                description    = (
                    f"Search PhysioNet, Kaggle, and UCI ML Repository for datasets "
                    f"suitable for research in {domain}. "
                    f"Return dataset name, URL, size, license, and modality."
                ),
                priority       = 1,
                depends_on     = [],
                search_terms   = kw,
                target_agent   = "DatasetAgent",
                expected_output= "List of Dataset objects with download links and sizes.",
            ),
            ResearchTask(
                task_type      = TaskType.FIND_CODE,
                title          = f"Find open-source code for: {domain}",
                description    = (
                    f"Search GitHub for Python repositories implementing methods "
                    f"relevant to {domain}. "
                    f"Rank by GitHub stars, license permissiveness, and relevance."
                ),
                priority       = 1,
                depends_on     = [],
                search_terms   = kw,
                target_agent   = "CodeAgent",
                expected_output= "Ranked list of CodeRepo objects with relevance scores.",
            ),
            ResearchTask(
                task_type      = TaskType.SYNTHESISE,
                title          = "Synthesise evidence from literature, datasets, and code",
                description    = (
                    "Aggregate outputs from the Literature, Dataset, and Code agents. "
                    "Identify: (1) common methodological findings, (2) contradictions, "
                    "(3) performance advantages and disadvantages, (4) research gaps."
                ),
                priority       = 2,
                depends_on     = [
                    TaskType.SEARCH_LITERATURE,
                    TaskType.FIND_DATASETS,
                    TaskType.FIND_CODE,
                ],
                search_terms   = [],
                target_agent   = "SynthesisAgent",
                expected_output= "SynthesisResult with gaps, contradictions, and key findings.",
            ),
            ResearchTask(
                task_type      = TaskType.DESIGN_EXPERIMENT,
                title          = "Design a novel experiment to address identified research gaps",
                description    = (
                    "Using the most critical research gap from the synthesis, design a "
                    "concrete experiment. Specify: objective, dataset, model architecture, "
                    "loss function, optimiser, evaluation metrics, and week-by-week timeline."
                ),
                priority       = 3,
                depends_on     = [TaskType.SYNTHESISE],
                search_terms   = [],
                target_agent   = "ExperimentAgent",
                expected_output= (
                    "ExperimentPlan with objective, model, loss, optimizer, "
                    "metrics, and timeline."
                ),
            ),
        ]

        return ResearchPlan(
            research_question_id = rq.id,
            research_question    = rq.question,
            domain               = rq.domain,
            tasks                = tasks,
            key_concepts         = kw,
            hypothesised_gaps    = [
                "Limited large-scale labelled datasets in this domain",
                "Lack of explainability in existing deep learning approaches",
                "No direct comparison across all state-of-the-art methods",
            ],
            estimated_papers     = rq.max_papers,
        )


# ---------------------------------------------------------------------------
# Convenience sync wrapper (for CLI testing without an event loop)
# ---------------------------------------------------------------------------

def plan_sync(research_question: ResearchQuestion) -> ResearchPlan:
    """
    Synchronous wrapper around PlannerAgent.run() for CLI/testing use.

    Example:
        plan = plan_sync(rq)
        for task in plan.tasks:
            print(task.task_type, task.title)
    """
    import asyncio
    agent = PlannerAgent()
    return asyncio.run(agent.run(research_question=research_question))
