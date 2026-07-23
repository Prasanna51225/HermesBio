"""
agents/critic.py
----------------
Critic / Validation Agent for the HermesBio pipeline.

Responsibility:
  Rigorously validate the SynthesisResult and ExperimentPlan before allowing
  the pipeline to proceed to Memory and Report generation.

  If the critique FAILS, the Supervisor loops back to the Literature Agent
  with specific retry instructions. Maximum retry iterations are enforced
  by the Supervisor (default: 3).

Input:   SynthesisResult, ExperimentPlan, ResearchQuestion
         List[Paper] (for hallucination cross-checking)
Output:  CritiqueResult  — Pass/Fail + scored issues + retry instructions

Validation strategy — two-stage:
  STAGE 1: Automated rule-based checks (no LLM, always runs)
    ✓ Dataset alignment   — ExperimentPlan.proposed_dataset in known datasets?
    ✓ Metric sanity       — evaluation_metrics appropriate for domain/task?
    ✓ Completeness        — are all required ExperimentPlan fields non-empty?
    ✓ Gap coverage        — does experiment objective address a real synthesis gap?
    ✓ Evidence sufficiency — enough papers / high-enough evidence level?
    ✓ Contradiction flag  — unresolved contradictions with no acknowledgement?

  STAGE 2: LLM-based deep validation (runs after Stage 1 if score ≥ threshold)
    ✓ Hallucination detection  — any claims not grounded in provided evidence?
    ✓ Novelty assessment       — does the gap + experiment add genuine value?
    ✓ Methodological soundness — is the experiment design scientifically valid?
    ✓ Feasibility check        — is the timeline/hardware realistic?

Final decision:
  score ≥ PASS_THRESHOLD (default 6.0/10.0) AND no CRITICAL issues → PASS
  else → FAIL with populated issues list and retry_instructions
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import (
    CritiqueDecision,
    CritiqueIssue,
    CritiqueResult,
    EvidenceLevel,
    ExperimentPlan,
    Paper,
    ResearchQuestion,
    SynthesisResult,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds and constants
# ---------------------------------------------------------------------------

PASS_THRESHOLD      = 6.0   # minimum score out of 10.0 to pass
CRITICAL_BLOCK      = True  # any CRITICAL issue forces FAIL regardless of score
MIN_PAPERS_REQUIRED = 3     # minimum papers to consider evidence sufficient
MIN_GAPS_REQUIRED   = 2     # minimum research gaps for valid synthesis

# Domain → valid metric sets (for metric sanity check)
_VALID_METRICS: Dict[str, Set[str]] = {
    "classification": {
        "auc-roc", "auc", "roc", "f1", "f1-score", "f1 score",
        "accuracy", "precision", "recall", "sensitivity", "specificity",
        "ppv", "npv", "mcc", "kappa", "balanced accuracy",
    },
    "segmentation": {
        "dice", "dice score", "iou", "jaccard", "hausdorff",
        "hd95", "sensitivity", "specificity", "precision", "recall",
    },
    "regression": {
        "mse", "rmse", "mae", "r2", "r-squared", "pearson",
        "spearman", "concordance", "mape",
    },
    "nlp": {
        "f1", "f1-score", "precision", "recall", "exact match",
        "bleu", "rouge", "bert score", "perplexity",
    },
    "survival": {
        "c-index", "concordance", "harrell c", "auc", "log-rank",
    },
}

# Keywords that hint at task type in model/loss/objective
_TASK_HINTS = {
    "classification": ["classification", "detection", "diagnosis", "predict", "categoris"],
    "segmentation":   ["segmentation", "delineation", "contour", "mask"],
    "regression":     ["regression", "prediction", "forecast", "estimation"],
    "nlp":            ["nlp", "text", "clinical note", "report", "language"],
    "survival":       ["survival", "prognosis", "mortality", "time-to-event"],
}


# ---------------------------------------------------------------------------
# System prompt for LLM deep validation
# ---------------------------------------------------------------------------

_CRITIC_SYSTEM = """\
You are a rigorous peer reviewer and biomedical AI research critic. \
Your job is to detect hallucinations, methodological flaws, missing evidence, \
and logical inconsistencies in an AI-generated research synthesis and experiment plan.

You will be given:
1. The original research question
2. A summary of retrieved evidence (papers, datasets, repos)
3. A synthesis result (advantages, gaps, contradictions)
4. An experiment plan

Your output MUST be a single JSON object:
{
  "overall_score": <float 0.0-10.0>,
  "strengths": ["<strength1>", "<strength2>", ...],
  "issues": [
    {
      "category": "<hallucination|missing_evidence|methodological_flaw|dataset_mismatch|novelty_concern|feasibility|other>",
      "description": "<specific, actionable description of the issue>",
      "severity": "<low|medium|high|critical>",
      "suggested_fix": "<concrete suggestion to fix this issue>"
    }
  ],
  "retry_instructions": "<If score < 6.0: specific guidance for the next iteration. Else: null>"
}

## Scoring rubric (out of 10):
  10 = publication-ready, no issues found
  8-9 = minor issues, ready to proceed with small adjustments
  6-7 = some issues but overall sound, can proceed with improvements
  4-5 = significant issues, needs another literature search iteration
  0-3 = fundamental problems (hallucinations, wrong dataset, wrong task)

## What to check:
  HALLUCINATIONS: Claims in advantages/disadvantages not supported by provided papers.
  MISSING EVIDENCE: Gaps claimed but no contrary evidence shown; thin evidence base.
  METHODOLOGICAL_FLAW: Wrong loss function for task, inappropriate metrics, no baselines.
  DATASET_MISMATCH: Proposed dataset incompatible with experiment objective/task.
  NOVELTY_CONCERN: The experiment is essentially identical to existing work in the papers.
  FEASIBILITY: Timeline too short, hardware unrealistic, dataset inaccessible.

- Be specific: quote exact claims when identifying hallucinations.
- Respond with ONLY valid JSON. No preamble or explanation.
"""


def _build_critic_prompt(
    rq:        ResearchQuestion,
    papers:    List[Paper],
    synthesis: SynthesisResult,
    plan:      ExperimentPlan,
    stage1:    List[CritiqueIssue],
    iteration: int,
) -> str:
    """Build a compact but rich LLM critic prompt."""
    import json

    paper_summaries = [
        {
            "pmid":     p.pubmed_id or "N/A",
            "title":    p.title[:80],
            "methods":  p.methods[:4],
            "dataset":  p.datasets_used[:2],
            "accuracy": p.reported_accuracy,
            "metric":   p.reported_metric_name,
        }
        for p in papers[:10]
    ]

    payload = {
        "research_question":    rq.question,
        "domain":               rq.domain,
        "iteration":            iteration,
        "retrieved_papers":     paper_summaries,
        "synthesis_summary": {
            "advantages":      [a.description[:100] for a in synthesis.advantages],
            "disadvantages":   [d.description[:100] for d in synthesis.disadvantages],
            "common_findings": synthesis.common_findings[:5],
            "contradictions":  synthesis.contradictions[:3],
            "research_gaps":   synthesis.research_gaps,
            "key_datasets":    synthesis.key_datasets,
        },
        "experiment_plan": {
            "objective":           plan.objective[:200],
            "dataset":             plan.proposed_dataset,
            "model":               plan.model_architecture,
            "loss":                plan.loss_function,
            "optimizer":           plan.optimizer,
            "lr":                  plan.learning_rate,
            "batch_size":          plan.batch_size,
            "epochs":              plan.epochs,
            "metrics":             plan.evaluation_metrics,
            "baselines":           plan.baseline_comparisons,
            "hardware":            plan.hardware_requirements,
            "timeline_weeks":      len(plan.timeline),
            "expected_outcome":    (plan.expected_outcome or "")[:200],
        },
        "stage1_automated_issues": [
            {"category": i.category, "description": i.description, "severity": i.severity}
            for i in stage1
        ],
    }

    return (
        f"=== VALIDATION PAYLOAD (Iteration {iteration}) ===\n"
        f"{json.dumps(payload, indent=2)}\n\n"
        "Perform a rigorous critique now."
    )


# ---------------------------------------------------------------------------
# Critic Agent
# ---------------------------------------------------------------------------

class CriticAgent(BaseAgent):
    """
    Validates SynthesisResult and ExperimentPlan; returns Pass or Fail.

    If FAIL, populates CritiqueResult.issues with specific, actionable problems
    and CritiqueResult.retry_instructions for the next iteration.

    Usage:
        agent  = CriticAgent()
        result = await agent.run(
            synthesis=synthesis,
            plan=plan,
            papers=papers,
            research_question=rq,
            iteration=1,
        )
    """

    AGENT_NAME    = "CriticAgent"
    PASS_THRESHOLD = PASS_THRESHOLD

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.1)   # deterministic critique
        kwargs.setdefault("max_tokens",  3000)
        super().__init__(**kwargs)

    async def run(                              # type: ignore[override]
        self,
        synthesis:         SynthesisResult,
        plan:              ExperimentPlan,
        papers:            List[Paper],
        research_question: ResearchQuestion,
        iteration:         int = 1,
        task:              Optional[ResearchTask] = None,
    ) -> CritiqueResult:
        """
        Run the two-stage critique.

        Args:
            synthesis:         SynthesisResult from SynthesisAgent.
            plan:              ExperimentPlan from ExperimentAgent.
            papers:            Original papers from LiteratureAgent (for hallucination check).
            research_question: Original ResearchQuestion.
            iteration:         Current critic loop iteration count (1-indexed).
            task:              Optional ResearchTask for logging.

        Returns:
            CritiqueResult with Pass/Fail decision, issues, and retry instructions.
        """
        self._log_start(f"Iteration {iteration} — {research_question.question[:50]}")

        # ── Stage 1: Automated rule-based checks ──────────────────────────
        stage1_issues, stage1_score = self._stage1_checks(
            synthesis, plan, papers, research_question
        )
        self.log.info(
            "Stage 1: %d issues found, score=%.1f",
            len(stage1_issues), stage1_score,
        )

        # ── Stage 2: LLM deep validation ──────────────────────────────────
        try:
            raw = await self.call_llm_json([
                system_msg(_CRITIC_SYSTEM),
                user_msg(_build_critic_prompt(
                    research_question, papers, synthesis, plan, stage1_issues, iteration
                )),
            ])
            result = self._parse_result(
                raw, research_question, stage1_issues, stage1_score, iteration
            )
        except Exception as exc:
            self.log.error("LLM critique failed: %s — using Stage 1 only", exc)
            result = self._stage1_only_result(
                research_question, stage1_issues, stage1_score, iteration
            )

        self._log_done(
            f"Decision={result.decision.value}, "
            f"score={result.overall_score:.1f}, "
            f"issues={len(result.issues)}"
        )
        return result

    # =========================================================================
    # Stage 1: Automated rule-based checks
    # =========================================================================

    def _stage1_checks(
        self,
        synthesis: SynthesisResult,
        plan:      ExperimentPlan,
        papers:    List[Paper],
        rq:        ResearchQuestion,
    ) -> Tuple[List[CritiqueIssue], float]:
        """
        Run all automated checks. Returns (issues, score_out_of_10).
        Deductions are subtracted from 10.0.
        """
        issues: List[CritiqueIssue] = []
        deductions: float = 0.0

        # 1. Evidence sufficiency
        d, iss = self._check_evidence_sufficiency(papers, synthesis)
        deductions += d; issues.extend(iss)

        # 2. Dataset alignment
        d, iss = self._check_dataset_alignment(plan, synthesis)
        deductions += d; issues.extend(iss)

        # 3. ExperimentPlan completeness
        d, iss = self._check_plan_completeness(plan)
        deductions += d; issues.extend(iss)

        # 4. Metric sanity
        d, iss = self._check_metric_sanity(plan, rq)
        deductions += d; issues.extend(iss)

        # 5. Gap coverage (does the experiment address a real gap?)
        d, iss = self._check_gap_coverage(plan, synthesis)
        deductions += d; issues.extend(iss)

        # 6. Timeline sanity
        d, iss = self._check_timeline(plan)
        deductions += d; issues.extend(iss)

        # 7. Contradiction acknowledgement
        d, iss = self._check_contradictions(synthesis, plan)
        deductions += d; issues.extend(iss)

        score = max(0.0, round(10.0 - deductions, 1))
        return issues, score

    # ── Individual checks ─────────────────────────────────────────────────────

    def _check_evidence_sufficiency(
        self,
        papers: List[Paper],
        synthesis: SynthesisResult,
    ) -> Tuple[float, List[CritiqueIssue]]:
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        if len(papers) < MIN_PAPERS_REQUIRED:
            issues.append(CritiqueIssue(
                category    = "missing_evidence",
                description = (
                    f"Only {len(papers)} paper(s) retrieved; minimum {MIN_PAPERS_REQUIRED} required "
                    "for a credible synthesis."
                ),
                severity       = "critical" if len(papers) == 0 else "high",
                suggested_fix  = (
                    "Expand the PubMed search query with broader MeSH terms or "
                    "remove the date filter to include older seminal papers."
                ),
            ))
            deductions += 3.0 if len(papers) == 0 else 1.5

        high_evidence = sum(
            1 for p in papers if p.evidence_level == EvidenceLevel.HIGH
        )
        if high_evidence == 0 and len(papers) > 0:
            issues.append(CritiqueIssue(
                category    = "missing_evidence",
                description = "No HIGH evidence-level papers found; all papers are MEDIUM or LOW quality.",
                severity    = "medium",
                suggested_fix = (
                    "Search specifically for systematic reviews, meta-analyses, "
                    "or large-scale RCTs in this domain."
                ),
            ))
            deductions += 0.5

        if len(synthesis.research_gaps) < MIN_GAPS_REQUIRED:
            issues.append(CritiqueIssue(
                category    = "missing_evidence",
                description = (
                    f"Only {len(synthesis.research_gaps)} research gap(s) identified; "
                    f"minimum {MIN_GAPS_REQUIRED} required for a meaningful synthesis."
                ),
                severity    = "medium",
                suggested_fix = "Perform a more thorough synthesis pass with wider literature scope.",
            ))
            deductions += 0.5

        return deductions, issues

    def _check_dataset_alignment(
        self,
        plan:      ExperimentPlan,
        synthesis: SynthesisResult,
    ) -> Tuple[float, List[CritiqueIssue]]:
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        proposed = plan.proposed_dataset.lower().strip()
        known_ds  = {d.lower().strip() for d in synthesis.key_datasets}

        # Generic words that should NOT count as a dataset overlap signal
        _STOPWORDS = {
            "dataset", "data", "challenge", "random", "kaggle", "public",
            "open", "large", "small", "deep", "learning", "neural", "model",
            "study", "trial", "cohort", "registry", "other", "various",
        }

        def _domain_tokens(text: str) -> set:
            return {
                w for w in text.split()
                if len(w) > 4 and w not in _STOPWORDS
            }

        proposed_tokens = _domain_tokens(proposed)

        # Require either direct substring containment OR ≥2 overlapping domain tokens
        matched = any(
            proposed in kd
            or kd in proposed
            or len(proposed_tokens & _domain_tokens(kd)) >= 2
            for kd in known_ds
        )

        if synthesis.key_datasets and not matched:
            issues.append(CritiqueIssue(
                category    = "dataset_mismatch",
                description = (
                    f"Proposed dataset '{plan.proposed_dataset}' was not identified "
                    f"in the synthesis key datasets: {synthesis.key_datasets}."
                ),
                severity    = "high",
                suggested_fix = (
                    f"Change proposed_dataset to one of: {synthesis.key_datasets[:3]}."
                ),
            ))
            deductions += 1.5

        return deductions, issues

    def _check_plan_completeness(
        self,
        plan: ExperimentPlan,
    ) -> Tuple[float, List[CritiqueIssue]]:
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        required_fields = {
            "objective":          plan.objective,
            "model_architecture": plan.model_architecture,
            "loss_function":      plan.loss_function,
            "optimizer":          plan.optimizer,
            "evaluation_metrics": plan.evaluation_metrics,
            "baseline_comparisons": plan.baseline_comparisons,
            "timeline":           plan.timeline,
        }

        for field, value in required_fields.items():
            is_empty = (
                value is None or
                (isinstance(value, list) and len(value) == 0) or
                (isinstance(value, str) and not value.strip())
            )
            if is_empty:
                issues.append(CritiqueIssue(
                    category    = "methodological_flaw",
                    description = f"ExperimentPlan field '{field}' is empty or missing.",
                    severity    = "high",
                    suggested_fix = f"Provide a concrete value for '{field}'.",
                ))
                deductions += 0.7

        if len(plan.baseline_comparisons) < 2:
            issues.append(CritiqueIssue(
                category    = "methodological_flaw",
                description = (
                    f"Only {len(plan.baseline_comparisons)} baseline(s) specified; "
                    "at least 2 are required for a credible comparison."
                ),
                severity    = "medium",
                suggested_fix = "Add established methods from the literature as additional baselines.",
            ))
            deductions += 0.5

        if len(plan.evaluation_metrics) < 2:
            issues.append(CritiqueIssue(
                category    = "methodological_flaw",
                description = "Fewer than 2 evaluation metrics specified; this is insufficient for a rigorous evaluation.",
                severity    = "medium",
                suggested_fix = "Add complementary metrics (e.g., both AUC-ROC and F1-Score for imbalanced datasets).",
            ))
            deductions += 0.5

        return deductions, issues

    def _check_metric_sanity(
        self,
        plan: ExperimentPlan,
        rq:   ResearchQuestion,
    ) -> Tuple[float, List[CritiqueIssue]]:
        """Check that evaluation metrics are appropriate for the inferred task type."""
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        # Infer task type from objective + loss function
        task_type = self._infer_task_type(plan)
        valid_set = _VALID_METRICS.get(task_type, set())

        if valid_set:
            provided_metrics = {m.lower().strip() for m in plan.evaluation_metrics}
            valid_count = sum(
                1 for m in provided_metrics
                if any(v in m or m in v for v in valid_set)
            )
            if valid_count == 0:
                issues.append(CritiqueIssue(
                    category    = "methodological_flaw",
                    description = (
                        f"None of the specified metrics {plan.evaluation_metrics} "
                        f"appear suitable for a {task_type} task."
                    ),
                    severity    = "high",
                    suggested_fix = (
                        f"For {task_type}, use metrics such as: "
                        f"{', '.join(list(valid_set)[:5])}."
                    ),
                ))
                deductions += 1.0

        return deductions, issues

    def _check_gap_coverage(
        self,
        plan:      ExperimentPlan,
        synthesis: SynthesisResult,
    ) -> Tuple[float, List[CritiqueIssue]]:
        """Verify that the experiment objective tokens overlap with at least one research gap."""
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        if not synthesis.research_gaps:
            return deductions, issues

        obj_tokens = set(plan.objective.lower().split())
        any_gap_covered = False

        for gap in synthesis.research_gaps:
            gap_tokens = set(gap.lower().split())
            if len(obj_tokens & gap_tokens) >= 3:
                any_gap_covered = True
                break

        if not any_gap_covered:
            issues.append(CritiqueIssue(
                category    = "methodological_flaw",
                description = (
                    "The experiment objective does not appear to address any of the "
                    "identified research gaps. The objective and gaps share very few keywords."
                ),
                severity    = "high",
                suggested_fix = (
                    "Rewrite the experiment objective to explicitly address one of the "
                    f"identified gaps: {synthesis.research_gaps[0][:100]}"
                ),
            ))
            deductions += 1.0

        return deductions, issues

    def _check_timeline(
        self,
        plan: ExperimentPlan,
    ) -> Tuple[float, List[CritiqueIssue]]:
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        n_weeks = len(plan.timeline)

        if n_weeks < 4:
            issues.append(CritiqueIssue(
                category    = "feasibility",
                description = f"Timeline is only {n_weeks} week(s); this is unrealistically short for an ML experiment.",
                severity    = "high",
                suggested_fix = "Expand the timeline to at least 8 weeks.",
            ))
            deductions += 1.0
        elif n_weeks > 26:
            issues.append(CritiqueIssue(
                category    = "feasibility",
                description = f"Timeline is {n_weeks} weeks (>6 months); consider splitting into phases.",
                severity    = "low",
                suggested_fix = "Break into Phase 1 (core experiment) and Phase 2 (extensions).",
            ))
            deductions += 0.3

        # Check for vague milestone descriptions
        vague_milestones = [
            t for t in plan.timeline
            if len(t.milestone.split()) < 4
        ]
        if vague_milestones:
            issues.append(CritiqueIssue(
                category    = "feasibility",
                description = (
                    f"{len(vague_milestones)} timeline milestone(s) are vague "
                    f"(e.g., '{vague_milestones[0].milestone}')."
                ),
                severity    = "low",
                suggested_fix = "Each milestone should be a specific, verifiable deliverable.",
            ))
            deductions += 0.2

        return deductions, issues

    def _check_contradictions(
        self,
        synthesis: SynthesisResult,
        plan:      ExperimentPlan,
    ) -> Tuple[float, List[CritiqueIssue]]:
        """Flag if unresolved contradictions exist but the plan doesn't acknowledge them."""
        issues: List[CritiqueIssue] = []
        deductions = 0.0

        if not synthesis.contradictions:
            return deductions, issues

        # Check if the experiment objective or expected_outcome addresses contradictions
        obj_lower     = plan.objective.lower()
        outcome_lower = (plan.expected_outcome or "").lower()
        contradiction_keywords = ["conflict", "contradict", "inconsist", "discrepan", "resolv"]

        acknowledged = any(
            kw in obj_lower or kw in outcome_lower
            for kw in contradiction_keywords
        )

        if not acknowledged and len(synthesis.contradictions) >= 2:
            issues.append(CritiqueIssue(
                category    = "missing_evidence",
                description = (
                    f"{len(synthesis.contradictions)} contradictions were found in the "
                    "literature but are not addressed in the experiment design. "
                    f"First contradiction: '{synthesis.contradictions[0][:100]}'"
                ),
                severity    = "medium",
                suggested_fix = (
                    "Add a baseline comparison or ablation study designed to "
                    "resolve the identified contradictions."
                ),
            ))
            deductions += 0.5

        return deductions, issues

    # =========================================================================
    # Stage 2: LLM output parsing
    # =========================================================================

    def _parse_result(
        self,
        raw:           Dict[str, Any],
        rq:            ResearchQuestion,
        stage1_issues: List[CritiqueIssue],
        stage1_score:  float,
        iteration:     int,
    ) -> CritiqueResult:
        """Merge Stage 1 automated issues with LLM-generated issues."""

        llm_score: float = float(raw.get("overall_score", stage1_score))
        # Blend: Stage 1 is objective, LLM is contextual
        blended_score = round(0.40 * stage1_score + 0.60 * llm_score, 1)

        # Parse LLM issues
        llm_issues: List[CritiqueIssue] = []
        for item in raw.get("issues", []):
            try:
                llm_issues.append(CritiqueIssue(
                    category      = str(item.get("category",      "other")),
                    description   = str(item.get("description",   "")),
                    severity      = str(item.get("severity",       "medium")).lower(),
                    suggested_fix = item.get("suggested_fix"),
                ))
            except Exception as exc:
                self.log.debug("Skipping malformed LLM issue: %s", exc)

        # Merge all issues (Stage 1 first, then LLM additions)
        all_issues = stage1_issues + llm_issues

        # Determine decision
        has_critical = any(i.severity == "critical" for i in all_issues)
        decision     = (
            CritiqueDecision.FAIL
            if (blended_score < PASS_THRESHOLD or (CRITICAL_BLOCK and has_critical))
            else CritiqueDecision.PASS
        )

        # Retry instructions
        retry_raw = raw.get("retry_instructions")
        if decision == CritiqueDecision.FAIL and not retry_raw:
            retry_raw = self._generate_retry_instructions(all_issues)

        return CritiqueResult(
            research_question_id = rq.id,
            decision             = decision,
            overall_score        = blended_score,
            issues               = all_issues,
            strengths            = [str(s) for s in raw.get("strengths", [])],
            retry_instructions   = retry_raw if decision == CritiqueDecision.FAIL else None,
            iteration            = iteration,
        )

    # =========================================================================
    # Fallback: Stage 1 only result (when LLM fails)
    # =========================================================================

    def _stage1_only_result(
        self,
        rq:            ResearchQuestion,
        stage1_issues: List[CritiqueIssue],
        stage1_score:  float,
        iteration:     int,
    ) -> CritiqueResult:
        """Build a CritiqueResult from Stage 1 checks only."""
        has_critical = any(i.severity == "critical" for i in stage1_issues)
        decision     = (
            CritiqueDecision.FAIL
            if (stage1_score < PASS_THRESHOLD or (CRITICAL_BLOCK and has_critical))
            else CritiqueDecision.PASS
        )

        retry_instructions = None
        if decision == CritiqueDecision.FAIL:
            retry_instructions = self._generate_retry_instructions(stage1_issues)

        return CritiqueResult(
            research_question_id = rq.id,
            decision             = decision,
            overall_score        = stage1_score,
            issues               = stage1_issues,
            strengths            = ["Stage 1 automated checks completed (LLM unavailable)."],
            retry_instructions   = retry_instructions,
            iteration            = iteration,
        )

    # =========================================================================
    # Utility helpers
    # =========================================================================

    @staticmethod
    def _infer_task_type(plan: ExperimentPlan) -> str:
        """Infer the ML task type from the plan's loss function and objective."""
        text = f"{plan.objective} {plan.loss_function} {plan.model_architecture}".lower()
        for task, hints in _TASK_HINTS.items():
            if any(h in text for h in hints):
                return task
        return "classification"   # default

    @staticmethod
    def _generate_retry_instructions(issues: List[CritiqueIssue]) -> str:
        """
        Generate specific retry instructions from the highest-severity issues.
        Used when the LLM fails to produce them.
        """
        severity_rank = {"critical": 4, "high": 3, "medium": 2, "low": 1}
        top_issues    = sorted(
            issues,
            key=lambda i: severity_rank.get(i.severity, 0),
            reverse=True,
        )[:3]

        instructions = ["For the next iteration, address the following:"]
        for i, issue in enumerate(top_issues, 1):
            fix = f" Fix: {issue.suggested_fix}" if issue.suggested_fix else ""
            instructions.append(f"{i}. [{issue.severity.upper()}] {issue.description[:150]}.{fix}")

        return "\n".join(instructions)

    @staticmethod
    def is_passing(result: CritiqueResult) -> bool:
        """Convenience method to check if a CritiqueResult is a PASS."""
        return result.decision == CritiqueDecision.PASS
