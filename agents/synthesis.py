"""
agents/synthesis.py
-------------------
Evidence Synthesis Agent for the HermesBio pipeline.

Responsibility:
  Aggregate outputs from the three retrieval agents (Literature, Dataset, Code),
  apply both statistical pre-processing and LLM-powered reasoning, and produce
  a structured SynthesisResult containing:
    - Advantages          — consistent strengths across the literature
    - Disadvantages       — limitations and weaknesses
    - Common Findings     — methods / results appearing in ≥2 papers
    - Contradictions      — conflicting claims between papers
    - Research Gaps       — unanswered questions / under-explored directions
    - Key Datasets        — most-used / most-relevant datasets
    - Key Repos           — highest-value code repositories

Input:   List[Paper], List[Dataset], List[CodeRepo], ResearchQuestion
Output:  SynthesisResult (Pydantic model)

Pipeline:
  1. Statistical pre-processing
       - Count method frequency across papers
       - Aggregate reported accuracy ranges per method
       - Identify datasets mentioned in both papers and dataset list
  2. Build a rich LLM context payload from pre-processed data
  3. Call Hermes LLM to reason over the evidence
  4. Parse and validate LLM output into SynthesisResult
  5. Fallback: heuristic synthesis if LLM is unavailable
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import (
    CodeRepo,
    Dataset,
    EvidenceLevel,
    Finding,
    Paper,
    ResearchQuestion,
    SynthesisResult,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYNTHESIS_SYSTEM = """\
You are a senior biomedical research scientist performing a systematic evidence \
synthesis. You have been provided with structured data extracted from multiple \
peer-reviewed papers, public datasets, and open-source code repositories.

Your task is to synthesise this evidence into a structured JSON report.

Respond with ONLY a JSON object matching this exact schema:
{
  "advantages": [
    {
      "description": "<specific, evidence-backed advantage>",
      "evidence_level": "<HIGH|MEDIUM|LOW>",
      "supporting_paper_ids": ["<pmid1>", "<pmid2>"]
    }
  ],
  "disadvantages": [
    {
      "description": "<specific limitation or weakness>",
      "evidence_level": "<HIGH|MEDIUM|LOW>",
      "supporting_paper_ids": ["<pmid1>"]
    }
  ],
  "common_findings": [
    "<finding that appears across >=2 papers>"
  ],
  "contradictions": [
    "<conflicting claim or result between papers, cite PMIDs>"
  ],
  "research_gaps": [
    "<specific unanswered question or under-explored direction>"
  ],
  "key_datasets": ["<dataset name>"],
  "key_repos": ["<owner/repo>"]
}

## Synthesis rules:
- Be specific: cite methods, metrics, dataset names, PMID numbers.
- advantages and disadvantages: 3–6 entries each.
- common_findings: 4–8 entries of concrete, recurring observations.
- contradictions: identify genuine conflicts (e.g. different accuracy claims on same dataset).
- research_gaps: 4–6 concrete gaps — these drive the Experiment Design Agent.
- key_datasets: max 5, prioritise those used by multiple papers.
- key_repos: max 5, most relevant to the research question.
- Respond with ONLY valid JSON. No preamble, no explanation.
"""


# ---------------------------------------------------------------------------
# Statistical pre-processing helpers
# ---------------------------------------------------------------------------

class EvidencePreprocessor:
    """
    Extracts statistics from raw retrieval outputs before LLM synthesis.
    Keeps the LLM prompt concise and data-rich.
    """

    def __init__(
        self,
        papers:   List[Paper],
        datasets: List[Dataset],
        repos:    List[CodeRepo],
    ) -> None:
        self.papers   = papers
        self.datasets = datasets
        self.repos    = repos

    # ── Method frequency ───────────────────────────────────────────────────

    def method_frequency(self) -> List[Tuple[str, int]]:
        """Return (method_name, count) sorted by frequency descending."""
        counter: Counter = Counter()
        for p in self.papers:
            for m in p.methods:
                counter[m.strip()] += 1
        return counter.most_common(20)

    # ── Accuracy by method ─────────────────────────────────────────────────

    def accuracy_by_method(self) -> Dict[str, List[float]]:
        """Map method_name → list of reported accuracy values across papers."""
        acc_map: Dict[str, List[float]] = defaultdict(list)
        for p in self.papers:
            if p.reported_accuracy is not None:
                for m in p.methods:
                    acc_map[m.strip()].append(p.reported_accuracy)
        return dict(acc_map)

    # ── Dataset cross-reference ────────────────────────────────────────────

    def cross_referenced_datasets(self) -> List[str]:
        """Find dataset names mentioned in papers AND in the dataset list."""
        catalogue_names = {d.name.lower() for d in self.datasets}
        mentioned: Counter = Counter()
        for p in self.papers:
            for ds_name in p.datasets_used:
                if any(ds_name.lower() in cn or cn in ds_name.lower() for cn in catalogue_names):
                    mentioned[ds_name] += 1
        # Also count raw paper mentions
        for p in self.papers:
            for ds_name in p.datasets_used:
                mentioned[ds_name] += 1
        return [name for name, _ in mentioned.most_common(10)]

    # ── Evidence level distribution ────────────────────────────────────────

    def evidence_distribution(self) -> Dict[str, int]:
        """Count papers per evidence level."""
        dist: Counter = Counter()
        for p in self.papers:
            dist[p.evidence_level.value] += 1
        return dict(dist)

    # ── Top papers (for context) ───────────────────────────────────────────

    def top_papers_summary(self, n: int = 12) -> List[Dict[str, Any]]:
        """Return top-N papers as compact dicts for the LLM prompt."""
        top = sorted(self.papers, key=lambda p: p.citations, reverse=True)[:n]
        return [
            {
                "pmid":      p.pubmed_id or "N/A",
                "title":     p.title[:100],
                "year":      p.publication_year,
                "journal":   p.journal,
                "methods":   p.methods[:5],
                "dataset":   p.datasets_used[:3],
                "accuracy":  p.reported_accuracy,
                "metric":    p.reported_metric_name,
                "evidence":  p.evidence_level.value,
                "citations": p.citations,
            }
            for p in top
        ]

    # ── Full context payload ───────────────────────────────────────────────

    def build_context(self) -> Dict[str, Any]:
        """Build the complete pre-processed context for the LLM prompt."""
        acc_map = self.accuracy_by_method()
        acc_summary = {
            m: {
                "count":   len(vals),
                "min":     round(min(vals), 3),
                "max":     round(max(vals), 3),
                "mean":    round(sum(vals) / len(vals), 3),
            }
            for m, vals in acc_map.items()
            if vals
        }

        return {
            "paper_count":          len(self.papers),
            "dataset_count":        len(self.datasets),
            "repo_count":           len(self.repos),
            "evidence_distribution": self.evidence_distribution(),
            "method_frequency":     self.method_frequency()[:15],
            "accuracy_by_method":   acc_summary,
            "cross_ref_datasets":   self.cross_referenced_datasets(),
            "top_papers":           self.top_papers_summary(),
            "top_datasets":         [
                {"name": d.name, "source": d.source, "modality": d.modality,
                 "size_mb": d.size_mb, "license": d.license}
                for d in self.datasets[:6]
            ],
            "top_repos":            [
                {"repo": r.repo_name, "stars": r.stars, "license": r.license,
                 "relevance": r.relevance_score, "desc": (r.description or "")[:80]}
                for r in sorted(self.repos, key=lambda r: r.relevance_score, reverse=True)[:5]
            ],
        }


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_synthesis_prompt(
    rq: ResearchQuestion,
    context: Dict[str, Any],
) -> str:
    """Format the pre-processed context into a compact LLM prompt."""
    import json

    return (
        f"Research Question: {rq.question}\n"
        f"Domain: {rq.domain or 'biomedical'}\n\n"
        f"=== PRE-PROCESSED EVIDENCE SUMMARY ===\n"
        f"{json.dumps(context, indent=2)}\n\n"
        "Synthesise the above evidence into the required JSON format now."
    )


# ---------------------------------------------------------------------------
# Synthesis Agent
# ---------------------------------------------------------------------------

class SynthesisAgent(BaseAgent):
    """
    Synthesises evidence from Literature, Dataset, and Code agents.

    Usage:
        agent  = SynthesisAgent()
        result = await agent.run(
            papers=papers,
            datasets=datasets,
            repos=repos,
            research_question=rq,
        )
    """

    AGENT_NAME = "SynthesisAgent"

    def __init__(self, **kwargs: Any) -> None:
        # Higher token limit — synthesis needs room to reason
        kwargs.setdefault("temperature", 0.3)
        kwargs.setdefault("max_tokens",  4096)
        super().__init__(**kwargs)

    async def run(                                          # type: ignore[override]
        self,
        papers:            List[Paper],
        datasets:          List[Dataset],
        repos:             List[CodeRepo],
        research_question: ResearchQuestion,
        task:              Optional[ResearchTask] = None,
    ) -> SynthesisResult:
        """
        Synthesise evidence from all three retrieval agents.

        Args:
            papers:            Ranked papers from LiteratureAgent.
            datasets:          Ranked datasets from DatasetAgent.
            repos:             Ranked repos from CodeAgent.
            research_question: Original research question.
            task:              Optional SYNTHESISE ResearchTask (for logging).

        Returns:
            SynthesisResult with advantages, gaps, contradictions, etc.
        """
        label = task.title if task else research_question.question[:60]
        self._log_start(label)

        if not papers and not datasets and not repos:
            self.log.warning("No evidence provided — returning empty synthesis")
            return self._empty_result(research_question)

        # 1. Statistical pre-processing
        pre = EvidencePreprocessor(papers, datasets, repos)
        context = pre.build_context()

        self.log.info(
            "Synthesis context: %d papers, %d datasets, %d repos, "
            "%d unique methods",
            context["paper_count"],
            context["dataset_count"],
            context["repo_count"],
            len(context["method_frequency"]),
        )

        # 2. LLM synthesis
        try:
            raw = await self.call_llm_json([
                system_msg(_SYNTHESIS_SYSTEM),
                user_msg(_build_synthesis_prompt(research_question, context)),
            ])
            result = self._parse_result(raw, research_question, pre)

        except Exception as exc:
            self.log.error("LLM synthesis failed: %s — using heuristic fallback", exc)
            result = self._heuristic_synthesis(research_question, pre)

        self._log_done(
            f"advantages={len(result.advantages)}, "
            f"gaps={len(result.research_gaps)}, "
            f"contradictions={len(result.contradictions)}"
        )
        return result

    # ------------------------------------------------------------------
    # LLM output parsing
    # ------------------------------------------------------------------

    def _parse_result(
        self,
        raw: Dict[str, Any],
        rq: ResearchQuestion,
        pre: EvidencePreprocessor,
    ) -> SynthesisResult:
        """Convert raw LLM JSON dict into a validated SynthesisResult."""

        def parse_findings(items: List[Dict]) -> List[Finding]:
            findings = []
            for item in items:
                ev_raw = str(item.get("evidence_level", "medium")).upper()
                ev     = EvidenceLevel(ev_raw.lower()) if ev_raw in ("HIGH", "MEDIUM", "LOW") else EvidenceLevel.MEDIUM
                findings.append(Finding(
                    description            = str(item.get("description", "")),
                    evidence_level         = ev,
                    supporting_paper_ids   = item.get("supporting_paper_ids", []),
                ))
            return findings

        advantages     = parse_findings(raw.get("advantages",    []))
        disadvantages  = parse_findings(raw.get("disadvantages", []))
        common         = [str(f) for f in raw.get("common_findings", [])]
        contradictions = [str(c) for c in raw.get("contradictions",  [])]
        gaps           = [str(g) for g in raw.get("research_gaps",   [])]
        key_datasets   = raw.get("key_datasets", pre.cross_referenced_datasets()[:5])
        key_repos      = raw.get("key_repos",    [r.repo_name for r in pre.repos[:5]])

        return SynthesisResult(
            research_question_id = rq.id,
            advantages           = advantages,
            disadvantages        = disadvantages,
            common_findings      = common,
            contradictions       = contradictions,
            research_gaps        = gaps,
            key_datasets         = key_datasets,
            key_repos            = key_repos,
        )

    # ------------------------------------------------------------------
    # Heuristic fallback (no LLM required)
    # ------------------------------------------------------------------

    def _heuristic_synthesis(
        self,
        rq: ResearchQuestion,
        pre: EvidencePreprocessor,
    ) -> SynthesisResult:
        """
        Generate a heuristic SynthesisResult when the LLM is unavailable.

        Uses frequency analysis and accuracy statistics from the pre-processor.
        """
        self.log.info("Running heuristic synthesis (no LLM)")

        method_freq = pre.method_frequency()
        acc_map     = pre.accuracy_by_method()
        xref_ds     = pre.cross_referenced_datasets()

        # Advantages: top-3 most-cited methods with good accuracy
        advantages: List[Finding] = []
        for method, count in method_freq[:3]:
            accs   = acc_map.get(method, [])
            mean_a = sum(accs) / len(accs) if accs else None
            desc   = (
                f"{method} appears in {count} papers"
                + (f" with mean {rq.domain or ''} performance of {mean_a:.1%}." if mean_a else ".")
            )
            advantages.append(Finding(
                description  = desc,
                evidence_level = EvidenceLevel.MEDIUM,
            ))

        # Disadvantages: flag if any method has high variance or low accuracy
        disadvantages: List[Finding] = []
        for method, accs in list(acc_map.items())[:3]:
            if len(accs) >= 2:
                variance = max(accs) - min(accs)
                if variance > 0.1:
                    disadvantages.append(Finding(
                        description = (
                            f"{method} shows high performance variance "
                            f"({min(accs):.1%}–{max(accs):.1%}) across studies, "
                            "suggesting inconsistent generalisation."
                        ),
                        evidence_level = EvidenceLevel.MEDIUM,
                    ))

        if not disadvantages:
            disadvantages.append(Finding(
                description    = "Lack of standardised evaluation benchmarks across studies hinders direct comparison.",
                evidence_level = EvidenceLevel.MEDIUM,
            ))

        # Common findings: top methods
        common = [
            f"{m} is a frequently used method ({c} papers)" for m, c in method_freq[:5]
        ]
        if xref_ds:
            common.append(f"Most studies evaluate on: {', '.join(xref_ds[:3])}")

        # Contradictions
        contradictions: List[str] = []
        for method, accs in acc_map.items():
            if len(accs) >= 2 and (max(accs) - min(accs)) > 0.1:
                contradictions.append(
                    f"Conflicting results for {method}: "
                    f"reported accuracy ranges from {min(accs):.1%} to {max(accs):.1%} across papers."
                )

        # Research gaps (heuristic)
        research_gaps = [
            f"No direct head-to-head comparison of all {method_freq[0][0] if method_freq else 'existing'} variants on a common benchmark.",
            "Limited external validation across diverse patient populations and hospital systems.",
            "Lack of interpretability and clinical explainability for deep learning models in this domain.",
            "Few prospective or randomised studies validating model performance in real clinical settings.",
            f"Under-explored combination of {method_freq[0][0] if method_freq else 'deep learning'} with clinical domain knowledge.",
        ]

        return SynthesisResult(
            research_question_id = rq.id,
            advantages           = advantages or [Finding(
                description    = "Existing methods show promising performance in controlled settings.",
                evidence_level = EvidenceLevel.MEDIUM,
            )],
            disadvantages        = disadvantages,
            common_findings      = common,
            contradictions       = contradictions,
            research_gaps        = research_gaps,
            key_datasets         = xref_ds[:5] or [d.name for d in pre.datasets[:5]],
            key_repos            = [r.repo_name for r in pre.repos[:5]],
        )

    # ------------------------------------------------------------------
    # Empty result
    # ------------------------------------------------------------------

    def _empty_result(self, rq: ResearchQuestion) -> SynthesisResult:
        """Return a minimal SynthesisResult when no evidence was provided."""
        return SynthesisResult(
            research_question_id = rq.id,
            advantages           = [],
            disadvantages        = [],
            common_findings      = [],
            contradictions       = [],
            research_gaps        = [
                "Insufficient evidence retrieved — additional literature search required.",
                "No datasets found for this domain — manual dataset curation needed.",
            ],
            key_datasets = [],
            key_repos    = [],
        )
