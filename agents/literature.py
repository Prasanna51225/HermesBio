"""
agents/literature.py
--------------------
Literature Retrieval Agent for the HermesBio pipeline.

Responsibility:
  Given a ResearchTask (type=SEARCH_LITERATURE), search PubMed for relevant
  papers, optionally fetch and parse their full-text PDFs, rank them by
  evidence quality, and return a rich list of Paper objects.

Input:   ResearchTask  (task_type=SEARCH_LITERATURE)
         ResearchQuestion (for context: domain, max_papers, keywords)
Output:  List[Paper]  — ranked, deduplicated, with methods + accuracy extracted

Pipeline:
  1. Build an optimised PubMed query from task search_terms + domain
  2. Call tools/pubmed.py → raw Paper objects
  3. Use Hermes LLM to enrich each paper:
       - Extract methods/model names from abstract
       - Identify the primary reported metric and value
       - Estimate evidence level (HIGH / MEDIUM / LOW)
  4. Deduplicate by DOI / PMID
  5. Rank by: evidence_level > citations > reported_accuracy
  6. Return top-N papers
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent, system_msg, user_msg
from models.schemas import EvidenceLevel, Paper, ResearchQuestion
from agents.planner import ResearchTask
from tools.pubmed import search_pubmed

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Enrichment prompt
# ---------------------------------------------------------------------------

_ENRICH_SYSTEM = """\
You are a biomedical research analyst. Given a paper's title and abstract, \
extract structured metadata.

Respond with ONLY a JSON object with these fields:
{
  "methods": ["method1", "method2", ...],
  "reported_accuracy": <float 0.0-1.0 or null>,
  "reported_metric_name": "<metric name or null>",
  "evidence_level": "<HIGH | MEDIUM | LOW>",
  "datasets_used": ["dataset1", ...]
}

Rules:
- methods: ML models, algorithms, or clinical techniques used (max 8)
- reported_accuracy: the PRIMARY numeric result (convert % to 0-1; null if none)
- reported_metric_name: AUC-ROC, F1, Accuracy, Sensitivity, RMSE, etc.
- evidence_level:
    HIGH   = RCT, large-scale study, systematic review, or >200 citations
    MEDIUM = Cohort study, benchmark comparison, or 50-200 citations
    LOW    = Case report, small pilot, opinion, or <50 citations
- datasets_used: named datasets only (e.g. "PhysioNet 2017", "MIMIC-III")
- Respond with ONLY valid JSON. No explanation.
"""


def _enrich_prompt(paper: Paper) -> str:
    abstract = paper.abstract or "No abstract available."
    return (
        f"Title: {paper.title}\n"
        f"Journal: {paper.journal or 'Unknown'}\n"
        f"Year: {paper.publication_year or 'Unknown'}\n"
        f"Citations: {paper.citations}\n\n"
        f"Abstract:\n{abstract[:1500]}"
    )


# ---------------------------------------------------------------------------
# Literature Agent
# ---------------------------------------------------------------------------

class LiteratureAgent(BaseAgent):
    """
    Retrieves, enriches, and ranks biomedical papers from PubMed.

    Usage:
        agent  = LiteratureAgent()
        papers = await agent.run(task=task, research_question=rq)
    """

    AGENT_NAME = "LiteratureAgent"

    # How many papers to enrich via LLM (top-N by citation count first)
    ENRICH_LIMIT = 15
    # Concurrent LLM enrichment calls
    CONCURRENCY  = 4

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.1)  # deterministic extraction
        kwargs.setdefault("max_tokens",  512)
        super().__init__(**kwargs)

    async def run(                                          # type: ignore[override]
        self,
        task: ResearchTask,
        research_question: ResearchQuestion,
    ) -> List[Paper]:
        """
        Execute the literature retrieval pipeline.

        Args:
            task:              The SEARCH_LITERATURE ResearchTask from the Planner.
            research_question: Full ResearchQuestion for domain/max_papers context.

        Returns:
            Ranked list of Paper objects, each enriched with extracted methods,
            accuracy, metric name, evidence level, and datasets used.
        """
        self._log_start(task.title)

        # 1. Build PubMed query
        query = self._build_query(task, research_question)
        self.log.info("PubMed query: %s", query)

        # 2. Fetch papers from PubMed
        papers = search_pubmed(
            query       = query,
            max_results = research_question.max_papers,
        )
        self.log.info("PubMed returned %d papers", len(papers))

        if not papers:
            self.log.warning("No papers found — returning empty list")
            return []

        # 3. Deduplicate
        papers = self._deduplicate(papers)

        # 4. LLM enrichment (top-N by citations)
        to_enrich = sorted(papers, key=lambda p: p.citations, reverse=True)
        to_enrich = to_enrich[: self.ENRICH_LIMIT]
        enriched  = await self._enrich_batch(to_enrich)

        # Merge enriched back; papers beyond ENRICH_LIMIT keep their raw data
        enriched_ids = {p.pubmed_id for p in enriched}
        full_list    = enriched + [
            p for p in papers if p.pubmed_id not in enriched_ids
        ]

        # 5. Rank
        ranked = self._rank(full_list)

        self._log_done(
            f"Returning {len(ranked)} papers "
            f"(enriched={len(enriched)}, raw={len(full_list) - len(enriched)})"
        )
        return ranked

    # ------------------------------------------------------------------
    # Query construction
    # ------------------------------------------------------------------

    def _build_query(
        self,
        task: ResearchTask,
        rq: ResearchQuestion,
    ) -> str:
        """
        Build a PubMed-compatible boolean search query.

        Uses OR within concept groups and limits to 2-3 core concepts to
        avoid over-restrictive queries that return 0 results.

        Example output:
            ("cancer"[Title/Abstract] OR "neoplasms"[MeSH Terms])
            AND ("deep learning"[Title/Abstract] OR "machine learning"[Title/Abstract])
        """
        terms = task.search_terms or rq.keywords or rq.question.split()[:6]

        # Concept group 1: first 2 terms OR'd together (primary concept)
        group1_terms = terms[:2]
        group1 = " OR ".join(f'"{t}"[Title/Abstract]' for t in group1_terms)
        primary = f"({group1})"

        # Concept group 2: next 1-2 terms OR'd together (secondary concept)
        group2_terms = terms[2:4]
        if group2_terms:
            group2 = " OR ".join(f'"{t}"[Title/Abstract]' for t in group2_terms)
            primary = f"{primary} AND ({group2})"

        # Add domain filter if provided and not already in terms
        if rq.domain and rq.domain.lower() not in " ".join(terms[:4]).lower():
            primary = f"({primary}) AND {rq.domain}[MeSH Terms]"

        # Prefer recent papers (last 10 years) and human subjects
        filters = 'AND ("2014"[PDAT]:"3000"[PDAT]) AND humans[MeSH Terms]'

        return f"({primary}) {filters}"

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _deduplicate(self, papers: List[Paper]) -> List[Paper]:
        """Remove duplicate papers by DOI first, then by PMID."""
        seen_doi:  set[str] = set()
        seen_pmid: set[str] = set()
        unique: List[Paper] = []

        for p in papers:
            if p.doi and p.doi in seen_doi:
                continue
            if p.pubmed_id and p.pubmed_id in seen_pmid:
                continue
            if p.doi:
                seen_doi.add(p.doi)
            if p.pubmed_id:
                seen_pmid.add(p.pubmed_id)
            unique.append(p)

        removed = len(papers) - len(unique)
        if removed:
            self.log.debug("Deduplicated %d duplicate papers", removed)
        return unique

    # ------------------------------------------------------------------
    # LLM enrichment
    # ------------------------------------------------------------------

    async def _enrich_batch(self, papers: List[Paper]) -> List[Paper]:
        """Enrich a batch of papers concurrently (rate-limited by semaphore)."""
        sem = asyncio.Semaphore(self.CONCURRENCY)
        tasks = [self._enrich_one(p, sem) for p in papers]
        return list(await asyncio.gather(*tasks))

    async def _enrich_one(
        self,
        paper: Paper,
        sem: asyncio.Semaphore,
    ) -> Paper:
        """Use LLM to extract methods, accuracy, and evidence level from abstract."""
        async with sem:
            try:
                data = await self.call_llm_json([
                    system_msg(_ENRICH_SYSTEM),
                    user_msg(_enrich_prompt(paper)),
                ])
                return self._apply_enrichment(paper, data)
            except Exception as exc:
                self.log.warning(
                    "Enrichment failed for PMID=%s: %s — using raw data",
                    paper.pubmed_id, exc,
                )
                return paper

    def _apply_enrichment(self, paper: Paper, data: Dict[str, Any]) -> Paper:
        """Merge LLM-extracted fields into the Paper object (non-destructively)."""
        # Only override if the LLM provided richer data
        if data.get("methods"):
            paper.methods = data["methods"][:8]

        if data.get("datasets_used"):
            paper.datasets_used = data["datasets_used"]

        raw_acc = data.get("reported_accuracy")
        if raw_acc is not None:
            try:
                acc = float(raw_acc)
                if 0.0 <= acc <= 1.0:
                    paper.reported_accuracy = acc
            except (TypeError, ValueError):
                pass

        if data.get("reported_metric_name"):
            paper.reported_metric_name = data["reported_metric_name"]

        ev_raw = data.get("evidence_level", "").upper()
        if ev_raw in ("HIGH", "MEDIUM", "LOW"):
            paper.evidence_level = EvidenceLevel(ev_raw.lower())

        return paper

    # ------------------------------------------------------------------
    # Ranking
    # ------------------------------------------------------------------

    _EVIDENCE_WEIGHT = {
        EvidenceLevel.HIGH:   3,
        EvidenceLevel.MEDIUM: 2,
        EvidenceLevel.LOW:    1,
    }

    def _rank(self, papers: List[Paper]) -> List[Paper]:
        """
        Rank papers by a composite score:
          score = (evidence_weight * 0.4)
                + (normalised_citations * 0.35)
                + (reported_accuracy * 0.25)
        """
        max_citations = max((p.citations for p in papers), default=1) or 1

        def score(p: Paper) -> float:
            ev     = self._EVIDENCE_WEIGHT.get(p.evidence_level, 1) / 3.0
            cit    = p.citations / max_citations
            acc    = (p.reported_accuracy or 0.0)
            return 0.40 * ev + 0.35 * cit + 0.25 * acc

        return sorted(papers, key=score, reverse=True)
