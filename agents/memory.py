"""
agents/memory.py
----------------
Memory Agent for the HermesBio pipeline.

Responsibility:
  Persist and retrieve research context across pipeline runs using Qdrant
  as a vector store. Enables the system to:
    - Avoid re-reading papers it has already processed
    - Surface relevant past experiments when similar questions are asked
    - Track user research interests over time
    - Provide rich contextual priming to downstream agents

Qdrant Collections managed:
  ┌─────────────────────────┬──────────────────────────────────────────────┐
  │ Collection              │ Stores                                       │
  ├─────────────────────────┼──────────────────────────────────────────────┤
  │ hermesbio_papers        │ Paper objects (abstract + metadata)          │
  │ hermesbio_experiments   │ ExperimentPlan summaries                     │
  │ hermesbio_interests     │ User interest / research question profiles   │
  │ hermesbio_findings      │ Key synthesis findings and research gaps     │
  └─────────────────────────┴──────────────────────────────────────────────┘

Embedding model:
  sentence-transformers/all-MiniLM-L6-v2 (384-dim, already in requirements.txt)
  Lazy-loaded on first use.

Fallback behaviour:
  If Qdrant is unreachable (e.g. Docker container not running), all store
  operations are silently skipped and retrieve_context returns an empty
  MemoryContext — the pipeline continues without memory.

Public API:
  agent = MemoryAgent()

  # Store operations (called by Supervisor after each stage)
  await agent.store_papers(papers, research_question_id)
  await agent.store_experiment(plan, research_question)
  await agent.store_user_interest(research_question)
  await agent.store_findings(synthesis, research_question)

  # Retrieval (called by Supervisor before report generation)
  context = await agent.retrieve_context(query, research_question_id)
  context = await agent.run(query=query, research_question_id=rq_id)
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

QDRANT_URL         = os.getenv("QDRANT_URL",    "http://localhost:6333")
QDRANT_API_KEY     = os.getenv("QDRANT_API_KEY", None)   # for Qdrant Cloud
EMBEDDING_MODEL    = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
VECTOR_DIM         = 384    # all-MiniLM-L6-v2 output dimension
TOP_K_DEFAULT      = 5      # default number of results to retrieve
SCORE_THRESHOLD    = 0.55   # minimum cosine similarity to return a result

# Collection names
_COL_PAPERS      = "hermesbio_papers"
_COL_EXPERIMENTS = "hermesbio_experiments"
_COL_INTERESTS   = "hermesbio_interests"
_COL_FINDINGS    = "hermesbio_findings"

ALL_COLLECTIONS = [_COL_PAPERS, _COL_EXPERIMENTS, _COL_INTERESTS, _COL_FINDINGS]

# ---------------------------------------------------------------------------
# Lazy imports (heavy deps — only loaded when Qdrant is available)
# ---------------------------------------------------------------------------

_qdrant_client  = None
_embedder       = None
_qdrant_ok      = None   # None = not yet checked; True/False after first check


def _get_qdrant():
    """Lazily create and cache the Qdrant client. Returns None if unreachable."""
    global _qdrant_client, _qdrant_ok

    if _qdrant_ok is False:
        return None
    if _qdrant_client is not None:
        return _qdrant_client

    try:
        from qdrant_client import QdrantClient
        kwargs: Dict[str, Any] = {"url": QDRANT_URL, "timeout": 5}
        if QDRANT_API_KEY:
            kwargs["api_key"] = QDRANT_API_KEY
        client = QdrantClient(**kwargs)
        client.get_collections()   # connectivity check
        _qdrant_client = client
        _qdrant_ok     = True
        logger.info("Qdrant connected: %s", QDRANT_URL)
    except Exception as exc:
        _qdrant_ok = False
        logger.warning("Qdrant unavailable (%s) — memory disabled.", exc)
        return None

    return _qdrant_client


def _get_embedder():
    """Lazily load the sentence-transformers model. Returns None if unavailable."""
    global _embedder
    if _embedder is not None:
        return _embedder
    try:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded: %s", EMBEDDING_MODEL)
    except Exception as exc:
        logger.warning("Embedding model unavailable: %s", exc)
        return None
    return _embedder


def _embed(text: str) -> Optional[List[float]]:
    """Embed a string using the sentence-transformers model."""
    embedder = _get_embedder()
    if embedder is None:
        return None
    try:
        vec = embedder.encode(text, normalize_embeddings=True)
        return vec.tolist()
    except Exception as exc:
        logger.error("Embedding failed: %s", exc)
        return None


def _content_hash(text: str) -> str:
    """Deterministic UUID-compatible ID from text content (for deduplication)."""
    digest = hashlib.sha256(text.encode()).hexdigest()
    return str(UUID(digest[:32]))


# ---------------------------------------------------------------------------
# Collection bootstrap
# ---------------------------------------------------------------------------

def ensure_collections() -> bool:
    """
    Create all required Qdrant collections if they do not already exist.

    Returns:
        True if Qdrant is reachable and collections are ready, False otherwise.
    """
    client = _get_qdrant()
    if client is None:
        return False

    try:
        from qdrant_client.models import Distance, VectorParams

        existing = {c.name for c in client.get_collections().collections}

        for name in ALL_COLLECTIONS:
            if name not in existing:
                client.create_collection(
                    collection_name = name,
                    vectors_config  = VectorParams(
                        size     = VECTOR_DIM,
                        distance = Distance.COSINE,
                    ),
                )
                logger.info("Created Qdrant collection: %s", name)
            else:
                logger.debug("Qdrant collection already exists: %s", name)

        return True

    except Exception as exc:
        logger.error("Failed to ensure Qdrant collections: %s", exc)
        return False


# ---------------------------------------------------------------------------
# Qdrant upsert / search helpers
# ---------------------------------------------------------------------------

def _upsert_point(
    collection: str,
    point_id:   str,
    vector:     List[float],
    payload:    Dict[str, Any],
) -> bool:
    """Upsert a single point into a Qdrant collection. Returns True on success."""
    client = _get_qdrant()
    if client is None:
        return False
    try:
        from qdrant_client.models import PointStruct
        client.upsert(
            collection_name = collection,
            points          = [PointStruct(id=point_id, vector=vector, payload=payload)],
        )
        return True
    except Exception as exc:
        logger.error("Qdrant upsert failed (%s): %s", collection, exc)
        return False


def _search_points(
    collection: str,
    vector:     List[float],
    top_k:      int,
    score_threshold: float,
    filter_payload: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Search a Qdrant collection by vector similarity.

    Returns:
        List of result dicts: {"id", "score", "payload"}
    """
    client = _get_qdrant()
    if client is None:
        return []
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filter_payload:
            must = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filter_payload.items()
            ]
            qdrant_filter = Filter(must=must)

        response = client.query_points(
            collection_name = collection,
            query           = vector,
            limit           = top_k,
            score_threshold = score_threshold,
            query_filter    = qdrant_filter,
            with_payload    = True,
        )
        return [
            {"id": str(r.id), "score": r.score, "payload": r.payload}
            for r in response.points
        ]
    except Exception as exc:
        logger.error("Qdrant search failed (%s): %s", collection, exc)
        return []


# ---------------------------------------------------------------------------
# Memory Agent
# ---------------------------------------------------------------------------

# Imports used inside the class (imported here to avoid circular imports)
from models.schemas import (
    ExperimentPlan,
    MemoryContext,
    MemoryEntry,
    Paper,
    ResearchQuestion,
    SynthesisResult,
)
from agents.base import BaseAgent
from agents.planner import ResearchTask


class MemoryAgent(BaseAgent):
    """
    Vector memory agent backed by Qdrant.

    Stores and retrieves research artefacts using dense embeddings.
    Gracefully degrades to a no-op when Qdrant is offline.

    Usage:
        agent = MemoryAgent()

        # Store
        await agent.store_papers(papers, rq.id)
        await agent.store_experiment(plan, rq)
        await agent.store_user_interest(rq)
        await agent.store_findings(synthesis, rq)

        # Retrieve
        context = await agent.run(query=rq.question, research_question_id=rq.id)
    """

    AGENT_NAME = "MemoryAgent"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.1)
        kwargs.setdefault("max_tokens",  512)
        super().__init__(**kwargs)
        self._collections_ready: Optional[bool] = None

    def _ensure_ready(self) -> bool:
        """Ensure Qdrant collections exist. Cached after first call."""
        if self._collections_ready is None:
            self._collections_ready = ensure_collections()
        return bool(self._collections_ready)

    # =========================================================================
    # Public run() — main entry point for the Supervisor
    # =========================================================================

    async def run(                              # type: ignore[override]
        self,
        query:                str,
        research_question_id: UUID,
        top_k:                int   = TOP_K_DEFAULT,
        score_threshold:      float = SCORE_THRESHOLD,
        task:                 Optional[ResearchTask] = None,
    ) -> MemoryContext:
        """
        Retrieve relevant memories for the given query.

        Args:
            query:                Free-text query (e.g. the research question).
            research_question_id: UUID of the current research job.
            top_k:                Max results to return.
            score_threshold:      Minimum similarity score (0.0–1.0).
            task:                 Optional ResearchTask for logging.

        Returns:
            MemoryContext with a list of relevant MemoryEntry objects.
        """
        self._log_start(f"Retrieving context for: {query[:60]}")
        context = await self.retrieve_context(
            query                = query,
            research_question_id = research_question_id,
            top_k                = top_k,
            score_threshold      = score_threshold,
        )
        self._log_done(f"Retrieved {context.total_hits} memory entries")
        return context

    # =========================================================================
    # Retrieval
    # =========================================================================

    async def retrieve_context(
        self,
        query:                str,
        research_question_id: UUID,
        top_k:                int   = TOP_K_DEFAULT,
        score_threshold:      float = SCORE_THRESHOLD,
        collections:          Optional[List[str]] = None,
    ) -> MemoryContext:
        """
        Search across all (or specified) collections and return a MemoryContext.

        Args:
            query:                Free-text query string.
            research_question_id: UUID of the current research job.
            top_k:                Max results per collection.
            score_threshold:      Minimum similarity score.
            collections:          Optional list of collection names to search.
                                  Defaults to all four collections.

        Returns:
            MemoryContext with deduplicated, score-sorted MemoryEntry objects.
        """
        if not self._ensure_ready():
            return self._empty_context(query, research_question_id)

        vec = await asyncio.get_event_loop().run_in_executor(None, _embed, query)
        if vec is None:
            return self._empty_context(query, research_question_id)

        search_cols = collections or ALL_COLLECTIONS
        all_entries: List[Dict[str, Any]] = []

        # Search each collection in parallel
        search_tasks = [
            asyncio.get_event_loop().run_in_executor(
                None,
                _search_points,
                col, vec, top_k, score_threshold, None,
            )
            for col in search_cols
        ]
        results = await asyncio.gather(*search_tasks)

        for col, hits in zip(search_cols, results):
            for hit in hits:
                hit["_collection"] = col
                all_entries.append(hit)

        # Sort by score, deduplicate by point ID
        all_entries.sort(key=lambda x: x["score"], reverse=True)
        seen_ids: set[str] = set()
        entries: List[MemoryEntry] = []

        for hit in all_entries:
            pid = hit["id"]
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            payload = hit.get("payload", {})
            entries.append(MemoryEntry(
                entry_id        = UUID(pid) if len(pid) == 36 else uuid4(),
                entry_type      = payload.get("entry_type", hit["_collection"]),
                content         = payload.get("content",    ""),
                metadata        = {
                    k: v for k, v in payload.items()
                    if k not in ("content", "entry_type")
                },
                embedding_model = EMBEDDING_MODEL,
                stored_at       = datetime.fromisoformat(payload["stored_at"])
                    if "stored_at" in payload else datetime.utcnow(),
            ))

        return MemoryContext(
            research_question_id    = research_question_id,
            query_text              = query,
            retrieved_entries       = entries[:top_k],
            total_hits              = len(entries),
            retrieval_score_threshold = score_threshold,
        )

    # =========================================================================
    # Store: Papers
    # =========================================================================

    async def store_papers(
        self,
        papers:               List[Paper],
        research_question_id: UUID,
    ) -> int:
        """
        Embed and store a list of papers in the hermesbio_papers collection.

        Each paper is stored with its abstract as the embedding text.
        Deduplication is by content hash of (PMID + title).

        Args:
            papers:               List of Paper objects from LiteratureAgent.
            research_question_id: UUID to tag entries with their source job.

        Returns:
            Number of papers successfully stored.
        """
        if not self._ensure_ready():
            return 0

        stored = 0
        for paper in papers:
            embed_text = f"{paper.title}. {paper.abstract or ''}".strip()
            if not embed_text:
                continue

            point_id = _content_hash(f"{paper.pubmed_id or ''}{paper.title}")

            payload: Dict[str, Any] = {
                "entry_type":             "paper",
                "content":                embed_text[:1000],
                "pmid":                   paper.pubmed_id or "",
                "doi":                    paper.doi or "",
                "title":                  paper.title,
                "authors":                [a.name for a in paper.authors[:5]],
                "journal":                paper.journal or "",
                "year":                   paper.publication_year,
                "methods":                paper.methods[:8],
                "datasets_used":          paper.datasets_used[:5],
                "reported_accuracy":      paper.reported_accuracy,
                "reported_metric_name":   paper.reported_metric_name,
                "evidence_level":         paper.evidence_level.value,
                "citations":              paper.citations,
                "research_question_id":   str(research_question_id),
                "stored_at":              datetime.utcnow().isoformat(),
            }

            vec = await asyncio.get_event_loop().run_in_executor(
                None, _embed, embed_text
            )
            if vec is None:
                continue

            if _upsert_point(_COL_PAPERS, point_id, vec, payload):
                stored += 1

        self.log.info("Stored %d/%d papers in Qdrant", stored, len(papers))
        return stored

    # =========================================================================
    # Store: Experiment Plan
    # =========================================================================

    async def store_experiment(
        self,
        plan:              ExperimentPlan,
        research_question: ResearchQuestion,
    ) -> bool:
        """
        Store an ExperimentPlan summary in the hermesbio_experiments collection.

        The embedding text combines the objective, model, dataset, and key metrics
        to allow future retrieval by similar research objectives.

        Args:
            plan:              ExperimentPlan from ExperimentAgent.
            research_question: The ResearchQuestion that produced this plan.

        Returns:
            True if stored successfully, False otherwise.
        """
        if not self._ensure_ready():
            return False

        embed_text = (
            f"Experiment: {plan.objective}. "
            f"Model: {plan.model_architecture}. "
            f"Dataset: {plan.proposed_dataset}. "
            f"Metrics: {', '.join(plan.evaluation_metrics)}."
        )

        point_id = _content_hash(str(plan.research_question_id) + plan.objective)

        payload: Dict[str, Any] = {
            "entry_type":             "experiment",
            "content":                embed_text[:1000],
            "objective":              plan.objective[:500],
            "model_architecture":     plan.model_architecture,
            "proposed_dataset":       plan.proposed_dataset,
            "loss_function":          plan.loss_function,
            "optimizer":              plan.optimizer,
            "learning_rate":          plan.learning_rate,
            "batch_size":             plan.batch_size,
            "epochs":                 plan.epochs,
            "evaluation_metrics":     plan.evaluation_metrics,
            "baseline_comparisons":   plan.baseline_comparisons,
            "hardware_requirements":  plan.hardware_requirements or "",
            "expected_outcome":       (plan.expected_outcome or "")[:300],
            "domain":                 research_question.domain or "",
            "research_question":      research_question.question[:300],
            "research_question_id":   str(research_question.id),
            "timeline_weeks":         len(plan.timeline),
            "stored_at":              datetime.utcnow().isoformat(),
        }

        vec = await asyncio.get_event_loop().run_in_executor(
            None, _embed, embed_text
        )
        if vec is None:
            return False

        ok = _upsert_point(_COL_EXPERIMENTS, point_id, vec, payload)
        self.log.info("Experiment plan stored in Qdrant: %s", ok)
        return ok

    # =========================================================================
    # Store: User Interest / Research Question
    # =========================================================================

    async def store_user_interest(
        self,
        research_question: ResearchQuestion,
    ) -> bool:
        """
        Store the research question as a user interest profile in Qdrant.

        Enables future queries like "what has this user researched before?"

        Args:
            research_question: The ResearchQuestion to store.

        Returns:
            True if stored successfully, False otherwise.
        """
        if not self._ensure_ready():
            return False

        embed_text = (
            f"{research_question.question} "
            f"Domain: {research_question.domain or ''}. "
            f"Keywords: {', '.join(research_question.keywords)}."
        )

        point_id = _content_hash(str(research_question.id))

        payload: Dict[str, Any] = {
            "entry_type":           "user_interest",
            "content":              embed_text[:500],
            "question":             research_question.question,
            "domain":               research_question.domain or "",
            "keywords":             research_question.keywords,
            "max_papers":           research_question.max_papers,
            "research_question_id": str(research_question.id),
            "created_at":           research_question.created_at.isoformat(),
            "stored_at":            datetime.utcnow().isoformat(),
        }

        vec = await asyncio.get_event_loop().run_in_executor(
            None, _embed, embed_text
        )
        if vec is None:
            return False

        ok = _upsert_point(_COL_INTERESTS, point_id, vec, payload)
        self.log.info("User interest stored in Qdrant: %s", ok)
        return ok

    # =========================================================================
    # Store: Synthesis Findings
    # =========================================================================

    async def store_findings(
        self,
        synthesis:         SynthesisResult,
        research_question: ResearchQuestion,
    ) -> int:
        """
        Store individual research gaps and key findings from a SynthesisResult.

        Each gap and each advantage/common finding is stored as a separate
        vector point, enabling fine-grained semantic retrieval.

        Args:
            synthesis:         SynthesisResult from SynthesisAgent.
            research_question: The ResearchQuestion that produced this synthesis.

        Returns:
            Number of finding entries stored.
        """
        if not self._ensure_ready():
            return 0

        stored    = 0
        rq_id_str = str(research_question.id)

        # Store each research gap
        for i, gap in enumerate(synthesis.research_gaps):
            embed_text = f"Research gap: {gap}"
            point_id   = _content_hash(f"{rq_id_str}_gap_{i}_{gap[:50]}")
            payload: Dict[str, Any] = {
                "entry_type":           "finding",
                "content":              embed_text[:500],
                "finding_subtype":      "research_gap",
                "gap_index":            i,
                "research_question_id": rq_id_str,
                "domain":               research_question.domain or "",
                "stored_at":            datetime.utcnow().isoformat(),
            }
            vec = await asyncio.get_event_loop().run_in_executor(
                None, _embed, embed_text
            )
            if vec and _upsert_point(_COL_FINDINGS, point_id, vec, payload):
                stored += 1

        # Store common findings
        for i, finding in enumerate(synthesis.common_findings[:6]):
            embed_text = f"Common finding: {finding}"
            point_id   = _content_hash(f"{rq_id_str}_finding_{i}_{finding[:50]}")
            payload = {
                "entry_type":           "finding",
                "content":              embed_text[:500],
                "finding_subtype":      "common_finding",
                "research_question_id": rq_id_str,
                "domain":               research_question.domain or "",
                "stored_at":            datetime.utcnow().isoformat(),
            }
            vec = await asyncio.get_event_loop().run_in_executor(
                None, _embed, embed_text
            )
            if vec and _upsert_point(_COL_FINDINGS, point_id, vec, payload):
                stored += 1

        # Store advantages
        for i, adv in enumerate(synthesis.advantages[:5]):
            embed_text = f"Evidence advantage: {adv.description}"
            point_id   = _content_hash(f"{rq_id_str}_adv_{i}_{adv.description[:50]}")
            payload = {
                "entry_type":           "finding",
                "content":              embed_text[:500],
                "finding_subtype":      "advantage",
                "evidence_level":       adv.evidence_level.value,
                "research_question_id": rq_id_str,
                "domain":               research_question.domain or "",
                "stored_at":            datetime.utcnow().isoformat(),
            }
            vec = await asyncio.get_event_loop().run_in_executor(
                None, _embed, embed_text
            )
            if vec and _upsert_point(_COL_FINDINGS, point_id, vec, payload):
                stored += 1

        self.log.info("Stored %d finding entries in Qdrant", stored)
        return stored

    # =========================================================================
    # Convenience: store all pipeline outputs in one call
    # =========================================================================

    async def store_pipeline_outputs(
        self,
        research_question: ResearchQuestion,
        papers:            List[Paper],
        synthesis:         SynthesisResult,
        plan:              ExperimentPlan,
    ) -> Dict[str, int]:
        """
        Store all pipeline outputs atomically.
        Called by the Supervisor after a successful Critic PASS.

        Returns:
            Dict with counts: {"papers": N, "experiments": 1/0, "interests": 1/0, "findings": N}
        """
        self._log_start("Storing complete pipeline outputs")

        papers_stored, exp_stored, interest_stored, findings_stored = await asyncio.gather(
            self.store_papers(papers, research_question.id),
            self.store_experiment(plan, research_question),
            self.store_user_interest(research_question),
            self.store_findings(synthesis, research_question),
        )

        summary = {
            "papers":      papers_stored,
            "experiments": int(exp_stored),
            "interests":   int(interest_stored),
            "findings":    findings_stored,
        }

        self._log_done(f"Pipeline outputs stored: {summary}")
        return summary

    # =========================================================================
    # Admin / utility
    # =========================================================================

    def get_collection_stats(self) -> Dict[str, Any]:
        """
        Return point counts and vector config for all managed collections.

        Returns:
            Dict mapping collection name → {"points": N, "status": str}
            Returns empty dict if Qdrant is offline.
        """
        client = _get_qdrant()
        if client is None:
            return {}

        stats: Dict[str, Any] = {}
        for name in ALL_COLLECTIONS:
            try:
                info = client.get_collection(name)
                stats[name] = {
                    "points":    info.points_count,
                    "status":    info.status,
                    "vector_dim": VECTOR_DIM,
                }
            except Exception as exc:
                stats[name] = {"error": str(exc)}
        return stats

    def delete_job_memories(self, research_question_id: UUID) -> Dict[str, int]:
        """
        Delete all memory entries associated with a specific research job.

        Useful for restarting a job cleanly without stale memories.

        Args:
            research_question_id: UUID of the research job to purge.

        Returns:
            Dict mapping collection name → number of points deleted.
        """
        client = _get_qdrant()
        if client is None:
            return {}

        deleted: Dict[str, int] = {}
        rq_id_str = str(research_question_id)

        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            for col in ALL_COLLECTIONS:
                result = client.delete(
                    collection_name = col,
                    points_selector = Filter(must=[
                        FieldCondition(
                            key   = "research_question_id",
                            match = MatchValue(value=rq_id_str),
                        )
                    ]),
                )
                deleted[col] = getattr(result, "deleted_count", -1)
        except Exception as exc:
            logger.error("Failed to delete job memories: %s", exc)

        return deleted

    # =========================================================================
    # Private helpers
    # =========================================================================

    @staticmethod
    def _empty_context(
        query: str,
        research_question_id: UUID,
    ) -> MemoryContext:
        """Return an empty MemoryContext when Qdrant is offline or embedding fails."""
        return MemoryContext(
            research_question_id      = research_question_id,
            query_text                = query,
            retrieved_entries         = [],
            total_hits                = 0,
            retrieval_score_threshold = SCORE_THRESHOLD,
        )
