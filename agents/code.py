"""
agents/code.py
--------------
Code Repository Discovery Agent for the HermesBio pipeline.

Responsibility:
  Given a ResearchTask (type=FIND_CODE), search GitHub for open-source
  implementations relevant to the research question. Rank repositories by
  a composite score combining GitHub popularity signals, license
  permissiveness, code quality indicators, and LLM-assessed relevance.

Input:   ResearchTask  (task_type=FIND_CODE)
         ResearchQuestion (for context)
Output:  List[CodeRepo] — ranked repositories with relevance scores

Pipeline:
  1. Build optimised GitHub search queries from task search_terms
  2. Call tools/github.py → raw CodeRepo objects
  3. Use LLM to assess each repo's actual relevance to the research question
  4. Re-rank by composite score:
       GitHub score (stars/forks/recency) × LLM relevance × license weight
  5. Return top-N repos
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import CodeRepo, ResearchQuestion
from tools.github import search_github_repos

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# License permissiveness weights
# (higher = more open / easier to use in research)
# ---------------------------------------------------------------------------

_LICENSE_WEIGHTS: Dict[str, float] = {
    "MIT":          1.0,
    "Apache-2.0":   1.0,
    "BSD-2-Clause": 0.95,
    "BSD-3-Clause": 0.95,
    "ISC":          0.90,
    "CC-BY-4.0":    0.85,
    "GPL-2.0":      0.70,
    "GPL-3.0":      0.70,
    "LGPL-2.1":     0.75,
    "LGPL-3.0":     0.75,
    "AGPL-3.0":     0.55,
    "CC-BY-NC-4.0": 0.40,   # non-commercial restriction
    "NOASSERTION":  0.30,   # no license found
}

_DEFAULT_LICENSE_WEIGHT = 0.30   # unknown / proprietary


# ---------------------------------------------------------------------------
# LLM relevance assessment prompt
# ---------------------------------------------------------------------------

_ASSESS_SYSTEM = """\
You are a biomedical software engineer. Assess the relevance of GitHub \
repositories to a given research question.

For each repository listed, assign a relevance score from 0.0 to 1.0.

Respond with ONLY a JSON object:
{
  "scores": {
    "<repo_full_name>": <float 0.0-1.0>,
    ...
  }
}

Scoring guide:
  0.9-1.0 = Direct implementation of methods relevant to the research question
  0.6-0.8 = Related tools, frameworks, or baselines useful for the research
  0.3-0.5 = Tangentially related (same modality but different task)
  0.0-0.2 = Not relevant

- Respond with ONLY valid JSON. No explanation.
"""


def _assess_prompt(rq: ResearchQuestion, repos: List[CodeRepo]) -> str:
    repo_lines = "\n".join(
        f"- {r.repo_name}: {r.description or 'No description'} "
        f"[lang={r.language}, stars={r.stars}, topics={','.join(r.topics[:4])}]"
        for r in repos
    )
    return (
        f"Research Question: {rq.question}\n"
        f"Domain: {rq.domain or 'biomedical'}\n\n"
        f"Repositories to assess:\n{repo_lines}"
    )


# ---------------------------------------------------------------------------
# Code Agent
# ---------------------------------------------------------------------------

class CodeAgent(BaseAgent):
    """
    Searches GitHub for open-source biomedical code and ranks by composite score.

    Usage:
        agent = CodeAgent()
        repos = await agent.run(task=task, research_question=rq)
    """

    AGENT_NAME  = "CodeAgent"
    MAX_RETURN  = 8     # max repos to return
    MAX_FETCH   = 20    # max repos to fetch from GitHub
    CONCURRENCY = 3     # LLM assessment concurrency

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.1)
        kwargs.setdefault("max_tokens",  1024)
        super().__init__(**kwargs)

    async def run(                                          # type: ignore[override]
        self,
        task: ResearchTask,
        research_question: ResearchQuestion,
    ) -> List[CodeRepo]:
        """
        Execute the code repository discovery pipeline.

        Args:
            task:              The FIND_CODE ResearchTask from the Planner.
            research_question: Full ResearchQuestion for LLM relevance context.

        Returns:
            Ranked list of CodeRepo objects (highest composite score first).
        """
        self._log_start(task.title)

        # 1. Build search queries (multiple to broaden coverage)
        queries = self._build_queries(task, research_question)
        self.log.info("GitHub search queries: %s", queries)

        # 2. Fetch repos for all queries concurrently
        repos = await self._fetch_all_queries(queries)
        self.log.info("GitHub returned %d repos before dedup", len(repos))

        if not repos:
            self.log.warning("No repos found — returning empty list")
            return []

        # 3. Deduplicate
        repos = self._deduplicate(repos)
        self.log.info("%d repos after deduplication", len(repos))

        # 4. LLM relevance assessment
        try:
            llm_scores = await self._llm_assess(research_question, repos)
        except Exception as exc:
            self.log.warning("LLM assessment failed: %s — using keyword scores", exc)
            llm_scores = {r.repo_name: r.relevance_score for r in repos}

        # 5. Compute composite scores and re-rank
        ranked = self._composite_rank(repos, llm_scores)

        # 6. Cap and return
        final = ranked[: self.MAX_RETURN]
        self._log_done(
            f"Returning {len(final)} repos "
            f"(top: {final[0].repo_name if final else 'none'})"
        )
        return final

    # ------------------------------------------------------------------
    # Query construction
    # ------------------------------------------------------------------

    def _build_queries(
        self,
        task: ResearchTask,
        rq: ResearchQuestion,
    ) -> List[str]:
        """
        Build multiple GitHub search query strings to maximise coverage.

        Returns 2-3 queries with different term combinations.
        """
        terms   = task.search_terms or rq.keywords or rq.question.split()[:5]
        domain  = rq.domain or ""
        queries: List[str] = []

        # Primary: top 3 key terms only (long queries return 0 results on GitHub)
        primary = " ".join(terms[:3])
        queries.append(primary)

        # Secondary: domain + first 2 terms (catches broader frameworks)
        if domain and len(terms) >= 2:
            queries.append(f"{domain} {terms[0]} {terms[1]}")

        # Tertiary: domain alone (catches general-purpose libraries)
        if domain and domain not in primary:
            queries.append(f"{domain} deep learning classification")

        return list(dict.fromkeys(queries))  # preserve order, remove dups

    # ------------------------------------------------------------------
    # Multi-query fetch
    # ------------------------------------------------------------------

    async def _fetch_all_queries(self, queries: List[str]) -> List[CodeRepo]:
        """Fetch repos for multiple queries concurrently and merge results."""
        per_query = max(self.MAX_FETCH // len(queries), 5)

        async def fetch_one(q: str) -> List[CodeRepo]:
            return await asyncio.get_event_loop().run_in_executor(
                None,
                lambda: search_github_repos(
                    query       = q,
                    max_results = per_query,
                    language    = "Python",
                    min_stars   = 5,
                    sort        = "stars",
                ),
            )

        results = await asyncio.gather(*[fetch_one(q) for q in queries])
        return [repo for batch in results for repo in batch]

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _deduplicate(self, repos: List[CodeRepo]) -> List[CodeRepo]:
        """Remove duplicate repos by full repo_name slug."""
        seen: set[str] = set()
        unique: List[CodeRepo] = []
        for r in repos:
            key = r.repo_name.lower().strip()
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique

    # ------------------------------------------------------------------
    # LLM relevance assessment
    # ------------------------------------------------------------------

    async def _llm_assess(
        self,
        rq: ResearchQuestion,
        repos: List[CodeRepo],
    ) -> Dict[str, float]:
        """
        Use LLM to score each repo's relevance to the research question.
        Splits into batches of 10 to stay within token limits.
        """
        batch_size = 10
        all_scores: Dict[str, float] = {}

        batches = [repos[i:i + batch_size] for i in range(0, len(repos), batch_size)]

        for batch in batches:
            data = await self.call_llm_json([
                system_msg(_ASSESS_SYSTEM),
                user_msg(_assess_prompt(rq, batch)),
            ])
            scores = data.get("scores", {})
            all_scores.update(scores)

        return all_scores

    # ------------------------------------------------------------------
    # Composite ranking
    # ------------------------------------------------------------------

    def _composite_rank(
        self,
        repos: List[CodeRepo],
        llm_scores: Dict[str, float],
    ) -> List[CodeRepo]:
        """
        Compute composite score per repo and sort descending.

        Formula:
          composite = (github_score  × 0.35)
                    + (llm_relevance × 0.40)
                    + (license_weight × 0.15)
                    + (recency_score  × 0.10)

        Updates each repo's relevance_score field with the composite score.
        """
        from datetime import datetime

        for repo in repos:
            github_score   = repo.relevance_score             # pre-computed in tools/github.py
            llm_relevance  = float(llm_scores.get(repo.repo_name, github_score))
            license_weight = _LICENSE_WEIGHTS.get(
                repo.license or "NOASSERTION",
                _DEFAULT_LICENSE_WEIGHT,
            )

            # Recency: 1.0 if updated in last 6 months, 0 after 3 years
            recency = 0.5
            if repo.last_updated:
                days_old = max(
                    0,
                    (datetime.utcnow() - repo.last_updated.replace(tzinfo=None)).days,
                )
                recency = max(0.0, 1.0 - days_old / 1095)

            composite = (
                0.35 * github_score
                + 0.40 * llm_relevance
                + 0.15 * license_weight
                + 0.10 * recency
            )
            repo.relevance_score = round(min(composite, 1.0), 4)

        return sorted(repos, key=lambda r: r.relevance_score, reverse=True)

    # ------------------------------------------------------------------
    # Filtering helpers (called by Supervisor if needed)
    # ------------------------------------------------------------------

    @staticmethod
    def filter_by_license(
        repos: List[CodeRepo],
        allowed: Optional[List[str]] = None,
    ) -> List[CodeRepo]:
        """
        Filter repos to only include specific license types.

        Args:
            repos:   List of CodeRepo objects.
            allowed: List of SPDX license IDs to include
                     (default: MIT, Apache-2.0, BSD variants).

        Returns:
            Filtered list.
        """
        if allowed is None:
            allowed = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"]
        return [r for r in repos if r.license in allowed]

    @staticmethod
    def filter_by_stars(repos: List[CodeRepo], min_stars: int = 50) -> List[CodeRepo]:
        """Filter repos below a minimum star count."""
        return [r for r in repos if r.stars >= min_stars]
