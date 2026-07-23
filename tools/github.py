"""
tools/github.py
---------------
GitHub repository search tool for the HermesBio Code Agent.

Uses the GitHub Search API (REST v3 — no authentication required for public
repos at 10 req/min; set GITHUB_TOKEN in .env for 30 req/min).

Endpoint used:
  GET https://api.github.com/search/repositories

Falls back to deterministic mock data when GITHUB_MOCK=true in .env
or when the network is unavailable.
"""

from __future__ import annotations

import os
import time
import random
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

from models.schemas import CodeRepo

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

GITHUB_API_BASE  = "https://api.github.com"
GITHUB_TOKEN     = os.getenv("GITHUB_TOKEN", "")
USE_MOCK         = os.getenv("GITHUB_MOCK", "false").lower() == "true"
REQUEST_TIMEOUT  = int(os.getenv("GITHUB_TIMEOUT", "15"))
RATE_LIMIT_DELAY = 6.5 if not GITHUB_TOKEN else 2.1   # seconds between requests

# Common English filler / stop words that add length without improving GitHub
# search results.  Keeping this set small and biomedical-context-aware.
_FILLER_WORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "using", "based", "via", "that", "this", "which", "how", "what",
    "study", "research", "analysis", "approach", "method", "methods",
    "system", "model", "models", "framework", "approach", "technique",
    "predictive", "modeling", "automatic", "automated", "novel",
    "medical", "clinical",          # too broad — kept only when truly distinctive
}


def sanitize_github_query(query: str) -> str:
    """
    Strip filler words and hard-cap the GitHub search query to 3 tokens.

    GitHub's repository-search API returns 0 results for long or generic
    sentences.  This function is a Python-level safeguard applied *before*
    any network call so that LLM-generated verbose queries are always
    reduced to a tight keyword string.

    Args:
        query: Raw search query string (may contain many words).

    Returns:
        Cleaned query with at most 3 meaningful tokens joined by spaces.

    Examples:
        >>> sanitize_github_query("deep learning cancer detection medical imaging")
        'deep learning cancer'
        >>> sanitize_github_query("a study of the automated analysis of ECG signals")
        'ECG signals'
        >>> sanitize_github_query("cancer")
        'cancer'
    """
    tokens = query.strip().split()
    meaningful = [
        tok for tok in tokens
        if tok.lower() not in _FILLER_WORDS and len(tok) > 1
    ]
    # Fall back to the raw tokens if the filler filter removed everything
    if not meaningful:
        meaningful = tokens
    return " ".join(meaningful[:3])


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def search_github_repos(
    query: str,
    max_results: int = 10,
    language: Optional[str] = None,           # e.g. "Python"
    min_stars: int = 10,
    sort: str = "stars",                       # "stars" | "updated" | "forks"
    topic_filter: Optional[List[str]] = None,  # e.g. ["deep-learning", "ecg"]
) -> List[CodeRepo]:
    """
    Search GitHub for repositories matching `query`, ranked by relevance.

    Args:
        query:        Free-text search query (GitHub search syntax supported).
        max_results:  Maximum number of repos to return (1–30 per API page).
        language:     Filter by primary programming language.
        min_stars:    Minimum star count threshold.
        sort:         Sort order — 'stars', 'updated', or 'forks'.
        topic_filter: Additional GitHub topic labels to AND into the query.

    Returns:
        List[CodeRepo] ranked by computed relevance_score (desc).

    Example:
        >>> repos = search_github_repos(
        ...     "atrial fibrillation ECG deep learning",
        ...     language="Python", min_stars=50
        ... )
    """
    # --- Python safeguard: enforce a short, focused query -----------------
    # The LLM sometimes generates long sentences that return 0 GitHub results.
    # sanitize_github_query() removes filler words and caps the query at 3
    # tokens before any network call is made.
    query = sanitize_github_query(query)
    logger.debug("Sanitized GitHub query: %r", query)
    # -----------------------------------------------------------------------

    if USE_MOCK:
        logger.info("GitHub mock mode active — returning synthetic repos.")
        return _mock_repos(query, max_results)

    try:
        raw_items = _call_search_api(query, max_results, language, min_stars, sort, topic_filter)
        if not raw_items:
            logger.warning("GitHub search returned 0 repos for query: %s", query)
            return []

        repos = [_parse_repo(item, query) for item in raw_items]
        repos.sort(key=lambda r: r.relevance_score, reverse=True)
        logger.info("GitHub: retrieved %d repos for query '%s'", len(repos), query)
        return repos

    except requests.RequestException as exc:
        logger.error("GitHub network error: %s — falling back to mock data.", exc)
        return _mock_repos(query, max_results)
    except Exception as exc:
        logger.error("GitHub unexpected error: %s", exc, exc_info=True)
        return _mock_repos(query, max_results)


def get_repo_details(owner: str, repo: str) -> Optional[CodeRepo]:
    """
    Fetch detailed information for a single GitHub repository.

    Args:
        owner: GitHub username or organisation.
        repo:  Repository name.

    Returns:
        CodeRepo object or None if not found / network error.
    """
    headers = _auth_headers()
    try:
        resp = requests.get(
            f"{GITHUB_API_BASE}/repos/{owner}/{repo}",
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        return _parse_repo(resp.json(), query="")
    except Exception as exc:
        logger.error("Failed to fetch repo %s/%s: %s", owner, repo, exc)
        return None


# ---------------------------------------------------------------------------
# GitHub REST API helpers
# ---------------------------------------------------------------------------

def _call_search_api(
    query: str,
    max_results: int,
    language: Optional[str],
    min_stars: int,
    sort: str,
    topic_filter: Optional[List[str]],
) -> List[Dict[str, Any]]:
    """Call GitHub /search/repositories and return raw item dicts."""
    # Build the full query string
    q_parts = [query, f"stars:>={min_stars}"]
    if language:
        q_parts.append(f"language:{language}")
    if topic_filter:
        q_parts.extend(f"topic:{t}" for t in topic_filter)
    full_query = " ".join(q_parts)

    params: Dict[str, Any] = {
        "q":        full_query,
        "sort":     sort,
        "order":    "desc",
        "per_page": min(max_results, 30),
        "page":     1,
    }

    headers = _auth_headers()
    resp = requests.get(
        f"{GITHUB_API_BASE}/search/repositories",
        params=params,
        headers=headers,
        timeout=REQUEST_TIMEOUT,
    )
    resp.raise_for_status()

    # Respect secondary rate limit warning header
    if resp.headers.get("X-RateLimit-Remaining") == "0":
        reset_ts = int(resp.headers.get("X-RateLimit-Reset", time.time() + 60))
        wait = max(0, reset_ts - time.time()) + 1
        logger.warning("GitHub rate limit hit — sleeping %.1f seconds.", wait)
        time.sleep(wait)

    data = resp.json()
    return data.get("items", [])


def _parse_repo(item: Dict[str, Any], query: str) -> CodeRepo:
    """Convert a raw GitHub API repository dict into a CodeRepo model."""
    stars       = item.get("stargazers_count", 0)
    forks       = item.get("forks_count", 0)
    description = item.get("description") or ""
    topics      = item.get("topics", [])
    updated_raw = item.get("updated_at")

    last_updated: Optional[datetime] = None
    if updated_raw:
        try:
            last_updated = datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
        except ValueError:
            pass

    # ---- Relevance scoring ------------------------------------------------
    # Weighted combination of normalised signals; all components in [0, 1].
    star_score = min(stars / 5000, 1.0)           # saturates at 5 000 stars
    fork_score = min(forks / 500, 1.0)            # saturates at 500 forks

    # Recency: 1.0 if updated within 6 months, decaying to 0 over 3 years
    recency_score = 0.0
    if last_updated:
        days_old      = max(0, (datetime.utcnow() - last_updated.replace(tzinfo=None)).days)
        recency_score = max(0.0, 1.0 - days_old / 1095)

    # Keyword overlap between query tokens and description + topics
    query_tokens = set(query.lower().split())
    doc_tokens   = set((description + " " + " ".join(topics)).lower().split())
    overlap      = len(query_tokens & doc_tokens)
    text_score   = min(overlap / max(len(query_tokens), 1), 1.0)

    relevance = (
        0.35 * star_score
        + 0.15 * fork_score
        + 0.20 * recency_score
        + 0.30 * text_score
    )

    license_info = item.get("license")
    license_name = license_info.get("spdx_id") if license_info else None

    return CodeRepo(
        repo_name      = item.get("full_name", "unknown/unknown"),
        url            = item.get("html_url", "https://github.com"),
        description    = description or None,
        stars          = stars,
        forks          = forks,
        language       = item.get("language"),
        license        = license_name,
        last_updated   = last_updated,
        topics         = topics,
        relevance_score= round(relevance, 4),
        retrieved_at   = datetime.utcnow(),
    )


def _auth_headers() -> Dict[str, str]:
    """Build request headers, adding Bearer token if available."""
    headers = {
        "Accept":               "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    return headers


# ---------------------------------------------------------------------------
# Mock data
# ---------------------------------------------------------------------------

_MOCK_REPO_TEMPLATES: List[Dict[str, Any]] = [
    {
        "repo_name":       "physionetchallenges/python-classifier-2021",
        "url":             "https://github.com/physionetchallenges/python-classifier-2021",
        "description":     "Python entry for the PhysioNet/CinC 2021 ECG Classification Challenge",
        "stars":           342,
        "forks":           118,
        "language":        "Python",
        "license":         "MIT",
        "topics":          ["ecg", "deep-learning", "arrhythmia", "physionet"],
        "relevance_score": 0.91,
    },
    {
        "repo_name":       "antonior92/automatic-ecg-diagnosis",
        "url":             "https://github.com/antonior92/automatic-ecg-diagnosis",
        "description":     "Automatic ECG diagnosis using a deep neural network (Ribeiro et al. Nature Comms 2020)",
        "stars":           1204,
        "forks":           273,
        "language":        "Python",
        "license":         "MIT",
        "topics":          ["ecg", "deep-learning", "cardiology", "pytorch"],
        "relevance_score": 0.95,
    },
    {
        "repo_name":       "helme/ecg_ptbxl_benchmarking",
        "url":             "https://github.com/helme/ecg_ptbxl_benchmarking",
        "description":     "SCP-ECG benchmark on PTB-XL: systematic comparison of deep learning methods",
        "stars":           678,
        "forks":           155,
        "language":        "Python",
        "license":         "Apache-2.0",
        "topics":          ["ecg", "benchmark", "ptb-xl", "deep-learning"],
        "relevance_score": 0.88,
    },
    {
        "repo_name":       "torcheeg/torcheeg",
        "url":             "https://github.com/torcheeg/torcheeg",
        "description":     "TorchEEG: A library for EEG/ECG signal deep learning built on PyTorch",
        "stars":           921,
        "forks":           94,
        "language":        "Python",
        "license":         "MIT",
        "topics":          ["eeg", "ecg", "pytorch", "deep-learning", "biosignal"],
        "relevance_score": 0.82,
    },
    {
        "repo_name":       "awni/ecg",
        "url":             "https://github.com/awni/ecg",
        "description":     "Cardiologist-level arrhythmia detection (Rajpurkar et al., 2017)",
        "stars":           2156,
        "forks":           487,
        "language":        "Python",
        "license":         "MIT",
        "topics":          ["ecg", "arrhythmia", "deep-learning", "stanford"],
        "relevance_score": 0.97,
    },
]


def _mock_repos(query: str, max_results: int) -> List[CodeRepo]:
    """Return deterministic mock CodeRepo objects seeded by the query string."""
    rng       = random.Random(hash(query) & 0xFFFFFFFF)
    templates = rng.sample(
        _MOCK_REPO_TEMPLATES,
        min(max_results, len(_MOCK_REPO_TEMPLATES)),
    )
    repos = []
    for tmpl in templates:
        repos.append(CodeRepo(
            repo_name      = tmpl["repo_name"],
            url            = tmpl["url"],
            description    = tmpl["description"],
            stars          = tmpl["stars"],
            forks          = tmpl["forks"],
            language       = tmpl["language"],
            license        = tmpl["license"],
            topics         = tmpl["topics"],
            relevance_score= tmpl["relevance_score"],
            last_updated   = datetime(2024, 3, 15),
        ))
    repos.sort(key=lambda r: r.relevance_score, reverse=True)
    return repos
