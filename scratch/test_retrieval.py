"""
Smoke tests for the three retrieval agents.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_retrieval.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.abspath("."))

# Set mock modes so no real API calls are made
os.environ["PUBMED_MOCK"]  = "true"
os.environ["GITHUB_MOCK"]  = "true"
os.environ["PDF_MOCK"]     = "true"

from models.schemas import ResearchQuestion, Dataset, CodeRepo, Paper
from agents.planner import PlannerAgent, TaskType
from agents.literature import LiteratureAgent
from agents.datasets import DatasetAgent
from agents.code import CodeAgent

# Build a research question and plan
rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=10,
)
planner = PlannerAgent()
plan    = planner._fallback_plan(rq)

lit_task  = next(t for t in plan.tasks if t.task_type == TaskType.SEARCH_LITERATURE)
data_task = next(t for t in plan.tasks if t.task_type == TaskType.FIND_DATASETS)
code_task = next(t for t in plan.tasks if t.task_type == TaskType.FIND_CODE)


# ───── Literature Agent ─────────────────────────────────────────────────────
print("=" * 60)
print("Literature Agent (mock PubMed)")
print("=" * 60)

lit_agent = LiteratureAgent()

# Test _build_query
query = lit_agent._build_query(lit_task, rq)
print(f"PubMed query: {query}")
assert "atrial" in query.lower() or "cardiology" in query.lower(), "Query should contain domain terms"

# Test deduplication
from tools.pubmed import _mock_papers
papers = _mock_papers("atrial fibrillation deep learning ECG", max_results=5)
papers_dup = papers + papers[:2]  # add 2 duplicates
deduped = lit_agent._deduplicate(papers_dup)
assert len(deduped) == len(papers), f"Expected {len(papers)}, got {len(deduped)}"
print(f"Deduplication: {len(papers_dup)} -> {len(deduped)} (removed {len(papers_dup)-len(deduped)} dups) OK")

# Test ranking
ranked = lit_agent._rank(papers)
assert len(ranked) == len(papers)
print(f"Ranking: {len(ranked)} papers, top: '{ranked[0].title[:50]}'")
print(f"  evidence_level={ranked[0].evidence_level}, citations={ranked[0].citations}")
print("LiteratureAgent: PASSED")


# ───── Dataset Agent ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Dataset Agent (catalogue-based)")
print("=" * 60)

ds_agent = DatasetAgent()

# Test catalogue filter
candidates = ds_agent._filter_catalogue(data_task, rq)
print(f"Catalogue filter: {len(candidates)} matches for 'cardiology/ECG/AF'")
for d in candidates[:3]:
    print(f"  - {d.name} ({d.source}) | modality={d.modality}")
assert len(candidates) > 0, "Should find at least one ECG dataset"
assert any("ECG" in (d.modality or "") for d in candidates), "Should include ECG datasets"

# Test keyword scoring fallback
scored = ds_agent._keyword_score(candidates, rq)
assert len(scored) == len(candidates)
print(f"Keyword scoring: {len(scored)} datasets ranked")

# Test deduplication
dup_list = candidates + candidates[:2]
deduped_ds = ds_agent._deduplicate(dup_list)
assert len(deduped_ds) == len(candidates)
print(f"Deduplication: {len(dup_list)} -> {len(deduped_ds)} OK")
print("DatasetAgent: PASSED")


# ───── Code Agent ────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Code Agent (mock GitHub)")
print("=" * 60)

code_agent = CodeAgent()

# Test query building
queries = code_agent._build_queries(code_task, rq)
print(f"GitHub queries ({len(queries)}): {queries}")
assert len(queries) >= 1

# Test deduplication
from tools.github import _mock_repos
repos = _mock_repos("ECG deep learning classification", max_results=5)
repos_dup = repos + repos[:2]
deduped_r = code_agent._deduplicate(repos_dup)
assert len(deduped_r) == len(repos)
print(f"Repo deduplication: {len(repos_dup)} -> {len(deduped_r)} OK")

# Test composite ranking with fake LLM scores
fake_scores = {r.repo_name: 0.8 for r in repos}
ranked_r = code_agent._composite_rank(repos, fake_scores)
assert len(ranked_r) == len(repos)
# All composite scores should be in [0, 1]
for r in ranked_r:
    assert 0.0 <= r.relevance_score <= 1.0, f"Score out of range: {r.relevance_score}"
print(f"Composite rank: top repo = {ranked_r[0].repo_name} (score={ranked_r[0].relevance_score})")

# Test static filters
mit_repos = CodeAgent.filter_by_license(repos, ["MIT"])
print(f"License filter (MIT only): {len(repos)} -> {len(mit_repos)} repos")
star_repos = CodeAgent.filter_by_stars(repos, min_stars=500)
print(f"Star filter (>=500 stars): {len(repos)} -> {len(star_repos)} repos")
print("CodeAgent: PASSED")

print()
print("=" * 60)
print("All retrieval agent smoke tests PASSED")
print("=" * 60)
