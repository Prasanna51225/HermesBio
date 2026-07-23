"""
Integration test for the full HermesBio pipeline via the Supervisor.
All agent LLM calls fall back to their heuristic/template paths.
No real Qdrant, Redis, or LLM required.

Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_supervisor.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.abspath("."))

# Mock all external dependencies
os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

# Force Qdrant + Redis offline so we test graceful degradation
import agents.memory as mem_module
import supervisor as sup_module
mem_module._qdrant_ok = False

# Patch Redis to always return None
sup_module._redis_ok = False

from models.schemas import ResearchQuestion, TaskStatus, CritiqueDecision
from supervisor import HermesSupervisor

# ── Fixtures ─────────────────────────────────────────────────────────────────
rq = ResearchQuestion(
    question   = "What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain     = "cardiology",
    keywords   = ["atrial fibrillation", "deep learning", "ECG"],
    max_papers = 20,
)

print("=" * 60)
print("HermesBio — Full Pipeline Integration Test")
print("=" * 60)
print(f"Question: {rq.question}")
print(f"Domain:   {rq.domain}")
print()

# ── Run the full pipeline ─────────────────────────────────────────────────────
supervisor = HermesSupervisor(
    max_critic_iterations = 2,
    save_report_to_disk   = False,   # don't write to disk in test
)

print("Running pipeline (all agents use heuristic/template fallbacks)...")
report = asyncio.run(supervisor.run(rq))

print()
print("=" * 60)
print("Pipeline COMPLETED")
print("=" * 60)

# ── Validate FinalReport ──────────────────────────────────────────────────────
from models.schemas import FinalReport
assert isinstance(report, FinalReport), f"Expected FinalReport, got {type(report)}"
assert report.research_question_id == rq.id
assert report.title and len(report.title) > 10
assert report.sections and len(report.sections) == 7
assert report.full_markdown and len(report.full_markdown) > 200
assert report.references
assert report.word_count and report.word_count > 50

print(f"Title:      {report.title}")
print(f"Sections:   {len(report.sections)}")
print(f"Word count: {report.word_count}")
print(f"References: {len(report.references)}")
print(f"Critique score: {report.critique_score}")

# Check sections are in order
for i, sec in enumerate(sorted(report.sections, key=lambda s: s.order)):
    wc = len(sec.content.split())
    print(f"  [{sec.order}] {sec.title:<40} {wc:4d} words")

# ── Validate source attribution ────────────────────────────────────────────────
assert isinstance(report.source_papers,  list)
assert isinstance(report.source_datasets, list)
assert isinstance(report.source_repos,    list)
print(f"\nSources: {len(report.source_papers)} papers, "
      f"{len(report.source_datasets)} datasets, {len(report.source_repos)} repos")

# ── Validate Markdown structure ────────────────────────────────────────────────
md = report.full_markdown
assert "# " in md,             "Missing title heading"
assert "## Abstract" in md,   "Missing Abstract section"
assert "## References" in md, "Missing References section"
assert "@" in md or "[" in md, "Missing citations or BibTeX"
print("\nMarkdown structure: title, abstract, references — OK")
print(f"First 300 chars:\n{md[:300]}\n...")

# ── Validate state helpers (offline Redis) ─────────────────────────────────────
state = supervisor.get_job_state(rq.id)
assert state is None   # Redis offline → returns None
print("get_job_state (offline Redis): None — OK")

jobs = supervisor.list_active_jobs()
assert jobs == []
print("list_active_jobs (offline Redis): [] — OK")

deleted = supervisor.delete_job(rq.id)
assert deleted is False
print("delete_job (offline Redis): False — OK")

print()
print("=" * 60)
print("All integration tests PASSED")
print("=" * 60)
print()
print("Full report preview (first 1000 chars):")
print("-" * 60)
print(report.full_markdown[:1000])
print("... [truncated]")
