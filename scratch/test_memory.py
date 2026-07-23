"""
Smoke tests for agents/memory.py — tests both offline (Qdrant not running) and
the module-level utilities. No real Qdrant or embedding needed.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_memory.py
"""
import sys, os, asyncio, uuid
sys.path.insert(0, os.path.abspath("."))
os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

# Force Qdrant offline for test isolation
import agents.memory as mem_module
mem_module._qdrant_ok = False   # simulate Qdrant offline

from agents.memory import (
    MemoryAgent, _content_hash, _embed, ensure_collections,
    ALL_COLLECTIONS, SCORE_THRESHOLD, VECTOR_DIM
)
from models.schemas import (
    ResearchQuestion, ExperimentPlan, SynthesisResult, MemoryContext,
    Finding, EvidenceLevel, TimelineEntry, Paper, PaperAuthor
)
from datetime import datetime

# ── Fixtures ────────────────────────────────────────────────────────────────
rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=20,
)

synthesis = SynthesisResult(
    research_question_id=rq.id,
    advantages=[Finding(description="ResNet-50 achieves 97% AUC-ROC.", evidence_level=EvidenceLevel.HIGH)],
    common_findings=["Deep CNNs outperform hand-crafted features."],
    research_gaps=["No federated learning study on multi-center ECG data.", "Lack of lightweight models."],
    key_datasets=["PhysioNet 2017 AF Challenge"],
    key_repos=["awni/ecg"],
)

plan = ExperimentPlan(
    research_question_id=rq.id,
    objective="Train federated ResNet-34 for ECG-based AF detection across multiple centers.",
    proposed_dataset="PhysioNet 2017 AF Challenge",
    model_architecture="Federated ResNet-34",
    loss_function="Focal Loss",
    optimizer="FedAdam",
    learning_rate=0.001,
    batch_size=64,
    epochs=80,
    evaluation_metrics=["AUC-ROC", "F1-Score", "Sensitivity"],
    baseline_comparisons=["Centralised ResNet-34", "SVM baseline"],
    timeline=[TimelineEntry(week=i, milestone=f"Week {i} task") for i in range(1, 13)],
)

papers = [
    Paper(
        pubmed_id="38000001",
        title="Deep Learning for AF Detection from 12-Lead ECG",
        authors=[PaperAuthor(name="John Smith")],
        abstract="We propose a ResNet-50 classifier achieving 97.3% AUC-ROC on PhysioNet.",
        journal="npj Digital Medicine",
        publication_year=2023,
        methods=["ResNet-50", "12-Lead ECG"],
        datasets_used=["PhysioNet 2017 Challenge"],
        reported_accuracy=0.973,
        reported_metric_name="AUC-ROC",
        evidence_level=EvidenceLevel.HIGH,
        citations=412,
    ),
    Paper(
        pubmed_id="38000002",
        title="Transformer-Based ECG Arrhythmia Classification",
        authors=[PaperAuthor(name="Li Wei")],
        abstract="Vision Transformer adapted to 1-D ECG signals for multi-label arrhythmia.",
        journal="IEEE TBME",
        publication_year=2022,
        methods=["Vision Transformer"],
        datasets_used=["PTB-XL"],
        reported_accuracy=0.891,
        reported_metric_name="F1",
        evidence_level=EvidenceLevel.HIGH,
        citations=288,
    ),
]

agent = MemoryAgent()

# ── Content hash ──────────────────────────────────────────────────────────────
print("=" * 60)
print("Content hash deduplication")
print("=" * 60)

h1 = _content_hash("test string A")
h2 = _content_hash("test string A")
h3 = _content_hash("test string B")
assert h1 == h2, "Same input should produce same hash"
assert h1 != h3, "Different inputs should produce different hashes"
assert len(h1) == 36, f"Hash should be UUID-format (36 chars), got {len(h1)}"
print(f"Hash (A): {h1}")
print(f"Hash (B): {h3}")
print("Content hash: PASSED")


# ── Offline graceful degradation ──────────────────────────────────────────────
print()
print("=" * 60)
print("Offline mode: all store/retrieve operations return empty/False/0")
print("=" * 60)

# Store operations — should all return 0/False gracefully
papers_stored = asyncio.run(agent.store_papers(papers, rq.id))
assert papers_stored == 0, f"Expected 0, got {papers_stored}"
print(f"store_papers (offline): returned {papers_stored} — OK")

exp_stored = asyncio.run(agent.store_experiment(plan, rq))
assert exp_stored is False
print(f"store_experiment (offline): returned {exp_stored} — OK")

interest_stored = asyncio.run(agent.store_user_interest(rq))
assert interest_stored is False
print(f"store_user_interest (offline): returned {interest_stored} — OK")

findings_stored = asyncio.run(agent.store_findings(synthesis, rq))
assert findings_stored == 0, f"Expected 0, got {findings_stored}"
print(f"store_findings (offline): returned {findings_stored} — OK")

# Retrieve context — should return empty MemoryContext
context = asyncio.run(agent.retrieve_context(rq.question, rq.id))
assert isinstance(context, MemoryContext)
assert context.total_hits == 0
assert context.retrieved_entries == []
assert context.query_text == rq.question
assert context.research_question_id == rq.id
print(f"retrieve_context (offline): total_hits={context.total_hits}, entries={len(context.retrieved_entries)} — OK")

# run() — should return empty MemoryContext
context2 = asyncio.run(agent.run(query=rq.question, research_question_id=rq.id))
assert isinstance(context2, MemoryContext)
assert context2.total_hits == 0
print(f"run() (offline): total_hits={context2.total_hits} — OK")

# store_pipeline_outputs — should return all zeros
summary = asyncio.run(agent.store_pipeline_outputs(rq, papers, synthesis, plan))
assert summary["papers"] == 0
assert summary["experiments"] == 0
assert summary["interests"] == 0
assert summary["findings"] == 0
print(f"store_pipeline_outputs (offline): {summary} — OK")

# get_collection_stats — should return empty dict
stats = agent.get_collection_stats()
assert isinstance(stats, dict)
print(f"get_collection_stats (offline): {stats} — OK")

# delete_job_memories — should return empty dict
deleted = agent.delete_job_memories(rq.id)
assert isinstance(deleted, dict)
print(f"delete_job_memories (offline): {deleted} — OK")
print("Offline mode: all degradation paths PASSED")


# ── MemoryContext model ───────────────────────────────────────────────────────
print()
print("=" * 60)
print("MemoryContext model validation")
print("=" * 60)

from models.schemas import MemoryEntry
entry = MemoryEntry(
    entry_type      = "paper",
    content         = "Test paper abstract about ECG and deep learning.",
    metadata        = {"pmid": "38000001", "year": 2023},
    embedding_model = "sentence-transformers/all-MiniLM-L6-v2",
)
ctx = MemoryContext(
    research_question_id      = rq.id,
    query_text                = rq.question,
    retrieved_entries         = [entry],
    total_hits                = 1,
    retrieval_score_threshold = SCORE_THRESHOLD,
)
# JSON roundtrip
dumped   = ctx.model_dump_json()
reloaded = MemoryContext.model_validate_json(dumped)
assert reloaded.total_hits == 1
assert reloaded.retrieved_entries[0].entry_type == "paper"
print(f"MemoryContext roundtrip: 1 entry, type={reloaded.retrieved_entries[0].entry_type} — OK")


# ── Constants / Config ────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Constants check")
print("=" * 60)

assert VECTOR_DIM      == 384
assert SCORE_THRESHOLD == 0.55
assert len(ALL_COLLECTIONS) == 4
assert "hermesbio_papers"      in ALL_COLLECTIONS
assert "hermesbio_experiments" in ALL_COLLECTIONS
assert "hermesbio_interests"   in ALL_COLLECTIONS
assert "hermesbio_findings"    in ALL_COLLECTIONS
print(f"Collections: {ALL_COLLECTIONS}")
print(f"Vector dim: {VECTOR_DIM}, Score threshold: {SCORE_THRESHOLD}")
print("Constants: PASSED")

print()
print("=" * 60)
print("All MemoryAgent smoke tests PASSED")
print("=" * 60)
print()
print("NOTE: Full integration tests (embedding + Qdrant upsert/search)")
print("require Docker containers running. Start with: docker-compose up -d")
