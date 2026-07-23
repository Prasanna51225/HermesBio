"""
Smoke tests for agents/synthesis.py — no LLM calls needed.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_synthesis.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.abspath("."))

os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

from models.schemas import (
    ResearchQuestion, SynthesisResult, Finding, EvidenceLevel,
    Paper, Dataset, CodeRepo, PaperAuthor
)
from agents.planner import PlannerAgent, TaskType
from agents.synthesis import SynthesisAgent, EvidencePreprocessor
from tools.pubmed import _mock_papers
from tools.github import _mock_repos
from datetime import datetime

# ── Fixtures ────────────────────────────────────────────────────────────────

rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=20,
)

papers = _mock_papers("atrial fibrillation deep learning", max_results=5)
repos  = _mock_repos("ECG deep learning", max_results=5)

# Fake datasets
from models.schemas import Dataset
from pydantic import HttpUrl
datasets = [
    Dataset(
        name="PhysioNet 2017 AF Challenge",
        source="PhysioNet",
        url="https://physionet.org/content/challenge-2017/1.0.0/",
        modality="ECG",
        license="ODbL",
        size_mb=75.0,
        num_samples=8528,
        tasks=["classification"],
    ),
    Dataset(
        name="PTB-XL ECG Dataset",
        source="PhysioNet",
        url="https://physionet.org/content/ptb-xl/1.0.3/",
        modality="ECG",
        license="CC BY 4.0",
        size_mb=2500.0,
        num_samples=21837,
        tasks=["classification"],
    ),
]

# ── EvidencePreprocessor tests ───────────────────────────────────────────────
print("=" * 60)
print("EvidencePreprocessor")
print("=" * 60)

pre = EvidencePreprocessor(papers, datasets, repos)

freq = pre.method_frequency()
print(f"Method frequency ({len(freq)} unique methods):")
for method, count in freq[:5]:
    print(f"  {method}: {count}")
assert len(freq) > 0, "Should have at least one method"

acc_map = pre.accuracy_by_method()
print(f"Accuracy map ({len(acc_map)} methods with reported accuracy)")
for m, vals in list(acc_map.items())[:3]:
    print(f"  {m}: {[round(v,3) for v in vals]}")

xref = pre.cross_referenced_datasets()
print(f"Cross-referenced datasets: {xref}")

ev_dist = pre.evidence_distribution()
print(f"Evidence distribution: {ev_dist}")
assert sum(ev_dist.values()) == len(papers), "Distribution should sum to paper count"

context = pre.build_context()
assert "paper_count"  in context
assert "method_frequency" in context
assert "top_papers"   in context
assert context["paper_count"] == len(papers)
print(f"Context built: paper_count={context['paper_count']}, "
      f"method_frequency_entries={len(context['method_frequency'])}")
print("EvidencePreprocessor: PASSED")


# ── SynthesisAgent heuristic fallback ────────────────────────────────────────
print()
print("=" * 60)
print("SynthesisAgent — heuristic fallback (no LLM)")
print("=" * 60)

agent  = SynthesisAgent()
result = agent._heuristic_synthesis(rq, pre)

assert isinstance(result, SynthesisResult)
assert result.research_question_id == rq.id
assert len(result.advantages)     > 0, "Should have at least one advantage"
assert len(result.research_gaps)  > 0, "Should have at least one research gap"
assert len(result.common_findings)> 0, "Should have common findings"

print(f"Advantages ({len(result.advantages)}):")
for a in result.advantages:
    print(f"  [{a.evidence_level.value}] {a.description[:70]}")

print(f"Research Gaps ({len(result.research_gaps)}):")
for g in result.research_gaps:
    print(f"  - {g[:70]}")

print(f"Common Findings ({len(result.common_findings)}):")
for f in result.common_findings[:3]:
    print(f"  - {f[:70]}")

print(f"Contradictions ({len(result.contradictions)}):")
for c in result.contradictions[:2]:
    print(f"  - {c[:70]}")

print(f"Key Datasets: {result.key_datasets}")
print(f"Key Repos:    {result.key_repos[:3]}")


# ── JSON roundtrip ────────────────────────────────────────────────────────────
dumped   = result.model_dump_json()
reloaded = SynthesisResult.model_validate_json(dumped)
assert reloaded.research_question_id == result.research_question_id
assert len(reloaded.advantages) == len(result.advantages)
print("JSON roundtrip: OK")


# ── Empty result path ─────────────────────────────────────────────────────────
empty = agent._empty_result(rq)
assert len(empty.research_gaps) > 0
print("Empty result path: OK")


# ── LLM parse path with mocked data ──────────────────────────────────────────
mock_llm_output = {
    "advantages": [
        {"description": "ResNet-50 achieves high AUC-ROC on ECG classification.",
         "evidence_level": "HIGH", "supporting_paper_ids": ["38000000"]},
    ],
    "disadvantages": [
        {"description": "Models often overfit on small single-center datasets.",
         "evidence_level": "MEDIUM", "supporting_paper_ids": []},
    ],
    "common_findings": [
        "Deep learning outperforms traditional signal processing for AF detection.",
        "PhysioNet datasets are the most commonly used benchmarks.",
    ],
    "contradictions": [
        "Smith et al. (PMID: 38000000) report 97.3% AUC vs Garcia et al. 91.2% on same dataset.",
    ],
    "research_gaps": [
        "No federated learning study on multi-center ECG data for AF detection.",
        "Lack of real-time deployment studies in clinical settings.",
    ],
    "key_datasets": ["PhysioNet 2017 AF Challenge", "PTB-XL ECG Dataset"],
    "key_repos": ["awni/ecg", "antonior92/automatic-ecg-diagnosis"],
}

parsed = agent._parse_result(mock_llm_output, rq, pre)
assert len(parsed.advantages)    == 1
assert len(parsed.disadvantages) == 1
assert len(parsed.common_findings) == 2
assert len(parsed.research_gaps)   == 2
assert parsed.advantages[0].evidence_level == EvidenceLevel.HIGH
print("LLM output parse path: OK")

print()
print("=" * 60)
print("All SynthesisAgent smoke tests PASSED")
print("=" * 60)
