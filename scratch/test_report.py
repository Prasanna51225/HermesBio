"""
Smoke tests for agents/report.py — no LLM calls needed.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_report.py
"""
import sys, os, asyncio
sys.path.insert(0, os.path.abspath("."))
os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

from models.schemas import (
    ResearchQuestion, FinalReport, ReportSection,
    SynthesisResult, ExperimentPlan, CritiqueResult, CritiqueDecision,
    Finding, EvidenceLevel, TimelineEntry, Paper, PaperAuthor,
    Dataset, CodeRepo
)
from agents.report import (
    ReportAgent, ReportContextBuilder, _SECTIONS,
    _template_abstract, _template_related_work, _template_comparison_table
)
from tools.pubmed import _mock_papers
from tools.github import _mock_repos
from datetime import datetime

# ── Fixtures ─────────────────────────────────────────────────────────────────
rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=20,
)
papers  = _mock_papers("atrial fibrillation deep learning", max_results=5)
repos   = _mock_repos("ECG deep learning", max_results=3)
datasets = [
    Dataset(
        name="PhysioNet 2017 AF Challenge", source="PhysioNet",
        url="https://physionet.org/content/challenge-2017/1.0.0/",
        modality="ECG", license="ODbL", size_mb=75.0, num_samples=8528, tasks=["classification"],
    ),
]
synthesis = SynthesisResult(
    research_question_id=rq.id,
    advantages=[Finding(description="ResNet-50 achieves 97% AUC-ROC.", evidence_level=EvidenceLevel.HIGH)],
    disadvantages=[Finding(description="High variance across hospital datasets.", evidence_level=EvidenceLevel.MEDIUM)],
    common_findings=["Deep CNNs outperform hand-crafted features.", "PhysioNet 2017 is the key benchmark."],
    contradictions=["ResNet accuracy varies 91%-97% across studies."],
    research_gaps=[
        "No federated learning approach tested for multi-center ECG AF detection.",
        "Lack of lightweight models on edge/wearable devices.",
    ],
    key_datasets=["PhysioNet 2017 AF Challenge"],
    key_repos=["awni/ecg"],
)
plan = ExperimentPlan(
    research_question_id=rq.id,
    objective="Train federated ResNet-34 for ECG-based AF detection across multiple centers.",
    proposed_dataset="PhysioNet 2017 AF Challenge",
    model_architecture="Federated ResNet-34",
    loss_function="Focal Loss (gamma=2)",
    optimizer="FedAdam",
    learning_rate=0.001,
    batch_size=64,
    epochs=80,
    evaluation_metrics=["AUC-ROC", "F1-Score", "Sensitivity", "Specificity"],
    baseline_comparisons=["Centralised ResNet-34", "SVM + hand-crafted features"],
    hardware_requirements="4x NVIDIA RTX 3090",
    expected_outcome="Federated model within 2% AUC of centralised baseline.",
    timeline=[TimelineEntry(week=i, milestone=f"Week {i} detailed milestone") for i in range(1,13)],
)
critique = CritiqueResult(
    research_question_id=rq.id,
    decision=CritiqueDecision.PASS,
    overall_score=8.5,
    strengths=["Strong experimental design", "Good baseline coverage"],
    issues=[],
    iteration=1,
)

agent = ReportAgent()

# ── ReportContextBuilder ──────────────────────────────────────────────────────
print("=" * 60)
print("ReportContextBuilder")
print("=" * 60)

ctx = ReportContextBuilder(rq, papers, datasets, repos, synthesis, plan, critique, None)

# Test reference indexing
ref_tag = ctx.paper_ref(papers[0])
print(f"paper_ref(papers[0]): '{ref_tag}'")
assert ref_tag.startswith("["), f"Expected [N] citation, got: {ref_tag}"

# Test each context builder
abstract_ctx = ctx.for_abstract()
assert "research_question" in abstract_ctx
assert "proposed_method" in abstract_ctx
print(f"for_abstract: {len(abstract_ctx)} chars, contains required fields")

intro_ctx = ctx.for_introduction()
assert "top_papers" in intro_ctx
assert "research_gaps" in intro_ctx
print(f"for_introduction: {len(intro_ctx)} chars")

rw_ctx = ctx.for_related_work()
assert "papers" in rw_ctx
print(f"for_related_work: {len(rw_ctx)} chars")

cmp_ctx = ctx.for_comparison()
assert "table_rows" in cmp_ctx
print(f"for_comparison: {len(cmp_ctx)} chars")

method_ctx = ctx.for_method()
assert "proposed_model" in method_ctx
print(f"for_method: {len(method_ctx)} chars")

exp_ctx = ctx.for_experiment()
assert "metrics" in exp_ctx
assert "baselines" in exp_ctx
print(f"for_experiment: {len(exp_ctx)} chars")

fw_ctx = ctx.for_future_work()
assert "research_gaps" in fw_ctx
print(f"for_future_work: {len(fw_ctx)} chars")
print("ReportContextBuilder: PASSED")


# ── Template fallbacks ────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Template section fallbacks")
print("=" * 60)

abstract_text = _template_abstract(rq, synthesis, plan)
assert "Federated ResNet-34" in abstract_text
assert "PhysioNet 2017" in abstract_text
print(f"Abstract template: {len(abstract_text.split())} words")

rw_text = _template_related_work(papers)
assert len(rw_text) > 50
assert papers[0].title[:30] in rw_text or papers[0].methods[0] in rw_text
print(f"Related work template: {len(rw_text.split())} words, {rw_text.count('[') } citations")

# Empty papers edge case
rw_empty = _template_related_work([])
assert "No papers" in rw_empty
print(f"Related work (no papers): '{rw_empty}'")

table_text = _template_comparison_table(papers)
assert "| #" in table_text        # header row present
assert "---|" in table_text       # separator row present
assert "AUC" in table_text or "N/A" in table_text
print(f"Comparison table: {table_text.count(chr(10))} lines")
print(table_text[:200])

table_empty = _template_comparison_table([])
assert "No papers" in table_empty
print(f"Table (no papers): '{table_empty}'")
print("Template fallbacks: PASSED")


# ── Template section routing ──────────────────────────────────────────────────
print()
print("=" * 60)
print("Template section routing (all 7 sections)")
print("=" * 60)

section_keys = ["abstract", "introduction", "related_work", "comparison", "method", "experiment", "future_work"]
for key in section_keys:
    content = agent._template_section(key, ctx)
    assert len(content) > 20, f"Section '{key}' returned too short content: '{content}'"
    print(f"  {key:15s}: {len(content.split()):4d} words")
print("All 7 template sections: PASSED")


# ── Title generation ──────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Title generation")
print("=" * 60)

title = agent._make_title(rq, plan)
assert len(title) > 10
assert "Federated" in title or "Cardiology" in title
print(f"Title: {title}")
print("Title generation: PASSED")


# ── Markdown assembly ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("Full Markdown assembly")
print("=" * 60)

from tools.citation import build_reference_list
refs = build_reference_list(papers[:3], repos[:1], datasets)

# Create mock sections
sections = [
    ReportSection(title=s["title"], content=agent._template_section(s["key"], ctx), order=i)
    for i, s in enumerate(_SECTIONS)
]

full_md = agent._assemble_markdown(title, sections, refs, rq)
assert "# " in full_md               # has a title
assert "## Abstract" in full_md      # has abstract
assert "## References" in full_md    # has references
assert "@article" in full_md         # has BibTeX entries
assert rq.question in full_md        # contains research question
word_count = len(full_md.split())
print(f"Full Markdown: {len(full_md)} chars, ~{word_count} words")
print(f"Sections present: {full_md.count('## ')}")
print(f"BibTeX entries: {full_md.count('@article') + full_md.count('@misc')}")
print("Markdown assembly: PASSED")


# ── FinalReport model ─────────────────────────────────────────────────────────
print()
print("=" * 60)
print("FinalReport model validation")
print("=" * 60)

report = FinalReport(
    research_question_id = rq.id,
    title                = title,
    sections             = sections,
    references           = refs,
    full_markdown        = full_md,
    word_count           = word_count,
    source_papers        = [p.pubmed_id or "" for p in papers],
    source_datasets      = [d.name for d in datasets],
    source_repos         = [r.repo_name for r in repos],
    critique_score       = 8.5,
)
assert report.word_count == word_count
assert report.critique_score == 8.5
assert len(report.sections) == 7

dumped   = report.model_dump_json()
reloaded = FinalReport.model_validate_json(dumped)
assert reloaded.research_question_id == report.research_question_id
assert reloaded.word_count == report.word_count
print(f"FinalReport: {len(report.sections)} sections, {report.word_count} words, critique_score={report.critique_score}")
print("JSON roundtrip: OK")
print("FinalReport model: PASSED")

print()
print("=" * 60)
print("All ReportAgent smoke tests PASSED")
print("=" * 60)
