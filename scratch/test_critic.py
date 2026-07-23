"""
Smoke tests for agents/critic.py — no LLM calls needed.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_critic.py
"""
import sys, os
sys.path.insert(0, os.path.abspath("."))
os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

from models.schemas import (
    ResearchQuestion, CritiqueResult, CritiqueDecision, CritiqueIssue,
    ExperimentPlan, SynthesisResult, Finding, EvidenceLevel, TimelineEntry
)
from agents.critic import CriticAgent, PASS_THRESHOLD
from tools.pubmed import _mock_papers
from tools.github import _mock_repos

# ── Fixtures ────────────────────────────────────────────────────────────────
rq = ResearchQuestion(
    question="What deep learning methods best detect atrial fibrillation from ECG signals?",
    domain="cardiology",
    keywords=["atrial fibrillation", "deep learning", "ECG"],
    max_papers=20,
)

papers   = _mock_papers("atrial fibrillation deep learning", max_results=5)
repos    = _mock_repos("ECG deep learning", max_results=3)

synthesis = SynthesisResult(
    research_question_id=rq.id,
    advantages=[
        Finding(description="ResNet-50 achieves AUC-ROC of 97.3% on PhysioNet 2017.",
                evidence_level=EvidenceLevel.HIGH, supporting_paper_ids=["38000000"]),
        Finding(description="Transformer models show multi-label performance gains.",
                evidence_level=EvidenceLevel.HIGH),
    ],
    disadvantages=[
        Finding(description="High variance across hospital datasets for ResNet models.",
                evidence_level=EvidenceLevel.MEDIUM),
    ],
    common_findings=[
        "Deep CNNs outperform hand-crafted feature methods.",
        "PhysioNet 2017 is the most commonly used benchmark.",
        "Attention mechanisms improve interpretability.",
    ],
    contradictions=[
        "ResNet accuracy varies 91%-97% across studies on PhysioNet 2017.",
        "Transformer vs CNN superiority is debated across studies.",
    ],
    research_gaps=[
        "No federated learning approach tested for multi-center ECG AF detection.",
        "Lack of lightweight models deployable on edge/wearable devices.",
        "No direct comparison of all SOTA methods on a unified benchmark.",
    ],
    key_datasets=["PhysioNet 2017 AF Challenge", "PTB-XL ECG Dataset"],
    key_repos=["awni/ecg", "antonior92/automatic-ecg-diagnosis"],
)

GOOD_TIMELINE = [TimelineEntry(week=i, milestone=f"Detailed milestone for week {i} activities") for i in range(1, 13)]

good_plan = ExperimentPlan(
    research_question_id=rq.id,
    objective="Investigate federated deep learning for multi-center ECG-based AF detection without sharing raw patient data.",
    proposed_dataset="PhysioNet 2017 AF Challenge",
    model_architecture="Federated ResNet-34",
    loss_function="Binary Focal Loss (gamma=2)",
    optimizer="FedAdam",
    learning_rate=0.001,
    batch_size=64,
    epochs=80,
    evaluation_metrics=["AUC-ROC", "F1-Score", "Sensitivity", "Specificity", "Precision"],
    baseline_comparisons=["Centralised ResNet-34", "SVM + hand-crafted features", "Standard CNN"],
    hardware_requirements="4x NVIDIA RTX 3090",
    expected_outcome="Federated model achieves within 2% of centralised baseline, resolving the privacy-utility contradiction.",
    timeline=GOOD_TIMELINE,
)

agent = CriticAgent()

print("=" * 60)
print("Stage 1: Good plan — should have FEW issues")
print("=" * 60)

issues, score = agent._stage1_checks(synthesis, good_plan, papers, rq)
print(f"Score: {score}/10.0")
print(f"Issues ({len(issues)}):")
for i in issues:
    print(f"  [{i.severity}] {i.category}: {i.description[:70]}")
assert score >= PASS_THRESHOLD, f"Good plan should score >= {PASS_THRESHOLD}, got {score}"
print("Good plan Stage 1: PASSED")


print()
print("=" * 60)
print("Stage 1: Bad plan — should have MANY issues and FAIL")
print("=" * 60)

bad_plan = ExperimentPlan(
    research_question_id=rq.id,
    objective="Do some deep learning experiment.",  # vague, no gap coverage
    proposed_dataset="Random Kaggle Dataset",       # not in synthesis.key_datasets
    model_architecture="",                           # missing
    loss_function="MSE",                             # wrong for classification
    optimizer="Adam",
    learning_rate=0.001,
    batch_size=32,
    epochs=5,
    evaluation_metrics=["RMSE"],                     # regression metric for classification
    baseline_comparisons=["Baseline A"],             # only 1 baseline
    hardware_requirements="CPU only",
    timeline=[TimelineEntry(week=1, milestone="Do stuff"), TimelineEntry(week=2, milestone="Finish")],  # too short + vague
)

bad_issues, bad_score = agent._stage1_checks(synthesis, bad_plan, papers[:1], rq)  # only 1 paper
print(f"Score: {bad_score}/10.0")
print(f"Issues ({len(bad_issues)}):")
for i in bad_issues:
    print(f"  [{i.severity:8s}] {i.category}: {i.description[:70]}")

assert bad_score < PASS_THRESHOLD, f"Bad plan should score < {PASS_THRESHOLD}, got {bad_score}"
assert any(i.category == "dataset_mismatch" for i in bad_issues), "Should flag dataset mismatch"
assert any(i.category == "methodological_flaw" for i in bad_issues), "Should flag methodological flaw"
assert any(i.category == "missing_evidence" for i in bad_issues), "Should flag missing evidence"
print("Bad plan Stage 1: PASSED (correctly flagged multiple issues)")


print()
print("=" * 60)
print("Stage 1 only result (LLM fallback)")
print("=" * 60)

# PASS result
pass_result = agent._stage1_only_result(rq, issues, score, iteration=1)
assert pass_result.decision == CritiqueDecision.PASS, f"Expected PASS, got {pass_result.decision}"
assert pass_result.retry_instructions is None
print(f"Pass result: decision={pass_result.decision.value}, score={pass_result.overall_score}")

# FAIL result
fail_result = agent._stage1_only_result(rq, bad_issues, bad_score, iteration=2)
assert fail_result.decision == CritiqueDecision.FAIL
assert fail_result.retry_instructions is not None
assert "address" in fail_result.retry_instructions.lower()
print(f"Fail result: decision={fail_result.decision.value}, score={fail_result.overall_score}")
print(f"Retry instructions (first 120 chars): {fail_result.retry_instructions[:120]}")
print("Stage 1 only results: PASSED")


print()
print("=" * 60)
print("LLM output parse path")
print("=" * 60)

mock_llm = {
    "overall_score": 7.5,
    "strengths": [
        "Federated approach directly addresses the research gap.",
        "Strong baseline comparisons including centralised equivalent.",
    ],
    "issues": [
        {
            "category": "feasibility",
            "description": "Federated training on 4x RTX 3090 may be insufficient for large-scale simulation.",
            "severity": "medium",
            "suggested_fix": "Consider using a cloud A100 instance or reduce number of simulated clients.",
        }
    ],
    "retry_instructions": None,
}

parsed = agent._parse_result(mock_llm, rq, issues, score, iteration=1)
assert parsed.decision == CritiqueDecision.PASS
assert len(parsed.strengths) == 2
assert len(parsed.issues) == len(issues) + 1   # stage1 + 1 LLM issue
print(f"Parsed: decision={parsed.decision.value}, score={parsed.overall_score}")
print(f"Total issues: {len(parsed.issues)} (stage1={len(issues)} + LLM=1)")
print(f"Strengths: {parsed.strengths}")
print("LLM parse path: PASSED")


print()
print("=" * 60)
print("Utility helpers")
print("=" * 60)

# Task type inference
from agents.experiment import ExperimentAgent
cardio_plan = ExperimentAgent()._template_plan(rq, synthesis, "gap")
inferred = CriticAgent._infer_task_type(cardio_plan)
print(f"Task type inferred for cardiology plan: {inferred}")
assert inferred == "classification"

# Retry instruction generator
retry = CriticAgent._generate_retry_instructions(bad_issues)
print(f"Retry instructions ({len(retry)} chars): {retry[:150]}")
assert "CRITICAL" in retry or "HIGH" in retry

# is_passing
assert CriticAgent.is_passing(pass_result) is True
assert CriticAgent.is_passing(fail_result) is False
print("Utility helpers: PASSED")


print()
print("=" * 60)
print("JSON roundtrip")
print("=" * 60)
dumped   = pass_result.model_dump_json()
reloaded = CritiqueResult.model_validate_json(dumped)
assert reloaded.decision == pass_result.decision
assert reloaded.overall_score == pass_result.overall_score
print("JSON roundtrip: OK")

print()
print("=" * 60)
print("All CriticAgent smoke tests PASSED")
print("=" * 60)
