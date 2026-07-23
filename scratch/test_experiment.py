"""
Smoke tests for agents/experiment.py — no LLM calls needed.
Run from project root: .\\venv\\Scripts\\python.exe scratch\\test_experiment.py
"""
import sys, os
sys.path.insert(0, os.path.abspath("."))

os.environ["PUBMED_MOCK"] = "true"
os.environ["GITHUB_MOCK"] = "true"

from models.schemas import (
    ResearchQuestion, ExperimentPlan, SynthesisResult,
    Finding, EvidenceLevel, TimelineEntry
)
from agents.experiment import ExperimentAgent
from agents.synthesis import EvidencePreprocessor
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
pre    = EvidencePreprocessor(papers, [], repos)
synthesis = SynthesisResult(
    research_question_id = rq.id,
    advantages = [
        Finding(description="ResNet-50 achieves high AUC-ROC for AF detection.", evidence_level=EvidenceLevel.HIGH),
        Finding(description="Transformer-based models show strong multi-label performance.", evidence_level=EvidenceLevel.HIGH),
    ],
    disadvantages = [
        Finding(description="Models show high variance across different hospital datasets.", evidence_level=EvidenceLevel.MEDIUM),
    ],
    common_findings = [
        "Deep CNNs consistently outperform hand-crafted feature methods.",
        "PhysioNet 2017 is the most commonly used benchmark.",
    ],
    contradictions = [
        "ResNet accuracy varies from 91% to 97% across studies on same dataset."
    ],
    research_gaps = [
        "No federated learning approach tested for multi-center ECG AF detection.",
        "Lack of lightweight models deployable on edge/wearable devices.",
        "No study compares all SOTA methods on a unified benchmark.",
    ],
    key_datasets = ["PhysioNet 2017 AF Challenge", "PTB-XL ECG Dataset", "MIT-BIH Arrhythmia Database"],
    key_repos    = ["awni/ecg", "antonior92/automatic-ecg-diagnosis", "helme/ecg_ptbxl_benchmarking"],
)

agent = ExperimentAgent()

# ── Gap selection ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Gap selection")
print("=" * 60)

gap0 = agent._select_gap(synthesis, 0)
gap1 = agent._select_gap(synthesis, 1)
gapX = agent._select_gap(synthesis, 999)  # out-of-bounds

assert gap0 == synthesis.research_gaps[0]
assert gap1 == synthesis.research_gaps[1]
assert gapX == synthesis.research_gaps[-1]   # clamps to last
print(f"gap[0]: {gap0[:70]}")
print(f"gap[1]: {gap1[:70]}")
print(f"gap[999] (clamped): {gapX[:70]}")

# Empty gaps
empty_synth = SynthesisResult(research_question_id=rq.id)
empty_gap   = agent._select_gap(empty_synth, 0)
assert "No specific research gap" in empty_gap
print("Empty gap fallback: OK")
print("Gap selection: PASSED")


# ── Template plan — cardiology ────────────────────────────────────────────────
print()
print("=" * 60)
print("Template plan — cardiology domain")
print("=" * 60)

plan = agent._template_plan(rq, synthesis, gap0)

assert isinstance(plan, ExperimentPlan)
assert plan.research_question_id == rq.id
assert plan.proposed_dataset in synthesis.key_datasets
assert plan.model_architecture == "ResNet-34"
assert plan.learning_rate is not None
assert 0 < plan.learning_rate < 1
assert plan.batch_size > 0
assert plan.epochs > 0
assert len(plan.evaluation_metrics) >= 3
assert len(plan.baseline_comparisons) >= 2
assert len(plan.timeline) == 12

print(f"Objective (first 80 chars): {plan.objective[:80]}")
print(f"Model: {plan.model_architecture}")
print(f"Loss:  {plan.loss_function}")
print(f"Optimizer: {plan.optimizer}")
print(f"LR={plan.learning_rate}, BS={plan.batch_size}, Epochs={plan.epochs}")
print(f"Metrics: {plan.evaluation_metrics}")
print(f"Baselines: {plan.baseline_comparisons}")
print(f"Hardware: {plan.hardware_requirements}")
print(f"Timeline ({len(plan.timeline)} weeks):")
for t in plan.timeline[:4]:
    print(f"  Week {t.week:2d}: {t.milestone[:60]}")
print("  ...")
print("Template plan (cardiology): PASSED")


# ── Template plan — different domains ─────────────────────────────────────────
print()
print("=" * 60)
print("Template plan — domain coverage")
print("=" * 60)

for domain in ["oncology", "radiology", "genomics", "nlp", "unknown_domain"]:
    rq_d = ResearchQuestion(
        question=f"Research question for {domain}",
        domain=domain,
        keywords=[domain],
        max_papers=10,
    )
    p = agent._template_plan(rq_d, synthesis, "test gap")
    assert len(p.timeline) == 12
    assert p.proposed_dataset in synthesis.key_datasets
    print(f"  {domain:15s}: model={p.model_architecture:30s} lr={p.learning_rate}")

print("Domain coverage: PASSED")


# ── LLM parse path ────────────────────────────────────────────────────────────
print()
print("=" * 60)
print("LLM output parse path")
print("=" * 60)

mock_llm_output = {
    "objective":            "Train a federated ResNet-34 on PhysioNet 2017 AF data to detect AF without sharing raw ECG records.",
    "proposed_dataset":     "PhysioNet 2017 AF Challenge",
    "model_architecture":   "Federated ResNet-34",
    "loss_function":        "Focal Loss (gamma=2, alpha=0.25)",
    "optimizer":            "FedAdam with lr=1e-3",
    "learning_rate":        0.001,
    "batch_size":           64,
    "epochs":               80,
    "evaluation_metrics":   ["AUC-ROC", "Sensitivity", "Specificity", "F1-Score", "PPV"],
    "baseline_comparisons": ["Centralised ResNet-34", "SVM + hand-crafted features", "LSTM baseline"],
    "hardware_requirements": "4x NVIDIA RTX 3090 (federated simulation on single node)",
    "expected_outcome":     "Federated model achieves within 2% AUC of centralised baseline while preserving privacy.",
    "timeline": [
        {"week": 1,  "milestone": "Federated learning framework setup (PySyft or Flower)"},
        {"week": 2,  "milestone": "Data partitioning simulation across N=10 virtual clients"},
        {"week": 4,  "milestone": "Baseline centralised model training complete"},
        {"week": 6,  "milestone": "Federated training round 1: convergence check"},
        {"week": 8,  "milestone": "Full federated training with differential privacy"},
        {"week": 10, "milestone": "Comparison vs centralised; statistical significance tests"},
        {"week": 12, "milestone": "Manuscript draft and submission"},
    ],
}

parsed = agent._parse_plan(mock_llm_output, rq, synthesis)

assert parsed.research_question_id == rq.id
assert parsed.model_architecture    == "Federated ResNet-34"
assert parsed.proposed_dataset      == "PhysioNet 2017 AF Challenge"
assert parsed.learning_rate         == 0.001
assert parsed.batch_size            == 64
assert parsed.epochs                == 80
assert len(parsed.timeline)         == 7
assert parsed.timeline[0].week      == 1
assert "Federated" in parsed.timeline[0].milestone
print(f"Parsed model: {parsed.model_architecture}")
print(f"Parsed timeline: {len(parsed.timeline)} entries")
print(f"Parsed metrics: {parsed.evaluation_metrics}")
print("LLM output parse path: PASSED")


# ── JSON roundtrip ─────────────────────────────────────────────────────────────
dumped   = plan.model_dump_json()
reloaded = ExperimentPlan.model_validate_json(dumped)
assert reloaded.research_question_id == plan.research_question_id
assert len(reloaded.timeline) == len(plan.timeline)
print()
print("JSON roundtrip: OK")


# ── _safe_int edge cases ────────────────────────────────────────────────────────
assert ExperimentAgent._safe_int(32,    16) == 32
assert ExperimentAgent._safe_int(None,  16) == 16
assert ExperimentAgent._safe_int("64",  16) == 64
assert ExperimentAgent._safe_int(-5,    16) == 16
assert ExperimentAgent._safe_int("bad", 16) == 16
print("_safe_int edge cases: OK")

print()
print("=" * 60)
print("All ExperimentAgent smoke tests PASSED")
print("=" * 60)
