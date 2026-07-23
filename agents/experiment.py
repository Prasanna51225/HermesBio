"""
agents/experiment.py
--------------------
Experiment Design Agent for the HermesBio pipeline.

Responsibility:
  Takes the most critical research gap from the SynthesisResult and designs
  a detailed, reproducible experimental protocol to address it. The output
  is a fully specified ExperimentPlan ready for the Critic Agent to validate.

Input:   SynthesisResult (gaps, key_datasets, key_repos)
         ResearchQuestion (domain context)
         Optional[ResearchTask] (DESIGN_EXPERIMENT task from Planner)
Output:  ExperimentPlan (Pydantic model)

Design philosophy:
  - Every field in ExperimentPlan must be concretely specified (no vague terms).
  - The proposed dataset MUST come from the key_datasets identified by synthesis.
  - The baseline_comparisons MUST come from methods already in the literature.
  - The timeline must be realistic (6–16 weeks) with clear weekly milestones.
  - The LLM is given rich domain context: top methods, accuracy ranges, known datasets.

Pipeline:
  1. Select the primary research gap (first gap or highest-priority)
  2. Build a context payload: gap + known methods + available datasets + repos
  3. Call Hermes LLM → raw experiment plan JSON
  4. Validate and coerce into ExperimentPlan model
  5. Fallback: template-driven plan generation if LLM fails
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from agents.base import BaseAgent, system_msg, user_msg
from agents.planner import ResearchTask
from models.schemas import (
    ExperimentPlan,
    ResearchQuestion,
    SynthesisResult,
    TimelineEntry,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_EXPERIMENT_SYSTEM = """\
You are an expert biomedical AI researcher. Design a rigorous, reproducible \
machine learning experiment to address a specific research gap in biomedical AI.

Your output MUST be a single JSON object matching this schema exactly:
{
  "objective": "<clear, measurable experimental objective — 1-2 sentences>",
  "proposed_dataset": "<exact dataset name to use>",
  "model_architecture": "<specific model name, e.g. ResNet-34, BERT-base, U-Net>",
  "loss_function": "<specific loss, e.g. Focal Loss, Binary Cross-Entropy, Dice Loss>",
  "optimizer": "<optimizer, e.g. AdamW, SGD with momentum>",
  "learning_rate": <float, e.g. 0.001>,
  "batch_size": <integer>,
  "epochs": <integer>,
  "evaluation_metrics": ["metric1", "metric2", ...],
  "baseline_comparisons": ["method1", "method2", ...],
  "hardware_requirements": "<e.g. 1x NVIDIA A100 40GB or 2x RTX 3090>",
  "expected_outcome": "<hypothesis about what the experiment will show>",
  "timeline": [
    {"week": 1, "milestone": "<specific deliverable>"},
    {"week": 2, "milestone": "<specific deliverable>"},
    ...
  ]
}

## Rules:
- objective: Must directly address the research gap. Be specific — name the gap.
- proposed_dataset: Must be one of the datasets listed in the context. Use exact name.
- model_architecture: Name a specific, well-known architecture. No vague terms.
- loss_function: Choose based on the task type (classification/segmentation/regression).
- optimizer: Include scheduler if relevant (e.g. "AdamW with cosine annealing").
- learning_rate: Typical range: 1e-5 to 1e-2.
- batch_size: Typically 16, 32, 64, or 128.
- epochs: Realistic for the dataset size (20-200).
- evaluation_metrics: 3-6 metrics appropriate for the task.
- baseline_comparisons: 3-5 existing methods from the literature context.
- timeline: 8-14 weeks. Each milestone must be a concrete, verifiable deliverable.
- Respond with ONLY valid JSON. No preamble. No explanation.
"""


def _build_experiment_prompt(
    rq:       ResearchQuestion,
    synthesis: SynthesisResult,
    gap:      str,
) -> str:
    """Build the user-turn prompt with rich synthesis context."""
    import json

    # Top methods from synthesis advantages
    top_methods = [a.description[:100] for a in synthesis.advantages[:4]]

    # Disadvantages / known limitations
    limitations = [d.description[:100] for d in synthesis.disadvantages[:3]]

    context = {
        "research_question":    rq.question,
        "domain":               rq.domain or "biomedical",
        "primary_gap":          gap,
        "all_gaps":             synthesis.research_gaps,
        "known_advantages":     top_methods,
        "known_limitations":    limitations,
        "common_findings":      synthesis.common_findings[:5],
        "available_datasets":   synthesis.key_datasets,
        "available_repos":      synthesis.key_repos[:5],
        "contradictions_found": synthesis.contradictions[:3],
    }

    return (
        f"=== EVIDENCE SYNTHESIS CONTEXT ===\n"
        f"{json.dumps(context, indent=2)}\n\n"
        f"PRIMARY RESEARCH GAP TO ADDRESS:\n{gap}\n\n"
        "Design the experiment now."
    )


# ---------------------------------------------------------------------------
# Experiment Design Agent
# ---------------------------------------------------------------------------

class ExperimentAgent(BaseAgent):
    """
    Designs a concrete experimental protocol to address a research gap.

    Usage:
        agent = ExperimentAgent()
        plan  = await agent.run(
            synthesis=synthesis_result,
            research_question=rq,
        )
    """

    AGENT_NAME = "ExperimentAgent"

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault("temperature", 0.4)   # slight creativity for novel designs
        kwargs.setdefault("max_tokens",  3000)
        super().__init__(**kwargs)

    async def run(                                      # type: ignore[override]
        self,
        synthesis:         SynthesisResult,
        research_question: ResearchQuestion,
        task:              Optional[ResearchTask] = None,
        gap_index:         int = 0,
    ) -> ExperimentPlan:
        """
        Design an experiment to address the primary research gap.

        Args:
            synthesis:         SynthesisResult from SynthesisAgent.
            research_question: Original ResearchQuestion.
            task:              Optional DESIGN_EXPERIMENT ResearchTask.
            gap_index:         Index of the research gap to address (default: 0 = most critical).

        Returns:
            ExperimentPlan with fully specified protocol.
        """
        label = task.title if task else research_question.question[:60]
        self._log_start(label)

        # 1. Select primary gap
        gap = self._select_gap(synthesis, gap_index)
        self.log.info("Addressing gap: %s", gap[:80])

        # 2. LLM-based experiment design
        try:
            raw = await self.call_llm_json([
                system_msg(_EXPERIMENT_SYSTEM),
                user_msg(_build_experiment_prompt(research_question, synthesis, gap)),
            ])
            plan = self._parse_plan(raw, research_question, synthesis)

        except Exception as exc:
            self.log.error("LLM experiment design failed: %s — using template", exc)
            plan = self._template_plan(research_question, synthesis, gap)

        self._log_done(
            f"Plan: {plan.model_architecture} | "
            f"dataset={plan.proposed_dataset} | "
            f"timeline={len(plan.timeline)} weeks"
        )
        return plan

    # ------------------------------------------------------------------
    # Gap selection
    # ------------------------------------------------------------------

    def _select_gap(self, synthesis: SynthesisResult, index: int) -> str:
        """Select the research gap at `index`, with safe fallback."""
        gaps = synthesis.research_gaps
        if not gaps:
            return (
                "No specific research gap was identified in the synthesis. "
                "Design a comprehensive baseline comparison experiment."
            )
        return gaps[min(index, len(gaps) - 1)]

    # ------------------------------------------------------------------
    # LLM output parsing
    # ------------------------------------------------------------------

    def _parse_plan(
        self,
        raw:       Dict[str, Any],
        rq:        ResearchQuestion,
        synthesis: SynthesisResult,
    ) -> ExperimentPlan:
        """
        Validate and coerce the raw LLM JSON into an ExperimentPlan model.
        Applies fallback values for any missing or invalid fields.
        """
        # Timeline
        timeline: List[TimelineEntry] = []
        for entry in raw.get("timeline", []):
            try:
                timeline.append(TimelineEntry(
                    week      = int(entry.get("week", 1)),
                    milestone = str(entry.get("milestone", "TBD")),
                ))
            except Exception:
                pass

        # If LLM provided no timeline, generate a default one
        if not timeline:
            timeline = self._default_timeline()

        # Learning rate coercion
        lr_raw = raw.get("learning_rate")
        lr: Optional[float] = None
        if lr_raw is not None:
            try:
                lr = float(lr_raw)
                if not (1e-7 <= lr <= 1.0):
                    lr = 1e-3   # safe default
            except (TypeError, ValueError):
                lr = 1e-3

        # Dataset fallback
        dataset = raw.get("proposed_dataset", "")
        if not dataset and synthesis.key_datasets:
            dataset = synthesis.key_datasets[0]
        elif not dataset:
            dataset = "PhysioNet Open Dataset"

        return ExperimentPlan(
            research_question_id  = rq.id,
            objective             = raw.get("objective",          self._default_objective(rq)),
            proposed_dataset      = dataset,
            model_architecture    = raw.get("model_architecture", "ResNet-34"),
            loss_function         = raw.get("loss_function",      "Focal Loss (gamma=2)"),
            optimizer             = raw.get("optimizer",          "AdamW"),
            learning_rate         = lr,
            batch_size            = self._safe_int(raw.get("batch_size"), 32),
            epochs                = self._safe_int(raw.get("epochs"),     100),
            evaluation_metrics    = raw.get("evaluation_metrics",  ["AUC-ROC", "F1-Score", "Sensitivity", "Specificity"]),
            baseline_comparisons  = raw.get("baseline_comparisons", []),
            hardware_requirements = raw.get("hardware_requirements", "1x NVIDIA RTX 3090 (24GB)"),
            expected_outcome      = raw.get("expected_outcome"),
            timeline              = timeline,
        )

    # ------------------------------------------------------------------
    # Template-driven fallback
    # ------------------------------------------------------------------

    # Map domain to standard ML task settings
    _DOMAIN_DEFAULTS: Dict[str, Dict[str, Any]] = {
        "cardiology": {
            "model":    "ResNet-34",
            "loss":     "Binary Focal Loss (gamma=2, alpha=0.25)",
            "opt":      "AdamW (weight_decay=1e-2)",
            "lr":       1e-3,
            "bs":       64,
            "epochs":   100,
            "metrics":  ["AUC-ROC", "F1-Score", "Sensitivity", "Specificity", "Precision"],
            "baselines": ["SVM + hand-crafted features", "Random Forest", "Standard CNN"],
            "hw":       "1x NVIDIA RTX 3090 (24GB)",
        },
        "oncology": {
            "model":    "U-Net with ResNet-50 encoder",
            "loss":     "Dice Loss + Binary Cross-Entropy",
            "opt":      "AdamW with cosine annealing",
            "lr":       3e-4,
            "bs":       16,
            "epochs":   150,
            "metrics":  ["Dice Score", "IoU", "Sensitivity", "Specificity", "HD95"],
            "baselines": ["nnU-Net", "TransUNet", "Swin-UNet"],
            "hw":       "2x NVIDIA A100 (40GB)",
        },
        "radiology": {
            "model":    "DenseNet-121",
            "loss":     "Binary Cross-Entropy with class weighting",
            "opt":      "Adam (lr=1e-4)",
            "lr":       1e-4,
            "bs":       32,
            "epochs":   80,
            "metrics":  ["AUC-ROC", "Accuracy", "F1-Score", "Precision", "Recall"],
            "baselines": ["CheXNet", "ResNet-50", "EfficientNet-B4"],
            "hw":       "1x NVIDIA A100 (40GB)",
        },
        "genomics": {
            "model":    "Graph Attention Network (GAT)",
            "loss":     "Cross-Entropy with label smoothing",
            "opt":      "Adam (lr=5e-4)",
            "lr":       5e-4,
            "bs":       32,
            "epochs":   200,
            "metrics":  ["AUC-ROC", "AUPR", "F1-Score", "MCC"],
            "baselines": ["Random Forest", "XGBoost", "MLP baseline"],
            "hw":       "1x NVIDIA RTX 3090 (24GB)",
        },
        "nlp": {
            "model":    "BioBERT-base (fine-tuned)",
            "loss":     "Cross-Entropy",
            "opt":      "AdamW (linear warmup)",
            "lr":       2e-5,
            "bs":       16,
            "epochs":   10,
            "metrics":  ["F1-Score", "Precision", "Recall", "Exact Match"],
            "baselines": ["BERT-base", "ClinicalBERT", "BioBERT"],
            "hw":       "1x NVIDIA A100 (40GB)",
        },
    }

    _TIMELINE_TEMPLATE = [
        (1,  "Literature review finalisation, environment setup, and baseline code review"),
        (2,  "Dataset acquisition, preprocessing pipeline implementation, and quality checks"),
        (3,  "Baseline model implementation and first training run (sanity check)"),
        (4,  "Hyperparameter search (learning rate, batch size, regularisation)"),
        (5,  "Proposed model architecture implementation"),
        (6,  "Initial training of proposed model; ablation study design"),
        (7,  "Full training run on complete dataset; ablation experiments"),
        (8,  "Evaluation against all baselines; statistical significance testing"),
        (9,  "Explainability analysis (Grad-CAM / SHAP)"),
        (10, "Error analysis and failure case investigation"),
        (11, "Results visualisation, figure preparation, and manuscript draft"),
        (12, "Internal review, revision, and final submission preparation"),
    ]

    def _template_plan(
        self,
        rq:        ResearchQuestion,
        synthesis: SynthesisResult,
        gap:       str,
    ) -> ExperimentPlan:
        """Generate a fully specified plan from domain-matched templates."""
        domain  = (rq.domain or "cardiology").lower()
        defaults = self._DOMAIN_DEFAULTS.get(domain, self._DOMAIN_DEFAULTS["cardiology"])

        dataset = synthesis.key_datasets[0] if synthesis.key_datasets else "PhysioNet Dataset"

        # Build baseline list from synthesis + template
        baselines = defaults["baselines"].copy()
        for adv in synthesis.advantages[:2]:
            method_hint = adv.description.split()[0]
            if method_hint not in baselines:
                baselines.insert(0, method_hint)
        baselines = baselines[:5]

        return ExperimentPlan(
            research_question_id  = rq.id,
            objective             = self._default_objective(rq, gap),
            proposed_dataset      = dataset,
            model_architecture    = defaults["model"],
            loss_function         = defaults["loss"],
            optimizer             = defaults["opt"],
            learning_rate         = defaults["lr"],
            batch_size            = defaults["bs"],
            epochs                = defaults["epochs"],
            evaluation_metrics    = defaults["metrics"],
            baseline_comparisons  = baselines,
            hardware_requirements = defaults["hw"],
            expected_outcome      = (
                f"The proposed {defaults['model']} is expected to outperform existing baselines "
                f"by addressing: {gap[:120]}."
            ),
            timeline              = self._default_timeline(),
        )

    def _default_objective(
        self,
        rq:  ResearchQuestion,
        gap: Optional[str] = None,
    ) -> str:
        base = f"Investigate and address the following gap in {rq.domain or 'biomedical AI'}: "
        return base + (gap[:200] if gap else rq.question[:200])

    def _default_timeline(self) -> List[TimelineEntry]:
        return [
            TimelineEntry(week=w, milestone=m)
            for w, m in self._TIMELINE_TEMPLATE
        ]

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_int(value: Any, default: int) -> int:
        """Coerce a value to int with a safe fallback."""
        try:
            v = int(value)
            return v if v > 0 else default
        except (TypeError, ValueError):
            return default
