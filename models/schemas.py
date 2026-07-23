"""
models/schemas.py
-----------------
Core Pydantic v2 data models for the HermesBio Autonomous Biomedical Research Agent.

These schemas define the canonical data structures that flow through every stage
of the 9-agent pipeline:
  ResearchQuestion → Paper / Dataset / CodeRepo
    → SynthesisResult → ExperimentPlan → CritiqueResult
      → MemoryContext → FinalReport
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, HttpUrl


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    """Lifecycle states for a research job tracked in Redis."""
    PENDING      = "pending"
    PLANNING     = "planning"
    LITERATURE   = "literature"
    DATASETS     = "datasets"
    CODE         = "code"
    SYNTHESIS    = "synthesis"
    EXPERIMENT   = "experiment"
    CRITIQUE     = "critique"
    MEMORY       = "memory"
    REPORT       = "report"
    COMPLETED    = "completed"
    FAILED       = "failed"


class CritiqueDecision(str, Enum):
    """Final verdict from the Critic Agent."""
    PASS = "pass"
    FAIL = "fail"


class EvidenceLevel(str, Enum):
    """Qualitative evidence strength for a finding."""
    HIGH   = "high"
    MEDIUM = "medium"
    LOW    = "low"


# ---------------------------------------------------------------------------
# 1. ResearchQuestion
# ---------------------------------------------------------------------------

class ResearchQuestion(BaseModel):
    """
    Entry-point model: user-supplied research question that drives the entire
    agentic pipeline.
    """
    id: UUID = Field(default_factory=uuid4, description="Unique job identifier.")
    question: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="The biomedical research question in natural language.",
        examples=["What deep-learning methods best detect atrial fibrillation from ECG?"],
    )
    domain: Optional[str] = Field(
        None,
        description="Optional biomedical domain hint (e.g. 'cardiology', 'oncology').",
    )
    keywords: List[str] = Field(
        default_factory=list,
        description="Optional list of MeSH terms or keywords to seed searches.",
    )
    max_papers: int = Field(
        default=20,
        ge=1,
        le=200,
        description="Maximum number of papers the Literature Agent should retrieve.",
    )
    created_at: datetime = Field(default_factory=datetime.utcnow)

    model_config = {"json_schema_extra": {"example": {
        "question": "What are the best deep-learning approaches for ECG-based AF detection?",
        "domain": "cardiology",
        "keywords": ["atrial fibrillation", "deep learning", "ECG"],
        "max_papers": 30,
    }}}


# ---------------------------------------------------------------------------
# 2. Paper
# ---------------------------------------------------------------------------

class PaperAuthor(BaseModel):
    """Author name + optional ORCID."""
    name: str
    orcid: Optional[str] = None


class Paper(BaseModel):
    """
    A biomedical paper retrieved by the Literature Agent (via PubMed or similar).
    """
    pubmed_id: Optional[str] = Field(None, description="PubMed ID (PMID).")
    doi: Optional[str] = Field(None, description="Digital Object Identifier.")
    title: str
    authors: List[PaperAuthor] = Field(default_factory=list)
    abstract: Optional[str] = None
    journal: Optional[str] = None
    publication_year: Optional[int] = None
    methods: List[str] = Field(
        default_factory=list,
        description="Key methods/models used in the paper (e.g. 'ResNet-50', 'Transformer').",
    )
    datasets_used: List[str] = Field(
        default_factory=list,
        description="Datasets the paper trained/evaluated on.",
    )
    reported_accuracy: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Primary performance metric reported (0–1 scale).",
    )
    reported_metric_name: Optional[str] = Field(
        None,
        description="Name of the metric (e.g. 'AUC-ROC', 'F1', 'Accuracy').",
    )
    full_text_url: Optional[HttpUrl] = None
    evidence_level: EvidenceLevel = EvidenceLevel.MEDIUM
    citations: int = Field(default=0, ge=0)
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 3. Dataset
# ---------------------------------------------------------------------------

class Dataset(BaseModel):
    """
    A publicly available biomedical dataset found by the Dataset Agent.
    Sources: PhysioNet, Kaggle, UCI ML Repo, etc.
    """
    name: str
    source: str = Field(description="Platform/repository name (e.g. 'PhysioNet', 'Kaggle').")
    url: HttpUrl
    description: Optional[str] = None
    size_mb: Optional[float] = Field(None, ge=0, description="Approximate size in MB.")
    num_samples: Optional[int] = Field(None, ge=0)
    modality: Optional[str] = Field(
        None,
        description="Data type (e.g. 'ECG', 'MRI', 'genomics', 'EHR').",
    )
    license: Optional[str] = Field(None, description="Data license (e.g. 'CC BY 4.0').")
    tasks: List[str] = Field(
        default_factory=list,
        description="Suitable ML tasks (e.g. 'classification', 'segmentation').",
    )
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 4. CodeRepo
# ---------------------------------------------------------------------------

class CodeRepo(BaseModel):
    """
    A GitHub (or similar) code repository ranked by the Code Agent.
    """
    repo_name: str = Field(description="Full repo slug, e.g. 'user/repo'.")
    url: HttpUrl
    description: Optional[str] = None
    stars: int = Field(default=0, ge=0)
    forks: int = Field(default=0, ge=0)
    language: Optional[str] = None
    license: Optional[str] = None
    last_updated: Optional[datetime] = None
    topics: List[str] = Field(default_factory=list)
    relevance_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Computed relevance score [0, 1] assigned by the Code Agent.",
    )
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 5. SynthesisResult
# ---------------------------------------------------------------------------

class Finding(BaseModel):
    """A single synthesised finding with its evidence level."""
    description: str
    evidence_level: EvidenceLevel = EvidenceLevel.MEDIUM
    supporting_paper_ids: List[str] = Field(default_factory=list)


class SynthesisResult(BaseModel):
    """
    Output of the Evidence Synthesis Agent.
    Aggregates findings from Literature, Dataset, and Code agents.
    """
    research_question_id: UUID
    advantages: List[Finding] = Field(
        default_factory=list,
        description="Consistent advantages/strengths found across the literature.",
    )
    disadvantages: List[Finding] = Field(
        default_factory=list,
        description="Limitations and weaknesses observed.",
    )
    common_findings: List[str] = Field(
        default_factory=list,
        description="Methods or results that appear repeatedly across papers.",
    )
    contradictions: List[str] = Field(
        default_factory=list,
        description="Conflicting results or claims between papers.",
    )
    research_gaps: List[str] = Field(
        default_factory=list,
        description="Unanswered questions or under-explored directions.",
    )
    key_datasets: List[str] = Field(
        default_factory=list,
        description="Most relevant datasets identified.",
    )
    key_repos: List[str] = Field(
        default_factory=list,
        description="Most relevant code repositories identified.",
    )
    synthesised_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 6. ExperimentPlan
# ---------------------------------------------------------------------------

class TimelineEntry(BaseModel):
    """A single milestone in the experiment timeline."""
    week: int = Field(ge=1)
    milestone: str


class ExperimentPlan(BaseModel):
    """
    Output of the Experiment Design Agent.
    Translates a research gap into a concrete experimental protocol.
    """
    research_question_id: UUID
    objective: str = Field(description="Clear, measurable experimental objective.")
    proposed_dataset: str = Field(description="Dataset recommended for the experiment.")
    model_architecture: str = Field(description="Proposed ML model / architecture.")
    loss_function: str
    optimizer: str
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    evaluation_metrics: List[str] = Field(
        default_factory=list,
        description="Metrics to report (e.g. ['AUC-ROC', 'F1', 'Sensitivity']).",
    )
    baseline_comparisons: List[str] = Field(
        default_factory=list,
        description="Existing methods to compare against.",
    )
    timeline: List[TimelineEntry] = Field(
        default_factory=list,
        description="Week-by-week experimental timeline.",
    )
    hardware_requirements: Optional[str] = None
    expected_outcome: Optional[str] = None
    designed_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 7. CritiqueResult
# ---------------------------------------------------------------------------

class CritiqueIssue(BaseModel):
    """A specific problem found by the Critic Agent."""
    category: str = Field(
        description="Issue category: 'hallucination', 'missing_evidence', "
                    "'methodological_flaw', 'dataset_mismatch', etc."
    )
    description: str
    severity: str = Field(
        default="medium",
        description="Severity level: 'low', 'medium', 'high', 'critical'.",
    )
    suggested_fix: Optional[str] = None


class CritiqueResult(BaseModel):
    """
    Output of the Critic / Validation Agent.
    If decision is FAIL, the pipeline loops back to the Literature Agent.
    """
    research_question_id: UUID
    decision: CritiqueDecision
    overall_score: float = Field(
        ge=0.0,
        le=10.0,
        description="Holistic quality score out of 10.",
    )
    issues: List[CritiqueIssue] = Field(
        default_factory=list,
        description="List of detected issues (populated only when decision=FAIL).",
    )
    strengths: List[str] = Field(
        default_factory=list,
        description="Positive aspects of the synthesis and experiment plan.",
    )
    retry_instructions: Optional[str] = Field(
        None,
        description="Specific guidance for the next iteration if decision=FAIL.",
    )
    iteration: int = Field(
        default=1,
        ge=1,
        description="Critic loop iteration count.",
    )
    critiqued_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 8. MemoryContext
# ---------------------------------------------------------------------------

class MemoryEntry(BaseModel):
    """A single vector-stored memory entry in Qdrant."""
    entry_id: UUID = Field(default_factory=uuid4)
    entry_type: str = Field(
        description="Type of memory: 'paper', 'experiment', 'user_interest', 'finding'."
    )
    content: str = Field(description="Textual content that was embedded.")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary key-value metadata stored alongside the vector.",
    )
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    stored_at: datetime = Field(default_factory=datetime.utcnow)


class MemoryContext(BaseModel):
    """
    Output of the Memory Agent's `retrieve_context` function.
    Returns the most relevant past memory entries for the current research job.
    """
    research_question_id: UUID
    query_text: str
    retrieved_entries: List[MemoryEntry] = Field(default_factory=list)
    total_hits: int = Field(default=0, ge=0)
    retrieval_score_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    retrieved_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# 9. FinalReport
# ---------------------------------------------------------------------------

class ReportSection(BaseModel):
    """A titled section of the final Markdown report."""
    title: str
    content: str = Field(description="Markdown-formatted section body.")
    order: int = Field(ge=0, description="Display order (0 = first).")


class FinalReport(BaseModel):
    """
    Output of the Report Generation Agent.
    A complete, publication-style Markdown research report.

    Expected sections (by convention):
      0 — Abstract
      1 — Introduction
      2 — Related Work
      3 — Dataset & Methods Comparison
      4 — Proposed Method
      5 — Experimental Design
      6 — Future Work
      7 — References
    """
    research_question_id: UUID
    title: str = Field(description="Report title composed from the research question and primary findings.")
    sections: List[ReportSection] = Field(default_factory=list)
    references: List[str] = Field(
        default_factory=list,
        description="BibTeX-formatted reference strings.",
    )
    full_markdown: Optional[str] = Field(
        None,
        description="Concatenated, ready-to-render Markdown of the entire report.",
    )
    word_count: Optional[int] = None
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    # Provenance — links back to all intermediate outputs
    source_papers: List[str] = Field(
        default_factory=list,
        description="PubMed IDs / DOIs of papers cited in this report.",
    )
    source_datasets: List[str] = Field(
        default_factory=list,
        description="Dataset names used.",
    )
    source_repos: List[str] = Field(
        default_factory=list,
        description="GitHub repo slugs referenced.",
    )
    critique_score: Optional[float] = Field(
        None,
        description="Final critic score that approved this report.",
    )


# ---------------------------------------------------------------------------
# Pipeline State (convenience model for Redis serialisation)
# ---------------------------------------------------------------------------

class PipelineState(BaseModel):
    """
    Full snapshot of a research job's state, serialised to/from Redis.
    The Supervisor reads and writes this object at each pipeline stage.
    """
    research_question: ResearchQuestion
    status: TaskStatus = TaskStatus.PENDING
    critic_iterations: int = Field(default=0, ge=0)
    max_critic_iterations: int = Field(default=3, ge=1)

    # Accumulated outputs (None until each agent completes)
    papers: List[Paper] = Field(default_factory=list)
    datasets: List[Dataset] = Field(default_factory=list)
    repos: List[CodeRepo] = Field(default_factory=list)
    synthesis: Optional[SynthesisResult] = None
    experiment_plan: Optional[ExperimentPlan] = None
    critique: Optional[CritiqueResult] = None
    memory_context: Optional[MemoryContext] = None
    final_report: Optional[FinalReport] = None

    error_message: Optional[str] = None
    updated_at: datetime = Field(default_factory=datetime.utcnow)
